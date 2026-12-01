//! GPUT-02/03: the per-fit device-resident training session — the residency wrapper that
//! owns ONE [`cubecl::client::ComputeClient`] plus the persistent device handles for the
//! whole fit (the quantized matrix in BOTH the packed-cindex `words` layout the histogram
//! reads AND the plain feature-major layout the partition split reads, the per-feature
//! TCFeature table, the weights, the object-visiting indices, the target, and the running
//! `approx`/`der1`), uploaded ONCE at [`GpuTrainSession::begin`] and cloned into the
//! resident grow geometry ([`super::grow_oblivious_tree_resident`]) per tree — NO per-tree
//! re-upload.
//!
//! # Residency invariants (T-10-18 / Pitfall 3)
//!
//! Every handle is allocated by, and read back ONLY through, `self.client` — a CubeCL
//! Handle is bound to its originating client, so the session threads that ONE client
//! through every launch and read-back. `end` (Drop) frees the client + handles
//! deterministically.
//!
//! # No-read-back contract (must-have truth 3 / D-05)
//!
//! The running `approx` is updated ON DEVICE (`apply_leaf_delta`) and the residual `der1`
//! is recomputed device-side from it (the resident der seam); NO n-length der1/approx
//! read-back crosses per tree — only the O(1) BestSplit per level, the `2^depth` part-stats,
//! and ONE `leaf_of` read-back at the end of each tree (the structure oracle seam, the SAME
//! crossing class as the part-stats — the 10-02 `DeviceGrownTree` contract).
//!
//! # Coverage gate (D-10-01/02)
//!
//! `begin` runs the classification where the session is created: it returns `None`
//! (→ CPU fallback, D-04) unless `depth >= 1` AND the loss is RMSE/Logloss/CrossEntropy AND
//! Plain boosting AND `fold_count == 1` AND the score function is one of the supported five.
//! (Phase 12 Plan 01 / GPUT-18: depth>1 is device-covered via the Phase-11 partition-aware
//! substrate — the former depth-1-only restriction is lifted.)
//! Cosine is the depth-1 device default (GPUT-08), honored from the passed `EScoreFunction`.
//!
//! # Landmine (project memory)
//!
//! cb-backend must NEVER gain a `cb-train` dependency (the feature-unification landmine);
//! this session reaches only `cb_compute` (a normal dep) for the host types
//! (`Loss`/`EScoreFunction`/`DeviceGrownTree`) and transcribes any CPU reference inline.

use cubecl::server::Handle;

use cb_compute::{
    DeviceBootstrapType, DeviceGrowPolicy, DeviceGrownTree, DeviceTrainConfig, EScoreFunction, Loss,
};
use cb_core::{CbError, CbResult, TFastRng64};
use rayon::prelude::*;

use crate::gpu_runtime::cindex::{
    fill_packed_cindex_on_device, pack_cindex, plan_cindex, PackedCindex,
};
use crate::gpu_runtime::{
    create_channel_const, grow_oblivious_tree_ordered_resident, grow_oblivious_tree_resident,
    launch_der_binary_resident, launch_der_param_resident, read_part_stats_f64,
    upload_channel_floats, DerBinaryKernel, DerParamKernel, ResidentCtrSearch,
    PAIRWISE_BUCKET_WEIGHT_PRIOR_REG_DEFAULT,
};
use crate::kernels::bootstrap_device::{
    create_poisson_seeds, fold_weights_resident, launch_bootstrap_weights_resident,
    launch_poisson_bootstrap_resident, DeviceBootstrapKind, POISSON_SEEDS_SIZE,
};
use crate::kernels::ctr_device::{
    binarize_ctr_column_resident, combine_projection_bins, launch_btmv_ctr_resident,
    launch_counter_ctr_resident, launch_ordered_ctr_resident, BTMV_DIVISOR_BINCLF,
    CTR_TYPE_BORDERS, CTR_TYPE_BTMV, CTR_TYPE_BUCKETS, CTR_TYPE_COUNTER,
};
use crate::kernels::exact_quantile::device_exact_leaf_delta;
use crate::kernels::mvs_device::launch_mvs_weights_resident;
use crate::kernels::nonsym_grow::{grow_nonsym_tree, NonsymPolicy};
use crate::kernels::region_device::grow_region_tree;
use crate::kernels::{
    SCORE_FN_COSINE, SCORE_FN_L2, SCORE_FN_LOO_L2, SCORE_FN_SAT_L2, SCORE_FN_SOLAR_L2,
};
use crate::SelectedRuntime;

/// Map a host [`DeviceGrowPolicy`] to the device non-symmetric grow strategy, or `None`
/// for the oblivious / symmetric path (which stays on the resident grow loop) and for the
/// not-yet-covered Region policy (Plan 04). Follows the `map_score_fn` / `map_der_kernel`
/// `Option`-returning template (Pattern A — the family-gated coverage flip). Phase 12 Plan 03
/// flips Depthwise / Lossguide `Ok(None)` → device; Region stays `None` until Plan 04.
fn map_grow_policy(grow_policy: DeviceGrowPolicy) -> Option<NonsymPolicy> {
    match grow_policy {
        DeviceGrowPolicy::Depthwise => Some(NonsymPolicy::Depthwise),
        DeviceGrowPolicy::Lossguide => Some(NonsymPolicy::Lossguide),
        // SymmetricTree → the resident oblivious path (not a non-sym policy); Region → Plan 04.
        DeviceGrowPolicy::SymmetricTree | DeviceGrowPolicy::Region => None,
    }
}

/// The bootstrap gate arm outcome (Phase 12 Plan 06, GPUT-09; Plan 07 GPUT-17) — the `map_score_fn`
/// / `map_grow_policy` `Option`-returning template, widened because `No` is a covered non-draw (NOT
/// a decline) and MVS is its OWN device path (derivative reduction, distinct from the RNG-only draw):
/// - `NoDraw` — `bootstrap_type == No`: the byte-unchanged covered default (no device draw).
/// - `Device(kind)` — Bernoulli/Bayesian/Poisson: draw the device-resident sample per tree.
/// - `Mvs` — Minimal-Variance Sampling (Plan 07): the device per-block threshold + reweight over
///   the resident derivatives (covered when the caller supplies `mvs_lambda`; else declines).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BootstrapArm {
    NoDraw,
    Device(DeviceBootstrapKind),
    Mvs,
}

/// Map a host [`DeviceBootstrapType`] to the device bootstrap arm (Pattern A). Bernoulli/Bayesian/
/// Poisson flip to the device RNG draw (Plan 06); MVS routes to its device reduction (Plan 07); `No`
/// is the covered non-draw default.
fn map_bootstrap_kernel(bootstrap_type: DeviceBootstrapType) -> BootstrapArm {
    match bootstrap_type {
        DeviceBootstrapType::No => BootstrapArm::NoDraw,
        DeviceBootstrapType::Bernoulli => BootstrapArm::Device(DeviceBootstrapKind::Bernoulli),
        DeviceBootstrapType::Bayesian => BootstrapArm::Device(DeviceBootstrapKind::Bayesian),
        DeviceBootstrapType::Poisson => BootstrapArm::Device(DeviceBootstrapKind::Poisson),
        DeviceBootstrapType::Mvs => BootstrapArm::Mvs,
    }
}

/// `mean(|der|)^2` — the MVS iter-0 `GetLambda(...)` (`mvs.cpp:37-79`): the squared mean gradient
/// magnitude via the ordered [`cb_core::sum_f64`] (D-05). Transcribed inline (NEVER a `cb-train`
/// dep, Pattern B). Used when the caller does not pin `config.mvs_lambda`.
fn mvs_lambda_from_der(derivatives: &[f64]) -> f64 {
    if derivatives.is_empty() {
        return 0.0;
    }
    let mags: Vec<f64> = derivatives.iter().map(|&d| (d * d).sqrt()).collect();
    let mean = cb_core::sum_f64(&mags) / derivatives.len() as f64;
    mean * mean
}

/// Whether a single-permutation CTR config is DEVICE-COVERED this wave (Phase 12 Plan 08, GPUT-10,
/// Pattern A). Covered when: a CTR config is present; its permutation + target-class span all `n`
/// objects (the single-permutation regime, Open Q3); every CTR column carries a CTR TYPE this
/// backend implements (see below) and has at least one member and binarizes to EXACTLY `n_bins`
/// buckets (`borders.len() + 1 == n_bins`) so the extra CTR cindex columns join the
/// UNIFORM-`n_bins` resident histogram cleanly; and the f64 CTR seam exists on this backend (NOT
/// wgpu, WR-02). A multi-fold / multi-permutation CTR is NOT covered — it is declined by the
/// `fold_count != 1` gate upstream (Open Q3, deferred behind `Ok(None)`). Every OTHER family flag
/// must still be the covered default (no bootstrap / MVS / exact / leaf-cap) — D-10-01
/// all-or-nothing PER family; the caller ANDs those in.
///
/// # The per-type admission list (DCTR-07 / T09, DCTR-10 / T12, DCTR-14 / T16)
///
/// The admitted set is `{Borders (0), Buckets (1), BinarizedTargetMeanValue (2), Counter (4)}`
/// — exactly the four types upstream allows on the CPU task type (`restrictions.h:20-32`).
///
/// `Borders` and `Buckets` are the ORDERED CLASS-PREFIX types: they share one numerator kernel
/// selected by `(ctr_type, target_border_idx)` ([`launch_ordered_ctr_resident`]).
/// `Counter` (DCTR-09 / T11) is a whole-set tally with a CONSTANT max-bucket denominator and is
/// permutation-INdependent (`ctr_type.cpp:43-56`), so it has its own entry point
/// ([`launch_counter_ctr_resident`]).
/// `BinarizedTargetMeanValue` (DCTR-12 / T14) is permutation DEPENDENT like the class-prefix
/// pair, but accumulates a running FLOAT `TCtrMeanHistory::Sum` instead of a class count, so it
/// too has its own entry point ([`launch_btmv_ctr_resident`], returning a `ResidentCtrMean`
/// whose numerator channel is f32-wide by parity contract) — see [`build_ctr_cindex_columns`]'s
/// dispatch.
///
/// All four share ONE border-table shape contract — **C-7: admitting a type adds an admission
/// LIST entry and changes nothing else.** Buckets and Counter both quantize through the same
/// `calc_ctr_online_bin` border table as Borders on the CPU (`quantize_in_f32 == false`), and
/// BTMV's CPU f32 quantizer was measured bit-identical to that f64 border table for every prior
/// in `[0, 1]` (research spike Q2, 4,504,501 pairs/prior), so a per-type shape special case
/// would be a divergence, not a fix.
///
/// `FloatTargetMeanValue` (`3`) and `FeatureFreq` (`5`) are GPU-only upstream
/// (`restrictions.h:20-32`) and have no parity surface, so they stay declined permanently. The
/// discriminants are transcribed BY VALUE from `cb_train::ctr::ECtrType` — see
/// [`CTR_TYPE_BORDERS`] / [`CTR_TYPE_BUCKETS`] / [`CTR_TYPE_BTMV`] / [`CTR_TYPE_COUNTER`] for
/// the Pattern B / C-3 rationale (`cb-backend` must never gain a `cb-train` dep).
///
/// # Safety property: a gate/list mismatch degrades LOUDLY (C-14)
///
/// This predicate has TWO callers. The first feeds the `None`-grow-policy coverage disjunction
/// whose failure path is a `return Ok(None)` that declines the **whole fit** to the
/// byte-unchanged CPU path; the second guards the CTR augmentation. So if the `cb-train` gate
/// (`ctr_types_are_device_covered`) ever admits a type this list does not, the fit does not
/// silently lose its CTR columns — it degrades to `grown == 0`, which every device e2e detects
/// via `CountingGpu.grown.get() == params.iterations`. That is why the two lists may be widened
/// in separate commits with no torn intermediate state, and why the e2e device-commitment
/// assertion is sufficient evidence downstream.
fn ctr_covered(config: &DeviceTrainConfig, n: usize, n_bins: usize) -> bool {
    if cfg!(feature = "wgpu") {
        return false;
    }
    let Some(ctr) = config.ctr.as_ref() else {
        return false;
    };
    // GDC-09: a covered CTR fit carries BOTH permutations — the structure columns
    // for split search and the averaging columns for leaf-value gather (D2 full
    // two-permutation parity). A config without the averaging half is DECLINED
    // (never silently gathered structure-only, research pitfall #2); the averaging
    // set mirrors every shape invariant of the structure set.
    let Some(avg) = ctr.averaging.as_ref() else {
        return false;
    };
    ctr.permutation.len() == n
        && ctr.target_class.len() == n
        && !ctr.columns.is_empty()
        && ctr.columns.iter().all(|col| {
            // DCTR-07 (T09) / DCTR-10 (T12) / DCTR-14 (T16): the per-type admission LIST — an
            // explicit `{Borders, Buckets, BTMV, Counter}` enumeration, never a range check, so
            // a future discriminant is declined by default. C-7: the two shape conjuncts are
            // UNCHANGED for every type, BTMV included.
            matches!(
                col.ctr_type,
                CTR_TYPE_BORDERS | CTR_TYPE_BUCKETS | CTR_TYPE_BTMV | CTR_TYPE_COUNTER
            ) && !col.member_bins.is_empty()
                && col.borders.len() + 1 == n_bins
        })
        && avg.permutation.len() == n
        && avg.target_class.len() == n
        && avg.columns.len() == ctr.columns.len()
        && avg.columns.iter().all(|col| {
            // The AVERAGING half mirrors every structure-half invariant (GDC-09): a
            // one-sided admission would leave the leaf-value gather materializing a type
            // the numerator kernel does not implement.
            matches!(
                col.ctr_type,
                CTR_TYPE_BORDERS | CTR_TYPE_BUCKETS | CTR_TYPE_BTMV | CTR_TYPE_COUNTER
            ) && !col.member_bins.is_empty()
                && col.borders.len() + 1 == n_bins
        })
}

/// Compute the ADDITIONAL binarized-CTR cindex columns for a covered CTR config ON device (Phase 12
/// Plan 08, GPUT-10): for each CTR column, fold its member categories into the (combined) bin column
/// (A5), accumulate the ordered read-before-increment target statistic resident across the
/// permutation ([`launch_ordered_ctr_resident`]), binarize the CTR VALUES into cindex bins on device
/// ([`binarize_ctr_column_resident`]), and read back ONLY the final integer bin column (the CTR
/// VALUES never touch the host — the same host-pack-once discipline every plain feature follows,
/// A2). Returns one `Vec<u32>` (object order) per CTR column, each with bins in `0..n_bins`.
///
/// # Errors
/// [`CbError`] propagated from the device CTR launch / read-back; the caller only invokes this once
/// [`ctr_covered`] has confirmed the shape invariants, so the length guards here are defensive.
/// GDC-11 (T14): the owned session-side CTR split-search coordination state — see
/// [`ResidentCtrSearch`] for the per-tree borrowed view and the semantics.
struct CtrSearchState {
    /// CTR tail width (== the number of structure CTR columns).
    n_ctr: usize,
    /// Per-column distinct-bucket count (the cat-feature weight's `count`).
    bucket_counts: Vec<usize>,
    /// Per-column `(ctr_type, projection)` identity group id.
    weight_groups: Vec<u32>,
    /// DCTR-15 (T17): per-column SORTED ABSOLUTE cat-feature ids, in the SAME order
    /// as `bucket_counts` / `weight_groups`. Copied verbatim off the seam
    /// (`DeviceCtrColumn::projection_members`) and read ONLY by pass C's per-level
    /// combination-eligibility gate. Unlike `group_used` below, the state derived
    /// from it (the tree's chosen-projection list) is TREE-lifetime and therefore
    /// lives in `grow_oblivious_tree_resident`, not here.
    projection_members: Vec<Vec<u32>>,
    /// Per-group model-lifetime used flags (all `false` at fit start; a tree
    /// choosing a CTR split lifts its group for every LATER level and tree).
    group_used: Vec<bool>,
    /// One raw per-object bucket column per CTR-eligible cat feature (phantom).
    cat_eligible_buckets: Vec<Vec<u32>>,
    /// The `model_size_reg` coefficient.
    model_size_reg: f64,
    /// The BASE float cindex columns (feature-major host copy) for the phantom's
    /// float-partition replay.
    float_bins: Vec<u32>,
}

/// GDC-09: parameterized over `(permutation, target_class, columns)` so `begin`
/// can call it TWICE — once with the STRUCTURE permutation (split-search cindex)
/// and once with the AVERAGING permutation (leaf-value gather bins) — reusing the
/// SAME online-CTR + binarize kernels verbatim (Do Not Hand-Roll).
///
/// # Errors
/// [`CbError::Unsupported`] if a column carries a CTR type this backend has no device
/// statistic for (DCTR-07 / T09, DCTR-10 / T12, DCTR-14 / T16 — the dispatch admits the ordered
/// class-prefix types `Borders` / `Buckets`, the whole-set `Counter` tally and the
/// `BinarizedTargetMeanValue` float-mean prefix); plus any [`CbError`]
/// propagated from the device CTR launch,
/// the projection fold, the binarize or the bin read-back. [`ctr_covered`] has already
/// declined an unsupported type before this runs, so the `_` dispatch arm is defensive —
/// but it must stay an error, never a fall-through to the Borders numerator.
fn build_ctr_cindex_columns(
    client: &cubecl::client::ComputeClient<SelectedRuntime>,
    permutation: &[u32],
    target_class: &[u32],
    ctr_columns: &[cb_compute::DeviceCtrColumn],
    n: usize,
) -> CbResult<Vec<Vec<u32>>> {
    let mut columns = Vec::with_capacity(ctr_columns.len());
    for col in ctr_columns {
        // Fold the member categories into one (combined) bin column + its distinct-bucket count.
        let (bins, buckets) = if col.member_bins.len() == 1 {
            let single = col.member_bins.first().cloned().unwrap_or_default();
            let buckets = single.iter().copied().max().map_or(0, |m| m as usize + 1);
            (single, buckets)
        } else {
            combine_projection_bins(&col.member_bins, n)?
        };
        // DCTR-07 (T09) / DCTR-10 (T12) / DCTR-14 (T16): dispatch on the column's CTR TYPE.
        // `Borders` and `Buckets` are the two ORDERED CLASS-PREFIX types — one kernel, one
        // border-table contract, differing only in the numerator selected by `(ctr_type,
        // target_border_idx)` (DCTR-06 / T08). `Counter` is NOT a class-prefix statistic: its
        // numerator is the whole-set bucket total and its denominator the CONSTANT max bucket
        // total, so it takes neither the permutation nor the target class (it is
        // permutation-INdependent, `ctr_type.cpp:43-56`) and routes to its own entry point
        // (DCTR-09 / T11). `BinarizedTargetMeanValue` IS permutation dependent, but its
        // numerator is a running FLOAT `TCtrMeanHistory::Sum` rather than a class count, so it
        // has its own entry point too (DCTR-12 / T14) — one taking a `divisor` and returning a
        // `ResidentCtrMean` instead of a `ResidentCtr`.
        //
        // Each entry point takes EXACTLY the arguments its statistic depends on, so a
        // copy-paste routing error is a COMPILE error rather than a silent wrong numerator:
        // threading `permutation` / `target_class` into the Counter call, or a numerator
        // selector into the BTMV call, does not type-check. Only the shared f64 `value`
        // channel is bound out of the match, which is what lets the binarize below stay
        // per-type-free (C-7).
        //
        // Every other discriminant is an explicit typed error here, never a fall-through to
        // the Borders numerator (which would be a WRONG answer, not a worse one).
        // `ctr_covered` already declined such a config, so this arm is defensive — but per
        // C-14 the loud failure is the point.
        let value: Handle = match col.ctr_type {
            CTR_TYPE_BORDERS | CTR_TYPE_BUCKETS => {
                launch_ordered_ctr_resident(
                    client,
                    permutation,
                    &bins,
                    target_class,
                    col.prior,
                    buckets,
                    n,
                    col.ctr_type,
                    col.target_border_idx,
                )?
                .value
            }
            CTR_TYPE_BTMV => {
                // `divisor = targetClassesCount - 1 == 1` on the simple CTR path, and nothing
                // else is reachable from a fit (`SIMPLE_CLASSES_COUNT == 2`).
                launch_btmv_ctr_resident(
                    client,
                    permutation,
                    &bins,
                    target_class,
                    col.prior,
                    BTMV_DIVISOR_BINCLF,
                    buckets,
                    n,
                )?
                .value
            }
            CTR_TYPE_COUNTER => {
                launch_counter_ctr_resident(client, &bins, col.prior, buckets, n)?.value
            }
            other => {
                return Err(CbError::Unsupported(format!(
                    "device CTR type {other} is not implemented"
                )))
            }
        };
        let bin_h = binarize_ctr_column_resident(client, &value, &col.borders, n)?;
        let bytes = client.read_one(bin_h).map_err(|e| {
            CbError::Degenerate(format!("CTR cindex column read-back failed: {e:?}"))
        })?;
        columns.push(bytemuck::cast_slice::<u8, u32>(&bytes).to_vec());
    }
    Ok(columns)
}

/// The per-fit device bootstrap state (Phase 12 Plan 06, GPUT-09). `Some` iff the fit committed to
/// a covered oblivious grow with a non-`No` `bootstrap_type`. Holds the CONTINUOUS training stream
/// on the validated [`cb_core::TFastRng64`] (seeded from `config.rng_seed`); [`GpuTrainSession::grow_one`]
/// snapshots its O(1) base state per tree, draws the device-resident sample, folds it into the
/// resident weight, then advances the stream by the draws that tree consumed — so the keep-mask /
/// weights stay device-resident (no per-tree host round-trip, D-08) while the host manages only the
/// O(1) stream position on the sanctioned RNG (never a `cb_train` dep).
struct BootstrapState {
    kind: DeviceBootstrapKind,
    /// The persistent continuous training stream (seeded once from `config.rng_seed`).
    /// Bernoulli/Bayesian only — Poisson has no host stream (see [`Self::poisson_seeds`]).
    rng: TFastRng64,
    /// The PERSISTENT per-thread Poisson seed buffer — `Some` iff `kind == Poisson`.
    ///
    /// Poisson is the one arm whose upstream definition is a GPU kernel rather than a CPU
    /// sampler, and that kernel keeps its randomness in a device-resident seed buffer that
    /// each thread advances in place and writes back (`bootstrap.cu:16`). Holding it for the
    /// whole fit reproduces upstream's `TGpuAwareRandom` seed buffer, which is likewise
    /// created once and mutated by every tree. There is no host-side stream to advance, so
    /// `rng` is unused on this arm.
    poisson_seeds: Option<Handle>,
    /// Bernoulli/Poisson subsample rate (`config.sample_rate`).
    sample_rate: f64,
    /// Bayesian bagging temperature — the catboost default `1.0` (config carries no field yet;
    /// the covered device Bayesian regime uses the default, MVP-scoped).
    bagging_temperature: f64,
}

/// The per-fit device MVS state (Phase 12 Plan 07, GPUT-17). `Some` iff the fit committed to a
/// covered oblivious grow with `bootstrap_type == Mvs` (and the caller pinned `config.mvs_lambda`).
/// Like [`BootstrapState`] it holds the CONTINUOUS training stream on the validated
/// [`cb_core::TFastRng64`] (seeded from `config.rng_seed`); [`GpuTrainSession::grow_one`] takes the
/// ONE main-stream `GenRand()` as the per-tree `rand_seed`, draws the device-resident MVS sample
/// (per-block threshold + reweight over the RESIDENT derivatives), folds it into the resident
/// weight, then advances the stream by the draws that tree consumed (D-08 — no per-tree host
/// round-trip of the mask). The λ is `config.mvs_lambda` (the caller's `GetLambda(...)`), or the
/// iter-0 `mean(|der|)^2` derived from the resident derivatives when unpinned (MVP scope).
struct MvsState {
    /// The persistent continuous training stream (seeded once from `config.rng_seed`).
    rng: TFastRng64,
    /// The MVS subsample rate (`config.sample_rate`, f32-rounded downstream).
    sample_rate: f64,
    /// The caller-pinned `GetLambda(...)` (`config.mvs_lambda`); `None` ⇒ iter-0 `mean(|der|)^2`.
    lambda: Option<f64>,
    /// The covered-loss der kind, driving the host der re-derivation for the unpinned-λ path.
    der_kernel: DerBinaryKernel,
}

/// The per-fit non-symmetric device-grow state (Phase 12 Plan 03). Held when the fit commits
/// to a Depthwise / Lossguide device grow. Unlike the resident oblivious session this path is
/// host-DRIVEN (the per-node device split scorer reads a host doc-subset per candidate), so it
/// keeps HOST copies of the quantized bins + weights and re-derives the per-object der1 from
/// the caller's `approx` each tree via [`host_der1`] (the covered regime is unit weights,
/// bias 0, so `der1 = target - approx` for RMSE / `target - sigmoid(approx)` for Logloss
/// matches the CPU `compute_gradients` used by the reference model, bit-for-bit).
struct NonsymState {
    policy: NonsymPolicy,
    /// Feature-major quantized bins (`bins[f * n + i]`).
    bins: Vec<u32>,
    /// Per-object weight (the covered regime is all-`1.0`).
    weight: Vec<f64>,
    max_depth: usize,
    /// Leaf cap (Lossguide); `usize::MAX` == unbounded (Depthwise / no cap).
    max_leaves: usize,
    min_data_in_leaf: usize,
    /// The covered-loss der kind, driving the host der1 re-derivation.
    der_kernel: DerBinaryKernel,
}

/// The per-fit device Region-grow state (Phase 12 Plan 04, GPUT-18, D-03a). `Some` iff the
/// fit committed to a `grow_policy=Region` device grow. Like [`NonsymState`] the Region path
/// is host-DRIVEN (the per-frontier device split scorer reads a host doc-subset per level),
/// so it keeps HOST copies of the quantized bins + weights and re-derives the per-object der1
/// from the caller's `approx` each tree via [`host_der1`] (the covered regime is unit weights /
/// bias 0, so `der1 = target - approx` for RMSE / `target - sigmoid(approx)` for Logloss
/// matches the CPU `compute_gradients` bit-for-bit). Region has `MaxLeaves = max_depth + 1`;
/// there is no leaf cap (unlike Lossguide), so no `max_leaves` field.
struct RegionState {
    /// Feature-major quantized bins (`bins[f * n + i]`).
    bins: Vec<u32>,
    /// Per-object weight (the covered regime is all-`1.0`).
    weight: Vec<f64>,
    /// Region depth (`MaxLeaves = max_depth + 1`).
    max_depth: usize,
    min_data_in_leaf: usize,
    /// The covered-loss der kind, driving the host der1 re-derivation.
    der_kernel: DerBinaryKernel,
}

/// The per-fit device Exact-leaf state (Phase 12 Plan 05, GPUT-19). `Some` iff the fit
/// committed to a SymmetricTree oblivious grow with `exact_leaf` set for a covered
/// quantile-family loss. [`GpuTrainSession::grow_one`] then REPLACES the resident grow's
/// Newton/`calc_average` leaf values with the device weighted-quantile order statistic
/// ([`device_exact_leaf_delta`]) per leaf, from the host residuals `target - approx`.
///
/// The tree STRUCTURE is grown from the QUANTILE derivative — the same one the CPU path
/// uses — via [`GpuTrainSession::launch_resident_der1`]'s exact-leaf arm; the leaf VALUES
/// are then replaced by the device weighted-quantile order statistic.
///
/// It did not always work that way. Until FPP-05 this arm borrowed
/// `DerBinaryKernel::RmseGradient` as an "MVP structural der", so the splits were the ones
/// an RMSE fit would have chosen while only the leaf values were exact. Measured against
/// upstream `catboost==1.2.10` that was a **3.4e-2** prediction gap on a 3-tree depth-3 MAE
/// fit; routing the resident der through the existing `quantile_gradient_kernel` closed it
/// to **1.390e-8** (MAE) / **7.746e-8** (Quantile α=0.7). See
/// `crates/cb-train/tests/device_exact_leaf_fit_test.rs`.
///
/// The leaf-VALUE numerics remain locked ≤1e-4 by the `kernels::exact_quantile`
/// self-oracle (D-09).
struct ExactLeafState {
    /// The quantile level α (loss param for [`Loss::Quantile`], else config default 0.5).
    alpha: f64,
    /// The quantile deadzone δ (loss param for [`Loss::Quantile`], else config default 1e-6).
    delta: f64,
    /// MAPE selects the `weightsWithTargets[i] = weight_i/max(1,|target_i|)` divisor (A4).
    mape: bool,
    /// Host copy of the per-object weight (the covered regime is all-`1.0`); folded into the
    /// per-leaf weighted quantile (× the MAPE divisor when `mape`).
    weight: Vec<f64>,
}

/// The per-fit device PAIRWISE state (Phase 13 Plan 01, GPUT-11). `Some` iff the fit committed to
/// a covered pairwise-scoring device path (a `*Pairwise` loss whose leaf VALUES solve the
/// `(leaf_count-1)×(leaf_count-1)` SPD pairwise system, `is_pairwise_scoring`). The device pairwise
/// histogram (reusing the Phase-7.4 4-channel `pairwise_hist` kernels) + the per-leaf
/// `MakePairwiseDerivatives`/`MakePointwiseDerivatives` matrix assembly
/// ([`crate::gpu_runtime::launch_pairwise_assemble_system_into`]) run device-side; the batched
/// Cholesky SOLVE lands in Plan 02 (GPUT-21). The per-tree pair/group descriptor seam (the
/// `Runtime::grow_tree_on_device` seam carries only `approx`/`target` today) is ALSO Plan 02's
/// wiring, so a covered pairwise fit currently declines to the byte-unchanged CPU grower (D-04
/// no-regression) rather than fabricating a pointwise grow on a pairwise fit. This state carries
/// the coverage DECISION + the regularization priors the Plan-02 grow consumes.
#[allow(dead_code)]
struct PairwiseState {
    /// The L2 diagonal reg (`l2_leaf_reg` / `L2Reg`); the per-leaf system diagonal prior.
    l2_diag_reg: f64,
    /// The pairwise bucket-weight prior reg (`bayesian_matrix_reg` / `PairwiseNonDiagReg`,
    /// default [`PAIRWISE_BUCKET_WEIGHT_PRIOR_REG_DEFAULT`]).
    pairwise_bucket_weight_prior_reg: f64,
}

/// Phase 13 Plan 01 (GPUT-11): the pairwise coverage gate, mirroring the `map_leaf_method` /
/// `map_bootstrap_kernel` `Option`-returning family-gated template (Pattern A). Returns
/// `Some(PairwiseState)` iff the fit is a covered pairwise-scoring config — a `*Pairwise` loss
/// (`is_pairwise_scoring`), depth ≥ 1, Plain boosting, single fold, `SymmetricTree`, a Phase-7.4
/// pairwise-fill-supported `n_bins` (`1 << bits`, bits in {5,6,7} == {32,64,128}), and every OTHER
/// family flag still the covered default (D-10-01 all-or-nothing PER family: no
/// bootstrap/MVS/exact-leaf/CTR/leaf-cap). Returns `None` for any uncovered config → the
/// byte-unchanged CPU grower (never a fabricated device result). `l2_diag_reg` is the caller's raw
/// L2 leaf reg feeding the per-leaf system diagonal.
fn map_pairwise_coverage(
    loss: &Loss,
    config: &DeviceTrainConfig,
    depth: usize,
    boosting_type_is_plain: bool,
    fold_count: usize,
    n_bins: usize,
    l2_diag_reg: f64,
) -> Option<PairwiseState> {
    if !cb_compute::is_pairwise_scoring(loss) {
        return None;
    }
    if depth == 0 || !boosting_type_is_plain || fold_count != 1 {
        return None;
    }
    if config.grow_policy != DeviceGrowPolicy::SymmetricTree {
        return None;
    }
    // The device pairwise histogram fill is the Phase-7.4 one-byte non-binary family (bits in
    // {5,6,7}); keep this set in sync with `launch_pairwise_split_score_into`'s `n_bins` match.
    if !matches!(n_bins, 32 | 64 | 128) {
        return None;
    }
    // All-or-nothing per family: no other non-default family flag may be set.
    let family_default = config.bootstrap_type == DeviceBootstrapType::No
        && config.mvs_lambda.is_none()
        && !config.exact_leaf
        && config.ctr.is_none()
        && config.max_leaves.is_none();
    if !family_default {
        return None;
    }
    Some(PairwiseState {
        l2_diag_reg,
        pairwise_bucket_weight_prior_reg: PAIRWISE_BUCKET_WEIGHT_PRIOR_REG_DEFAULT,
    })
}

/// Whether `loss` is a DETERMINISTIC query/listwise ranking loss with a device der driver landed in
/// Phase 13 Plan 04 (GPUT-22): QueryRMSE / QuerySoftMax. These funnel through the shared Plan-03
/// query-grouping infra + the [`crate::gpu_runtime::ranking`] der driver, self-oracled against
/// `cb_compute::calc_ders_for_queries` at ε=1e-4. (QueryCrossEntropy is INDEPENDENTLY deferred —
/// Open Q3 — and has no `Loss` variant yet, so it is not reachable here.)
fn is_deterministic_ranking_loss(loss: &Loss) -> bool {
    matches!(loss, Loss::QueryRmse | Loss::QuerySoftMax { .. })
}

/// Whether `loss` is a STOCHASTIC query/listwise ranking loss with a device der driver landed in
/// Phase 13 Plan 05 (GPUT-22, D-08): YetiRank (pointwise leaf) / YetiRankPairwise (the PFound-F
/// pairwise-leaf arm). Both ride the SAME in-query bootstrap-sampled competitor der
/// ([`crate::gpu_runtime::ranking::yetirank_ders_host`] / `pfound_f_ders_host`), self-oracled against
/// the FROZEN pinned-seed `yetirank_sample_pairs` + `calc_ders_for_queries` reference at ε=1e-4.
fn is_stochastic_ranking_loss(loss: &Loss) -> bool {
    matches!(loss, Loss::YetiRank { .. } | Loss::YetiRankPairwise { .. })
}

/// Whether `loss` is ANY device-covered query/listwise ranking loss (deterministic OR stochastic) —
/// the gate that routes the fit through [`map_ranking_coverage`] (Phase 13 Plans 04 + 05, GPUT-22).
fn is_ranking_loss(loss: &Loss) -> bool {
    is_deterministic_ranking_loss(loss) || is_stochastic_ranking_loss(loss)
}

/// The per-fit device RANKING state (Phase 13 Plan 04, GPUT-22). `Some` iff the fit committed to a
/// covered deterministic query objective — the [`crate::gpu_runtime::ranking::RankingObjective`] the
/// device der driver computes over the Plan-03 grouping infra. Like [`PairwiseState`] this carries
/// the coverage DECISION: the der driver + self-oracle land THIS plan; the per-tree query-descriptor
/// grow seam (the `Runtime::grow_tree_on_device` seam carries only `approx`/`target` today) is a
/// forward dependency, so a covered ranking fit currently declines to the byte-unchanged CPU grower
/// (D-04 no-regression) rather than fabricating a pointwise grow on a ranking fit.
#[allow(dead_code)]
struct RankingState {
    /// The covered query objective the device der driver computes (QueryRMSE / QuerySoftMax). The
    /// independently-deferred QueryCrossEntropy arm (Open Q3) is never stored here — it maps to
    /// `Ok(None)` without disabling the covered arms.
    objective: crate::gpu_runtime::ranking::RankingObjective,
}

/// Phase 13 Plan 04 (GPUT-22): the ranking coverage gate, mirroring the `map_pairwise_coverage` /
/// `map_leaf_method` `Option`-returning family-gated template (Pattern A). Returns
/// `Some(RankingState)` iff the fit is a COVERED deterministic query config — a QueryRMSE /
/// QuerySoftMax loss ([`is_deterministic_ranking_loss`]), depth ≥ 1, Plain boosting, single fold,
/// SymmetricTree, and every OTHER family flag still the covered default (D-10-01 all-or-nothing PER
/// family: no bootstrap / MVS / exact-leaf / CTR / leaf-cap). The QueryCrossEntropy arm is
/// INDEPENDENTLY gated off ([`crate::gpu_runtime::ranking::ranking_objective_covered`] returns
/// `false`), so this returns `None` for it without disabling QueryRMSE / QuerySoftMax. Returns
/// `None` for any uncovered config → the byte-unchanged CPU grower (never a fabricated device
/// result).
fn map_ranking_coverage(
    loss: &Loss,
    config: &DeviceTrainConfig,
    depth: usize,
    boosting_type_is_plain: bool,
    fold_count: usize,
) -> Option<RankingState> {
    let objective = match *loss {
        Loss::QueryRmse => crate::gpu_runtime::ranking::RankingObjective::QueryRmse,
        Loss::QuerySoftMax { lambda, beta } => {
            crate::gpu_runtime::ranking::RankingObjective::QuerySoftMax { beta, lambda }
        }
        // Phase 13 Plan 05 (D-08): the stochastic pair. YetiRank → pointwise-leaf arm;
        // YetiRankPairwise → the PFound-F pairwise-leaf arm. Both share the sampled-pair device der.
        Loss::YetiRank {
            permutations,
            decay,
        } => crate::gpu_runtime::ranking::RankingObjective::YetiRank {
            permutations,
            decay,
        },
        Loss::YetiRankPairwise {
            permutations,
            decay,
        } => crate::gpu_runtime::ranking::RankingObjective::PFoundF {
            permutations,
            decay,
        },
        // Not a ranking loss with a landed device der driver.
        _ => return None,
    };
    // Independent per-objective gate: QueryCrossEntropy (Open Q3) is deferred even though its
    // bounded shift search is landed — decline it here without disabling QueryRMSE / QuerySoftMax.
    if !crate::gpu_runtime::ranking::ranking_objective_covered(objective) {
        return None;
    }
    if depth == 0 || !boosting_type_is_plain || fold_count != 1 {
        return None;
    }
    if config.grow_policy != DeviceGrowPolicy::SymmetricTree {
        return None;
    }
    // All-or-nothing per family: no other non-default family flag may be set.
    let family_default = config.bootstrap_type == DeviceBootstrapType::No
        && config.mvs_lambda.is_none()
        && !config.exact_leaf
        && config.ctr.is_none()
        && config.max_leaves.is_none();
    if !family_default {
        return None;
    }
    Some(RankingState { objective })
}

/// The per-fit device MULTI-OUTPUT state (Phase 13 Plan 07, GPUT-12). `Some` iff the fit committed
/// to a covered multi-output loss — the [`crate::gpu_runtime::multiclass::MulticlassObjective`] the
/// device block driver solves (COUPLED softmax vs DIAGONAL separable, RESEARCH Pitfall 3). Like
/// [`PairwiseState`] / [`RankingState`] this carries the coverage DECISION: the block-leaf driver +
/// self-oracle land THIS plan (`grow_multiclass_block` over the Plan-06 K-dim Newton block solve),
/// but the per-tree SHARED multi-dim grow seam (the `Runtime::grow_tree_on_device` seam carries only
/// scalar `approx`/`target` today, not the `K`-dimensional approx / block leaf) is a forward
/// dependency, so a covered multi-output fit currently declines to the byte-unchanged CPU grower
/// (D-04 no-regression) rather than fabricating a SCALAR pointwise grow (`approx_dim == 1`) on a
/// multi-output fit — the pairwise / ranking gate precedent.
#[allow(dead_code)]
struct MulticlassState {
    /// The covered multi-output objective the block driver solves (coupled softmax / diagonal
    /// separable). MultiQuantile (a different exact-quantile leaf estimator, Plan 09) is NOT stored
    /// here — it maps to `Ok(None)` without disabling the covered arms.
    objective: crate::gpu_runtime::multiclass::MulticlassObjective,
}

/// Phase 13 Plan 07 (GPUT-12): the multi-output coverage gate, mirroring the `map_pairwise_coverage`
/// / `map_ranking_coverage` `Option`-returning family-gated template (Pattern A). Returns
/// `Some(MulticlassState)` iff the fit is a COVERED multi-output config — a MultiClass /
/// MultiClassOneVsAll / MultiLogloss / MultiCrossEntropy / RMSEWithUncertainty loss
/// ([`crate::gpu_runtime::multiclass::map_multiclass_objective`]), depth ≥ 1, Plain boosting, single
/// fold, SymmetricTree, and every OTHER family flag still the covered default (D-10-01 all-or-nothing
/// PER family: no bootstrap / MVS / exact-leaf / CTR / leaf-cap). MultiQuantile declines (its exact
/// leaf is Plan 09). Returns `None` for any uncovered config → the byte-unchanged CPU grower.
fn map_multiclass_coverage(
    loss: &Loss,
    config: &DeviceTrainConfig,
    depth: usize,
    boosting_type_is_plain: bool,
    fold_count: usize,
) -> Option<MulticlassState> {
    let objective = crate::gpu_runtime::multiclass::map_multiclass_objective(loss)?;
    if depth == 0 || !boosting_type_is_plain || fold_count != 1 {
        return None;
    }
    if config.grow_policy != DeviceGrowPolicy::SymmetricTree {
        return None;
    }
    // All-or-nothing per family: no other non-default family flag may be set.
    let family_default = config.bootstrap_type == DeviceBootstrapType::No
        && config.mvs_lambda.is_none()
        && !config.exact_leaf
        && config.ctr.is_none()
        && config.max_leaves.is_none();
    if !family_default {
        return None;
    }
    Some(MulticlassState { objective })
}

/// The per-fit device ORDERED-boosting state (Phase 13 Plan 08, GPUT-13). `Some` iff the fit
/// committed to a covered ordered-boosting config — the per-permutation historical approx trajectory
/// the device driver ([`crate::gpu_runtime::ordered`]) keeps RESIDENT across iterations, reproducing
/// the frozen CPU `ordered_approx_delta_simple` body/tail approximant at ε=1e-4 (body rows keep delta
/// 0). Like [`RankingState`] / [`MulticlassState`] this carries the coverage DECISION: the ordered
/// trajectory driver + self-oracle land THIS plan; the per-tree ordered permutation-descriptor grow
/// seam (the `Runtime::grow_tree_on_device` seam carries only scalar `approx`/`target` today, not the
/// learn-order permutation + body/tail boundary an ordered grow needs) is a forward dependency, so a
/// covered ordered fit currently declines to the byte-unchanged CPU grower (D-04 no-regression)
/// rather than fabricating a Plain (leakage-prone) pointwise grow on an ordered fit.
#[allow(dead_code)]
struct OrderedState {
    /// The covered ordered der/leaf method — the simple Gradient/RMSE approximant
    /// (`ordered_approx_delta_simple`, `gradient_leaf_delta` = `calc_average`). Newton / other
    /// approximants are NOT stored here — they map to `Ok(None)` without disabling the covered arm.
    der_kernel: DerBinaryKernel,
}

/// Phase 13 Plan 08 (GPUT-13): the ordered-boosting coverage gate, mirroring the
/// `map_ranking_coverage` / `map_multiclass_coverage` `Option`-returning family-gated template
/// (Pattern A). Returns `Some(OrderedState)` iff the fit is a COVERED ordered config — a covered
/// simple-approximant loss ([`map_der_kernel`]: RMSE / Logloss / CrossEntropy der), depth ≥ 1, single
/// fold, SymmetricTree, and every OTHER family flag still the covered default (D-10-01 all-or-nothing
/// PER family: no bootstrap / MVS / exact-leaf / CTR / leaf-cap). Ordered boosting itself is signalled
/// by the caller's `!boosting_type_is_plain` at the call site (there is no `permutation_count` device
/// knob — the frozen fixture pins it, Open Q2 single learning-fold). Returns `None` for any uncovered
/// ordered config → the byte-unchanged CPU grower (never a fabricated device result).
fn map_ordered_coverage(
    loss: &Loss,
    config: &DeviceTrainConfig,
    depth: usize,
    fold_count: usize,
) -> Option<OrderedState> {
    let der_kernel = map_der_kernel(loss)?;
    if depth == 0 || fold_count != 1 {
        return None;
    }
    if config.grow_policy != DeviceGrowPolicy::SymmetricTree {
        return None;
    }
    // All-or-nothing per family: no other non-default family flag may be set.
    let family_default = config.bootstrap_type == DeviceBootstrapType::No
        && config.mvs_lambda.is_none()
        && !config.exact_leaf
        && config.ctr.is_none()
        && config.max_leaves.is_none();
    if !family_default {
        return None;
    }
    Some(OrderedState { der_kernel })
}

/// The per-fit device LANGEVIN / SGLB state (Phase 13 Plan 09, GPUT-20). `Some` iff the fit
/// committed to a covered Langevin config — the noise the device driver ([`crate::kernels::langevin`])
/// adds to the RESIDENT reduced derivatives per tree (`coefficient · std_normal(seed_i)`), reproducing
/// the frozen pinned-seed CPU `coefficient · std_normal` sequence at ε=1e-4. Like [`RankingState`] /
/// [`OrderedState`] this carries the coverage DECISION: the AddLangevinNoise kernel + self-oracle land
/// THIS plan; there is no device Langevin CONFIG knob yet (the noise coefficient rides a forward seam
/// alongside the per-tree grow descriptor), so a covered Langevin fit currently declines to the
/// byte-unchanged CPU grower (D-04 no-regression) rather than fabricating an un-noised device grow.
/// A `*Pairwise` + Langevin config is NOT covered ([`crate::kernels::langevin::langevin_covered_loss`]
/// is false for `is_pairwise_scoring` — upstream `pairwise_oracle.h` `CB_ENSURE`, A4), so it falls
/// back to CPU (`Ok(None)`), reinforcing the pairwise arm's own decline.
#[allow(dead_code)]
struct LangevinState {
    /// The covered pointwise der kind, driving the host der re-derivation the Langevin noise layers
    /// onto (RMSE / Logloss / CrossEntropy — the same covered family as the sampling families).
    der_kernel: DerBinaryKernel,
}

/// Phase 13 Plan 09 (GPUT-20): the Langevin/SGLB coverage gate, mirroring the `map_ordered_coverage`
/// / `map_ranking_coverage` `Option`-returning family-gated template (Pattern A). Returns
/// `Some(LangevinState)` iff the fit is a COVERED Langevin config — a covered pointwise der loss
/// ([`crate::kernels::langevin::langevin_covered_loss`]: RMSE / Logloss / CrossEntropy, and EXPLICITLY
/// NOT a pairwise-scoring loss, A4), depth ≥ 1, Plain boosting, single fold, SymmetricTree, and every
/// OTHER family flag still the covered default (D-10-01 all-or-nothing PER family: no bootstrap / MVS /
/// exact-leaf / CTR / leaf-cap). A `*Pairwise` + Langevin config → `None` (Langevin not supported on
/// the pairwise oracle) → the byte-unchanged CPU grower. Returns `None` for any uncovered config.
fn map_langevin_coverage(
    loss: &Loss,
    config: &DeviceTrainConfig,
    depth: usize,
    boosting_type_is_plain: bool,
    fold_count: usize,
) -> Option<LangevinState> {
    if !crate::kernels::langevin::langevin_covered_loss(loss) {
        return None;
    }
    let der_kernel = map_der_kernel(loss)?;
    if depth == 0 || !boosting_type_is_plain || fold_count != 1 {
        return None;
    }
    if config.grow_policy != DeviceGrowPolicy::SymmetricTree {
        return None;
    }
    // All-or-nothing per family: no other non-default family flag may be set.
    let family_default = config.bootstrap_type == DeviceBootstrapType::No
        && config.mvs_lambda.is_none()
        && !config.exact_leaf
        && config.ctr.is_none()
        && config.max_leaves.is_none();
    if !family_default {
        return None;
    }
    Some(LangevinState { der_kernel })
}

/// Re-derive the UN-weighted per-object der1 on the host from the caller's `approx` + `target`
/// for the covered losses, transcribing `cb_compute`'s documented formulas (RMSE:
/// `der1 = target - approx`; Logloss / CrossEntropy: `der1 = target - sigmoid(approx)`). The
/// covered regime is unit weights, so this UN-weighted der1 feeds the histogram numerator and
/// `calc_average` denominator exactly as the CPU reference does.
fn host_der1(der_kernel: DerBinaryKernel, approx: &[f64], target: &[f64]) -> Vec<f64> {
    approx
        .iter()
        .zip(target.iter())
        .map(|(&a, &t)| match der_kernel {
            DerBinaryKernel::RmseGradient => t - a,
            DerBinaryKernel::LoglossGradient => {
                let p = 1.0_f64 / (1.0_f64 + (-a).exp());
                t - p
            }
        })
        .collect()
}

/// GDC-03/GDC-04: fold the per-object weight into the host der (`w·der1` — the CPU
/// `weighted_der1`, upstream's `SumWeightedDelta` numerator) for the host-driven
/// nonsym / Region growers, whose every internal `der1` use is a contribution sum.
/// The uniform-weight path returns the raw der unchanged (no copy, D-04). This is a
/// TRANSFORM, not a reduction, so `cb_core::sum_f64` does not apply — every
/// downstream reduction inside the growers already routes through `sum_f64`.
/// Fixed-point note: the growers gather host-side (no `2^33` encode on this path),
/// but the weighted product still feeds the same `calc_average` contract as the
/// resident arm (see `grow_oblivious_tree_resident`'s bound comment).
fn host_weighted_der1(der1: Vec<f64>, weights_uniform: bool, weight: &[f64]) -> Vec<f64> {
    if weights_uniform {
        return der1;
    }
    der1.iter()
        .zip(weight.iter())
        .map(|(&d, &w)| d * w)
        .collect()
}

/// FPP-12 (T08): the host-driven growers' SPLIT-SCORING channel pair under a host
/// bootstrap sample — `(der1 ⊙ sample, weight ⊙ sample)`.
///
/// Returns `None` for an EMPTY sample, so the unsampled path allocates nothing and the
/// caller reuses the leaf channels for scoring (byte- and perf-unchanged, D-04).
///
/// # The double multiplication is CORRECT
///
/// `der1` reaching here has ALREADY been through [`host_weighted_der1`], so on a weighted ×
/// sampled fit the score channel is `w · der1 · s` and the score weight is `w · s`. That
/// mirrors the oblivious resident arm exactly, which nests
/// `fold_weights_resident(fold_weights_resident(der1, weight), sample)`. Any reference
/// implementation compared against this must multiply twice too, or it is chasing a
/// phantom.
///
/// This is a TRANSFORM, not a reduction, so `cb_core::sum_f64` does not apply — every
/// downstream reduction inside the growers already routes through it.
fn host_sampled_channels(
    der1: &[f64],
    weight: &[f64],
    sample: &[f64],
) -> Option<(Vec<f64>, Vec<f64>)> {
    if sample.is_empty() {
        return None;
    }
    let score_der1 = der1
        .iter()
        .zip(sample.iter())
        .map(|(&d, &s)| d * s)
        .collect();
    let score_weight = weight
        .iter()
        .zip(sample.iter())
        .map(|(&w, &s)| w * s)
        .collect();
    Some((score_der1, score_weight))
}

/// The fixed-point histogram's accumulated-magnitude ceiling, `2^33` (WR-01 `WR01-S10`,
/// finding F-D). The split histogram stores `round(Σ · 2^30)` as `i64` bits inside an
/// `Atomic<u64>`, so the integer sum is exact only while `|Σ| · 2^30 < 2^63`, i.e.
/// `|Σ| < 2^33 ≈ 8.6e9`. Beyond it the wrapping add SILENTLY sign-flips — no error, no
/// saturation (`kernels.rs` `REDUCE_FIXEDPOINT_SCALE_F64` doc). There is no in-kernel guard
/// (a `#[cube]` kernel cannot surface a typed error), so the check has to happen host-side.
const FIXEDPOINT_SUM_CEILING: f64 = 8_589_934_592.0; // 2^33

/// Reject a host bootstrap `sample` that would overflow the split histogram's fixed-point
/// encode, BEFORE anything is uploaded or launched (WR-01 `WR01-S10`).
///
/// Two channels are checked with the conservative all-objects-in-one-bin bound
/// `n · max|channel|`: the derivative channel `der1·s` and the weight channel `w·s`. The
/// weight channel is the one that actually matters — MVS's `s = 1/prob` makes
/// `w·s = threshold / sqrt(λ + der²)` unbounded as `λ → 0`, whereas the der channel is
/// self-bounding (`|der·s| ≤ threshold`) and Bernoulli's `s ∈ {0,1}` is non-increasing.
/// `w ≡ 1` in the WR-01 eligible regime (the gate requires unit weights), so the weight
/// channel bound reduces to `n · max s`.
///
/// A non-finite or negative `s[i]` is also rejected: `NaN` would poison the whole
/// histogram bin and a negative multiplier has no upstream meaning (`sample_weights` are
/// magnitudes and `control` only ever zeroes them).
///
/// Returns [`CbError::OutOfRange`] naming the channel, the computed bound and the limit.
/// This is deliberately an ERROR rather than a CPU fallback: the fit already committed to
/// the device path (D-10-01 per-fit all-or-nothing), so falling back mid-run would mix
/// device- and CPU-grown trees into one model.
fn guard_sample_fixedpoint_range(sample: &[f64], der1: &[f64], n: usize) -> CbResult<()> {
    let mut max_s = 0.0_f64;
    let mut max_der_s = 0.0_f64;
    for (i, &s) in sample.iter().enumerate() {
        if !s.is_finite() || s < 0.0 {
            return Err(CbError::OutOfRange(format!(
                "host bootstrap sample[{i}] = {s} is not a finite non-negative multiplier; \
                 a NaN/inf would poison every histogram bin it lands in and a negative \
                 multiplier has no upstream meaning (WR01-S10)"
            )));
        }
        if s > max_s {
            max_s = s;
        }
        let d = der1.get(i).copied().unwrap_or(0.0).abs() * s;
        if d > max_der_s {
            max_der_s = d;
        }
    }
    let nf = n as f64;
    // Weight channel: `w · s` with `w ≡ 1` in the eligible regime.
    if nf * max_s >= FIXEDPOINT_SUM_CEILING {
        return Err(CbError::OutOfRange(format!(
            "host bootstrap sample would overflow the fixed-point split histogram on the \
             WEIGHT channel: n * max(w*s) = {n} * {max_s} = {} >= 2^33 = {FIXEDPOINT_SUM_CEILING} \
             (the Atomic<u64> k=30 accumulator silently sign-flips beyond this; WR01-S10)",
            nf * max_s,
        )));
    }
    // Derivative channel: `der1 · s`.
    if nf * max_der_s >= FIXEDPOINT_SUM_CEILING {
        return Err(CbError::OutOfRange(format!(
            "host bootstrap sample would overflow the fixed-point split histogram on the \
             DERIVATIVE channel: n * max|der1*s| = {n} * {max_der_s} = {} >= 2^33 = \
             {FIXEDPOINT_SUM_CEILING} (the Atomic<u64> k=30 accumulator silently sign-flips \
             beyond this; WR01-S10)",
            nf * max_der_s,
        )));
    }
    Ok(())
}

/// The per-fit device-resident training session (GPUT-02): one client + the persistent
/// device handles + the frozen per-fit configuration. Constructed by [`Self::begin`] only
/// when the coverage gate passes; dropped (client + handles freed) at end of fit.
pub struct GpuTrainSession {
    /// The ONE client that allocated every handle below — all read-backs go through it.
    client: cubecl::client::ComputeClient<SelectedRuntime>,

    // --- Persistent device handles, uploaded ONCE at `begin` (cloned per tree) ---
    /// Host copies of the per-feature packed-cindex addressing (TCFeature
    /// Offset/Shift/Mask): the per-level partition split looks up the CHOSEN split
    /// feature's descriptor here and reads its bin through `read_bin` over the resident
    /// packed `words` — bit-exact vs the former plain feature-major replica, which is no
    /// longer uploaded (round-3 perf: it duplicated the packed words at 4 bytes/cell for
    /// this one consumer).
    feat_offsets: Vec<u32>,
    /// Per-feature TCFeature `Shift` (host copy — see `feat_offsets`).
    feat_shifts: Vec<u32>,
    /// Per-feature TCFeature `Mask` (host copy — see `feat_offsets`).
    feat_masks: Vec<u32>,
    /// The bit-packed grouped cindex `words`, for the histogram's `read_bin` accessor.
    cindex_words_h: Handle,
    /// Per-feature TCFeature `Offset` array (packed-layout addressing).
    offsets_h: Handle,
    /// Per-feature TCFeature `Shift` array.
    shifts_h: Handle,
    /// Per-feature TCFeature `Mask` array.
    masks_h: Handle,
    /// The object-visiting order (identity `0..n` for the whole-dataset root).
    indices_h: Handle,
    /// The per-object weight (channel float type), folded downstream by the histogram.
    weight_h: Handle,
    /// GDC-02: whether the per-object weight is uniformly `1.0`, computed ONCE at
    /// `begin`. The uniform path reuses `der1_h` as the weighted-der channel (the
    /// same handle — ZERO extra kernel launches, byte-and-perf-unchanged, D-04);
    /// only a genuinely weighted fit pays the one elementwise multiply per tree.
    weights_uniform: bool,
    /// GDC-02: the host copy of the per-object weight, kept for the host-side
    /// fixed-point overflow guard on the sampled score channel (`w·der1·s`).
    /// Empty on a uniform fit (the guard never reads it there).
    weight_host: Vec<f64>,
    /// The regression/classification target (channel float type), for the der recompute.
    /// Set on the FIRST `grow_one` (the seam supplies `target` per tree, not at `begin`).
    target_h: Option<Handle>,
    /// The running per-object approx (channel float type), resident + updated ON DEVICE.
    approx_h: Handle,
    /// The running residual gradient feeding the next tree (resident). Set on first grow.
    der1_h: Option<Handle>,

    // --- Frozen per-fit configuration ---
    num_words: usize,
    n: usize,
    n_bins: usize,
    /// The (possibly PADDED) partition-histogram line width the resident fill dispatches
    /// ({32,64,128,256}; == `n_bins` when it is already a dispatched width). Only the
    /// oblivious resident grow reads it; the nonsym/Region/CTR paths keep the ACTUAL
    /// `n_bins`.
    n_bins_line: usize,
    n_features: usize,
    /// SPEC-OH-22/24: the float/one-hot boundary of the CONCATENATED device feature axis.
    /// The resident oblivious grow derives its two scorer pass windows from it —
    /// `[0, n_float)` threshold, `[n_float, n_features)` equality. Equal to `n_features`
    /// on a float-only fit, which makes pass B empty and the scorer byte-unchanged.
    n_float: usize,
    /// SPEC-OH-22: the per-device-feature REAL cardinality, length `n_features`, sized
    /// against the CTR-widened `eff_n_features`. NOT `TCFeature.folds` (the padded line
    /// width) — see the `DeviceTrainConfig::real_folds` doc.
    real_folds: Vec<u32>,
    depth: usize,
    scaled_l2: f64,
    score_fn: u32,
    learning_rate: f64,
    der_kernel: DerBinaryKernel,
    /// The frozen per-fit device config (Phase 12 Plan 01, Open Q2). Stored so the later
    /// Phase-12 waves (grow policy, sampling, exact leaf, CTR) read their knobs from ONE
    /// place without re-threading the `begin` argument list. In Plan 01 only the covered
    /// (default) regime reaches here, so no field is consumed yet.
    #[allow(dead_code)]
    config: DeviceTrainConfig,
    /// GDC-11 (T14): the CTR split-search coordination state — per-column bucket
    /// counts / weight groups, the model-lifetime `group_used` flags (updated as
    /// trees choose CTR splits), the phantom-projection inputs, and the host copy
    /// of the BASE float cindex for the float-partition replay. `Some` iff this is
    /// a covered CTR fit.
    ctr_search: Option<CtrSearchState>,
    /// GDC-09 (T11): the AVERAGING-permutation binarized CTR bin columns (one
    /// `Vec<u32>` per CTR column, object order, bins in `0..n_bins`), read back
    /// once at `begin`. `Some` iff the fit committed to a covered two-permutation
    /// CTR regime. Held OFF the resident cindex deliberately: the split scorer
    /// only sees the packed cindex, so these columns are structurally unreadable
    /// by split search — they feed ONLY the leaf-value gather (GDC-10). The
    /// index-aligned STRUCTURE columns occupy the cindex tail
    /// (`n_features - ctr_averaging_bins.len() ..`).
    ctr_averaging_bins: Option<Vec<Vec<u32>>>,
    /// The per-fit non-symmetric grow state (Phase 12 Plan 03). `Some` iff the fit committed
    /// to a Depthwise / Lossguide device grow — [`Self::grow_one`] then dispatches to the
    /// host-driven [`grow_nonsym_tree`] instead of the resident oblivious loop. `None` for the
    /// oblivious / symmetric path (byte-unchanged, D-04).
    nonsym: Option<NonsymState>,
    /// The per-fit Exact-leaf state (Phase 12 Plan 05, GPUT-19). `Some` iff the fit committed
    /// to a SymmetricTree oblivious grow with device Exact leaves (covered quantile-family
    /// loss + `exact_leaf`). `None` for the Newton/default path (byte-unchanged, D-04).
    exact_leaf: Option<ExactLeafState>,
    /// The per-fit bootstrap state (Phase 12 Plan 06, GPUT-09). `Some` iff the fit committed to a
    /// covered oblivious grow with a non-`No` `bootstrap_type` — `grow_one` then draws the
    /// device-resident sample per tree and folds it into the resident weight. `None` for the
    /// no-subsampling default (byte-unchanged, D-04).
    bootstrap: Option<BootstrapState>,
    /// The per-fit MVS state (Phase 12 Plan 07, GPUT-17). `Some` iff the fit committed to a covered
    /// oblivious grow with `bootstrap_type == Mvs` — `grow_one` then draws the device-resident MVS
    /// sample (per-block threshold + reweight over the resident derivatives) and folds it into the
    /// resident weight. Mutually exclusive with [`Self::bootstrap`] (distinct `bootstrap_type`).
    mvs: Option<MvsState>,
    /// The per-fit Region-grow state (Phase 12 Plan 04, GPUT-18). `Some` iff the fit committed to
    /// a `grow_policy=Region` device grow — [`Self::grow_one`] then dispatches to the host-driven
    /// [`grow_region_tree`] (a walk-until-diverge PATH, `MaxLeaves = max_depth + 1`) instead of
    /// the resident oblivious loop / non-sym node graph. `None` for every other grow policy.
    region: Option<RegionState>,
    /// The per-fit pairwise state (Phase 13 Plan 01, GPUT-11). `Some` iff the fit committed to a
    /// covered pairwise-scoring device path; `None` for every pointwise path (byte-unchanged,
    /// D-04). Carries the coverage DECISION + regularization priors the Plan-02 grow wiring
    /// consumes (the per-tree pair/group descriptor seam lands in Plan 02, so no covered-pairwise
    /// session is constructed yet — the field is the landed structural seam, like `config`).
    #[allow(dead_code)]
    pairwise: Option<PairwiseState>,
    /// The per-fit ranking state (Phase 13 Plan 04, GPUT-22). `Some` iff the fit committed to a
    /// covered deterministic query objective (QueryRMSE / QuerySoftMax); `None` for every pointwise
    /// / pairwise path (byte-unchanged, D-04). Carries the coverage DECISION the ranking der driver
    /// consumes (the per-tree query-descriptor grow seam is a forward dependency, so no covered-
    /// ranking session is constructed yet — the field is the landed structural seam, like `pairwise`
    /// / `config`). QueryCrossEntropy is INDEPENDENTLY deferred (Open Q3) and never stored here.
    #[allow(dead_code)]
    ranking: Option<RankingState>,
    /// The per-fit multi-output state (Phase 13 Plan 07, GPUT-12). `Some` iff the fit committed to a
    /// covered multi-output loss (MultiClass / OneVsAll / MultiLogloss / MultiCrossEntropy /
    /// RMSEWithUncertainty); `None` for every scalar / pairwise / ranking path (byte-unchanged,
    /// D-04). Carries the coverage DECISION the block-leaf driver consumes (the per-tree shared
    /// multi-dim grow seam is a forward dependency, so no covered-multi-output session is constructed
    /// yet — the field is the landed structural seam, like `pairwise` / `ranking` / `config`).
    #[allow(dead_code)]
    multiclass: Option<MulticlassState>,
    /// The per-fit ordered-boosting state (Phase 13 Plan 08, GPUT-13). `Some` iff the fit committed
    /// to a covered ordered-boosting config (a covered simple-approximant loss over the historical
    /// per-permutation trajectory); `None` for every Plain / pairwise / ranking / multi-output path
    /// (byte-unchanged, D-04). Carries the coverage DECISION the ordered trajectory driver consumes
    /// (the per-tree ordered permutation-descriptor grow seam is a forward dependency, so no
    /// covered-ordered session is constructed yet — the field is the landed structural seam, like
    /// `pairwise` / `ranking` / `multiclass` / `config`).
    #[allow(dead_code)]
    ordered: Option<OrderedState>,
    /// FPP-20 (T23): the per-fit ordered descriptor, `Some` exactly when [`Self::ordered`] is.
    /// `perm_h` is the learn permutation resident on device — it drives the per-segment PREFIX
    /// fills ONLY; routing and the leaf-value reduce stay on the identity `indices_h`.
    ordered_perm_h: Option<Handle>,
    ordered_segment_tail_finish: Vec<usize>,
    ordered_segment_scaled_l2: Vec<f64>,
    /// The per-fit Langevin/SGLB state (Phase 13 Plan 09, GPUT-20). `Some` iff the fit committed to a
    /// covered Langevin config (a covered pointwise der loss with the seeded-Gaussian noise layered
    /// on the resident der); `None` for every non-Langevin path AND for every `*Pairwise` + Langevin
    /// config (Langevin unsupported on the pairwise oracle, A4 → CPU fallback). Carries the coverage
    /// DECISION the AddLangevinNoise driver consumes (the noise coefficient / per-tree grow seam is a
    /// forward dependency, so no covered-Langevin session is constructed yet — the field is the landed
    /// structural seam, like `pairwise` / `ranking` / `multiclass` / `ordered` / `config`).
    #[allow(dead_code)]
    langevin: Option<LangevinState>,
}

/// Map a host [`EScoreFunction`] to the device score-calcer selector, or `None` if the score
/// function has no device arm (→ the session declines, CPU fallback). Cosine is the catboost
/// CPU default and the depth-1 device default (GPUT-08).
fn map_score_fn(score_function: EScoreFunction) -> Option<u32> {
    match score_function {
        EScoreFunction::Cosine => Some(SCORE_FN_COSINE),
        EScoreFunction::L2 => Some(SCORE_FN_L2),
        EScoreFunction::SolarL2 => Some(SCORE_FN_SOLAR_L2),
        EScoreFunction::LOOL2 => Some(SCORE_FN_LOO_L2),
        EScoreFunction::SatL2 => Some(SCORE_FN_SAT_L2),
        // The Newton (der2-weighted) score functions are GPU-only upstream and have no
        // depth-1 MVP device arm here — decline to the CPU path (D-04), never a wrong score.
        EScoreFunction::NewtonL2 | EScoreFunction::NewtonCosine => None,
    }
}

/// Round a quantized bin count UP to the next partition-histogram line width the resident
/// fill dispatches (`1 << bits`, bits 5..=8 → {32,64,128,256}), or `None` for a >8-bit
/// quantization (n_bins > 256 → CPU fallback, D-04). The padding cells (`n_bins..width`)
/// stay zero in every histogram and their phantom borders are excluded from the split
/// argmin, so padding is score-invariant (see `GpuTrainSession::begin`).
fn pad_hist_line_bins(n_bins: usize) -> Option<usize> {
    match n_bins {
        1..=32 => Some(32),
        33..=64 => Some(64),
        65..=128 => Some(128),
        129..=256 => Some(256),
        _ => None,
    }
}

/// Map a host [`Loss`] to the resident der-seam kernel, or `None` if the loss has no device
/// der arm in the covered set (RMSE / Logloss / CrossEntropy). CrossEntropy shares Logloss's
/// sigmoid-gradient kernel exactly (D-09).
fn map_der_kernel(loss: &Loss) -> Option<DerBinaryKernel> {
    match *loss {
        Loss::Rmse => Some(DerBinaryKernel::RmseGradient),
        Loss::Logloss | Loss::CrossEntropy => Some(DerBinaryKernel::LoglossGradient),
        _ => None,
    }
}

/// The device leaf-estimation method (Phase 12 Plan 05, GPUT-19, D-09). `Newton` is the
/// default closed-form (`calc_average` / der2) path, byte-unchanged. `Exact` is the device
/// weighted-quantile ORDER STATISTIC for the Quantile/MAE/MAPE family — DISTINCT from Newton
/// (`g/(h+ε)`), reproducing `cb-compute/src/leaf.rs::exact_leaf_delta` on device (Pitfall 6).
/// `mape` selects the `weightsWithTargets[i] = weight_i/max(1,|target_i|)` divisor (A4).
#[derive(Debug, Clone, Copy, PartialEq)]
enum DeviceLeafMethod {
    Newton,
    Exact { alpha: f64, delta: f64, mape: bool },
}

/// The exact-leaf gate arm (`map_leaf_method`) — mirrors the `map_score_fn` / `map_der_kernel`
/// / `map_grow_policy` `Option`-returning family-gated template (Pattern A). Returns:
/// - `Some(Newton)` when exact-leaf is NOT requested → the default path, unchanged (D-04).
/// - `Some(Exact{..})` when `config.exact_leaf` is set AND the loss is in the covered
///   quantile family (MAE / Quantile / MAPE, A4) → route the leaf VALUES to the device Exact
///   order statistic.
/// - `None` when exact-leaf is requested for a loss OUTSIDE the quantile family → decline to
///   the CPU path (the prohibition: uncovered stays `Ok(None)`, never a wrong device result).
///
/// α/δ come from the loss's own params for [`Loss::Quantile`], else the config's
/// `quantile_alpha`/`quantile_delta` (whose defaults `0.5`/`1e-6` are the MAE / MAPE median).
fn map_leaf_method(config: &DeviceTrainConfig, loss: &Loss) -> Option<DeviceLeafMethod> {
    if !config.exact_leaf {
        return Some(DeviceLeafMethod::Newton);
    }
    match *loss {
        Loss::Mae => Some(DeviceLeafMethod::Exact {
            alpha: config.quantile_alpha,
            delta: config.quantile_delta,
            mape: false,
        }),
        Loss::Quantile { alpha, delta } => Some(DeviceLeafMethod::Exact {
            alpha,
            delta,
            mape: false,
        }),
        Loss::Mape => Some(DeviceLeafMethod::Exact {
            alpha: config.quantile_alpha,
            delta: config.quantile_delta,
            mape: true,
        }),
        // Exact leaf requested for a non-quantile loss → decline (never a wrong device leaf).
        _ => None,
    }
}

/// The bins input channel for [`GpuTrainSession::begin_inner`] (QPACK-01): either the
/// host-quantized feature-major bin matrix (the pre-existing path, every coverage arm),
/// or the raw f32 float columns + per-feature borders — the session then quantizes AND
/// packs the cindex ON DEVICE and the host bin matrix never exists (float-only fits).
#[derive(Clone, Copy)]
pub(crate) enum BinsChannel<'a> {
    /// Host-quantized feature-major bins (`cindex[feature * n + obj]`, length
    /// `n_features * n`).
    Host(&'a [u32]),
    /// Raw float columns (each length `n`) + per-feature borders (each ascending and
    /// f32-exact — they are `f64::from(f32)` midpoints by construction).
    RawFloat {
        columns: &'a [Vec<f32>],
        borders: &'a [Vec<f64>],
    },
}

impl BinsChannel<'_> {
    /// The host bin matrix, when this channel carries one (the arms that keep host bin
    /// copies — CTR augmentation, non-symmetric / Region grow state — require it).
    fn host_bins(&self) -> Option<&[u32]> {
        match *self {
            BinsChannel::Host(b) => Some(b),
            BinsChannel::RawFloat { .. } => None,
        }
    }
}

impl GpuTrainSession {
    /// Open a device-resident training session, running the coverage gate (D-10-02). Returns
    /// `Ok(None)` when the config is NOT covered (depth==0, non-RMSE/Logloss, non-Plain,
    /// fold_count>1, or an unsupported score function) so the caller falls back to the CPU
    /// path (D-04). When covered, it validates the quantized bins host-side, packs the
    /// cindex (10-06), and uploads ALL resident handles ONCE onto one client, initialising
    /// the running approx to all-zero (the RMSE-from-zero MVP; the target/der1 are set on the
    /// first `grow_one`, since the seam supplies `target` per tree).
    ///
    /// `bins_feature_major` is the quantized bin matrix (`cindex[feature * n + obj]`, length
    /// `n_features * n`); `weight` the per-object weight (length `n`); `scaled_l2` the
    /// per-tree `scale_l2_reg` output. Object indices default to the identity `0..n` (the
    /// whole-dataset root order). No `unwrap`/`expect`/`panic`/indexing (workspace lints +
    /// D-13); never reads a 0-len handle.
    #[allow(clippy::too_many_arguments)]
    pub fn begin(
        loss: &Loss,
        depth: usize,
        boosting_type_is_plain: bool,
        fold_count: usize,
        score_function: EScoreFunction,
        bins_feature_major: &[u32],
        weight: &[f64],
        n: usize,
        n_features: usize,
        n_bins: usize,
        learning_rate: f64,
        scaled_l2: f64,
        config: &DeviceTrainConfig,
    ) -> CbResult<Option<Self>> {
        Self::begin_inner(
            loss,
            depth,
            boosting_type_is_plain,
            fold_count,
            score_function,
            BinsChannel::Host(bins_feature_major),
            weight,
            n,
            n_features,
            n_bins,
            learning_rate,
            scaled_l2,
            config,
        )
    }

    /// [`Self::begin`] over the RAW float channel (QPACK-01): the session quantizes AND
    /// packs the cindex ON DEVICE from the f32 columns + per-feature borders — the
    /// host-side bin matrix never exists. Coverage is a strict subset of the host
    /// channel's: any host-bins-dependent arm (CTR / one-hot / non-symmetric / Region)
    /// or a border set that does not round-trip f64→f32→f64 exactly declines with
    /// `Ok(None)`, and the caller retries through the host-quantize channel.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn begin_raw(
        loss: &Loss,
        depth: usize,
        boosting_type_is_plain: bool,
        fold_count: usize,
        score_function: EScoreFunction,
        columns: &[Vec<f32>],
        borders: &[Vec<f64>],
        weight: &[f64],
        n: usize,
        n_features: usize,
        n_bins: usize,
        learning_rate: f64,
        scaled_l2: f64,
        config: &DeviceTrainConfig,
    ) -> CbResult<Option<Self>> {
        Self::begin_inner(
            loss,
            depth,
            boosting_type_is_plain,
            fold_count,
            score_function,
            BinsChannel::RawFloat { columns, borders },
            weight,
            n,
            n_features,
            n_bins,
            learning_rate,
            scaled_l2,
            config,
        )
    }

    /// The one shared implementation behind [`Self::begin`] / [`Self::begin_raw`] —
    /// identical gates and resident state; only the bins CHANNEL differs (see
    /// [`BinsChannel`]).
    #[allow(clippy::too_many_arguments)]
    fn begin_inner(
        loss: &Loss,
        depth: usize,
        boosting_type_is_plain: bool,
        fold_count: usize,
        score_function: EScoreFunction,
        bins: BinsChannel<'_>,
        weight: &[f64],
        n: usize,
        n_features: usize,
        n_bins: usize,
        learning_rate: f64,
        scaled_l2: f64,
        config: &DeviceTrainConfig,
    ) -> CbResult<Option<Self>> {
        // SPD-03 sub-attribution: begin/begin-raw cost ~1.2 s on a real P100 with no
        // per-stage visibility (FINDINGS §2.2). Lap the begin into validate / cindex /
        // uploads+rest; cold when CB_GPU_PROF is unset (three Instant reads, no prints).
        let begin_prof = crate::gpu_runtime::gpu_prof_enabled();
        let begin_t0 = std::time::Instant::now();
        // --- Coverage gate (D-10-02): classification lives where the session is created. ---
        // The device path grows a depth>=1 Plain oblivious tree over a single fold with an
        // RMSE/Logloss loss and a supported score function; ANYTHING else declines to CPU.
        //
        // Phase 12 Plan 01 (GPUT-18, A3 gap): the former `depth != 1` force-decline is GONE —
        // depth>1 is DEVICE-COVERED via the already-shipped Phase-11 partition-aware substrate
        // (`grow_oblivious_tree_resident` loops `0..depth`, keying each level's fill on the
        // resident `leaf_of` + the per-active-leaf score/argmin). Only the
        // Plain/fold_count==1/covered-loss/score/n_bins guards remain; every still-uncovered
        // config returns `Ok(None)` → the byte-unchanged CPU grower (D-10-01 all-or-nothing).
        // Phase 13 Plan 08 (GPUT-13): the ordered-boosting coverage gate. Ordered boosting
        // (`EBoostingType::Ordered`, `!boosting_type_is_plain`) keeps a per-permutation HISTORICAL
        // approx trajectory (the anti-leakage body/tail approximant — a TAIL row is estimated from
        // the BODY prefix plus only the tail rows that precede it in the learn permutation; body rows
        // keep delta 0) that the device `crate::gpu_runtime::ordered` driver reproduces
        // device-resident across iterations, self-oracled against the frozen CPU
        // `ordered_approx_delta_simple` at ε=1e-4. `map_ordered_coverage` returns `Some(OrderedState)`
        // for a covered ordered config, `None` otherwise. The ordered trajectory driver + self-oracle
        // land THIS plan; the per-tree ordered permutation-descriptor grow seam (the
        // `Runtime::grow_tree_on_device` seam carries only scalar `approx`/`target` today, not the
        // learn-order permutation + body/tail boundary an ordered grow needs) is a forward
        // dependency, so BOTH the covered and uncovered ordered branches decline to the
        // byte-unchanged CPU grower (D-04 no-regression) — NEVER a fabricated Plain (leakage-prone)
        // pointwise grow on an ordered fit (the pairwise / ranking / multiclass gate precedent).
        // FPP-20 (T23): the ordered arm no longer declines unconditionally. A covered ordered
        // config that ALSO carries the per-fit `DeviceOrderedConfig` descriptor (the learn
        // permutation + the body/tail segment table) now reaches the device, where
        // `grow_oblivious_tree_ordered_resident` grows the STRUCTURE from the segment-summed
        // score and takes Plain-identical leaf values — which is what upstream does
        // (`cb-train`'s Ordered arm: "leaf values are Plain-identical; only the split scoring
        // differs").
        //
        // Anything else still returns `Ok(None)` → the byte-unchanged CPU grower, never a
        // fabricated Plain (leakage-prone) pointwise grow on an ordered fit. Note the
        // descriptor requirement is a genuine guard, not a formality: `map_ordered_coverage`
        // says the PARAMS are covered, while the descriptor says the host actually computed
        // the fold segmentation. Admitting the first without the second would grow an ordered
        // tree with no segments.
        let ordered_state = if boosting_type_is_plain {
            None
        } else {
            match map_ordered_coverage(loss, config, depth, fold_count) {
                Some(st) if config.ordered.is_some() => Some(st),
                _ => return Ok(None),
            }
        };
        if depth == 0 || fold_count != 1 {
            return Ok(None);
        }
        // Phase 13 Plan 01 (GPUT-11): the pairwise coverage gate. A `*Pairwise` loss
        // (`is_pairwise_scoring`) solves its leaf VALUES via the SPD pairwise system, NOT the
        // pointwise Gradient/Newton estimator — a fundamentally different grow. `map_pairwise_coverage`
        // returns `Some(PairwiseState)` for a covered pairwise config (proven by the
        // `pairwise_deriv` self-oracle), `None` otherwise. The device pairwise histogram
        // (Phase-7.4 reuse) + the per-leaf `MakePairwise/PointwiseDerivatives` matrix ASSEMBLY
        // ([`crate::gpu_runtime::launch_pairwise_assemble_system_into`]) land THIS plan; the batched
        // Cholesky SOLVE + the per-tree pair/group descriptor seam (the `Runtime::grow_tree_on_device`
        // seam carries only `approx`/`target` today) land in Plan 02 (GPUT-21). Until Plan 02 wires
        // the grow, BOTH the covered and uncovered pairwise branches decline to the byte-unchanged
        // CPU grower (D-04 no-regression) — NEVER a fabricated pointwise grow on a pairwise fit.
        if cb_compute::is_pairwise_scoring(loss) {
            match map_pairwise_coverage(
                loss,
                config,
                depth,
                boosting_type_is_plain,
                fold_count,
                n_bins,
                scaled_l2,
            ) {
                // Covered pairwise config: device histogram reuse + per-leaf system assembly are
                // landed + self-oracled this plan; the per-tree grow seam is Plan 02. Decline to CPU.
                Some(_pairwise) => return Ok(None),
                // Uncovered pairwise config → CPU grower (D-10-01 all-or-nothing per family).
                None => return Ok(None),
            }
        }
        // Phase 13 Plan 04 (GPUT-22): the ranking coverage gate. A deterministic query/listwise loss
        // (QueryRMSE / QuerySoftMax) computes its der over the shared Plan-03 query-grouping infra +
        // the `crate::gpu_runtime::ranking` der driver, self-oracled against
        // `cb_compute::calc_ders_for_queries` at ε=1e-4. `map_ranking_coverage` returns
        // `Some(RankingState)` for a covered config, `None` otherwise (QueryCrossEntropy is
        // INDEPENDENTLY deferred — Open Q3 — without disabling the covered arms). The der driver +
        // self-oracle land THIS plan; the per-tree query-descriptor grow seam (the
        // `Runtime::grow_tree_on_device` seam carries only `approx`/`target` today) is a forward
        // dependency, so BOTH the covered and uncovered ranking branches decline to the
        // byte-unchanged CPU grower (D-04 no-regression) — NEVER a fabricated pointwise grow on a
        // ranking fit (the pairwise-gate precedent).
        // Phase 13 Plan 05 (GPUT-22, D-08) EXTENDS this branch to the STOCHASTIC pair (YetiRank /
        // PFound-F). NOTE: `YetiRankPairwise` (the PFound-F leaf path) is ALSO `is_pairwise_scoring`,
        // so it is intercepted by the pairwise branch ABOVE (which likewise declines to CPU, the grow
        // seam being a forward dependency) — its device der driver + self-oracle
        // (`ranking::pfound_f_ders_host`) still land this plan and are exercised directly by the
        // `ranking_stoch_test` self-oracle. YetiRank (pointwise leaf, NOT pairwise-scoring) reaches
        // here and records its ranking coverage decision via `map_ranking_coverage`.
        if is_ranking_loss(loss) {
            match map_ranking_coverage(loss, config, depth, boosting_type_is_plain, fold_count) {
                // Covered ranking config: der driver + self-oracle landed; grow seam is a forward
                // dependency. Decline to CPU (never a fabricated pointwise grow on a ranking fit).
                Some(_ranking) => return Ok(None),
                // Uncovered ranking config → CPU grower (D-10-01 all-or-nothing per family).
                None => return Ok(None),
            }
        }
        // Phase 13 Plan 07 (GPUT-12): the multi-output coverage gate. A multi-output loss (MultiClass
        // softmax / MultiClassOneVsAll / MultiLogloss / MultiCrossEntropy / RMSEWithUncertainty)
        // grows ONE shared tree whose leaf VALUES are a `leaf_count × K` block solved by the Plan-06
        // K-dim Newton block solve (COUPLED softmax vs DIAGONAL separable) — a fundamentally
        // different leaf estimator than the scalar Gradient/Newton path. `map_multiclass_coverage`
        // returns `Some(MulticlassState)` for a covered multi-output config (proven by the
        // `multiclass` block-driver self-oracle), `None` otherwise (MultiQuantile's exact-quantile
        // leaf is Plan 09). The block-leaf driver (`grow_multiclass_block`) + self-oracle land THIS
        // plan; the per-tree SHARED multi-dim grow seam (the `Runtime::grow_tree_on_device` seam
        // carries only scalar `approx`/`target` today, not the `K`-dimensional approx / block leaf)
        // is a forward dependency, so BOTH the covered and uncovered multi-output branches decline to
        // the byte-unchanged CPU grower (D-04 no-regression) — NEVER a fabricated SCALAR pointwise
        // grow (`approx_dim == 1`) on a multi-output fit (the pairwise / ranking gate precedent).
        if crate::gpu_runtime::multiclass::map_multiclass_objective(loss).is_some() {
            match map_multiclass_coverage(loss, config, depth, boosting_type_is_plain, fold_count) {
                // Covered multi-output config: block driver + self-oracle landed; grow seam is a
                // forward dependency. Decline to CPU (never a fabricated scalar grow on a
                // multi-output fit).
                Some(_multiclass) => return Ok(None),
                // Uncovered multi-output config → CPU grower (D-10-01 all-or-nothing per family).
                None => return Ok(None),
            }
        }
        // Phase 13 Plan 09 (GPUT-20): the Langevin/SGLB gate. `map_langevin_coverage` records whether
        // this is a covered Langevin config — a covered pointwise der loss with the seeded-Gaussian
        // noise layered on the resident der (`crate::kernels::langevin::langevin_covered_loss` is false
        // for `is_pairwise_scoring`, so a `*Pairwise` + Langevin config is NOT covered — Langevin is
        // unsupported on the pairwise oracle, A4 — and that config is already declined by the pairwise
        // arm above). There is no device Langevin CONFIG knob yet (the noise coefficient + per-tree
        // grow descriptor ride a forward seam), so — like the pairwise / ranking / multiclass / ordered
        // structural seams — no covered-Langevin session is constructed here; the decision is recorded
        // and a covered pointwise fit proceeds on the byte-unchanged path (the AddLangevinNoise kernel +
        // self-oracle land THIS plan, exercised directly by the langevin self-oracle).
        let _langevin =
            map_langevin_coverage(loss, config, depth, boosting_type_is_plain, fold_count);
        // Phase 12 Plan 03 (GPUT-18): the grow-policy arm. `map_grow_policy` returns the device
        // non-symmetric strategy for Depthwise / Lossguide (flipped ON this plan), or `None` for
        // the oblivious / symmetric path (which is the byte-unchanged Plan-01 resident loop) and
        // for the not-yet-covered Region policy (Plan 04, declines below).
        let nonsym_policy = map_grow_policy(config.grow_policy);
        // Phase 12 Plan 04 (GPUT-18, D-03a): the Region arm. Region is neither the oblivious
        // resident path nor a non-symmetric node graph — it grows a walk-until-diverge PATH
        // (`MaxLeaves = depth + 1`) via the host-driven device scorer. It is intercepted as a
        // THIRD branch below (`map_grow_policy` returns `None` for it, so `region_active` guards
        // the `None` arm from falling through to the SymmetricTree covered-regime gate).
        let region_active = config.grow_policy == DeviceGrowPolicy::Region;

        // Phase 12 Plan 05 (GPUT-19): the exact-leaf gate arm. `map_leaf_method` returns the
        // device leaf method — `Newton` (default, unchanged) or the `Exact` weighted-quantile
        // order statistic when `exact_leaf` is set for a covered quantile-family loss (MAE /
        // Quantile / MAPE, A4). An exact-leaf request for a NON-quantile loss declines to CPU
        // (prohibition: uncovered stays `Ok(None)`, never a wrong device leaf).
        let leaf_method = match map_leaf_method(config, loss) {
            Some(m) => m,
            None => return Ok(None),
        };

        // Phase 12 Plan 06 (GPUT-09): the bootstrap arm. `map_bootstrap_kernel` returns the device
        // draw family for Bernoulli/Bayesian/Poisson (flipped ON this plan), the covered non-draw
        // default for `No`, or a decline for MVS (Plan 07). Only reachable on the oblivious path
        // (the nonsym `family_default` below still requires `bootstrap_type == No`).
        // WR-01 (`WR01-S5`, `[DECISION D4]`): host sampling and device-resident sampling are
        // MUTUALLY EXCLUSIVE. When the caller declares `sample_from_host`, the per-tree sample
        // arrives through `grow_one`'s `sample` argument and this session must NOT open its own
        // `BootstrapState` / `MvsState` — otherwise the tree would be sampled TWICE (once by the
        // host multiplier, once by the device draw). Forcing the arm to `NoDraw` here is what
        // makes that structurally impossible: every downstream construction of the resident
        // sampler states below keys off `bootstrap_arm`, so a single decision point covers them
        // all. `config.bootstrap_type` is still carried, but purely as bookkeeping describing
        // WHICH host sampler ran.
        let bootstrap_arm = if config.sample_from_host {
            BootstrapArm::NoDraw
        } else {
            map_bootstrap_kernel(config.bootstrap_type)
        };

        match nonsym_policy {
            None if region_active => {
                // Phase 12 Plan 04 (GPUT-18): the Region family gate. Region owns only its own
                // knob (`grow_policy=Region`, depth → `MaxLeaves = depth + 1`); every OTHER family
                // flag must still be the covered default (D-10-01 all-or-nothing PER family: no
                // subsampling / MVS / exact leaf / CTR / leaf cap). Otherwise decline to CPU.
                // FPP-13 (T11): Region × HOST sampling is now covered. The former
                // `!config.sample_from_host` exclusion existed because the Region grow path
                // IGNORED the multiplier, so accepting such a config would have silently
                // dropped the sample. FPP-12 gave `grow_region_tree` real SPLIT-SCORING
                // channels, so the sample is now consumed rather than dropped.
                //
                // `mvs_lambda` is deliberately not required under host sampling: λ lives
                // host-side inside `cb_train::bootstrap`, so the device field is inert
                // bookkeeping (the same rule the oblivious `host_sample_covered` arm uses).
                // Poisson is absent BY DESIGN — it is device-resident and only the
                // oblivious arm opens the resident sampler.
                let sampling_covered = if config.sample_from_host {
                    matches!(
                        config.bootstrap_type,
                        DeviceBootstrapType::Bayesian
                            | DeviceBootstrapType::Bernoulli
                            | DeviceBootstrapType::Mvs
                    )
                } else {
                    config.bootstrap_type == DeviceBootstrapType::No && config.mvs_lambda.is_none()
                };
                let family_default = sampling_covered
                    && !config.exact_leaf
                    && config.ctr.is_none()
                    && config.max_leaves.is_none();
                if !family_default {
                    return Ok(None);
                }
            }
            None => {
                // Region is intercepted above (`region_active`). SymmetricTree
                // rides the Plan-01 covered-regime gate, EXTENDED (Plan 05) to also admit the
                // exact-leaf quantile-family regime, and (Plan 06) the bootstrap regime (D-10-01
                // all-or-nothing: any OTHER non-default family flag still routes to the CPU grower).
                if config.grow_policy != DeviceGrowPolicy::SymmetricTree {
                    return Ok(None);
                }
                // MVS with NO caller-pinned λ is not covered (the iter-0 `mean(|der|)^2` auto-λ
                // needs the resident der, MVP-deferred) — decline explicitly so it falls to CPU.
                if bootstrap_arm == BootstrapArm::Mvs && config.mvs_lambda.is_none() {
                    return Ok(None);
                }
                // The exact-leaf regime is covered when ONLY `exact_leaf` (+ its α/δ) is
                // non-default (every other family flag still the covered default).
                let exact_covered = matches!(leaf_method, DeviceLeafMethod::Exact { .. })
                    && config.bootstrap_type == DeviceBootstrapType::No
                    && config.mvs_lambda.is_none()
                    && config.ctr.is_none()
                    && config.max_leaves.is_none();
                // The bootstrap regime is covered when ONLY `bootstrap_type` (+ its rate/seed) is
                // non-default (Newton leaf, symmetric, single fold, no MVS/exact/CTR/leaf-cap).
                let bootstrap_covered = matches!(bootstrap_arm, BootstrapArm::Device(_))
                    && !config.exact_leaf
                    && config.mvs_lambda.is_none()
                    && config.ctr.is_none()
                    && config.max_leaves.is_none();
                // Phase 12 Plan 07 (GPUT-17): the MVS regime is covered when ONLY `bootstrap_type ==
                // Mvs` (+ its rate/seed/λ) is non-default — the caller pins `mvs_lambda` (checked
                // above), and every OTHER family flag is the covered default (Newton leaf, symmetric,
                // single fold, no other-bootstrap/exact/CTR/leaf-cap). D-10-01 all-or-nothing PER
                // family.
                let mvs_covered = bootstrap_arm == BootstrapArm::Mvs
                    && config.mvs_lambda.is_some()
                    && !config.exact_leaf
                    && config.ctr.is_none()
                    && config.max_leaves.is_none();
                // Phase 12 Plan 08 (GPUT-10): the CTR regime is covered when ONLY the CTR config
                // (single-permutation, n_bins-binarized columns) is non-default — every other
                // family flag still the covered default (Newton leaf, symmetric, single fold, no
                // bootstrap/MVS/exact/leaf-cap). D-10-01 all-or-nothing PER family.
                let ctr_is_covered = ctr_covered(config, n, n_bins)
                    && matches!(bootstrap_arm, BootstrapArm::NoDraw)
                    && !config.exact_leaf
                    && config.mvs_lambda.is_none()
                    && config.max_leaves.is_none()
                    // WR-01: CTR × host-sampling is OUT of scope (SPEC §2). Excluded here so a
                    // host sample can never be silently applied to a CTR fit — `bootstrap_arm`
                    // is forced to `NoDraw` under host sampling, which would otherwise let such
                    // a config ride the CTR arm.
                    && !config.sample_from_host;
                // WR-01 (`WR01-S9`): the HOST-SAMPLED oblivious regime. Covered when the caller
                // declares `sample_from_host` for one of the three parity-target bootstrap types
                // and every OTHER family flag is the covered default. `mvs_lambda` is deliberately
                // NOT required (and NOT forbidden): under host sampling λ lives on the host inside
                // `cb_train::bootstrap`, so the device-side field is inert bookkeeping.
                // Poisson is absent BY DESIGN — it has no CPU-semantics parity target and is
                // rejected up front on every backend (SPEC §8 / `WR01-S16`).
                let host_sample_covered = config.sample_from_host
                    && matches!(
                        config.bootstrap_type,
                        DeviceBootstrapType::Bayesian
                            | DeviceBootstrapType::Bernoulli
                            | DeviceBootstrapType::Mvs
                    )
                    && !config.exact_leaf
                    && config.ctr.is_none()
                    && config.max_leaves.is_none();
                if !config.is_covered_regime()
                    && !exact_covered
                    && !bootstrap_covered
                    && !ctr_is_covered
                    && !mvs_covered
                    && !host_sample_covered
                {
                    return Ok(None);
                }
            }
            Some(_) => {
                // Depthwise / Lossguide: every OTHER family flag must still be the default
                // covered regime (no subsampling / MVS / exact leaf / CTR). Only `grow_policy`
                // and `max_leaves` (the Lossguide cap) may be non-default — those are THIS
                // family's own knobs (D-10-01 all-or-nothing PER family).
                // FPP-13 (T11): non-symmetric × HOST sampling is now covered, for the same
                // reason as the Region arm above — FPP-12 gave `grow_nonsym_tree` real
                // SPLIT-SCORING channels, so the multiplier is consumed, not dropped.
                // `max_leaves` stays permitted here: it is this family's own knob.
                let sampling_covered = if config.sample_from_host {
                    matches!(
                        config.bootstrap_type,
                        DeviceBootstrapType::Bayesian
                            | DeviceBootstrapType::Bernoulli
                            | DeviceBootstrapType::Mvs
                    )
                } else {
                    config.bootstrap_type == DeviceBootstrapType::No && config.mvs_lambda.is_none()
                };
                let family_default = sampling_covered && !config.exact_leaf && config.ctr.is_none();
                if !family_default {
                    return Ok(None);
                }
            }
        }
        // For the exact-leaf oblivious grow the STRUCTURE der is the RMSE residual der (the MVP
        // structural der — the split histogram is driven by `target - approx`; the leaf VALUES
        // are OVERWRITTEN by the device Exact order statistic in `grow_one`). Upstream
        // quantile-der split parity + the full-tree Kaggle oracle are the Plan-09 sign-off; the
        // leaf-VALUE numerics are locked ≤1e-4 by the `kernels::exact_quantile` self-oracle.
        // Otherwise (Newton path) the covered der seam (RMSE / Logloss); a non-covered loss
        // declines. Exact is only reachable on the oblivious path (nonsym declined exact above).
        let der_kernel = match leaf_method {
            DeviceLeafMethod::Exact { .. } => DerBinaryKernel::RmseGradient,
            DeviceLeafMethod::Newton => match map_der_kernel(loss) {
                Some(k) => k,
                None => return Ok(None),
            },
        };
        let score_fn = match map_score_fn(score_function) {
            Some(s) => s,
            None => return Ok(None),
        };

        // Degenerate dimensions decline (an empty problem has nothing to grow on device).
        if n == 0 || n_features == 0 || n_bins == 0 {
            return Ok(None);
        }

        // The resident oblivious partition-histogram fill dispatches only the non-binary
        // {32,64,128,256} line widths (`1 << bits`, bits 5..=8). Any OTHER `n_bins` — e.g. the
        // real-world `border_count=32` → 33 bins, or the CatBoost default 254 borders → 255
        // bins — is handled by PADDING the histogram LINE width up to the next dispatched
        // family width (`n_bins_line`): the padding cells stay zero (they contribute nothing
        // to any left/right sum) and their phantom borders are excluded from the split argmin
        // (`n_bins_used` in `find_optimal_split_partition_kernel`), so the scored candidate
        // set — and therefore the chosen splits — stay bit-identical to the unpadded CPU
        // enumeration. Before this padding, every non-family width silently declined to the
        // CPU grower here, which made the device path unreachable from any real `.fit()`
        // (the SILENT-CPU-FALLBACK root cause of the 2026-07 GPU-speed investigation).
        // Only `n_bins > 256` (a >8-bit quantization) still declines (D-04).
        // The non-symmetric (Plan 03) / Region (Plan 04) grows score via the whole-subset
        // `pointwise_hist2` path per node, which keeps its own dispatch — skip for them.
        let n_bins_line = if nonsym_policy.is_none() && !region_active {
            match pad_hist_line_bins(n_bins) {
                Some(w) => w,
                None => return Ok(None),
            }
        } else {
            n_bins
        };

        // --- QPACK-01: raw-channel coverage. The raw float channel supports exactly the
        // arms that never touch host bins after packing. Everything else — CTR (augments
        // the host bin matrix + keeps `float_bins`), one-hot (per-column equality
        // semantics over PerfectHash bins), non-symmetric / Region (keep host bin copies
        // in their grow state) — declines so the caller retries through the
        // host-quantize channel, which supports them all. NEVER a wrong device result.
        if matches!(bins, BinsChannel::RawFloat { .. })
            && (nonsym_policy.is_some()
                || region_active
                || config.ctr.is_some()
                || config.has_one_hot())
        {
            return Ok(None);
        }

        // --- Host-side validation (V5): the resident grow skips per-tree guards, so validate
        // the value ranges ONCE here (T-10-18 residency + the histogram value-range contract).
        if weight.len() != n {
            return Err(CbError::LengthMismatch {
                column: "weight".to_owned(),
                expected: n,
                actual: weight.len(),
            });
        }
        match bins {
            BinsChannel::Host(bins_feature_major) => {
                let cindex_stride = n_features.checked_mul(n).ok_or_else(|| {
                    CbError::OutOfRange(format!(
                        "n_features ({n_features}) * n ({n}) overflows usize (cindex stride)"
                    ))
                })?;
                if bins_feature_major.len() != cindex_stride {
                    return Err(CbError::LengthMismatch {
                        column: "bins_feature_major".to_owned(),
                        expected: cindex_stride,
                        actual: bins_feature_major.len(),
                    });
                }
                // Every quantized bin must fit the dispatched line size (`n_bins`); a value >=
                // n_bins would write bin_sums out of bounds in the non-binary fill (which does
                // not mask). Parallel scan (round-3 perf: this is an n*n_features-cell sweep on
                // the hot begin path); `find_first` keeps the FIRST offender in slice order, so
                // the surfaced error is byte-identical to the serial `find`.
                if let Some(&bad) = bins_feature_major
                    .par_iter()
                    .find_first(|&&b| (b as usize) >= n_bins)
                {
                    return Err(CbError::OutOfRange(format!(
                        "cindex bin value {bad} >= n_bins ({n_bins}); would write bin_sums out \
                         of bounds"
                    )));
                }
            }
            BinsChannel::RawFloat { columns, borders } => {
                // The raw channel is float-only, so the device axis IS the column list.
                if columns.len() != n_features || borders.len() != n_features {
                    return Err(CbError::LengthMismatch {
                        column: "raw float columns/borders".to_owned(),
                        expected: n_features,
                        actual: columns.len().min(borders.len()),
                    });
                }
                for col in columns {
                    if col.len() != n {
                        return Err(CbError::LengthMismatch {
                            column: "raw float column".to_owned(),
                            expected: n,
                            actual: col.len(),
                        });
                    }
                }
                for feature_borders in borders {
                    // The device bin is `#{k : v > b_k}` <= borders.len(), so the bin
                    // range check reduces to the borders-vs-n_bins bound (no O(n·nf)
                    // scan needed — the kernel's bins are range-bounded by construction).
                    if feature_borders.len() + 1 > n_bins {
                        return Err(CbError::OutOfRange(format!(
                            "raw float channel: {} borders + 1 exceeds n_bins ({n_bins})",
                            feature_borders.len()
                        )));
                    }
                    // The kernel compares in f32. That is bit-equivalent to the host's
                    // f64 `partition_point` ONLY when every border round-trips
                    // f64→f32→f64 exactly (true by construction — borders are f32
                    // midpoints). A border that does not round-trip cannot be honoured
                    // bit-exactly on device → decline to the host-quantize channel.
                    let roundtrips = feature_borders
                        .iter()
                        .all(|&b| f64::from(b as f32) == b && !b.is_nan());
                    if !roundtrips {
                        return Ok(None);
                    }
                }
            }
        }

        let begin_validate_ms = begin_t0.elapsed().as_secs_f64() * 1e3;

        // SPD-03: a REAL fit is about to use the device — tell the background
        // warm-up to stop compiling lower-priority variants (each further warm-up
        // compile would only queue-block this fit's launches). No-op on the
        // warm-up thread itself.
        crate::gpu_runtime::warmup::real_fit_reached_device();

        // --- One client owns every handle for the whole fit (Pitfall 3). ---
        let device = <SelectedRuntime as cubecl::Runtime>::Device::default();
        let client = <SelectedRuntime as cubecl::Runtime>::client(&device);

        // Phase 12 Plan 08 (GPUT-10): the CTR arm. When a single-permutation CTR config is covered
        // (`ctr_covered` confirmed the shape invariants at the gate), accumulate the ordered
        // read-before-increment target statistic for each CTR column ON device (resident across the
        // permutation, D-06), binarize the CTR VALUES into ADDITIONAL cindex columns on device, and
        // APPEND them to the feature-major bin matrix (each binarized to `n_bins` buckets, so the
        // uniform-`n_bins` resident histogram consumes them like any plain feature). The CTR VALUES
        // never touch the host — only the final integer bin columns are host-packed (the A2 cindex
        // discipline). The full-tree grow numerics over the augmented cindex are the Kaggle CUDA
        // sign-off (Plan 09); GPUT-10 stays Pending until then.
        let ctr_is_covered = nonsym_policy.is_none()
            && !region_active
            && ctr_covered(config, n, n_bins)
            && bootstrap_arm == BootstrapArm::NoDraw
            && !config.exact_leaf
            && config.mvs_lambda.is_none()
            && config.max_leaves.is_none()
            // WR-01: mirrors the gate's CTR arm — host sampling forces `bootstrap_arm` to
            // `NoDraw`, so without this the augmented-CTR bins would be built for a config the
            // gate already declined. Keep the two conditions in lockstep.
            && !config.sample_from_host;
        // Round-3 perf: the non-CTR path BORROWS the caller's bins (no n*n_features-cell
        // copy on the hot begin path); only the CTR arm materializes an augmented owned
        // buffer. `Cow` keeps both arms feeding the SAME pack below.
        // GDC-09: the covered CTR fit materializes BOTH permutations. The STRUCTURE
        // columns join the resident cindex (split search reads them like any plain
        // feature); the AVERAGING columns are held SEPARATELY host-side
        // (`ctr_averaging_bins`) so the split scorer structurally cannot read them —
        // they exist only for the leaf-value gather (GDC-10).
        let mut ctr_averaging_bins: Option<Vec<Vec<u32>>> = None;
        let mut ctr_search: Option<CtrSearchState> = None;
        // QPACK-01: `eff_bins` exists only on the HOST channel (`None` = the raw channel,
        // which already declined every arm that would read host bins). The raw arm's
        // `bins_feature_major` binding below is an empty slice feeding the two CTR-only
        // uses inside the covered-CTR arm, which the raw channel never reaches.
        let bins_feature_major: &[u32] = bins.host_bins().unwrap_or(&[]);
        let raw_channel = bins.host_bins().is_none();
        let (eff_bins, eff_n_features): (std::borrow::Cow<'_, [u32]>, usize) = if raw_channel {
            (std::borrow::Cow::Borrowed(&[][..]), n_features)
        } else if ctr_is_covered {
            if let Some(ctr) = config.ctr.as_ref() {
                let ctr_columns = build_ctr_cindex_columns(
                    &client,
                    &ctr.permutation,
                    &ctr.target_class,
                    &ctr.columns,
                    n,
                )?;
                if let Some(avg) = ctr.averaging.as_ref() {
                    ctr_averaging_bins = Some(build_ctr_cindex_columns(
                        &client,
                        &avg.permutation,
                        &avg.target_class,
                        &avg.columns,
                        n,
                    )?);
                }
                // GDC-11: the split-search coordination state. `bucket_count == 0`
                // falls back to the column's own observed distinct-bucket count.
                //
                // DCTR-20 / T17: the former justification for reading only
                // `member_bins.first()` here — "(single-member columns; the gate
                // admits only simple projections)" — is DELETED, not amended: T19 has
                // now dropped the cb-train gate's arity conjunct, which makes it
                // false outright, and it was already false for the committed test corpus
                // (`session_depth_gt1_test.rs:630` is a 2-member combination whose
                // `bucket_count` defaults to `0`). Taking member 0's cardinality for a
                // combination UNDER-counts the projection, which inflates every OTHER
                // column's `cat_feature_weight` — a silent wrong answer, not merely a
                // worse one.
                //
                // A combination therefore folds ALL its members through the SAME
                // `combine_projection_bins` identity `build_ctr_cindex_columns` uses
                // below, so the count is the projection's real distinct-bucket count
                // by construction rather than by a second transcription. The
                // single-member arm is byte-unchanged (D-04). Production never reaches
                // either arm — `build_device_ctr_config` always sets
                // `bucket_count = col.bucket_count > 0` off the materialized column.
                let bucket_counts: Vec<usize> = ctr
                    .columns
                    .iter()
                    .map(|col| {
                        if col.bucket_count > 0 {
                            Ok(col.bucket_count)
                        } else if col.member_bins.len() <= 1 {
                            Ok(col
                                .member_bins
                                .first()
                                .map(|b| b.iter().collect::<std::collections::BTreeSet<_>>().len())
                                .unwrap_or(1)
                                .max(1))
                        } else {
                            combine_projection_bins(&col.member_bins, n)
                                .map(|(_, buckets)| buckets.max(1))
                        }
                    })
                    .collect::<CbResult<Vec<usize>>>()?;
                let weight_groups: Vec<u32> =
                    ctr.columns.iter().map(|col| col.weight_group).collect();
                // DCTR-15 (T17): the per-column projection identity pass C's
                // combination-eligibility gate compares. An order-preserving `map`
                // over the SAME `ctr.columns` the two lists above walk, so column `c`
                // means the same column in all three (and in the cindex tail).
                let projection_members: Vec<Vec<u32>> = ctr
                    .columns
                    .iter()
                    .map(|col| col.projection_members.clone())
                    .collect();
                let n_groups = weight_groups
                    .iter()
                    .copied()
                    .max()
                    .map_or(0, |m| m as usize + 1);
                ctr_search = Some(CtrSearchState {
                    n_ctr: ctr_columns.len(),
                    bucket_counts,
                    weight_groups,
                    projection_members,
                    group_used: vec![false; n_groups],
                    cat_eligible_buckets: ctr.cat_eligible_buckets.clone(),
                    model_size_reg: ctr.model_size_reg,
                    float_bins: bins_feature_major.to_vec(),
                });
                let mut augmented = bins_feature_major.to_vec();
                for col in &ctr_columns {
                    augmented.extend_from_slice(col);
                }
                (
                    std::borrow::Cow::Owned(augmented),
                    n_features + ctr_columns.len(),
                )
            } else {
                (std::borrow::Cow::Borrowed(bins_feature_major), n_features)
            }
        } else {
            (std::borrow::Cow::Borrowed(bins_feature_major), n_features)
        };

        // --- Pack the cindex (10-06) + build the device arrays ONCE (incl. CTR columns). ---
        // Pack with the (possibly padded) line width `n_bins_line`: the mask covers every
        // real bin value (`< n_bins <= n_bins_line`) losslessly, and the resident fill /
        // scorer address cells by the SAME padded width.
        let n_buckets_per_feature = vec![n_bins_line; eff_n_features];
        // SPEC-OH-21/22 (T24/T27b): the one-hot channel, sized against the CTR-widened
        // `eff_n_features`.
        //
        //  * `one_hot_flags` is a pure descriptor annotation — it does not change the
        //    packed words, so a float-only fit is byte-unchanged.
        //  * `real_folds` is the per-feature REAL cardinality bound. A CTR column (present
        //    only when `ctr_is_covered` widened the axis) is padded with `n_bins_line`,
        //    which is inert because a CTR column is never one-hot and the scorer reads this
        //    array only on the one-hot arm.
        //
        // Both lengths are asserted UNCONDITIONALLY: with the trainer always calling the
        // one-hot quantizer, `real_folds` is populated on every device-eligible fit
        // including float-only, so a short array is a genuine wiring bug — never a
        // tolerable "no one-hot columns" shortcut, which is exactly the silently-inert
        // bound this design exists to eliminate.
        let mut one_hot_flags = config.one_hot_flags.clone();
        let mut real_folds = config.real_folds.clone();
        one_hot_flags.resize(eff_n_features, false);
        if real_folds.len() < eff_n_features {
            real_folds.resize(eff_n_features, n_bins_line as u32);
        }
        if real_folds.len() != eff_n_features || one_hot_flags.len() != eff_n_features {
            return Err(CbError::LengthMismatch {
                column: "device one-hot channel".to_owned(),
                expected: eff_n_features,
                actual: real_folds.len().max(one_hot_flags.len()),
            });
        }
        let n_float = if config.has_one_hot() {
            config.n_float
        } else {
            // Float-only (or an all-`false` flag set): the whole axis is pass A, so pass B
            // is empty and the scorer collapses to today's single launch.
            eff_n_features
        };
        // QPACK-01: the two channels produce the SAME resident artifact — the packed word
        // buffer on device + the TCFeature table — through different routes. Host: pack on
        // host, upload once (unchanged). Raw: plan the geometry (bins-independent), then
        // quantize+pack ON DEVICE from the uploaded f32 columns + borders; the host bin
        // matrix and the host packed words never exist.
        let (cindex_features, cindex_words_h, num_words) = match bins {
            BinsChannel::Host(_) => {
                let packed = pack_cindex(&eff_bins, &n_buckets_per_feature, &one_hot_flags, n)?;
                let num_words = packed.words.len();
                // `packed.words` is MOVED into the upload (no clone — round-3 perf).
                let words_h = client.create(cubecl::bytes::Bytes::from_elems(packed.words));
                (packed.features, words_h, num_words)
            }
            BinsChannel::RawFloat { columns, borders } => {
                let plan = plan_cindex(&n_buckets_per_feature, &one_hot_flags, n)?;
                let num_words = plan.num_groups.checked_mul(n).ok_or_else(|| {
                    CbError::OutOfRange(format!(
                        "cindex num_groups ({}) * n ({n}) overflows usize",
                        plan.num_groups
                    ))
                })?;
                let words_h = fill_packed_cindex_on_device(&client, columns, borders, &plan, n)?;
                (plan.features, words_h, num_words)
            }
        };
        let begin_cindex_ms = begin_t0.elapsed().as_secs_f64() * 1e3 - begin_validate_ms;
        let packed = PackedCindex {
            words: Vec::new(),
            features: cindex_features,
        };
        let (offsets_v, shifts_v, masks_v, _one_hot_flags_v) = packed.device_arrays()?;

        // Host copies of the per-feature packed addressing (offset/shift/mask): the
        // per-level partition split reads the chosen split feature's bin through the ONE
        // `read_bin` accessor over the resident PACKED words, addressed by these
        // descriptors — bit-exact vs the former plain feature-major replica (the
        // `kernels/cindex.rs` pack→read oracle), which is therefore NO LONGER uploaded
        // (round-3 perf: that replica was a 4-byte-per-cell duplicate of the packed
        // words consumed by nothing else).
        let feat_offsets = offsets_v.clone();
        let feat_shifts = shifts_v.clone();
        let feat_masks = masks_v.clone();

        // Identity object-visiting order (whole-dataset root): indices[i] = i.
        let indices: Vec<u32> = (0..n as u32).collect();

        // Upload ALL resident handles ONCE. der1/weight/approx are channel-typed (f32 on
        // wgpu, f64 elsewhere) via the shared helper; cindex/indices/TCFeature are u32.
        // (`cindex_words_h` is already resident — packed-and-uploaded or device-filled in
        // the channel match above.)
        let offsets_h = client.create(cubecl::bytes::Bytes::from_elems(offsets_v));
        let shifts_h = client.create(cubecl::bytes::Bytes::from_elems(shifts_v));
        let masks_h = client.create(cubecl::bytes::Bytes::from_elems(masks_v));
        let indices_h = client.create(cubecl::bytes::Bytes::from_elems(indices));
        // GDC-02: frozen once per fit — see the field doc. The host copy is kept
        // only when non-uniform (the overflow guard's input); empty otherwise.
        let weights_uniform = weight.iter().all(|&w| w == 1.0);
        let weight_host = if weights_uniform {
            Vec::new()
        } else {
            weight.to_vec()
        };
        // The uniform (all-1.0) weight channel — every unweighted fit — is filled ON
        // device (O(1) bytes crossing) instead of uploading an n-length host constant;
        // `create_channel_const` produces the identical channel-typed buffer.
        let weight_h = if weights_uniform {
            create_channel_const(&client, 1.0, n)
        } else {
            upload_channel_floats(&client, weight)
        };
        // FPP-01 (CR-01): the running approx starts at the fit's REAL starting approximant.
        // `config.bias == 0.0` is byte-identical to the former hardcoded zero seed (D-04);
        // a `boost_from_average=true` fit seeds `mean(y)` (or the loss's own starting
        // approximant) here, so the first tree's resident `der1` matches the host reference.
        // Constant vector → device-filled (no n-length host alloc, no O(n) upload).
        let approx_h = create_channel_const(&client, config.bias, n);

        // Phase 12 Plan 03: capture the non-symmetric grow state (host-driven; keeps host
        // copies of the bins + weights and re-derives der1 from the caller's approx per tree).
        let nonsym = nonsym_policy.map(|policy| NonsymState {
            policy,
            bins: bins_feature_major.to_vec(),
            weight: weight.to_vec(),
            max_depth: depth,
            max_leaves: config.max_leaves.unwrap_or(usize::MAX),
            min_data_in_leaf: config.min_data_in_leaf,
            der_kernel,
        });

        // Phase 12 Plan 04: capture the Region-grow state (host-driven; keeps host copies of the
        // bins + weights and re-derives der1 from the caller's approx per tree, exactly like the
        // non-sym path). `grow_one` dispatches to `grow_region_tree` (walk-until-diverge PATH).
        let region = region_active.then(|| RegionState {
            bins: bins_feature_major.to_vec(),
            weight: weight.to_vec(),
            max_depth: depth,
            min_data_in_leaf: config.min_data_in_leaf,
            der_kernel,
        });

        // Phase 12 Plan 05: capture the Exact-leaf state (oblivious path only; nonsym declined
        // exact above). `grow_one` overwrites the Newton leaf values with the device weighted
        // quantile per leaf, from the host residuals + this weight copy.
        let exact_leaf = match leaf_method {
            DeviceLeafMethod::Exact { alpha, delta, mape } if nonsym_policy.is_none() => {
                Some(ExactLeafState {
                    alpha,
                    delta,
                    mape,
                    weight: weight.to_vec(),
                })
            }
            _ => None,
        };

        // Phase 12 Plan 06: capture the bootstrap state (oblivious path only; nonsym requires
        // `bootstrap_type == No`). Seed the CONTINUOUS training stream ONCE from `config.rng_seed`;
        // `grow_one` snapshots its O(1) base per tree and draws the device-resident sample.
        // Poisson additionally allocates its PERSISTENT per-thread device seed buffer here (once
        // per fit, exactly like upstream's `TGpuAwareRandom::GetGpuSeeds`), because its upstream
        // definition is a GPU kernel with device-resident state rather than a CPU sampler with a
        // host stream.
        let bootstrap = match bootstrap_arm {
            BootstrapArm::Device(kind) if nonsym_policy.is_none() => Some(BootstrapState {
                kind,
                rng: TFastRng64::from_seed(config.rng_seed),
                poisson_seeds: match kind {
                    DeviceBootstrapKind::Poisson => Some(create_poisson_seeds(
                        &client,
                        config.rng_seed,
                        POISSON_SEEDS_SIZE,
                    )),
                    _ => None,
                },
                sample_rate: f64::from(config.sample_rate),
                bagging_temperature: 1.0,
            }),
            _ => None,
        };

        // Phase 12 Plan 07 (GPUT-17): capture the MVS state (oblivious path only; the coverage gate
        // already required the caller-pinned `mvs_lambda`). Seeds the CONTINUOUS training stream ONCE
        // from `config.rng_seed`; `grow_one` takes the per-tree `rand_seed` and draws the resident
        // MVS sample over the resident derivatives. Mutually exclusive with `bootstrap`.
        let mvs = match bootstrap_arm {
            BootstrapArm::Mvs if nonsym_policy.is_none() => Some(MvsState {
                rng: TFastRng64::from_seed(config.rng_seed),
                sample_rate: f64::from(config.sample_rate),
                lambda: config.mvs_lambda,
                der_kernel,
            }),
            _ => None,
        };

        // FPP-20 (T23): upload the learn permutation once per FIT (it is fold state, not tree
        // state) and keep the segment table host-side. All three are empty/None on a Plain fit.
        let (ordered_perm_h, ordered_segment_tail_finish, ordered_segment_scaled_l2) =
            match (ordered_state.as_ref(), config.ordered.as_ref()) {
                (Some(_), Some(oc)) => {
                    // The permutation indexes der1/weight/leaf_of/cindex, so an out-of-range
                    // entry would drive an unchecked device read. Validate HOST-side before
                    // upload — the same discipline the pointwise fill's `indices` guard uses.
                    if let Some(&bad) = oc.permutation.iter().find(|&&p| (p as usize) >= n) {
                        return Err(CbError::OutOfRange(format!(
                            "ordered permutation entry {bad} >= n ({n}); it would read \
                             der1/leaf_of/cindex out of bounds"
                        )));
                    }
                    if oc.segment_tail_finish.len() != oc.segment_scaled_l2.len() {
                        return Err(CbError::LengthMismatch {
                            column: "segment_scaled_l2".to_owned(),
                            expected: oc.segment_tail_finish.len(),
                            actual: oc.segment_scaled_l2.len(),
                        });
                    }
                    let h = client.create(cubecl::bytes::Bytes::from_elems(oc.permutation.clone()));
                    (
                        Some(h),
                        oc.segment_tail_finish.clone(),
                        oc.segment_scaled_l2.clone(),
                    )
                }
                _ => (None, Vec::new(), Vec::new()),
            };

        if begin_prof {
            // Drain the async queue first so the lap attributes the queued upload/fill
            // work to the begin rather than to the first tree (profiling-only sync —
            // the unprofiled path stays fully pipelined).
            crate::gpu_runtime::prof_sync(&client);
            let total_ms = begin_t0.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "CB_GPU_PROF begin-inner validate={begin_validate_ms:.2}ms \
                 cindex={begin_cindex_ms:.2}ms uploads+rest={:.2}ms total={total_ms:.2}ms",
                total_ms - begin_validate_ms - begin_cindex_ms,
            );
        }
        Ok(Some(Self {
            client,
            feat_offsets,
            feat_shifts,
            feat_masks,
            cindex_words_h,
            offsets_h,
            shifts_h,
            masks_h,
            indices_h,
            weight_h,
            weights_uniform,
            weight_host,
            target_h: None,
            approx_h,
            der1_h: None,
            num_words,
            n,
            n_bins,
            n_bins_line,
            n_features: eff_n_features,
            n_float,
            real_folds,
            depth,
            scaled_l2,
            score_fn,
            learning_rate,
            der_kernel,
            config: config.clone(),
            ctr_search,
            ctr_averaging_bins,
            nonsym,
            exact_leaf,
            bootstrap,
            mvs,
            region,
            // Pointwise path: no pairwise state (byte-unchanged, D-04). A covered pairwise fit is
            // gated + declined ABOVE (the pairwise arm returns Ok(None) pending the Plan-02
            // per-tree pair/group seam), so this construction is only ever reached pointwise.
            pairwise: None,
            // Pointwise path: no ranking state (byte-unchanged, D-04). A covered ranking fit is
            // gated + declined ABOVE (the ranking arm returns Ok(None) pending the per-tree
            // query-descriptor grow seam), so this construction is only ever reached pointwise.
            ranking: None,
            // Scalar path: no multi-output state (byte-unchanged, D-04). A covered multi-output fit
            // is gated + declined ABOVE (the multiclass arm returns Ok(None) pending the per-tree
            // shared multi-dim grow seam), so this construction is only ever reached scalar.
            multiclass: None,
            // FPP-20 (T23): `Some` on a covered ordered fit, `None` on every Plain fit
            // (byte-unchanged, D-04).
            ordered: ordered_state,
            ordered_perm_h,
            ordered_segment_tail_finish,
            ordered_segment_scaled_l2,
            // Pointwise path: no Langevin state (byte-unchanged, D-04). A covered Langevin fit records
            // its coverage decision via `map_langevin_coverage` but declines to CPU (the noise
            // coefficient + per-tree grow seam are a forward dependency), and a `*Pairwise` + Langevin
            // config is intercepted / declined above (A4), so this construction is only ever reached
            // on a non-Langevin pointwise fit.
            langevin: None,
        }))
    }

    /// The object count this session was opened for (the seam validates the passed
    /// `approx`/`target` against it).
    #[must_use]
    pub fn n(&self) -> usize {
        self.n
    }

    /// The EFFECTIVE resident feature count — the plain feature count plus any binarized CTR
    /// columns appended during `begin` (Phase 12 Plan 08, GPUT-10). Equals the input `n_features`
    /// unless a covered CTR config augmented the cindex. The resident histogram loop iterates this
    /// many features.
    #[must_use]
    pub fn n_features_effective(&self) -> usize {
        self.n_features
    }

    /// GDC-09 observation point: the AVERAGING-permutation binarized CTR bin
    /// columns (`Some` iff a covered two-permutation CTR fit opened this session).
    /// Held OFF the resident cindex — see the field doc.
    #[must_use]
    pub fn ctr_averaging_bins(&self) -> Option<&[Vec<u32>]> {
        self.ctr_averaging_bins.as_deref()
    }

    /// SPEC-OH-22/24 observation point: the frozen one-hot channel as the resident scorer
    /// will actually see it — `(one_hot_flags, real_folds, n_float, feature_lo,
    /// feature_hi)` where the last two are pass B's window.
    ///
    /// This exists so a seam-level test can assert the values are RIGHT, not merely
    /// present. The load-bearing case is a low-cardinality column: `real_folds[c]` must be
    /// the column's true cardinality (e.g. `2`), NOT the padded `n_bins_line` (e.g. `32`)
    /// that `TCFeature.folds` would have supplied. Catching that here localizes the bug at
    /// the seam instead of surfacing it as an unattributable ≤1e-5 device-vs-CPU gap.
    ///
    /// `pub(crate)` — reachable from the `gpu_runtime` sibling tests, no public surface.
    /// Its only consumer is `#[cfg(test)]`, so the lib target sees it as unread.
    #[must_use]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn one_hot_channel(&self) -> (Vec<bool>, Vec<u32>, usize, usize, usize) {
        let flags = (0..self.n_features)
            .map(|f| f >= self.n_float)
            .collect::<Vec<bool>>();
        (
            flags,
            self.real_folds.clone(),
            self.n_float,
            self.n_float,
            self.n_features,
        )
    }

    /// FPP-01 observation point: the RESIDENT `der1` as the split histogram will actually
    /// see it, read back to the host.
    ///
    /// This exists so a seam-level test can assert the resident derivative was seeded from
    /// the fit's REAL starting approximant ([`DeviceTrainConfig::bias`]) rather than the
    /// former hardcoded `vec![0.0; n]`. The load-bearing case is a
    /// `boost_from_average=true` fit: every element would otherwise be off by exactly the
    /// bias, which the split histogram consumes directly. Catching that here localizes the
    /// bug at the seam instead of surfacing it as an unattributable ≤1e-5 device-vs-CPU gap.
    ///
    /// Read the RESIDENT APPROXIMANT back to the host. Available immediately after
    /// `begin`, where it must equal `vec![config.bias; n]`.
    ///
    /// `pub(crate)` — reachable from the `gpu_runtime` sibling tests, no public surface.
    /// Its only consumer is `#[cfg(test)]`, so the lib target sees it as unread.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn resident_approx_host(&self) -> CbResult<Vec<f64>> {
        read_part_stats_f64(&self.client, self.approx_h.clone())
    }

    /// Read the RESIDENT `der1` back to the host.
    ///
    /// Returns `None` before the first [`Self::grow_one`] (the resident `der1` is
    /// initialised lazily on the first grow, from the `approx` seeded at `begin`), and
    /// surfaces a typed [`CbError`] on a read-back failure — never a silent zero buffer.
    ///
    /// **Read the timing carefully**: `grow_one` CHAINS `der1` for the NEXT tree before it
    /// returns, so after `k` grows this is `der(approx_after_k_trees)`, not tree `k`'s
    /// derivative. A test that wants the seed's own derivative must neutralise the update
    /// (e.g. `learning_rate == 0.0`, which leaves the resident approx at the seed).
    ///
    /// `pub(crate)` — reachable from the `gpu_runtime` sibling tests, no public surface.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn resident_der1_host(&self) -> Option<CbResult<Vec<f64>>> {
        let handle = self.der1_h.as_ref()?;
        Some(read_part_stats_f64(&self.client, handle.clone()))
    }

    /// Grow ONE tree over the resident state, advancing the device-resident boosting: it
    /// recomputes the residual `der1` from the resident approx device-side (no read-back),
    /// grows a depth-1 oblivious tree over the resident matrix (uploaded once at `begin`),
    /// updates the resident approx ON DEVICE via `apply_leaf_delta`, and chains `der1` for
    /// the next tree — returning the host-typed [`DeviceGrownTree`] (`leaf_values` UNSCALED,
    /// the 10-02 contract; `leaf_of` populated length `n` for the structure oracle).
    ///
    /// `target` is uploaded ONCE on the first call (the seam supplies it per tree; it is
    /// fixed for the whole fit) and reused thereafter; a `target` whose length disagrees with
    /// a prior call surfaces a typed [`CbError`]. The resident approx is authoritative for the
    /// device pass (in the covered Plain/fold=1/from-zero regime it tracks the caller's approx
    /// exactly). No `unwrap`/`expect`/`panic`/indexing (workspace lints + D-13).
    /// Launch the RESIDENT `der1` for this fit, dispatching on the leaf method.
    ///
    /// # Why the exact-leaf arm needs its own derivative (FPP-05, the T13 gap)
    ///
    /// The split histogram is driven by whatever this returns, so it decides the tree
    /// STRUCTURE. An exact-leaf fit used to borrow [`DerBinaryKernel::RmseGradient`] here
    /// — the leaf VALUES were then overwritten with the correct device order statistic,
    /// but the splits were the ones an RMSE fit would have chosen. Measured against
    /// upstream `catboost==1.2.10` on a 3-tree depth-3 MAE fit that was a ~3.4e-2
    /// prediction gap: four orders of magnitude past the ≤1e-5 bar. It stayed invisible
    /// only because `device_host_eligible` rejected `LeafMethod::Exact` outright until
    /// FPP-06 admitted it.
    ///
    /// MAE and Quantile now route to the SAME [`DerParamKernel::QuantileGradient`] the CPU
    /// path uses (MAE is Quantile at `α = 0.5`, `δ = 1e-6` — WR-04, no separate MAE
    /// kernel), so both sides compute the identical derivative by construction.
    ///
    /// MAPE keeps the RMSE-residual structural der: its device der would need the
    /// `weightsWithTargets[i] = weight_i / max(1, |target_i|)` divisor, which this seam
    /// does not carry. It is unreachable in practice — `validate_leaf_method` rejects
    /// `Exact` for MAPE on the CPU, so no fit can request it — and `device_exact_leaf_config`
    /// declines it at the gate. Documented here so the asymmetry is discoverable rather
    /// than folklore.
    fn launch_resident_der1(&self, approx_h: Handle, target_h: Handle) -> CbResult<Handle> {
        match self.exact_leaf.as_ref() {
            Some(state) if !state.mape => launch_der_param_resident(
                &self.client,
                approx_h,
                target_h,
                DerParamKernel::QuantileGradient,
                &[state.alpha, state.delta],
                self.n,
            ),
            _ => launch_der_binary_resident(
                &self.client,
                approx_h,
                target_h,
                self.der_kernel,
                self.n,
            ),
        }
    }

    pub fn grow_one(
        &mut self,
        approx: &[f64],
        target: &[f64],
        sample: &[f64],
    ) -> CbResult<DeviceGrownTree> {
        if target.len() != self.n {
            return Err(CbError::LengthMismatch {
                column: "target".to_owned(),
                expected: self.n,
                actual: target.len(),
            });
        }

        // WR-01 (`WR01-S4`/`WR01-S5`): validate the host sample BEFORE any launch. The two
        // sampling mechanisms are mutually exclusive and the length is checked, never
        // truncated — a short `sample` would silently leave the tail of the pool unsampled,
        // which is precisely the class of wrong-answer this phase must not ship.
        if !sample.is_empty() {
            if !self.config.sample_from_host {
                return Err(CbError::Degenerate(format!(
                    "grow_one received a {}-element host bootstrap sample but the session was \
                     opened with sample_from_host = false; host sampling and device-resident \
                     sampling are mutually exclusive (WR01-S5)",
                    sample.len(),
                )));
            }
            if sample.len() != self.n {
                return Err(CbError::LengthMismatch {
                    column: "sample".to_owned(),
                    expected: self.n,
                    actual: sample.len(),
                });
            }
        } else if self.config.sample_from_host {
            return Err(CbError::Degenerate(
                "grow_one received an EMPTY host bootstrap sample but the session was opened \
                 with sample_from_host = true; the host must supply an n-length per-object \
                 multiplier for every tree (WR01-S4)"
                    .to_owned(),
            ));
        }

        // Phase 12 Plan 04 (GPUT-18, D-03a): the REGION arm. The fit committed to a
        // `grow_policy=Region` device grow — re-derive der1 on the host from the caller's
        // `approx` + target (the covered regime is unit weights / bias 0, so this matches the CPU
        // `compute_gradients` bit-for-bit) and grow the Region PATH via the host-driven device
        // scorer. Emits a `region_path` + `depth+1` leaf values; the boosting Region fold arm
        // materializes the `RegionTree`. Checked BEFORE the non-sym arm (they are mutually
        // exclusive — `region` and `nonsym` are never both `Some`).
        if let Some(rg) = self.region.as_ref() {
            if approx.len() != self.n {
                return Err(CbError::LengthMismatch {
                    column: "approx".to_owned(),
                    expected: self.n,
                    actual: approx.len(),
                });
            }
            // GDC-04: the Region grower's split scores AND leaf values are all
            // contribution sums over its first argument, so passing `w·der1`
            // caller-side fixes every internal site at once (leaf =
            // `calc_average(Σ(w·der1), Σw, l2)`, upstream's SumWeightedDelta);
            // `weight` stays raw for the denominators. Uniform weights reuse the
            // raw der (no copy, byte-unchanged D-04).
            let der1 = host_weighted_der1(
                host_der1(rg.der_kernel, approx, target),
                self.weights_uniform,
                &rg.weight,
            );
            // FPP-12 (T08): the host bootstrap sample folds into the SPLIT-SCORING
            // channels ONLY; leaf estimation stays on the unsampled der/weight
            // (`Runtime::grow_tree_on_device`'s contract). An empty sample allocates
            // nothing and reuses the leaf channels — byte- and perf-unchanged (D-04).
            let sampled = host_sampled_channels(&der1, &rg.weight, sample);
            let (score_der1, score_weight) = match sampled.as_ref() {
                Some((d, w)) => (d.as_slice(), w.as_slice()),
                None => (der1.as_slice(), rg.weight.as_slice()),
            };
            return grow_region_tree(
                &der1,
                &rg.weight,
                score_der1,
                score_weight,
                &rg.bins,
                self.n,
                self.n_bins,
                self.n_features,
                rg.max_depth,
                rg.min_data_in_leaf,
                self.scaled_l2,
                self.score_fn,
            );
        }

        // Phase 12 Plan 03 (GPUT-18): the NON-SYMMETRIC arm. The fit committed to a Depthwise /
        // Lossguide device grow — re-derive der1 on the host from the caller's `approx` + target
        // (the covered regime is unit weights / bias 0, so this matches the CPU
        // `compute_gradients` bit-for-bit) and grow the non-symmetric node graph via the
        // host-driven device scorer. Emits `step_nodes` / `node_id_to_leaf_id` + per-node splits
        // + `calc_average` leaf values; the boosting fold arm materializes the `NonSymmetricTree`.
        if let Some(ns) = self.nonsym.as_ref() {
            if approx.len() != self.n {
                return Err(CbError::LengthMismatch {
                    column: "approx".to_owned(),
                    expected: self.n,
                    actual: approx.len(),
                });
            }
            // GDC-03: every internal `der1` use in `grow_nonsym_tree` is a
            // contribution SUM (unsplit baseline, per-node split score, leaf
            // value — never a residual carried forward), so the caller-side
            // `w·der1` substitution fixes all three sites in one edit; `weight`
            // stays raw. Uniform weights reuse the raw der (byte-unchanged D-04).
            let der1 = host_weighted_der1(
                host_der1(ns.der_kernel, approx, target),
                self.weights_uniform,
                &ns.weight,
            );
            // FPP-12 (T08): see the Region arm above — the sample multiplies the SCORE
            // channels only, and an empty sample reuses the leaf channels verbatim.
            let sampled = host_sampled_channels(&der1, &ns.weight, sample);
            let (score_der1, score_weight) = match sampled.as_ref() {
                Some((d, w)) => (d.as_slice(), w.as_slice()),
                None => (der1.as_slice(), ns.weight.as_slice()),
            };
            return grow_nonsym_tree(
                ns.policy,
                &der1,
                &ns.weight,
                score_der1,
                score_weight,
                &ns.bins,
                self.n,
                self.n_bins,
                self.n_features,
                ns.max_depth,
                ns.max_leaves,
                ns.min_data_in_leaf,
                self.scaled_l2,
                self.score_fn,
            );
        }

        // Phase 12 Plan 05 (GPUT-19): the EXACT-LEAF oblivious arm re-syncs the resident approx
        // from the caller's host `approx` each tree. The leaf-value override at the end advances
        // the TRUE approx via the device Exact order statistic (NOT the Newton leaves the
        // resident grow applies on-device), so the resident approx must track the caller —
        // otherwise the next tree's der1 + split structure would drift from the true,
        // exact-leaf-advanced approx. The extra per-tree upload is confined to the exact path.
        if self.exact_leaf.is_some() {
            if approx.len() != self.n {
                return Err(CbError::LengthMismatch {
                    column: "approx".to_owned(),
                    expected: self.n,
                    actual: approx.len(),
                });
            }
            let target_h = match &self.target_h {
                Some(h) => h.clone(),
                None => {
                    let h = upload_channel_floats(&self.client, target);
                    self.target_h = Some(h.clone());
                    h
                }
            };
            self.approx_h = upload_channel_floats(&self.client, approx);
            self.der1_h = Some(self.launch_resident_der1(self.approx_h.clone(), target_h)?);
        }

        // Upload the target ONCE (first call), then initialise the resident der1 from the
        // resident (zero-start) approx device-side — NO read-back. (The exact-leaf arm above
        // already set both handles from the fresh approx, so this init is skipped for it.)
        if self.target_h.is_none() {
            let target_h = upload_channel_floats(&self.client, target);
            let der1_h = self.launch_resident_der1(self.approx_h.clone(), target_h.clone())?;
            self.target_h = Some(target_h);
            self.der1_h = Some(der1_h);
        }

        // Clone-out the resident der1/target for this grow (share, not copy).
        let der1_h = match &self.der1_h {
            Some(h) => h.clone(),
            None => {
                return Err(CbError::Degenerate(
                    "grow_one: resident der1 handle missing after init".to_owned(),
                ))
            }
        };
        let target_h = match &self.target_h {
            Some(h) => h.clone(),
            None => {
                return Err(CbError::Degenerate(
                    "grow_one: resident target handle missing after init".to_owned(),
                ))
            }
        };

        // Phase 12 Plan 06 (GPUT-09): the BOOTSTRAP arm. When a covered non-`No` `bootstrap_type`
        // is active, draw the device-resident per-object sample from the CONTINUOUS stream's O(1)
        // base state, fold it into a per-tree weight (`tree_weight = weight * sample`, on device),
        // and advance the stream by the draws this tree consumed. The base `weight_h` is untouched
        // (reused next tree); the default (no-bootstrap) path passes it through byte-unchanged (D-04).
        // The RNG/client borrows are scoped so the O(1) stream advance (mutable `self.bootstrap`)
        // completes before the launch reads `self.client`.
        let mut bootstrap_params: Option<(DeviceBootstrapKind, [u64; 4], u64, f64, f64)> = None;
        let mut poisson_params: Option<(Handle, f64)> = None;
        if let Some(bs) = self.bootstrap.as_mut() {
            match bs.kind {
                // Poisson: no host stream at all. Upstream's kernel advances a PERSISTENT
                // per-thread device seed buffer and writes it back, so the cross-tree phase is
                // carried on the device — which is also what makes it draw-faithful. (The old
                // host `advance(n)` here was a deterministic-but-arbitrary phase: Poisson
                // consumes a VARIABLE number of draws per object, so no host counter can track
                // it. That approximation is gone with the stream it approximated.)
                DeviceBootstrapKind::Poisson => {
                    if let Some(seeds) = bs.poisson_seeds.as_ref() {
                        poisson_params = Some((seeds.clone(), bs.sample_rate));
                    }
                }
                DeviceBootstrapKind::Bernoulli | DeviceBootstrapKind::Bayesian => {
                    let base = bs.rng.raw_state();
                    // Bayesian consumes ONE main-stream draw for `rand_seed`; the per-block
                    // streams branch off it. Bernoulli draws sequentially from the base
                    // (advanced by `n` below).
                    let rand_seed = match bs.kind {
                        DeviceBootstrapKind::Bayesian => bs.rng.gen_rand(),
                        _ => 0,
                    };
                    bootstrap_params = Some((
                        bs.kind,
                        base,
                        rand_seed,
                        bs.sample_rate,
                        bs.bagging_temperature,
                    ));
                    // Advance the continuous stream to the next tree's phase. IN-02: Bernoulli
                    // consumes exactly one `gen_rand` per object, so the `n`-draw advance is
                    // draw-faithful; Bayesian already advanced by its single `rand_seed` draw.
                    if bs.kind == DeviceBootstrapKind::Bernoulli {
                        bs.rng.advance(self.n as u64);
                    }
                }
            }
        }

        // Phase 12 Plan 07 (GPUT-17): the MVS arm (mutually exclusive with the bootstrap arm above —
        // a distinct `bootstrap_type`). Take the ONE main-stream `GenRand()` as the per-tree
        // `rand_seed` (the per-block streams branch off it); the MVS kernel reduces over the resident
        // derivatives (`der1_h`). λ is the caller-pinned `config.mvs_lambda` (the coverage gate
        // required it), or the iter-0 `mean(|der|)^2` derived from the caller approx as a defensive
        // fallback. With `sample_rate >= 1.0` upstream short-circuits to all-`1.0` with ZERO draws —
        // pass the weight through unchanged and consume nothing.
        let mut mvs_params: Option<(u64, f64, f64)> = None;
        if let Some(mvs) = self.mvs.as_mut() {
            if mvs.sample_rate < 1.0 {
                let lambda = match mvs.lambda {
                    Some(l) => l,
                    None => {
                        if approx.len() != self.n {
                            return Err(CbError::LengthMismatch {
                                column: "approx".to_owned(),
                                expected: self.n,
                                actual: approx.len(),
                            });
                        }
                        mvs_lambda_from_der(&host_der1(mvs.der_kernel, approx, target))
                    }
                };
                // rand_seed = the ONE main-stream draw; then two `performRandomChoice=false`
                // compensation draws (`bootstrap()` Mvs branch) advance the stream to the next tree.
                let rand_seed = mvs.rng.gen_rand();
                mvs.rng.gen_rand();
                mvs.rng.gen_rand();
                mvs_params = Some((rand_seed, mvs.sample_rate, lambda));
            }
        }

        let sample_h = if let Some((seeds_h, rate)) = poisson_params {
            // Upstream `PoissonBootstrap`: the seed buffer is BOTH input and output — the kernel
            // advances each thread's word in place, so the next tree continues these streams.
            Some(launch_poisson_bootstrap_resident(
                &self.client,
                &seeds_h,
                POISSON_SEEDS_SIZE,
                rate,
                self.n,
            )?)
        } else if let Some((kind, base, rand_seed, rate, temp)) = bootstrap_params {
            Some(launch_bootstrap_weights_resident(
                &self.client,
                kind,
                base,
                rand_seed,
                rate,
                temp,
                self.n,
            )?)
        } else if let Some((rand_seed, rate, lambda)) = mvs_params {
            Some(launch_mvs_weights_resident(
                &self.client,
                &der1_h,
                rand_seed,
                rate,
                lambda,
                self.n,
            )?)
        } else {
            None
        };
        // WR-01 (`WR01-S1`/`WR01-S2`, Design A): resolve the ONE effective per-object sample
        // multiplier for this tree. Exactly one source can be active — the gate forces
        // `bootstrap_arm = NoDraw` under `sample_from_host`, so `sample_h` is `None` on the host
        // arm and the host `sample` is empty on the device-resident arm.
        let effective_sample_h = match sample_h {
            Some(s) => Some(s),
            None if !sample.is_empty() => {
                // Reject a sample that would overflow the histogram's fixed-point encode
                // BEFORE uploading it (`WR01-S10`). The check needs host `der1`, which is the
                // same value the resident `der1_h` holds — recomputed here from the caller's
                // approx/target through the SAME `host_der1` helper the nonsym / region / exact
                // arms use, so the two can never disagree. GDC-02: under non-uniform weights
                // the score channel carries `w·der1·s`, so the guard folds the weight in too
                // (the uniform path is byte-unchanged: `w == 1`).
                let mut guard_der1 = host_der1(self.der_kernel, approx, target);
                if !self.weights_uniform {
                    for (d, w) in guard_der1.iter_mut().zip(self.weight_host.iter()) {
                        *d *= w;
                    }
                }
                guard_sample_fixedpoint_range(sample, &guard_der1, self.n)?;
                Some(upload_channel_floats(&self.client, sample))
            }
            None => None,
        };

        // The SCORE channels (split histogram) consume the SAMPLED pair `(der1·s, weight·s)`;
        // the LEAF channels keep the UNSAMPLED `(der1, weight)`. This mirrors the CPU reference
        // exactly: the sample multiplies `score_weighted_der1` / `score_weights` for split
        // scoring only, while `CalcLeafValues` reads the full un-sampled fold
        // (`boosting.rs` score-vs-leaf channel split). With NO sample active both pairs are the
        // SAME handles, so the grow is byte-unchanged (`WR01-S3`, D-04).
        //
        // NOTE this also corrects the device-RESIDENT sampler arm, which previously folded the
        // sample into the single `weight_ref` handed to BOTH the histogram and the leaf reduce
        // while leaving `der1` unsampled — wrong on both channels under any sampling.
        // GDC-02: the WEIGHTED-der channel `w·der1` — upstream's `SumWeightedDelta`
        // numerator — feeds BOTH the split histogram (via `score_der1_h` below) and
        // the leaf-stat reduce (`leaf_der1_h`). On a uniform fit it IS `der1_h`
        // (same handle, zero extra launches, byte-unchanged D-04). The raw `der1_h`
        // is never mutated: the next tree's residual recompute reads the resident
        // approx, and the routing split keeps the raw handle (mirrors the CPU
        // `ders.der1` vs `weighted_der1` split).
        let weighted_der1_h = if self.weights_uniform {
            der1_h.clone()
        } else {
            fold_weights_resident(&self.client, &der1_h, &self.weight_h, self.n)?
        };
        let (score_der1_h, score_weight_h) = match effective_sample_h.as_ref() {
            Some(s) => (
                fold_weights_resident(&self.client, &weighted_der1_h, s, self.n)?,
                fold_weights_resident(&self.client, &self.weight_h, s, self.n)?,
            ),
            None => (weighted_der1_h.clone(), self.weight_h.clone()),
        };

        // Grow one tree over the resident handles; take ownership of the resident approx
        // (updated in place on device) and swap it back afterwards.
        // GDC-11: the per-tree borrowed view of the session's CTR search state
        // (`None` on every non-CTR fit — byte-unchanged).
        let mut ctr_search_view = self.ctr_search.as_mut().map(|st| ResidentCtrSearch {
            n_ctr: st.n_ctr,
            bucket_counts: &st.bucket_counts,
            weight_groups: &st.weight_groups,
            // DCTR-15 (T17): the ONLY construction of the borrowed view — pass C sees
            // nothing this literal does not wire.
            projection_members: &st.projection_members,
            group_used: &mut st.group_used,
            cat_eligible_buckets: &st.cat_eligible_buckets,
            model_size_reg: st.model_size_reg,
            float_bins: &st.float_bins,
        });
        let approx_h = self.approx_h.clone();

        // FPP-20 (T23): a covered ORDERED fit grows through the segment-summed scorer. Only
        // the split scoring differs — the leaf values, routing and approx update below are the
        // Plain ones, which is what upstream's Ordered arm does. `perm_h` drives the per-segment
        // prefix FILLS only; `indices_h` (identity) still drives routing + the leaf reduce.
        let ordered_grow = match (self.ordered.as_ref(), self.ordered_perm_h.as_ref()) {
            (Some(_), Some(perm_h)) => Some(grow_oblivious_tree_ordered_resident(
                &self.client,
                approx_h.clone(),
                &der1_h,
                &weighted_der1_h,
                &self.weight_h,
                &score_der1_h,
                &score_weight_h,
                &self.feat_offsets,
                &self.feat_shifts,
                &self.feat_masks,
                &self.cindex_words_h,
                &self.offsets_h,
                &self.shifts_h,
                &self.masks_h,
                &self.indices_h,
                perm_h,
                &target_h,
                self.num_words,
                self.n,
                self.n_bins_line,
                self.n_bins,
                self.n_features,
                &self.real_folds,
                &self.ordered_segment_tail_finish,
                &self.ordered_segment_scaled_l2,
                self.depth,
                self.scaled_l2,
                self.learning_rate,
                self.der_kernel,
            )?),
            _ => None,
        };

        let (tree, approx_next, der1_next) = match ordered_grow {
            Some(t) => t,
            None => grow_oblivious_tree_resident(
                &self.client,
                approx_h,
                &der1_h,
                &weighted_der1_h,
                &self.weight_h,
                &score_der1_h,
                &score_weight_h,
                &self.feat_offsets,
                &self.feat_shifts,
                &self.feat_masks,
                &self.cindex_words_h,
                &self.offsets_h,
                &self.shifts_h,
                &self.masks_h,
                &self.indices_h,
                &target_h,
                self.num_words,
                self.n,
                self.n_bins_line,
                self.n_bins,
                self.n_features,
                // SPEC-OH-22/24: the one-hot boundary + the real-cardinality bound, both
                // frozen at `begin` from the host trainer's `DeviceTrainConfig`. On a
                // float-only fit `n_float == n_features` (pass B empty) and `real_folds` is
                // never read, so the scorer is byte-unchanged.
                self.n_float,
                &self.real_folds,
                self.depth,
                self.scaled_l2,
                self.score_fn,
                self.learning_rate,
                self.der_kernel,
                ctr_search_view.as_mut(),
            )?,
        };

        // Advance the resident state for the next tree.
        // IN-03: in the EXACT-leaf arm these two handles are overwritten from the
        // freshly re-uploaded caller approx at the top of the NEXT call (der1/approx
        // re-sync), so this Newton-updated writeback is discarded there — correct
        // (the re-sync guarantees it), just redundant for the exact path. Kept
        // unconditional so the non-exact (Newton-resident) arm keeps its carried
        // state; the exact arm's extra der launch is harmless.
        self.approx_h = approx_next;
        self.der1_h = Some(der1_next);

        // Phase 12 Plan 05 (GPUT-19): OVERRIDE the Newton/calc_average leaf values with the
        // device Exact weighted-quantile order statistic per leaf (from the host residuals
        // `target - approx`), when the exact-leaf arm is active. The tree STRUCTURE + `leaf_of`
        // stay from the resident grow; only the leaf VALUES become the Exact order statistic
        // (≤1e-4 vs `exact_leaf_delta`, D-09). UNSCALED (learning_rate applied downstream — the
        // DeviceGrownTree contract), exactly like `exact_leaf_delta`.
        let leaf_values = match self.exact_leaf.as_ref() {
            Some(ex) => compute_exact_leaf_values(
                &tree.leaf_of,
                tree.leaf_values.len(),
                approx,
                target,
                ex,
            )?,
            None => tree.leaf_values,
        };

        // GDC-10 (T12): the CTR two-permutation leaf-value gather. On a covered CTR
        // fit the RETURNED leaf values are recomputed over the AVERAGING-permutation
        // assignment (the CPU `assign_leaf_over_ctr_columns` semantics), from the
        // MAIN-trajectory der — the caller's host `approx`, which cb-train advances
        // over the averaging partition, exactly like the CPU main-approx update. The
        // RESIDENT approx / der1 deliberately keep the STRUCTURE-partition update
        // above: that trajectory IS the CPU learning-fold-0 approx
        // (`UpdateLearningFold` with `fold_leaf_of = grown.leaf_of`), which drives the
        // next tree's split SEARCH. Two trajectories by construction, matching the CPU
        // CTR path.
        //
        // The averaging assignment re-derives ONLY the CTR-level bits: bit `l` of
        // the structure `leaf_of` is reused verbatim for float levels (the two
        // assignments agree there), and replaced by `avg_bin > bin_id` for a
        // CTR-column level. CTR columns occupy the cindex tail
        // `[n_features - n_ctr, n_features)`. Exact-leaf × CTR cannot co-occur
        // (the gate declines the combination), so this and the override above are
        // mutually exclusive.
        //
        // `T22-OBS-1`: the gather is UNCONDITIONAL on a covered CTR fit — it is NOT
        // gated on "this tree chose ≥1 CTR split". The gate is about which DER
        // TRAJECTORY the leaf values are estimated from, not about which columns the
        // partition reads. A CTR fit's tree that happens to choose only FLOAT splits
        // still has to estimate its leaves from the main/averaging der (the CPU's
        // `leaf_value_leaf_of` branch keys on the fit-level `has_ctr`, boosting.rs, not
        // on the per-tree split kinds); skipping the gather there silently returned the
        // RESIDENT learning-fold estimate instead, a ~1e-3 leaf divergence that no
        // 5-iteration fixture reached (the first CTR-free tree on `ctr_device_combo` is
        // #23). With no CTR level present the re-derived `leaf` is bit-for-bit the
        // structure `leaf_of`, so the ONLY thing this branch changes on such a tree is
        // the der source — which is exactly the defect.
        let leaf_values = match self.ctr_averaging_bins.as_ref() {
            Some(avg_bins) if !avg_bins.is_empty() => {
                let n_ctr = avg_bins.len();
                let base = self.n_features.saturating_sub(n_ctr);
                if approx.len() != self.n {
                    return Err(CbError::LengthMismatch {
                        column: "approx (CTR leaf gather needs the caller's main approx)"
                            .to_owned(),
                        expected: self.n,
                        actual: approx.len(),
                    });
                }
                let der1 = host_der1(self.der_kernel, approx, target);
                let n_leaves = leaf_values.len();
                let mut der_segs: Vec<Vec<f64>> = vec![Vec::new(); n_leaves];
                let mut w_segs: Vec<Vec<f64>> = vec![Vec::new(); n_leaves];
                for obj in 0..self.n {
                    let structure_leaf = tree.leaf_of.get(obj).copied().unwrap_or(0) as usize;
                    let mut leaf = 0usize;
                    for (l, &(f, b, _one_hot)) in tree.splits.iter().enumerate() {
                        let fu = f as usize;
                        let bit = if fu >= base {
                            avg_bins
                                .get(fu - base)
                                .and_then(|col| col.get(obj))
                                .is_some_and(|&bin| bin > b)
                        } else {
                            (structure_leaf >> l) & 1 == 1
                        };
                        if bit {
                            leaf |= 1usize << l;
                        }
                    }
                    let w = self.weight_host.get(obj).copied().unwrap_or(1.0);
                    let d = der1.get(obj).copied().unwrap_or(0.0);
                    if let (Some(ds), Some(ws)) = (der_segs.get_mut(leaf), w_segs.get_mut(leaf)) {
                        ds.push(d * w);
                        ws.push(w);
                    }
                }
                let mut gathered = vec![0.0_f64; n_leaves];
                for leaf in 0..n_leaves {
                    let sum = der_segs.get(leaf).map_or(0.0, |s| cb_core::sum_f64(s));
                    let cnt = w_segs.get(leaf).map_or(0.0, |s| cb_core::sum_f64(s));
                    if let Some(slot) = gathered.get_mut(leaf) {
                        *slot = cb_compute::calc_average(sum, cnt, self.scaled_l2);
                    }
                }
                gathered
            }
            _ => leaf_values,
        };

        Ok(DeviceGrownTree {
            splits: tree.splits,
            leaf_values,
            // Scalar oblivious emission: one value per leaf ⇒ approx_dim == 1 (the
            // block collapses to the flat scalar vector, byte-unchanged, D-04).
            approx_dim: 1,
            leaf_of: tree.leaf_of,
            // Oblivious / symmetric emission: the non-symmetric node-graph carrier stays EMPTY
            // (byte-unchanged, D-04). Only the Plan-03 non-sym device grow fills these.
            step_nodes: Vec::new(),
            node_id_to_leaf_id: Vec::new(),
            // Oblivious emission carries NO region path (Plan 04 Region grow fills it).
            region_path: Vec::new(),
        })
    }
}

/// Compute the per-leaf device Exact weighted-quantile leaf values (Phase 12 Plan 05,
/// GPUT-19). Groups the leaf members by `leaf_of[i]`, forms each member's residual
/// `target_i - approx_i` (widened through `f32`, matching upstream's `TVector<float>
/// leafSamples`) and weight (`weightsWithTargets[i] = weight_i/max(1,|target_i|)` for MAPE, A4;
/// else the object weight), then calls [`device_exact_leaf_delta`] per leaf. Returns the
/// UNSCALED per-leaf delta (length `n_leaves`); an empty leaf is `0.0` (the CPU-ref guard). No
/// `unwrap`/`expect`/`panic`/indexing (D-13).
fn compute_exact_leaf_values(
    leaf_of: &[u32],
    n_leaves: usize,
    approx: &[f64],
    target: &[f64],
    ex: &ExactLeafState,
) -> CbResult<Vec<f64>> {
    let n = leaf_of.len();
    let mut per_res: Vec<Vec<f32>> = vec![Vec::new(); n_leaves];
    let mut per_w: Vec<Vec<f64>> = vec![Vec::new(); n_leaves];
    for i in 0..n {
        let leaf = leaf_of.get(i).copied().unwrap_or(0) as usize;
        let a = approx.get(i).copied().unwrap_or(0.0);
        let t = target.get(i).copied().unwrap_or(0.0);
        let r = (t - a) as f32;
        let w = if ex.mape {
            // IN-01: upstream folds the object weight into the MAPE weight
            // (`weightsWithTargets[i] = weight_i / max(1, |target_i|)`). Multiply
            // in `ex.weight` so the weighted case stays correct if the exact path
            // is ever wired with non-unit weights (unit-weight regime unchanged).
            ex.weight.get(i).copied().unwrap_or(1.0) / f64::max(1.0, t.abs())
        } else {
            ex.weight.get(i).copied().unwrap_or(1.0)
        };
        if let (Some(pr), Some(pw)) = (per_res.get_mut(leaf), per_w.get_mut(leaf)) {
            pr.push(r);
            pw.push(w);
        }
    }
    let mut values = vec![0.0_f64; n_leaves];
    for l in 0..n_leaves {
        let res = per_res.get(l).map_or(&[][..], |v| v.as_slice());
        let wts = per_w.get(l).map_or(&[][..], |v| v.as_slice());
        if let Some(slot) = values.get_mut(l) {
            *slot = device_exact_leaf_delta(res, wts, ex.alpha, ex.delta)?;
        }
    }
    Ok(values)
}

// T09 / DCTR-07: the covering test for [`ctr_covered`]'s per-type admission list. Mounted
// HERE (an in-module `#[path]` sibling, the `boosting.rs:7469-7474` pattern) rather than in
// `gpu_runtime/mod.rs` where `session_residency` / `session_depth_gt1_test` live, because
// `ctr_covered` is PRIVATE to `mod session` and a `mod.rs`-mounted module is its sibling, not
// its child (`E0603`). Source/test separation: no `#[cfg(test)] mod tests` in this file.
#[cfg(test)]
#[path = "session_ctr_type_test.rs"]
mod session_ctr_type_test;
