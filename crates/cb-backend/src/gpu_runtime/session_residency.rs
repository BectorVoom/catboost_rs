//! GPUT-02/03 residency cross-oracle for [`crate::gpu_runtime::GpuTrainSession`]: the
//! session uploads the quantized matrix + weights + indices ONCE at `begin` and reuses the
//! resident handles across `grow_one` calls (the running approx updated ON DEVICE via
//! `apply_leaf_delta`, the residual `der1` chained device-resident — no per-tree re-upload,
//! no der1 read-back). The device-resident depth-1 Plain-boosting sequence (Cosine default
//! score, GPUT-08) must match a CPU multi-tree Cosine boosting reference EXACTLY in structure
//! (every tree's split `(feature, bin)` + per-object `leaf_of`), with the leaf VALUES
//! REPORTED within a generous run-stable bound (the GPU-06 epsilon is 7.6's job).
//!
//! Source/test separation (CLAUDE.md / AGENTS.md): the session is production code
//! (`gpu_runtime/session.rs`); ALL `#[test]` + `.unwrap()`/indexing live here. The
//! TREE-STRUCTURE oracle (greedy first-wins search + forward-bit `leaf_index`) is
//! TRANSCRIBED VERBATIM here — importing `cb-train` would pull its `cb-backend` default-`cpu`
//! dep into the test build graph and break `SelectedRuntime` under rocm (the landmine). The
//! read-only SCORE oracle (`cosine_split_score`) + leaf formula (`calc_average`) come from
//! `cb_compute` (already a dep). Runs on rocm in-env on gfx1100 (wave32).

#![cfg(not(feature = "wgpu"))]

use cb_compute::{DeviceTrainConfig, EScoreFunction, Loss};
use cb_core::sum_f64;

use crate::gpu_runtime::GpuTrainSession;

/// Generous run-stable leaf-value bound (NOT the signed-off epsilon).
const LEAF_BOUND: f64 = 1e-3;

// Fixture builders — byte-identical to `kernels::test_fixtures` (private to `kernels`; the
// depth-1 clear-gain-margin boosting fixture is transcribed here for the gpu_runtime tree).

/// Centred ramp `k - n/2` (the boosting target, monotone in the object index).
fn ramp_centred(n: usize) -> Vec<f64> {
    (0..n).map(|k| (k as f64) - (n as f64) / 2.0).collect()
}

/// Non-trivial per-object weight `0.5 + (k % 5) * 0.25` (never all-1).
fn weight_mod5(n: usize) -> Vec<f64> {
    (0..n).map(|k| 0.5 + ((k % 5) as f64) * 0.25).collect()
}

/// Feature-major quantized cindex: feature 0's bins climb monotonically with the object index
/// (a clear best border), other features get a deterministic lower-gain spread.
fn cindex_feature_major(n: usize, n_features: usize, n_bins: usize) -> Vec<u32> {
    let mut cindex = vec![0u32; n_features * n];
    for feature in 0..n_features {
        for obj in 0..n {
            let bin = if feature == 0 {
                ((obj * n_bins) / n.max(1)).min(n_bins - 1)
            } else {
                (obj * (feature + 2) + feature) % n_bins
            };
            cindex[feature * n + obj] = bin as u32;
        }
    }
    cindex
}

/// Forward-bit leaf index over a per-level pass sequence (`idx |= 1 << i` for pass `i` —
/// `cb_train::leaf_index`, transcribed). Depth-1 has one pass.
fn cpu_leaf_index(passes: &[bool]) -> usize {
    let mut idx = 0usize;
    for (i, &pass) in passes.iter().enumerate() {
        if pass {
            idx |= 1usize << i;
        }
    }
    idx
}

/// The whole-dataset Cosine score of ONE binary split `(feature, bin)` (the depth-1 stump
/// score under the catboost DEFAULT score fn), TRANSCRIBED from the FROZEN
/// `cb_compute::cosine_split_score` over the forward-bit left/right partition
/// (`cindex[feature * n + obj] > bin`, == the device `partition_split`). Each side's
/// Σ(w·der1) / Σ weight is folded in ascending object order via `sum_f64` (D-08).
/// GDC-02: the delta channel is the WEIGHTED der (`w·der1` — upstream's
/// `TBucketStats::SumWeightedDelta`), matching the device's weighted-der histogram.
fn cpu_stump_score_cosine(
    der1: &[f64],
    weight: &[f64],
    cindex: &[u32],
    n: usize,
    feature: usize,
    bin: usize,
    scaled_l2: f64,
) -> f64 {
    let mut left_der: Vec<f64> = Vec::new();
    let mut left_w: Vec<f64> = Vec::new();
    let mut right_der: Vec<f64> = Vec::new();
    let mut right_w: Vec<f64> = Vec::new();
    for obj in 0..n {
        if (cindex[feature * n + obj] as usize) > bin {
            right_der.push(der1[obj] * weight[obj]);
            right_w.push(weight[obj]);
        } else {
            left_der.push(der1[obj] * weight[obj]);
            left_w.push(weight[obj]);
        }
    }
    let left = cb_compute::LeafStats {
        sum_weighted_delta: sum_f64(&left_der),
        sum_weight: sum_f64(&left_w),
    };
    let right = cb_compute::LeafStats {
        sum_weighted_delta: sum_f64(&right_der),
        sum_weight: sum_f64(&right_w),
    };
    cb_compute::cosine_split_score(&[left, right], scaled_l2)
}

/// Greedy depth-1 Cosine stump search (strict first-wins over ascending `(feature, bin)`,
/// enumerating only the `0..n_bins-1` real borders — lockstep with the device argmin guard).
fn cpu_best_stump_cosine(
    der1: &[f64],
    weight: &[f64],
    cindex: &[u32],
    n: usize,
    n_features: usize,
    n_bins: usize,
    scaled_l2: f64,
) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    let mut best_score = f64::NEG_INFINITY;
    for feature in 0..n_features {
        let last_real = n_bins.saturating_sub(1);
        for bin in 0..last_real {
            let score = cpu_stump_score_cosine(der1, weight, cindex, n, feature, bin, scaled_l2);
            if score > best_score {
                best_score = score;
                best = Some((feature, bin));
            }
        }
    }
    best
}

/// The CPU multi-tree Plain-boosting reference under the Cosine split score, mirroring the
/// device session EXACTLY: RMSE residual `der1 = target - approx`, Cosine greedy stump,
/// forward-bit `leaf_of`, UNSCALED `calc_average` leaf delta (the 10-02 `DeviceGrownTree`
/// contract), and the running approx update `approx[i] += lr * delta[leaf(i)]`. Returns the
/// per-tree `(split, leaf_of, unscaled_leaf_values)`.
#[allow(clippy::type_complexity)]
fn cpu_multi_tree_cosine(
    target: &[f64],
    weight: &[f64],
    cindex: &[u32],
    n: usize,
    n_features: usize,
    n_bins: usize,
    iterations: usize,
    learning_rate: f64,
    scaled_l2: f64,
) -> Vec<((usize, usize), Vec<u32>, Vec<f64>)> {
    let mut approx = vec![0.0_f64; n];
    let mut out: Vec<((usize, usize), Vec<u32>, Vec<f64>)> = Vec::with_capacity(iterations);
    for _iter in 0..iterations {
        let der1: Vec<f64> = (0..n)
            .map(|i| cb_compute::rmse_der1(approx[i], target[i]))
            .collect();
        let (feature, bin) =
            cpu_best_stump_cosine(&der1, weight, cindex, n, n_features, n_bins, scaled_l2)
                .expect("CPU reference must find a candidate split each iteration");

        let leaf_of: Vec<u32> = (0..n)
            .map(|obj| {
                let passes = [(cindex[feature * n + obj] as usize) > bin];
                cpu_leaf_index(&passes) as u32
            })
            .collect();

        let n_leaves = 2usize; // depth == 1
        let mut leaf_values = vec![0.0_f64; n_leaves];
        for leaf in 0..n_leaves {
            let mut der_seg: Vec<f64> = Vec::new();
            let mut w_seg: Vec<f64> = Vec::new();
            for obj in 0..n {
                if leaf_of[obj] as usize == leaf {
                    // GDC-02: the leaf numerator is the WEIGHTED der (`Σ w·der1` —
                    // upstream's SumWeightedDelta), the denominator the raw Σw.
                    der_seg.push(der1[obj] * weight[obj]);
                    w_seg.push(weight[obj]);
                }
            }
            // UNSCALED delta (the DeviceGrownTree contract); approx applies lr below.
            leaf_values[leaf] =
                cb_compute::calc_average(sum_f64(&der_seg), sum_f64(&w_seg), scaled_l2);
        }

        for obj in 0..n {
            approx[obj] += learning_rate * leaf_values[leaf_of[obj] as usize];
        }

        out.push(((feature, bin), leaf_of, leaf_values));
    }
    out
}

/// Max abs/rel divergence (informational).
fn max_divergence(device: &[f64], baseline: &[f64]) -> (f64, f64) {
    let mut abs = 0.0_f64;
    let mut rel = 0.0_f64;
    for (&d, &b) in device.iter().zip(baseline.iter()) {
        let a = (d - b).abs();
        abs = abs.max(a);
        let denom = b.abs().max(1e-12);
        rel = rel.max(a / denom);
    }
    (abs, rel)
}

/// The residency proof: `begin` once, then `grow_one` several times reusing the resident
/// handles (der1 chained ON DEVICE, approx updated ON DEVICE via `apply_leaf_delta` — no
/// per-tree matrix re-upload, no der1 read-back). EVERY tree's structure must match the CPU
/// multi-tree Cosine reference EXACTLY; leaf values REPORTED within the generous bound.
#[test]
fn session_residency_matches_cpu_multi_tree_boosting() {
    // WR-01 anti-false-pass convention (Phase 7.6 / matches the grow_loop depth6 tests): the
    // resident grow routes through the fixed-point `Atomic<u64>` partition histogram, which
    // cpu/wgpu do not advertise — SKIP (not panic) on those backends so a default-`cpu`
    // `cargo test` run does not fail on the device-only grow. Runs on rocm/cuda in-env.
    if !cfg!(any(feature = "rocm", feature = "cuda")) {
        println!(
            "[10-07] SKIP session_residency_matches_cpu_multi_tree_boosting: active backend lacks \
             Atomic<u64> add (cpu/wgpu) — the resident partition histogram path needs rocm/cuda"
        );
        return;
    }

    let n_features = 3usize;
    let n_bins = 32usize;
    let l2 = 3.0_f64;
    let iterations = 5usize;
    let learning_rate = 0.3_f64;

    for &n in &[1usize, 37usize, 1000usize] {
        let target = ramp_centred(n);
        let weight = weight_mod5(n);
        let cindex = cindex_feature_major(n, n_features, n_bins);
        let scaled_l2 = cb_compute::scale_l2_reg(l2, sum_f64(&weight), n);

        // Open the session ONCE (uploads the matrix + weights + indices once). Cosine default.
        let mut session = GpuTrainSession::begin(
            &Loss::Rmse,
            1,    // depth
            true, // Plain
            1,    // fold_count
            EScoreFunction::Cosine,
            &cindex,
            &weight,
            n,
            n_features,
            n_bins,
            learning_rate,
            scaled_l2,
            &DeviceTrainConfig::default(),
        )
        .expect("session begin must not error on a covered config")
        .expect("covered config (depth1/RMSE/Plain/fold1/Cosine) must open a session");

        assert_eq!(session.n(), n, "session n must equal the fixture n (n={n})");

        // Grow `iterations` trees reusing the resident handles (NO re-upload per call).
        let mut device_trees = Vec::with_capacity(iterations);
        for _ in 0..iterations {
            // Oblivious resident session: `approx` is ignored (the resident approx is
            // authoritative), so a zero vector satisfies the length-agreement guard.
            let tree = session
                .grow_one(&vec![0.0_f64; n], &target, &[])
                .expect("grow_one must succeed on the clear-margin fixture");
            device_trees.push(tree);
        }

        let cpu = cpu_multi_tree_cosine(
            &target,
            &weight,
            &cindex,
            n,
            n_features,
            n_bins,
            iterations,
            learning_rate,
            scaled_l2,
        );

        assert_eq!(device_trees.len(), iterations);
        assert_eq!(cpu.len(), iterations);

        let mut run_abs = 0.0_f64;
        let mut run_rel = 0.0_f64;
        for (k, (dev, (cpu_split, cpu_leaf_of, cpu_leaf_values))) in
            device_trees.iter().zip(cpu.iter()).enumerate()
        {
            assert_eq!(
                dev.splits.len(),
                1,
                "device tree {k} must be a depth-1 stump (n={n})"
            );
            let (df, db, _one_hot) = dev.splits[0];
            assert_eq!(
                (df as usize, db as usize),
                *cpu_split,
                "device tree {k} split must match CPU Cosine first-wins (n={n}): \
                 device=({df},{db}) cpu={cpu_split:?}"
            );
            assert_eq!(
                &dev.leaf_of, cpu_leaf_of,
                "device tree {k} leaf_of must equal CPU forward-bit leaf_index (n={n})"
            );
            assert_eq!(
                dev.leaf_values.len(),
                cpu_leaf_values.len(),
                "device tree {k} leaf_values length must equal n_leaves (n={n})"
            );
            let (abs, rel) = max_divergence(&dev.leaf_values, cpu_leaf_values);
            run_abs = run_abs.max(abs);
            run_rel = run_rel.max(rel);
            println!(
                "[session_residency n={n} tree={k}] STRUCTURE match split={cpu_split:?}; \
                 REPORTED leaf-value abs={abs:.3e} rel={rel:.3e}"
            );
        }
        assert!(
            run_rel <= LEAF_BOUND || run_abs <= LEAF_BOUND,
            "device session leaf values (n={n}) diverged beyond the REPORTED bound: \
             abs={run_abs:.3e} rel={run_rel:.3e} (bound={LEAF_BOUND:.0e})"
        );

        // Sanity: the residual must actually decrease across iterations on this fixture — a
        // proof the resident der1 is chained (not re-derived from a stale zero approx). The
        // tree-0 and tree-4 splits agreeing with the CPU chained reference already implies
        // this; assert the reference itself moved (structure/values evolved).
        if n > 1 {
            let (_s0, _l0, v0) = &cpu[0];
            let (_s4, _l4, v4) = &cpu[iterations - 1];
            assert!(
                max_divergence(v0, v4).0 > 0.0,
                "residual should evolve across iterations (chained der1) (n={n})"
            );
        }

        // The session (client + resident handles) frees deterministically on drop here.
        drop(session);
    }
}

/// GDC-02 (T04): the TIGHT weighted-leaf-value self-oracle — the device leaf values
/// under a NON-uniform weight vector must equal
/// `calc_average(Σ(w·der1), Σw, scaled_l2)` per leaf at ε=1e-4, strictly tighter
/// than the generous multi-tree `LEAF_BOUND`. Before the weighted-der channel this
/// fails by ~the mean weight factor (`Σder1` vs `Σ(w·der1)` numerator).
#[test]
fn resident_leaf_values_match_weighted_calc_average() {
    if !cfg!(any(feature = "rocm", feature = "cuda")) {
        println!(
            "[GDC-02] SKIP resident_leaf_values_match_weighted_calc_average: active backend \
             lacks Atomic<u64> add (cpu/wgpu) — needs rocm/cuda"
        );
        return;
    }

    let n = 64usize;
    let n_features = 2usize;
    let n_bins = 16usize;
    let depth = 2usize;
    let l2 = 3.0_f64;
    let learning_rate = 0.3_f64;

    let target = ramp_centred(n);
    let weight = weight_mod5(n);
    assert!(
        weight.iter().any(|&w| (w - 1.0).abs() > 1e-12),
        "the fixture weight must be non-uniform or this oracle is vacuous"
    );
    let cindex = cindex_feature_major(n, n_features, n_bins);
    let scaled_l2 = cb_compute::scale_l2_reg(l2, sum_f64(&weight), n);

    let mut session = GpuTrainSession::begin(
        &Loss::Rmse,
        depth,
        true,
        1,
        EScoreFunction::Cosine,
        &cindex,
        &weight,
        n,
        n_features,
        n_bins,
        learning_rate,
        scaled_l2,
        &DeviceTrainConfig::default(),
    )
    .expect("session begin must not error on a covered config")
    .expect("covered config (depth2/RMSE/Plain/fold1/Cosine) must open a session");

    let tree = session
        .grow_one(&vec![0.0_f64; n], &target, &[])
        .expect("grow_one must succeed on the clear-margin fixture");

    // Tree 0: approx == 0 ⇒ der1[i] = target[i]. Re-derive the per-leaf weighted
    // reference from the DEVICE's own leaf_of routing (the structure is separately
    // oracled) so this assertion isolates the LEAF-VALUE formula.
    let n_leaves = 1usize << depth;
    assert_eq!(tree.leaf_values.len(), n_leaves);
    assert_eq!(tree.leaf_of.len(), n);
    let mut worst = 0.0_f64;
    for leaf in 0..n_leaves {
        let mut der_seg: Vec<f64> = Vec::new();
        let mut w_seg: Vec<f64> = Vec::new();
        for obj in 0..n {
            if tree.leaf_of[obj] as usize == leaf {
                der_seg.push(target[obj] * weight[obj]);
                w_seg.push(weight[obj]);
            }
        }
        let expected = cb_compute::calc_average(sum_f64(&der_seg), sum_f64(&w_seg), scaled_l2);
        let got = tree.leaf_values[leaf];
        let diff = (got - expected).abs();
        worst = worst.max(diff);
        assert!(
            diff <= 1e-4,
            "leaf {leaf}: device {got} != weighted calc_average reference {expected} \
             (|Δ|={diff:.3e} > 1e-4) — the leaf reduce is not consuming Σ(w·der1)"
        );
    }
    println!("[GDC-02] weighted leaf-value self-oracle worst |Δ| = {worst:.3e} (bound 1e-4)");
    drop(session);
}

/// The coverage gate (D-10-02): `begin` returns `None` (→ CPU fallback) for depth==0 /
/// non-RMSE-Logloss / non-Plain / fold_count>1 / unsupported score fn, and `Some` for the
/// covered depth>=1 RMSE/Logloss Plain fold-1 config (Phase 12 Plan 01: depth>1 now covered).
#[test]
fn session_residency_coverage_gate_declines_uncovered() {
    let n = 37usize;
    let n_features = 3usize;
    let n_bins = 32usize;
    let weight = weight_mod5(n);
    let cindex = cindex_feature_major(n, n_features, n_bins);
    let scaled_l2 = cb_compute::scale_l2_reg(3.0, sum_f64(&weight), n);
    let lr = 0.3_f64;

    let cfg = DeviceTrainConfig::default();
    let open = |loss: &Loss, depth: usize, plain: bool, folds: usize, sf: EScoreFunction| {
        GpuTrainSession::begin(
            loss, depth, plain, folds, sf, &cindex, &weight, n, n_features, n_bins, lr, scaled_l2,
            &cfg,
        )
        .expect("begin must not error while classifying coverage")
        .is_some()
    };

    // Covered: depth1 / RMSE / Plain / fold1 / Cosine.
    assert!(
        open(&Loss::Rmse, 1, true, 1, EScoreFunction::Cosine),
        "RMSE depth1 must be covered"
    );
    assert!(
        open(&Loss::Logloss, 1, true, 1, EScoreFunction::Cosine),
        "Logloss depth1 must be covered"
    );
    assert!(
        open(&Loss::CrossEntropy, 1, true, 1, EScoreFunction::L2),
        "CrossEntropy depth1 L2 must be covered"
    );

    // Phase 12 Plan 01 (GPUT-18, A3 gap): depth>1 is now DEVICE-COVERED (Phase-11 substrate);
    // the former `depth>1 must decline` assertion is INVERTED — a depth-2 Plain/fold1/RMSE
    // config now opens a session (the depth>1 grow self-oracle lives in session_depth_gt1_test).
    assert!(
        open(&Loss::Rmse, 2, true, 1, EScoreFunction::Cosine),
        "depth>1 must now be covered"
    );

    // Uncovered → None (CPU fallback).
    assert!(
        !open(&Loss::Rmse, 1, false, 1, EScoreFunction::Cosine),
        "non-Plain (Ordered) must decline"
    );
    assert!(
        !open(&Loss::Rmse, 1, true, 2, EScoreFunction::Cosine),
        "fold_count>1 must decline"
    );
    assert!(
        !open(&Loss::Mae, 1, true, 1, EScoreFunction::Cosine),
        "non-RMSE/Logloss loss must decline"
    );
}

// ─── FPP-01 (T05): the resident approx is seeded from `DeviceTrainConfig.bias` ──────────

/// ε for the resident-channel read-back (the device self-oracle bound, D-07).
const BIAS_EPS: f64 = 1e-4;

/// Open a covered depth-1 session with the given `bias` and `learning_rate`.
///
/// `learning_rate == 0.0` neutralises `apply_leaf_delta`, so the resident approx stays AT
/// the seed across grows — which is what lets the chained `der1` be compared against the
/// seed's own derivative rather than tree 2's.
fn bias_session(loss: &Loss, bias: f64, learning_rate: f64, n: usize) -> GpuTrainSession {
    let n_features = 2usize;
    let n_bins = 16usize;
    let weight = vec![1.0_f64; n];
    let cindex = cindex_feature_major(n, n_features, n_bins);
    let scaled_l2 = cb_compute::scale_l2_reg(3.0, sum_f64(&weight), n);

    let config = DeviceTrainConfig {
        bias,
        ..DeviceTrainConfig::default()
    };
    GpuTrainSession::begin(
        loss,
        1,
        true,
        1,
        EScoreFunction::Cosine,
        &cindex,
        &weight,
        n,
        n_features,
        n_bins,
        learning_rate,
        scaled_l2,
        &config,
    )
    .expect("session begin must not error on a covered config")
    .expect("covered config (depth1/Plain/fold1/Cosine) must open a session")
}

/// FPP-01, the direct seam assertion: `begin` seeds the resident approximant to
/// `vec![config.bias; n]`.
///
/// A device that ignored the bias would return all-zeros — off by exactly `1.75` at every
/// element, four orders of magnitude above ε. This is the discriminating assertion for the
/// whole bias track; the ≤1e-5 end-to-end consequence is T12's job.
#[test]
fn resident_approx_starts_from_config_bias() {
    if !cfg!(any(feature = "rocm", feature = "cuda")) {
        println!(
            "[FPP-01] SKIP resident_approx_starts_from_config_bias: active backend lacks \
             Atomic<u64> add (cpu/wgpu) — the resident grow path needs rocm/cuda"
        );
        return;
    }

    let n = 64usize;
    let bias = 1.75_f64;
    let session = bias_session(&Loss::Rmse, bias, 0.3, n);
    let approx = session
        .resident_approx_host()
        .expect("resident approx read-back must not fail");

    assert_eq!(approx.len(), n, "resident approx must be length n");
    for (i, &got) in approx.iter().enumerate() {
        assert!(
            (got - bias).abs() <= BIAS_EPS,
            "resident approx[{i}] = {got}, expected the seeded bias {bias} \
             (|Δ|={:.3e} > ε={BIAS_EPS:.0e}) — `begin` did not seed from config.bias",
            (got - bias).abs()
        );
    }
}

/// FPP-01's consequence on the derivative channel the split histogram actually consumes.
///
/// `learning_rate = 0.0` pins the resident approx at the seed, so the `der1` chained by the
/// first `grow_one` is exactly the SEED's derivative: `target - bias` under RMSE and
/// `target - sigmoid(bias)` under Logloss.
#[test]
fn resident_der1_starts_from_config_bias() {
    if !cfg!(any(feature = "rocm", feature = "cuda")) {
        println!("[FPP-01] SKIP resident_der1_starts_from_config_bias: needs rocm/cuda");
        return;
    }

    let n = 64usize;
    let bias = 1.75_f64;

    // RMSE: der1 = target - approx.
    let target = ramp_centred(n);
    let mut session = bias_session(&Loss::Rmse, bias, 0.0, n);
    session
        .grow_one(&vec![bias; n], &target, &[])
        .expect("grow_one must succeed");
    let der1 = session
        .resident_der1_host()
        .expect("der1 is resident after the first grow")
        .expect("der1 read-back must not fail");
    assert_eq!(der1.len(), n);
    for (i, &got) in der1.iter().enumerate() {
        let want = target[i] - bias;
        assert!(
            (got - want).abs() <= BIAS_EPS,
            "RMSE der1[{i}]: device {got} vs host reference target-bias {want} \
             (|Δ|={:.3e} > ε={BIAS_EPS:.0e}) — the resident approx was NOT seeded from \
             config.bias",
            (got - want).abs()
        );
    }

    // Logloss: der1 = target - sigmoid(approx). Binary labels, so sigmoid(bias) is the
    // whole discriminating factor.
    let labels: Vec<f64> = (0..n).map(|k| f64::from(u8::from(k % 3 == 0))).collect();
    let mut session = bias_session(&Loss::Logloss, bias, 0.0, n);
    session
        .grow_one(&vec![bias; n], &labels, &[])
        .expect("grow_one must succeed");
    let der1 = session
        .resident_der1_host()
        .expect("der1 is resident after the first grow")
        .expect("der1 read-back must not fail");
    let sigmoid_bias = 1.0 / (1.0 + (-bias).exp());
    for (i, &got) in der1.iter().enumerate() {
        let want = labels[i] - sigmoid_bias;
        assert!(
            (got - want).abs() <= BIAS_EPS,
            "Logloss der1[{i}]: device {got} vs host reference target-sigmoid(bias) {want} \
             (|Δ|={:.3e} > ε={BIAS_EPS:.0e})",
            (got - want).abs()
        );
    }
}

/// D-04: `bias == 0.0` must reproduce the former hardcoded `vec![0.0; n]` seed EXACTLY —
/// bit equality, not "within ε", because the uploaded bytes are literally the same.
#[test]
fn resident_approx_bias_zero_is_byte_unchanged() {
    if !cfg!(any(feature = "rocm", feature = "cuda")) {
        println!("[FPP-01] SKIP resident_approx_bias_zero_is_byte_unchanged: needs rocm/cuda");
        return;
    }

    let n = 64usize;
    let session = bias_session(&Loss::Rmse, 0.0, 0.3, n);
    let approx = session
        .resident_approx_host()
        .expect("resident approx read-back must not fail");
    for (i, &got) in approx.iter().enumerate() {
        assert_eq!(
            got.to_bits(),
            0.0_f64.to_bits(),
            "bias=0 resident approx[{i}] = {got}, expected exactly 0.0 — the zero-bias \
             path must stay BYTE-unchanged (D-04), not merely within ε"
        );
    }
}
