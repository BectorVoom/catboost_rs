//! Cross-oracle for the device-resident **host-light single-tree grow loop** (GPU-01
//! grow-loop slice, Phase 7.5 Plan C; D-7.5-02 / D-05): the GPU `grow_oblivious_tree`
//! driver over [`crate::SelectedRuntime`] grows one complete oblivious tree
//! device-resident — per level chaining the FROZEN 7.3 histogram fill → the Plan-B
//! scan/update → the Plan-A score + deterministic argmin → ONE O(1) ~16-byte
//! [`crate::gpu_runtime::BestSplit`] read-back → the Plan-C `partition_split` (forward-bit
//! doc-routing) → the Plan-C `partition_update` (per-partition Σ der1 / Σ weight reduce),
//! over persistent device buffers threaded through ONE `Client`, then reads back
//! ONLY the `2^depth` part-stats at the leaves and computes leaf values via the FROZEN
//! `cb_compute::calc_average` formula. Histograms / partitions / doc-routing stay
//! device-resident across launches (reading the full histogram/partition buffer to score
//! or partition on host is the FORBIDDEN D-05 hybrid).
//!
//! # The STRICT structure bar (SC-3 / D-7.5-06) vs the REPORTED leaf-value tolerance
//!
//! The GPU tree's STRUCTURE — the per-level split `(feature, bin)` sequence AND the
//! per-object leaf assignment (`leaf_of`) — must match the CPU reference EXACTLY on the
//! clear-gain-margin fixture (the strict bar). Leaf VALUES (computed via
//! `cb_compute::calc_average` over the read-back part-stats) are REPORTED within a
//! generous run-stable bound (f32 ~1e-3 wgpu / f64 ~1e-9 elsewhere) — informational, NOT
//! the GPU-06 epsilon (7.6's job). A structure mismatch on a near-tie boundary is the
//! tolerance boundary to REPORT, never signed off here.
//!
//! # D-7.5-04 boundary — transcribe, do NOT import `cb-train`
//!
//! `cb_compute` (a normal dep) is imported READ-ONLY for the leaf-value oracle
//! (`calc_average` / `scale_l2_reg`) and the score oracle (`l2_split_score` / `LeafStats`,
//! reused from the sibling `score_split` harness shape). The TREE-STRUCTURE oracle —
//! `cb_train::greedy_tensor_search_oblivious`'s strict-first-wins greedy search + the
//! forward-bit `cb_train::leaf_index` — is TRANSCRIBED VERBATIM here rather than imported
//! (the Plan-A landmine: importing `cb-train` pulls its `cb-backend = {path}` default-`cpu`
//! dependency into the test build graph, cargo feature unification then activates
//! `cb-backend/cpu` ALONGSIDE `rocm`/`wgpu`/`cuda`, `SelectedRuntime` resolves to the
//! CpuRuntime which lacks `Atomic<f64>`/`Atomic<f32>`, and the histogram fill cannot run
//! at all — see the 07.5-01 SUMMARY). The transcription cross-oracles against the EXACT
//! documented CPU semantics (`tree.rs:272-302`, `:486-580`).
//!
//! This runs on `rocm` in-env on gfx1100 (wave32) and builds/runs under every backend
//! over [`crate::SelectedRuntime`], like `kernels::score_split`/`pointwise_hist`.

use cubecl_runtime::runtime::Runtime;

use cb_core::sum_f64;

use crate::gpu_runtime::{
    launch_partition_hist2_into, launch_partition_split_into, launch_partition_update_into,
    launch_subtract_histograms_into, read_fixedpoint_hist_f64, read_part_stats_f64,
    read_u32_handle, upload_channel_floats,
};

/// The asserted run-stable leaf-VALUE divergence bound (REPORTED, not the GPU-06 epsilon —
/// 7.6's job): f32 magnitude (~1e-3) on wgpu (no f64 channel), f64 magnitude (~1e-9)
/// elsewhere — the SAME channel-driven split as `score_split::SCORE_BOUND`.
#[cfg(feature = "wgpu")]
const LEAF_BOUND: f64 = 1e-3;
#[cfg(not(feature = "wgpu"))]
const LEAF_BOUND: f64 = 1e-9;

/// Max abs / rel divergence over two equal-length buffers (the `score_split`/`pointwise_hist`
/// reporter shape — REPORT-not-sign-off, D-7.5-05).
fn max_divergence(device: &[f64], baseline: &[f64]) -> (f64, f64) {
    // Unconditional length check (WR-06): `debug_assert_eq!` is compiled out under
    // release, so a truncated device buffer would silently compare only the prefix and
    // report a spuriously low divergence. A length mismatch yields a sentinel infinite
    // divergence so any caller threshold check fails loudly.
    if device.len() != baseline.len() {
        return (f64::INFINITY, f64::INFINITY);
    }
    let mut max_abs = 0.0_f64;
    let mut max_rel = 0.0_f64;
    for (&d, &b) in device.iter().zip(baseline) {
        let abs = (d - b).abs();
        let rel = if b.abs() > 0.0 { abs / b.abs() } else { abs };
        max_abs = max_abs.max(abs);
        max_rel = max_rel.max(rel);
    }
    (max_abs, max_rel)
}

/// The FORWARD-bit leaf index — TRANSCRIBED VERBATIM from the FROZEN
/// `cb_train::leaf_index` (`tree.rs:272-280`): split `i` → bit `i`, `idx |= 1usize << i`.
/// `passes[i]` is whether the object passes split `i`. This is the parity-critical
/// convention `partition_split_kernel` must replicate (Pitfall 6).
fn cpu_leaf_index(passes: &[bool]) -> usize {
    let mut idx = 0usize;
    for (i, &p) in passes.iter().enumerate() {
        if p {
            idx |= 1usize << i;
        }
    }
    idx
}

/// Build a deterministic fixture for the grow-loop / partition cross-oracle: `n_features`
/// quantized features over `n_bins` bins each, with a CLEAR per-feature gain margin so
/// the greedy structure is unambiguous (Pitfall 2). Returns the FROZEN 7.3 inputs
/// `(der1, weight, cindex, indices)` in the `launch_pointwise_hist2_handle` layout
/// (`cindex[feature * n + obj]`, feature-major). Reuses the `score_split` fixture shape:
/// feature 0's bins climb monotonically with the object index so the der1 ramp aligns
/// with the bin axis (a clear best border), other features get a different deterministic
/// spread (lower gain).
fn make_fixture(
    n: usize,
    n_features: usize,
    n_bins: usize,
) -> (Vec<f64>, Vec<f64>, Vec<u32>, Vec<u32>) {
    // IN-04: composed from the shared `kernels::test_fixtures` primitives — byte-identical
    // to the prior inlined construction (the der1-based grow-loop / partition fixture).
    let der1 = crate::kernels::test_fixtures::ramp_centred(n);
    let weight = crate::kernels::test_fixtures::weight_mod5(n);
    let cindex = crate::kernels::test_fixtures::cindex_feature_major(n, n_features, n_bins);
    let indices = crate::kernels::test_fixtures::indices_identity(n);
    (der1, weight, cindex, indices)
}

/// The whole-dataset L2 score of ONE binary split `(feature, bin)` over the fixture —
/// the depth-1 stump score, TRANSCRIBED from the FROZEN
/// `cb_compute::{l2_split_score, LeafStats}` semantics (`score.rs:39-55`) + the leaf
/// partition `cindex[feature * n + obj] > bin` (forward-bit, == the device
/// `partition_split` test). LEFT leaf = bins `0..=bin`, RIGHT leaf = bins `bin+1..`.
/// Each side's Σ der1 / Σ weight is folded in ASCENDING OBJECT ORDER via `sum_f64`
/// (NEVER naive `.sum()`, D-08), matching `cb_compute::reduce_leaf_stats`. This is the
/// inline transcription the D-7.5-04 boundary mandates (do NOT import `cb-train`).
fn cpu_stump_score(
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
        // Forward-bit pass test == the device `partition_split_kernel` (`cindex > bin`).
        if (cindex[feature * n + obj] as usize) > bin {
            right_der.push(der1[obj]);
            right_w.push(weight[obj]);
        } else {
            left_der.push(der1[obj]);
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
    // L2 score = Σ add_leaf_plain(leaf) over the two leaves (l2_split_score:49-55).
    cb_compute::l2_split_score(&[left, right], scaled_l2)
}

/// The inline CPU greedy LEVEL-0 search — the strict-first-wins L2 argmax over the
/// candidates in upstream ascending `(feature, bin)` order, TRANSCRIBED from
/// `cb_train::greedy_tensor_search_oblivious` + `cb_train::select_best_candidate`
/// (`tree.rs:291-302`, `:486-643`): iterate features ascending, bins ascending, keep the
/// FIRST candidate whose score STRICTLY exceeds the running best (strict `>`, NOT `>=` —
/// the load-bearing first-wins tie-break, Pitfall 1). Returns the chosen `(feature, bin)`
/// or `None` if no candidate exists. Mirrors the device's lowest-`(feature, bin)`-index
/// tie-break so the two agree on a near-tie (Pattern 4).
fn cpu_best_stump(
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
        // WR-05: enumerate only `0..n_bins - 1` real split borders, in EXACT lockstep
        // with the device `find_optimal_split_kernel` argmin guard (`border < n_bins -
        // 1`) and the `gpu_runtime` host winner decode. The trailing `bin == n_bins - 1`
        // is the no-op (all-LEFT) non-split upstream never enumerates.
        let last_real = n_bins.saturating_sub(1);
        for bin in 0..last_real {
            let score = cpu_stump_score(der1, weight, cindex, n, feature, bin, scaled_l2);
            // STRICT `>` (first-wins on equal score, ascending (feature, bin) order).
            if score > best_score {
                best_score = score;
                best = Some((feature, bin));
            }
        }
    }
    best
}

/// The whole-dataset **Cosine** score of ONE binary split `(feature, bin)` over the
/// fixture — the depth-1 stump score under the catboost DEFAULT score function,
/// TRANSCRIBED from the FROZEN `cb_compute::cosine_split_score` (`score.rs:73-85`) over
/// the SAME left/right leaf partition as [`cpu_stump_score`] (forward-bit
/// `cindex[feature * n + obj] > bin`, == the device `partition_split`). Each side's
/// Σ der1 / Σ weight is folded in ASCENDING OBJECT ORDER via `sum_f64` (D-08). This is
/// the inline transcription the D-7.5-04 boundary mandates (do NOT import `cb-train`);
/// the SCORE oracle `cosine_split_score` is read-only from `cb-compute` (already a dep).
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
            right_der.push(der1[obj]);
            right_w.push(weight[obj]);
        } else {
            left_der.push(der1[obj]);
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
    // Cosine score = num / sqrt(1e-100 + Σ avg²·weight) (cosine_split_score:73-85).
    cb_compute::cosine_split_score(&[left, right], scaled_l2)
}

/// The inline CPU greedy LEVEL-0 search under the **Cosine** score function — the
/// strict-first-wins Cosine argmax over the candidates in ascending `(feature, bin)`
/// order (the Cosine sibling of [`cpu_best_stump`]; `tree.rs:291-302` with the score fn
/// set to Cosine, the catboost default). Strict `>` (NOT `>=`) — the load-bearing
/// first-wins tie-break (Pitfall 1). Mirrors the device's lowest-`(feature, bin)`-index
/// tie-break so the two agree on a near-tie (Pattern 4).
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
        // WR-05: enumerate only `0..n_bins - 1` real split borders (lockstep with the
        // device argmin guard and the L2 sibling `cpu_best_stump`); the trailing border
        // is the no-op non-split upstream never enumerates.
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

/// The inline CPU greedy DEPTH-N oblivious search (Phase 11 Plan 03, GPUT-05) — the strict-
/// first-wins argmax over the candidates in ascending `(feature, bin)` order, generalized from
/// the depth-1 stumps ([`cpu_best_stump`] / [`cpu_best_stump_cosine`]) to a full depth-`depth`
/// oblivious tree. Per level: score each candidate `(feature, bin)` by the chosen score fn
/// (`SCORE_FN_COSINE` / `SCORE_FN_L2`) over ALL `2 * 2^level` resulting leaves (each current
/// partition splits into left = `cindex <= bin` / right = `cindex > bin`, forward-bit), keep the
/// FIRST candidate whose score STRICTLY exceeds the running best (Pitfall 1), then apply the
/// forward-bit split `leaf_of |= (pass as u32) << level`. Returns `(splits, final leaf_of)`.
///
/// Each leaf's Σ der1 / Σ weight is folded in ASCENDING OBJECT ORDER via `sum_f64` (D-08); the
/// leaves are ordered `[part0-left, part0-right, part1-left, part1-right, …]` — the SAME
/// left-then-right per-partition order the device `find_optimal_split_partition_kernel`
/// accumulates, so the two agree bit-for-bit up to the fixed-point rounding. This is the inline
/// transcription the D-7.5-04 boundary mandates (do NOT import `cb-train`); the SCORE oracles
/// `l2_split_score` / `cosine_split_score` are read-only from `cb-compute` (already a dep).
fn cpu_greedy_oblivious(
    der1: &[f64],
    weight: &[f64],
    cindex: &[u32],
    n: usize,
    n_features: usize,
    n_bins: usize,
    depth: usize,
    scaled_l2: f64,
    score_fn: u32,
) -> (Vec<(usize, usize)>, Vec<u32>) {
    let mut leaf_of = vec![0u32; n];
    let mut splits: Vec<(usize, usize)> = Vec::with_capacity(depth);

    for level in 0..depth {
        let n_parts = 1usize << level;
        let last_real = n_bins.saturating_sub(1);
        let mut best: Option<(usize, usize)> = None;
        let mut best_score = f64::NEG_INFINITY;

        for feature in 0..n_features {
            for bin in 0..last_real {
                // Bucket each object into (partition, side) — side 0 = left (cindex <= bin),
                // side 1 = right (cindex > bin, forward-bit pass).
                let mut acc: Vec<(Vec<f64>, Vec<f64>)> =
                    (0..n_parts * 2).map(|_| (Vec::new(), Vec::new())).collect();
                for obj in 0..n {
                    let part = leaf_of[obj] as usize;
                    let pass = (cindex[feature * n + obj] as usize) > bin;
                    let slot = part * 2 + usize::from(pass);
                    acc[slot].0.push(der1[obj]);
                    acc[slot].1.push(weight[obj]);
                }
                let leaves: Vec<cb_compute::LeafStats> = acc
                    .iter()
                    .map(|(d, w)| cb_compute::LeafStats {
                        sum_weighted_delta: sum_f64(d),
                        sum_weight: sum_f64(w),
                    })
                    .collect();
                let score = if score_fn == crate::kernels::SCORE_FN_COSINE {
                    cb_compute::cosine_split_score(&leaves, scaled_l2)
                } else {
                    cb_compute::l2_split_score(&leaves, scaled_l2)
                };
                if score > best_score {
                    best_score = score;
                    best = Some((feature, bin));
                }
            }
        }

        let (feature, bin) =
            best.expect("CPU depth-N reference must find a candidate at each level");
        splits.push((feature, bin));
        for obj in 0..n {
            let pass = (cindex[feature * n + obj] as usize) > bin;
            if pass {
                leaf_of[obj] |= 1u32 << level;
            }
        }
    }

    (splits, leaf_of)
}

// ===========================================================================
// Partition primitives self-oracle (Phase 7.5 Plan C, Task 1): the device
// `partition_split_kernel` forward-bit doc-routing reorder must match the CPU
// `leaf_index` per object EXACTLY (Pitfall 6 — the SC-3 structure check), and the device
// `partition_update_kernel` per-partition Σ der1 / Σ weight reduce must match the host
// ORDERED `sum_f64` per-leaf reference within the reported tolerance (D-7.5-05). The bulk
// doc-routing stays device-resident (handle-in / handle-out); only the test reads the
// final leaf_of / part-stats back to assert parity.
// ===========================================================================

mod partition {
    use super::*;

    /// Apply a known split sequence on-device via repeated `launch_partition_split_into`
    /// (threading ONE client, all handles device-resident), read back the final per-object
    /// `leaf_of`, and assert it equals the CPU `leaf_index` over the SAME split sequence
    /// for EVERY object (forward-bit order, bit `i` for split `i` — Pitfall 6).
    #[test]
    fn leaf_of_matches_cpu_leaf_index() {
        let n_features = 3usize;
        let n_bins = 32usize;

        for &n in &[1usize, 37usize, 1000usize] {
            let (der1, _weight, cindex, indices) = make_fixture(n, n_features, n_bins);

            // A known DEPTH-6 split sequence (Phase 11 Plan 03: extended from 3 to 6 levels for
            // the 2^level slot addressing, Pitfall 6). (feature, bin) per level; the CPU
            // passes-test is `cindex bin > bin`. Features cycle over the 3 available; borders
            // vary so the forward-bit routing exercises all 6 leaf bits.
            let splits: Vec<(usize, usize)> =
                vec![(0, 15), (1, 10), (2, 20), (0, 7), (1, 22), (2, 4)];

            let device = <crate::SelectedRuntime as Runtime>::Device::default();
            let client = <crate::SelectedRuntime as Runtime>::client(&device);

            // Resident handles uploaded ONCE (the grow-loop seam: one client, persistent
            // buffers). der1 is threaded to keep the kernel's F generic real.
            let der1_h = upload_channel_floats(&client, &der1);
            let cindex_h = client.create(cubecl::bytes::Bytes::from_elems(cindex.clone()));
            let indices_h = client.create(cubecl::bytes::Bytes::from_elems(indices.clone()));
            // leaf_of starts all-zero (every object in partition 0).
            let mut leaf_of_h = client.create(cubecl::bytes::Bytes::from_elems(vec![0u32; n]));

            let cindex_stride = n_features * n;
            for (level, &(feature, bin)) in splits.iter().enumerate() {
                leaf_of_h = launch_partition_split_into(
                    &client,
                    der1_h.clone(),
                    cindex_h.clone(),
                    indices_h.clone(),
                    leaf_of_h,
                    n,
                    cindex_stride,
                    feature as u32,
                    bin as u32,
                    level as u32,
                )
                .expect("partition split must launch");
            }

            let device_leaf_of = read_u32_handle(&client, leaf_of_h).expect("read leaf_of");

            // CPU reference: forward-bit leaf_index over the same passes per object.
            let cpu_leaf_of: Vec<u32> = (0..n)
                .map(|obj| {
                    let passes: Vec<bool> = splits
                        .iter()
                        .map(|&(feature, bin)| (cindex[feature * n + obj] as usize) > bin)
                        .collect();
                    cpu_leaf_index(&passes) as u32
                })
                .collect();

            assert_eq!(
                device_leaf_of.len(),
                cpu_leaf_of.len(),
                "device leaf_of length must equal n (n={n})"
            );
            assert_eq!(
                device_leaf_of, cpu_leaf_of,
                "device partition_split leaf_of must equal CPU leaf_index forward-bit (n={n})"
            );
        }
    }

    /// After applying a split sequence, the device `partition_update_kernel` per-partition
    /// Σ der1 / Σ weight must equal the host ORDERED `sum_f64` per-leaf reference within
    /// the reported tolerance (D-7.5-05). Validates the per-partition reduce
    /// (== upstream `UpdatePartitionProps`) over the SAME device-resident routing.
    #[cfg_attr(
        not(feature = "rocm"),
        ignore = "requires GPU channel-atomic-add; only the rocm backend is expected to have it"
    )]
    #[test]
    fn update_matches_ordered_reference() {
        crate::gpu_runtime::skip_unless_channel_atomics!();
        let n_features = 3usize;
        let n_bins = 32usize;

        for &n in &[1usize, 37usize, 1000usize] {
            let (der1, weight, cindex, indices) = make_fixture(n, n_features, n_bins);
            // A distinct synthetic per-object der2 (NON-positive, the hessian convention) so the
            // 3rd channel Σ(der2·weight) is exercised with a value distinct from der1/weight.
            let der2: Vec<f64> = (0..n).map(|i| -(0.5 + (i % 7) as f64 * 0.25)).collect();
            let splits: Vec<(usize, usize)> = vec![(0, 15), (1, 10)];
            let depth = splits.len();
            let n_parts = 1usize << depth;

            let device = <crate::SelectedRuntime as Runtime>::Device::default();
            let client = <crate::SelectedRuntime as Runtime>::client(&device);

            let der1_h = upload_channel_floats(&client, &der1);
            let weight_h = upload_channel_floats(&client, &weight);
            let der2_h = upload_channel_floats(&client, &der2);
            let cindex_h = client.create(cubecl::bytes::Bytes::from_elems(cindex.clone()));
            let indices_h = client.create(cubecl::bytes::Bytes::from_elems(indices.clone()));
            let mut leaf_of_h = client.create(cubecl::bytes::Bytes::from_elems(vec![0u32; n]));

            let cindex_stride = n_features * n;
            for (level, &(feature, bin)) in splits.iter().enumerate() {
                leaf_of_h = launch_partition_split_into(
                    &client,
                    der1_h.clone(),
                    cindex_h.clone(),
                    indices_h.clone(),
                    leaf_of_h,
                    n,
                    cindex_stride,
                    feature as u32,
                    bin as u32,
                    level as u32,
                )
                .expect("partition split must launch");
            }

            // Device per-partition reduce (the leaf_of handle is consumed; clone it so the
            // host reference can read the SAME routing back). 3-channel: Σder1 / Σweight /
            // Σ(der2·weight) (GPUT-07).
            let part_stats_h = launch_partition_update_into(
                &client,
                der1_h.clone(),
                weight_h.clone(),
                der2_h.clone(),
                indices_h.clone(),
                leaf_of_h.clone(),
                n,
                n_parts,
            )
            .expect("partition update must launch");
            let device_stats = read_part_stats_f64(&client, part_stats_h).expect("read part-stats");

            // Host ordered reference: read the device routing back, fold each partition's
            // der1/weight/(der2·weight) in ascending object order via sum_f64 (NEVER naive
            // .sum(), D-08). The der2 channel folds weight per obj (A3), matching the kernel.
            let device_leaf_of = read_u32_handle(&client, leaf_of_h).expect("read leaf_of");
            let mut baseline = vec![0.0_f64; n_parts * 3];
            for part in 0..n_parts {
                let mut der_seg: Vec<f64> = Vec::new();
                let mut w_seg: Vec<f64> = Vec::new();
                let mut h_seg: Vec<f64> = Vec::new();
                for obj in 0..n {
                    if device_leaf_of[obj] as usize == part {
                        der_seg.push(der1[obj]);
                        w_seg.push(weight[obj]);
                        h_seg.push(der2[obj] * weight[obj]);
                    }
                }
                baseline[part * 3] = sum_f64(&der_seg);
                baseline[part * 3 + 1] = sum_f64(&w_seg);
                baseline[part * 3 + 2] = sum_f64(&h_seg);
            }

            assert_eq!(
                device_stats.len(),
                baseline.len(),
                "device part-stats length must equal n_parts * 3 (n={n})"
            );
            let (abs, rel) = max_divergence(&device_stats, &baseline);
            println!(
                "[partition_update n={n}] REPORTED max abs_div={abs:.3e} rel_div={rel:.3e} \
                 (bound={LEAF_BOUND:.0e})"
            );
            assert!(
                rel <= LEAF_BOUND || abs <= LEAF_BOUND,
                "device partition_update (n={n}) diverged too far: abs={abs:.3e} rel={rel:.3e} \
                 (bound={LEAF_BOUND:.0e})"
            );
        }
    }
}

// ===========================================================================
// Single-tree cross-oracle (Phase 7.5 Plan C, Task 2; SC-3): grow ONE oblivious tree
// device-resident via `grow_oblivious_tree` and assert its STRUCTURE (the split
// `(feature, bin)` sequence AND the per-object `leaf_of`) matches the inline CPU
// greedy-search transcription (`cb_train::greedy_tensor_search_oblivious` /
// `leaf_index`) EXACTLY — the strict bar. Leaf-value divergence vs
// `cb_compute::calc_average` is REPORTED within the run-stable bound (NOT the GPU-06
// epsilon — 7.6's job). The loop is host-light: only the O(1) BestSplit per level + ONE
// 2^depth part-stats read-back cross host<->device (D-05, enforced by construction in
// `grow_oblivious_tree`).
// ===========================================================================

mod single_tree {
    use super::*;
    use crate::gpu_runtime::grow_oblivious_tree;

    /// The per-tree L2 scaling — `cb_compute::scale_l2_reg(l2, Σweight, n)`. For the
    /// fixture's per-object weights this is the FROZEN per-tree scaling the CPU oracle
    /// and the device leaf-value step both consume.
    fn scaled_l2_for(weight: &[f64], n: usize, l2: f64) -> f64 {
        let sum_w = sum_f64(weight);
        cb_compute::scale_l2_reg(l2, sum_w, n)
    }

    /// Grow a depth-1 oblivious tree (the MVP vertical slice: one split / stump, the
    /// strict O(1)-per-level device-resident path) on the clear-gain-margin fixture and
    /// assert the device STRUCTURE matches the inline CPU greedy search EXACTLY (split
    /// `(feature, bin)` + per-object `leaf_of` == `leaf_index`), then REPORT the
    /// leaf-value divergence vs `cb_compute::calc_average`. f64 channel (rocm/cuda/cpu)
    /// and f32 channel (wgpu) both run over `SelectedRuntime`.
    #[test]
    fn matches_cpu_greedy_search() {
        // WR-02 (Phase 11 review): the depth-1 grow path now routes through the fixed-point
        // `Atomic<u64>` partition-histogram fill, which cpu/wgpu cannot run (no u64 atomic add).
        // Gate like the depth-6 tests so this SKIPs (not errors) on cpu/wgpu.
        if !cfg!(any(feature = "rocm", feature = "cuda")) {
            println!(
                "[11] SKIP matches_cpu_greedy_search: active backend lacks Atomic<u64> add \
                 (cpu/wgpu) — the fixed-point partition histogram path needs rocm/cuda"
            );
            return;
        }

        let n_features = 3usize;
        let n_bins = 32usize;
        let depth = 1usize;
        let l2 = 3.0_f64;

        for &n in &[1usize, 37usize, 1000usize] {
            let (der1, weight, cindex, indices) = make_fixture(n, n_features, n_bins);
            let scaled_l2 = scaled_l2_for(&weight, n, l2);

            // Device: grow the tree host-light over SelectedRuntime.
            let tree = grow_oblivious_tree(
                &der1,
                &weight,
                &cindex,
                &indices,
                n_bins,
                n_features,
                depth,
                scaled_l2,
                crate::kernels::SCORE_FN_L2,
            )
            .expect("grow_oblivious_tree must succeed on the clear-margin fixture");

            // CPU reference: the strict-first-wins level-0 stump (inline transcription).
            let cpu_split =
                cpu_best_stump(&der1, &weight, &cindex, n, n_features, n_bins, scaled_l2)
                    .expect("CPU reference must find a candidate split");

            // (A) STRUCTURE — the split (feature, bin) sequence must match EXACTLY.
            assert_eq!(
                tree.splits.len(),
                depth,
                "device tree must have exactly `depth` splits (n={n})"
            );
            let (dev_feat, dev_bin, _dev_one_hot) = tree.splits[0];
            assert_eq!(
                (dev_feat as usize, dev_bin as usize),
                cpu_split,
                "device split (feature, bin) must match CPU greedy first-wins (n={n}): \
                 device=({dev_feat}, {dev_bin}) cpu={cpu_split:?}"
            );

            // (B) STRUCTURE — per-object leaf_of must equal CPU leaf_index over the SAME
            //     split (forward-bit, Pitfall 6) for EVERY object.
            let (cpu_feature, cpu_bin) = cpu_split;
            let cpu_leaf_of: Vec<u32> = (0..n)
                .map(|obj| {
                    let passes = [(cindex[cpu_feature * n + obj] as usize) > cpu_bin];
                    cpu_leaf_index(&passes) as u32
                })
                .collect();
            assert_eq!(
                tree.leaf_of, cpu_leaf_of,
                "device leaf_of must equal CPU leaf_index forward-bit (n={n})"
            );

            // (C) LEAF VALUES — REPORTED divergence vs the CPU calc_average over the SAME
            //     leaf partition (NOT signed off — 7.6 owns the epsilon, D-7.5-05).
            let n_leaves = 1usize << depth;
            let mut cpu_leaf_values = vec![0.0_f64; n_leaves];
            for leaf in 0..n_leaves {
                let mut der_seg: Vec<f64> = Vec::new();
                let mut w_seg: Vec<f64> = Vec::new();
                for obj in 0..n {
                    if cpu_leaf_of[obj] as usize == leaf {
                        der_seg.push(der1[obj]);
                        w_seg.push(weight[obj]);
                    }
                }
                cpu_leaf_values[leaf] =
                    cb_compute::calc_average(sum_f64(&der_seg), sum_f64(&w_seg), scaled_l2);
            }
            assert_eq!(
                tree.leaf_values.len(),
                cpu_leaf_values.len(),
                "device leaf_values length must equal n_leaves (n={n})"
            );
            let (abs, rel) = max_divergence(&tree.leaf_values, &cpu_leaf_values);
            println!(
                "[single_tree n={n}] STRUCTURE match: split={cpu_split:?}; REPORTED leaf-value \
                 max abs_div={abs:.3e} rel_div={rel:.3e} (bound={LEAF_BOUND:.0e})"
            );
            assert!(
                rel <= LEAF_BOUND || abs <= LEAF_BOUND,
                "device leaf values (n={n}) diverged beyond the REPORTED bound: \
                 abs={abs:.3e} rel={rel:.3e} (bound={LEAF_BOUND:.0e})"
            );
        }
    }

    /// Grow a depth-1 oblivious tree with `score_fn = Cosine` (the catboost DEFAULT score
    /// function, a PRIMARY path alongside L2 — D-7.5-01) on the clear-gain-margin fixture
    /// and assert the device STRUCTURE matches the inline CPU **Cosine** greedy search
    /// EXACTLY (split `(feature, bin)` + per-object `leaf_of` == `leaf_index`), then REPORT
    /// the leaf-value divergence vs `cb_compute::calc_average` (leaf values are computed the
    /// SAME way regardless of score fn — the score fn only drives the split SELECTION). The
    /// device argmin under Cosine must pick the SAME split as `cpu_best_stump_cosine`; a
    /// mismatch is the REPORTED tolerance boundary, never signed off (7.6's epsilon).
    #[test]
    fn cosine_matches_cpu_cosine_greedy_search() {
        // WR-02 (Phase 11 review): depth-1 grow routes through the fixed-point `Atomic<u64>`
        // partition-histogram fill — SKIP (not error) on cpu/wgpu, matching the depth-6 tests.
        if !cfg!(any(feature = "rocm", feature = "cuda")) {
            println!(
                "[11] SKIP cosine_matches_cpu_cosine_greedy_search: active backend lacks \
                 Atomic<u64> add (cpu/wgpu) — the fixed-point partition histogram path needs \
                 rocm/cuda"
            );
            return;
        }

        let n_features = 3usize;
        let n_bins = 32usize;
        let depth = 1usize;
        let l2 = 3.0_f64;

        for &n in &[1usize, 37usize, 1000usize] {
            let (der1, weight, cindex, indices) = make_fixture(n, n_features, n_bins);
            let scaled_l2 = scaled_l2_for(&weight, n, l2);

            // Device: grow the tree host-light over SelectedRuntime with the Cosine arm.
            let tree = grow_oblivious_tree(
                &der1,
                &weight,
                &cindex,
                &indices,
                n_bins,
                n_features,
                depth,
                scaled_l2,
                crate::kernels::SCORE_FN_COSINE,
            )
            .expect("grow_oblivious_tree (Cosine) must succeed on the clear-margin fixture");

            // CPU reference: the strict-first-wins level-0 stump under the COSINE score fn.
            let cpu_split =
                cpu_best_stump_cosine(&der1, &weight, &cindex, n, n_features, n_bins, scaled_l2)
                    .expect("CPU Cosine reference must find a candidate split");

            // (A) STRUCTURE — the split (feature, bin) must match the CPU Cosine reference EXACTLY.
            assert_eq!(
                tree.splits.len(),
                depth,
                "device Cosine tree must have exactly `depth` splits (n={n})"
            );
            let (dev_feat, dev_bin, _dev_one_hot) = tree.splits[0];
            assert_eq!(
                (dev_feat as usize, dev_bin as usize),
                cpu_split,
                "device Cosine split (feature, bin) must match CPU Cosine greedy first-wins \
                 (n={n}): device=({dev_feat}, {dev_bin}) cpu={cpu_split:?}"
            );

            // (B) STRUCTURE — per-object leaf_of must equal CPU leaf_index over the SAME split.
            let (cpu_feature, cpu_bin) = cpu_split;
            let cpu_leaf_of: Vec<u32> = (0..n)
                .map(|obj| {
                    let passes = [(cindex[cpu_feature * n + obj] as usize) > cpu_bin];
                    cpu_leaf_index(&passes) as u32
                })
                .collect();
            assert_eq!(
                tree.leaf_of, cpu_leaf_of,
                "device Cosine leaf_of must equal CPU leaf_index forward-bit (n={n})"
            );

            // (C) LEAF VALUES — REPORTED divergence vs CPU calc_average over the SAME leaf
            //     partition (leaf values are score-fn-independent; NOT signed off — 7.6's epsilon).
            let n_leaves = 1usize << depth;
            let mut cpu_leaf_values = vec![0.0_f64; n_leaves];
            for leaf in 0..n_leaves {
                let mut der_seg: Vec<f64> = Vec::new();
                let mut w_seg: Vec<f64> = Vec::new();
                for obj in 0..n {
                    if cpu_leaf_of[obj] as usize == leaf {
                        der_seg.push(der1[obj]);
                        w_seg.push(weight[obj]);
                    }
                }
                cpu_leaf_values[leaf] =
                    cb_compute::calc_average(sum_f64(&der_seg), sum_f64(&w_seg), scaled_l2);
            }
            assert_eq!(
                tree.leaf_values.len(),
                cpu_leaf_values.len(),
                "device Cosine leaf_values length must equal n_leaves (n={n})"
            );
            let (abs, rel) = max_divergence(&tree.leaf_values, &cpu_leaf_values);
            println!(
                "[cosine_single_tree n={n}] STRUCTURE match: split={cpu_split:?}; REPORTED \
                 leaf-value max abs_div={abs:.3e} rel_div={rel:.3e} (bound={LEAF_BOUND:.0e})"
            );
            assert!(
                rel <= LEAF_BOUND || abs <= LEAF_BOUND,
                "device Cosine leaf values (n={n}) diverged beyond the REPORTED bound: \
                 abs={abs:.3e} rel={rel:.3e} (bound={LEAF_BOUND:.0e})"
            );
        }
    }

    /// GPUT-05 (Phase 11 Plan 03): `depth > 1` is now DEVICE-COVERED — the former typed
    /// forward-dependency reject is GONE. A depth-2 tree grows WITHOUT error and produces the
    /// right shape (2 splits, `2^2 = 4` leaf values). INVERTS the old
    /// `depth_gt_one_is_tracked_forward_dependency` assertion (the depth-6 structure/value
    /// parity is the `depth6_rmse_grow_matches_cpu` oracle below).
    #[test]
    fn depth_gt_one_is_device_covered() {
        // WR-02 (Phase 11 review): grow routes through the fixed-point `Atomic<u64>` partition
        // fill — SKIP (not error) on cpu/wgpu, matching the depth-6 tests.
        if !cfg!(any(feature = "rocm", feature = "cuda")) {
            println!(
                "[11] SKIP depth_gt_one_is_device_covered: active backend lacks Atomic<u64> add \
                 (cpu/wgpu) — the fixed-point partition histogram path needs rocm/cuda"
            );
            return;
        }

        let n_features = 2usize;
        // n_bins in the partition-fill one-byte non-binary family {32,64,128,256} (GPUT-05 MVP;
        // the half-byte/binary families for depth>1 are a follow-up).
        let n_bins = 32usize;
        let n = 50usize;
        let (der1, weight, cindex, indices) = make_fixture(n, n_features, n_bins);
        let scaled_l2 = scaled_l2_for(&weight, n, 3.0);

        let tree = grow_oblivious_tree(
            &der1,
            &weight,
            &cindex,
            &indices,
            n_bins,
            n_features,
            2,
            scaled_l2,
            crate::kernels::SCORE_FN_L2,
        )
        .expect("depth > 1 must now grow on device (GPUT-05), not surface a reject");
        assert_eq!(
            tree.splits.len(),
            2,
            "a depth-2 tree must have exactly 2 splits"
        );
        assert_eq!(
            tree.leaf_values.len(),
            1usize << 2,
            "a depth-2 tree must have 2^2 = 4 leaf values"
        );
        assert_eq!(tree.leaf_of.len(), n, "leaf_of must be length n");
        // Every object lands in one of the 4 leaves.
        assert!(
            tree.leaf_of.iter().all(|&p| (p as usize) < 4),
            "every object's leaf must be < 2^depth (4)"
        );
    }

    /// GPUT-05 depth-6 grow self-oracle (Phase 11 Plan 03): grow a full DEPTH-6 oblivious tree
    /// on device from a deterministic RMSE fixture and assert its STRUCTURE matches the inline
    /// CPU depth-N greedy search EXACTLY — the per-level split `(feature, bin)` sequence AND the
    /// per-object `leaf_of` (== `cpu_leaf_index` over the full 6-level forward-bit sequence, the
    /// 2^level slot addressing, Pitfall 6) — then REPORT the leaf-value divergence vs the CPU
    /// `calc_average` reference within the ε=1e-4 GPU bar (D-04). Uses the catboost DEFAULT
    /// Cosine score fn (the depth-6 fixture's pinned A2), so the device partition scorer and the
    /// CPU `cosine_split_score` reference agree. Runs over `SelectedRuntime` (rocm in-env on
    /// gfx1100; the fixed-point partition histogram path needs `Atomic<u64>` — skips on
    /// cpu/wgpu, the Phase-7.6 WR-01 anti-false-pass convention).
    #[test]
    fn depth6_rmse_grow_matches_cpu() {
        if !cfg!(any(feature = "rocm", feature = "cuda")) {
            println!(
                "[11-03] SKIP depth6_rmse_grow_matches_cpu: active backend lacks Atomic<u64> add \
                 (cpu/wgpu) — the fixed-point partition histogram path needs rocm/cuda"
            );
            return;
        }

        const GROW_EPS: f64 = 1e-4;
        let n_features = 3usize;
        let n_bins = 32usize;
        let depth = 6usize;
        let l2 = 3.0_f64;
        let score_fn = crate::kernels::SCORE_FN_COSINE;

        // Enough objects to populate a non-trivial fraction of the 2^6 = 64 leaves.
        for &n in &[200usize, 2000usize] {
            let (der1, weight, cindex, indices) = make_fixture(n, n_features, n_bins);
            let scaled_l2 = scaled_l2_for(&weight, n, l2);

            // Device: grow the full depth-6 tree host-light over SelectedRuntime.
            let tree = grow_oblivious_tree(
                &der1, &weight, &cindex, &indices, n_bins, n_features, depth, scaled_l2, score_fn,
            )
            .expect("depth-6 grow_oblivious_tree must succeed on the clear-margin fixture");

            // CPU reference: the strict-first-wins depth-6 greedy search under the Cosine score.
            let (cpu_splits, cpu_leaf_of) = cpu_greedy_oblivious(
                &der1, &weight, &cindex, n, n_features, n_bins, depth, scaled_l2, score_fn,
            );

            // (A) STRUCTURE — the full 6-level split (feature, bin) sequence must match EXACTLY.
            assert_eq!(
                tree.splits.len(),
                depth,
                "device tree must have exactly depth splits (n={n})"
            );
            let device_splits: Vec<(usize, usize)> = tree
                .splits
                .iter()
                .map(|&(f, b, _)| (f as usize, b as usize))
                .collect();
            assert_eq!(
                device_splits, cpu_splits,
                "device depth-6 split sequence must match CPU Cosine greedy first-wins (n={n}): \
                 device={device_splits:?} cpu={cpu_splits:?}"
            );

            // (B) STRUCTURE — per-object leaf_of must equal CPU leaf_index over the SAME depth-6
            //     forward-bit sequence for EVERY object (the 2^level slot addressing, Pitfall 6).
            assert_eq!(
                tree.leaf_of, cpu_leaf_of,
                "device depth-6 leaf_of must equal CPU leaf_index forward-bit (n={n})"
            );

            // (C) LEAF VALUES — divergence vs CPU calc_average over the SAME 64-leaf partition,
            //     within the ε=1e-4 GPU bar (leaf values are score-fn-independent).
            let n_leaves = 1usize << depth;
            let mut cpu_leaf_values = vec![0.0_f64; n_leaves];
            for leaf in 0..n_leaves {
                let mut der_seg: Vec<f64> = Vec::new();
                let mut w_seg: Vec<f64> = Vec::new();
                for obj in 0..n {
                    if cpu_leaf_of[obj] as usize == leaf {
                        der_seg.push(der1[obj]);
                        w_seg.push(weight[obj]);
                    }
                }
                cpu_leaf_values[leaf] =
                    cb_compute::calc_average(sum_f64(&der_seg), sum_f64(&w_seg), scaled_l2);
            }
            assert_eq!(
                tree.leaf_values.len(),
                cpu_leaf_values.len(),
                "device depth-6 leaf_values length must equal n_leaves=64 (n={n})"
            );
            let (abs, rel) = max_divergence(&tree.leaf_values, &cpu_leaf_values);
            println!(
                "[depth6_grow n={n}] STRUCTURE match ({depth} splits, leaf_of exact); leaf-value \
                 max abs_div={abs:.3e} rel_div={rel:.3e} (bar={GROW_EPS:.0e})"
            );
            assert!(
                abs <= GROW_EPS || rel <= GROW_EPS,
                "device depth-6 leaf values (n={n}) exceeded the ε=1e-4 bar: abs={abs:.3e} rel={rel:.3e}"
            );
        }
    }

    /// GPUT-07: device-resident **Newton der2** leaf estimation on a depth-6 Logloss tree.
    /// Grows the tree via the Newton path ([`crate::gpu_runtime::grow_oblivious_tree_newton`])
    /// over a genuine Logloss hessian (`der2 = -p(1-p)`, `p = sigmoid(margin)` — NON-positive),
    /// then hard-asserts, within the ε=1e-4 GPU bar:
    /// - (Σder2 channel) the device Σ(der2·weight) part-stats channel-2 matches the CPU
    ///   `cb_compute::reduce_leaf_der2` over the SAME leaf partition (weight folded per obj, A3);
    /// - (leaf value) the device Newton leaf values match the CPU
    ///   `cb_compute::newton_leaf_delta(Σder1, Σ(der2·weight), scaled_l2)` — the single
    ///   closed-form step (A1, `leaf_estimation_iterations = 1`).
    /// The tree STRUCTURE (split sequence + leaf_of) is der2-independent (A2), so it must equal
    /// the same CPU greedy reference as the RMSE arm. Runs on rocm/cuda (the fixed-point partition
    /// path needs Atomic<u64>); cpu/wgpu SKIP.
    #[test]
    fn newton_leaf_matches_cpu() {
        if !cfg!(any(feature = "rocm", feature = "cuda")) {
            println!(
                "[11-04] SKIP newton_leaf_matches_cpu: active backend lacks Atomic<u64> add \
                 (cpu/wgpu) — the fixed-point partition histogram path needs rocm/cuda"
            );
            return;
        }

        use crate::gpu_runtime::grow_oblivious_tree_newton;

        const NEWTON_EPS: f64 = 1e-4;
        let n_features = 3usize;
        let n_bins = 32usize;
        let depth = 6usize;
        let l2 = 3.0_f64;
        let score_fn = crate::kernels::SCORE_FN_COSINE;

        for &n in &[200usize, 2000usize] {
            let (der1, weight, cindex, indices) = make_fixture(n, n_features, n_bins);
            let scaled_l2 = scaled_l2_for(&weight, n, l2);

            // A genuine Logloss hessian: margin = 0.3·der1, p = sigmoid(margin),
            // der2 = -p(1-p) (NON-positive — the LoglossHessian seam contract, A3).
            let der2: Vec<f64> = der1
                .iter()
                .map(|&g| {
                    let p = 1.0_f64 / (1.0_f64 + (-(0.3_f64 * g)).exp());
                    -p * (1.0_f64 - p)
                })
                .collect();

            // Device: grow the depth-6 tree via the Newton der2 leaf path.
            let tree = grow_oblivious_tree_newton(
                &der1, &der2, &weight, &cindex, &indices, n_bins, n_features, depth, scaled_l2,
                score_fn,
            )
            .expect("depth-6 grow_oblivious_tree_newton must succeed on the clear-margin fixture");

            // CPU structure reference (der2-independent, A2): the same Cosine greedy search.
            let (cpu_splits, cpu_leaf_of) = cpu_greedy_oblivious(
                &der1, &weight, &cindex, n, n_features, n_bins, depth, scaled_l2, score_fn,
            );

            // (A) STRUCTURE — split sequence + per-object leaf_of must match EXACTLY.
            let device_splits: Vec<(usize, usize)> = tree
                .splits
                .iter()
                .map(|&(f, b, _)| (f as usize, b as usize))
                .collect();
            assert_eq!(
                device_splits, cpu_splits,
                "device Newton depth-6 split sequence must match CPU greedy (n={n})"
            );
            assert_eq!(
                tree.leaf_of, cpu_leaf_of,
                "device Newton depth-6 leaf_of must equal CPU leaf_index forward-bit (n={n})"
            );

            // (B) Σder2 CHANNEL — the device Σ(der2·weight) part-stats channel-2 must match the
            //     CPU reduce_leaf_der2 (weighted_der2[i] = der2·weight, canonical object order).
            let n_leaves = 1usize << depth;
            let cpu_leaf_of_usize: Vec<usize> = cpu_leaf_of.iter().map(|&l| l as usize).collect();
            let weighted_der2: Vec<f64> = (0..n).map(|i| der2[i] * weight[i]).collect();
            let cpu_sum_der2 =
                cb_compute::reduce_leaf_der2(&cpu_leaf_of_usize, &weighted_der2, n_leaves);
            let dev_sum_der2: Vec<f64> = (0..n_leaves)
                .map(|leaf| tree.part_stats.get(leaf * 3 + 2).copied().unwrap_or(0.0))
                .collect();
            let (h_abs, h_rel) = max_divergence(&dev_sum_der2, &cpu_sum_der2);
            println!(
                "[newton n={n}] Σ(der2·weight) channel max abs_div={h_abs:.3e} rel_div={h_rel:.3e} \
                 (bar={NEWTON_EPS:.0e})"
            );
            assert!(
                h_abs <= NEWTON_EPS || h_rel <= NEWTON_EPS,
                "device Σ(der2·weight) channel (n={n}) exceeded the ε=1e-4 bar: \
                 abs={h_abs:.3e} rel={h_rel:.3e}"
            );

            // (C) LEAF VALUES — the device Newton leaves must match the CPU newton_leaf_delta over
            //     the SAME partition: leaf = Σder1 / (-Σ(der2·weight) + scaled_l2), single step (A1).
            let mut cpu_leaf_values = vec![0.0_f64; n_leaves];
            for leaf in 0..n_leaves {
                let mut der_seg: Vec<f64> = Vec::new();
                for obj in 0..n {
                    if cpu_leaf_of[obj] as usize == leaf {
                        der_seg.push(der1[obj]);
                    }
                }
                let sum_der = sum_f64(&der_seg);
                let sum_der2 = cpu_sum_der2.get(leaf).copied().unwrap_or(0.0);
                cpu_leaf_values[leaf] = cb_compute::newton_leaf_delta(sum_der, sum_der2, scaled_l2);
            }
            let (abs, rel) = max_divergence(&tree.leaf_values, &cpu_leaf_values);
            println!(
                "[newton n={n}] Newton leaf-value max abs_div={abs:.3e} rel_div={rel:.3e} \
                 (bar={NEWTON_EPS:.0e})"
            );
            assert!(
                abs <= NEWTON_EPS || rel <= NEWTON_EPS,
                "device Newton depth-6 leaf values (n={n}) exceeded the ε=1e-4 bar: \
                 abs={abs:.3e} rel={rel:.3e}"
            );
        }
    }

    /// GPUT-07 collapse check (Pitfall 2 warning sign): with `der2 = -1` (the RMSE hessian) the
    /// Newton path MUST collapse to `calc_average` — `-Σ(der2·weight) = Σweight`, so
    /// `newton_leaf_delta(Σder1, -Σweight, l2) == Σder1 / (Σweight + l2) == calc_average`. Grows the
    /// SAME depth-6 tree via BOTH the Newton path (der2 = -1) and the RMSE `grow_oblivious_tree`
    /// (`calc_average`) and asserts the leaf values are bit-close (≤1e-4). A sign/weighting error in
    /// the Σ(der2·weight) channel would break this collapse (sign-flipped / exploding leaves).
    #[test]
    fn rmse_newton_collapses_to_average() {
        if !cfg!(any(feature = "rocm", feature = "cuda")) {
            println!(
                "[11-04] SKIP rmse_newton_collapses_to_average: active backend lacks Atomic<u64> \
                 add (cpu/wgpu) — the fixed-point partition histogram path needs rocm/cuda"
            );
            return;
        }

        use crate::gpu_runtime::{grow_oblivious_tree, grow_oblivious_tree_newton};

        const COLLAPSE_EPS: f64 = 1e-4;
        let n_features = 3usize;
        let n_bins = 32usize;
        let depth = 6usize;
        let l2 = 3.0_f64;
        let score_fn = crate::kernels::SCORE_FN_COSINE;

        for &n in &[200usize, 2000usize] {
            let (der1, weight, cindex, indices) = make_fixture(n, n_features, n_bins);
            let scaled_l2 = scaled_l2_for(&weight, n, l2);
            let der2 = vec![-1.0_f64; n]; // the RMSE hessian

            let newton = grow_oblivious_tree_newton(
                &der1, &der2, &weight, &cindex, &indices, n_bins, n_features, depth, scaled_l2,
                score_fn,
            )
            .expect("Newton grow (der2=-1) must succeed");
            let average = grow_oblivious_tree(
                &der1, &weight, &cindex, &indices, n_bins, n_features, depth, scaled_l2, score_fn,
            )
            .expect("RMSE calc_average grow must succeed");

            // Structure must be identical (der2-independent scoring, A2).
            assert_eq!(
                newton.splits, average.splits,
                "Newton (der2=-1) and RMSE structure must match (n={n})"
            );
            assert_eq!(
                newton.leaf_of, average.leaf_of,
                "Newton (der2=-1) and RMSE leaf_of must match (n={n})"
            );

            // Leaf VALUES must collapse to calc_average within ε=1e-4.
            let (abs, rel) = max_divergence(&newton.leaf_values, &average.leaf_values);
            println!(
                "[rmse_collapse n={n}] Newton(der2=-1) vs calc_average max abs_div={abs:.3e} \
                 rel_div={rel:.3e} (bar={COLLAPSE_EPS:.0e})"
            );
            assert!(
                abs <= COLLAPSE_EPS || rel <= COLLAPSE_EPS,
                "Newton der2=-1 did NOT collapse to calc_average (n={n}): abs={abs:.3e} rel={rel:.3e}"
            );
        }
    }
}

// ===========================================================================
// Multi-tree cross-oracle (Phase 7.5 Plan 04; SC-3 / D-7.5-06): run a full multi-tree
// Plain-boosting pass device-resident via `grow_boosting_pass` and assert EVERY tree's
// STRUCTURE (the split `(feature, bin)` sequence AND the per-object `leaf_of`) matches
// the inline CPU multi-tree Plain-boosting reference EXACTLY across the WHOLE run (the
// strict bar — atomic-order jitter must NOT flip a split on the clear-gain-margin
// fixture). Per-tree leaf-value divergence vs `cb_compute::calc_average` is REPORTED
// (NOT the GPU-06 epsilon — 7.6's job). An N-run stability check REPORTS whether per-tree
// structure is stable run-to-run; an observed argmax-flip on a near-tie is the D-7.5-06
// boundary to REPORT, never to sign off here.
//
// The CPU reference is the EXACT device convention transcribed inline (the D-7.5-04
// boundary — do NOT import `cb-train`): start approx all-zero, per iteration der1 =
// `target - approx` (RMSE gradient, `cb_compute::loss::rmse_der1`), grow the depth-1
// stump via `cpu_best_stump` over der1, leaf delta `calc_average(Σder1, Σweight,
// scaled_l2)`, leaf value `learning_rate * delta`, then `approx[i] += leaf_value[leaf(i)]`
// (`cb_train::boosting` boosting.rs:9-16). der2 is the constant `-1.0` (folded; the L2
// score uses Σ der1 / Σ weight, not the Newton hessian — MVP).
// ===========================================================================

mod multi_tree {
    use super::*;
    use crate::gpu_runtime::{grow_boosting_pass, GrownModel};

    /// The per-tree L2 scaling — `cb_compute::scale_l2_reg(l2, Σweight, n)` (the SAME
    /// scaling the device leaf-value step and the CPU reference both consume).
    fn scaled_l2_for(weight: &[f64], n: usize, l2: f64) -> f64 {
        let sum_w = sum_f64(weight);
        cb_compute::scale_l2_reg(l2, sum_w, n)
    }

    /// A clear-gain-margin multi-tree REGRESSION fixture (target-based, the boosting
    /// input — NOT the der1-based `make_fixture`). Feature 0's bins climb monotonically
    /// with the object index AND the target ramps with the object index, so feature 0
    /// carries a clear, stable best border every boosting iteration (the residual stays
    /// monotone-ish in feature 0). Other features get a deterministic lower-gain spread.
    /// Returns `(target, weight, cindex, indices)` in the FROZEN feature-major layout
    /// (`cindex[feature * n + obj]`).
    fn make_boosting_fixture(
        n: usize,
        n_features: usize,
        n_bins: usize,
    ) -> (Vec<f64>, Vec<f64>, Vec<u32>, Vec<u32>) {
        // IN-04: composed from the shared `kernels::test_fixtures` primitives —
        // byte-identical to the prior inlined construction. The first channel is a clear
        // monotone centred TARGET ramp (the boosting input, NOT a der1) — feature 0's bins
        // track it, so the greedy stump split on feature 0 is unambiguous and stable across
        // iterations; other features get a deterministic lower-gain spread.
        let target = crate::kernels::test_fixtures::ramp_centred(n);
        let weight = crate::kernels::test_fixtures::weight_mod5(n);
        let cindex = crate::kernels::test_fixtures::cindex_feature_major(n, n_features, n_bins);
        let indices = crate::kernels::test_fixtures::indices_identity(n);
        (target, weight, cindex, indices)
    }

    /// The CPU multi-tree Plain-boosting reference (inline transcription, NOT imported):
    /// returns the per-tree `(split, leaf_of, leaf_values)` over the whole run, mirroring
    /// the device `grow_boosting_pass` convention EXACTLY. Depth-1 (the MVP scope, same as
    /// `grow_oblivious_tree`): one stump per tree.
    fn cpu_boosting_pass(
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
            // Residual gradient der1 = target - approx (RMSE, cb_compute::loss::rmse_der1).
            let der1: Vec<f64> = (0..n)
                .map(|i| cb_compute::rmse_der1(approx[i], target[i]))
                .collect();

            // Greedy depth-1 stump over the current residual (strict first-wins).
            let split = cpu_best_stump(&der1, weight, cindex, n, n_features, n_bins, scaled_l2)
                .expect("CPU reference must find a candidate split each iteration");
            let (feature, bin) = split;

            // Forward-bit leaf_of over the chosen stump (== cpu_leaf_index, Pitfall 6).
            let leaf_of: Vec<u32> = (0..n)
                .map(|obj| {
                    let passes = [(cindex[feature * n + obj] as usize) > bin];
                    cpu_leaf_index(&passes) as u32
                })
                .collect();

            // Per-leaf delta via calc_average over der1 (ordered sum_f64), scaled by lr.
            let n_leaves = 2usize; // depth == 1
            let mut leaf_values = vec![0.0_f64; n_leaves];
            for leaf in 0..n_leaves {
                let mut der_seg: Vec<f64> = Vec::new();
                let mut w_seg: Vec<f64> = Vec::new();
                for obj in 0..n {
                    if leaf_of[obj] as usize == leaf {
                        der_seg.push(der1[obj]);
                        w_seg.push(weight[obj]);
                    }
                }
                let delta = cb_compute::calc_average(sum_f64(&der_seg), sum_f64(&w_seg), scaled_l2);
                leaf_values[leaf] = learning_rate * delta;
            }

            // Update the running approx (approx[i] += leaf_value[leaf(i)]).
            for obj in 0..n {
                approx[obj] += leaf_values[leaf_of[obj] as usize];
            }

            out.push((split, leaf_of, leaf_values));
        }
        out
    }

    /// Run `grow_boosting_pass` (device) and the inline CPU multi-tree Plain-boosting
    /// reference on the SAME clear-gain-margin fixture/seed/params (f32 + f64 channel via
    /// `SelectedRuntime`, several iterations); assert EVERY tree's split `(feature, bin)`
    /// + per-object `leaf_of` matches the CPU reference EXACTLY (the SC-3 strict bar
    /// across the whole run); REPORT the per-tree + aggregate leaf-value divergence.
    #[test]
    fn matches_cpu_multi_tree_boosting() {
        // WR-02 (Phase 11 review): grow_boosting_pass routes through the fixed-point
        // `Atomic<u64>` partition fill — SKIP (not error) on cpu/wgpu, matching the depth-6 tests.
        if !cfg!(any(feature = "rocm", feature = "cuda")) {
            println!(
                "[11] SKIP matches_cpu_multi_tree_boosting: active backend lacks Atomic<u64> add \
                 (cpu/wgpu) — the fixed-point partition histogram path needs rocm/cuda"
            );
            return;
        }

        let n_features = 3usize;
        let n_bins = 32usize;
        let depth = 1usize;
        let l2 = 3.0_f64;
        let iterations = 5usize;
        let learning_rate = 0.3_f64;

        for &n in &[1usize, 37usize, 1000usize] {
            let (target, weight, cindex, indices) = make_boosting_fixture(n, n_features, n_bins);
            let scaled_l2 = scaled_l2_for(&weight, n, l2);

            // Device: the full multi-tree boosting pass over SelectedRuntime.
            let model: GrownModel = grow_boosting_pass(
                &target,
                &weight,
                &cindex,
                &indices,
                n_bins,
                n_features,
                iterations,
                learning_rate,
                depth,
                scaled_l2,
            )
            .expect("grow_boosting_pass must succeed on the clear-margin fixture");

            // CPU multi-tree reference on the SAME fixture/params.
            let cpu = cpu_boosting_pass(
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

            assert_eq!(
                model.iterations(),
                iterations,
                "device model must have exactly `iterations` trees (n={n})"
            );
            assert_eq!(
                cpu.len(),
                iterations,
                "CPU reference must produce `iterations` trees (n={n})"
            );

            let mut run_abs = 0.0_f64;
            let mut run_rel = 0.0_f64;
            for (k, (dev_tree, (cpu_split, cpu_leaf_of, cpu_leaf_values))) in
                model.trees.iter().zip(cpu.iter()).enumerate()
            {
                // (A) STRUCTURE — the split (feature, bin) must match EXACTLY (this tree).
                assert_eq!(
                    dev_tree.splits.len(),
                    depth,
                    "device tree {k} must have exactly `depth` splits (n={n})"
                );
                let (dev_feat, dev_bin, _dev_one_hot) = dev_tree.splits[0];
                assert_eq!(
                    (dev_feat as usize, dev_bin as usize),
                    *cpu_split,
                    "device tree {k} split must match CPU multi-tree first-wins (n={n}): \
                     device=({dev_feat}, {dev_bin}) cpu={cpu_split:?}"
                );

                // (B) STRUCTURE — per-object leaf_of must equal the CPU leaf_of EXACTLY.
                assert_eq!(
                    &dev_tree.leaf_of, cpu_leaf_of,
                    "device tree {k} leaf_of must equal CPU forward-bit leaf_index (n={n})"
                );

                // (C) LEAF VALUES — REPORTED divergence (NOT signed off — 7.6 owns the
                //     epsilon, D-7.5-05). The device leaf values are already lr-scaled.
                assert_eq!(
                    dev_tree.leaf_values.len(),
                    cpu_leaf_values.len(),
                    "device tree {k} leaf_values length must equal n_leaves (n={n})"
                );
                let (abs, rel) = max_divergence(&dev_tree.leaf_values, cpu_leaf_values);
                run_abs = run_abs.max(abs);
                run_rel = run_rel.max(rel);
                println!(
                    "[multi_tree n={n} tree={k}] STRUCTURE match: split={cpu_split:?}; REPORTED \
                     leaf-value max abs_div={abs:.3e} rel_div={rel:.3e}"
                );
            }
            println!(
                "[multi_tree n={n}] AGGREGATE REPORTED leaf-value divergence over {iterations} \
                 trees: max abs_div={run_abs:.3e} rel_div={run_rel:.3e} (bound={LEAF_BOUND:.0e})"
            );
            assert!(
                run_rel <= LEAF_BOUND || run_abs <= LEAF_BOUND,
                "device multi-tree leaf values (n={n}) diverged beyond the REPORTED bound: \
                 abs={run_abs:.3e} rel={run_rel:.3e} (bound={LEAF_BOUND:.0e})"
            );
        }
    }

    /// The D-7.5-06 non-determinism budget: re-run `grow_boosting_pass` N times on the
    /// clear-gain-margin fixture and REPORT whether per-tree STRUCTURE (every tree's
    /// split + leaf_of) is stable run-to-run. On the clear-margin fixture atomic-order
    /// jitter must NOT flip a split (structure stays exact); if a flip IS observed it is
    /// the REPORTED D-7.5-06 boundary (characterize — do NOT fail the suite on a
    /// documented flip, do NOT sign off an epsilon — 7.6's job). Also REPORTS the max
    /// run-to-run leaf-value drift.
    #[test]
    fn run_to_run_structure_stability_reported() {
        // WR-02 (Phase 11 review): grow_boosting_pass routes through the fixed-point
        // `Atomic<u64>` partition fill — SKIP (not error) on cpu/wgpu, matching the depth-6 tests.
        if !cfg!(any(feature = "rocm", feature = "cuda")) {
            println!(
                "[11] SKIP run_to_run_structure_stability_reported: active backend lacks \
                 Atomic<u64> add (cpu/wgpu) — the fixed-point partition histogram path needs \
                 rocm/cuda"
            );
            return;
        }

        let n_features = 3usize;
        let n_bins = 32usize;
        let depth = 1usize;
        let l2 = 3.0_f64;
        let iterations = 5usize;
        let learning_rate = 0.3_f64;
        let n = 1000usize;
        let runs = 4usize;

        let (target, weight, cindex, indices) = make_boosting_fixture(n, n_features, n_bins);
        let scaled_l2 = scaled_l2_for(&weight, n, l2);

        // Run the pass `runs` times; the first run is the structure baseline.
        let mut models: Vec<GrownModel> = Vec::with_capacity(runs);
        for _ in 0..runs {
            let m = grow_boosting_pass(
                &target,
                &weight,
                &cindex,
                &indices,
                n_bins,
                n_features,
                iterations,
                learning_rate,
                depth,
                scaled_l2,
            )
            .expect("grow_boosting_pass must succeed");
            models.push(m);
        }

        let baseline = &models[0];
        let mut structure_stable = true;
        let mut max_value_drift = 0.0_f64;
        for (r, m) in models.iter().enumerate().skip(1) {
            for (k, (bt, mt)) in baseline.trees.iter().zip(m.trees.iter()).enumerate() {
                // STRUCTURE stability: split + leaf_of must be identical run-to-run on the
                // clear-margin fixture. A divergence is the REPORTED argmax-flip boundary.
                if bt.splits != mt.splits || bt.leaf_of != mt.leaf_of {
                    structure_stable = false;
                    println!(
                        "[multi_tree D-7.5-06] REPORTED argmax-flip: run {r} tree {k} structure \
                         differs from baseline (split base={:?} run={:?})",
                        bt.splits, mt.splits
                    );
                }
                let (abs, _rel) = max_divergence(&mt.leaf_values, &bt.leaf_values);
                max_value_drift = max_value_drift.max(abs);
            }
        }

        println!(
            "[multi_tree D-7.5-06] REPORTED run-to-run structure_stable={structure_stable} over \
             {runs} runs x {iterations} trees (n={n}); max run-to-run leaf-value drift={max_value_drift:.3e}"
        );
        // The clear-margin fixture is engineered so structure stays exact (Pitfall 2): a
        // flip here would be the D-7.5-06 boundary REPORTED above. We assert structure
        // stability on the clear-margin fixture (the strict SC-3 bar) — if this ever fails,
        // the printed REPORT is the 7.6 epsilon input, NOT a sign-off here.
        assert!(
            structure_stable,
            "clear-gain-margin multi-tree structure must be stable run-to-run (any flip is the \
             REPORTED D-7.5-06 boundary above — characterize in 7.6, do not mask)"
        );
    }
}

// ===========================================================================
// Pairwise grow-loop cross-oracle (Phase 7.5 Plan 06; SC-3 — the GPU-01 final slice):
// grow ONE oblivious tree device-resident via `grow_oblivious_tree_pairwise` on a
// ranking/PairLogit fixture (the FROZEN 7.4 4-channel pairwise fill + the pairwise split
// scorer path) and assert its STRUCTURE — the split `(feature, bin)` sequence AND the
// per-object `leaf_of` — matches the INLINE CPU pairwise grow reference EXACTLY (the
// strict bar). The CPU reference is the depth-1 transcription of
// `cb_train::greedy_tensor_search_oblivious_pairwise` / `select_level_pairwise`
// (`tree.rs:2240-2350`), built on the FROZEN read-only `cb_compute` pairwise scorer
// (`compute_der_sums` / `compute_pair_weight_statistics` / `calculate_pairwise_score`) —
// NOT imported from cb-train (the Plan-A landmine). Leaf-value divergence vs
// `cb_compute::calc_average` is REPORTED (NOT the GPU-06 epsilon — 7.6's job).
// ===========================================================================

mod pairwise {
    use super::*;
    use crate::gpu_runtime::grow_oblivious_tree_pairwise;
    use cb_compute::{calculate_pairwise_score, compute_der_sums, compute_pair_weight_statistics};

    /// A ranking/PairLogit fixture: `n` objects over `n_features` quantized features
    /// (`n_bins` bins each, feature-major cindex), a pairwise-weighted `der1`, and a global
    /// competitor pair list with non-trivial weights (winner→loser within a sliding
    /// window — the ranking adjacency). Feature 0's bins climb monotonically with the
    /// object index so a mid-range border carves a clear pairwise-gain split. Returns
    /// `(der1, weight, pair_i, pair_j, pair_weight, cindex, indices)`.
    #[allow(clippy::type_complexity)]
    fn make_ranking_fixture(
        n: usize,
        n_features: usize,
        n_bins: usize,
    ) -> (
        Vec<f64>,
        Vec<f64>,
        Vec<u32>,
        Vec<u32>,
        Vec<f64>,
        Vec<u32>,
        Vec<u32>,
    ) {
        // IN-04: composed from the shared `kernels::test_fixtures` primitives —
        // byte-identical to the prior inlined construction. der1 = centred ramp, mod-5
        // weight, feature-major cindex (feature 0 monotone), the sliding-window
        // competitor-pair list, identity indices.
        let der1 = crate::kernels::test_fixtures::ramp_centred(n);
        let weight = crate::kernels::test_fixtures::weight_mod5(n);
        let cindex = crate::kernels::test_fixtures::cindex_feature_major(n, n_features, n_bins);
        let (pair_i, pair_j, pair_weight) = crate::kernels::test_fixtures::competitor_pairs(n);
        let indices = crate::kernels::test_fixtures::indices_identity(n);
        (der1, weight, pair_i, pair_j, pair_weight, cindex, indices)
    }

    /// The INLINE CPU pairwise LEVEL-0 grow reference — the strict-first-wins pairwise
    /// argmax over the candidates in ascending `(feature, border)` order, TRANSCRIBED from
    /// `cb_train::select_level_pairwise` (`tree.rs:2240-2287`) over the FROZEN read-only
    /// `cb_compute` pairwise scorer (leaf_count == 1, the root). Returns the chosen
    /// `(feature, border)` or `None`. Strict `>` (first-wins) == `select_best_candidate`.
    #[allow(clippy::too_many_arguments)]
    fn cpu_best_pairwise_stump(
        der1: &[f64],
        pair_i: &[u32],
        pair_j: &[u32],
        pair_weight: &[f64],
        cindex: &[u32],
        n: usize,
        n_features: usize,
        n_bins: usize,
        l2_diag_reg: f64,
        prior_reg: f64,
    ) -> Option<(usize, usize)> {
        let leaf_count = 1usize;
        let bucket_count = n_bins;
        let n_splits = bucket_count - 1;
        let leaf_of = vec![0usize; n];
        let pairs: Vec<(usize, usize, f64)> = pair_i
            .iter()
            .zip(pair_j.iter())
            .zip(pair_weight.iter())
            .map(|((&i, &j), &w)| (i as usize, j as usize, w))
            .collect();

        let mut best: Option<(usize, usize)> = None;
        let mut best_score = f64::NEG_INFINITY;
        for feature in 0..n_features {
            let bucket_of: Vec<usize> = (0..n)
                .map(|obj| cindex[feature * n + obj] as usize)
                .collect();
            let der_sums = compute_der_sums(der1, leaf_count, bucket_count, &leaf_of, &bucket_of)
                .expect("compute_der_sums must succeed");
            let pws = compute_pair_weight_statistics(
                &pairs,
                leaf_count,
                bucket_count,
                &leaf_of,
                &bucket_of,
            )
            .expect("compute_pair_weight_statistics must succeed");
            let scores =
                calculate_pairwise_score(&der_sums, &pws, bucket_count, l2_diag_reg, prior_reg)
                    .expect("calculate_pairwise_score must succeed");
            // Border-ascending enumeration; strict first-wins (== select_best_candidate).
            for border in 0..n_splits {
                let s = scores.get(border).copied().unwrap_or(f64::NEG_INFINITY);
                if s > best_score {
                    best_score = s;
                    best = Some((feature, border));
                }
            }
        }
        best
    }

    /// Grow a depth-1 pairwise oblivious tree (the MVP vertical slice) on the
    /// ranking/PairLogit fixture via the device pairwise fill + pairwise split scorer path,
    /// and assert the device STRUCTURE matches the inline CPU pairwise grow reference
    /// EXACTLY (split `(feature, border)` + per-object `leaf_of` == `leaf_index`), then
    /// REPORT the leaf-value divergence vs `cb_compute::calc_average`. This closes GPU-01.
    #[cfg_attr(
        not(feature = "rocm"),
        ignore = "requires GPU channel-atomic-add; only the rocm backend is expected to have it"
    )]
    #[test]
    fn matches_cpu_pairwise_grow() {
        crate::gpu_runtime::skip_unless_channel_atomics!();
        let n_features = 3usize;
        let n_bins = 32usize; // 5-bit, <= CUBE_DIM
        let depth = 1usize;
        let l2_diag_reg = 3.0_f64;
        let prior_reg = 0.1_f64;

        for &n in &[8usize, 37usize, 200usize] {
            let (der1, weight, pi, pj, pw, cindex, indices) =
                make_ranking_fixture(n, n_features, n_bins);
            // The leaf-value scaling (the SAME scale_l2_reg the device leaf step consumes).
            let scaled_l2 = {
                let sum_w = sum_f64(&weight);
                cb_compute::scale_l2_reg(l2_diag_reg, sum_w, n)
            };

            // Device: grow the pairwise tree host-light over SelectedRuntime.
            let tree = grow_oblivious_tree_pairwise(
                &der1,
                &weight,
                &pi,
                &pj,
                &pw,
                &cindex,
                &indices,
                n_bins,
                n_features,
                depth,
                l2_diag_reg,
                prior_reg,
                scaled_l2,
                false,
            )
            .expect("grow_oblivious_tree_pairwise must succeed on the ranking fixture");

            // CPU reference: the strict-first-wins level-0 pairwise stump (inline).
            let cpu_split = cpu_best_pairwise_stump(
                &der1,
                &pi,
                &pj,
                &pw,
                &cindex,
                n,
                n_features,
                n_bins,
                l2_diag_reg,
                prior_reg,
            )
            .expect("CPU pairwise reference must find a candidate split");

            // (A) STRUCTURE — the split (feature, border) sequence must match EXACTLY.
            assert_eq!(
                tree.splits.len(),
                depth,
                "device pairwise tree must have exactly `depth` splits (n={n})"
            );
            let (dev_feat, dev_bin, _dev_one_hot) = tree.splits[0];
            assert_eq!(
                (dev_feat as usize, dev_bin as usize),
                cpu_split,
                "device pairwise split (feature, border) must match CPU pairwise first-wins \
                 (n={n}): device=({dev_feat}, {dev_bin}) cpu={cpu_split:?}"
            );

            // (B) STRUCTURE — per-object leaf_of must equal CPU leaf_index forward-bit.
            let (cpu_feature, cpu_bin) = cpu_split;
            let cpu_leaf_of: Vec<u32> = (0..n)
                .map(|obj| {
                    let passes = [(cindex[cpu_feature * n + obj] as usize) > cpu_bin];
                    cpu_leaf_index(&passes) as u32
                })
                .collect();
            assert_eq!(
                tree.leaf_of, cpu_leaf_of,
                "device pairwise leaf_of must equal CPU leaf_index forward-bit (n={n})"
            );

            // (C) LEAF VALUES — REPORTED divergence vs CPU calc_average over the SAME leaf
            //     partition (NOT signed off — 7.6 owns the epsilon, D-7.5-05).
            let n_leaves = 1usize << depth;
            let mut cpu_leaf_values = vec![0.0_f64; n_leaves];
            for leaf in 0..n_leaves {
                let mut der_seg: Vec<f64> = Vec::new();
                let mut w_seg: Vec<f64> = Vec::new();
                for obj in 0..n {
                    if cpu_leaf_of[obj] as usize == leaf {
                        der_seg.push(der1[obj]);
                        w_seg.push(weight[obj]);
                    }
                }
                cpu_leaf_values[leaf] =
                    cb_compute::calc_average(sum_f64(&der_seg), sum_f64(&w_seg), scaled_l2);
            }
            assert_eq!(
                tree.leaf_values.len(),
                cpu_leaf_values.len(),
                "device pairwise leaf_values length must equal n_leaves (n={n})"
            );
            let (abs, rel) = max_divergence(&tree.leaf_values, &cpu_leaf_values);
            println!(
                "[pairwise_grow n={n}] STRUCTURE match: split={cpu_split:?}; REPORTED leaf-value \
                 max abs_div={abs:.3e} rel_div={rel:.3e} (bound={LEAF_BOUND:.0e})"
            );
            assert!(
                rel <= LEAF_BOUND || abs <= LEAF_BOUND,
                "device pairwise leaf values (n={n}) diverged beyond the REPORTED bound: \
                 abs={abs:.3e} rel={rel:.3e} (bound={LEAF_BOUND:.0e})"
            );
        }
    }

    /// `depth > 1` surfaces the typed `CbError::OutOfRange` documenting the partition-aware
    /// pairwise-assembly forward dependency — NOT a silently-mislabeled stump.
    #[test]
    fn depth_gt_one_is_tracked_forward_dependency() {
        let n_features = 2usize;
        let n_bins = 32usize;
        let n = 40usize;
        let (der1, weight, pi, pj, pw, cindex, indices) =
            make_ranking_fixture(n, n_features, n_bins);
        let scaled_l2 = {
            let sum_w = sum_f64(&weight);
            cb_compute::scale_l2_reg(3.0, sum_w, n)
        };

        let err = grow_oblivious_tree_pairwise(
            &der1, &weight, &pi, &pj, &pw, &cindex, &indices, n_bins, n_features, 2, 3.0, 0.1,
            scaled_l2, false,
        )
        .expect_err("depth > 1 must surface a typed forward-dependency error, not a stump");
        let msg = format!("{err:?}");
        assert!(
            msg.contains("depth") && msg.contains("forward dependency"),
            "depth>1 error must name the partition-aware pairwise-assembly forward dependency: {msg}"
        );
    }
}

// ===========================================================================
// Partition-aware histogram + subtraction-trick cross-oracle (Phase 11 Plan 02,
// Task 3; GPUT-05/06): the device partition-aware `pointwise_hist2` fill (2^level
// leaf slots, LOCKED fixed-point Atomic<u64> accumulate) + the histogram
// SUBTRACTION trick (parent − smaller, weight-channel max(0) clamp) must match the
// CPU leaf-keyed scatter `cb_compute::reduce_leaf_stats` to ≤1e-4 on real gfx1100
// hardware. Source/test separation (CLAUDE.md / AGENTS.md): the kernels live in
// `kernels.rs`; the assertions live here (the established self-oracle test file).
// ===========================================================================

mod partition_hist {
    use super::*;

    /// The ε=1e-4 GPU correctness bar (D-04) for the partition-aware fill + subtraction
    /// vs the CPU leaf-keyed scatter — the depth-6-slot correctness gate (NOT the reported
    /// `LEAF_BOUND`). The fixed-point integer accumulate + exact-below-2^53 subtraction are
    /// in practice bit-consistent; the 1e-4 bar is the signed-off GPU envelope.
    const HIST_EPS: f64 = 1e-4;

    /// The FROZEN 2-channel interleave (statId 0 = weight/hessian, statId 1 = der1).
    const CHANNELS: usize = 2;

    /// True only on backends with `Atomic<u64>` add (the fixed-point accumulator's
    /// requirement): rocm/cuda. Under cpu (no atomics) or wgpu (no u64 atomics) the test
    /// SKIPS rather than false-passing the `-inf`/JIT landmine or a CPU-vs-CPU compare
    /// (the Phase-7.6 WR-01 anti-false-pass convention).
    fn u64_atomic_backend() -> bool {
        cfg!(any(feature = "rocm", feature = "cuda"))
    }

    /// Grow the partition-aware histogram for a KNOWN skewed `leaf_of` over `2^level`
    /// slots, derive one larger sibling via the subtraction trick, and assert BOTH the
    /// direct fill and the derived sibling match `reduce_leaf_stats` (per-leaf, feature-0
    /// bin sum) to ≤1e-4 — plus the weight/hessian channel non-negativity (the max(0)
    /// clamp). Exercises a level-2 (4 partitions) and a depth-6-slot (64 partitions) case
    /// on real gfx1100.
    #[test]
    fn partition_aware_hist_matches_cpu_scatter() {
        if !u64_atomic_backend() {
            println!(
                "[11-02] SKIP partition_aware_hist_matches_cpu_scatter: active backend lacks \
                 Atomic<u64> add (cpu/wgpu) — the fixed-point histogram path needs rocm/cuda"
            );
            return;
        }

        let n_features = 3usize;
        let n_bins = 32usize; // bits = 5
        let per_leaf = n_features * n_bins * CHANNELS;

        // Representative levels: level 2 (4 partitions) and a depth-6 slot case (64 parts).
        for &(n, level) in &[(200usize, 2u32), (500usize, 6u32)] {
            let n_parts = 1usize << level;
            let (der1, weight, cindex, indices) = make_fixture(n, n_features, n_bins);

            // Known, SKEWED leaf_of over 2^level partitions (unequal sibling sizes so the
            // "smaller" sibling is unambiguous). Deterministic spread by object index.
            let child_of: Vec<u32> = (0..n)
                .map(|o| ((o * 7 + o / 2 + 1) % n_parts) as u32)
                .collect();
            // Parent index = child >> 1 (the coarser level-1 partition; siblings 2k, 2k+1
            // share parent k). The parent histogram is the exact sum of its two children.
            let parent_of: Vec<u32> = child_of.iter().map(|&c| c >> 1).collect();
            let n_parents = 1usize << (level - 1);

            let device = <crate::SelectedRuntime as Runtime>::Device::default();
            let client = <crate::SelectedRuntime as Runtime>::client(&device);

            // (1) Child-level partition-aware fill: 2^level leaf slots, fixed-point u64. Plan 03
            //     threads leaf_of as a DEVICE-RESIDENT handle (D-05); upload the known routing.
            let child_of_h = client.create(cubecl::bytes::Bytes::from_elems(child_of.clone()));
            let child_h = launch_partition_hist2_into(
                &client, &der1, &weight, &cindex, &indices, child_of_h, n_bins, n_features, level,
            )
            .expect("partition_hist2 (child level) must launch");
            let child_hist = read_fixedpoint_hist_f64(&client, child_h.clone(), n_parts * per_leaf)
                .expect("read child fixed-point hist");

            // (2) Parent-level fill: 2^(level-1) resident parent histograms.
            let parent_of_h = client.create(cubecl::bytes::Bytes::from_elems(parent_of.clone()));
            let parent_h = launch_partition_hist2_into(
                &client,
                &der1,
                &weight,
                &cindex,
                &indices,
                parent_of_h,
                n_bins,
                n_features,
                level - 1,
            )
            .expect("partition_hist2 (parent level) must launch");

            // (3) CPU leaf-keyed scatter oracle (reduce_leaf_stats, canonical object order).
            let child_usize: Vec<usize> = child_of.iter().map(|&c| c as usize).collect();
            let cpu_child = cb_compute::reduce_leaf_stats(&child_usize, &der1, &weight, n_parts);

            // STRUCTURE + VALUE (fill): each object lands in slot `leaf_of[i]`; the device
            // histogram summed over feature-0 bins equals the per-leaf CPU total. channel 0
            // = weight (statId0), channel 1 = der1.
            for leaf in 0..n_parts {
                let base = leaf * per_leaf;
                let (mut dev_w, mut dev_d) = (0.0_f64, 0.0_f64);
                for bin in 0..n_bins {
                    let cell = base + bin * CHANNELS; // feature 0 (feature*n_bins term = 0)
                    dev_w += child_hist[cell];
                    dev_d += child_hist[cell + 1];
                }
                let cpu = cpu_child[leaf];
                assert!(
                    (dev_w - cpu.sum_weight).abs() <= HIST_EPS,
                    "[fill n={n} level={level}] leaf {leaf} weight: dev={dev_w} cpu={} |Δ|={:.3e} > {HIST_EPS:.0e}",
                    cpu.sum_weight,
                    (dev_w - cpu.sum_weight).abs()
                );
                assert!(
                    (dev_d - cpu.sum_weighted_delta).abs() <= HIST_EPS,
                    "[fill n={n} level={level}] leaf {leaf} der1: dev={dev_d} cpu={} |Δ|={:.3e} > {HIST_EPS:.0e}",
                    cpu.sum_weighted_delta,
                    (dev_d - cpu.sum_weighted_delta).abs()
                );
            }

            // (4) SUBTRACTION trick over the FIRST parent (children 0 and 1): the smaller
            // sibling is filled directly (already in `child_hist`); derive the larger as
            // parent[0] − smaller device-side. Pick the smaller by partition Size (D-04).
            let size0 = child_of.iter().filter(|&&c| c == 0).count();
            let size1 = child_of.iter().filter(|&&c| c == 1).count();
            let (smaller_child, bigger_child) = if size0 <= size1 {
                (0usize, 1usize)
            } else {
                (1usize, 0usize)
            };
            let parent_leaf = 0usize; // children 0,1 share parent 0

            let bigger_h = launch_subtract_histograms_into(
                &client,
                parent_h.clone(),
                n_parents * per_leaf,
                parent_leaf * per_leaf,
                child_h.clone(),
                n_parts * per_leaf,
                smaller_child * per_leaf,
                per_leaf,
            )
            .expect("subtract_histograms must launch");
            let derived = read_fixedpoint_hist_f64(&client, bigger_h, per_leaf)
                .expect("read derived bigger-sibling hist");

            // Weight/hessian channel non-negativity (the statId==0 max(0) clamp).
            let mut min_weight_cell = f64::INFINITY;
            let mut c = 0usize;
            while c < per_leaf {
                min_weight_cell = min_weight_cell.min(derived[c]);
                c += CHANNELS;
            }
            assert!(
                min_weight_cell >= -1e-9,
                "[subtract n={n} level={level}] weight/hessian channel must be >= 0 after the \
                 max(0) clamp; min={min_weight_cell:.3e}"
            );

            // Derived bigger sibling (feature-0 bin sum) equals reduce_leaf_stats[bigger].
            let (mut dw, mut dd) = (0.0_f64, 0.0_f64);
            for bin in 0..n_bins {
                let cell = bin * CHANNELS; // feature 0
                dw += derived[cell];
                dd += derived[cell + 1];
            }
            let cpu_big = cpu_child[bigger_child];
            assert!(
                (dw - cpu_big.sum_weight).abs() <= HIST_EPS,
                "[subtract n={n} level={level}] bigger child {bigger_child} weight: dev={dw} cpu={} |Δ|={:.3e} > {HIST_EPS:.0e}",
                cpu_big.sum_weight,
                (dw - cpu_big.sum_weight).abs()
            );
            assert!(
                (dd - cpu_big.sum_weighted_delta).abs() <= HIST_EPS,
                "[subtract n={n} level={level}] bigger child {bigger_child} der1: dev={dd} cpu={} |Δ|={:.3e} > {HIST_EPS:.0e}",
                cpu_big.sum_weighted_delta,
                (dd - cpu_big.sum_weighted_delta).abs()
            );

            println!(
                "[11-02 partition_hist n={n} level={level}] fill+subtraction match \
                 reduce_leaf_stats ≤{HIST_EPS:.0e} (smaller child={smaller_child}, bigger={bigger_child}); \
                 weight channel ≥0"
            );
        }
    }

    /// GPUT-06 reduction-determinism self-oracle (Phase 11 Plan 03, Task 3): the depth>1
    /// partition-aware histogram accumulator must produce BIT-IDENTICAL results run to run —
    /// ZERO run-to-run spread — regardless of atomic-contention ordering. Launch the fill
    /// `RUNS >= 32` times on the SAME input over the SAME client and assert every decoded cell
    /// is bit-identical (`to_bits()` equality) across all launches.
    ///
    /// This is the in-env evidence for GPUT-06: the LOCKED deterministic fixed-point
    /// `Atomic<u64>` accumulator (SPIKE-REDUCTION §5b) replaces the depth-1 kernel's naked f64
    /// `fetch_add` — integer atomic add is exact and commutative, so the merge is
    /// order-independent. The finalize path is the fixed-point `Atomic<u64>` path by
    /// construction (the kernel has NO runtime fallback); a backend lacking `Atomic<u64>` add is
    /// gated OUT host-side here (the explicit `AtomicFinalizePath`-style capability report — a
    /// downgrade is surfaced as a SKIP, NEVER a silent switch to a non-deterministic path). The
    /// across-hundreds-of-trees compounding check is discharged by the Kaggle per-tree spread
    /// diagnostic (Plan 05); this proves the per-accumulator order-independence.
    #[test]
    fn partition_hist_reduce_zero_spread() {
        if !u64_atomic_backend() {
            println!(
                "[11-03] SKIP partition_hist_reduce_zero_spread: active backend lacks Atomic<u64> \
                 add (cpu/wgpu) — the fixed-point deterministic accumulator needs rocm/cuda"
            );
            return;
        }

        let n_features = 3usize;
        let n_bins = 32usize;
        let per_leaf = n_features * n_bins * CHANNELS;
        let n = 1000usize;
        let level = 6u32; // depth-6 slot count (64 partitions) — the maximal-contention case.
        let n_parts = 1usize << level;
        let (der1, weight, cindex, indices) = make_fixture(n, n_features, n_bins);

        // A deterministic, SKEWED leaf_of over the 2^level partitions (unequal slot loads so
        // atomic contention differs per slot — the worst case for accumulation order).
        let leaf_of: Vec<u32> = (0..n)
            .map(|o| ((o * 7 + o / 2 + 1) % n_parts) as u32)
            .collect();

        let device = <crate::SelectedRuntime as Runtime>::Device::default();
        let client = <crate::SelectedRuntime as Runtime>::client(&device);

        const RUNS: usize = 32;
        let expected_len = n_parts * per_leaf;
        let mut baseline: Option<Vec<f64>> = None;
        for run in 0..RUNS {
            let leaf_of_h = client.create(cubecl::bytes::Bytes::from_elems(leaf_of.clone()));
            let hist_h = launch_partition_hist2_into(
                &client, &der1, &weight, &cindex, &indices, leaf_of_h, n_bins, n_features, level,
            )
            .expect("partition_hist2 fill must launch");
            let decoded = read_fixedpoint_hist_f64(&client, hist_h, expected_len)
                .expect("read fixed-point hist");
            assert_eq!(
                decoded.len(),
                expected_len,
                "decoded histogram length must equal n_parts * per_leaf"
            );
            match &baseline {
                None => baseline = Some(decoded),
                Some(base) => {
                    for (cell, (&d, &b)) in decoded.iter().zip(base.iter()).enumerate() {
                        assert!(
                            d.to_bits() == b.to_bits(),
                            "GPUT-06 run-to-run SPREAD at run {run} cell {cell}: {d} != baseline \
                             {b} — the depth>1 accumulator MUST be bit-identical (zero spread)"
                        );
                    }
                }
            }
        }

        println!(
            "[11-03] partition_hist_reduce_zero_spread: {RUNS} launches BIT-IDENTICAL (zero \
             run-to-run spread) over level={level} ({n_parts} partitions, n={n}) on gfx1100 — \
             fixed-point Atomic<u64> finalize path (no silent downgrade), GPUT-06 in-env"
        );
    }
}
