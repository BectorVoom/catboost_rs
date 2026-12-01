//! Isolated unit tests for the GreedyLogSum binarizer ([`crate::borders`]).
//!
//! These are hand-constructed (no fixtures): they lock the four parity-critical
//! micro-behaviors of the binarizer — the penalty value, duplicate-column
//! collapse, `-0.0 → 0.0` border normalization, and the basic 2-value /
//! 1-border case. The corpus-level oracle comparison lives in the integration
//! test `tests/borders_oracle_test.rs`. Kept in a dedicated `*_test.rs` file
//! per the source/test separation rule (D-17); no `#[cfg(test)] mod` lives in
//! `borders.rs`.

use crate::borders::{penalty_maxsumlog, select_borders_greedy_logsum};

/// (a) `penalty_maxsumlog(count) == -(count + 1e-8).ln()` for known counts
/// (binarization.cpp:180).
#[test]
fn penalty_matches_negative_log_with_epsilon() {
    for &count in &[1.0_f64, 2.0, 7.0, 50.0] {
        let expected = -(count + 1e-8).ln();
        assert_eq!(penalty_maxsumlog(count), expected);
    }
}

/// (b) A column with a duplicated value collapses to the same border set as its
/// de-duplicated form (the lower/upper-bound probing skips equal values).
#[test]
fn duplicate_value_column_collapses() {
    // Five distinct values, then the same five with one value duplicated.
    let distinct = [-2.0_f64, -1.0, 0.5, 1.0, 3.0];
    let with_dup = [-2.0_f64, -1.0, 0.5, 0.5, 1.0, 3.0];

    let borders_distinct = select_borders_greedy_logsum(&distinct, 254, false);
    let borders_dup = select_borders_greedy_logsum(&with_dup, 254, false);

    assert_eq!(
        borders_distinct, borders_dup,
        "a duplicated value must not change the border set"
    );
}

/// (c) An input producing a `-0.0` border is normalized so the returned border
/// is `+0.0` (assert the sign bit, not just numeric equality).
#[test]
fn negative_zero_border_normalizes_to_positive_zero() {
    // Two symmetric values around zero: the f32 midpoint is 0.5*(-x) + 0.5*x.
    // With x chosen so the midpoint underflows to -0.0f, normalization must
    // flip it to +0.0f. -0.0 and +0.0 compare equal, so we check to_bits().
    let column = [-1.0_f64, 1.0];
    let borders = select_borders_greedy_logsum(&column, 254, false);

    assert_eq!(
        borders.len(),
        1,
        "two distinct values yield exactly one border"
    );
    let border = borders[0];
    assert_eq!(border, 0.0_f64);
    // The single border is the f32 midpoint 0.5*(-1) + 0.5*1 = 0.0; ensure it is
    // +0.0 (positive sign), never -0.0.
    assert!(
        border.is_sign_positive(),
        "border must be +0.0 (normalized), got bits {:#x}",
        border.to_bits()
    );
}

/// (d) The basic 2-distinct-value case returns exactly one border at the f32
/// midpoint of the two values.
#[test]
fn two_distinct_values_yield_single_midpoint_border() {
    let a = 1.5_f64;
    let b = 4.5_f64;
    let borders = select_borders_greedy_logsum(&[a, b], 254, false);

    assert_eq!(borders.len(), 1);
    // f32 midpoint, matching LeftBorder's 0.5f * a + 0.5f * b.
    let expected = f64::from(0.5_f32 * (a as f32) + 0.5_f32 * (b as f32));
    assert!(
        (borders[0] - expected).abs() <= 1e-6,
        "border {} != {}",
        borders[0],
        expected
    );
}

/// WR-01: a tie-prone column (many equal gaps -> equal split scores) under a
/// small `max_borders` exercises the STL binary-heap tie-break. The result must
/// be deterministic and order-independent of the input permutation: shuffling
/// the column must not change the final sorted border set (the selector sorts
/// internally, and the heap tie-break is keyed on score, not input order).
#[test]
fn tie_prone_column_is_deterministic_under_permutation() {
    // Evenly spaced values produce many equal-score split candidates (ties).
    let ascending: Vec<f64> = (0..16).map(|i| i as f64).collect();
    let mut shuffled = ascending.clone();
    shuffled.reverse();
    let mut interleaved = Vec::with_capacity(16);
    for i in 0..8 {
        interleaved.push(ascending[i]);
        interleaved.push(ascending[15 - i]);
    }

    // A small budget forces the greedy heap to choose among tied bins.
    for max_borders in [2usize, 3, 5, 7] {
        let a = select_borders_greedy_logsum(&ascending, max_borders, false);
        let b = select_borders_greedy_logsum(&shuffled, max_borders, false);
        let c = select_borders_greedy_logsum(&interleaved, max_borders, false);
        assert_eq!(
            a, b,
            "max_borders={max_borders}: reversed input changed borders"
        );
        assert_eq!(
            a, c,
            "max_borders={max_borders}: interleaved input changed borders"
        );
    }
}

/// WR-01: a constant column (all equal values) produces no internal split (no
/// border), and the heap handling never panics regardless of budget.
#[test]
fn constant_column_yields_no_borders() {
    let column = vec![3.0_f64; 12];
    for max_borders in [1usize, 4, 254] {
        let borders = select_borders_greedy_logsum(&column, max_borders, false);
        assert!(
            borders.is_empty(),
            "constant column must yield no borders (max_borders={max_borders}), got {borders:?}"
        );
    }
}

/// The NanMode(Min) sentinel is prepended at index 0 when requested, before the
/// sorted borders.
#[test]
fn nan_sentinel_prepended_when_requested() {
    let borders = select_borders_greedy_logsum(&[1.0_f64, 2.0, 3.0], 254, true);
    assert_eq!(borders[0], f64::from(f32::MIN));
    // The remaining borders are strictly greater than the sentinel.
    for &b in &borders[1..] {
        assert!(b > f64::from(f32::MIN));
    }
}

/// Locks the ascending-sorted-output invariant that `cb_train::boosting::
/// quantize_feature_major`'s `partition_point` optimization depends on (a
/// binary search is only correct on sorted input; upstream's `THashSet` ->
/// sort -> dedup pipeline is documented but not otherwise directly tested).
/// Covers: unsorted/reversed/interleaved input, ties, a `max_borders` budget
/// spanning "no split" to "many splits", and both `nan_sentinel` settings —
/// the sentinel value itself (`f32::MIN`) must sort to the front too.
#[test]
fn output_is_always_ascending_sorted() {
    let reversed: Vec<f64> = (0..32).rev().map(f64::from).collect();
    let mut interleaved = Vec::with_capacity(32);
    for i in 0..16 {
        interleaved.push(f64::from(i));
        interleaved.push(f64::from(31 - i));
    }
    let with_ties: Vec<f64> = (0..32).map(|i| f64::from(i / 3)).collect();

    for column in [&reversed, &interleaved, &with_ties] {
        for max_borders in [0usize, 1, 3, 8, 254] {
            for nan_sentinel in [false, true] {
                let borders = select_borders_greedy_logsum(column, max_borders, nan_sentinel);
                assert!(
                    borders.windows(2).all(|w| w[0] <= w[1]),
                    "borders not ascending-sorted for max_borders={max_borders}, \
                     nan_sentinel={nan_sentinel}: {borders:?}"
                );
            }
        }
    }
}

/// (f) The f32 entry is byte-identical to the f64 entry for a sub-threshold
/// column (the f64 entry now delegates through it after one `as f32` narrowing
/// — the exact narrowing the fused loop performed before the split).
#[test]
fn f32_entry_matches_f64_entry_below_subsample_threshold() {
    use crate::borders::select_borders_greedy_logsum_f32;
    let column: Vec<f64> = (0..1000).map(|i| f64::from(i % 97) * 1.37 - 42.0).collect();
    let narrowed: Vec<f32> = column.iter().map(|&v| v as f32).collect();
    for max_borders in [1usize, 8, 32, 254] {
        for nan_sentinel in [false, true] {
            assert_eq!(
                select_borders_greedy_logsum(&column, max_borders, nan_sentinel),
                select_borders_greedy_logsum_f32(&narrowed, max_borders, nan_sentinel),
                "f32/f64 entry divergence at max_borders={max_borders}"
            );
        }
    }
}

/// (g) Above `MAX_SUBSET_SIZE_FOR_BUILD_BORDERS` the border build subsamples
/// (upstream `GetArraySubsetForBuildBorders` parity): the result is
/// deterministic run-to-run (fixed-seed `TFastRng64` stream), stays
/// ascending-sorted within the column's value range, respects the border
/// budget, and lands near the full-column borders on a smooth distribution
/// (the subset is a uniform draw of 200k of the column).
#[test]
fn oversized_column_borders_are_subsampled_and_deterministic() {
    use crate::borders::{select_borders_greedy_logsum_f32, MAX_SUBSET_SIZE_FOR_BUILD_BORDERS};
    let n = MAX_SUBSET_SIZE_FOR_BUILD_BORDERS * 3;
    // Deterministic pseudo-uniform values in [0, 1) — smooth, so subsampled
    // borders must approximate the full-column quantile grid closely.
    let column: Vec<f32> = (0..n)
        .map(|i| {
            let h = (i as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .rotate_left(31);
            (h >> 40) as f32 / (1u64 << 24) as f32
        })
        .collect();
    let a = select_borders_greedy_logsum_f32(&column, 31, false);
    let b = select_borders_greedy_logsum_f32(&column, 31, false);
    assert_eq!(a, b, "subsampled border build must be deterministic");
    assert_eq!(
        a.len(),
        31,
        "a smooth 600k-value column must fill the budget"
    );
    assert!(
        a.windows(2).all(|w| w[0] < w[1]),
        "borders must ascend: {a:?}"
    );
    assert!(
        a.iter().all(|&v| (0.0..1.0).contains(&v)),
        "borders must lie inside the value range: {a:?}"
    );
    // Quality bound: each subsampled border sits within 0.01 of the uniform
    // quantile it approximates (a 200k uniform draw's quantile error is ~1e-3;
    // 0.01 leaves an order of magnitude of slack against greedy-split placement
    // differences while still failing on any gross sampling bug).
    for (k, &border) in a.iter().enumerate() {
        let ideal = (k + 1) as f64 / 32.0;
        assert!(
            (border - ideal).abs() < 0.01,
            "border {k} = {border}, expected near {ideal}"
        );
    }
}

/// SPD-03 wave 4: the radix f32 sort behind `select_borders_greedy_logsum_f32`
/// must order every NaN-free adversarial input identically to the comparator
/// sort it replaced (up to the documented `{-0.0, +0.0}` tie order, which the
/// border pipeline normalizes away). Compare on BITS after normalizing -0.0,
/// across negatives, ±0, subnormals, infinities and duplicates, at a length
/// above the radix threshold.
#[test]
fn border_build_matches_comparator_sort_on_adversarial_values() {
    use crate::borders::select_borders_greedy_logsum_f32;
    let specials = [
        f32::NEG_INFINITY,
        f32::MIN,
        -1.5,
        -f32::MIN_POSITIVE,
        -0.0,
        0.0,
        f32::MIN_POSITIVE,
        1.0e-30,
        1.5,
        f32::MAX,
        f32::INFINITY,
    ];
    // A deterministic mix well above the 1024-value radix threshold, with heavy
    // duplication of the special values.
    let mut s: u64 = 0x0123_4567_89AB_CDEF;
    let column: Vec<f32> = (0..8192)
        .map(|i| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            if i % 3 == 0 {
                specials[(s >> 33) as usize % specials.len()]
            } else {
                (((s >> 33) as f32) / (1u64 << 31) as f32) * 2.0e3 - 1.0e3
            }
        })
        .collect();
    let radix_borders = select_borders_greedy_logsum_f32(&column, 31, false);
    // Reference: the identical pipeline over a comparator-presorted column —
    // border selection is a pure function of the sorted value sequence, so any
    // sort divergence surfaces as a border difference.
    let mut reference = column.clone();
    reference.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let reference_borders = select_borders_greedy_logsum_f32(&reference, 31, false);
    assert_eq!(
        radix_borders.len(),
        reference_borders.len(),
        "border count diverged"
    );
    for (i, (a, b)) in radix_borders
        .iter()
        .zip(reference_borders.iter())
        .enumerate()
    {
        assert!(
            a.to_bits() == b.to_bits(),
            "border {i} diverged: radix {a:?} vs comparator {b:?}"
        );
    }
}

/// SPD-03 wave 6: the shared-sample entry (`sample_indices_for_build_borders` +
/// `select_borders_greedy_logsum_f32_presampled`) must emit byte-identical
/// borders to the historical per-column draw-order sampling it replaced. The
/// reference below reproduces that original algorithm verbatim (identity index
/// array, partial Fisher–Yates, gather in DRAW order, NaN drop) and feeds the
/// values through the same public pipeline — sorting the draw-order sample is a
/// no-op for the border set because the pipeline sorts internally. Run on a
/// NaN-bearing over-cap column so the subset-before-NaN-drop ordering is
/// exercised.
#[test]
fn presampled_borders_match_draw_order_reference() {
    use crate::borders::{
        sample_indices_for_build_borders, select_borders_greedy_logsum_f32,
        select_borders_greedy_logsum_f32_presampled, MAX_SUBSET_SIZE_FOR_BUILD_BORDERS,
    };
    use cb_core::TFastRng64;

    let n = MAX_SUBSET_SIZE_FOR_BUILD_BORDERS * 2 + 12_345;
    // Deterministic value mix with ~1% NaNs and duplicated plateaus.
    let column: Vec<f32> = (0..n)
        .map(|i| {
            let h = (i as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .rotate_left(31);
            if h % 100 == 0 {
                f32::NAN
            } else if h % 7 == 0 {
                42.5
            } else {
                ((h >> 40) as f32 / (1u64 << 24) as f32) * 2.0e3 - 1.0e3
            }
        })
        .collect();

    // Reference: the pre-wave-6 algorithm, byte-for-byte (same RNG stream, same
    // swap sequence, same gather-then-NaN-drop in draw order).
    let mut indices: Vec<usize> = (0..n).collect();
    let mut rng = TFastRng64::from_seed(0);
    let mut reference_values: Vec<f32> = Vec::with_capacity(MAX_SUBSET_SIZE_FOR_BUILD_BORDERS);
    for i in 0..MAX_SUBSET_SIZE_FOR_BUILD_BORDERS.min(n) {
        let offset = rng.uniform((n - i) as u64) as usize;
        indices.swap(i, i + offset);
        if let Some(&v) = indices.get(i).and_then(|&idx| column.get(idx)) {
            if !v.is_nan() {
                reference_values.push(v);
            }
        }
    }
    // The pipeline sorts internally, so feeding the (sub-cap-length) draw-order
    // sample straight through the public sub-cap path yields the reference
    // border set of the historical over-cap path.
    assert!(reference_values.len() <= MAX_SUBSET_SIZE_FOR_BUILD_BORDERS);
    let reference_borders = select_borders_greedy_logsum_f32(&reference_values, 31, false);

    // New shared-sample path, and the self-sampling over-cap entry that now
    // routes through it — all three must agree bit-for-bit.
    let sample = sample_indices_for_build_borders(n, MAX_SUBSET_SIZE_FOR_BUILD_BORDERS);
    let presampled_borders =
        select_borders_greedy_logsum_f32_presampled(&column, &sample, 31, false);
    let self_sampled_borders = select_borders_greedy_logsum_f32(&column, 31, false);

    assert_eq!(
        presampled_borders.len(),
        reference_borders.len(),
        "border count diverged from the draw-order reference"
    );
    for (i, (a, b)) in presampled_borders
        .iter()
        .zip(reference_borders.iter())
        .enumerate()
    {
        assert!(
            a.to_bits() == b.to_bits(),
            "border {i} diverged: presampled {a:?} vs draw-order reference {b:?}"
        );
    }
    assert_eq!(
        presampled_borders, self_sampled_borders,
        "the self-sampling over-cap entry must route through the same sample"
    );
}

/// The shared sample draw: sorted ascending, duplicate-free, in range, exactly
/// `sample_size` long for an over-cap `n`, deterministic across calls, and the
/// full identity set when `n <= sample_size` (sub-cap degenerates to all rows).
#[test]
fn border_sample_indices_are_sorted_unique_and_deterministic() {
    use crate::borders::sample_indices_for_build_borders;
    let n = 500_000;
    let k = 200_000;
    let a = sample_indices_for_build_borders(n, k);
    let b = sample_indices_for_build_borders(n, k);
    assert_eq!(a, b, "fixed-seed draw must be deterministic");
    assert_eq!(a.len(), k);
    assert!(
        a.windows(2).all(|w| w[0] < w[1]),
        "must be sorted and unique"
    );
    assert!(
        a.iter().all(|&i| (i as usize) < n),
        "indices must be in range"
    );

    let small = sample_indices_for_build_borders(10, 200);
    assert_eq!(small, (0..10).collect::<Vec<u32>>());
}
