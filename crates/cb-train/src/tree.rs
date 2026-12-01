//! Oblivious (symmetric) tree growth — `GreedyTensorSearchOblivious` and the
//! strict first-wins split tie-break (TRAIN-02).
//!
//! # Source of truth
//!
//! `catboost/private/libs/algo/greedy_tensor_search.cpp`:
//! - `:1189-1259` — for `curDepth in 0..MaxDepth` exactly ONE split is selected
//!   per level via `SelectBestCandidate` and applied across the whole level; a
//!   depth-`d` tree has `d` splits and `2^d` leaves.
//! - `:948-966` — `SelectBestCandidate` uses strict `if (gain > bestGain)` over a
//!   FIXED candidate-iteration order (feature index ascending, border ascending
//!   within feature). The FIRST candidate reaching the max wins; later
//!   equal-gain candidates do NOT replace it (Pitfall 1). Do NOT sort by score;
//!   do NOT use `>=`.
//!
//! The split score is the L2 `AddLeafPlain` fold over the candidate's leaves
//! (`cb_compute::l2_split_score`), computed over the leaf statistics reduced
//! host-side via `cb_core::sum_f64` (D-02/D-05) by `cb_compute::reduce_leaf_stats`.
//!
//! # Leaf indexing
//!
//! An object's leaf index is the `d`-bit number formed by its split outcomes,
//! split `i` contributing bit `i` (forward bit order, verified against the
//! upstream `model.json` leaf ordering): `idx |= (passes_split_i << i)`.
//!
//! # Fallibility
//!
//! Depth is capped at [`MAX_DEPTH`] (upstream `MaxDepth`); a larger depth is a
//! [`CbError::DepthExceeded`] BEFORE any `2^depth` allocation (T-03-01-02). No
//! `unwrap`/`expect`/raw float fold (deny-lints + D-08).

use cb_compute::{
    bin_of, build_bucket_histogram, calculate_pairwise_score,
    compute_der_sums as compute_pairwise_der_sums, compute_pair_weight_statistics,
    cosine_split_score, l2_split_score, multi_dim_split_score, reduce_leaf_stats, scale_l2_reg,
    scan_and_score_borders, scan_and_score_borders_into, scan_and_score_one_hot_bins_into,
    scan_border_to_leaf_stats, BucketHistogram, EScoreFunction, GroupSpan, LeafStats,
    ScanScoreScratch, MINIMAL_SCORE,
};

/// Dispatch the configured split-score calcer over reduced leaf statistics.
///
/// catboost CPU supports exactly Cosine (default) and L2 (`score_calcers.h`);
/// the three additional FIRST-ORDER variants (`SolarL2`/`LOOL2`/`SatL2`) are GPU-only
/// upstream (D-6.4-06) and route through the single
/// [`cb_compute::multi_dim_split_score`] seam (D-6.4-03 single code path) wrapped as a
/// one-dimension call so the dim=1 fold is byte-identical to the scalar score. Every
/// reachable variant here computes its per-leaf term from the first-order stats
/// (`sum_weighted_delta` = gradient sum, `sum_weight` = weight count).
///
/// The second-order (Newton) score functions `NewtonL2` / `NewtonCosine` are NOT
/// reachable on this path: `validate_score_function` (CR-01) rejects them at train
/// time because the CPU scoring path produces only the first-order weight-count
/// reduction, so they would silently degrade to L2 / Cosine. They remain in the
/// `EScoreFunction` enum (the score FORMULA seam in `multi_dim_split_score`) for the
/// future GPU der2-hessian-fill path, but cannot be selected for CPU training.
#[inline]
fn split_score(score_function: EScoreFunction, leaves: &[LeafStats], scaled_l2: f64) -> f64 {
    match score_function {
        // Hot path: the two shipped CPU functions stay on the dedicated scalar calcers
        // so the 05-19 Task A L2-vs-Cosine split lock is byte-identical (no-regression).
        EScoreFunction::Cosine => cosine_split_score(leaves, scaled_l2),
        EScoreFunction::L2 => l2_split_score(leaves, scaled_l2),
        // The five GPU-only variants reuse the single multi-dim seam at dim=1.
        EScoreFunction::SolarL2
        | EScoreFunction::NewtonL2
        | EScoreFunction::NewtonCosine
        | EScoreFunction::LOOL2
        | EScoreFunction::SatL2 => {
            let per_dim = [leaves.to_vec()];
            multi_dim_split_score(score_function, &per_dim, scaled_l2)
        }
    }
}
use cb_core::{CbError, CbResult, TFastRng64};

// PERF-03: data-parallel per-feature work. Parallelism is over INDEPENDENT
// features only — each feature owns disjoint histogram rows / bin columns and its
// per-bin fold stays the sequential `cb_core::sum_f64`, so `collect` into a
// feature-ordered Vec is byte-for-byte deterministic (no cross-feature float
// reduction, no unordered merge — 21-RESEARCH Pitfall 5).
use rayon::prelude::*;

use crate::fold::{body_sum_weights, body_tail_segments};

// Tests live in dedicated sibling files (source/test separation, CLAUDE.md /
// AGENTS.md — no test body in this production file). Mounted as CHILD modules of
// `tree` so the canonical filters select them: `cargo test -p catboost-pure-train tree::`
// selects all tree tests; `cargo test -p catboost-pure-train tree::tie_break` selects the
// Pitfall-1 tie-break tests (mounted at `tree::tie_break`).
#[cfg(test)]
#[path = "tree_test.rs"]
mod general;

#[cfg(test)]
#[path = "tree_tie_break_test.rs"]
mod tie_break;

#[cfg(test)]
#[path = "tree_ordered_test.rs"]
mod ordered;

#[cfg(test)]
#[path = "tree_pairwise_test.rs"]
mod pairwise;

#[cfg(test)]
#[path = "tree_one_hot_fused_test.rs"]
mod tree_one_hot_fused_test;

/// Maximum supported tree depth (upstream `MaxDepth`). Capping `depth <= 16`
/// keeps `2^depth` within `usize` and bounds leaf-buffer allocation.
pub const MAX_DEPTH: usize = 16;

/// One split in an oblivious tree: a `value > border` test on one float feature.
///
/// This is the canonical float-split type shared with `cb-model` (`pub use
/// cb_train::Split`). The ORD-04 one-hot categorical split is a SEPARATE type
/// ([`OneHotSplit`]) confined to the categorical tree-growth path so this widely
/// re-used struct stays byte-for-byte unchanged (no cross-crate literal churn).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Split {
    /// The float feature this split tests.
    pub feature: usize,
    /// The split border (threshold); an object passes when `value > border`.
    pub border: f64,
}

/// One one-hot categorical split: a `cat_bin == value` equality test on one
/// categorical feature (`ESplitType::OneHotFeature`,
/// `IsTrueOneHotFeature(featureValue, splitValue) = featureValue == splitValue`,
/// `catboost/libs/model/split.h:16-17`). The bin is the first-seen perfect-hash
/// bin (`cb_data::PerfectHash`) of the object's categorical value (ORD-04).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OneHotSplit {
    /// The categorical feature this split tests.
    pub feature: usize,
    /// The categorical bin this split tests equality against (`splitValue`).
    pub value: u32,
}

/// A split in the ORD-04 categorical tree-growth path: either a float
/// `value > border` ([`Split`]) or a one-hot `cat_bin == value` ([`OneHotSplit`]).
/// Used only inside the categorical-aware search ([`grow_one_hot_tree`]); the
/// numeric first-slice path keeps using bare [`Split`] unchanged.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AnySplit {
    /// A float threshold split.
    Float(Split),
    /// A one-hot categorical equality split.
    OneHot(OneHotSplit),
}

/// A trainer-side tensor / combination CTR split spec (ORD-05 / D-05): a
/// `ctr_value > border` test on a materialized CTR feature value computed over
/// the combined categorical [`crate::TProjection`]. The trainer persists one of
/// these per chosen CTR split so [`crate::Model`] → `cb_model::Model::from_trained`
/// can lift it into the canonical model's CTR-split representation. The CTR
/// VALUE math underneath is the 05-04/05/06 online accumulation keyed on the
/// combined projection hash (consumed, not re-derived here).
///
/// `prior_num` / `prior_denom` carry the CTR prior (`Borders:Prior=0.5` pins
/// `prior_num = 0.5`, `prior_denom = 1`, RESEARCH A6); `ctr_type` is the i8
/// discriminant of the baked `CtrValueTable` type (the SAME values as
/// `crate::ECtrType` / `cb_model::ECtrType`); `target_border_idx` selects the
/// Buckets per-class numerator (default `0`).
#[derive(Debug, Clone, PartialEq)]
pub struct CtrSplitSpec {
    /// The combined categorical projection (sorted cat-feature member set).
    pub projection: crate::TProjection,
    /// The CTR type i8 discriminant of the baked table this split tests.
    pub ctr_type: i8,
    /// The CTR prior numerator (`PriorNum`).
    pub prior_num: f64,
    /// The CTR prior denominator (`PriorDenom`).
    pub prior_denom: f64,
    /// The Buckets per-class numerator selector (default `0`).
    pub target_border_idx: usize,
    /// The CTR-value threshold; the split passes when `ctr_value > border`.
    pub border: f64,
    /// The inference `Shift` derived from the prior (`calc_normalization(prior_num)`
    /// → `shift`); `0.0` for the in-scope `Borders:Prior=0.5/1`. Threaded into
    /// `cb_model::CtrSplit.shift` so the apply path scales the CTR value into the
    /// same baked-border space (Plan 05-14). Defaults to `0.0` until the bake sets
    /// it on a chosen split.
    pub shift: f64,
    /// The inference `Scale` derived from `ctr_border_count / norm`
    /// (`Borders:Prior=0.5/1` → `15/1 = 15`). Threaded into
    /// `cb_model::CtrSplit.scale`. Defaults to `1.0` until the bake sets it.
    pub scale: f64,
}

/// A scored candidate split during the greedy search. `score` is the L2 split
/// score (`l2_split_score`) of applying this split across the current level.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    /// Candidate float feature index.
    pub feature: usize,
    /// Candidate split border.
    pub border: f64,
    /// L2 split score of this candidate.
    pub score: f64,
}

/// The grown oblivious tree's structure: the ordered splits and the per-object
/// leaf assignment (`leaf_of[i]` in `0..2^depth`). Leaf VALUES are computed by
/// the boosting loop (`cb-train::boosting`) from these assignments.
#[derive(Debug, Clone, PartialEq)]
pub struct GrownTree {
    /// The `depth` ordered splits (one per level).
    pub splits: Vec<Split>,
    /// The chosen ONE-HOT categorical splits (SPEC-OH-07), one per level a
    /// one-hot candidate won, in level order. EMPTY for every float-only /
    /// CTR-only / ordered search, so their consumers keep compiling unchanged
    /// (the empty-parallel-vector precedent of `ctr_splits` / `level_kinds`).
    /// [`Self::level_kinds`] is the only record of how these interleave with
    /// [`Self::splits`].
    pub one_hot_splits: Vec<OneHotSplit>,
    /// Per-object leaf index (`0..2^depth`), object order.
    pub leaf_of: Vec<usize>,
    /// The chosen tensor / combination CTR splits (ORD-05), one
    /// [`CtrSplitSpec`] per level a CTR candidate won. EMPTY for the float-only /
    /// one-hot / ordered searches (so their consumers keep compiling unchanged).
    /// The boosting loop persists these onto the [`crate::ObliviousTree`] and
    /// (Plan 05-13 Task 2) REASSIGNS `leaf_of` over the averaging-fold CTR column
    /// using these chosen borders for LEAF-VALUE estimation.
    pub ctr_splits: Vec<CtrSplitSpec>,
    /// The per-level chosen-split kinds in level order: each entry records whether
    /// level `d` is a float split (and its index into [`Self::splits`]) or a CTR
    /// split (and its index into [`Self::ctr_splits`] plus the chosen CTR-value
    /// border the `ctr_bin > border` test uses). Empty for the searches that do
    /// not mix CTR candidates. Drives the forward-bit leaf index when float and
    /// CTR levels interleave, and lets Plan 05-13 Task 2 rebuild `leaf_of` over the
    /// averaging-fold CTR column in the correct level order.
    pub level_kinds: Vec<LevelKind>,
    /// Per-NODE `(left_subtree_diff, right_subtree_diff)` offsets for a TRUE
    /// non-symmetric tree (FEAT-06 / D-6.6-04, `TNonSymmetricTreeStepNode`). EMPTY
    /// for every oblivious / one-hot / ordered / CTR search (those leave the
    /// `splits` + forward-bit `leaf_of` representation untouched, so existing
    /// callers compile and behave unchanged — the empty-parallel-vector precedent of
    /// `ctr_splits` / `level_kinds`). When NON-empty this `GrownTree` is a
    /// non-symmetric node graph produced by [`leaf_wise_grower`]: `splits[i]` is the
    /// split at node `i`, a `(0, 0)` entry marks a terminal (leaf) node, and an
    /// interior node's chosen diff is ADDED to the current node index to reach the
    /// next node. `cb_model::Model::from_trained` lifts this into
    /// `TreeVariant::NonSymmetric`.
    pub step_nodes: Vec<(u16, u16)>,
    /// Per-NODE index into the distinct leaf list for a non-symmetric tree
    /// (`NonSymmetricNodeIdToLeafId`). Only meaningful for terminal nodes (a
    /// `(0, 0)` `step_nodes` entry). EMPTY for the oblivious searches. Same length
    /// as `step_nodes` when populated.
    pub node_id_to_leaf_id: Vec<u32>,
    /// Per-LEVEL CONTINUE direction for a REGION path (GPUT-18 / D-03a). EMPTY for
    /// every oblivious / non-symmetric search. When NON-empty this `GrownTree` is a
    /// region PATH (NOT a node graph): `splits[level]` is the level's split, the
    /// walk descends while `(value > border) == region_directions[level]`, and
    /// `leaf_of[obj]` is the object's terminal bin (`0..=depth`). Length equals
    /// `splits.len()` (== depth). `cb_model::Model::from_trained` lifts this into
    /// `TreeVariant::Region`.
    pub region_directions: Vec<bool>,
    /// Per-LEVEL one-hot flag for a REGION path (`feature.OneHotFeature`). EMPTY for
    /// non-region searches; all `false` for the CPU float grower (which emits
    /// `value > border` splits only). Same length as `region_directions`.
    pub region_one_hot: Vec<bool>,
}

/// One level's chosen-split kind in [`GrownTree::level_kinds`] (ORD-05): a float
/// split or a CTR split. Records the index back into the parallel `splits` /
/// `ctr_splits` vectors plus, for CTR levels, the chosen CTR-value `border` the
/// forward-bit `ctr_bin > border` leaf test uses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LevelKind {
    /// This level is a float `value > border` split; the payload is its index
    /// into [`GrownTree::splits`].
    Float(usize),
    /// This level is a ONE-HOT `cat_bin == value` split (SPEC-OH-07); the payload
    /// is its index into [`GrownTree::one_hot_splits`].
    OneHot(usize),
    /// This level is a CTR `ctr_bin > border` split; the payload is its index into
    /// [`GrownTree::ctr_splits`] and the chosen CTR-value border.
    Ctr {
        /// Index into [`GrownTree::ctr_splits`].
        ctr_idx: usize,
        /// The chosen CTR-value border (`ctr_bin > border` passes).
        border: f64,
    },
}

/// Reject a depth that exceeds [`MAX_DEPTH`] before any `2^depth` allocation.
///
/// # Errors
/// [`CbError::DepthExceeded`] if `depth > MAX_DEPTH`.
pub fn check_depth(depth: usize) -> CbResult<()> {
    if depth > MAX_DEPTH {
        Err(CbError::DepthExceeded {
            depth,
            max: MAX_DEPTH,
        })
    } else {
        Ok(())
    }
}

/// The leaf index for an object given its per-split outcomes (`passes[i]` is
/// whether the object passes split `i`): forward bit order, split `i` -> bit `i`.
#[must_use]
pub fn leaf_index(passes: &[bool]) -> usize {
    let mut idx = 0usize;
    for (i, &p) in passes.iter().enumerate() {
        if p {
            idx |= 1usize << i;
        }
    }
    idx
}

/// Select the best candidate split with the strict first-wins tie-break
/// (`greedy_tensor_search.cpp:948-966`): iterate `candidates` in the given order
/// (the caller supplies upstream order — feature ascending, border ascending) and
/// keep the FIRST candidate whose score strictly exceeds the running best
/// (`score > best`). Returns `None` for an empty candidate list.
///
/// Strict `>` is load-bearing: a `>=` would pick the LATER equal-gain candidate
/// and diverge from upstream (Pitfall 1).
#[must_use]
pub fn select_best_candidate(candidates: &[Candidate]) -> Option<Candidate> {
    select_best(candidates).copied()
}

/// Anything the level argmax can rank (SPEC-OH-06). Implemented by [`Candidate`]
/// (float borders) and [`LevelCandidate`] (float OR one-hot), so BOTH kinds go
/// through the ONE argmax below rather than a second hand-rolled scan — the
/// drift class that would let the float-vs-one-hot tie-break diverge from the
/// float-vs-float one.
trait HasScore {
    /// This candidate's split score.
    fn score(&self) -> f64;
}

impl HasScore for Candidate {
    fn score(&self) -> f64 {
        self.score
    }
}

/// THE level argmax (`greedy_tensor_search.cpp:948-966`): iterate in the
/// caller's enumeration order and keep the FIRST candidate whose score strictly
/// exceeds the running best, seeded at [`MINIMAL_SCORE`].
///
/// Strict `>` is load-bearing: a `>=` would pick the LATER equal-gain candidate
/// and diverge from upstream (Pitfall 1). With one-hot candidates enumerated
/// AFTER the floats (SPEC-OH-06), that same strictness is what makes an exact
/// float/one-hot score tie resolve to the FLOAT.
fn select_best<T: HasScore>(candidates: &[T]) -> Option<&T> {
    let mut best: Option<&T> = None;
    let mut best_score = MINIMAL_SCORE;
    for candidate in candidates {
        // STRICT `>` (NOT `>=`): first-wins on equal gain.
        if candidate.score() > best_score {
            best_score = candidate.score();
            best = Some(candidate);
        }
    }
    best
}

/// One scored candidate of the FUSED level search (SPEC-OH-06): a float border
/// candidate or a one-hot equality candidate. Both are ranked by the SAME
/// [`select_best`] over ONE flat vector whose order is
/// `floats (feature asc x border asc)` THEN
/// `one-hots (cat feature asc x bin asc)` — upstream's `AddFloatFeatures` then
/// `AddOneHotFeatures` ordering (`greedy_tensor_search.cpp:1020-1021`).
#[derive(Debug, Clone, Copy, PartialEq)]
enum LevelCandidate {
    /// A float `value > border` candidate.
    Float(Candidate),
    /// A one-hot `cat_bin == value` candidate.
    OneHot {
        /// The categorical feature index.
        feature: usize,
        /// The categorical bin tested for equality.
        value: u32,
        /// This candidate's split score.
        score: f64,
    },
}

impl HasScore for LevelCandidate {
    fn score(&self) -> f64 {
        match self {
            Self::Float(c) => c.score,
            Self::OneHot { score, .. } => *score,
        }
    }
}

impl LevelCandidate {
    /// The concrete [`AnySplit`] this candidate selects.
    fn to_split(self) -> AnySplit {
        match self {
            Self::Float(c) => AnySplit::Float(Split {
                feature: c.feature,
                border: c.border,
            }),
            Self::OneHot { feature, value, .. } => AnySplit::OneHot(OneHotSplit { feature, value }),
        }
    }
}

/// Per-object access to feature values for split tests: float `value > border`
/// columns plus optional one-hot categorical bin columns (`cat_bins`). SoA
/// layout, object order preserved for D-05.
pub struct FeatureMatrix<'a> {
    /// `feature_values[f]` is float feature `f`'s per-object `f32` column.
    pub feature_values: &'a [Vec<f32>],
    /// `feature_borders[f]` is the ascending candidate borders for float feature
    /// `f` (the model's float-feature borders).
    pub feature_borders: &'a [Vec<f64>],
    /// `cat_bins[c]` is categorical feature `c`'s per-object first-seen
    /// perfect-hash bin column (`cb_data::PerfectHash`), for one-hot
    /// `cat_bin == value` splits (ORD-04). Empty for the numeric-only first
    /// slice (no categorical features).
    pub cat_bins: &'a [Vec<u32>],
}

impl<'a> FeatureMatrix<'a> {
    /// Construct a numeric-only matrix (no categorical features). The
    /// backward-compatible constructor for the float first-slice callers.
    #[must_use]
    pub fn new(feature_values: &'a [Vec<f32>], feature_borders: &'a [Vec<f64>]) -> Self {
        Self {
            feature_values,
            feature_borders,
            cat_bins: &[],
        }
    }

    /// Number of float features.
    #[must_use]
    pub fn n_features(&self) -> usize {
        self.feature_values.len()
    }

    /// Number of categorical features (one-hot bin columns).
    #[must_use]
    pub fn n_cat_features(&self) -> usize {
        self.cat_bins.len()
    }

    /// Whether float feature `feature` routes `NaN` ABOVE every border, i.e. it
    /// was quantized under `nan_mode=Max`.
    ///
    /// Upstream carries the NaN routing in the BORDER LIST: `Min` PREPENDS an
    /// `f32::MIN` sentinel, `Max` APPENDS an `f32::MAX` one. No FINITE `f32` can
    /// be `> f32::MAX`, so a trailing `f32::MAX` border is a split only a NaN can
    /// pass — which is exactly why upstream appends it. Mirrors
    /// `cb_model::apply::nan_is_above_all_borders`, so the trainer and the apply
    /// path agree on where a missing value goes.
    #[must_use]
    fn nan_is_above_all_borders(&self, feature: usize) -> bool {
        self.feature_borders
            .get(feature)
            .and_then(|borders| borders.last())
            .is_some_and(|&b| b == f64::from(f32::MAX))
    }

    /// Whether object `obj` passes the float split `value > border` on float
    /// feature `feature`. Out-of-range indices return `false` defensively (the
    /// trainer passes valid indices).
    ///
    /// A `NaN` value takes the feature's NaN treatment
    /// ([`Self::nan_is_above_all_borders`]) rather than the raw comparison, so a
    /// `nan_mode=Max` feature sends missing values right at EVERY level, not
    /// just at the sentinel split. Under `nan_mode=Min` (the catboost default)
    /// and on NaN-free data the IEEE result already IS the treatment, so that
    /// path is byte-for-byte unchanged.
    #[must_use]
    fn passes_float(&self, feature: usize, obj: usize, border: f64) -> bool {
        match self
            .feature_values
            .get(feature)
            .and_then(|col| col.get(obj))
        {
            Some(&v) if v.is_nan() => self.nan_is_above_all_borders(feature),
            Some(&v) => f64::from(v) > border,
            None => false,
        }
    }

    /// Whether object `obj` passes the one-hot split `cat_bin == value` on
    /// categorical feature `feature` (`IsTrueOneHotFeature`, `split.h:16-17`).
    /// Out-of-range indices return `false` defensively.
    #[must_use]
    fn passes_one_hot(&self, feature: usize, obj: usize, value: u32) -> bool {
        self.cat_bins
            .get(feature)
            .and_then(|col| col.get(obj))
            .is_some_and(|&bin| bin == value)
    }

    /// Whether object `obj` passes the float [`Split`] `split`.
    #[must_use]
    fn passes(&self, split: &Split, obj: usize) -> bool {
        self.passes_float(split.feature, obj, split.border)
    }

    /// Whether object `obj` passes the [`AnySplit`] `split` (float or one-hot).
    #[must_use]
    fn passes_any(&self, split: &AnySplit, obj: usize) -> bool {
        match split {
            AnySplit::Float(s) => self.passes_float(s.feature, obj, s.border),
            AnySplit::OneHot(s) => self.passes_one_hot(s.feature, obj, s.value),
        }
    }
}

/// Assign every object to a leaf given the chosen float `splits` (forward bit
/// order). The numeric first-slice path.
fn assign_leaves(matrix: &FeatureMatrix, splits: &[Split], n_objects: usize) -> Vec<usize> {
    (0..n_objects)
        .map(|obj| {
            let passes: Vec<bool> = splits.iter().map(|s| matrix.passes(s, obj)).collect();
            leaf_index(&passes)
        })
        .collect()
}

/// Assign every object to a leaf given the chosen [`AnySplit`] list (float or
/// one-hot, forward bit order). The ORD-04 categorical path.
fn assign_leaves_any(matrix: &FeatureMatrix, splits: &[AnySplit], n_objects: usize) -> Vec<usize> {
    (0..n_objects)
        .map(|obj| {
            let passes: Vec<bool> = splits.iter().map(|s| matrix.passes_any(s, obj)).collect();
            leaf_index(&passes)
        })
        .collect()
}

/// Score one candidate split applied across the CURRENT level: extend the
/// already-chosen `splits` with the candidate, assign leaves, reduce per-leaf
/// stats (ordered, via `cb_compute::reduce_leaf_stats`), and fold the L2 score.
///
/// Retained as the REFERENCE per-candidate scorer (the per-object-order rescan) —
/// the documented analog base for [`score_candidate_ordered`] /
/// [`score_candidate_ctr_aware`] / [`score_candidate_any`], and (via
/// [`multi_dim_candidate_score`]) the equivalence anchor the WR-01 unit test
/// pins. The oblivious plain/perturbed grow path no longer calls it: it now
/// scores from the per-level [`BucketHistogram`] prefix scan (PERF-01), so this
/// function is not on the hot path.
#[allow(dead_code)]
fn score_candidate(
    matrix: &FeatureMatrix,
    chosen: &[Split],
    candidate: Split,
    der1: &[f64],
    weight: &[f64],
    scaled_l2: f64,
    n_objects: usize,
    score_function: EScoreFunction,
) -> f64 {
    let mut splits = chosen.to_vec();
    splits.push(candidate);
    let n_leaves = 1usize << splits.len();
    let leaf_of = assign_leaves(matrix, &splits, n_objects);
    multi_dim_candidate_score(
        &leaf_of,
        der1,
        weight,
        scaled_l2,
        n_objects,
        n_leaves,
        score_function,
    )
}

/// Score one candidate's leaf partition over the (possibly multi-dimensional)
/// dimension-major `der1` buffer via the SINGLE shared cross-dimension accumulator
/// ([`cb_compute::multi_dim_split_score`], RESEARCH "Multi-dim split-score
/// reduction"). `der1` is `der1[d*n_objects + i]` of length
/// `approx_dimension * n_objects`; `weight` is per-object (length `n_objects`,
/// shared across dimensions). The leaf partition `leaf_of` is shared across
/// dimensions (the oblivious structure is one tree).
///
/// The `approx_dimension` is inferred from `der1.len() / n_objects` (so the call
/// sites do not all need a new argument): for every scalar / binary loss `der1` is
/// length `n_objects`, the inferred dimension is `1`, the outer loop runs once, and
/// the resulting score is BYTE-IDENTICAL to the prior single-column
/// `split_score` (D-04 anchor, Pitfall 1). For multiclass `der1` is `k*n_objects`,
/// so each dimension's per-leaf stats are fed into the shared accumulator and the
/// transform is applied once (Cosine couples num/den inside the sqrt).
fn multi_dim_candidate_score(
    leaf_of: &[usize],
    der1: &[f64],
    weight: &[f64],
    scaled_l2: f64,
    n_objects: usize,
    n_leaves: usize,
    score_function: EScoreFunction,
) -> f64 {
    let approx_dimension = if n_objects == 0 {
        1
    } else {
        (der1.len() / n_objects).max(1)
    };
    // Per-dimension per-leaf stats: dimension `d` reduces over its own slice
    // `der1[d*n .. d*n+n]` against the SHARED `leaf_of` / per-object `weight`. At
    // dim=1 this is exactly one `reduce_leaf_stats(leaf_of, der1, weight, …)`.
    let per_dim_leaves: Vec<Vec<LeafStats>> = (0..approx_dimension)
        .map(|d| {
            let base = d * n_objects;
            // WR-01 (06.2-07): on a stride mismatch (der1.len() not a multiple of
            // n_objects, so this dimension's slice is out of range) fall back to an
            // EMPTY slice — scoring 0 for this dimension — NOT `der1` (the whole
            // buffer), which would silently feed a wrong-length, wrong-dimension
            // slice into reduce_leaf_stats and produce a plausible-but-wrong score.
            // The caller (compute_gradients) validates the shape upstream, so the
            // correctly-strided path is unchanged (dim=1 byte-identical, D-04).
            let der1_d = der1.get(base..base + n_objects).unwrap_or(&[]);
            reduce_leaf_stats(leaf_of, der1_d, weight, n_leaves)
        })
        .collect();
    multi_dim_split_score(score_function, &per_dim_leaves, scaled_l2)
}

/// Grow one oblivious tree of depth `depth` with the strict first-wins greedy
/// search (`GreedyTensorSearchOblivious`).
///
/// For each level `0..depth`, enumerate candidate splits in upstream order
/// (feature index ascending, then border ascending within the feature), score
/// each via the L2 calcer, and select the best with [`select_best_candidate`]
/// (strict `>`). The one chosen split is applied across the whole level. Returns
/// the `depth` splits and the final per-object leaf assignment.
///
/// # Errors
/// - [`CbError::DepthExceeded`] if `depth > MAX_DEPTH` (before allocation).
/// - [`CbError::Degenerate`] if a level has no candidate split at all (no
///   feature has any border), so no tree can be grown.
pub fn greedy_tensor_search_oblivious(
    matrix: &FeatureMatrix,
    der1: &[f64],
    weight: &[f64],
    scaled_l2: f64,
    depth: usize,
    n_objects: usize,
    score_function: EScoreFunction,
) -> CbResult<GrownTree> {
    // The unperturbed path is `random_strength == 0` with no RNG draws — exactly
    // the first-slice behaviour. Delegate to the perturbed search with `None`
    // perturbation and `None` penalties (the byte-identical pre-6.6 path).
    greedy_tensor_search_oblivious_perturbed(
        matrix,
        der1,
        weight,
        scaled_l2,
        depth,
        n_objects,
        None,
        score_function,
        None,
    )
}

/// The `random_strength` split-score perturbation state threaded through the
/// greedy search (`TRandomScore` / `SetBestScore` / `SelectBestCandidate`,
/// TRAIN-05). When supplied, every candidate score is perturbed by a normal draw
/// in the EXACT upstream order; when `None`, the search is the deterministic
/// first-slice path with zero RNG draws.
pub struct Perturbation<'a> {
    /// The persistent training RNG (`LearnProgress->Rand`). Consumed in upstream
    /// draw order: per level one `gen_rand` for the per-feature reseed seed, then
    /// one `std_normal` per candidate feature in `SelectBestCandidate`.
    pub rng: &'a mut TFastRng64,
    /// `scoreStDev` (`CalcScoreStDev`): the perturbation magnitude for this tree
    /// (`random_strength * derivativesStDevFromZero * modelSizeMultiplier`).
    pub score_st_dev: f64,
    /// `random_score_type` — which DISTRIBUTION the per-candidate draw comes
    /// from. This changes the RNG consumption per candidate (the normal draw is
    /// rejection sampling over PAIRS of uniforms; Gumbel takes exactly one), so
    /// it shifts the whole downstream draw stream, not just the noise scale.
    /// See [`cb_compute::ERandomScoreType`].
    pub score_type: cb_compute::ERandomScoreType,
    /// `rsm` — the per-level random-subspace fraction, in `(0, 1]`
    /// (`ObliviousTreeOptions->Rsm`). The per-level draws described on
    /// [`Self::rng`] are no longer discarded: feature `f` is a candidate at this
    /// level iff its draw is `<= rsm`
    /// (`SelectCandidatesAndCleanupStatsFromPrevTree`,
    /// `greedy_tensor_search.cpp:334`).
    ///
    /// `1.0` keeps EVERY feature (`gen_rand_real1()` returns a value in `[0, 1]`,
    /// so `draw <= 1.0` always holds) and is therefore byte-identical to the
    /// pre-rsm behaviour — the draws were already being taken and thrown away.
    pub rsm: f64,
}

/// Grow one oblivious tree with the OPTIONAL `random_strength` perturbation
/// (`GreedyTensorSearchOblivious` + `SetBestScore`/`SelectBestCandidate`).
///
/// Per level the upstream CPU single-host draw order is reproduced EXACTLY when
/// `perturb` is `Some` (Pitfall 3):
///
/// 1. `randSeed = Rand.GenRand()` — one draw from the main RNG (`CalcScores`,
///    `greedy_tensor_search.cpp:884`).
/// 2. `SetBestScore` (per candidate FEATURE `taskIdx`, `tensor_search_helpers.cpp:716`):
///    a FRESH `TFastRng64::from_seed(randSeed + taskIdx).advance(10)`, then per
///    border `instance = score + std_normal(featRng) * scoreStDev`, keeping the
///    border with the strict-max `instance` as that feature's `BestScore`
///    (Val = winning raw score, StDev = scoreStDev).
/// 3. `SelectBestCandidate` (`:948-966`): per feature ONE
///    `instance = BestScore.GetInstance(Rand)` from the MAIN RNG, then strict
///    `gain > bestGain` first-wins. `gain = instance - scoreBeforeSplit`; since
///    `scoreBeforeSplit` is the same constant for every candidate at a level and
///    there are no feature weights here, the argmax of `gain` equals the argmax
///    of `instance` — so the strict `instance > best` first-wins is exact.
///
/// When `perturb` is `None`, no RNG is touched and the search is the plain
/// strict-`>` L2 argmax (the first-slice / `random_strength == 0` path).
///
/// # Errors
/// - [`CbError::DepthExceeded`] if `depth > MAX_DEPTH` (before allocation).
/// - [`CbError::Degenerate`] if a level has no candidate split at all.
pub fn greedy_tensor_search_oblivious_perturbed(
    matrix: &FeatureMatrix,
    der1: &[f64],
    weight: &[f64],
    scaled_l2: f64,
    depth: usize,
    n_objects: usize,
    mut perturb: Option<Perturbation<'_>>,
    score_function: EScoreFunction,
    penalties: Option<&FeaturePenalties<'_>>,
) -> CbResult<GrownTree> {
    check_depth(depth)?;

    let mut chosen: Vec<AnySplit> = Vec::with_capacity(depth);

    // The reusable across-level grow state (the `TLearnContext` analogue): builds
    // the quantized bin matrix once and holds the current level's per-feature
    // histograms. BOTH the plain and perturbed paths now build each level (incl.
    // level 0) INSIDE their own fused parallel-over-features pass, so `new` skips the
    // up-front level-0 build entirely (D-01/D-02).
    let mut scratch = GrowScratch::new(matrix, der1, n_objects);

    for level in 0..depth {
        // Per-level RSM-candidate-selection draws (`SelectFeaturesForScoring`),
        // ONE `Rand.GenRandReal1()` per LISTED float feature (including
        // border-less/unused-but-quantized ones), drawn UNCONDITIONALLY
        // regardless of the (unimplemented, always-select) `Rsm` value —
        // discarded here since this project's fixtures never subsample
        // features. VERIFIED against a real instrumented upstream 1.2.10
        // build (2026-07-30): exactly `n_features` draws precede EVERY
        // level's `CalcScores` fence, including level 0 (see
        // `.planning/plans/bayesian-rng-draw-accounting/
        // instrumented-ground-truth/GROUND_TRUTH.md`). Only consumed when
        // `perturb` is `Some` — `None` means `draws_active == false`
        // (bootstrap_type=No, random_strength=0), the byte-identical
        // zero-draw first-slice path this must not touch.
        //
        // The draws are no longer DISCARDED: each one decides whether its feature
        // is a candidate at this level (`draw <= rsm`), which is the whole of
        // `rsm` / `colsample_bylevel`. At the default `rsm == 1.0` every draw
        // passes (`gen_rand_real1()` is in `[0, 1]`), so the mask is all-true and
        // the search below is byte-identical to the pre-rsm path.
        let selected: Option<Vec<bool>> = perturb.as_mut().map(|p| {
            let rsm = p.rsm;
            (0..matrix.n_features())
                .map(|_| p.rng.gen_rand_real1() <= rsm)
                .collect()
        });
        // PLAIN path (perturb = None): `select_level_plain` FUSES the per-feature
        // build/derive + score in ONE rayon parallel-over-features pass (D-01) and
        // RETURNS this level's per-feature histograms, which become the parent the
        // next level derives from; the follow-up transition is the CHEAP leaf-only
        // `advance_leaf_only` (no histogram build on the hot path).
        //
        // PERTURBED path (perturb = Some): `select_level_perturbed` now ALSO FUSES the
        // per-feature build/derive + score into ONE rayon parallel-over-features pass
        // (D-02) — the accumulation moves into the parallel region WITHOUT perturbing
        // the Pitfall-3 draw contract (the RNG-bearing SetBestScore pass stays serial
        // and feature-ascending, consuming the pre-computed raw scores) — and RETURNS
        // this level's per-feature histograms; the follow-up transition is the SAME
        // cheap leaf-only `advance_leaf_only` the plain path uses.
        let best = match perturb.as_mut() {
            None => {
                let (split, hists, cat_hists) = select_level_plain(
                    matrix,
                    &scratch,
                    der1,
                    weight,
                    scaled_l2,
                    score_function,
                    penalties,
                )?;
                scratch.feature_hists = hists;
                scratch.cat_hists = cat_hists;
                if level + 1 < depth {
                    scratch.advance_leaf_only(matrix, &split, n_objects);
                }
                split
            }
            Some(p) => {
                let mask = selected.as_deref().unwrap_or(&[]);
                let (split, hists, cat_hists) = select_level_perturbed(
                    matrix,
                    &scratch,
                    der1,
                    weight,
                    scaled_l2,
                    p,
                    score_function,
                    penalties,
                    mask,
                )?;
                scratch.feature_hists = hists;
                scratch.cat_hists = cat_hists;
                // `rsm < 1.0` can leave a level with NO candidate at all (every
                // feature filtered out, or every selected feature border-less).
                // Upstream does NOT skip such a level and carry on: `bestScore ==
                // MINIMAL_SCORE` `break`s out of the depth loop entirely
                // (`greedy_tensor_search.cpp:1209`), so the tree ENDS here with
                // the splits chosen so far — a depth-`d` request can legitimately
                // yield a tree of 0..d splits (verified against catboost 1.2.10:
                // at `rsm = 0.01` every tree comes back with `n_splits == 0`, a
                // single-leaf tree). Breaking also stops the remaining levels'
                // rsm draws, which is what keeps the RNG stream aligned.
                let Some(split) = split else { break };
                if level + 1 < depth {
                    scratch.advance_leaf_only(matrix, &split, n_objects);
                }
                split
            }
        };
        chosen.push(best);
    }

    let leaf_of = assign_leaves_any(matrix, &chosen, n_objects);

    // SPEC-OH-07: split the level-ordered `AnySplit` list back into the
    // kind-specific vectors the persist step consumes, keeping `level_kinds` as
    // the ONLY record of the true per-level order (the same shape the CTR
    // split-back at `greedy_tensor_search_oblivious_with_ctr` uses). A float-only
    // tree yields `one_hot_splits` empty and `level_kinds` all-`Float`.
    let mut splits: Vec<Split> = Vec::with_capacity(chosen.len());
    let mut one_hot_splits: Vec<OneHotSplit> = Vec::new();
    let mut level_kinds: Vec<LevelKind> = Vec::with_capacity(chosen.len());
    for any in &chosen {
        match any {
            AnySplit::Float(sp) => {
                level_kinds.push(LevelKind::Float(splits.len()));
                splits.push(*sp);
            }
            AnySplit::OneHot(oh) => {
                level_kinds.push(LevelKind::OneHot(one_hot_splits.len()));
                one_hot_splits.push(*oh);
            }
        }
    }
    // A float-only tree keeps `level_kinds` EMPTY, byte-identical to the
    // pre-one-hot `GrownTree` (SPEC-OH-31): the persist step treats an empty
    // `level_kinds` as "all float, in `splits` order".
    if one_hot_splits.is_empty() {
        level_kinds.clear();
    }

    Ok(GrownTree {
        splits,
        one_hot_splits,
        leaf_of,
        ctr_splits: Vec::new(),
        level_kinds,
        step_nodes: Vec::new(),
        node_id_to_leaf_id: Vec::new(),
        region_directions: Vec::new(),
        region_one_hot: Vec::new(),
    })
}

/// The reusable across-level grow state (the `TLearnContext` analogue, CONTEXT
/// §Parallelism / PERF-04). It replaces the per-candidate `assign_leaves`
/// + `reduce_leaf_stats` full-dataset rescan with a per-LEVEL, PER-FEATURE
/// histogram:
///
/// - `bins`: the quantized per-feature bin matrix, built ONCE at construction
///   (feature-major `bins[feature * n_objects + obj]`, via [`bin_of`]).
/// - `leaf_of`: the current-partition leaf index per object, maintained
///   INCREMENTALLY (once per chosen split, forward-bit) instead of reassigned per
///   candidate.
/// - `feature_hists`: the current level's per-FEATURE single-feature
///   `Option<`[`BucketHistogram`]`>` (`feature_hists[f]` has `n_features == 1`,
///   `n_leaves == 1 << level` when `Some`). A `None` slot means feature `f` has NO
///   candidate borders (`matrix.feature_borders[f].is_empty()`, a STATIC per-feature
///   property that does not change across levels) — such a feature is never scored
///   at any level, so its build/derive is skipped entirely (WR-04, PERF-04); the
///   `Option` preserves positional alignment with `parents.get(feature)` at the next
///   level without paying an `O(n)` build/derive for a histogram that is never read.
///   Splitting the old whole-partition histogram into one
///   histogram per INDEPENDENT feature is byte-for-byte identical (the bins are
///   feature-major, so each cell belongs to exactly one feature, D-03) and lets the
///   per-level accumulate + score run INSIDE the rayon parallel-over-features region
///   (PERF-04 / Spike 006 fused feature-parallel histogram), collapsing the serial
///   fraction Spike 005 root-caused. Each feature's borders are scored by an
///   `O(n_bins)` FUSED prefix scan + score over its own histogram
///   ([`scan_and_score_borders_into`]).
///
/// The per-feature histograms are derived across levels with the SUBTRACTION TRICK
/// ([`derive_feature_level_hist`]): the smaller sibling's per-feature stats are
/// built directly and the larger derived by `parent − sibling`, per feature —
/// parallelization is orthogonal to the sub-trick and both compose (D-06). The
/// derivation is byte-identical to the previous whole-partition
/// `relocate_sub`/`add_relocated` decomposition (each cell belongs to one feature).
struct GrowScratch {
    /// Feature-major quantized bins: `bins[feature * n_objects + obj]`.
    bins: Vec<u32>,
    /// Current-partition leaf index per object (`0..1 << level`), incremental.
    leaf_of: Vec<usize>,
    /// The current level's per-FEATURE single-feature histogram
    /// (`feature_hists[f]`: `n_features == 1`, `n_leaves == 1 << level`), or `None`
    /// for a feature with no candidate borders (WR-04: never scored, so never
    /// built/derived). Retained as the parent store the next level derives from via
    /// the subtraction trick.
    feature_hists: Vec<Option<BucketHistogram>>,
    /// Global bins per feature (`max(n_borders) + 1`).
    n_bins: usize,
    /// CAT-major one-hot bin matrix: `cat_bins[c * n_objects + obj]` (SPEC-OH-06).
    /// EMPTY when the matrix has no categorical columns, so the float-only path
    /// allocates nothing and the added `0..n_cat_features()` passes below are
    /// empty ranges (SPEC-OH-31 byte-identity by construction).
    cat_bins: Vec<u32>,
    /// Global bin width for the cat histograms (`max cardinality`, `1` when there
    /// are no cat columns) — the categorical analogue of `n_bins`.
    cat_n_bins: usize,
    /// The current level's per-CAT-FEATURE single-feature histogram, retained as
    /// the parent the next level derives from via the SAME subtraction trick the
    /// float histograms use ([`derive_feature_level_hist`]). `None` for a cat
    /// feature with no candidate bins (never scored, so never built).
    cat_hists: Vec<Option<BucketHistogram>>,
    /// Approx dimension (`der1.len() / n_objects`, `1` for scalar/binary losses).
    approx_dim: usize,
    /// Current level (`n_leaves == 1 << level`).
    level: usize,
}

impl GrowScratch {
    /// Build the bin matrix. BOTH grow paths (plain AND perturbed) now build their
    /// level-0 per-feature histograms INSIDE their own fused parallel-over-features
    /// pass ([`select_level_plain`] / [`select_level_perturbed`], D-01/D-02), so `new`
    /// no longer materializes the redundant up-front level-0 build — the exact serial
    /// O(n·nf) fraction this phase removes — and leaves `feature_hists` empty.
    fn new(matrix: &FeatureMatrix, der1: &[f64], n_objects: usize) -> Self {
        let n_features = matrix.n_features();
        // Global bin width = max(n_borders)+1 over features; a feature with fewer
        // borders simply leaves the upper bins empty (the scan walks only its own
        // borders, so the extra width is inert — Pitfall 4 boundary via `bin_of`).
        let n_bins = (0..n_features)
            .map(|f| matrix.feature_borders.get(f).map_or(0, Vec::len) + 1)
            .max()
            .unwrap_or(1);
        let mut bins = vec![0u32; n_features.saturating_mul(n_objects)];
        // PERF-03: bin each feature's column in parallel. The feature-major layout
        // gives each feature a DISJOINT `n_objects`-wide chunk, so `par_chunks_mut`
        // writes independent slices with no shared reduction — byte-identical to the
        // sequential loop regardless of thread scheduling (Pitfall 5).
        if n_objects > 0 {
            bins.par_chunks_mut(n_objects)
                .enumerate()
                .for_each(|(f, chunk)| {
                    let borders = matrix.feature_borders.get(f).map_or(&[][..], Vec::as_slice);
                    let col = matrix.feature_values.get(f).map_or(&[][..], Vec::as_slice);
                    for obj in 0..n_objects {
                        let v = col.get(obj).copied().unwrap_or(0.0);
                        if let Some(slot) = chunk.get_mut(obj) {
                            *slot = bin_of(borders, v) as u32;
                        }
                    }
                });
        }
        let approx_dim = if n_objects == 0 {
            1
        } else {
            (der1.len() / n_objects).max(1)
        };
        let leaf_of = vec![0usize; n_objects];
        // BOTH fused paths build their level-0 per-feature histograms inside their own
        // parallel pass, so `new` leaves `feature_hists` empty (no redundant up-front
        // O(n·nf) build).
        let feature_hists: Vec<Option<BucketHistogram>> = Vec::new();

        // SPEC-OH-06: the CAT-major one-hot bin matrix, laid out exactly like
        // `bins` so `feature_col` addresses it the same way. Already-quantized —
        // `matrix.cat_bins[c]` IS the first-seen `PerfectHash` bin column, so
        // there is no `bin_of` step. Both this and `cat_n_bins` degenerate to
        // empty / `1` on the float-only path.
        let n_cat = matrix.n_cat_features();
        let cat_n_bins = (0..n_cat)
            .map(|c| {
                matrix.cat_bins.get(c).map_or(0, |col| {
                    col.iter().copied().max().map_or(0, |m| m as usize + 1)
                })
            })
            .max()
            .unwrap_or(0)
            .max(1);
        let mut cat_bins = vec![0u32; n_cat.saturating_mul(n_objects)];
        if n_objects > 0 && n_cat > 0 {
            cat_bins
                .par_chunks_mut(n_objects)
                .enumerate()
                .for_each(|(c, chunk)| {
                    let col = matrix.cat_bins.get(c).map_or(&[][..], Vec::as_slice);
                    for obj in 0..n_objects {
                        if let Some(slot) = chunk.get_mut(obj) {
                            *slot = col.get(obj).copied().unwrap_or(0);
                        }
                    }
                });
        }

        Self {
            bins,
            leaf_of,
            feature_hists,
            n_bins,
            cat_bins,
            cat_n_bins,
            cat_hists: Vec::new(),
            approx_dim,
            level: 0,
        }
    }

    /// The CHEAP per-level transition after `split` is chosen: advance `leaf_of`
    /// incrementally (forward-bit — the new split occupies the highest bit, so
    /// `leaf' = leaf + (passes ? 1<<L : 0)`, byte-identical to
    /// `assign_leaves(chosen ++ split)`) and bump `level`. This does NOT touch the
    /// per-feature histograms: the FUSED plain path ([`select_level_plain`]) derives
    /// each feature's next-level histogram INSIDE its own rayon task (D-01/D-06), so
    /// the whole-partition build is gone from the per-level hot path.
    fn advance_leaf_only(&mut self, matrix: &FeatureMatrix, split: &AnySplit, n_objects: usize) {
        let n_parent = 1usize << self.level;
        let parent = &self.leaf_of;
        let next_leaf_of: Vec<usize> = (0..n_objects)
            .map(|o| {
                let base = parent.get(o).copied().unwrap_or(0);
                base + if matrix.passes_any(split, o) {
                    n_parent
                } else {
                    0
                }
            })
            .collect();
        self.leaf_of = next_leaf_of;
        self.level += 1;
    }
}

/// This feature's contiguous, feature-major bin column
/// `bins[feature * n_objects .. (feature + 1) * n_objects]`, or an empty slice if
/// the index arithmetic falls out of range (defensive — no raw indexing, T-21-01).
///
/// IN-02: on `checked_mul`/`checked_add` overflow this returns the SAME `&[]` a
/// genuinely zero-length column would, so the downstream `build_bucket_histogram`
/// silently produces an all-zero histogram rather than surfacing the index-
/// arithmetic fault. Given `MAX_DEPTH` bounds `n_leaves` and realistic
/// `n_features * n_objects` products, this overflow is unreachable in practice — the
/// `debug_assert!`s below are defensive-only: a no-op in release (same `&[]`
/// fallback, unchanged production numerics) and a loud signal in debug/test builds
/// should a future contract change (e.g. larger index types) ever reach this path.
fn feature_col(bins: &[u32], feature: usize, n_objects: usize) -> &[u32] {
    let start = match feature.checked_mul(n_objects) {
        Some(s) => s,
        None => {
            debug_assert!(
                false,
                "feature_col: feature ({feature}) * n_objects ({n_objects}) overflowed \
                 usize — this is an index-arithmetic fault, not a legitimately empty column"
            );
            return &[];
        }
    };
    let end = match start.checked_add(n_objects) {
        Some(e) => e,
        None => {
            debug_assert!(
                false,
                "feature_col: start ({start}) + n_objects ({n_objects}) overflowed usize \
                 — this is an index-arithmetic fault, not a legitimately empty column"
            );
            return &[];
        }
    };
    bins.get(start..end).unwrap_or(&[])
}

/// Derive ONE feature's level-`level` single-feature histogram from its retained
/// level-`(level-1)` parent via the SUBTRACTION TRICK (upstream `FixUpStats`,
/// `scoring.cpp:315`), reusing the buffer-free single-feature primitives.
///
/// `leaf_of` is the CURRENT (level-`level`) partition; because it is built
/// forward-bit as `parent_leaf + passes * n_parent` with the newest split in the
/// highest bit, the parent partition (`leaf_of & (n_parent - 1)`) and the split
/// outcome (`leaf_of & n_parent`) are reconstructed from it — no separate `passes`
/// state is threaded. The smaller GLOBAL sibling (`n_true <= n_false`) is built
/// directly in its low slots; the larger is derived `parent − smaller` via
/// [`BucketHistogram::relocate_sub`]; the two are reunited in their canonical
/// forward-bit slots (false child `p`, true child `p + n_parent`) via
/// [`BucketHistogram::add_relocated`]. This is bit-for-bit the previous
/// whole-partition derivation restricted to this feature's cells (each cell belongs
/// to exactly one feature, D-03/D-06). On a parent-shape drift the feature's level
/// histogram is freshly rebuilt from `leaf_of` (still `O(n)`/level, T-21-05).
#[allow(clippy::too_many_arguments)]
fn derive_feature_level_hist(
    parent_hist: Option<&BucketHistogram>,
    col: &[u32],
    der1: &[f64],
    weight: &[f64],
    leaf_of: &[usize],
    level: usize,
    n_bins: usize,
    dim: usize,
) -> BucketHistogram {
    let n_objects = leaf_of.len();
    // `level >= 1` here (level 0 fresh-builds, never derives). n_parent = 2^(level-1).
    let n_parent = 1usize << level.saturating_sub(1);
    let n_next = 1usize << level;
    // Objects whose leaf index is >= n_leaves are ignored by the builder — the
    // sentinel places an object OUT of the histogram (used to build one sibling).
    let sentinel = usize::MAX;
    let parent_leaf = |o: usize| leaf_of.get(o).copied().unwrap_or(0) & (n_parent - 1);
    let pass = |o: usize| (leaf_of.get(o).copied().unwrap_or(0) & n_parent) != 0;
    let n_true = (0..n_objects).filter(|&o| pass(o)).count();
    let n_false = n_objects.saturating_sub(n_true);
    let build = |assign: &[usize], nl: usize| {
        build_bucket_histogram(col, der1, weight, assign, nl, 1, n_bins, dim)
    };

    let shape_ok = parent_hist.is_some_and(|h| h.n_leaves() == n_parent);
    let parent = match parent_hist {
        Some(h) if shape_ok => h,
        _ => {
            // Defensive: parent shape drifted from the tracked partition — fall back
            // to a fresh full rebuild directly from the level-(L+1) partition
            // (`leaf_of` already encodes each object's next-level leaf).
            return build(leaf_of, n_next);
        }
    };

    if n_true <= n_false {
        // TRUE is the smaller sibling → build ONLY it in its low slots (parent leaf),
        // then derive FALSE (larger) = parent − true and reunite with TRUE relocated
        // into the high slots. Bit-for-bit the whole-partition path restricted to this
        // feature (WR-04, PERF-04).
        let true_low_assign: Vec<usize> = (0..n_objects)
            .map(|o| if pass(o) { parent_leaf(o) } else { sentinel })
            .collect();
        let h_true_low = build(&true_low_assign, n_next);
        let h_false_low = parent.relocate_sub(n_next, 0, &h_true_low);
        h_false_low.add_relocated(&h_true_low, n_parent)
    } else {
        // FALSE is the smaller sibling → symmetric derivation.
        let false_low_assign: Vec<usize> = (0..n_objects)
            .map(|o| if pass(o) { sentinel } else { parent_leaf(o) })
            .collect();
        let h_false_low = build(&false_low_assign, n_next);
        let h_true_low = parent.relocate_sub(n_next, 0, &h_false_low);
        h_false_low.add_relocated(&h_true_low, n_parent)
    }
}

/// One level of the UNPERTURBED search: FUSE the per-feature histogram
/// accumulate/derive + `O(n_bins)` prefix-scan score into ONE rayon
/// parallel-over-features pass (D-01, PERF-04 / Spike 006), enumerate candidates in
/// upstream order (FLOAT features, feature ascending × border ascending;
/// `AddFloatFeatures`), and pick the strict first-wins best. No RNG draws (the
/// first-slice / D-04 path). Returns the chosen [`Split`] AND this level's
/// per-feature histograms (the parent the next level derives from).
///
/// Each feature's `into_par_iter` task BOTH builds/derives its feature's level
/// histogram AND scores it, reusing a per-rayon-task [`ScanScoreScratch`] via
/// `map_init` (D-07 — allocated ONCE per task, reused across every feature that task
/// handles, avoiding the >8-thread allocator-contention dip Spike 006 measured). The
/// separate serial whole-partition build is GONE from the per-level hot path (D-01).
///
/// - Level 0 builds this feature's fresh single-feature histogram from its
///   contiguous feature-major bin column (byte-identical to the whole-partition
///   build's feature-`f` cells, D-03).
/// - Level > 0 derives it from the retained parent via the per-feature SUBTRACTION
///   TRICK ([`derive_feature_level_hist`], D-06).
///
/// The candidate enumeration ORDER (feature-ordered `collect` + flatten), the
/// FEAT-04 penalty insertion point, and the strict `>` first-wins tie-break are
/// byte-for-byte unchanged (D-08) — so single- vs multi-thread runs stay
/// byte-identical.
#[allow(clippy::type_complexity)]
fn select_level_plain(
    matrix: &FeatureMatrix,
    scratch: &GrowScratch,
    der1: &[f64],
    weight: &[f64],
    scaled_l2: f64,
    score_function: EScoreFunction,
    penalties: Option<&FeaturePenalties<'_>>,
) -> CbResult<(
    AnySplit,
    Vec<Option<BucketHistogram>>,
    Vec<Option<BucketHistogram>>,
)> {
    // FEAT-04 penalties are applied ONLY when an active (non-no-op) context is
    // supplied; otherwise the candidate scores stay byte-identical to the pre-6.6
    // path (D-6.6-05 — gate on the param being non-empty).
    let active_penalties = penalties.filter(|p| !p.is_noop());
    let dim = scratch.approx_dim;
    let level = scratch.level;
    let n_bins = scratch.n_bins;
    let n_objects = scratch.leaf_of.len();
    let bins = &scratch.bins;
    let leaf_of = &scratch.leaf_of;
    let parents = &scratch.feature_hists;
    // PERF-04: FUSE per-feature accumulate/derive + score in parallel over
    // INDEPENDENT features. Each feature builds (level 0) or derives (level > 0) its
    // OWN single-feature histogram INSIDE its task and immediately scores it via the
    // `O(n_bins)` prefix scan; `collect` into a feature-ordered `Vec` then flatten
    // reproduces the EXACT sequential enumeration order (feature ascending × border
    // ascending), so the downstream strict `>` first-wins `select_best_candidate` is
    // byte-for-byte deterministic single- vs multi-threaded (D-08). The per-bin fold
    // inside the scan stays the sequential `sum_f64` — no cross-feature float
    // reduction.
    let per_feature: Vec<(Vec<Candidate>, Option<BucketHistogram>)> = (0..matrix.n_features())
        .into_par_iter()
        .map_init(ScanScoreScratch::new, |scan, feature| {
            let borders = matrix
                .feature_borders
                .get(feature)
                .map_or(&[][..], Vec::as_slice);
            if borders.is_empty() {
                // WR-04: a border-less feature is NEVER scored at any level (borders
                // are a static per-feature property) — skip the O(n) build/derive
                // entirely rather than building a histogram that is never read.
                return (Vec::new(), None);
            }
            let col = feature_col(bins, feature, n_objects);
            // Build (level 0) / derive (level > 0) this feature's current-level
            // single-feature histogram — the accumulation now lives INSIDE the
            // parallel region (D-01).
            let feature_hist = if level == 0 {
                build_bucket_histogram(col, der1, weight, leaf_of, 1, 1, n_bins, dim)
            } else {
                derive_feature_level_hist(
                    parents.get(feature).and_then(Option::as_ref),
                    col,
                    der1,
                    weight,
                    leaf_of,
                    level,
                    n_bins,
                    dim,
                )
            };
            // FUSED single-pass O(n_bins) scan + score over this feature's own
            // single-feature histogram (feature index 0), reusing the per-task
            // `scan` scratch across every feature this task handles (D-07). The
            // per-border score is byte-for-byte the prior whole-partition
            // `scan_and_score_borders` for this feature (each cell belongs to one
            // feature, D-03; dim=1 byte-identical to the scalar split, D-04).
            let raw_scores = scan_and_score_borders_into(
                scan,
                &feature_hist,
                0,
                borders.len(),
                dim,
                score_function,
                scaled_l2,
            );
            let mut local = Vec::with_capacity(borders.len());
            for (bi, &border) in borders.iter().enumerate() {
                let raw = raw_scores.get(bi).copied().unwrap_or(MINIMAL_SCORE);
                // FEAT-04: multiplicative feature_weight + subtractive first-use /
                // per-object penalties (the two upstream insertion points). The no-op
                // context leaves `raw` untouched.
                let score = match active_penalties {
                    Some(p) => p.penalize(feature, raw),
                    None => raw,
                };
                local.push(Candidate {
                    feature,
                    border,
                    score,
                });
            }
            (local, Some(feature_hist))
        })
        .collect();
    // Split the feature-ordered results: flatten candidates (feature ascending ×
    // border ascending, D-08) and retain this level's per-feature histograms as the
    // next level's parent store.
    let mut hists = Vec::with_capacity(per_feature.len());
    let mut candidates: Vec<LevelCandidate> = Vec::new();
    for (local, feature_hist) in per_feature {
        candidates.extend(local.into_iter().map(LevelCandidate::Float));
        hists.push(feature_hist);
    }

    // SPEC-OH-06: the SECOND fused pass, over the one-hot categorical columns
    // (`AddOneHotFeatures`, enumerated AFTER every float candidate). Same
    // machinery — build at level 0 / derive via the subtraction trick above,
    // score through the SAME `multi_dim_split_score` fold — with the equality
    // partition (`left = bin_sums[value]`, `right = total - left`) instead of the
    // prefix cut. On the float-only path `n_cat_features() == 0`, so this range
    // is EMPTY: no allocation, no candidate, and the flat vector below is
    // bit-identical to the pre-one-hot one (SPEC-OH-31 by construction).
    let cat_hists_out = append_one_hot_candidates(
        matrix,
        scratch,
        der1,
        weight,
        scaled_l2,
        score_function,
        &mut candidates,
    );

    // ONE argmax over the ONE flat vector, in the fixed float-then-one-hot order
    // (MAJOR-6: never a second hand-rolled scan).
    let best = select_best(&candidates).ok_or_else(|| {
        CbError::Degenerate(
            "no candidate split available (no float border and no one-hot categorical)".to_owned(),
        )
    })?;
    Ok((best.to_split(), hists, cat_hists_out))
}

/// The shared one-hot half of the fused level search (SPEC-OH-06): score every
/// categorical column's candidate EQUALITY splits and APPEND them to
/// `candidates`, returning this level's per-cat-feature histograms (the parent
/// the next level derives from).
///
/// Factored out so [`select_level_plain`] and [`select_level_perturbed`] share
/// ONE enumeration — the float-then-one-hot order, the one-candidate-per-DISTINCT
/// bin rule (`distinct_bins_ascending`, matching the frozen
/// [`select_level_one_hot`] reference exactly), and the histogram
/// build/derive — so the two paths can never drift apart.
///
/// Draws NO RNG (like the float fused pass), so it is safe to call from the
/// perturbed path without perturbing its draw contract.
#[allow(clippy::too_many_arguments)]
fn append_one_hot_candidates(
    matrix: &FeatureMatrix,
    scratch: &GrowScratch,
    der1: &[f64],
    weight: &[f64],
    scaled_l2: f64,
    score_function: EScoreFunction,
    candidates: &mut Vec<LevelCandidate>,
) -> Vec<Option<BucketHistogram>> {
    let n_cat = matrix.n_cat_features();
    if n_cat == 0 {
        return Vec::new();
    }
    let dim = scratch.approx_dim;
    let level = scratch.level;
    let cat_n_bins = scratch.cat_n_bins;
    let n_objects = scratch.leaf_of.len();
    let cat_bins = &scratch.cat_bins;
    let leaf_of = &scratch.leaf_of;
    let cat_parents = &scratch.cat_hists;

    let per_cat: Vec<(Vec<LevelCandidate>, Option<BucketHistogram>)> = (0..n_cat)
        .into_par_iter()
        .map_init(ScanScoreScratch::new, |scan, feature| {
            let col = feature_col(cat_bins, feature, n_objects);
            // One candidate per DISTINCT learn-set bin, ASCENDING — the frozen
            // reference's rule verbatim. An absent / constant column yields at
            // most one candidate, which can never improve on the parent.
            let values = distinct_bins_ascending(col);
            if values.is_empty() {
                return (Vec::new(), None);
            }
            let cat_hist = if level == 0 {
                build_bucket_histogram(col, der1, weight, leaf_of, 1, 1, cat_n_bins, dim)
            } else {
                derive_feature_level_hist(
                    cat_parents.get(feature).and_then(Option::as_ref),
                    col,
                    der1,
                    weight,
                    leaf_of,
                    level,
                    cat_n_bins,
                    dim,
                )
            };
            let raw_scores = scan_and_score_one_hot_bins_into(
                scan,
                &cat_hist,
                0,
                &values,
                dim,
                score_function,
                scaled_l2,
            );
            let mut local = Vec::with_capacity(values.len());
            for (vi, &value) in values.iter().enumerate() {
                // NOTE: the FEAT-04 penalties are indexed by FLOAT feature and are
                // deliberately NOT applied to a categorical candidate — upstream's
                // per-feature weight / first-use vectors address the float feature
                // space, and mapping a cat column into it would penalize an
                // unrelated float feature.
                let score = raw_scores.get(vi).copied().unwrap_or(MINIMAL_SCORE);
                local.push(LevelCandidate::OneHot {
                    feature,
                    value,
                    score,
                });
            }
            (local, Some(cat_hist))
        })
        .collect();

    let mut cat_hists_out = Vec::with_capacity(per_cat.len());
    for (local, cat_hist) in per_cat {
        candidates.extend(local);
        cat_hists_out.push(cat_hist);
    }
    cat_hists_out
}

/// One level of the PERTURBED search reproducing the upstream two-pass draw order
/// (`SetBestScore` then `SelectBestCandidate`, Pitfall 3). See
/// [`greedy_tensor_search_oblivious_perturbed`] for the draw contract.
///
/// D-02: the per-feature accumulation is now FUSED with the score into ONE rayon
/// parallel-over-features pass (same build/derive + `scan_and_score_borders_into`
/// path the plain search uses, [`select_level_plain`]) — moving the O(n·nf)
/// accumulation INTO the parallel region — WITHOUT perturbing the Pitfall-3 draw
/// contract: that fused pass draws NO RNG; the raw border scores it produces are the
/// unchanged SOURCE for the serial, feature-ascending SetBestScore pass below. The
/// per-level `gen_rand`, the per-feature `from_seed(rand_seed + task_idx).advance(10)`
/// reseed, the one `std_normal` per border, the per-feature `feature_best`
/// bookkeeping, and the per-feature main-RNG `GetInstance` are byte-for-byte the same
/// draw sequence and count (Pitfall 3). Returns the chosen [`Split`] AND this level's
/// per-feature histograms (the parent the next level derives from), exactly like the
/// plain path.
#[allow(clippy::type_complexity)]
fn select_level_perturbed(
    matrix: &FeatureMatrix,
    scratch: &GrowScratch,
    der1: &[f64],
    weight: &[f64],
    scaled_l2: f64,
    perturb: &mut Perturbation<'_>,
    score_function: EScoreFunction,
    penalties: Option<&FeaturePenalties<'_>>,
    selected: &[bool],
) -> CbResult<(
    Option<AnySplit>,
    Vec<Option<BucketHistogram>>,
    Vec<Option<BucketHistogram>>,
)> {
    // SPEC-OH-27 (T01b, branch b): one-hot columns are UNREACHABLE here. The
    // upstream per-level RNG draw accounting for one-hot candidates under
    // `CompressCandidates` is NOT ESTABLISHED, so `train_inner` typed-rejects
    // one-hot x (bootstrap != No OR random_strength != 0) before any tree is
    // grown — and `perturb.is_some()` is exactly that condition. Adding one-hot
    // candidates to the passes below would silently change the draw count per
    // level and desynchronise every subsequent tree's bootstrap sample, so this
    // path deliberately enumerates FLOATS ONLY and asserts the precondition
    // rather than assuming it.
    if matrix.n_cat_features() != 0 {
        return Err(CbError::Unsupported(format!(
            "one-hot categorical candidates ({}) reached the PERTURBED level search; the \
             upstream per-level RNG draw accounting for one-hot candidates has not been \
             established, so this combination must be rejected in train_inner before growing \
             (see .planning/plans/one-hot-categorical-training/instrumented-ground-truth/ONE_HOT_GROUND_TRUTH.md)",
            matrix.n_cat_features()
        )));
    }
    let std_dev = perturb.score_st_dev;
    // `random_score_type` — bound alongside the std-dev because both come from
    // the same per-tree perturbation state and both feed every candidate draw.
    let score_type = perturb.score_type;
    // FEAT-04 penalties apply at the per-feature SelectBestCandidate stage (pass 3
    // below) — the multiplicative feature weight scales the gain and the
    // subtractive first-use / per-object penalties act on the per-feature best
    // score (`PenalizeBestSplits`). A no-op (or absent) context leaves the score
    // untouched, so the unpenalized perturbed path is byte-identical (D-6.6-05).
    let active_penalties = penalties.filter(|p| !p.is_noop());
    let dim = scratch.approx_dim;
    let level = scratch.level;
    let n_bins = scratch.n_bins;
    let n_objects = scratch.leaf_of.len();
    let bins = &scratch.bins;
    let leaf_of = &scratch.leaf_of;
    let parents = &scratch.feature_hists;

    // (0) D-02 FUSED per-feature accumulate + score, PARALLEL over INDEPENDENT
    //     features and drawing NO RNG. Each feature builds (level 0) or derives
    //     (level > 0, SUBTRACTION TRICK) its OWN single-feature histogram INSIDE its
    //     `map_init` task, reusing a per-rayon-task [`ScanScoreScratch`] (D-07), and
    //     scores its borders via the `O(n_bins)` prefix scan — byte-for-byte the same
    //     RAW scores the previous whole-partition `scan_and_score_borders` produced
    //     (each cell belongs to one feature, D-03; dim=1 byte-identical, D-04). The
    //     accumulation now lives in the parallel region (Amdahl fix, Spike 006); the
    //     retained per-feature histograms become the next level's parent. NONE of the
    //     Pitfall-3 draws happen here — they stay in the serial feature-ascending
    //     passes (1)-(3), so the draw order/count is provably preserved.
    let per_feature: Vec<(Vec<f64>, Option<BucketHistogram>)> = (0..matrix.n_features())
        .into_par_iter()
        .map_init(ScanScoreScratch::new, |scan, feature| {
            let borders = matrix
                .feature_borders
                .get(feature)
                .map_or(&[][..], Vec::as_slice);
            if borders.is_empty() {
                // WR-04: a border-less feature is NEVER scored at any level (borders
                // are a static per-feature property) — skip the O(n) build/derive
                // entirely rather than building a histogram that is never read.
                return (Vec::new(), None);
            }
            let col = feature_col(bins, feature, n_objects);
            let feature_hist = if level == 0 {
                build_bucket_histogram(col, der1, weight, leaf_of, 1, 1, n_bins, dim)
            } else {
                derive_feature_level_hist(
                    parents.get(feature).and_then(Option::as_ref),
                    col,
                    der1,
                    weight,
                    leaf_of,
                    level,
                    n_bins,
                    dim,
                )
            };
            let raw_scores = scan_and_score_borders_into(
                scan,
                &feature_hist,
                0,
                borders.len(),
                dim,
                score_function,
                scaled_l2,
            );
            (raw_scores.to_vec(), Some(feature_hist))
        })
        .collect();
    // Split the feature-ordered results: the per-feature RAW border scores (the
    // unchanged SOURCE the RNG pass consumes) and the retained per-feature histograms.
    let mut hists = Vec::with_capacity(per_feature.len());
    let mut raw_per_feature: Vec<Vec<f64>> = Vec::with_capacity(per_feature.len());
    for (raw, feature_hist) in per_feature {
        raw_per_feature.push(raw);
        hists.push(feature_hist);
    }

    // (1) randSeed = Rand.GenRand() — one main-RNG draw per level (CalcScores).
    let rand_seed = perturb.rng.gen_rand();

    // (2) SetBestScore: per candidate FEATURE (taskIdx ascending) reseed a fresh
    //     RNG and pick the strict-best border WITHIN the feature by perturbed
    //     instance. The chosen border's RAW score is that feature's BestScore.Val.
    //     A feature with no border is not a candidate (taskIdx skips it), matching
    //     upstream where empty candidate lists produce no task.
    let mut feature_best: Vec<CandidateSlot> = Vec::with_capacity(matrix.n_features());
    let mut task_idx: u64 = 0;
    for feature in 0..matrix.n_features() {
        // `rsm`: a feature the per-level draw did not select is NOT in `candList`
        // at all, so it contributes no `SetBestScore` task (no `taskIdx`, no
        // reseed) AND no `SelectBestCandidate` draw below — which is exactly what
        // distinguishes it from the border-less case. `selected` is all-true at
        // `rsm == 1.0`, making this branch unreachable and the pass
        // byte-identical.
        if !selected.get(feature).copied().unwrap_or(true) {
            feature_best.push(CandidateSlot::NotSelected);
            continue;
        }
        let borders = matrix
            .feature_borders
            .get(feature)
            .map_or(&[][..], Vec::as_slice);
        if borders.is_empty() {
            feature_best.push(CandidateSlot::BorderLess);
            continue;
        }
        // TRestorableFastRng64(randSeed + taskIdx); rand.Advance(10).
        let mut feat_rng = TFastRng64::from_seed(rand_seed.wrapping_add(task_idx));
        feat_rng.advance(10);
        task_idx += 1;

        // The RAW border scores come from the fused pass (0) above (this feature's OWN
        // single-feature histogram, D-03) — only the SOURCE of each `raw` changed; the
        // per-border loop shape, and thus the RNG draw count/order, is untouched
        // (Pitfall 3: exactly one `std_normal` per border in ascending order).
        let raw_scores = raw_per_feature.get(feature).map_or(&[][..], Vec::as_slice);
        let mut best_instance = MINIMAL_SCORE;
        let mut best_border: f64 = 0.0;
        let mut best_raw: f64 = MINIMAL_SCORE;
        for (bi, &border) in borders.iter().enumerate() {
            let raw = raw_scores.get(bi).copied().unwrap_or(MINIMAL_SCORE);
            // scoreInstance = scoreWoNoise + std_normal(featRng) * scoreStDev.
            let instance =
                cb_compute::random_score_instance_typed(score_type, raw, std_dev, &mut feat_rng);
            // Strict `>` first-wins on the per-feature border (SetBestScore).
            if instance > best_instance {
                best_instance = instance;
                best_border = border;
                best_raw = raw;
            }
        }
        feature_best.push(CandidateSlot::Scored(best_border, best_raw));
    }

    // (3) SelectBestCandidate: per feature ONE GetInstance(Rand) from the MAIN
    //     RNG; strict `gain > bestGain` first-wins (scoreBeforeSplit cancels in
    //     the argmax, no feature weights here).
    let mut best_gain = f64::NEG_INFINITY;
    let mut chosen_split: Option<Split> = None;
    for (feature, slot) in feature_best.iter().enumerate() {
        match slot {
            CandidateSlot::Scored(border, raw) => {
                let (border, raw) = (*border, *raw);
                // FEAT-04: penalize the per-feature best RAW score before the noise
                // instance (multiplicative weight + subtractive first-use/per-object).
                // No-op context ⇒ `raw` unchanged.
                let penalized_raw = match active_penalties {
                    Some(p) => p.penalize(feature, raw),
                    None => raw,
                };
                let instance = cb_compute::random_score_instance_typed(
                    score_type,
                    penalized_raw,
                    std_dev,
                    perturb.rng,
                );
                if instance > best_gain {
                    best_gain = instance;
                    chosen_split = Some(Split { feature, border });
                }
            }
            CandidateSlot::BorderLess => {
                // Border-less ("unused-but-quantized") feature: upstream's
                // SelectBestCandidate still iterates it as a listed candidate and
                // draws ONE GetInstance normal for it (VERIFIED against a real
                // instrumented upstream 1.2.10 build, 2026-07-30 — see
                // `.planning/plans/bayesian-rng-draw-accounting/
                // instrumented-ground-truth/GROUND_TRUTH.md`), even though it can
                // never actually win (no valid split border). Draw and discard;
                // `f64::NEG_INFINITY` guarantees it never beats `best_gain`.
                let _ = cb_compute::random_score_instance_typed(
                    score_type,
                    f64::NEG_INFINITY,
                    std_dev,
                    perturb.rng,
                );
            }
            // `rsm` dropped this feature from `candList` before scoring, so it is
            // not iterated by `SelectBestCandidate` at all — no draw.
            CandidateSlot::NotSelected => {}
        }
    }

    // `None` (rather than `CbError::Degenerate`) when nothing won: under `rsm < 1`
    // an empty candidate list is a NORMAL outcome and upstream responds by
    // `break`ing the depth loop, ending the tree early. The caller distinguishes
    // the two — at `rsm == 1.0` every feature is selected, so a `None` here still
    // means "no feature has any border" and the caller's degenerate-tree handling
    // is unchanged.
    // No cat histograms: the guard at the top of this function proves
    // `n_cat_features() == 0` on every reachable perturbed level.
    Ok((chosen_split.map(AnySplit::Float), hists, Vec::new()))
}

/// One feature's standing in a level's candidate list (`candList`), which decides
/// how many RNG draws it consumes in [`select_level_perturbed`]'s passes (2)/(3).
///
/// The three states are NOT interchangeable: [`Self::BorderLess`] is a LISTED
/// candidate that still draws one `SelectBestCandidate` instance, while
/// [`Self::NotSelected`] was filtered out by `rsm` before scoring and draws
/// nothing. Collapsing them would silently shift the whole downstream RNG stream.
enum CandidateSlot {
    /// Scored: `(best border, that border's raw score)`.
    Scored(f64, f64),
    /// Listed but has no border, so it cannot win — draws once, discards.
    BorderLess,
    /// Filtered out by the per-level `rsm` draw — not a candidate, draws nothing.
    NotSelected,
}

// ===========================================================================
// FEAT-06 leaf-wise grower (Depthwise + Lossguide) — TRUE non-symmetric trees
// (D-6.6-04). ONE policy-parameterized core mirroring upstream's shared
// leaf-wise scoring core (`leafwise_scoring.cpp`) + the two policy growers
// (`GreedyTensorSearchDepthwise` :1509, `GreedyTensorSearchLossguide` :1806)
// dispatched in `GreedyTensorSearch`. The split queue / expansion strategy is the
// ONLY thing that differs by policy — the per-leaf candidate enumeration (float
// feature ascending × border ascending), `score_candidate`-style scoring, and the
// strict first-wins tie-break are REUSED verbatim from the oblivious path.
// ===========================================================================

/// The leaf-wise expansion strategy (FEAT-06). Maps from `EGrowPolicy`'s two
/// non-symmetric arms at the dispatch site; `SymmetricTree` / `Region` never reach
/// here (`SymmetricTree` dispatches to the literal oblivious grower, `Region` is
/// rejected up front by `validate_grow_policy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeafWisePolicy {
    /// Level-order expansion (`GreedyTensorSearchDepthwise`): split every eligible
    /// leaf at the current level before descending, bounded by `max_depth`.
    Depthwise,
    /// Best-gain priority-queue expansion (`GreedyTensorSearchLossguide`): pop the
    /// highest-gain splittable leaf, split it, enqueue its children; stop when the
    /// queue empties or the structure reaches `max_leaves` leaves.
    Lossguide,
}

/// The best per-leaf split found by [`best_split_for_leaf`]: the chosen split and
/// its GAIN (the 2-leaf split score minus the unsplit single-leaf score). `None`
/// when the leaf cannot be split (too few docs, no candidate, or gain `< 1e-9`).
struct LeafBestSplit {
    split: Split,
    gain: f64,
    /// The left-child document indices (split FALSE: `value <= border`).
    left_docs: Vec<usize>,
    /// The right-child document indices (split TRUE: `value > border`).
    right_docs: Vec<usize>,
}

/// The single-leaf unsplit L2 score over a document subset (`der1` / `weight`
/// reduced into ONE leaf bucket), the baseline the per-leaf split gain subtracts.
fn unsplit_leaf_score(
    docs: &[usize],
    der1: &[f64],
    weight: &[f64],
    scaled_l2: f64,
    score_function: EScoreFunction,
) -> f64 {
    let leaf_of: Vec<usize> = vec![0; docs.len()];
    let der1_sub: Vec<f64> = docs
        .iter()
        .map(|&i| der1.get(i).copied().unwrap_or(0.0))
        .collect();
    let weight_sub: Vec<f64> = docs
        .iter()
        .map(|&i| weight.get(i).copied().unwrap_or(0.0))
        .collect();
    let stats = reduce_leaf_stats(&leaf_of, &der1_sub, &weight_sub, 1);
    split_score(score_function, &stats, scaled_l2)
}

/// Find the best split for ONE leaf's document subset (FEAT-06 shared leaf-wise
/// scoring core). Enumerates candidates in the SAME upstream order the oblivious
/// path uses (float feature ascending, border ascending) and scores each 2-leaf
/// `{value <= border, value > border}` partition from a per-leaf
/// [`BucketHistogram`] built ONCE over this leaf's docs + a FUSED `O(n_bins)` prefix
/// scan + score ([`scan_and_score_borders`], bit-identical to the scalar
/// `split_score` at dim=1) — the histogram scorer (PERF-02), replacing the old
/// per-candidate `reduce_leaf_stats` full-subset rescan. Keeps the strict first-wins
/// best
/// ([`select_best_candidate`] semantics — strict `>`). The reported GAIN is
/// `best_2leaf_score - unsplit_score`; the leaf is splittable only when
/// `docs.len() >= min_data_in_leaf`, a candidate exists, and `gain >= 1e-9`
/// (`greedy_tensor_search.cpp:1582,1635` — the shared `gain < 1e-9` cutoff).
fn best_split_for_leaf(
    matrix: &FeatureMatrix,
    docs: &[usize],
    der1: &[f64],
    weight: &[f64],
    scaled_l2: f64,
    min_data_in_leaf: usize,
    score_function: EScoreFunction,
) -> Option<LeafBestSplit> {
    if docs.len() < min_data_in_leaf || docs.len() < 2 {
        return None;
    }
    let baseline = unsplit_leaf_score(docs, der1, weight, scaled_l2, score_function);

    // Per-leaf BucketHistogram over THIS leaf's document subset — a SINGLE parent
    // leaf (`n_leaves == 1`). Local object index `local` maps to global
    // `docs[local]`; the subset's der1 / weight are gathered in ascending
    // local-object (== ascending doc) order so the reduction order stays the
    // canonical D-05 object order. The leaf-wise / region growers score
    // single-dimension der1 (`approx_dim == 1` — `der1` indexed directly by object,
    // the existing scalar contract, `boosting.rs:3778,3800`), so the histogram
    // carries one delta channel + one shared weight channel.
    let n_docs = docs.len();
    let n_features = matrix.n_features();
    let approx_dim = 1usize;

    // Global bin width = max(n_borders)+1 across features; a feature with fewer
    // borders leaves its upper bins empty (the per-feature scan walks only its own
    // borders — Pitfall 4 boundary via `bin_of`). Mirrors `GrowScratch::new`.
    let n_bins = (0..n_features)
        .map(|f| matrix.feature_borders.get(f).map_or(0, Vec::len) + 1)
        .max()
        .unwrap_or(1);

    // Restricted der1 / weight for this leaf's docs (object order preserved so the
    // reduction order is deterministic).
    let der1_sub: Vec<f64> = docs
        .iter()
        .map(|&i| der1.get(i).copied().unwrap_or(0.0))
        .collect();
    let weight_sub: Vec<f64> = docs
        .iter()
        .map(|&i| weight.get(i).copied().unwrap_or(0.0))
        .collect();

    // Feature-major quantized bins for the doc subset: `bins[feature*n_docs+local]`.
    // PERF-03: each feature owns a DISJOINT `n_docs`-wide chunk, so `par_chunks_mut`
    // bins the columns in parallel with no shared reduction — byte-identical to the
    // sequential loop regardless of scheduling (Pitfall 5).
    let mut bins = vec![0u32; n_features.saturating_mul(n_docs)];
    if n_docs > 0 {
        bins.par_chunks_mut(n_docs)
            .enumerate()
            .for_each(|(feature, chunk)| {
                let borders = matrix
                    .feature_borders
                    .get(feature)
                    .map_or(&[][..], Vec::as_slice);
                let col = matrix
                    .feature_values
                    .get(feature)
                    .map_or(&[][..], Vec::as_slice);
                for (local, &obj) in docs.iter().enumerate() {
                    let v = col.get(obj).copied().unwrap_or(0.0);
                    if let Some(slot) = chunk.get_mut(local) {
                        *slot = bin_of(borders, v) as u32;
                    }
                }
            });
    }

    // ONE object-order pass builds the parent leaf's histogram; every candidate's
    // [false, true] children then come from the `O(n_bins)` prefix scan of THIS
    // histogram, replacing the per-candidate `assign_leaves` + `reduce_leaf_stats`
    // full-subset rescan (PERF-02). The histogram is fresh-built per leaf (still
    // `O(docs)`/leaf — the target complexity). The two-children subtraction trick
    // (`BucketHistogram::remove`) applies where a parent histogram is threaded to
    // its children; here the per-leaf-independent grower architecture fresh-builds
    // each child instead (histogram threading / scratch reuse is 21-05 scope), so
    // this stays the "fresh-build both" branch.
    let leaf_of_local = vec![0usize; n_docs];
    let hist = build_bucket_histogram(
        &bins,
        &der1_sub,
        &weight_sub,
        &leaf_of_local,
        1,
        n_features,
        n_bins,
        approx_dim,
    );

    let mut best: Option<Candidate> = None;
    let mut best_score = MINIMAL_SCORE;
    // Candidate enumeration: float features ascending, borders ascending (the
    // upstream `AddFloatFeatures` order the oblivious `select_level_plain` uses).
    for feature in 0..n_features {
        let borders = matrix
            .feature_borders
            .get(feature)
            .map_or(&[][..], Vec::as_slice);
        if borders.is_empty() {
            continue;
        }
        // FUSED single-pass `O(n_bins)` scan + score per border from the per-leaf
        // histogram: the FALSE child (`bins <= border`) is leaf index 0, the TRUE
        // child (`bins > border`) is leaf index 1 — byte-for-byte the leaf order the
        // old `reduce_leaf_stats(leaf_of = passes as 0/1, .., 2)` produced. At dim=1
        // `scan_and_score_borders`'s `multi_dim_split_score_into` seam is bit-identical
        // to the scalar `split_score` (the `multi_dim_split_score_dim1_equals_scalar`
        // D-04 anchor + Task 1's `fused_scan_score_bit_identical`), so routing dim=1
        // through the fused seam preserves the exact scores. No per-candidate `Vec`
        // (PERF-03).
        let raw_scores = scan_and_score_borders(
            &hist,
            feature,
            borders.len(),
            approx_dim,
            score_function,
            scaled_l2,
        );
        for (bi, &border) in borders.iter().enumerate() {
            let score = raw_scores.get(bi).copied().unwrap_or(MINIMAL_SCORE);
            // STRICT `>` first-wins (Pitfall 1): the FIRST candidate reaching the
            // running max wins; later equal-gain candidates do NOT replace it.
            if score > best_score {
                best_score = score;
                best = Some(Candidate {
                    feature,
                    border,
                    score,
                });
            }
        }
    }

    let cand = best?;
    let gain = best_score - baseline;
    if gain < 1e-9 {
        return None;
    }
    // Partition the leaf's docs by the chosen split: FALSE (value <= border) →
    // left, TRUE (value > border) → right. This is the SAME left/right convention
    // upstream's `AddSplit` uses (left = test-false subtree, right = test-true).
    let mut left_docs = Vec::new();
    let mut right_docs = Vec::new();
    for &obj in docs {
        if matrix.passes_float(cand.feature, obj, cand.border) {
            right_docs.push(obj);
        } else {
            left_docs.push(obj);
        }
    }
    Some(LeafBestSplit {
        split: Split {
            feature: cand.feature,
            border: cand.border,
        },
        gain,
        left_docs,
        right_docs,
    })
}

/// One internal or leaf node in the non-symmetric node graph under construction.
enum BuiltNode {
    /// An interior node: its split and the node ids of its left / right children.
    Interior {
        split: Split,
        left: usize,
        right: usize,
    },
    /// A terminal (leaf) node. The distinct-leaf id is assigned in node order at
    /// finalization (`node_to_leaf`), so the variant carries no payload.
    Leaf,
}

/// Grow ONE non-symmetric tree with the leaf-wise grower (FEAT-06 / D-6.6-04).
///
/// `policy` selects the expansion strategy (the ONLY policy-dependent behaviour):
///
/// - [`LeafWisePolicy::Depthwise`] — level-order: split every eligible leaf at the
///   current level (in order), descend, repeat for `0..max_depth`
///   (`GreedyTensorSearchDepthwise`, `greedy_tensor_search.cpp:1509-1700`).
/// - [`LeafWisePolicy::Lossguide`] — best-gain priority queue: pop the highest-gain
///   splittable leaf, split it, enqueue its children's best splits; stop when the
///   queue empties OR the structure reaches `max_leaves` leaves; each leaf is
///   gated on `leaf_depth < max_depth` AND `gain >= 1e-9`
///   (`greedy_tensor_search.cpp:1806-1938`). Queue penalties (FEAT-04) are applied
///   at ENQUEUE time only and NEVER recomputed when a feature first becomes used —
///   the upstream non-recompute is replicated exactly (Pitfall 4,
///   `greedy_tensor_search.cpp:1875-1882`); since the in-scope leaf-wise fixtures
///   carry NO feature penalties, the queue gain is the unpenalized split gain.
///
/// Both policies SHARE [`best_split_for_leaf`] (the candidate enumeration + scoring
/// + strict first-wins core) — exactly upstream's one shared scoring core behind two
/// policy growers. Returns a [`GrownTree`] whose non-symmetric fields (`splits` in
/// node order, `step_nodes`, `node_id_to_leaf_id`) are populated and whose `leaf_of`
/// maps each object to its DISTINCT-leaf index (`0..leaf_count`) for the leaf-value
/// estimation (06.6-05 reconciles leaf VALUES + the apply pointer-walk).
///
/// # Errors
/// - [`CbError::DepthExceeded`] if `max_depth > MAX_DEPTH`.
/// - [`CbError::Degenerate`] if the root cannot be split at all (no candidate /
///   gain below the cutoff), so no non-symmetric tree can be grown.
pub fn leaf_wise_grower(
    policy: LeafWisePolicy,
    matrix: &FeatureMatrix,
    der1: &[f64],
    weight: &[f64],
    scaled_l2: f64,
    max_depth: usize,
    max_leaves: usize,
    min_data_in_leaf: usize,
    n_objects: usize,
    score_function: EScoreFunction,
) -> CbResult<GrownTree> {
    check_depth(max_depth)?;

    // The flat node graph being built, in `AddSplit` order (root first). Each entry
    // is finalized to a `BuiltNode` once its kind (interior vs leaf) is known.
    let mut nodes: Vec<BuiltNode> = Vec::new();
    // Per-node split (interior nodes only; leaf nodes get a placeholder filtered out
    // by the (0,0) step entry). Indexed by node id.
    let mut node_split: Vec<Option<Split>> = Vec::new();
    // Per-node owning document subset, consumed when the node is split.
    let mut node_docs: Vec<Vec<usize>> = Vec::new();
    let mut node_depth: Vec<usize> = Vec::new();

    let root_docs: Vec<usize> = (0..n_objects).collect();

    // Register the root node (id 0).
    let new_node = |nodes: &mut Vec<BuiltNode>,
                    node_split: &mut Vec<Option<Split>>,
                    node_docs: &mut Vec<Vec<usize>>,
                    node_depth: &mut Vec<usize>,
                    docs: Vec<usize>,
                    depth: usize|
     -> usize {
        let id = nodes.len();
        nodes.push(BuiltNode::Leaf); // provisional; promoted to Interior on split
        node_split.push(None);
        node_docs.push(docs);
        node_depth.push(depth);
        id
    };

    let root = new_node(
        &mut nodes,
        &mut node_split,
        &mut node_docs,
        &mut node_depth,
        root_docs,
        0,
    );

    // `leaf_owner[obj]` = the node id of the leaf object `obj` currently lands in.
    let mut leaf_owner: Vec<usize> = vec![root; n_objects];

    // Split node `id` (interior) given its best split, registering two children and
    // routing its docs. Returns (left_child_id, right_child_id).
    let do_split = |nodes: &mut Vec<BuiltNode>,
                    node_split: &mut Vec<Option<Split>>,
                    node_docs: &mut Vec<Vec<usize>>,
                    node_depth: &mut Vec<usize>,
                    leaf_owner: &mut [usize],
                    id: usize,
                    bs: &LeafBestSplit|
     -> (usize, usize) {
        let depth = node_depth.get(id).copied().unwrap_or(0) + 1;
        let left = new_node(
            nodes,
            node_split,
            node_docs,
            node_depth,
            bs.left_docs.clone(),
            depth,
        );
        let right = new_node(
            nodes,
            node_split,
            node_docs,
            node_depth,
            bs.right_docs.clone(),
            depth,
        );
        if let Some(slot) = nodes.get_mut(id) {
            *slot = BuiltNode::Interior {
                split: bs.split,
                left,
                right,
            };
        }
        if let Some(slot) = node_split.get_mut(id) {
            *slot = Some(bs.split);
        }
        for &obj in &bs.left_docs {
            if let Some(o) = leaf_owner.get_mut(obj) {
                *o = left;
            }
        }
        for &obj in &bs.right_docs {
            if let Some(o) = leaf_owner.get_mut(obj) {
                *o = right;
            }
        }
        (left, right)
    };

    match policy {
        LeafWisePolicy::Depthwise => {
            // Level-order: the current level's leaf node ids, oldest first.
            let mut current_level: Vec<usize> = vec![root];
            for _cur_depth in 0..max_depth {
                let mut next_level: Vec<usize> = Vec::new();
                for &leaf in &current_level {
                    let docs = node_docs.get(leaf).cloned().unwrap_or_default();
                    if let Some(bs) = best_split_for_leaf(
                        matrix,
                        &docs,
                        der1,
                        weight,
                        scaled_l2,
                        min_data_in_leaf,
                        score_function,
                    ) {
                        let (l, r) = do_split(
                            &mut nodes,
                            &mut node_split,
                            &mut node_docs,
                            &mut node_depth,
                            &mut leaf_owner,
                            leaf,
                            &bs,
                        );
                        next_level.push(l);
                        next_level.push(r);
                    }
                    // gain < 1e-9 / too few docs → leaf stays terminal (continue).
                }
                if next_level.is_empty() {
                    break;
                }
                current_level = next_level;
            }
        }
        LeafWisePolicy::Lossguide => {
            // Max-priority-queue of (gain, node_id, best_split). A BinaryHeap on an
            // ordered (OrderedF64, seq) key gives best-gain-first with a stable
            // first-enqueued tie-break (deterministic, matching the single-host
            // queue order). `leaf_count` starts at 1 (the root leaf) and grows by 1
            // per split.
            use std::cmp::Ordering;
            use std::collections::BinaryHeap;

            struct QItem {
                gain: f64,
                seq: u64,
                node: usize,
                best: LeafBestSplit,
            }
            impl PartialEq for QItem {
                fn eq(&self, other: &Self) -> bool {
                    self.gain == other.gain && self.seq == other.seq
                }
            }
            impl Eq for QItem {}
            impl Ord for QItem {
                fn cmp(&self, other: &Self) -> Ordering {
                    // Higher gain first; on equal gain the EARLIER seq (enqueued
                    // first) wins — so reverse seq ordering (smaller seq = greater).
                    match self
                        .gain
                        .partial_cmp(&other.gain)
                        .unwrap_or(Ordering::Equal)
                    {
                        Ordering::Equal => other.seq.cmp(&self.seq),
                        ord => ord,
                    }
                }
            }
            impl PartialOrd for QItem {
                fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                    Some(self.cmp(other))
                }
            }

            let mut heap: BinaryHeap<QItem> = BinaryHeap::new();
            let mut seq: u64 = 0;
            let mut leaf_count: usize = 1;

            // Enqueue the root's best split (if any). A leaf is only considered when
            // its depth < max_depth (the upstream `needSplit` gate).
            let enqueue = |heap: &mut BinaryHeap<QItem>,
                           seq: &mut u64,
                           node_docs: &[Vec<usize>],
                           node_depth: &[usize],
                           node: usize| {
                if node_depth.get(node).copied().unwrap_or(0) >= max_depth {
                    return;
                }
                let Some(docs) = node_docs.get(node) else {
                    return;
                };
                if let Some(bs) = best_split_for_leaf(
                    matrix,
                    docs,
                    der1,
                    weight,
                    scaled_l2,
                    min_data_in_leaf,
                    score_function,
                ) {
                    heap.push(QItem {
                        gain: bs.gain,
                        seq: *seq,
                        node,
                        best: bs,
                    });
                    *seq += 1;
                }
            };

            enqueue(&mut heap, &mut seq, &node_docs, &node_depth, root);

            while let Some(item) = heap.pop() {
                if leaf_count >= max_leaves {
                    break;
                }
                let (l, r) = do_split(
                    &mut nodes,
                    &mut node_split,
                    &mut node_docs,
                    &mut node_depth,
                    &mut leaf_owner,
                    item.node,
                    &item.best,
                );
                // One leaf became two: net +1 leaf.
                leaf_count += 1;
                enqueue(&mut heap, &mut seq, &node_docs, &node_depth, l);
                enqueue(&mut heap, &mut seq, &node_docs, &node_depth, r);
            }
        }
    }

    // ── Finalize the flat node graph → step_nodes + node_id_to_leaf_id ──────────
    // Assign distinct leaf ids in node-id order (terminal nodes only). `splits` is
    // one entry per node (interior nodes carry their split; a terminal node carries
    // a placeholder split filtered out by its (0,0) step entry, matching the
    // `tree_splits` indexed-by-node contract in cb-model::NonSymmetricTree).
    let node_count = nodes.len();
    let mut step_nodes: Vec<(u16, u16)> = Vec::with_capacity(node_count);
    // `u32::MAX` is the INTERIOR-node sentinel, matching the cbm serializer's
    // `distinct_leaves` filter (cbm.rs:200 counts only ids `!= u32::MAX` as real
    // leaves). Interior slots stay at this sentinel; only `BuiltNode::Leaf` arms
    // overwrite their slot with a real distinct leaf id. Without this, interior
    // nodes default to `0`, get mis-counted as leaves, and `save_cbm` fails with
    // `ModelError::SchemaVersion` (CR-02).
    let mut node_id_to_leaf_id: Vec<u32> = vec![u32::MAX; node_count];
    let mut splits: Vec<Split> = Vec::with_capacity(node_count);
    let mut next_leaf_id: u32 = 0;
    // Map node id → distinct leaf id for terminal nodes (assigned in node order).
    let mut node_to_leaf: Vec<Option<u32>> = vec![None; node_count];
    for (id, node) in nodes.iter().enumerate() {
        match node {
            BuiltNode::Interior { split, left, right } => {
                splits.push(*split);
                // Interior nodes carry the `u32::MAX` interior sentinel explicitly
                // (the init already covers it; this keeps the intent local to the
                // arm and matches the cbm.rs:200 `distinct_leaves` filter — CR-02).
                if let Some(slot) = node_id_to_leaf_id.get_mut(id) {
                    *slot = u32::MAX;
                }
                // step diffs are (child_id - this_id), the upstream
                // `LeftSubtreeDiff` / `RightSubtreeDiff` offsets added to walk down.
                // Children are registered after their parent, so both diffs are
                // positive. Convert via checked `u16::try_from` (NOT a bare
                // `as u16`) so an out-of-u16-range diff at extreme `max_depth`
                // surfaces as a typed `CbError::OutOfRange` instead of silently
                // truncating the topology (CR-01).
                let ld = u16::try_from(*left - id).map_err(|_| {
                    CbError::OutOfRange(format!(
                        "non-symmetric step-node child diff {} at node {} exceeds \
                         u16 range (max_depth too large for the flat node encoding)",
                        *left - id,
                        id
                    ))
                })?;
                let rd = u16::try_from(*right - id).map_err(|_| {
                    CbError::OutOfRange(format!(
                        "non-symmetric step-node child diff {} at node {} exceeds \
                         u16 range (max_depth too large for the flat node encoding)",
                        *right - id,
                        id
                    ))
                })?;
                step_nodes.push((ld, rd));
            }
            BuiltNode::Leaf => {
                // Placeholder split for a leaf node (never read — its step entry is
                // (0,0)); reuse a zeroed Split so `splits` stays node-indexed.
                splits.push(Split {
                    feature: 0,
                    border: 0.0,
                });
                step_nodes.push((0, 0));
                if let Some(slot) = node_to_leaf.get_mut(id) {
                    *slot = Some(next_leaf_id);
                }
                if let Some(slot) = node_id_to_leaf_id.get_mut(id) {
                    *slot = next_leaf_id;
                }
                next_leaf_id += 1;
            }
        }
    }

    if next_leaf_id < 2 {
        // The root never split → no non-symmetric tree (degenerate, matching the
        // oblivious `Degenerate` contract for a level with no candidate split).
        return Err(CbError::Degenerate(
            "leaf-wise grower produced no split (root gain below the 1e-9 cutoff or \
             too few documents)"
                .to_owned(),
        ));
    }

    // `leaf_of[obj]` = the DISTINCT leaf id object `obj` lands in (for leaf-value
    // estimation). Every object's owning node is terminal by construction.
    let leaf_of: Vec<usize> = leaf_owner
        .iter()
        .map(|&node| node_to_leaf.get(node).and_then(|o| *o).unwrap_or(0) as usize)
        .collect();

    Ok(GrownTree {
        one_hot_splits: Vec::new(),
        splits,
        leaf_of,
        ctr_splits: Vec::new(),
        level_kinds: Vec::new(),
        step_nodes,
        node_id_to_leaf_id,
        region_directions: Vec::new(),
        region_one_hot: Vec::new(),
    })
}

/// Grow ONE region PATH tree (GPUT-18 / D-03a — upstream's `TRegionModel`, the
/// single largest Phase-12 lift; "Region OUT" gap now closed on the CPU).
///
/// A region is an oblivious-like PATH, NOT a binary node graph: at each level the
/// current path FRONTIER (the deepest not-yet-terminal leaf) is scored and its best
/// split is taken; ONE child continues as the next frontier and the OTHER becomes a
/// terminal leaf. A depth-`d` region has `d` levels and exactly `d + 1` leaves
/// (`ComputeOptimalSplitsRegion`, `greedy_search_helper.cpp::SelectLeavesToSplit` —
/// `MaxLeaves = MaxDepth + 1`). This does NOT emit `step_nodes` /
/// `node_id_to_leaf_id` (that is the non-symmetric node-graph finalization — Pitfall
/// 2); it emits `region_directions` + `region_one_hot` + a `leaf_of` in bin order.
///
/// **Continue direction** (upstream `SelectLeavesToSplit`): among the two children
/// of the frontier split, the one with the BETTER (higher-gain) best-split is the
/// next frontier; the other diverges. The recorded per-level direction is `true`
/// when the CONTINUING child is the `value > border` (passes) child, else `false`
/// (so the apply walk `(value > border) == direction` descends into the frontier).
/// Ties prefer the passes-child (`>=`), a deterministic, reproducible rule.
///
/// **Leaf bins.** `leaf_of[obj]` is the object's terminal bin: `k` for an object
/// that diverged at level `k` (`0 <= k < depth`), or `depth` for an object that
/// matched every continue direction. This is EXACTLY the `AddRegionImpl` walk's
/// `bin`, so the emitted `leaf_of` and the apply path agree by construction.
///
/// # Errors
/// - [`CbError::DepthExceeded`] if `max_depth > MAX_DEPTH`.
/// - [`CbError::Degenerate`] if the ROOT cannot be split (no candidate / gain below
///   the `1e-9` cutoff), so no region path exists (mirrors the leaf-wise contract).
#[allow(clippy::too_many_arguments)]
pub fn region_grower(
    matrix: &FeatureMatrix,
    der1: &[f64],
    weight: &[f64],
    scaled_l2: f64,
    max_depth: usize,
    min_data_in_leaf: usize,
    n_objects: usize,
    score_function: EScoreFunction,
) -> CbResult<GrownTree> {
    check_depth(max_depth)?;

    // The current path frontier's owning document subset (root = all objects).
    let mut frontier: Vec<usize> = (0..n_objects).collect();
    // Per-level chosen split + continue direction (`region_directions`), in walk
    // order. `depth == splits.len()`.
    let mut splits: Vec<Split> = Vec::new();
    let mut directions: Vec<bool> = Vec::new();
    // Per-bin terminal document subsets: `terminal_docs[k]` diverged at level `k`.
    // The final frontier (bin == depth) is pushed after the loop.
    let mut terminal_docs: Vec<Vec<usize>> = Vec::new();

    for _level in 0..max_depth {
        // Score the frontier's best split. `best_split_for_leaf` enforces
        // `gain >= 1e-9` + `min_data_in_leaf`, so a beneficial split is required to
        // extend the path (upstream `Score < 0` gate; the root splits only when a
        // beneficial candidate exists — a degenerate root errors below).
        let Some(bs) = best_split_for_leaf(
            matrix,
            &frontier,
            der1,
            weight,
            scaled_l2,
            min_data_in_leaf,
            score_function,
        ) else {
            break;
        };

        // Continue direction: the child whose OWN best split has the higher gain is
        // the next frontier (upstream picks the lower-Score == higher-gain child to
        // split next). A non-splittable child scores `NEG_INFINITY`. Ties prefer the
        // passes (right) child (`>=`), deterministic.
        let right_gain = best_split_for_leaf(
            matrix,
            &bs.right_docs,
            der1,
            weight,
            scaled_l2,
            min_data_in_leaf,
            score_function,
        )
        .map_or(f64::NEG_INFINITY, |b| b.gain);
        let left_gain = best_split_for_leaf(
            matrix,
            &bs.left_docs,
            der1,
            weight,
            scaled_l2,
            min_data_in_leaf,
            score_function,
        )
        .map_or(f64::NEG_INFINITY, |b| b.gain);

        splits.push(bs.split);
        if right_gain >= left_gain {
            // The passes (`value > border`) child continues → direction `true`; the
            // not-passes child (left_docs) diverges into this level's terminal bin.
            directions.push(true);
            terminal_docs.push(bs.left_docs);
            frontier = bs.right_docs;
        } else {
            directions.push(false);
            terminal_docs.push(bs.right_docs);
            frontier = bs.left_docs;
        }
    }

    if splits.is_empty() {
        // The root never split → no region path (degenerate, matching the leaf-wise
        // `Degenerate` contract for a root with no beneficial candidate).
        return Err(CbError::Degenerate(
            "region grower produced no split (root gain below the 1e-9 cutoff or too \
             few documents)"
                .to_owned(),
        ));
    }

    let depth = splits.len();
    // Assign each object its terminal bin (`AddRegionImpl` bin). Objects in
    // `terminal_docs[k]` diverged at level `k` → bin `k`; the surviving `frontier`
    // matched every direction → bin `depth`. Default `0` is overwritten for every
    // object (each object lands in exactly one terminal set).
    let mut leaf_of: Vec<usize> = vec![0usize; n_objects];
    for (bin, docs) in terminal_docs.iter().enumerate() {
        for &obj in docs {
            if let Some(slot) = leaf_of.get_mut(obj) {
                *slot = bin;
            }
        }
    }
    for &obj in &frontier {
        if let Some(slot) = leaf_of.get_mut(obj) {
            *slot = depth;
        }
    }

    Ok(GrownTree {
        one_hot_splits: Vec::new(),
        splits,
        leaf_of,
        ctr_splits: Vec::new(),
        level_kinds: Vec::new(),
        step_nodes: Vec::new(),
        node_id_to_leaf_id: Vec::new(),
        region_directions: directions,
        // CPU float grower emits `value > border` splits only (no one-hot).
        region_one_hot: vec![false; depth],
    })
}

// ===========================================================================
// ORD-02 ordered split-scoring subsystem (the structural heart of Ordered
// boosting — per-segment ordered L2 score over the learning fold's BodyTailArr)
// ===========================================================================
//
// # Why Ordered trees differ from Plain
//
// The Plain search (`select_level_plain`) scores every candidate on the WHOLE
// fold (`reduce_leaf_stats` over all objects, one `l2_split_score`). Ordered
// boosting instead scores a candidate by SUMMING its per-segment ordered L2
// score across the learning fold's `BodyTailArr` (`scoring.cpp:746-760`
// `CalculateNonPairwiseScore`: `for bodyTailIdx in 0..GetBodyTailCount()` the
// score calcer's `AddLeaf` is additive, so the final candidate score is the SUM
// over segments). Each segment `(body_finish, tail_finish)` uses a per-segment
// `scaledL2 = l2 * (BodySumWeight / BodyFinish)` (`scoring.cpp:746-748`,
// `online_predictor.h::ScaleL2Reg` = [`scale_l2_reg`]).
//
// # Per-segment stats
//
// `scoring.cpp:283-308` `CalcStatsKernel` non-plain branch: the BODY range
// `[0, body_finish)` contributes `WeightedDerivatives` and the TAIL range
// `[body_finish, tail_finish)` contributes `SampleWeightedDerivatives` — both
// into the SAME per-leaf stats for that segment. Under the in-scope
// `ordered_boost` fixture `random_strength == 0` ⇒ NO bootstrap perturbation ⇒
// `SampleWeightedDerivatives == WeightedDerivatives` (no RNG draws here, the
// D-11 multi-tree Box-Muller drift does NOT apply). So a segment accumulates the
// SAME per-object `der`/`weight` over BOTH the body rows and the tail rows, in
// permutation order, into the candidate's leaf buckets, then folds
// `l2_split_score(stats, scaledL2_segment)`.
//
// The leaf VALUES (downstream, 05-10) still come from `CalcLeafValuesSimple` on
// the AVERAGING fold exactly as Plain (STATE.md re-scope note), so `leaf_of` is
// assigned over the object order (forward-bit `leaf_index`) like the Plain path.

/// Per-segment ordered leaf statistics for ONE candidate split: accumulate the
/// candidate's per-leaf `(sum_weighted_delta, sum_weight)` over the segment's
/// BODY rows `[0, body_finish)` then TAIL rows `[body_finish, tail_finish)`, both
/// walked in `permutation` order (`scoring.cpp:283-308` non-plain branch). Under
/// `random_strength == 0` the tail's `SampleWeightedDerivatives` equals the body's
/// `WeightedDerivatives`, so both ranges accumulate the SAME `der`/`weight`.
///
/// Bounds are checked: a permutation index out of range, or a `der`/`weight`
/// slice shorter than the document it indexes, returns [`CbError::Degenerate`]
/// (T-05-08-01/02 — no raw index, no panic). The final per-leaf sums route
/// through [`reduce_leaf_stats`] so the fold order is the sanctioned `sum_f64`
/// object order (D-08, T-05-08-03).
fn ordered_segment_leaf_stats(
    leaf_of: &[usize],
    der1: &[f64],
    weight: &[f64],
    permutation: &[i32],
    body_finish: usize,
    tail_finish: usize,
    n_leaves: usize,
) -> CbResult<(Vec<LeafStats>, Vec<LeafStats>)> {
    // Gather this segment's BODY and TAIL member objects separately, in permutation
    // order,
    // along with their parallel der/weight, then reduce via the sanctioned
    // primitive so the sum order is the canonical object order (D-08).
    let mut seg_leaf_of: Vec<usize> = Vec::new();
    let mut seg_der: Vec<f64> = Vec::new();
    let mut seg_weight: Vec<f64> = Vec::new();

    let mut tail_leaf_of: Vec<usize> = Vec::new();
    let mut tail_der: Vec<f64> = Vec::new();
    let mut tail_weight: Vec<f64> = Vec::new();

    let n = permutation.len();
    let upper = tail_finish.min(n);
    // ORD-SCORE FIX. The BODY rows `[0, body_finish)` and the TAIL rows
    // `[body_finish, tail_finish)` are NOT interchangeable, and merging them was the
    // ordered-boosting parity bug:
    //
    // upstream's `CalcStatsKernel` `!isPlainMode` arm (`scoring.cpp:291-309`) fills
    // `SumDelta`/`Count` from the BODY (`UpdateDeltaCount`) and
    // `SumWeightedDelta`/`SumWeight` from the TAIL (`UpdateWeighted`), and
    // `TL2ScoreCalcer::AddLeafOrdered` then takes the leaf average from the BODY pair
    // and multiplies it by the TAIL `SumWeightedDelta`. Estimating the leaf on the
    // body and scoring it on the tail IS ordered boosting — it is what stops a
    // document from contributing to the leaf value that scores it.
    //
    // The previous single contiguous walk over `[0, tail_finish)` justified itself
    // with "random_strength == 0 ⇒ SampleWeightedDerivatives == WeightedDerivatives",
    // which is true of the derivative ARRAYS but says nothing about the RANGES. It
    // averaged over body ∪ tail and multiplied by body ∪ tail, which is the PLAIN
    // formula wearing ordered segments — silently right whenever the argmax happened
    // to survive (2 features) and wrong as soon as enough candidates competed.
    let body_upper = body_finish.min(upper);
    for p in 0..upper {
        let Some(&doc_i) = permutation.get(p) else {
            return Err(CbError::Degenerate(
                "ordered score: permutation index out of range".to_owned(),
            ));
        };
        if doc_i < 0 {
            return Err(CbError::Degenerate(
                "ordered score: negative permutation index".to_owned(),
            ));
        }
        let doc = doc_i as usize;
        let (Some(&leaf), Some(&d)) = (leaf_of.get(doc), der1.get(doc)) else {
            return Err(CbError::Degenerate(
                "ordered score: leaf_of / der shorter than permutation".to_owned(),
            ));
        };
        let w = if weight.is_empty() {
            1.0
        } else {
            match weight.get(doc) {
                Some(&w) => w,
                None => {
                    return Err(CbError::Degenerate(
                        "ordered score: weight shorter than permutation".to_owned(),
                    ))
                }
            }
        };
        if p < body_upper {
            seg_leaf_of.push(leaf);
            seg_der.push(d);
            seg_weight.push(w);
        } else {
            tail_leaf_of.push(leaf);
            tail_der.push(d);
            tail_weight.push(w);
        }
    }

    Ok((
        reduce_leaf_stats(&seg_leaf_of, &seg_der, &seg_weight, n_leaves),
        reduce_leaf_stats(&tail_leaf_of, &tail_der, &tail_weight, n_leaves),
    ))
}

// DEFERRAL (Phase 21 → Phase 22): the ordered-boosting split search
// (`score_candidate_ordered` / `select_level_ordered` below) is INTENTIONALLY left
// on its per-segment `assign_leaves` + `reduce_leaf_stats` rescan this phase. The
// Phase-21 histogram rewrite (PERF-01/02) targets the DEFAULT oblivious
// plain/perturbed path (`select_level_plain` / `select_level_perturbed`); a
// per-segment prefix-histogram for the ordered path is additional scope (each
// `(body_finish, tail_finish)` segment needs its own bucket accumulation). Parity
// is trivially preserved because this code is untouched; the residual ordered-path
// slowness is tracked for Phase 22 (RESEARCH Open Question 1 / A2).

/// Score one candidate split with the ORDERED per-segment sum (the ordered analog
/// of [`score_candidate`]): extend `chosen` with `candidate`, assign leaves over
/// the object order, then for each `(body_finish, tail_finish)` segment compute
/// the per-segment `scaledL2 = l2 * (body_sum_weight / body_finish)`
/// ([`scale_l2_reg`], `scoring.cpp:746-748`), fold `l2_split_score`, and SUM
/// across all segments (`scoreCalcer->AddLeaf` additive over `bodyTailIdx`,
/// `scoring.cpp:746-760`).
///
/// `segments` and `seg_body_sum_weights` are paired index-for-index (segment `s`
/// uses `segments[s]` and `seg_body_sum_weights[s]`). A segment with
/// `body_finish == 0` would divide by zero in the scaled L2; [`scale_l2_reg`]
/// guards that by returning `l2` directly (T-05-08-02), and `body_tail_segments`
/// never emits a zero `body_finish` (floor `SelectMinBatchSize ≥ 1`).
///
/// The per-segment sums route through [`reduce_leaf_stats`]/[`l2_split_score`]
/// (D-08); the cross-segment sum is a short accumulation of the per-segment
/// scores, folded via `sum_f64` for the sanctioned reduction discipline.
#[allow(clippy::too_many_arguments)]
fn score_candidate_ordered(
    matrix: &FeatureMatrix,
    chosen: &[Split],
    candidate: Split,
    seg_der1: &[Vec<f64>],
    weight: &[f64],
    permutation: &[i32],
    segments: &[(usize, usize)],
    seg_body_sum_weights: &[f64],
    l2_leaf_reg: f64,
    n_objects: usize,
) -> CbResult<f64> {
    let mut splits = chosen.to_vec();
    splits.push(candidate);
    let n_leaves = 1usize << splits.len();
    let leaf_of = assign_leaves(matrix, &splits, n_objects);

    let mut segment_scores: Vec<f64> = Vec::with_capacity(segments.len());
    for (idx, &(body_finish, tail_finish)) in segments.iter().enumerate() {
        let body_sum_weight = seg_body_sum_weights.get(idx).copied().unwrap_or(0.0);
        // Per-segment scaled L2 = l2 * (BodySumWeight / BodyFinish)
        // (scoring.cpp:746-748). scale_l2_reg guards body_finish == 0.
        let scaled_l2_segment = scale_l2_reg(l2_leaf_reg, body_sum_weight, body_finish);
        // ORD-APPROX: segment `idx` is scored with ITS OWN ordered approximant's
        // derivatives (upstream's `bt.WeightedDerivatives`), not one shared array.
        let der1 = seg_der1.get(idx).map_or(&[][..], Vec::as_slice);
        let (body_stats, tail_stats) = ordered_segment_leaf_stats(
            &leaf_of,
            der1,
            weight,
            permutation,
            body_finish,
            tail_finish,
            n_leaves,
        )?;
        segment_scores.push(cb_compute::l2_split_score_ordered(
            &body_stats,
            &tail_stats,
            scaled_l2_segment,
        ));
    }
    Ok(cb_core::sum_f64(&segment_scores))
}

/// One level of the ORDERED search: enumerate candidates in the SAME upstream
/// order as [`select_level_plain`] (float feature ascending, border ascending —
/// the in-scope `ordered_boost` fixture is numeric-only), score each via the
/// segment-summed ordered L2 ([`score_candidate_ordered`]), and pick the strict
/// first-wins best via the SAME [`select_best_candidate`] discipline (strict `>`,
/// feature asc then border asc; Pitfall 1). No RNG draws (`random_strength == 0`).
#[allow(clippy::too_many_arguments)]
fn select_level_ordered(
    matrix: &FeatureMatrix,
    chosen: &[Split],
    seg_der1: &[Vec<f64>],
    weight: &[f64],
    permutation: &[i32],
    segments: &[(usize, usize)],
    seg_body_sum_weights: &[f64],
    l2_leaf_reg: f64,
    n_objects: usize,
) -> CbResult<Split> {
    let mut candidates: Vec<Candidate> = Vec::new();
    for feature in 0..matrix.n_features() {
        let borders = matrix
            .feature_borders
            .get(feature)
            .map_or(&[][..], Vec::as_slice);
        for &border in borders {
            let score = score_candidate_ordered(
                matrix,
                chosen,
                Split { feature, border },
                seg_der1,
                weight,
                permutation,
                segments,
                seg_body_sum_weights,
                l2_leaf_reg,
                n_objects,
            )?;
            candidates.push(Candidate {
                feature,
                border,
                score,
            });
        }
    }
    let best = select_best_candidate(&candidates).ok_or_else(|| {
        CbError::Degenerate("no candidate split available (no feature has any border)".to_owned())
    })?;
    Ok(Split {
        feature: best.feature,
        border: best.border,
    })
}

/// Grow one oblivious tree with the ORDERED per-segment split-scoring subsystem
/// (the structural heart of ORD-02). Per level `0..depth`, each candidate is
/// scored by SUMMING its per-segment ordered L2 score across the learning fold's
/// `body_tail_segments(n_objects, fold_len_multiplier)` (each segment's
/// `scaledL2 = l2 * (BodySumWeight / BodyFinish)`), then the strict first-wins
/// best is chosen ([`select_best_candidate`], `>` not `>=`). After `depth` levels
/// `leaf_of` is assigned over the object order (forward-bit `leaf_index`) so the
/// downstream leaf-value estimation (05-10) runs on the averaging fold exactly as
/// Plain (`CalcLeafValuesSimple`).
///
/// `permutation` is the learning fold's object permutation (the order the body/
/// tail rows are walked); `der1`/`weight` are object-order parallel slices. The
/// per-segment `BodySumWeight` is derived from `body_sum_weights(n_objects,
/// fold_len_multiplier, weight)` (the same fold machinery 05-03 locked).
///
/// # Degeneration anchor
///
/// At a single full-span segment `[(n, n)]` (the plain `body_tail_segments`
/// degenerate case) AND the identity permutation, the segment-summed ordered
/// score reduces to the plain whole-fold L2 score, so this produces the SAME
/// splits as [`greedy_tensor_search_oblivious`] (falsifiable degeneration anchor,
/// unit-locked in `tree_ordered_test.rs`).
///
/// # Errors
/// - [`CbError::DepthExceeded`] if `depth > MAX_DEPTH` (before allocation).
/// - [`CbError::Degenerate`] if a level has no candidate split, or a permutation
///   index / body-tail boundary is out of range (T-05-08-01/02).
#[allow(clippy::too_many_arguments)]
pub fn greedy_tensor_search_oblivious_ordered(
    matrix: &FeatureMatrix,
    seg_der1: &[Vec<f64>],
    weight: &[f64],
    permutation: &[i32],
    l2_leaf_reg: f64,
    fold_len_multiplier: f64,
    depth: usize,
    n_objects: usize,
) -> CbResult<GrownTree> {
    check_depth(depth)?;

    // The learning fold's BodyTailArr for this object count + multiplier, and the
    // per-segment body prefix weights (fold.rs, 05-03 — consume, do not re-port).
    let segments = body_tail_segments(n_objects, fold_len_multiplier);
    if segments.is_empty() {
        return Err(CbError::Degenerate(
            "ordered search: empty body/tail segments (n_objects == 0)".to_owned(),
        ));
    }
    let seg_body_sum_weights = body_sum_weights(n_objects, fold_len_multiplier, weight);

    let mut chosen: Vec<Split> = Vec::with_capacity(depth);
    for _level in 0..depth {
        let best = select_level_ordered(
            matrix,
            &chosen,
            seg_der1,
            weight,
            permutation,
            &segments,
            &seg_body_sum_weights,
            l2_leaf_reg,
            n_objects,
        )?;
        chosen.push(best);
    }

    let leaf_of = assign_leaves(matrix, &chosen, n_objects);
    Ok(GrownTree {
        one_hot_splits: Vec::new(),
        splits: chosen,
        leaf_of,
        ctr_splits: Vec::new(),
        level_kinds: Vec::new(),
        step_nodes: Vec::new(),
        node_id_to_leaf_id: Vec::new(),
        region_directions: Vec::new(),
        region_one_hot: Vec::new(),
    })
}

// ===========================================================================
// ORD-05 CTR-feature scoring in the oblivious search (the STRUCTURE half)
// ===========================================================================
//
// The CTR-aware oblivious search enumerates, at each level, BOTH the float
// candidates (the existing `select_level_plain` order, unchanged) AND — for each
// materialized `CtrFeatureColumn` — one candidate per CTR border (the value test
// `ctr_bin > border`, borders `0..ctr_border_count`). Every candidate is scored
// with the SAME `l2_split_score` over `reduce_leaf_stats` the float path uses (no
// forked scoring math). The fixed candidate-iteration order is FLOAT-then-CTR
// (upstream enumerates float features, THEN AddTreeCtrs), and the strict
// first-wins (`> best`) tie-break is reused verbatim (Pitfall 1).
//
// A winning CTR split is recorded as a `CtrSplitSpec` carrying the chosen
// CTR-value border + the column's prior num/denom PAIR; `GrownTree.level_kinds`
// records which level each split occupies so the forward-bit leaf index assigns
// CTR bits (`ctr_bin > border`) and float bits in the correct level order.
//
// IMPORTANT: this search computes the STRUCTURE only. The `grown.leaf_of` it
// returns is the structure partition over the IDENTITY-fold CTR column; Plan
// 05-13 Task 2 REPLACES the leaf_of used for leaf VALUES with the averaging-fold
// partition (boosting.rs), driven by the chosen `ctr_splits` + `level_kinds`.

/// A unified candidate split in the CTR-aware oblivious search: a float
/// `value > border` ([`Split`]) or a CTR `ctr_bin > border` over one materialized
/// [`crate::ctr::CtrFeatureColumn`] (identified by its index into the supplied
/// column slice). Used only inside [`greedy_tensor_search_oblivious_with_ctr`].
#[derive(Debug, Clone, Copy, PartialEq)]
enum CtrAwareSplit {
    /// A float threshold split.
    Float(Split),
    /// A CTR split: the column index and the CTR-value border (`ctr_bin > border`).
    Ctr { col: usize, border: f64 },
}

/// Whether object `obj` passes the [`CtrAwareSplit`] given the materialized CTR
/// columns. A float split delegates to [`FeatureMatrix::passes_float`]; a CTR
/// split tests `ctr_bin > border` over the column's quantized `bins` (the
/// forward-bit CTR test). Out-of-range indices return `false` defensively.
fn passes_ctr_aware(
    matrix: &FeatureMatrix,
    ctr_features: &[crate::ctr::CtrFeatureColumn],
    split: &CtrAwareSplit,
    obj: usize,
) -> bool {
    match split {
        CtrAwareSplit::Float(s) => matrix.passes_float(s.feature, obj, s.border),
        CtrAwareSplit::Ctr { col, border } => ctr_features
            .get(*col)
            .and_then(|c| c.bins.get(obj))
            .is_some_and(|&bin| f64::from(bin) > *border),
    }
}

/// Assign every object to a leaf given the chosen [`CtrAwareSplit`] list (float or
/// CTR, forward bit order). The ORD-05 structure path.
fn assign_leaves_ctr_aware(
    matrix: &FeatureMatrix,
    ctr_features: &[crate::ctr::CtrFeatureColumn],
    splits: &[CtrAwareSplit],
    n_objects: usize,
) -> Vec<usize> {
    (0..n_objects)
        .map(|obj| {
            let passes: Vec<bool> = splits
                .iter()
                .map(|s| passes_ctr_aware(matrix, ctr_features, s, obj))
                .collect();
            leaf_index(&passes)
        })
        .collect()
}

/// Build the ONE per-level [`BucketHistogram`] the CTR-aware level search scores
/// every candidate from — over the CURRENT partition (`chosen`) and the UNION of
/// the FLOAT feature columns (bins via [`bin_of`] over `feature_borders`) AND the
/// materialized CTR bin columns ([`crate::ctr::CtrFeatureColumn::bins`], the
/// integer CTR bins fed DIRECTLY as their own histogram bin — the `ctr_bin > b`
/// test is the same prefix-scan boundary as a float `bins > b`, RESEARCH
/// §Coverage / Pitfall 4). This replaces the per-candidate `assign_leaves_ctr_aware`
/// + `reduce_leaf_stats` full-dataset rescan (PERF-02): the `O(n)` binning +
/// ordered reduction is paid ONCE per level, then every candidate comes from an
/// `O(n_bins)` prefix scan ([`score_candidate_ctr_aware`]).
///
/// The combined histogram lays the float features first (indices `0..n_float`,
/// matching [`FeatureMatrix::n_features`]) then the CTR columns
/// (`n_float + col`), so a float candidate scans feature `feature` and a CTR
/// candidate on column `col` scans feature `n_float + col`. The partition is the
/// SAME [`assign_leaves_ctr_aware`] forward-bit leaf ORDER the once-per-tree final
/// assignment uses, so the scan's `[false, true]` children land in byte-for-byte
/// the leaf ORDER `reduce_leaf_stats(assign_leaves_ctr_aware(chosen ++ candidate))`
/// produced; the FALSE-side stats are bit-identical while the TRUE-side stats are
/// ≤1e-5 oracle-equivalent (the `total − prefix` scan complement, 21-06). The CTR
/// path scores single-dimension der1 (`approx_dim == 1`, the
/// `reduce_leaf_stats` + `split_score` scalar contract) so the histogram carries
/// one delta channel + one shared weight channel.
///
/// `leaf_of` is the CALLER-precomputed [`assign_leaves_ctr_aware`] partition over
/// the FULL `chosen` (the current tree's live partition) — the caller
/// ([`select_level_ctr_aware`]) already needs this same partition for
/// [`max_bucket_count_with_phantom`], so it is computed exactly ONCE per level and
/// threaded through here rather than recomputed.
#[allow(clippy::too_many_arguments)]
fn build_ctr_aware_histogram(
    matrix: &FeatureMatrix,
    ctr_features: &[crate::ctr::CtrFeatureColumn],
    ctr_border_count: usize,
    chosen: &[CtrAwareSplit],
    der1: &[f64],
    weight: &[f64],
    n_objects: usize,
    leaf_of: &[usize],
) -> BucketHistogram {
    let n_float = matrix.n_features();
    let n_ctr = ctr_features.len();
    let n_features = n_float + n_ctr;
    let approx_dim = 1usize;

    // Global bin width across BOTH kinds of feature. Float feature `f` needs
    // `n_borders(f) + 1` bins. A CTR column needs enough bins for (a) its highest
    // actual bin value and (b) the scan's highest border index `ctr_border_count - 1`
    // (the `.get(0..=border)` false-side slice must stay in range even when no
    // object reaches that bin) — `ctr_border_count + 1` bounds both since CTR bins
    // live in `[0, ctr_border_count]`. Extra empty upper bins contribute `0.0` and
    // are inert (they only widen the scan, never change a sum — Pitfall 4).
    let float_max = (0..n_float)
        .map(|f| matrix.feature_borders.get(f).map_or(0, Vec::len) + 1)
        .max()
        .unwrap_or(0);
    let ctr_actual = ctr_features
        .iter()
        .flat_map(|c| c.bins.iter().copied())
        .max()
        .map_or(0usize, |m| m as usize + 1);
    let ctr_max = if n_ctr > 0 {
        ctr_actual.max(ctr_border_count + 1)
    } else {
        0
    };
    let n_bins = float_max.max(ctr_max).max(1);

    // Feature-major quantized bins: float columns via `bin_of`, then the CTR
    // columns' integer bins fed DIRECTLY (bin == ctr bin value).
    let mut bins = vec![0u32; n_features.saturating_mul(n_objects)];
    for f in 0..n_float {
        let borders = matrix.feature_borders.get(f).map_or(&[][..], Vec::as_slice);
        let col = matrix.feature_values.get(f).map_or(&[][..], Vec::as_slice);
        for obj in 0..n_objects {
            let v = col.get(obj).copied().unwrap_or(0.0);
            if let Some(slot) = bins.get_mut(f * n_objects + obj) {
                *slot = bin_of(borders, v) as u32;
            }
        }
    }
    for c in 0..n_ctr {
        let ctr_bins = ctr_features
            .get(c)
            .map_or(&[][..], |col| col.bins.as_slice());
        let f = n_float + c;
        for obj in 0..n_objects {
            let b = ctr_bins.get(obj).copied().unwrap_or(0);
            if let Some(slot) = bins.get_mut(f * n_objects + obj) {
                *slot = b;
            }
        }
    }

    // The current partition (chosen splits), forward-bit leaf order — the SAME
    // partition `assign_leaves_ctr_aware` yields, so the scan's canonical
    // `[false, true]` leaf order matches the pre-rewrite rescan exactly. Passed
    // in by the caller (see doc comment above) rather than recomputed here.
    let n_leaves = 1usize << chosen.len();
    build_bucket_histogram(
        &bins, der1, weight, leaf_of, n_leaves, n_features, n_bins, approx_dim,
    )
}

/// Score one CTR-aware candidate from the PRE-BUILT per-level histogram (the
/// histogram-backed replacement for the per-candidate `assign_leaves_ctr_aware` +
/// `reduce_leaf_stats` rescan). The candidate is identified by its combined-histogram
/// `hist_feature` (float feature `f`, or `n_float + col` for a CTR column) and
/// `border_index`; an `O(n_bins)` prefix scan
/// ([`scan_border_to_leaf_stats`]) yields the split's `[false, true]` child
/// [`LeafStats`] — `bins <= border` FALSE, `bins > border` TRUE, in byte-for-byte
/// the `reduce_leaf_stats(assign_leaves_ctr_aware(chosen ++ candidate))` leaf ORDER
/// (FALSE stats bit-identical; TRUE stats ≤1e-5 oracle-equivalent via the
/// `total − prefix` scan complement, 21-06) —
/// fed to the UNCHANGED [`split_score`] (`approx_dim == 1`, the same scalar calcer
/// the float path uses; NOT a forked scorer).
fn score_candidate_ctr_aware(
    hist: &BucketHistogram,
    hist_feature: usize,
    border_index: usize,
    scaled_l2: f64,
    score_function: EScoreFunction,
) -> f64 {
    let scan = scan_border_to_leaf_stats(hist, hist_feature, border_index, 1);
    let stats = scan.first().map_or(&[][..], Vec::as_slice);
    split_score(score_function, stats, scaled_l2)
}

/// One level of the CTR-aware UNPERTURBED search: enumerate FLOAT candidates
/// (feature asc, border asc; `AddFloatFeatures`) THEN CTR candidates (column asc,
/// border asc; `AddTreeCtrs`) — one CTR candidate per border `0..ctr_border_count`
/// for each column — score each via the SHARED L2 calcer, and pick the strict
/// first-wins best over that FIXED float-then-CTR order
/// ([`select_best_candidate`] discipline, strict `>`, Pitfall 1). The winning
/// candidate's concrete [`CtrAwareSplit`] is recovered from a vector kept in
/// lockstep with the scores.
/// The `model_size_reg` cat-feature weight for a NEW CTR projection
/// (`GetCatFeatureWeight`, greedy_tensor_search.cpp:925-928):
/// `(1 + count / maxCount)^(-model_size_reg)`. With the default `model_size_reg =
/// 0.5` a projection whose distinct-bucket `count` equals `maxCount` is weighted
/// `2^-0.5 ≈ 0.707`, while a low-cardinality projection is weighted nearer `1.0`.
/// `model_size_reg == 0` ⇒ weight `1.0` (no penalty).
#[must_use]
fn cat_feature_weight(count: usize, max_count: usize, model_size_reg: f64) -> f64 {
    if model_size_reg == 0.0 || max_count == 0 {
        return 1.0;
    }
    let ratio = count as f64 / max_count as f64;
    (1.0 + ratio).powf(-model_size_reg)
}

/// The MULTIPLICATIVE float-feature gain weight (`GetSplitFeatureWeight`,
/// greedy_tensor_search.cpp:980-988; the float-feature analogue of
/// [`cat_feature_weight`], FEAT-04). A split on float feature `feature` scales its
/// candidate gain by `feature_weights[feature]`. An out-of-range index (including
/// the EMPTY default vector) falls back to `1.0` — a no-op multiplier that leaves
/// the candidate score byte-identical to the pre-6.6 path (D-6.6-05). Access via
/// `.get(..).copied()` (no `indexing_slicing`, no panic — T-06.6-01).
#[must_use]
pub fn feature_weight(feature: usize, feature_weights: &[f64]) -> f64 {
    feature_weights.get(feature).copied().unwrap_or(1.0)
}

/// The FEAT-04 feature-penalty context threaded through the plain oblivious search
/// (`SelectBestCandidate` multiplicative weight + the `PenalizeBestSplits`
/// subtractive pass, `feature_penalties_calcer.cpp:191-205`). A `None` context (or
/// one whose vectors are all empty) leaves every candidate score numerically
/// untouched, so the default oblivious path is byte-identical (D-6.6-05). Each
/// vector is indexed by FLOAT feature id via `.get(..)` (no panic — T-06.6-01).
pub struct FeaturePenalties<'a> {
    /// MULTIPLICATIVE per-feature gain weights (`feature_weights`); empty ⇒ `1.0`
    /// per feature.
    pub feature_weights: &'a [f64],
    /// SUBTRACTIVE per-feature first-use penalties (`first_feature_use_penalties`);
    /// applied (× `penalties_coefficient`) only while the feature is unused. Empty
    /// ⇒ `0.0`.
    pub first_feature_use_penalties: &'a [f64],
    /// SUBTRACTIVE per-feature per-object penalties (`per_object_feature_penalties`);
    /// applied (× `penalties_coefficient` × `unused_doc_count`) only while the
    /// feature is globally unused on the symmetric path. Empty ⇒ `0.0`.
    pub per_object_feature_penalties: &'a [f64],
    /// The shared penalty scaling coefficient (`penalties_coefficient`).
    pub penalties_coefficient: f64,
    /// Per-FLOAT-feature "already used anywhere in the model built so far" flags
    /// (`used_features[f] == true` ⇒ feature `f` has been split on by a prior tree
    /// in this boosting run). Drives the "only when unused" gate of BOTH subtractive
    /// penalties (`feature_penalties_calcer.cpp` — the penalty fires until the
    /// feature first becomes used). An out-of-range index reads as unused (`false`).
    pub used_features: &'a [bool],
    /// The whole-fold object count used as the per-object penalty's `unused_doc_count`
    /// on the symmetric path (RESEARCH Pitfall 6 — the per-object term counts EVERY
    /// document when the feature is globally unused).
    pub doc_count: usize,
}

impl FeaturePenalties<'_> {
    /// `true` when every penalty knob is at its no-op default (all vectors empty),
    /// so the search can skip the penalty arithmetic and stay byte-identical to the
    /// pre-6.6 path (D-6.6-05 — gate on the param being non-empty, mirroring the
    /// `has_ctr` discriminator discipline).
    #[must_use]
    fn is_noop(&self) -> bool {
        self.feature_weights.is_empty()
            && self.first_feature_use_penalties.is_empty()
            && self.per_object_feature_penalties.is_empty()
    }

    /// Apply the FEAT-04 penalties to one candidate's `raw_score` for float feature
    /// `feature`, returning the penalized score. Transcribes the two upstream
    /// insertion points (RESEARCH "Penalty application"):
    ///
    /// 1. MULTIPLICATIVE on the gain (`gain *= GetSplitFeatureWeight(...)`,
    ///    greedy_tensor_search.cpp:980-988). With `scoreBeforeSplit` constant across
    ///    a level and no other feature weights, the candidate `raw_score` is the
    ///    pre-gain quantity the strict-`>` argmax ranks; scaling it by the
    ///    feature weight matches the upstream gain scaling.
    /// 2. SUBTRACTIVE first-use + per-object (`score -= ... × penalties_coefficient`,
    ///    feature_penalties_calcer.cpp:191-205), each fired ONLY while the feature is
    ///    unused so far. The per-object term multiplies by the whole-fold
    ///    `doc_count` (symmetric path, RESEARCH Pitfall 6).
    ///
    /// All sums route through [`cb_core::sum_f64`] (D-08); the per-object product is
    /// a single multiply (no reduction). Empty vectors ⇒ identity (`1.0` / `0.0`).
    #[must_use]
    fn penalize(&self, feature: usize, raw_score: f64) -> f64 {
        // (1) Multiplicative feature weight on the (pre-gain) candidate score.
        let weighted = raw_score * feature_weight(feature, self.feature_weights);

        // (2) Subtractive penalties — only while the feature is globally unused.
        let already_used = self.used_features.get(feature).copied().unwrap_or(false);
        if already_used {
            return weighted;
        }
        let first_use = self
            .first_feature_use_penalties
            .get(feature)
            .copied()
            .unwrap_or(0.0);
        let per_object = self
            .per_object_feature_penalties
            .get(feature)
            .copied()
            .unwrap_or(0.0);
        // first_use * coeff  +  per_object * coeff * unused_doc_count.
        let first_use_term = first_use * self.penalties_coefficient;
        let per_object_term = per_object * self.penalties_coefficient * self.doc_count as f64;
        // Deterministic-order accumulation of the subtracted terms (D-08).
        let subtracted = cb_core::sum_f64(&[first_use_term, per_object_term]);
        weighted - subtracted
    }
}

/// Whether a combination (`>= 2`-feature) CTR projection is eligible to be
/// scored at the CURRENT level, given the tree's already-chosen CTR
/// projections (ORD-06-01/02, `AddTreeCtrs`, `greedy_tensor_search.cpp:503-568`,
/// `v1.2.10`). Mirrors upstream's `seenProj`/`baseProj.IsEmpty()` gate, restricted
/// to this codebase's categorical-only [`crate::TProjection`] (SPEC.md §1
/// "Codebase-specific simplification" — upstream's `binAndOneHotFeaturesTree`
/// half of `seenProj` would only ever license a MIXED float+cat projection,
/// which this codebase's purely-categorical `TProjection` cannot represent; only
/// the `GetUsedCtrs()` half — already-chosen `Ctr` splits' projections — is
/// relevant here).
///
/// A SIMPLE (single-feature) projection is ALWAYS eligible — this predicate is
/// never called for one (callers guard on `projection.is_combination()` first).
/// A COMBINATION projection `p` is eligible iff `used_projections` contains some
/// projection `q` such that `q`'s cat-feature set is a SUBSET of `p`'s with
/// EXACTLY one fewer member (`p` is `q` extended by exactly one feature) —
/// mirroring `AddTreeCtrs`'s `proj.AddCatFeature(...)` one-at-a-time extension.
/// Returns `false` for EVERY combination whenever `used_projections` is empty
/// (tree root, or a tree so far containing only `Float` splits — no `Ctr` split
/// chosen yet), exactly mirroring upstream's `baseProj.IsEmpty()` root-level
/// skip.
#[must_use]
fn combination_ctr_eligible(
    projection: &crate::TProjection,
    used_projections: &[&crate::TProjection],
) -> bool {
    let members = projection.cat_features();
    used_projections.iter().any(|q| {
        let q_members = q.cat_features();
        q_members.len() + 1 == members.len() && q_members.iter().all(|m| members.contains(m))
    })
}

/// The `model_size_reg` cat-feature-weight penalty's `max_bucket_count` input
/// (`CalcMaxFeatureValueCount`, `greedy_tensor_search.cpp:1097-1115`), SCOPED to
/// the per-level ELIGIBLE candidate set (ORD-06-04, a plan-checker CRITICAL
/// finding): upstream computes this max over `candidatesContexts` — the CURRENT
/// LEVEL's already-`AddTreeCtrs`-gated candidate list — never over an ineligible
/// combination's bucket count. A SIMPLE column is always eligible (unconditional,
/// `AddSimpleCtrs`); a COMBINATION column is eligible under the SAME
/// [`combination_ctr_eligible`] rule ORD-06-03 applies to `scored`, so both gates
/// stay in lockstep (no separately-maintained copy of the eligibility rule).
/// Falls back to `1` when the eligible set is empty (the pre-existing
/// `.unwrap_or(1).max(1)` guard, preserved unchanged).
#[must_use]
fn eligible_max_bucket_count(
    ctr_features: &[crate::ctr::CtrFeatureColumn],
    used_projections: &[&crate::TProjection],
) -> usize {
    ctr_features
        .iter()
        .filter(|c| {
            c.projection.is_simple() || combination_ctr_eligible(&c.projection, used_projections)
        })
        .map(|c| c.bucket_count)
        .max()
        .unwrap_or(1)
        .max(1)
}

/// ORD-07-01: the number of DISTINCT `(current-partition-leaf, cat-value)` pairs
/// actually observed in the learn sample, for ONE CTR-eligible categorical
/// feature, given the tree's CURRENT partition. Mirrors upstream's
/// `binAndOneHotFeaturesTree`-derived phantom projection (`AddTreeCtrs`,
/// `greedy_tensor_search.cpp:517-522` builds this base; `CalcMaxFeatureValueCount`,
/// `:1097-1115` consumes its bucket count) — this projection is NEVER itself a
/// scoreable candidate in this codebase (categorical-only `TProjection`, ORD-06's
/// simplification), it exists ONLY to correctly size `max_bucket_count`.
///
/// `leaf_of` is the per-object partition assignment over the chosen `Float`
/// splits ONLY ([`assign_leaves_ctr_aware`] restricted to `CtrAwareSplit::Float`
/// entries — see [`max_bucket_count_with_phantom`]'s doc comment for why `Ctr`
/// splits must NOT contribute a bit here); `cat_bucket` is the per-object
/// [`cb_data::perfect_hash_bins`] bucket index for ONE CTR-eligible cat feature
/// (raw categorical identity, NOT an online-CTR value). A length mismatch
/// degrades to the shorter length via `.zip` — never panics, never indexes.
#[must_use]
fn phantom_mixed_bucket_count(leaf_of: &[usize], cat_bucket: &[u32]) -> usize {
    leaf_of
        .iter()
        .zip(cat_bucket.iter())
        .map(|(&leaf, &bucket)| (leaf, bucket))
        .collect::<std::collections::HashSet<_>>()
        .len()
}

/// ORD-07-02: whether the [`phantom_mixed_bucket_count`] contribution applies at
/// all at this level — `true` iff `chosen` contains `>= 1` [`CtrAwareSplit::Float`]
/// entry. Mirrors `binAndOneHotFeaturesTree`'s non-empty condition
/// (`greedy_tensor_search.cpp:517-522`): `binAndOneHotFeaturesTree.BinFeatures =
/// currentTree.GetBinFeatures()` is built and inserted into `seenProj`
/// UNCONDITIONALLY, independent of whether any `Ctr` split has ALSO been chosen —
/// so this gate depends ONLY on chosen Float (and one-hot) splits, never on
/// `Ctr` splits, and is independent of / additive to ORD-06-04's
/// `combination_ctr_eligible` gating.
#[must_use]
fn phantom_bucket_gate(chosen: &[CtrAwareSplit]) -> bool {
    chosen.iter().any(|s| matches!(s, CtrAwareSplit::Float(_)))
}

/// ORD-07-03: SPEC.md §4's combined `max_bucket_count` — ORD-06-04's per-level
/// ELIGIBLE-candidate maximum (`eligible_max`, computed by the caller via
/// [`eligible_max_bucket_count`], UNCHANGED), `.max`-combined with ORD-07's
/// phantom mixed float-partition + categorical-feature contribution
/// ([`phantom_mixed_bucket_count`], gated by [`phantom_bucket_gate`]) — a single
/// outer `.max(...)` over the two INDEPENDENT contributions to the SAME final
/// value, matching upstream's `CalcMaxFeatureValueCount`
/// (`greedy_tensor_search.cpp:1097-1115`).
///
/// `cat_eligible_buckets` is one raw per-object [`cb_data::perfect_hash_bins`]
/// column per CTR-eligible categorical feature (may be empty when no cat
/// features are eligible, e.g. the numeric-only training path — the `.max()`
/// over an empty iterator then contributes `0`, a correct no-op).
///
/// The phantom partition MUST be built from ONLY the chosen `Float` splits, not
/// the full `chosen` (which may also contain `Ctr` splits) — upstream's
/// `binAndOneHotFeaturesTree.BinFeatures` is `currentTree.GetBinFeatures()`
/// (`greedy_tensor_search.cpp:517-522`), which is the chosen Float/one-hot split
/// list ONLY; a `Ctr` split chosen earlier in the SAME tree never contributes a
/// bit to this partition. `chosen_leaf_of` is the caller's ALREADY-COMPUTED
/// [`assign_leaves_ctr_aware`] partition over the FULL `chosen` (needed anyway
/// for the level's histogram, see [`build_ctr_aware_histogram`]); when `chosen`
/// contains no `Ctr` split (the common case before the tree's first `Ctr` split
/// is chosen), the Float-only partition IS `chosen_leaf_of` byte-for-byte, so it
/// is reused directly instead of a second, redundant
/// [`assign_leaves_ctr_aware`] pass. Only when `chosen` actually mixes `Float`
/// and `Ctr` splits is a second, narrower pass over the Float-only subset paid.
#[allow(clippy::too_many_arguments)]
fn max_bucket_count_with_phantom(
    matrix: &FeatureMatrix,
    ctr_features: &[crate::ctr::CtrFeatureColumn],
    chosen: &[CtrAwareSplit],
    n_objects: usize,
    eligible_max: usize,
    cat_eligible_buckets: &[Vec<u32>],
    chosen_leaf_of: &[usize],
) -> usize {
    let phantom_max = if phantom_bucket_gate(chosen) {
        let float_chosen: Vec<CtrAwareSplit> = chosen
            .iter()
            .copied()
            .filter(|s| matches!(s, CtrAwareSplit::Float(_)))
            .collect();
        let computed_leaf_of;
        let leaf_of: &[usize] = if float_chosen.len() == chosen.len() {
            chosen_leaf_of
        } else {
            computed_leaf_of =
                assign_leaves_ctr_aware(matrix, ctr_features, &float_chosen, n_objects);
            &computed_leaf_of
        };
        cat_eligible_buckets
            .iter()
            .map(|buckets| phantom_mixed_bucket_count(leaf_of, buckets))
            .max()
            .unwrap_or(0)
    } else {
        0
    };
    eligible_max.max(phantom_max).max(1)
}

#[allow(clippy::too_many_arguments)]
fn select_level_ctr_aware(
    matrix: &FeatureMatrix,
    ctr_features: &[crate::ctr::CtrFeatureColumn],
    ctr_border_count: usize,
    chosen: &[CtrAwareSplit],
    der1: &[f64],
    weight: &[f64],
    scaled_l2: f64,
    n_objects: usize,
    model_size_reg: f64,
    score_function: EScoreFunction,
    cat_eligible_buckets: &[Vec<u32>],
    used_ctr_splits: &[(i8, crate::TProjection)],
) -> CbResult<CtrAwareSplit> {
    let mut scored: Vec<(CtrAwareSplit, f64)> = Vec::new();

    // Build the ONE per-level combined float+CTR histogram over the current
    // partition; every candidate below is then scored by an `O(n_bins)` prefix
    // scan of it (PERF-02 — no per-candidate dataset rescan). The candidate
    // ENUMERATION ORDER, the `cat_feature_weight` insertion point, and the strict
    // `>` first-wins tie-break are byte-for-byte unchanged.
    let n_float = matrix.n_features();
    // Computed ONCE per level and shared by `build_ctr_aware_histogram` (the
    // current tree's live partition, needed for scoring) and, when relevant,
    // `max_bucket_count_with_phantom` (which reuses it directly whenever
    // `chosen` is Float-only — see that function's doc comment).
    let leaf_of = assign_leaves_ctr_aware(matrix, ctr_features, chosen, n_objects);
    let hist = build_ctr_aware_histogram(
        matrix,
        ctr_features,
        ctr_border_count,
        chosen,
        der1,
        weight,
        n_objects,
        &leaf_of,
    );

    // FLOAT candidates first (AddFloatFeatures), feature asc / border asc.
    for feature in 0..n_float {
        let borders = matrix
            .feature_borders
            .get(feature)
            .map_or(&[][..], Vec::as_slice);
        for (border_index, &border) in borders.iter().enumerate() {
            let split = CtrAwareSplit::Float(Split { feature, border });
            let score =
                score_candidate_ctr_aware(&hist, feature, border_index, scaled_l2, score_function);
            scored.push((split, score));
        }
    }

    // ORD-06-04: `used_projections` must be computed BEFORE `max_bucket_count`,
    // since the latter's eligibility filter (below) consumes it — the SAME
    // "already-chosen `Ctr` split projections" set ORD-06-03's `scored` guard
    // uses.
    let used_projections: Vec<&crate::TProjection> = chosen
        .iter()
        .filter_map(|s| match s {
            CtrAwareSplit::Ctr { col, .. } => ctr_features.get(*col).map(|c| &c.projection),
            CtrAwareSplit::Float(_) => None,
        })
        .collect();

    // The `model_size_reg` cat-feature-weight penalty inputs (GetCatFeatureWeight,
    // greedy_tensor_search.cpp:908-932 + CalcMaxFeatureValueCount:1070-1088):
    //   * `max_bucket_count` = max distinct-bucket count over the per-level
    //     ELIGIBLE CTR candidate columns ONLY (ORD-06-04 — `CalcMaxFeatureValueCount`
    //     iterates `candidatesContexts`, the CURRENT LEVEL's already-`AddTreeCtrs`-
    //     gated list, never an ineligible combination's bucket count) — ADDITIVELY
    //     combined (ORD-07-03) with the phantom mixed float-partition +
    //     categorical-feature projection's bucket count upstream's
    //     `CalcMaxFeatureValueCount` ALSO includes once the tree has chosen `>= 1`
    //     Float split (`AddTreeCtrs`'s unconditional `binAndOneHotFeaturesTree`),
    //     via a single outer `.max(...)` — see `max_bucket_count_with_phantom`.
    //   * a projection ALREADY split in this tree (`chosen`) is exempt (weight 1.0)
    //     — the penalty only down-weights NEW projections, so a second border on an
    //     already-used simple CTR is never penalized while a new combination CTR is.
    let eligible_max = eligible_max_bucket_count(ctr_features, &used_projections);
    let max_bucket_count = max_bucket_count_with_phantom(
        matrix,
        ctr_features,
        chosen,
        n_objects,
        eligible_max,
        cat_eligible_buckets,
        &leaf_of,
    );

    // CTR candidates next (AddTreeCtrs), column asc / border asc. One candidate per
    // CTR-value border in `0..ctr_border_count`; the `ctr_bin > border` test
    // borders are the integer bucket thresholds the materialized `bins` are
    // quantized into (a border `b` ⇔ bucket > `b`, i.e. bucket ≥ `b + 1`).
    for col in 0..ctr_features.len() {
        // ORD-06-03: a COMBINATION (multi-feature) projection is only eligible at
        // this level if it extends an ALREADY-CHOSEN `Ctr` split's projection by
        // exactly one more feature (`AddTreeCtrs`'s `seenProj`/`baseProj.IsEmpty()`
        // gate, greedy_tensor_search.cpp:503-568). Skip an ineligible combination
        // BEFORE any scoring work (`cat_feature_weight`/`score_candidate_ctr_aware`)
        // — never even considered, matching upstream semantics. SIMPLE (single-
        // feature) columns are unaffected (`AddSimpleCtrs`, unconditional every
        // level).
        let ineligible_combination = ctr_features.get(col).is_some_and(|column| {
            column.projection.is_combination()
                && !combination_ctr_eligible(&column.projection, &used_projections)
        });
        if ineligible_combination {
            continue;
        }
        // The cat-feature weight for this column's `(ctr_type, projection)`
        // (`GetCatFeatureWeight`, greedy_tensor_search.cpp:926-950): `1.0` once
        // the pair is in `UsedCtrSplits`, else
        // `(1 + count/maxCount)^(-model_size_reg)`.
        //
        // `UsedCtrSplits` is MODEL-LIFETIME state, not per-tree
        // (`TLearnProgress::UsedCtrSplits`, learn_context.h:108, inserted by
        // `ProcessCtrSplit` the moment a level chooses a CTR split,
        // greedy_tensor_search.cpp:1126). The penalty exists to discourage
        // GROWING the model's CTR table set; re-splitting a projection any
        // LATER tree already baked is free. Membership is therefore the union
        // of the trainer-supplied persistent set (`used_ctr_splits` — every
        // `(ctr_type, projection)` chosen by ANY previous tree) and this tree's
        // own already-chosen levels (`chosen` — upstream's within-tree inserts,
        // which land in the set before the next level scores). Keying on the
        // projection alone (the pre-fix behavior, and per-tree only) kept the
        // penalty active forever, so an already-used projection's score stayed
        // ~`weight×` too low from tree 1 on — at iteration scale that flipped
        // the greedy winner (the `ctr_borders_multiprior` 20-iteration
        // localization, 2026-08-03).
        let cat_weight = match ctr_features.get(col) {
            Some(column) => {
                let used_in_model = used_ctr_splits
                    .iter()
                    .any(|(t, p)| *t == column.ctr_type && *p == column.projection);
                let used_in_tree = chosen.iter().any(|s| match s {
                    CtrAwareSplit::Ctr { col: c, .. } => ctr_features.get(*c).is_some_and(|cc| {
                        cc.ctr_type == column.ctr_type && cc.projection == column.projection
                    }),
                    CtrAwareSplit::Float(_) => false,
                });
                if used_in_model || used_in_tree {
                    1.0
                } else {
                    cat_feature_weight(column.bucket_count, max_bucket_count, model_size_reg)
                }
            }
            None => 1.0,
        };
        // The CTR column occupies combined-histogram feature index `n_float + col`;
        // border `border_idx` scans the `ctr_bin > border_idx` boundary directly.
        let hist_feature = n_float + col;
        for border_idx in 0..ctr_border_count {
            let border = border_idx as f64;
            let split = CtrAwareSplit::Ctr { col, border };
            let score = cat_weight
                * score_candidate_ctr_aware(
                    &hist,
                    hist_feature,
                    border_idx,
                    scaled_l2,
                    score_function,
                );
            scored.push((split, score));
        }
    }

    // Strict first-wins over the FIXED float-then-CTR enumeration order, identical
    // to `select_best_candidate` (strict `>`, NOT `>=`; Pitfall 1).
    let mut best: Option<CtrAwareSplit> = None;
    let mut best_score = MINIMAL_SCORE;
    for &(split, score) in &scored {
        if score > best_score {
            best_score = score;
            best = Some(split);
        }
    }
    best.ok_or_else(|| {
        CbError::Degenerate(
            "no candidate split available (no float border and no CTR candidate)".to_owned(),
        )
    })
}

/// Grow one oblivious tree of depth `depth` over the FLOAT + CTR candidate set
/// (ORD-05 / D-05, the STRUCTURE half), with the strict first-wins greedy search.
///
/// At each level `0..depth`, both the float candidates (`select_level_plain`
/// order, unchanged) and — for each materialized [`crate::ctr::CtrFeatureColumn`]
/// — one candidate per CTR border `0..ctr_border_count` (the `ctr_bin > border`
/// test) are scored with the SHARED [`l2_split_score`]/[`reduce_leaf_stats`], and
/// the strict first-wins (`> best`) winner over the FIXED FLOAT-then-CTR order is
/// chosen. A winning CTR split is recorded as a [`CtrSplitSpec`] (carrying the
/// chosen CTR-value border + the column's prior num/denom PAIR + projection +
/// ctr_type); `GrownTree.level_kinds` records each level's kind so the forward-bit
/// leaf index assigns CTR bits and float bits in the correct level order.
///
/// `ctr_features` are the SELECTED-learning-fold materialized CTR columns
/// (structure search); each chosen `CtrSplitSpec`'s `target_border_idx` — the
/// Buckets per-class numerator selector — comes from the winning COLUMN
/// (`CtrFeatureColumn.target_border_idx`, E16 / SPEC-CTRT-12), exactly like its
/// `ctr_type` and prior pair. There is no whole-tree index parameter.
/// `cat_eligible_buckets` (ORD-07) is one raw per-object
/// [`cb_data::perfect_hash_bins`] column per CTR-eligible categorical feature —
/// the phantom mixed float-partition + categorical-feature projection's bucket
/// count that upstream's `CalcMaxFeatureValueCount`
/// (`greedy_tensor_search.cpp:1097-1115`) folds into `max_bucket_count` once the
/// tree has chosen `>= 1` Float split, EVEN THOUGH this codebase's
/// categorical-only `TProjection` never scores that mixed projection itself as a
/// candidate (ORD-06's simplification). Pass `&[]` when no cat features are
/// CTR-eligible (e.g. the numeric-only training path) — a correct, provable
/// no-op.
///
/// IMPORTANT — this computes the STRUCTURE only. `grown.leaf_of` is the structure
/// partition; Plan 05-13 Task 2 REASSIGNS leaf_of over the averaging-fold CTR
/// column (boosting.rs) using `grown.ctr_splits` + `grown.level_kinds` for
/// LEAF-VALUE estimation. When `ctr_features` is empty this is the plain float
/// search (byte-identical structure to `greedy_tensor_search_oblivious`), with
/// empty `ctr_splits` / `level_kinds`.
///
/// # Errors
/// - [`CbError::DepthExceeded`] if `depth > MAX_DEPTH` (before allocation).
/// - [`CbError::Degenerate`] if a level has no candidate split at all.
#[allow(clippy::too_many_arguments)]
/// Convert a chosen CTR **bin index** into the **value-space** threshold the
/// model persists (SPEC-CTRB-01, BUG-CTRB).
///
/// The structure search enumerates candidates as integer bin indices and tests
/// `bin > b` (`passes_ctr_aware`, this file). Every consumer of the PERSISTED
/// border instead tests `ctr_value > border` against the SCALED CTR value
/// (`cb_model::passes_ctr_split`, apply.rs:189). Upstream CatBoost bridges the
/// two with `(b + 1) - 2^-20`, so that `ctr_value > border` reproduces
/// `trunc(ctr_value) > b` for every value the quantizer can produce.
///
/// Computed in `f32` and widened once: the `.cbm` codec narrows `Borders` to
/// `f32` on save and widens via `f64::from` on load, so the value must be an
/// `f32` fixed point. Computing in `f64` and narrowing on save would not be.
/// That codec requirement — NOT any claim of general correctness — is why this
/// is `f32`.
///
/// # DOMAIN: `bin_border <= 15`
///
/// Two properties must hold together:
///   1. strict interval:  `bin_border < result < bin_border + 1`
///   2. f32 fixed point:  `f64::from(result as f32) == result`
///
/// They hold together ONLY while `bin_border + 1` has an f32 ulp `<= 2^-20`,
/// i.e. `bin_border <= 15`. At `bin_border == 16` the f32 subtraction rounds to
/// exactly `17.0` and property 1 is LOST; the f64 formulation would instead lose
/// property 2. NEITHER form is correct above 15 — the correct value there is
/// simply not known from any in-repo artifact.
///
/// Reachability guarantee: `ctr_border_count` is not configurable —
/// [`crate::ctr_border_count_default`] returns 15 (boosting.rs:529-531) and is
/// consumed at exactly one site, boosting.rs:3238 — so candidates are
/// `border_idx in 0..15` and `bin_border <= 14`.
///
/// STOP CONDITION: if `ctr_border_count` ever becomes configurable or exceeds
/// 16, this contract breaks and BUG-CTRB reappears at the top of the range. The
/// `b = 16` characterization test in `tree_test.rs` pins that boundary.
///
/// This function is for the PERSISTED border ONLY. `LevelKind::Ctr.border` stays
/// in BIN space — see the comment at its construction site.
pub(crate) fn ctr_bin_border_to_value_space(bin_border: f64) -> f64 {
    f64::from((bin_border as f32 + 1.0) - f32::powi(2.0, -20))
}

pub fn greedy_tensor_search_oblivious_with_ctr(
    matrix: &FeatureMatrix,
    ctr_features: &[crate::ctr::CtrFeatureColumn],
    ctr_border_count: usize,
    der1: &[f64],
    weight: &[f64],
    scaled_l2: f64,
    depth: usize,
    n_objects: usize,
    model_size_reg: f64,
    score_function: EScoreFunction,
    cat_eligible_buckets: &[Vec<u32>],
    used_ctr_splits: &[(i8, crate::TProjection)],
) -> CbResult<GrownTree> {
    check_depth(depth)?;

    let mut chosen: Vec<CtrAwareSplit> = Vec::with_capacity(depth);
    for _level in 0..depth {
        let best = select_level_ctr_aware(
            matrix,
            ctr_features,
            ctr_border_count,
            &chosen,
            der1,
            weight,
            scaled_l2,
            n_objects,
            model_size_reg,
            score_function,
            cat_eligible_buckets,
            used_ctr_splits,
        )?;
        chosen.push(best);
    }

    let leaf_of = assign_leaves_ctr_aware(matrix, ctr_features, &chosen, n_objects);

    // Split the chosen unified splits back into the parallel `splits` / `ctr_splits`
    // vectors, recording each level's kind so the forward-bit leaf index (and Plan
    // 05-13 Task 2's averaging-fold reassignment) can rebuild the partition in
    // level order.
    let mut splits: Vec<Split> = Vec::new();
    let mut ctr_splits: Vec<CtrSplitSpec> = Vec::new();
    let mut level_kinds: Vec<LevelKind> = Vec::with_capacity(chosen.len());
    for split in &chosen {
        match split {
            CtrAwareSplit::Float(s) => {
                level_kinds.push(LevelKind::Float(splits.len()));
                splits.push(*s);
            }
            CtrAwareSplit::Ctr { col, border } => {
                // Recover the projection / prior PAIR / ctr_type from the winning
                // column; the chosen CTR-value border is the structure threshold
                // (Plan 05-14 reconciles Scale/Shift so apply compares in the same
                // space). A missing column index is a degenerate internal error.
                let column = ctr_features.get(*col).ok_or_else(|| {
                    CbError::Degenerate(
                        "ctr search: chosen CTR column index out of range".to_owned(),
                    )
                })?;
                level_kinds.push(LevelKind::Ctr {
                    ctr_idx: ctr_splits.len(),
                    // BIN SPACE — deliberately NOT the value-space conversion
                    // applied to the persisted `CtrSplitSpec.border` below.
                    //
                    // This border is training-only: its sole consumer is
                    // `assign_leaf_of_averaging` (boosting.rs:1926-1938), which
                    // tests `f64::from(bin) > *border` against
                    // `CtrFeatureColumn::bins` (`Vec<u32>`). Because that operand
                    // is an INTEGER, `bin > b` and `bin > (b+1) - 2^-20` are
                    // arithmetically EQUIVALENT here, so converting this line
                    // would change no behavior — it is kept in bin space as a
                    // UNITS contract, matching the unit of the value it is
                    // compared against. Mixing units across these two adjacent,
                    // identically-typed fields is how BUG-CTRB arose.
                    //
                    // Consequence: no runtime test can detect a conversion here.
                    // The guard is the explicit integrality assertion in
                    // tests/ctr_border_space_test.rs (SPEC-CTRB-03).
                    border: *border,
                });
                ctr_splits.push(CtrSplitSpec {
                    projection: column.projection.clone(),
                    ctr_type: column.ctr_type,
                    prior_num: column.prior_num,
                    prior_denom: column.prior_denom,
                    // E16 (SPEC-CTRT-12): the winning COLUMN's own per-class
                    // numerator selector — sourced exactly like `ctr_type` and
                    // the prior pair above. There is no whole-tree fallback;
                    // the value exists in exactly one place,
                    // `CtrFeatureColumn.target_border_idx`.
                    target_border_idx: column.target_border_idx,
                    // VALUE SPACE (SPEC-CTRB-01). The search chose the integer
                    // bin index `*border`; every consumer of the PERSISTED border
                    // — `cb_model::passes_ctr_split` (apply.rs:189), the `.cbm`
                    // codec (cbm.rs:437/601) and upstream CatBoost — compares it
                    // against the SCALED CTR value, where the bin is `trunc(v)`.
                    // Upstream's convention is `(bin + 1) - 2^-20`; every committed
                    // CTR fixture border matches it bit-for-bit.
                    //
                    // Computed in f32 and widened once because the `.cbm` codec
                    // narrows `Borders` to f32 on save and widens via `f64::from`
                    // on load — the value must therefore be an f32 fixed point,
                    // which the f32 form is and the naive f64 form is not.
                    //
                    // DOMAIN: `bin <= 15`. Above that the f32 subtraction rounds
                    // to exactly `bin + 1` and the strict-interval property is
                    // lost. Guaranteed reachable-safe by
                    // `ctr_border_count_default() == 15` (boosting.rs:529-531),
                    // consumed at boosting.rs:3238 — the single, non-configurable
                    // source of `ctr_border_count`.
                    border: ctr_bin_border_to_value_space(*border),
                    // Default Shift/Scale at structure-search time; the train_cat
                    // bake (Plan 05-14) overwrites these on the chosen splits with
                    // the calc_normalization(prior_num)-derived (Shift, Scale).
                    shift: 0.0,
                    scale: 1.0,
                });
            }
        }
    }

    Ok(GrownTree {
        one_hot_splits: Vec::new(),
        splits,
        leaf_of,
        ctr_splits,
        level_kinds,
        step_nodes: Vec::new(),
        node_id_to_leaf_id: Vec::new(),
        region_directions: Vec::new(),
        region_one_hot: Vec::new(),
    })
}

// ===========================================================================
// ORD-04 categorical one-hot tree growth (D-04 isolation path)
// ===========================================================================
//
// The categorical-aware greedy search: identical L2 split math and strict
// first-wins tie-break to the float `select_level_plain` above, but the
// candidate set ALSO includes one-hot `cat_bin == value` splits
// (`AddOneHotFeatures`, greedy_tensor_search.cpp:171-197). It rides the EXISTING
// plain boosting unchanged: NO permutation and NO RNG draws (random_strength=0).
// A one-hot split is structurally a binary feature, so a one-hot-only model is
// the same oblivious tree the float path would grow on the equivalent binary
// columns — the load-bearing D-04 parity property the oracle test locks.

/// The grown categorical oblivious tree: ordered [`AnySplit`] splits (float or
/// one-hot) plus the per-object leaf assignment. The categorical analog of
/// [`GrownTree`].
#[derive(Debug, Clone, PartialEq)]
pub struct GrownOneHotTree {
    /// The `depth` ordered splits (float or one-hot), one per level.
    pub splits: Vec<AnySplit>,
    /// Per-object leaf index (`0..2^depth`), object order.
    pub leaf_of: Vec<usize>,
}

/// The distinct categorical bins present in `column`, in ASCENDING bin order
/// (the one-hot candidate enumeration order, bin asc). Checked access only.
fn distinct_bins_ascending(column: &[u32]) -> Vec<u32> {
    let mut seen: Vec<u32> = Vec::new();
    for &bin in column {
        if !seen.contains(&bin) {
            seen.push(bin);
        }
    }
    seen.sort_unstable();
    seen
}

/// Score one [`AnySplit`] candidate applied across the CURRENT level (the
/// categorical analog of [`score_candidate`]): extend the chosen splits with the
/// candidate, assign leaves ([`assign_leaves_any`]), reduce per-leaf stats
/// ordered, and fold the L2 score.
fn score_candidate_any(
    matrix: &FeatureMatrix,
    chosen: &[AnySplit],
    candidate: AnySplit,
    der1: &[f64],
    weight: &[f64],
    scaled_l2: f64,
    n_objects: usize,
    score_function: EScoreFunction,
) -> f64 {
    let mut splits = chosen.to_vec();
    splits.push(candidate);
    let n_leaves = 1usize << splits.len();
    let leaf_of = assign_leaves_any(matrix, &splits, n_objects);
    let stats: Vec<LeafStats> = reduce_leaf_stats(&leaf_of, der1, weight, n_leaves);
    split_score(score_function, &stats, scaled_l2)
}

/// One level of the categorical UNPERTURBED search: enumerate FLOAT candidates
/// (feature asc, border asc; `AddFloatFeatures`) THEN ONE-HOT candidates
/// (categorical feature asc, bin asc; `AddOneHotFeatures`,
/// `greedy_tensor_search.cpp:171-197`), score each via the L2 calcer, and pick
/// the strict first-wins best over that FIXED order. No RNG draws (the D-04
/// path). The winning candidate's concrete [`AnySplit`] is recovered from a
/// vector kept in lockstep with the scores.
fn select_level_one_hot(
    matrix: &FeatureMatrix,
    chosen: &[AnySplit],
    der1: &[f64],
    weight: &[f64],
    scaled_l2: f64,
    n_objects: usize,
    score_function: EScoreFunction,
) -> CbResult<AnySplit> {
    let mut scored: Vec<(AnySplit, f64)> = Vec::new();

    // FLOAT candidates first (AddFloatFeatures), feature asc / border asc.
    for feature in 0..matrix.n_features() {
        let borders = matrix
            .feature_borders
            .get(feature)
            .map_or(&[][..], Vec::as_slice);
        for &border in borders {
            let split = AnySplit::Float(Split { feature, border });
            let score = score_candidate_any(
                matrix,
                chosen,
                split,
                der1,
                weight,
                scaled_l2,
                n_objects,
                score_function,
            );
            scored.push((split, score));
        }
    }

    // ONE-HOT candidates next (AddOneHotFeatures), categorical feature asc / bin
    // asc. One candidate per distinct learn-set bin (the one-hot expansion); the
    // `crate::candidates` routing already gated which categorical features reach
    // here (`1 < cardinality <= one_hot_max_size`).
    for feature in 0..matrix.n_cat_features() {
        let bins = matrix.cat_bins.get(feature).map_or(&[][..], Vec::as_slice);
        for value in distinct_bins_ascending(bins) {
            let split = AnySplit::OneHot(OneHotSplit { feature, value });
            let score = score_candidate_any(
                matrix,
                chosen,
                split,
                der1,
                weight,
                scaled_l2,
                n_objects,
                score_function,
            );
            scored.push((split, score));
        }
    }

    // Strict first-wins over the FIXED enumeration order (floats then one-hots),
    // identical to `select_best_candidate` (strict `>`, NOT `>=`; Pitfall 1).
    let mut best: Option<AnySplit> = None;
    let mut best_score = MINIMAL_SCORE;
    for &(split, score) in &scored {
        if score > best_score {
            best_score = score;
            best = Some(split);
        }
    }
    best.ok_or_else(|| {
        CbError::Degenerate(
            "no candidate split available (no float border and no one-hot categorical)".to_owned(),
        )
    })
}

/// Grow one oblivious tree of depth `depth` over the FLOAT + ONE-HOT candidate
/// set (ORD-04 / D-04), with the strict first-wins greedy search. Each level
/// selects one [`AnySplit`] (float or one-hot) applied across the whole level;
/// a depth-`d` tree has `d` splits and `2^d` leaves. Rides the EXISTING plain
/// boosting math unchanged — NO permutation, NO RNG draws.
///
/// # Errors
/// - [`CbError::DepthExceeded`] if `depth > MAX_DEPTH` (before allocation).
/// - [`CbError::Degenerate`] if a level has no candidate split at all.
pub fn grow_one_hot_tree(
    matrix: &FeatureMatrix,
    der1: &[f64],
    weight: &[f64],
    scaled_l2: f64,
    depth: usize,
    n_objects: usize,
    score_function: EScoreFunction,
) -> CbResult<GrownOneHotTree> {
    check_depth(depth)?;
    let mut chosen: Vec<AnySplit> = Vec::with_capacity(depth);
    for _level in 0..depth {
        let best = select_level_one_hot(
            matrix,
            &chosen,
            der1,
            weight,
            scaled_l2,
            n_objects,
            score_function,
        )?;
        chosen.push(best);
    }
    let leaf_of = assign_leaves_any(matrix, &chosen, n_objects);
    Ok(GrownOneHotTree {
        splits: chosen,
        leaf_of,
    })
}

// ===========================================================================
// LOSS-04 pairwise split-scoring search (the SPLIT-SELECTION half for
// `*Pairwise` losses — `IsPairwiseScoring`)
// ===========================================================================
//
// # Why a separate split path
//
// `*Pairwise` losses (`PairLogitPairwise`, `YetiRankPairwise`) score candidate
// splits through upstream's dedicated `TPairwiseScoreCalcer` /
// `CalculatePairwiseScore` (`pairwise_scoring.cpp`), NOT the pointwise
// L2/Cosine der histogram the float `select_level_plain` path reuses
// (`greedy_tensor_search.cpp:680-690`:
// `if (IsPairwiseScoring(loss)) scoreCalcer.Reset(new TPairwiseScoreCalcer)`).
// The 06.3-13/14 verification isolated this as the SPLIT divergence cause for
// PairLogitPairwise (upstream f0@1.628 vs cb-train f1@1.816 at tree-0 split 1).
//
// Plan 06.3-15 built the scorer primitive in `cb-compute::pairwise_scoring`
// (`compute_der_sums` + `compute_pair_weight_statistics` +
// `calculate_pairwise_score`); this path WIRES it into the greedy oblivious
// level search. Per candidate float feature: bucket the docs by that feature's
// borders, build the `[leaf][bucket]` der sums + `[leaf][leaf][bucket]`
// pair-weight statistics over the CURRENT leaf assignment and the per-tree
// global competitor pairs, call `calculate_pairwise_score` (one score per
// border), and emit one [`Candidate`] per border. The strict first-wins
// [`select_best_candidate`] tie-break is reused VERBATIM (feature asc, border
// asc; Pitfall 1).
//
// # Regularization
//
// `l2_diag_reg = params.l2_leaf_reg` is the RAW L2
// (`scoring.cpp:809,844`: `l2Regularizer = ObliviousTreeOptions->L2Reg`, passed
// UNSCALED to `CalculatePairwiseScore` — the same RAW l2 the pairwise LEAF path
// uses, NOT the `sumAllWeights`-scaled `scaled_l2` the pointwise path uses).
// `pairwise_bucket_weight_prior_reg = bayesian_matrix_reg` default `0.1`
// (`oblivious_tree_options.cpp:16` `PairwiseNonDiagReg`).

/// The bucket index of a float `value` against ascending `borders`: the number
/// of borders the value is strictly greater than (`value > border`), mirroring
/// upstream's float-feature bin (`bucketCount = borders.len() + 1`,
/// `pairwise_scoring.h:169`). A doc with `bucket > splitId` passes the candidate
/// split at border index `splitId` (consistent with [`FeatureMatrix::passes_float`]).
#[must_use]
fn float_bucket_of(value: f32, borders: &[f64]) -> usize {
    let v = f64::from(value);
    borders.iter().filter(|&&b| v > b).count()
}

/// Flatten the per-tree group competitor adjacency into the GLOBAL
/// `(winner_global, loser_global, weight)` pair list the cb-compute pairwise
/// scorer consumes (`TFlatPairsInfo`). `competitors[winner_local]` lists the
/// losers `winner_local` is preferred over; the group-local indices are lifted
/// to global object indices by adding the group's `begin` offset — the SAME
/// lift `pairwise_leaves::compute_pairwise_weight_sums` performs (group asc,
/// winner asc, competitor order — the parity contract).
#[must_use]
fn flatten_global_pairs(groups: &[GroupSpan]) -> Vec<(usize, usize, f64)> {
    let mut pairs: Vec<(usize, usize, f64)> = Vec::new();
    for group in groups {
        let begin = group.begin;
        for (winner_local, comps) in group.competitors.iter().enumerate() {
            let winner_global = begin + winner_local;
            for competitor in comps {
                let loser_global = begin + competitor.id;
                pairs.push((winner_global, loser_global, competitor.weight));
            }
        }
    }
    pairs
}

/// Score every candidate (feature, border) for ONE level via the pairwise
/// scorer and return the per-border scores keyed by feature
/// (`CalculatePairwiseScore`, `pairwise_scoring.cpp:140-232`, `OneFeature`).
///
/// For each candidate float feature, bucket the docs against the feature's
/// borders (`bucket_count = borders.len() + 1`), build the `[leaf][bucket]`
/// der sums (over the SAME weighted der1 the pairwise leaf path uses) and the
/// `[leaf][leaf][bucket]` pair-weight statistics (over the global pairs), then
/// `calculate_pairwise_score` returns `bucket_count - 1` scores (one per border).
#[allow(clippy::too_many_arguments)]
fn score_pairwise_feature(
    matrix: &FeatureMatrix,
    feature: usize,
    leaf_of: &[usize],
    leaf_count: usize,
    der1: &[f64],
    global_pairs: &[(usize, usize, f64)],
    l2_diag_reg: f64,
    pairwise_bucket_weight_prior_reg: f64,
    n_objects: usize,
) -> CbResult<Vec<f64>> {
    let borders = matrix
        .feature_borders
        .get(feature)
        .map_or(&[][..], Vec::as_slice);
    let bucket_count = borders.len() + 1;
    let values = matrix
        .feature_values
        .get(feature)
        .map_or(&[][..], Vec::as_slice);

    let bucket_of: Vec<usize> = (0..n_objects)
        .map(|obj| {
            let v = values.get(obj).copied().unwrap_or(0.0_f32);
            float_bucket_of(v, borders)
        })
        .collect();

    let der_sums = compute_pairwise_der_sums(der1, leaf_count, bucket_count, leaf_of, &bucket_of)?;
    let pair_weight_statistics = compute_pair_weight_statistics(
        global_pairs,
        leaf_count,
        bucket_count,
        leaf_of,
        &bucket_of,
    )?;
    calculate_pairwise_score(
        &der_sums,
        &pair_weight_statistics,
        bucket_count,
        l2_diag_reg,
        pairwise_bucket_weight_prior_reg,
    )
}

/// One level of the PAIRWISE search: enumerate candidates in the SAME upstream
/// order as [`select_level_plain`] (float feature ascending, border ascending),
/// score each border via the pairwise scorer ([`score_pairwise_feature`]), and
/// pick the strict first-wins best ([`select_best_candidate`], strict `>`;
/// Pitfall 1). The `*Pairwise` corpus is float-only and `boosting_type = Plain`
/// (`IsPlainOnlyModeLoss`), so there are no ordered / CTR / perturbation draws.
#[allow(clippy::too_many_arguments)]
fn select_level_pairwise(
    matrix: &FeatureMatrix,
    chosen: &[Split],
    leaf_of: &[usize],
    der1: &[f64],
    global_pairs: &[(usize, usize, f64)],
    l2_diag_reg: f64,
    pairwise_bucket_weight_prior_reg: f64,
    n_objects: usize,
) -> CbResult<Split> {
    let leaf_count = 1usize << chosen.len();
    let mut candidates: Vec<Candidate> = Vec::new();
    for feature in 0..matrix.n_features() {
        let borders = matrix
            .feature_borders
            .get(feature)
            .map_or(&[][..], Vec::as_slice);
        if borders.is_empty() {
            continue;
        }
        let scores = score_pairwise_feature(
            matrix,
            feature,
            leaf_of,
            leaf_count,
            der1,
            global_pairs,
            l2_diag_reg,
            pairwise_bucket_weight_prior_reg,
            n_objects,
        )?;
        // scores[j] is the score of splitting at border index `j`; enumerate in
        // border-ascending order so the strict first-wins tie-break matches
        // upstream's candidate iteration (feature asc, border asc).
        for (border_idx, &border) in borders.iter().enumerate() {
            let score = scores.get(border_idx).copied().unwrap_or(MINIMAL_SCORE);
            candidates.push(Candidate {
                feature,
                border,
                score,
            });
        }
    }
    let best = select_best_candidate(&candidates).ok_or_else(|| {
        CbError::Degenerate("no candidate split available (no feature has any border)".to_owned())
    })?;
    Ok(Split {
        feature: best.feature,
        border: best.border,
    })
}

/// Grow one oblivious tree of depth `depth` with the PAIRWISE split-scoring
/// subsystem (the SPLIT-SELECTION half of LOSS-04 for `*Pairwise` losses). Per
/// level `0..depth`, each candidate (feature, border) is scored via the
/// cb-compute pairwise scorer over the CURRENT leaf assignment + the per-tree
/// global competitor pairs, then the strict first-wins best is chosen
/// ([`select_best_candidate`], `>` not `>=`). After `depth` levels `leaf_of` is
/// assigned over the object order (forward-bit [`leaf_index`]) exactly like the
/// plain path, so the downstream pairwise leaf-value estimation
/// (`pairwise_leaves.rs`) runs over the same partition.
///
/// `der1` is the per-object pairwise weighted der1 (the SAME buffer fed to the
/// pairwise leaf path); `groups` carries the per-tree competitor adjacency.
/// `l2_diag_reg = params.l2_leaf_reg` (RAW, NOT `scaled_l2`);
/// `pairwise_bucket_weight_prior_reg = bayesian_matrix_reg` default `0.1`.
///
/// # Errors
/// - [`CbError::DepthExceeded`] if `depth > MAX_DEPTH` (before allocation).
/// - [`CbError::Degenerate`] if a level has no candidate split at all.
/// - [`CbError::OutOfRange`] if a competitor/leaf/bucket index from the trainer
///   trust boundary is out of range (propagated from the cb-compute scorer).
#[allow(clippy::too_many_arguments)]
pub fn greedy_tensor_search_oblivious_pairwise(
    matrix: &FeatureMatrix,
    der1: &[f64],
    groups: &[GroupSpan],
    l2_diag_reg: f64,
    pairwise_bucket_weight_prior_reg: f64,
    depth: usize,
    n_objects: usize,
) -> CbResult<GrownTree> {
    check_depth(depth)?;

    let global_pairs = flatten_global_pairs(groups);
    let mut chosen: Vec<Split> = Vec::with_capacity(depth);

    for _level in 0..depth {
        // The current leaf assignment over the already-chosen splits (forward-bit
        // leaf index); leaf_count = 2^chosen.len().
        let leaf_of = assign_leaves(matrix, &chosen, n_objects);
        let best = select_level_pairwise(
            matrix,
            &chosen,
            &leaf_of,
            der1,
            &global_pairs,
            l2_diag_reg,
            pairwise_bucket_weight_prior_reg,
            n_objects,
        )?;
        chosen.push(best);
    }

    let leaf_of = assign_leaves(matrix, &chosen, n_objects);
    Ok(GrownTree {
        one_hot_splits: Vec::new(),
        splits: chosen,
        leaf_of,
        ctr_splits: Vec::new(),
        level_kinds: Vec::new(),
        step_nodes: Vec::new(),
        node_id_to_leaf_id: Vec::new(),
        region_directions: Vec::new(),
        region_one_hot: Vec::new(),
    })
}

#[cfg(test)]
#[path = "region_grow_test.rs"]
mod region_grow_test;

#[cfg(test)]
#[path = "leaf_wise_scorer_test.rs"]
mod leaf_wise_scorer;
