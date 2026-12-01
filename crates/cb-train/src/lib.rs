#![allow(
    clippy::doc_lazy_continuation,
    clippy::manual_is_multiple_of,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::manual_checked_ops,
    clippy::unnecessary_map_or
)]
#![cfg_attr(
    test,
    allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]
//! `cb-train` — the plain gradient-boosting training core (TRAIN-01/02/03).
//!
//! Grows symmetric oblivious trees ([`tree`]) over the generic `cb-compute`
//! `Runtime` boundary and drives the plain boosting loop ([`boosting`]) so a user
//! can train RMSE + Logloss models on the CPU whose splits, leaf values, and
//! staged approximants match upstream catboost 1.2.10 to <= 1e-5.
//!
//! # Parity discipline
//!
//! Every parity-critical float SUM routes through `cb_core::sum_f64` (via
//! `cb-compute`); the split tie-break is the strict `>` first-wins rule
//! (Pitfall 1); depth is capped against `2^depth` overflow (T-03-01-02). No
//! `unwrap`/`expect`/raw float fold in production (deny-lints + D-08).

mod autolr;
mod boosting;
mod bootstrap;
pub mod calc_metrics;
mod candidates;
mod ctr;
mod device_draw_replay;
mod estimated;
mod fast_approx;
mod feature_selection;
mod fold;
mod langevin;
mod metrics;
mod overfit;
mod pairwise_leaves;
mod permutation;
mod projection;
mod query_info;
mod ranking_metrics;
pub mod snapshot;
mod tree;
mod yetirank;

pub use autolr::{coefficients as autolr_coefficients, guess as autolr_guess, TargetType};
pub use boosting::{
    boosting_type_default, combinations_ctr_default, combinations_ctr_priors_default,
    counter_calc_method_default, ctr_border_count_default, feature_weights_default,
    first_feature_use_penalties_default, fold_len_multiplier_default, grow_policy_default,
    has_time_default, max_ctr_complexity_default, max_leaves_default, min_data_in_leaf_default,
    model_size_reg_default, monotone_constraints_default, need_shuffle,
    ordered_approx_delta_simple, ordered_approx_delta_with_body, penalties_coefficient_default,
    per_object_feature_penalties_default, permutation_count_default, score_function_default,
    simple_ctr_default, simple_ctr_priors_default, structure_fold_cycle, train, train_cat,
    train_cat_with_eval_sets, train_ranking, train_with_eval, train_with_eval_sets,
    train_with_snapshot, BoostParams, EBoostingType, ECtrHistoryUnit, EFinalCtrComputationMode,
    EGrowPolicy, EModelShrinkMode, ESamplingFrequency, ESamplingUnit, EvalSet, ExtraBoostParams,
    Model, NonSymmetricTree, ObliviousTree, RankingData, RegionTree,
};
pub use bootstrap::{
    bootstrap, last_iter_mean_leaf_value, BootstrapResult, EBootstrapType, BAYESIAN_BLOCK_SIZE,
    MVS_BLOCK_SIZE,
};
pub use calc_metrics::{calc_metric, eval_metric, parse_metric};
pub use candidates::{
    learn_set_cardinality, one_hot_max_size_default, route_categorical, route_column,
    tensor_ctr_candidates, CtrCandidate, EncodingPath,
};
pub use ctr::{
    accumulate_online, bake_ctr_table, build_final_ctr, calc_ctr_inference, calc_ctr_online,
    calc_ctr_online_bin, calc_normalization, materialize_ctr_feature, online_class_prefix,
    online_class_prefix_column, online_counter_column, online_ctr_prefix_binclf,
    online_mean_prefix, ordered_ctr_per_permutation, BakedCtrData, BakedCtrTable,
    CounterCalcMethod, CtrFeatureColumn, ECtrType, FinalCtrTable, OnlineCtrAccumulator,
    OnlineCtrPrefix, OnlineMeanPrefix, OrderedCtrPrefix, Prior, TCtrHistory, TCtrMeanHistory,
    SIMPLE_CLASSES_COUNT,
};
pub use estimated::estimated_features::{
    build_bow_estimated_features, build_mixed_estimated_features,
    build_online_text_estimated_features, BowEstimatedFeatures, MixedEstimatedFeatures,
    OnlineTextEstimatedFeatures,
};
pub use estimated::online_embedding::{
    knn_feature_count, lda_projection_dim, offline_knn_features, offline_lda_features,
    online_knn_prefix, online_lda_prefix, OnlineKnnPrefix, OnlineLdaPrefix,
};
pub use estimated::online_text::{
    offline_text_features, online_text_prefix, OnlineTextCalcer, OnlineTextPrefix,
};
pub use feature_selection::{
    select_features, EFeaturesSelectionAlgorithm, FeatureSelectionResult, ImportanceRanker,
};
pub use fold::{
    body_sum_weights, body_tail_boundaries, body_tail_segments, create_folds, learning_fold_count,
    plain_fold_body_tail, select_min_batch_size, select_tail_size, Fold,
};
pub use langevin::{
    add_noise_to_derivatives, add_noise_to_leaf_der_sums, add_noise_to_leaf_newton_sums,
    langevin_default_diffusion_temperature, langevin_default_model_shrink_rate,
    langevin_noise_rate, posterior_sampling_diffusion_temperature, posterior_sampling_shrink_rate,
    LANGEVIN_BLOCK_SIZE,
};
pub use metrics::{EvalMetric, EvalMetricHistory};
pub use overfit::{BestModelTracker, EOverfittingDetectorType, OverfittingDetector};
pub use pairwise_leaves::{calculate_pairwise_leaf_values, compute_pairwise_leaf_deltas};
pub use permutation::{
    averaging_ctr_permutation, create_shuffled_indices, fisher_yates_permutation, fold_block_size,
    permutations, PERMUTATION_BLOCK_SIZE_THRESHOLD,
};
pub use projection::{calc_hash, enumerate_projections, fold_cat_hash, TProjection};
pub use query_info::{build_query_info, Competitor, QueryInfo};
pub use ranking_metrics::{
    clamp_top, compare_docs, dcg_group, err_group, map_at_group, mrr_group, ndcg_group,
    pfound_group, precision_at_group, query_auc_group, recall_at_group, AucType, DcgDenominator,
    DcgMetricType,
};
pub use snapshot::SnapshotConfig;
pub use tree::{
    check_depth, greedy_tensor_search_oblivious, greedy_tensor_search_oblivious_ordered,
    greedy_tensor_search_oblivious_with_ctr, grow_one_hot_tree, leaf_index, leaf_wise_grower,
    region_grower, select_best_candidate, AnySplit, Candidate, CtrSplitSpec, FeatureMatrix,
    GrownOneHotTree, GrownTree, LeafWisePolicy, LevelKind, OneHotSplit, Split, MAX_DEPTH,
};
pub use yetirank::{
    derive_per_tree_query_seeds, derive_query_seeds, sample_pairs as yetirank_sample_pairs,
    sum_competitor_weights, YetiRankTreeSeeder, YetiRankTreeSeeds,
};

/// Whether `CB_GPU_PROF` host-stage attribution prints are enabled (latched at
/// first read — the same gate the device profiler uses; cold when unset).
pub(crate) fn gpu_prof_host_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("CB_GPU_PROF").is_some_and(|v| v != "0"))
}
