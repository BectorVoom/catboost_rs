//! The facade [`Model`] (D-06 / D-07): a cohesive wrapper over the canonical
//! [`cb_model::Model`] exposing predict / predict_proba / save / load / SHAP /
//! feature-importance on a single object.
//!
//! - Prediction has an enum CORE — [`Model::predict_with`] taking a
//!   [`PredictionType`] — plus the [`Model::predict`] (`RawFormulaVal`) and
//!   [`Model::predict_proba`] (`Probability`) shorthands (D-06).
//! - Serialization delegates to `cb_model::{cbm, json}`; SHAP to
//!   `cb_model::shap_values`; feature importance to `cb_model::fstr` (D-07).
//! - Every fallible method returns [`crate::CatBoostError`]; a wrong-width pool
//!   surfaces as [`CatBoostError::FeatureMismatch`] (T-04-05-02) — never an
//!   out-of-bounds access.

use std::path::Path;

use cb_data::Pool;
use cb_model::{
    apply_prediction_type, export_coreml, export_onnx, interaction, load_cbm, load_json,
    partial_dependence, predict_raw_cat, predict_raw_staged, prediction_values_change,
    prediction_values_change_with_data, save_cbm, save_json, shap_values, sum_models,
    FeatureImportanceType, ModelSplit, PartialDependence, PredictionType,
};
use cb_train::{parse_metric, EvalMetric};

use crate::error::CatBoostError;

/// Map a trained-loss name to its Min-optimized [`EvalMetric`] for
/// `LossFunctionChange` (FL-03). Only the supported numeric losses `RMSE`,
/// `MAE`, `MAPE`, `Quantile[:alpha=..]`, and `Logloss` are accepted — the base
/// name (before any `:param` suffix) is checked case-insensitively against this
/// explicit allow-list, then the full descriptor is parsed by
/// [`cb_train::parse_metric`] (which resolves e.g. `Quantile`'s `alpha`). A
/// Max-optimized (`AUC`/`Accuracy`/`R²`), ranking (`NDCG`/…), out-of-scope
/// (`MSLE`), or unknown loss yields [`CatBoostError::UnsupportedLoss`], never a
/// silent fallback. A malformed *param* on a supported base name also yields
/// `UnsupportedLoss`, but with the underlying [`cb_train::parse_metric`] reason
/// appended so the caller can see the loss IS supported and only the param is
/// wrong.
///
/// The base name is `trim`med (like `parse_metric` itself) so a cosmetically
/// whitespaced descriptor (`" RMSE"`) is not spuriously rejected.
///
/// **Quantile caveat:** the model file carries no loss metadata (Q1), so the
/// caller supplies `loss`; a bare `"Quantile"` resolves the default `alpha=0.5`.
/// If the model was trained at a different `alpha`, pass the full
/// `"Quantile:alpha=.."` descriptor — otherwise the pinball final error is
/// evaluated at the wrong quantile (the facade cannot detect the mismatch).
fn eval_metric_for_loss(loss: &str) -> Result<EvalMetric, CatBoostError> {
    let lower = loss.to_ascii_lowercase();
    let base = lower.split(':').next().unwrap_or(lower.as_str()).trim();
    match base {
        "rmse" | "logloss" | "mae" | "mape" | "quantile" => {
            parse_metric(loss).map_err(|e| CatBoostError::UnsupportedLoss(format!("{loss} ({e})")))
        }
        _ => Err(CatBoostError::UnsupportedLoss(loss.to_owned())),
    }
}

/// A trained CatBoost model (the published facade over [`cb_model::Model`]).
///
/// Obtain one from [`crate::CatBoostBuilder::fit`] or by loading a file with
/// [`Model::load_cbm`] / [`Model::load_json`].
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    inner: cb_model::Model,
}

impl Model {
    /// Wrap a canonical [`cb_model::Model`] in the facade (used by the Builder
    /// and the loaders).
    #[must_use]
    pub(crate) fn from_canonical(inner: cb_model::Model) -> Self {
        Self { inner }
    }

    /// Borrow the underlying canonical model (escape hatch for advanced callers
    /// that need the internal representation directly).
    #[must_use]
    pub fn as_canonical(&self) -> &cb_model::Model {
        &self.inner
    }

    /// The number of float features the model expects (the
    /// `float_feature_borders` width).
    #[must_use]
    pub fn n_float_features(&self) -> usize {
        self.inner.float_feature_borders.len()
    }

    /// Narrow a pool's SoA float columns to `f32` (the apply storage type) after
    /// checking the float-feature count matches the model (T-04-05-02). A
    /// mismatch returns [`CatBoostError::FeatureMismatch`] rather than reading
    /// out-of-range columns.
    fn feature_columns(&self, pool: &Pool) -> Result<Vec<Vec<f32>>, CatBoostError> {
        let expected = self.n_float_features();
        let actual = pool.n_float_features();
        if actual != expected {
            return Err(CatBoostError::FeatureMismatch(format!(
                "pool has {actual} float features, model expects {expected}"
            )));
        }
        Ok(pool
            .float_features()
            .iter()
            .map(|col| col.iter().map(|&v| v as f32).collect())
            .collect())
    }

    /// Whether this model can only be scored with the pool's raw categorical
    /// columns in hand (F10 / SPEC-CATF-Δ7).
    ///
    /// TWO model shapes need them, and the second is easy to miss:
    ///
    /// * a **CTR** model (`ctr_data.is_some()`), whose CTR splits look values up
    ///   in the baked tables by the document's combined categorical hash; and
    /// * a **ONE-HOT** model, which has **no `ctr_data` at all** but carries
    ///   [`ModelSplit::OneHot`] splits. Because `predict_raw(m, fv)` is defined
    ///   as `predict_raw_cat(m, fv, &[])`, scoring one without cat columns makes
    ///   `cat_values.get(i)` return `None`, so **every** one-hot split evaluates
    ///   to `false` — plausible numbers, no error, entirely wrong.
    ///
    /// Named `needs_cat_columns` rather than `is_ctr_model` precisely so the
    /// one-hot case cannot be forgotten again.
    #[must_use]
    fn needs_cat_columns(&self) -> bool {
        if self.inner.ctr_data.is_some() {
            return true;
        }
        self.inner
            .oblivious_trees
            .iter()
            .flat_map(|t| t.splits.iter())
            .any(|s| matches!(s, ModelSplit::OneHot(_)))
    }

    /// The pool's raw categorical columns, after checking its DECLARED
    /// categorical width against the width recorded on the model (F10 /
    /// SPEC-CATF-10 / Δ4).
    ///
    /// # Why this is a MINIMUM, not an equality
    /// `cat_feature_count` is only the exact declared width for a model that
    /// came straight from `fit` — the builder records `pool.n_cat_features()`
    /// there. It is deliberately NOT written to the `.cbm` bytes (F08), so a
    /// model that came off disk carries the best LOWER BOUND its decoder could
    /// recover (`cbm::decoded_cat_width`), never the original declared width.
    ///
    /// An equality check therefore rejected every `save -> load -> predict`
    /// round-trip of a categorical model, and every upstream categorical `.cbm`:
    /// the model needs categorical columns, the pool supplies exactly the ones
    /// it was fit on, and the check failed anyway because the recovered width was
    /// smaller than (or, before the decoder recovered anything at all, zero
    /// against) the pool's. That is the same "a derived width is only a lower
    /// bound" reasoning that already ruled out deriving `expected` from the
    /// projections here (PLAN-CHECK CRITICAL-3) — it applies to the DECODED
    /// width too.
    ///
    /// So the contract is: the pool must supply AT LEAST the categorical columns
    /// the model can reference. That still catches the failure this guard exists
    /// for — a categorical model scored against a pool with NO (or too few)
    /// categorical columns, where `cat_values.get(i)` returns `None` and every
    /// categorical split silently evaluates to `false`. A pool that is WIDER than
    /// the model's recorded width is accepted; the extra trailing columns are
    /// simply never indexed. Positional column MISalignment within the supplied
    /// width is not detectable here at any comparison operator — the model stores
    /// no categorical feature identities to compare against.
    ///
    /// A float-only model needs no categorical columns and accepts any pool.
    fn cat_columns<'a>(&self, pool: &'a Pool) -> Result<&'a [Vec<String>], CatBoostError> {
        if !self.needs_cat_columns() {
            return Ok(&[]);
        }
        let expected = self.inner.cat_feature_count();
        let actual = pool.n_cat_features();
        if actual < expected {
            return Err(CatBoostError::FeatureMismatch(format!(
                "pool has {actual} categorical feature(s), model needs at least {expected}; \
                 this model scores categorical splits and cannot be applied without \
                 the raw categorical columns (scoring it with too few would silently \
                 fail every categorical split that references a missing column)"
            )));
        }
        Ok(pool.cat_features())
    }

    /// Predict with an explicit [`PredictionType`] (the D-06 enum core).
    ///
    /// Returns the flattened (row-major) output: one value per object for
    /// single-column types ([`PredictionType::RawFormulaVal`],
    /// [`PredictionType::Class`], [`PredictionType::Exponent`]); two values per
    /// object (`[class-0, class-1]`) for the two-column types
    /// ([`PredictionType::Probability`], [`PredictionType::LogProbability`]).
    ///
    /// # Errors
    /// [`CatBoostError::FeatureMismatch`] if `pool`'s float-feature count differs
    /// from the model's, or — for a model with categorical splits — if its
    /// DECLARED categorical width differs from the width recorded at fit time
    /// (see [`Model::cat_columns`]).
    pub fn predict_with(
        &self,
        pool: &Pool,
        prediction_type: PredictionType,
    ) -> Result<Vec<f64>, CatBoostError> {
        // A `final_ctr_computation_mode = Skip` fit trains normally and KEEPS its
        // CTR splits, but has no baked tables for them. catboost 1.2.10 segfaults
        // on such a model; refuse it with a typed error instead.
        if !self.as_canonical().ctr_tables_present() {
            return Err(CatBoostError::UnsupportedModel(
                "this model has CTR splits but no baked CTR tables, so it cannot be \
                 applied. It was trained with final_ctr_computation_mode=Skip, which \
                 deliberately omits the final CTR bake (training is otherwise \
                 identical). Re-fit with final_ctr_computation_mode=Default to get an \
                 appliable model."
                    .to_owned(),
            ));
        }
        let columns = self.feature_columns(pool)?;
        // F11: route through the CATEGORICAL apply entry. For a float-only model
        // `cat_columns` yields `&[]`, and `predict_raw(m, fv)` is *defined* as
        // `predict_raw_cat(m, fv, &[])` (`cb-model/src/apply.rs`), so the numeric
        // path is byte-identical to the previous `predict_raw` call.
        let cat_columns = self.cat_columns(pool)?;
        let raw = predict_raw_cat(&self.inner, &columns, cat_columns);
        Ok(apply_prediction_type(prediction_type, &raw))
    }

    /// Predict the raw model scores ([`PredictionType::RawFormulaVal`]) — the
    /// D-06 shorthand. One value per object.
    ///
    /// # Errors
    /// [`CatBoostError::FeatureMismatch`] (see [`Model::predict_with`]).
    pub fn predict(&self, pool: &Pool) -> Result<Vec<f64>, CatBoostError> {
        self.predict_with(pool, PredictionType::RawFormulaVal)
    }

    /// Reject a model the scalar float-only staged path cannot handle (SP-03
    /// guard): a non-scalar (`approx_dimension > 1`), non-oblivious
    /// (non-symmetric / Region), or CTR/categorical model. On such a model
    /// [`predict_raw_staged`] would silently drop dimensions or ignore trees, so
    /// it is rejected with a typed [`CatBoostError::UnsupportedModel`].
    fn ensure_scalar_oblivious(&self) -> Result<(), CatBoostError> {
        let inner = self.as_canonical();
        if inner.approx_dimension > 1 {
            return Err(CatBoostError::UnsupportedModel(format!(
                "staged_predict supports only scalar (approx_dimension == 1) models, got approx_dimension = {}",
                inner.approx_dimension
            )));
        }
        if !inner.non_symmetric_trees.is_empty() {
            return Err(CatBoostError::UnsupportedModel(
                "staged_predict supports only oblivious models; this model has non-symmetric trees"
                    .to_owned(),
            ));
        }
        if !inner.region_trees.is_empty() {
            return Err(CatBoostError::UnsupportedModel(
                "staged_predict supports only oblivious models; this model has region trees"
                    .to_owned(),
            ));
        }
        if inner.ctr_data.is_some() {
            return Err(CatBoostError::UnsupportedModel(
                "staged_predict supports only float-only models; this model has CTR data"
                    .to_owned(),
            ));
        }
        // F11 / SPEC-CATF-Δ7 — the ONE-HOT arm. The CTR arm above does NOT cover
        // it: a one-hot model has `ctr_data == None`, so before this check it
        // passed the guard entirely, and `predict_raw_staged` is float-only and
        // never reads categorical columns. The result was a one-hot model scored
        // as though EVERY one-hot split failed — silent wrongness on a documented
        // public API, the same class F10/F11 close for `predict_raw`. The
        // pre-existing arms above are preserved unchanged; only this one is new.
        if self.needs_cat_columns() {
            return Err(CatBoostError::UnsupportedModel(
                "staged_predict supports only float-only models; this model has one-hot \
                 categorical splits, and the staged apply path never reads categorical \
                 columns (every one-hot split would silently evaluate to false)"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    /// Cumulative raw predictions ([`PredictionType::RawFormulaVal`]) over an
    /// increasing prefix of the ensemble — one `Vec<f64>` per stage, each length
    /// `n_objects` in object order (scalar oblivious float-only models).
    ///
    /// `ntree_start` / `ntree_end` / `eval_period` default to `0` / `0` / `1`
    /// (all trees, one stage per tree) when `None`, matching upstream
    /// `staged_predict`. Stages step by `eval_period` and always include
    /// `ntree_end` (`0` ⇒ all trees) as the final stage; `stages.last()` equals
    /// [`Model::predict`] for the default schedule.
    ///
    /// # Errors
    /// [`CatBoostError::UnsupportedModel`] if the model is not scalar
    /// (`approx_dimension > 1`), not oblivious (non-symmetric / Region trees), or
    /// carries CTR data — checked BEFORE the pool so the scope error is
    /// deterministic. [`CatBoostError::FeatureMismatch`] if `pool`'s
    /// float-feature count differs from the model's.
    pub fn staged_predict(
        &self,
        pool: &Pool,
        ntree_start: Option<usize>,
        ntree_end: Option<usize>,
        eval_period: Option<usize>,
    ) -> Result<Vec<Vec<f64>>, CatBoostError> {
        self.ensure_scalar_oblivious()?;
        let columns = self.feature_columns(pool)?;
        let start = ntree_start.unwrap_or(0);
        let end = ntree_end.unwrap_or(0);
        let period = eval_period.unwrap_or(1);
        Ok(predict_raw_staged(
            self.as_canonical(),
            &columns,
            start,
            end,
            period,
        ))
    }

    /// Marshal per-feature `f32` columns into a FEATURE-MAJOR `f64` buffer
    /// (`out[f * n_objects + obj]`) for the device apply kernel (GINF-01-S5).
    ///
    /// `n_objects` is the FIRST column's length (mirroring `predict_raw_cat`'s
    /// `n_float = feature_values.first().map_or(0, Vec::len)`, `apply.rs:397`), so
    /// a LATER column SHORTER than the first is NaN-padded per-cell (checked
    /// `.get`, mirroring `apply.rs:404-407`) and a LATER column LONGER than the
    /// first is naturally truncated (the inner loop stops at `n_objects`). The
    /// outer loop over columns / inner loop over objects lays the buffer out
    /// feature-major so adjacent object-threads touch adjacent addresses.
    fn to_feature_major_f64(features: &[Vec<f32>], n_objects: usize) -> Vec<f64> {
        let mut out = Vec::with_capacity(features.len().saturating_mul(n_objects));
        for column in features {
            for obj in 0..n_objects {
                out.push(column.get(obj).map_or(f64::NAN, |&v| f64::from(v)));
            }
        }
        out
    }

    /// GPU inference for float-only oblivious scalar models (GINF-01-S5): marshals
    /// the inner model (guard → flatten → device launch) into raw predictions
    /// ([`PredictionType::RawFormulaVal`]) on the compile-time-selected backend.
    ///
    /// `n_objects` is derived EXCLUSIVELY from `features.first()`'s length —
    /// bit-for-bit mirroring `predict_raw_cat`'s `n_float` derivation
    /// (`apply.rs:397-399`), NOT a max-over-columns rule: a later column LONGER
    /// than the first is silently truncated to `n_objects` (its tail is never
    /// read, exactly as the CPU apply does); a later column SHORTER than the first
    /// is NaN-padded per-cell (`apply.rs:404-407`). The result matches
    /// [`cb_model::predict_raw`] within the project `SCORE_BOUND` convention
    /// (≤`1e-9` under the `cpu`/f64 backend; ≤`1e-3` smoke-only under wgpu-f32) —
    /// within-bound of the order-locked `sum_f64`, not bit-exact (D-08).
    ///
    /// # Errors
    /// [`CatBoostError`] wrapping the flattener/guard `cb_core::CbError`
    /// (unsupported model: categorical/CTR, non-oblivious, region, or
    /// multi-dimensional) or the underlying device `cb_core::CbError` (shape /
    /// read-back). Never panics.
    pub fn predict_raw_on_device(&self, features: &[Vec<f32>]) -> Result<Vec<f64>, CatBoostError> {
        // Guard + flatten the model into device-ready flat arrays (cb-model, pure).
        // A guard rejection surfaces as `CbError::Unsupported` and maps to
        // `CatBoostError::Train` via the `#[from] cb_core::CbError` arm.
        let flat = cb_model::flatten_oblivious_f64(self.as_canonical())?;

        // n_objects governed by the FIRST column (mirrors the CPU derivation).
        let n_objects = features.first().map_or(0, Vec::len);
        let n_features = features.len();
        let feature_major = Self::to_feature_major_f64(features, n_objects);

        // Launch the device kernel (cb-backend, Model-agnostic flat slices).
        let predictions = cb_backend::gpu_runtime::launch_apply_oblivious_f64(
            &feature_major,
            n_objects,
            n_features,
            &flat.split_features,
            &flat.split_borders,
            &flat.tree_split_offsets,
            &flat.leaf_values,
            &flat.tree_leaf_offsets,
            flat.bias,
        )?;
        Ok(predictions)
    }

    /// Predict class probabilities ([`PredictionType::Probability`]) — the D-06
    /// shorthand. Two values per object (`[class-0, class-1]`, row-major).
    ///
    /// # Errors
    /// [`CatBoostError::FeatureMismatch`] (see [`Model::predict_with`]).
    pub fn predict_proba(&self, pool: &Pool) -> Result<Vec<f64>, CatBoostError> {
        self.predict_with(pool, PredictionType::Probability)
    }

    /// Per-object regular TreeSHAP matrix (`[n_features + 1]` per object,
    /// row-major; the trailing column is the expected value) — D-07.
    ///
    /// # Errors
    /// [`CatBoostError::FeatureMismatch`] if `pool`'s float-feature count differs
    /// from the model's; [`CatBoostError::ShapUnsupported`] if the model carries
    /// one-hot or CTR splits (SPEC-OH-15 — SHAP is defined over float splits
    /// only, and projecting a categorical level away would silently break the
    /// local-accuracy invariant).
    pub fn shap_values(&self, pool: &Pool) -> Result<Vec<Vec<f64>>, CatBoostError> {
        let columns = self.feature_columns(pool)?;
        Ok(shap_values(&self.inner, &columns, self.n_float_features())?)
    }

    /// Compute a feature-importance vector / pairing for the requested
    /// [`FeatureImportanceType`] (D-07).
    ///
    /// [`FeatureImportanceType::PredictionValuesChange`] returns a per-feature
    /// percentage vector (summing to 100) as `(feature, _, score)` tuples with
    /// the second index unused (set to the same feature index);
    /// [`FeatureImportanceType::Interaction`] returns the descending-sorted
    /// `(feature_a, feature_b, score)` pairs. Both share one return shape so a
    /// single method covers the structure-only D-07 importance surface.
    ///
    /// [`FeatureImportanceType::LossFunctionChange`] needs a dataset (features +
    /// labels) and is NOT available through this data-free method — it returns an
    /// empty vector here; use [`Model::feature_importance_with_data`] instead.
    #[must_use]
    pub fn feature_importance(
        &self,
        importance_type: FeatureImportanceType,
    ) -> Vec<(usize, usize, f64)> {
        match importance_type {
            FeatureImportanceType::PredictionValuesChange => prediction_values_change(&self.inner)
                .into_iter()
                .enumerate()
                .map(|(feature, score)| (feature, feature, score))
                .collect(),
            FeatureImportanceType::Interaction => interaction(&self.inner),
            // LossFunctionChange requires labels; not serviceable without a Pool.
            FeatureImportanceType::LossFunctionChange => Vec::new(),
        }
    }

    /// Compute a feature-importance vector for the requested
    /// [`FeatureImportanceType`] using a dataset (MODEL-03 / D-12; D-6.6-09).
    ///
    /// This is the data-bearing companion to [`Model::feature_importance`]. It is
    /// the ONLY way to obtain [`FeatureImportanceType::LossFunctionChange`], which
    /// re-evaluates the objective metric with each feature's per-document SHAP
    /// contribution removed; the result is `(feature, feature, score)` tuples in
    /// feature-index order.
    ///
    /// [`FeatureImportanceType::PredictionValuesChange`] recomputes each tree's
    /// per-leaf weights from `pool`'s columns
    /// ([`cb_model::prediction_values_change_with_data`], upstream's
    /// `data=pool` mode) instead of using the model's stored training-time
    /// `leaf_weights` — for online-CTR models the two genuinely differ (documents
    /// land in different leaves under training-time online CTR values than under
    /// the final baked tables), so this is required for oracle parity against a
    /// `data=pool` fixture on a CTR model.
    ///
    /// [`FeatureImportanceType::Interaction`] has no dataset-aware mode in this
    /// crate yet ([`cb_model::interaction`] is structure-only — it reads each
    /// tree's baked `leaf_values`, never `leaf_weights`, so there is currently no
    /// dataset-recomputed variant to call); it ignores `pool` and delegates to
    /// [`Model::feature_importance`].
    ///
    /// For [`FeatureImportanceType::LossFunctionChange`], `loss` names the
    /// model's trained objective (case-insensitive); the model file carries no
    /// loss metadata (Q1), so the caller supplies it. Only the Min-optimized
    /// numeric losses `RMSE`, `MAE`, `MAPE`, `Quantile[:alpha=..]`, and `Logloss`
    /// are supported in this slice — any other (Max-optimized, ranking, or
    /// unknown) loss yields [`CatBoostError::UnsupportedLoss`] rather than a
    /// silent wrong-metric fallback (FL-03). `loss` is ignored by the
    /// structure-only variants.
    ///
    /// # Errors
    /// [`CatBoostError::FeatureMismatch`] if the pool's feature columns cannot be
    /// projected; [`CatBoostError::UnsupportedLoss`] for an out-of-scope
    /// `LossFunctionChange` loss name.
    pub fn feature_importance_with_data(
        &self,
        importance_type: FeatureImportanceType,
        pool: &Pool,
        loss: &str,
    ) -> Result<Vec<(usize, usize, f64)>, CatBoostError> {
        match importance_type {
            FeatureImportanceType::PredictionValuesChange => {
                let columns = self.feature_columns(pool)?;
                // F13 / SPEC-CATF-Δ7: this passed `pool.cat_features()` straight
                // through with NO width check, so a pool whose categorical width
                // disagreed with the model's produced silently-wrong importances
                // (the leaf-statistics pass scores every document through the
                // same categorical apply path `predict` uses).
                let cat_columns = self.cat_columns(pool)?.to_vec();
                Ok(
                    prediction_values_change_with_data(&self.inner, &columns, &cat_columns)
                        .into_iter()
                        .enumerate()
                        .map(|(feature, score)| (feature, feature, score))
                        .collect(),
                )
            }
            FeatureImportanceType::Interaction => Ok(self.feature_importance(importance_type)),
            FeatureImportanceType::LossFunctionChange => {
                // Map the trained loss → its Min-optimized `EvalMetric`; reject
                // anything outside the supported numeric set (no silent Logloss).
                let metric = eval_metric_for_loss(loss)?;
                let columns = self.feature_columns(pool)?;
                // Inject the metric's `GetFinalError` as a non-panicking closure.
                // Weights: unit only — this first slice ignores per-object `Pool`
                // weights (SPEC R3), matching the retained Logloss path; a weighted
                // pool would diverge from upstream's weighted `GetFinalError`, so
                // weighted `LossFunctionChange` stays out of scope until a weighted
                // oracle exists. A degenerate `eval` (length/empty/weight guard)
                // yields `NaN` rather than panicking across the public boundary.
                let scores = cb_model::loss_function_change(
                    &self.inner,
                    &columns,
                    pool.label(),
                    self.n_float_features(),
                    |approx, target| metric.eval(approx, target, &[]).unwrap_or(f64::NAN),
                )?;
                Ok(scores
                    .into_iter()
                    .enumerate()
                    .map(|(feature, score)| (feature, feature, score))
                    .collect())
            }
        }
    }

    /// Compute partial dependence for one or two float features over `pool`
    /// (FSTR-03). Each target feature is swept across its per-bin grid while the
    /// other features keep their per-object `pool` values; the `RawFormulaVal` is
    /// averaged over all objects, matching upstream `plot_partial_dependence`
    /// within `1e-5`. Returns the per-feature grids and the averaged surface
    /// (row-major, first feature outer, for two features) — see
    /// [`cb_model::PartialDependence`].
    ///
    /// `features` indexes the model's float-feature space (`0..n_float_features`);
    /// pass 1 or 2 distinct indices.
    ///
    /// # Errors
    /// [`CatBoostError::FeatureMismatch`] if `pool`'s float-feature count differs
    /// from the model's; [`CatBoostError::PartialDependence`] for an invalid
    /// request (bad arity, out-of-range / duplicate feature, empty dataset).
    pub fn partial_dependence(
        &self,
        pool: &Pool,
        features: &[usize],
    ) -> Result<PartialDependence, CatBoostError> {
        // F13 / SPEC-CATF-Δ7: PDP sweeps a FLOAT feature across its grid and
        // averages `predict_raw`, which passes NO categorical columns. On a model
        // with categorical splits every such split would silently evaluate to
        // false for every swept point, so the whole surface would be an artifact
        // of the failure rather than a partial dependence. Refuse instead.
        if self.needs_cat_columns() {
            return Err(CatBoostError::UnsupportedModel(
                "partial_dependence supports only float-only models; this model has \
                 categorical (CTR or one-hot) splits, and the PDP sweep scores through \
                 the float-only apply path (every categorical split would silently \
                 evaluate to false)"
                    .to_owned(),
            ));
        }
        let columns = self.feature_columns(pool)?;
        Ok(partial_dependence(&self.inner, &columns, features)?)
    }

    /// Save the model to a native `.cbm` file (D-07).
    ///
    /// # Errors
    /// [`CatBoostError::Model`] / [`CatBoostError::Io`] on a serialization or I/O
    /// failure.
    pub fn save_cbm(&self, path: &Path) -> Result<(), CatBoostError> {
        save_cbm(&self.inner, path)?;
        Ok(())
    }

    /// Load a model from a native `.cbm` file (D-07).
    ///
    /// # Errors
    /// [`CatBoostError::Model`] on malformed input (bad magic, corrupt
    /// FlatBuffers, wrong schema) — never panics (T-04-05-01, Security V5).
    pub fn load_cbm(path: &Path) -> Result<Self, CatBoostError> {
        let inner = load_cbm(path)?;
        Ok(Self::from_canonical(inner))
    }

    /// Save the model to a `model.json` file on the upstream schema (D-07).
    ///
    /// # Errors
    /// [`CatBoostError::Model`] / [`CatBoostError::Io`] on a serialization or I/O
    /// failure.
    pub fn save_json(&self, path: &Path) -> Result<(), CatBoostError> {
        save_json(&self.inner, path)?;
        Ok(())
    }

    /// Load a model from a `model.json` file on the upstream schema (D-07).
    ///
    /// # Errors
    /// [`CatBoostError::Model`] on malformed input (bad JSON, wrong shape) —
    /// never panics (T-04-05-01, Security V5).
    pub fn load_json(path: &Path) -> Result<Self, CatBoostError> {
        let inner = load_json(path)?;
        Ok(Self::from_canonical(inner))
    }

    /// Export to ONNX (EXPORT-01): a float-only, oblivious, identity-scale
    /// model only — categorical/CTR and non-oblivious (Lossguide/Depthwise/
    /// Region) models are rejected with a typed error, never a panic.
    /// `is_classifier` selects `TreeEnsembleClassifier`+`ZipMap`
    /// (`post_transform="LOGISTIC"`/`"SOFTMAX"`) vs `TreeEnsembleRegressor`
    /// (`post_transform="NONE"`) — see [`cb_model::export_onnx`]. The caller
    /// supplies this because the model carries no loss-function/objective
    /// metadata to infer it from.
    ///
    /// # Errors
    /// [`CatBoostError::Export`] on an unsupported model (categorical/CTR,
    /// non-oblivious) or a downstream encode/I/O failure.
    pub fn save_onnx(&self, path: &Path, is_classifier: bool) -> Result<(), CatBoostError> {
        export_onnx(&self.inner, path, is_classifier)?;
        Ok(())
    }

    /// Export to Apple CoreML `.mlmodel` (EXPORT-02): a float-only, oblivious,
    /// scalar REGRESSOR model only — categorical/CTR, non-oblivious
    /// (Lossguide/Depthwise/Region), and multi-dimensional (multiclass) models
    /// are rejected with a typed error, never a panic. The emitted
    /// `treeEnsembleRegressor` replicates CatBoost's own `.mlmodel` node
    /// numbering — see [`cb_model::export_coreml`].
    ///
    /// # Errors
    /// [`CatBoostError::CoreMlExport`] on an unsupported model (categorical/CTR,
    /// non-oblivious, region, or multi-dimensional) or a downstream encode/I/O
    /// failure.
    pub fn save_coreml(&self, path: &Path) -> Result<(), CatBoostError> {
        export_coreml(&self.inner, path)?;
        Ok(())
    }

    /// Combine several models into one weighted-sum model (D-07 analogue).
    /// `weights[i]` scales model `i`'s leaf contributions; `None` defaults
    /// every model to weight `1.0`.
    ///
    /// # Errors
    /// [`CatBoostError::Model`] on an unmergeable set — see
    /// [`cb_model::sum_models`].
    pub fn sum_models(models: &[&Model], weights: Option<&[f64]>) -> Result<Model, CatBoostError> {
        let canonical: Vec<&cb_model::Model> = models.iter().map(|m| &m.inner).collect();
        let merged = sum_models(&canonical, weights.unwrap_or(&[]))?;
        Ok(Self::from_canonical(merged))
    }
}
