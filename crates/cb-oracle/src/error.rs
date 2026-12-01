//! Error type for the oracle harness, derived with [`thiserror`].
//!
//! Read/parse errors from `ndarray-npy`, `serde_json`, and `std::io` are wrapped
//! via `#[from]` so loaders can propagate with `?` and never panic (mitigates
//! T-01-01: malformed fixtures must error, not abort).

/// Errors surfaced by the oracle fixture loaders and comparator.
#[derive(Debug, thiserror::Error)]
pub enum OracleError {
    /// Expected and actual slices had different lengths.
    #[error("length mismatch: expected {expected} values, got {actual}")]
    LengthMismatch {
        /// Length of the expected (oracle) slice.
        expected: usize,
        /// Length of the actual (computed) slice.
        actual: usize,
    },

    /// A paired value diverged beyond the tolerance at `index`.
    #[error("diverged at index {index}: expected {expected}, actual {actual}, |diff| = {diff}")]
    Diverged {
        /// First index whose absolute difference exceeded the tolerance.
        index: usize,
        /// Expected (oracle) value at `index`.
        expected: f64,
        /// Actual (computed) value at `index`.
        actual: f64,
        /// Absolute difference `|expected - actual|`.
        diff: f64,
    },

    /// A stage-tagged length mismatch (`compare_stage`): the expected and actual
    /// slices for `stage` had different lengths.
    #[error("stage {stage:?}: length mismatch: expected {expected} values, got {actual}")]
    StageLengthMismatch {
        /// Oracle stage the mismatch occurred in.
        stage: crate::compare::Stage,
        /// Length of the expected (oracle) slice.
        expected: usize,
        /// Length of the actual (computed) slice.
        actual: usize,
    },

    /// A stage-tagged divergence (`compare_stage`): a paired value for `stage`
    /// diverged beyond `1e-5` at `index`.
    #[error("stage {stage:?}: diverged at index {index}: expected {expected}, actual {actual}, |diff| = {diff}")]
    StageDiverged {
        /// Oracle stage the divergence occurred in.
        stage: crate::compare::Stage,
        /// First index whose absolute difference exceeded the tolerance.
        index: usize,
        /// Expected (oracle) value at `index`.
        expected: f64,
        /// Actual (computed) value at `index`.
        actual: f64,
        /// Absolute difference `|expected - actual|`.
        diff: f64,
    },

    /// A stage-tagged length mismatch for the integer-exact permutation stage
    /// (`compare_permutation`): the expected and actual index slices differed in
    /// length.
    #[error(
        "stage {stage:?}: permutation length mismatch: expected {expected} indices, got {actual}"
    )]
    PermutationLengthMismatch {
        /// Oracle stage the mismatch occurred in (always [`crate::compare::Stage::Permutation`]).
        stage: crate::compare::Stage,
        /// Length of the expected (oracle) permutation.
        expected: usize,
        /// Length of the actual (computed) permutation.
        actual: usize,
    },

    /// A stage-tagged integer-exact mismatch (`compare_permutation`): a paired
    /// permutation index for `stage` differed at `index`. Unlike
    /// [`Self::StageDiverged`] this is an *exact* (`!=`) comparison, not a 1e-5
    /// tolerance — the permutation is the D-03 linchpin and must reproduce
    /// bit-for-bit before any value stage runs.
    #[error("stage {stage:?}: permutation diverged at index {index}: expected {expected}, actual {actual}")]
    PermutationDiverged {
        /// Oracle stage the divergence occurred in (always [`crate::compare::Stage::Permutation`]).
        stage: crate::compare::Stage,
        /// First index whose value differed.
        index: usize,
        /// Expected (oracle) permutation index at `index`.
        expected: i64,
        /// Actual (computed) permutation index at `index`.
        actual: i64,
    },

    /// A parsed `model.json` did not have the expected shape (e.g. a malformed
    /// `scale_and_bias`). Surfaced instead of panicking on a bad oracle file
    /// (T-03-00-01).
    #[error("malformed model.json: {what}")]
    MalformedModel {
        /// Human-readable description of what was malformed.
        what: String,
    },

    /// Failed to read a `.npy` fixture (bad header, dtype mismatch, etc.).
    #[error("failed to read .npy fixture: {0}")]
    Npy(#[from] ndarray_npy::ReadNpyError),

    /// Failed to parse a `config.json` fixture.
    #[error("failed to parse config.json: {0}")]
    Json(#[from] serde_json::Error),

    /// Underlying I/O error while reading a fixture file.
    #[error("fixture I/O error: {0}")]
    Io(#[from] std::io::Error),
}
