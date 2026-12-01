# catboost-rs

A Rust rewrite of the [CatBoost](https://github.com/catboost/catboost) gradient
boosting library. It is usable directly from Rust and from Python: the Python
module is both scikit-learn compatible and CatBoost-native, so existing
pipelines can switch with minimal changes.

- **Pure Rust.** No FFI to the C++ CatBoost library and no C API.
- **Oracle-tested parity.** Results are checked against the `catboost==1.2.10`
  Python package, using frozen fixtures, to an absolute tolerance of 1e-5.
- **Memory-efficient.** Low allocation and zero-copy ingestion are design
  constraints, not afterthoughts.
- **GPU via [CubeCL](https://github.com/tracel-ai/cubecl).** The backend
  (`cpu`, `cuda`, `rocm`, `wgpu`) is chosen at compile time with Cargo
  features. There is no runtime switching.

> **Status:** pre-1.0 (`0.2.0`). The API may change between releases.
> Parity with upstream CatBoost is the goal; anything not yet supported is
> rejected with a typed error rather than silently approximated.

## Python

Requires Python 3.12 or newer. The default wheel is CPU-only and uses the
`abi3` stable ABI, so one wheel covers CPython 3.12, 3.13 and 3.14.

```python
import numpy as np
import catboost_rs

X = np.random.rand(200, 4).astype(np.float32)
y = (X[:, 0] + X[:, 1] > 1.0).astype(np.float32)

model = catboost_rs.CatBoostClassifier(iterations=100, depth=6, random_seed=42)
model.fit(X, y)
proba = model.predict_proba(X)
```

The import name is `catboost_rs`, so it never shadows an installed `catboost`.

**What's available:**
- Estimators: `CatBoostRegressor`, `CatBoostClassifier` and `CatBoostRanker`
  follow the scikit-learn estimator API. The regressor and classifier pass
  sklearn's estimator checks; sklearn has no ranker checks to run.
- CatBoost-native API: `Pool`, CatBoost parameter names, and `cat_features`
  passed to `fit()`.
- Tools: `cv`, `grid_search`, `randomized_search` and `sum_models`.
- Input formats: NumPy, pandas, Polars and PyArrow.

**GPU wheels** ship as separate distributions (`catboost-rs-rocm`,
`catboost-rs-cuda`, `catboost-rs-wgpu`), pulled in with an extra such as
`pip install "catboost-rs[rocm]"`. Each one installs the same `catboost_rs`
module, so install only one per environment. See
[`crates/catboost-rs-py/PACKAGING.md`](crates/catboost-rs-py/PACKAGING.md)
for details.

### Building from source

```bash
cd crates/catboost-rs-py
python3 -m venv .venv
.venv/bin/pip install "maturin>=1.9.4,<2.0" numpy scikit-learn pandas pyarrow polars pytest
.venv/bin/maturin develop --release --features cpu
.venv/bin/pytest tests -q
```

## Rust

The Rust crate is published as **`catboost-pure`** and exposes a
Builder-pattern API. (On crates.io, `catboost-rs` is an unrelated project
that wraps the C++ library through FFI.)

```toml
[dependencies]
catboost-pure = "0.2"
```

Until 0.2.0 is on crates.io, depend on it from git instead:
`catboost-pure = { git = "https://github.com/BectorVoom/catboost_rs" }`.

```rust
use catboost_pure::{CatBoostBuilder, CatBoostError, IngestSource, Loss, OwnedColumns};

fn main() -> Result<(), CatBoostError> {
    // Features are column-major: one Vec per feature.
    let x0: Vec<f64> = (0..200).map(|i| f64::from(i % 10)).collect();
    let x1: Vec<f64> = (0..200).map(|i| f64::from(i % 7)).collect();
    let label: Vec<f64> = x0.iter().zip(&x1).map(|(a, b)| 2.0 * a - b).collect();

    let pool = OwnedColumns::new(vec![x0, x1], label).into_pool()?;

    let model = CatBoostBuilder::new()
        .loss(Loss::Rmse)
        .iterations(100)
        .depth(6)
        .learning_rate(0.1)
        .random_seed(42)
        .fit(&pool)?;

    let predictions = model.predict(&pool)?;
    println!("first prediction: {}", predictions[0]);

    model.save_cbm(std::path::Path::new("model.cbm"))?;
    Ok(())
}
```

Categorical features go in with
`OwnedColumns::with_cat_features(...)`.

A trained `Model` supports:
- prediction: `predict`, `predict_proba`, `predict_with`;
- model files: `save_cbm`/`load_cbm` (CatBoost's binary model format) and
  `save_json`/`load_json`;
- export: `save_onnx` and `save_coreml`;
- explanation: `shap_values`, `feature_importance`, `partial_dependence`.

The crate also provides `cv`, `grid_search`, `randomized_search` and
`eval_metrics`. Errors are a single typed `CatBoostError` built with
`thiserror`.

### Backends

| Feature | Backend | Notes |
|---|---|---|
| `cpu` (default) | CubeCL CPU (MLIR/LLVM) | The build script downloads a pinned LLVM bundle on first build. |
| `cuda` | NVIDIA CUDA | |
| `rocm` | AMD ROCm / HIP | Needs the ROCm toolchain. This is the reference GPU backend. |
| `wgpu` | WebGPU (Vulkan/Metal/DX12) | `wgpu-msl` uses Metal Shading Language on macOS. |

Enable exactly one backend:

```bash
cargo build -p catboost-pure --no-default-features --features rocm
```

## Workspace layout

| Directory | Package | Role |
|---|---|---|
| `crates/catboost-rs` | `catboost-pure` | Public Rust API: builder, model, CV and search |
| `crates/catboost-rs-py` | `catboost-rs-py` (not on crates.io) | PyO3 bindings, which build the `catboost_rs` Python module |
| `crates/cb-core` | `catboost-pure-core` | Shared error types and primitives, including the ordered float reduction |
| `crates/cb-data` | `catboost-pure-data` | `Pool`, data ingestion and quantization |
| `crates/cb-compute` | `catboost-pure-compute` | Losses, scoring and leaf estimation, generic over runtime and float type |
| `crates/cb-backend` | `catboost-pure-backend` | CubeCL kernels and selection of the backend runtime |
| `crates/cb-train` | `catboost-pure-train` | Boosting loop, tree growing, CTRs and overfitting detection |
| `crates/cb-model` | `catboost-pure-model` | Model application, serialization, SHAP, feature importance and export |
| `crates/cb-oracle` | `cb-oracle` (not on crates.io) | Parity harness and frozen fixtures generated from `catboost==1.2.10` |

The internal `catboost-pure-*` crates are published only because
`catboost-pure` depends on them; depend on `catboost-pure` itself. Inside the
workspace their libraries keep short names (`cb_core`, `cb_train`, …), so use
the package names above with `cargo -p`.

## Development

```bash
cargo build --workspace
cargo clippy --workspace --lib -- -D warnings
cargo test --workspace --exclude catboost-rs-py
bash scripts/check-no-anyhow.sh
bash scripts/check-no-raw-float-sum.sh
```

These are the same gates CI runs (`.github/workflows/ci.yml`).

Conventions:
- Production code never uses `unwrap`, `expect`, `panic!` or unchecked
  indexing; clippy enforces this.
- Tests live in separate `*_test.rs` files.
- Every float sum goes through `cb_core::sum_f64`, so results are
  deterministic and comparable with the oracle.

GPU tests run locally against ROCm (see `run_device_tests.sh`), not in CI.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).

This is an independent reimplementation and isn't affiliated with or endorsed
by Yandex. CatBoost is © YANDEX LLC and is also distributed under the Apache
License 2.0; see [NOTICE](NOTICE).
