
## Project

**catboost-rs**

A full Rust rewrite of the CatBoost gradient boosting library, targeting complete feature parity with the original C++ implementation. It exposes first-class APIs in both Rust (using Rust-native patterns like the Builder pattern) and Python (via PyO3/maturin), where the Python surface is **both** scikit-learn compatible *and* CatBoost-native (Pool, parameter names) for drop-in migration. GPU acceleration is provided through CubeCL with backends switchable at compile time via Cargo features.

It is for two audiences: Rust developers who want to embed a memory-efficient gradient booster directly, and Python ML practitioners who want a drop-in replacement for CatBoost in existing scikit-learn or CatBoost workflows.

**Core Value:** A memory-efficient, Rust-native CatBoost implementation that achieves verifiable feature parity with the original (oracle-tested to within 10⁻⁵), embeddable directly in Rust and droppable into both scikit-learn and existing CatBoost Python pipelines.

### Constraints

- **Tech stack**: Rust (latest stable), CubeCL for GPU kernels, PyO3 + maturin for Python bindings
- **Python version**: >= 3.12
- **Backend selection**: Cargo features only — `cuda`, `rocm`, `wgpu`, `cpu`; no runtime switching
- **Dependencies**: always use the latest crate versions
- **Error handling**: `thiserror` (library) + `anyhow` (application); `unwrap()` strictly prohibited in production
- **Memory**: high memory efficiency is a first-class design constraint — minimize allocations, prefer zero-copy where possible
- **Workspace**: modular Cargo workspace from day one — clear crate separation of responsibilities
- **API style**: Rust side uses the Builder pattern; Python side is both scikit-learn compatible and CatBoost-native
- **Parity bar**: oracle error tolerance ≤ 10⁻⁵ against original CatBoost outputs
- **Testing**: source/test code strictly separated; GPU tests on `rocm` only
- **No C API**: PyO3 bindings only; no C FFI or CAPI layer

<!-- GSD:project-end -->

<!-- GSD:stack-start source:codebase/STACK.md -->

## Repository Layout

- The implementation is a pure-Rust Cargo workspace under `crates/`. There is
  no FFI to upstream C++, no C API and no build of CatBoost itself.
- Published package names (crates.io) differ from directory names:
  `crates/catboost-rs` → `catboost-pure` (public API, lib `catboost_pure`);
  `crates/cb-{core,data,compute,backend,train,model}` →
  `catboost-pure-{core,…}` (internal; their libs keep the short names
  `cb_core`, `cb_train`, …). `cb-oracle` and `catboost-rs-py` are
  `publish = false`. Use package names with `cargo -p`.
- The Python package is built from `crates/catboost-rs-py` with maturin; the
  PyPI distribution is `catboost-rs` and the import name is `catboost_rs`.
- Version, edition, license and repository live in `[workspace.package]`.
- `catboost-master/` holds only three reference `.cpp` files from a *different*
  revision than the parity target. **Do not use it as a parity reference.**
  For upstream source, read the `v1.2.10` tag at github.com/catboost/catboost.
  Parity is established empirically against the installed `catboost==1.2.10`
  Python package and the frozen fixtures in `crates/cb-oracle/fixtures/`.
- CI gates (`.github/workflows/ci.yml`): workspace build, `cb-backend` feature
  builds, `cargo clippy --workspace --lib -- -D warnings`, workspace tests
  (excluding `catboost-rs-py`), and the `scripts/check-no-*.sh` ban scripts.
  GPU tests run locally on `rocm` only (`run_device_tests.sh`).

## Conventions

## Source/Test Separation — Mandatory Rule

- Embedding `mod tests` at the bottom of a production source file is **strictly prohibited**.
- All tests (unit and integration) must reside in separate, dedicated files.
- Permitted structures:
- Production source files must contain only implementation logic — no `#[cfg(test)]` blocks embedded in them.

## Naming Patterns

### Rust Code (this project)

- Snake_case for all Rust source files: `model.rs`, `features.rs`, `error.rs`
- Test files follow source name with `_test` or `_tests` suffix: `model_test.rs`, `foo_tests.rs`
- C++ file names use lowercase only (no capital letters), extensions `.cpp` and `.h`
- `PascalCase` for all types, structs, enums: `CatBoostError`, `ObjectsOrderFeatures`, `EmptyFloatFeatures`
- Generic type parameters use `T` prefix in PascalCase: `TFeature`, `TObjectFeatures`, `TFloatFeatures`, `TCatFeatures`
- `snake_case` for all functions and methods: `load`, `load_buffer`, `check_return_value`, `get_float_features_count`
- `snake_case` for all local variables and function parameters
- `SCREAMING_SNAKE_CASE` for constants
- `snake_case` for module names: `mod error`, `mod features`, `mod model`

### C++ Code (catboost-master/)

## Code Style

### Rust Formatting

- 4-space indentation
- Trailing commas in multi-line struct literals and function calls
- Generic bounds on their own lines when spanning multiple type parameters (see `predict()` in `model.rs`)
- Closure chains use `.collect::<Vec<_>>()` turbofish form
- No `.clippy.toml`. The root `Cargo.toml` `[workspace.lints.clippy]` denies `unwrap_used`, `expect_used`, `panic` and `indexing_slicing`; test code opts out in-code with `#![cfg_attr(test, allow(...))]`.
- Run `cargo fmt --all` before committing.

### C++ Formatting (catboost-master/)

- Tool: `ya style` (wraps clang-format with project config at `devtools/ya/handlers/style/config`)
- Indent: 4 spaces (no tabs)
- Block style: 1TBS (K&R) for `if`/`for`/`while`; either K&R or Allman for function definitions — must be consistent within a file
- No trailing spaces on lines
- No more than one statement per line
- Template keyword on its own line


### C++ (catboost-master/)

- Errors signalled via exceptions (`ythrow` / `yexception`), never via return codes (except in C-interop or performance-critical sections).
- Run-time invariants checked with `Y_ASSERT()` macro (not `assert()`).
- Compile-time invariants use `static_assert`.

## Comments and Documentation

### Rust

### C++

- Comments in English with correct spelling and grammar.
- Doxygen-style comments encouraged.
- `TODO` comments must follow one of two formats:
- Dead code must be deleted, not commented out.

## CubeCL-Specific Rules (AGENTS.md)

- Kernels must use `generics-float` — do not hard-code float types.
- Read the CubeCL manual at `/home/user/Documents/workspace/cubecl_manual/manual/Cubecl/INDEX.md` before writing any kernel code.
- On any CubeCL build error, immediately load `/home/user/Documents/workspace/cubecl_manual/manual/Cubecl/cubecl_error_guideline.md` before attempting any fix.
- Blind fixes to CubeCL build errors without consulting the guideline are prohibited.
