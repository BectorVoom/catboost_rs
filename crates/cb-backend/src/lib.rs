#![allow(
    clippy::collapsible_if,
    clippy::manual_slice_size_calculation,
    clippy::unnecessary_cast,
    clippy::manual_div_ceil,
    clippy::assign_op_pattern,
    clippy::manual_rotate,
    clippy::too_many_arguments,
    clippy::manual_is_multiple_of,
    clippy::indexing_slicing,
    clippy::approx_constant,
    clippy::excessive_precision,
    clippy::manual_range_contains,
    clippy::type_complexity,
    clippy::needless_range_loop,
    clippy::neg_multiply
)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]
//! `cb-backend` — the sole feature-gated runtime-alias owner (D-02). As of
//! Phase 3 (D-01) the `cpu` arm stands up the real CubeCL `CpuRuntime` and owns
//! the `#[cube]` kernels (D-03 keeps `cubecl` out of `cb-compute`). As of Phase
//! 7.1 (D-7.1-01) the `wgpu`/`cuda`/`rocm` arms resolve to the real CubeCL GPU
//! runtimes (`WgpuRuntime`/`CudaRuntime`/`HipRuntime`), the `#[cube]` kernels,
//! and the `gpu_runtime` launch helpers — all compile under every backend.
//! Selection is purely compile-time — there is no runtime `match` over backends.

/// First-class `#[cube]` kernels (D-01/D-03). Elementwise loss kernels do only
/// order-independent per-element work; the Phase-7.1 `block_reduce_kernel`
/// (D-7.1-04..09) reduces on-device but emits one partial per cube, leaving the
/// parity-critical FINAL fold to the host via `cb-core::sum_f64` (D-02/D-05/D-06).
/// The production bodies live in `kernels.rs`; the spike/oracle tests live in the
/// dedicated child modules (`kernels::gradient`, `kernels::scatter`,
/// `kernels::reduce`). Mounted under ALL backends (D-7.1-01): the GPU primitives
/// must build/run on wgpu/cuda/rocm, not only cpu.
#[cfg(any(feature = "cpu", feature = "wgpu", feature = "cuda", feature = "rocm"))]
pub mod kernels;

/// Generic device launch helpers over [`SelectedRuntime`] (D-7.1-04). Mirrors
/// `cpu_runtime.rs`'s per-call client/transfer/read-back shell but is parameterized
/// over the selected runtime, so the SAME launch path serves cpu/wgpu/cuda/rocm.
/// Hosts `launch_block_reduce_f64` (the Phase-7.1 reduce primitive). Mounted under
/// every backend (D-7.1-01) with the same all-backend gate as `kernels`.
#[cfg(any(feature = "cpu", feature = "wgpu", feature = "cuda", feature = "rocm"))]
pub mod gpu_runtime;

/// Hardware-adaptive launch geometry for the ORDER-INDEPENDENT elementwise kernels.
/// Replaces the hard-coded `CUBE_DIM = 32` cube width with one derived from the
/// runtime's own reported hardware: plane-aligned on GPU, work-proportional on the
/// CubeCL CPU runtime, whose per-launch host cost is O(cube_dim) OS-thread tasks
/// (`cubecl-cpu` `runner.rs::execute_data`) and whose worker pool GROWS to match the
/// cube width. Deliberately NOT used by the geometry-pinned Poisson draw, the
/// shared-memory float block-reduce family, or the tuned histogram family — see the
/// module docs. Mounted under every backend with the same gate as `kernels`.
#[cfg(any(feature = "cpu", feature = "wgpu", feature = "cuda", feature = "rocm"))]
mod launch_geometry;

#[cfg(all(
    test,
    any(feature = "cpu", feature = "wgpu", feature = "cuda", feature = "rocm")
))]
mod launch_geometry_test;

/// The CubeCL `CpuRuntime` as `cb-compute`'s abstract `Runtime` (D-01/D-03):
/// launches the elementwise `#[cube]` kernels and returns UN-reduced per-object
/// buffers for the host to fold (D-02). The GPU runtimes implement the same
/// trait additively in Phase 7.
#[cfg(feature = "cpu")]
pub mod cpu_runtime;

#[cfg(feature = "cpu")]
pub use cpu_runtime::CpuBackend;

#[cfg(all(test, feature = "cpu"))]
mod cpu_runtime_test;

/// The single zero-sized [`gpu_backend::GpuBackend`] implementing `cb-compute`'s
/// abstract `Runtime` GENERICALLY over [`SelectedRuntime`] (08-08): ONE impl serves
/// wgpu/cuda/rocm via the Phase-7.2 der seam, mirroring the cpu-gated `CpuBackend`
/// export above. Gated to the three GPU backends (never cpu) so the facade can
/// select `GpuBackend` under a non-cpu build with no cpu-only symbol referenced.
#[cfg(any(feature = "wgpu", feature = "cuda", feature = "rocm"))]
mod gpu_backend;

#[cfg(any(feature = "wgpu", feature = "cuda", feature = "rocm"))]
pub use gpu_backend::GpuBackend;

#[cfg(all(test, any(feature = "wgpu", feature = "cuda", feature = "rocm")))]
mod gpu_backend_test;

/// Compile-time-selected runtime alias. One `cfg` arm per backend feature. Under
/// `cpu` this is CubeCL's `CpuRuntime` (D-01); the GPU arms replace `()` in
/// Phase 7. Selection is purely compile-time (D-02) — no runtime `match`.
#[cfg(feature = "cpu")]
pub type SelectedRuntime = cubecl::cpu::CpuRuntime;

/// `wgpu` backend (GPU-04, D-7.1-01): CubeCL's `WgpuRuntime`. Builds and runs on
/// dev machines with no ROCm/CUDA toolchain. The mutual-exclusion `not(...)` chain
/// is preserved verbatim — only the RHS changed from `()`.
///
/// The `wgpu-msl` feature selects the SAME runtime with wgpu's Metal Shading Language
/// compiler path (`cubecl/wgpu-msl` → `cubecl-wgpu/msl` → `cubecl-cpp/metal`) instead
/// of naga's WGSL path — the practical way to reach a real GPU on macOS. It is a
/// shader-backend VARIANT, not a fifth runtime: it enables `wgpu` too, so this arm and
/// every other `#[cfg(feature = "wgpu")]` arm in the crate keep applying unchanged.
/// In particular the f32 histogram channel (RESEARCH A1) still applies, because wgpu
/// has no f64 regardless of which shader language it emits.
#[cfg(all(feature = "wgpu", not(feature = "cpu")))]
pub type SelectedRuntime = cubecl::wgpu::WgpuRuntime;

/// CUDA backend (GPU-05, D-7.1-01): CubeCL's `CudaRuntime`. Compile-gated only
/// (no NVIDIA hardware in-env, D-07). The mutual-exclusion `not(...)` chain is
/// preserved verbatim — only the RHS changed from `()`.
#[cfg(all(feature = "cuda", not(feature = "cpu"), not(feature = "wgpu")))]
pub type SelectedRuntime = cubecl::cuda::CudaRuntime;

/// ROCm backend (GPU-01/GPU-02, D-7.1-01): CubeCL's `HipRuntime` (the cubecl
/// facade names the AMD/ROCm runtime `hip`). The in-env gfx1100 (wave32) oracle
/// path. The mutual-exclusion `not(...)` chain is preserved verbatim — only the
/// RHS changed from `()`.
#[cfg(all(
    feature = "rocm",
    not(feature = "cpu"),
    not(feature = "wgpu"),
    not(feature = "cuda")
))]
pub type SelectedRuntime = cubecl::hip::HipRuntime;
