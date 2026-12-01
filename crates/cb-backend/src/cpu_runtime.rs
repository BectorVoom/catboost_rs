//! `impl cb_compute::Runtime` for the CubeCL `CpuRuntime` (D-01/D-03).
//!
//! This is the concrete backend behind `cb-compute`'s abstract [`Runtime`] trait:
//! it launches the `#[cube]` elementwise kernels ([`crate::kernels`]) on the
//! CubeCL CPU runtime and returns the per-object derivative buffers UN-reduced
//! (D-02) — every parity-critical SUM is finalized host-side by `cb-compute` /
//! `cb-train` via `cb-core::sum_f64`. Phase 7 adds GPU runtimes implementing the
//! SAME trait additively, leaving `cb-compute`/`cb-train` untouched.
//!
//! # Data transfer
//!
//! Host buffers cross to/from the device as `f64` via `bytemuck::Pod`
//! (`Bytes::from_elems`), the transfer pattern the CubeCL manual prescribes.
//! Parity reductions are always finalized in `f64` regardless of device element
//! width, so this backend computes in `f64` end-to-end.

use cubecl::prelude::*;

use cb_compute::{
    CustomObjectiveHandle, Derivatives, Loss, Runtime, QUANTILE_ALPHA, QUANTILE_DELTA,
};
use cb_core::{CbError, CbResult};

use crate::kernels::{
    expectile_gradient_kernel, expectile_hessian_kernel, focal_gradient_kernel,
    focal_hessian_kernel, gradient_kernel, huber_gradient_kernel, huber_hessian_kernel,
    logcosh_gradient_kernel, logcosh_hessian_kernel, logloss_gradient_kernel,
    logloss_hessian_kernel, lq_gradient_kernel, lq_hessian_kernel, mape_gradient_kernel,
    poisson_gradient_kernel, poisson_hessian_kernel, quantile_gradient_kernel,
    tweedie_gradient_kernel, tweedie_hessian_kernel,
};
use crate::launch_geometry::{
    der_line_size, launch_1d, LaneCost, STREAMING_LANE, TRANSCENDENTAL_LANE,
};

/// The CubeCL CPU runtime as `cb-compute`'s [`Runtime`]. A zero-sized handle —
/// the actual CubeCL client is created per call from the default device (the
/// CPU runtime's client construction is cheap and stateless for this slice).
#[derive(Debug, Clone, Copy, Default)]
pub struct CpuBackend;

/// One upload of a loss's `(approx, target)` inputs, shared by EVERY derivative
/// launch that reads them — padded to the kernels' vector width and written straight
/// into the runtime's own memory.
///
/// # Why this exists
///
/// Nearly every loss needs two derivative buffers, and each used to be produced by a
/// self-contained launcher that re-created the client, re-uploaded its inputs, launched,
/// and read back. So a two-derivative loss uploaded the same `approx` (and usually the
/// same `target`) TWICE per call, and MultiQuantile uploaded the same `target` once per
/// quantile dimension. Hoisting the uploads out of the launchers is rule R6 of the
/// CPU-kernel design manual ("fewer launches, fewer readbacks"). The handles are
/// `.clone()`d into each launch (a CubeCL handle is a shared reference to the device
/// allocation, not a copy of it), so N launches read ONE upload.
///
/// # Why the upload bypasses `client.create`
///
/// On the CubeCL CPU runtime the upload was the dominant cost of the whole call. A
/// sampling profile of `compute_gradients` at `n = 1_000_000` (f64, 8 MB per vector)
/// put `_platform_memmove` second only to `exp` in the whole process, and every one of
/// those copies belonged to `client.create(Bytes::from_elems(v.to_vec()))`:
///
/// 1. our own `to_vec()` of the caller's slice;
/// 2. `Bytes::from_elems` re-allocating to enforce the runtime's alignment
///    (`try_enforce_runtime_align` -> `alloc_with_data`);
/// 3. `ComputeClient::do_create` copying the `Bytes` AGAIN
///    (`Bytes::from_bytes_vec(data.to_vec())`, `cubecl-runtime` `client.rs`);
/// 4. the queue thread's `copy_from_slice` into the freshly `alloc_zeroed` pool page.
///
/// Four 8 MB copies to move 8 MB. `client.empty` + `client.get_resource` exposes the
/// pool memory of a fresh handle directly (`BytesResource::get_write_ptr_and_length`),
/// so [`upload_padded`] does exactly ONE copy, from the caller's slice into the pool.
/// Measured on an 8-core Apple M1 at `n = 1_000_000`, median of 21, two vectors:
///
/// | upload path                                   | ms   |
/// |-----------------------------------------------|------|
/// | `client.create(Bytes::from_elems(to_vec()))`  | 2.22 |
/// | `client.empty` + `get_resource` + one memcpy  | 0.76 |
///
/// This is CPU-runtime specific by construction: it relies on the storage resource
/// being host memory (`BytesResource`), which is why it lives here and not in the
/// backend-generic der seams.
///
/// # Why the buffers are padded
///
/// The der kernels read and write `Vector<F, N>` (VECTORIZED ELEMENTWISE DER KERNELS
/// in `kernels.rs`), and a kernel that indexes whole vectors cannot bounds-check a
/// trailing partial one — it would simply skip it. Rather than fall back to a scalar
/// launch whenever `n` is not a multiple of the width (which real row counts almost
/// never are), every buffer here is `n_pad = ceil(n / line) * line` elements: the pad
/// lanes of the inputs are zeroed (pool memory is recycled, so a fresh handle is NOT
/// guaranteed clean), the kernel computes their derivative like any other lane, and
/// [`DerInputs::read`] truncates to `n`. The padding costs at most `line - 1` elements
/// per buffer and keeps every launch on the vectorized path.
struct DerInputs {
    client: cubecl::client::ComputeClient<cubecl::cpu::CpuRuntime>,
    /// Uploaded `approx` (`n_pad` elements) — read by every gradient and hessian kernel.
    approx: cubecl::server::Handle,
    /// Uploaded `target` (`n_pad` elements) — read by every BINARY kernel (the unary
    /// hessians ignore it).
    target: cubecl::server::Handle,
    /// Object count; the length of both logical inputs and of every returned output.
    n: usize,
    /// `n` rounded up to a multiple of `line`: the element count of every device buffer.
    n_pad: usize,
    /// The kernels' vector width for this device ([`der_line_size`]).
    line: usize,
}

/// Which elementwise binary (approx, target) -> der kernel to launch. LogCosh is
/// non-parametric, so BOTH its gradient and hessian are binary kernels here (no
/// length-1 param array, unlike Lq/Huber/Expectile).
#[derive(Clone, Copy)]
enum BinaryKernel {
    RmseGradient,
    LoglossGradient,
    LogCoshGradient,
    LogCoshHessian,
    /// Poisson gradient `target - exp(approx)` (the hessian is the unary
    /// [`UnaryKernel::PoissonHessian`] — no target input).
    PoissonGradient,
    /// MAPE gradient `sign(target-approx)/max(1,|target|)` (der2=0 — no hessian
    /// kernel; the dispatch fills a constant-0 vec, the Mae precedent).
    MapeGradient,
}

impl BinaryKernel {
    /// The per-lane cost class that picks this kernel's launch width. Kernels carrying
    /// an f64 transcendental are compute-bound ([`TRANSCENDENTAL_LANE`]); the pure
    /// arithmetic/branch ones are memory-bound ([`STREAMING_LANE`]) and must NOT be
    /// given the whole machine — see that constant for the measurements.
    fn lane(self) -> LaneCost {
        match self {
            BinaryKernel::RmseGradient | BinaryKernel::MapeGradient => STREAMING_LANE,
            BinaryKernel::LoglossGradient
            | BinaryKernel::LogCoshGradient
            | BinaryKernel::LogCoshHessian
            | BinaryKernel::PoissonGradient => TRANSCENDENTAL_LANE,
        }
    }
}

/// Which elementwise UNARY (approx-only) hessian kernel to launch. Both are exp-link
/// second derivatives that do not read the target at all.
#[derive(Clone, Copy)]
enum UnaryKernel {
    /// Logloss / CrossEntropy hessian `der2 = -p*(1-p)`, `p = sigmoid(approx)`.
    LoglossHessian,
    /// Poisson hessian `der2 = -exp(approx)`.
    PoissonHessian,
}

/// Which single-parameter smooth-loss derivative kernel to launch (Lq{q},
/// Huber{delta}, Expectile{alpha}). Each carries one scalar loss parameter passed
/// as a length-1 device `Array<F>` (the `focal` length-1-array precedent — keeps
/// the kernel generic over `F: Float`, AGENTS.md), and has a gradient and a
/// hessian form selected by the `hessian` flag.
#[derive(Clone, Copy)]
enum ParamKernel {
    Lq,
    Huber,
    Expectile,
    /// Tweedie{variance_power}: gradient + hessian both carry the `variance_power`
    /// scalar as a length-1 device array (the exp lives inside the der; raw approx).
    Tweedie,
}

impl ParamKernel {
    /// Per-lane cost class — see [`BinaryKernel::lane`]. Lq (`powf`) and Tweedie (two
    /// `exp`s) carry a transcendental; Huber and Expectile are compare/arithmetic only.
    fn lane(self) -> LaneCost {
        match self {
            ParamKernel::Lq | ParamKernel::Tweedie => TRANSCENDENTAL_LANE,
            ParamKernel::Huber | ParamKernel::Expectile => STREAMING_LANE,
        }
    }
}

/// Upload `data` into a fresh `n_pad`-element `f64` device buffer with ONE copy, zeroing
/// the `n_pad - data.len()` pad lanes. See [`DerInputs`] for why this bypasses
/// `client.create`.
fn upload_padded(
    client: &cubecl::client::ComputeClient<cubecl::cpu::CpuRuntime>,
    data: &[f64],
    n_pad: usize,
) -> CbResult<cubecl::server::Handle> {
    let total_bytes = n_pad * std::mem::size_of::<f64>();
    let handle = client.empty(total_bytes);
    // `get_resource` runs the stream to completion before handing out the resource, so
    // nothing is in flight on this allocation, and the `ManagedResource` keeps the
    // binding alive for as long as the pointer is used.
    let resource = client.get_resource(handle.clone()).map_err(|e| {
        CbError::Degenerate(format!(
            "CubeCL device upload failed to map the buffer: {e:?}"
        ))
    })?;
    let (dst, dst_len) = resource.resource().get_write_ptr_and_length();
    let src = bytemuck::cast_slice::<f64, u8>(data);
    if dst_len < total_bytes || src.len() > total_bytes {
        return Err(CbError::Degenerate(format!(
            "CubeCL device upload mapped {dst_len} bytes for a {total_bytes}-byte buffer \
             ({} bytes of input)",
            src.len()
        )));
    }
    // SAFETY: `dst` addresses `dst_len >= total_bytes` bytes of a live, initialised
    // (`alloc_zeroed`) pool allocation that `resource` keeps bound; the handle was
    // created two statements above and has been handed to no launch, so this is the
    // only access to that region; `src.len() <= total_bytes` and the two ranges belong
    // to different allocations, so they cannot overlap. This is the same contract as
    // `BytesResource::write`, which only differs in requiring `&mut` to prove
    // exclusivity at the type level — exclusivity we hold by construction.
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
        std::ptr::write_bytes(dst.add(src.len()), 0, total_bytes - src.len());
    }
    Ok(handle)
}

impl DerInputs {
    /// Upload `approx` and `target` ONCE, padded to the device's vector width. Every
    /// launch below reads these handles.
    fn new(approx: &[f64], target: &[f64]) -> CbResult<Self> {
        let device = cubecl::cpu::CpuDevice;
        let client = <cubecl::cpu::CpuRuntime as cubecl::Runtime>::client(&device);
        let line = der_line_size(&client, std::mem::size_of::<f64>());
        let n = approx.len();
        let n_pad = n.div_ceil(line) * line;
        Ok(Self {
            approx: upload_padded(&client, approx, n_pad)?,
            target: upload_padded(&client, target, n_pad)?,
            n,
            n_pad,
            line,
            client,
        })
    }

    /// The same uploaded `target`, paired with a DIFFERENT `approx` of the same length.
    ///
    /// MultiQuantile is `K` independent quantile dimensions over ONE shared per-object
    /// target: only `approx` changes from dimension to dimension. Re-running
    /// [`DerInputs::new`] per dimension would re-upload that shared target `K` times
    /// (8 MB each at `n = 1M`); this uploads only the slice that actually changed.
    fn with_approx(&self, approx: &[f64]) -> CbResult<Self> {
        if approx.len() != self.n {
            return Err(CbError::LengthMismatch {
                column: "approx".to_owned(),
                expected: self.n,
                actual: approx.len(),
            });
        }
        Ok(Self {
            client: self.client.clone(),
            approx: upload_padded(&self.client, approx, self.n_pad)?,
            target: self.target.clone(),
            n: self.n,
            n_pad: self.n_pad,
            line: self.line,
        })
    }

    /// A fresh, uninitialised `n_pad`-element `f64` output buffer. Every kernel writes
    /// each of its lanes exactly once, so there is nothing to zero (manual R4: write, do
    /// not add) — and `client.empty` is free where a zero-fill would move 8 MB.
    fn out(&self) -> cubecl::server::Handle {
        self.client.empty(self.n_pad * std::mem::size_of::<f64>())
    }

    /// The launch geometry for one elementwise kernel of per-lane cost `lane`: one lane
    /// per `line`-wide vector, so the launch spans `n_pad / line` lanes.
    fn geometry(&self, lane: LaneCost) -> (CubeCount, CubeDim) {
        launch_1d(
            &self.client,
            self.n_pad / self.line,
            lane.per_vector(self.line),
        )
    }

    /// Read one output buffer back in object order, dropping the pad lanes.
    ///
    /// Propagate a device read-back failure as a typed CbError (WR-05): mapping it to a
    /// zero buffer would masquerade as a valid all-zero derivative vector, silently
    /// producing a degenerate (no-gradient) tree instead of surfacing the backend
    /// failure. `compute_gradients` returns CbResult, so the error channel exists.
    fn read(&self, out: cubecl::server::Handle) -> CbResult<Vec<f64>> {
        let bytes = self
            .client
            .read_one(out)
            .map_err(|e| CbError::Degenerate(format!("CubeCL device read-back failed: {e:?}")))?;
        let all = bytemuck::cast_slice::<u8, f64>(&bytes);
        let live = all.get(..self.n).ok_or_else(|| {
            CbError::Degenerate(format!(
                "CubeCL device read-back returned {} elements for an n={} launch",
                all.len(),
                self.n
            ))
        })?;
        Ok(live.to_vec())
    }

    /// A length-1 device array holding one scalar loss parameter. The parameters pass as
    /// arrays rather than scalar kernel args so the kernels stay generic over `F: Float`
    /// (a generic scalar arg would need the non-generic `ScalarArgType` bound).
    fn scalar(&self, value: f64) -> cubecl::server::Handle {
        self.client
            .create(cubecl::bytes::Bytes::from_elems(vec![value]))
    }

    /// Launch an elementwise binary `der = f(approx, target)` kernel and read it back.
    fn binary(&self, kernel: BinaryKernel) -> CbResult<Vec<f64>> {
        let out = self.out();
        let (count, dim) = self.geometry(kernel.lane());
        let approx = unsafe { ArrayArg::from_raw_parts(self.approx.clone(), self.n_pad) };
        let target = unsafe { ArrayArg::from_raw_parts(self.target.clone(), self.n_pad) };
        let der = unsafe { ArrayArg::from_raw_parts(out.clone(), self.n_pad) };

        match kernel {
            BinaryKernel::RmseGradient => gradient_kernel::launch::<f64, cubecl::cpu::CpuRuntime>(
                &self.client,
                count,
                dim,
                self.line,
                approx,
                target,
                der,
            ),
            BinaryKernel::LoglossGradient => {
                logloss_gradient_kernel::launch::<f64, cubecl::cpu::CpuRuntime>(
                    &self.client,
                    count,
                    dim,
                    self.line,
                    approx,
                    target,
                    der,
                )
            }
            BinaryKernel::LogCoshGradient => {
                logcosh_gradient_kernel::launch::<f64, cubecl::cpu::CpuRuntime>(
                    &self.client,
                    count,
                    dim,
                    self.line,
                    approx,
                    target,
                    der,
                )
            }
            BinaryKernel::LogCoshHessian => {
                logcosh_hessian_kernel::launch::<f64, cubecl::cpu::CpuRuntime>(
                    &self.client,
                    count,
                    dim,
                    self.line,
                    approx,
                    target,
                    der,
                )
            }
            BinaryKernel::PoissonGradient => {
                poisson_gradient_kernel::launch::<f64, cubecl::cpu::CpuRuntime>(
                    &self.client,
                    count,
                    dim,
                    self.line,
                    approx,
                    target,
                    der,
                )
            }
            BinaryKernel::MapeGradient => {
                mape_gradient_kernel::launch::<f64, cubecl::cpu::CpuRuntime>(
                    &self.client,
                    count,
                    dim,
                    self.line,
                    approx,
                    target,
                    der,
                )
            }
        }

        self.read(out)
    }

    /// Launch an elementwise UNARY `der2 = f(approx)` hessian kernel and read it back.
    /// These do not read `target`, so the shared upload simply goes unused here.
    fn unary(&self, kernel: UnaryKernel) -> CbResult<Vec<f64>> {
        let out = self.out();
        // Both unary hessians evaluate an f64 `exp` — the compute-bound tier.
        let (count, dim) = self.geometry(TRANSCENDENTAL_LANE);
        let approx = unsafe { ArrayArg::from_raw_parts(self.approx.clone(), self.n_pad) };
        let der = unsafe { ArrayArg::from_raw_parts(out.clone(), self.n_pad) };

        match kernel {
            UnaryKernel::LoglossHessian => logloss_hessian_kernel::launch::<
                f64,
                cubecl::cpu::CpuRuntime,
            >(
                &self.client, count, dim, self.line, approx, der
            ),
            UnaryKernel::PoissonHessian => poisson_hessian_kernel::launch::<
                f64,
                cubecl::cpu::CpuRuntime,
            >(
                &self.client, count, dim, self.line, approx, der
            ),
        }

        self.read(out)
    }

    /// Launch a Focal derivative kernel (`gradient` or `hessian`) with the ALREADY-
    /// UPLOADED `alpha`/`gamma` loss-parameter handles, and read back the `f64` output
    /// in object order. Takes handles rather than `f64` values (manual R6) so the
    /// caller can upload each parameter ONCE and pass it to both the der1 and der2
    /// call — see [`DerInputs::scalar`].
    fn focal(
        &self,
        alpha_h: cubecl::server::Handle,
        gamma_h: cubecl::server::Handle,
        hessian: bool,
    ) -> CbResult<Vec<f64>> {
        let out = self.out();
        // Focal evaluates `exp`, `ln` and `powf` per lane — the compute-bound tier.
        let (count, dim) = self.geometry(TRANSCENDENTAL_LANE);
        let approx = unsafe { ArrayArg::from_raw_parts(self.approx.clone(), self.n_pad) };
        let target = unsafe { ArrayArg::from_raw_parts(self.target.clone(), self.n_pad) };
        let der = unsafe { ArrayArg::from_raw_parts(out.clone(), self.n_pad) };
        let alpha_arg = unsafe { ArrayArg::from_raw_parts(alpha_h, 1) };
        let gamma_arg = unsafe { ArrayArg::from_raw_parts(gamma_h, 1) };

        if hessian {
            focal_hessian_kernel::launch::<f64, cubecl::cpu::CpuRuntime>(
                &self.client,
                count,
                dim,
                self.line,
                approx,
                target,
                der,
                alpha_arg,
                gamma_arg,
            );
        } else {
            focal_gradient_kernel::launch::<f64, cubecl::cpu::CpuRuntime>(
                &self.client,
                count,
                dim,
                self.line,
                approx,
                target,
                der,
                alpha_arg,
                gamma_arg,
            );
        }

        self.read(out)
    }

    /// Launch the Quantile gradient kernel (`val = target - approx; der1 = |val| <
    /// delta ? 0 : (val > 0 ? alpha : -(1-alpha))`) with the `alpha`/`delta` loss
    /// parameters, and read back the `f64` der1 in object order. Gradient-only — the
    /// Quantile der2 is the constant `0` (the dispatch fills a zero vec, the Mae
    /// precedent).
    fn quantile(&self, alpha: f64, delta: f64) -> CbResult<Vec<f64>> {
        let out = self.out();
        let alpha_h = self.scalar(alpha);
        let delta_h = self.scalar(delta);
        // Quantile is compare-and-select only (no transcendental) — the streaming tier.
        let (count, dim) = self.geometry(STREAMING_LANE);

        quantile_gradient_kernel::launch::<f64, cubecl::cpu::CpuRuntime>(
            &self.client,
            count,
            dim,
            self.line,
            unsafe { ArrayArg::from_raw_parts(self.approx.clone(), self.n_pad) },
            unsafe { ArrayArg::from_raw_parts(self.target.clone(), self.n_pad) },
            unsafe { ArrayArg::from_raw_parts(out.clone(), self.n_pad) },
            unsafe { ArrayArg::from_raw_parts(alpha_h, 1) },
            unsafe { ArrayArg::from_raw_parts(delta_h, 1) },
        );

        self.read(out)
    }

    /// Launch a single-parameter smooth-loss derivative kernel (`gradient` or
    /// `hessian`), passing the ALREADY-UPLOADED scalar loss-parameter handle (q /
    /// delta / alpha / variance_power) as a length-1 device array, and read back the
    /// `f64` output in object order. Takes a handle rather than an `f64` value
    /// (manual R6) so the caller can upload it ONCE and pass it to both the der1 and
    /// der2 call — see [`DerInputs::scalar`].
    fn param(
        &self,
        param_h: cubecl::server::Handle,
        kind: ParamKernel,
        hessian: bool,
    ) -> CbResult<Vec<f64>> {
        let out = self.out();
        let (count, dim) = self.geometry(kind.lane());
        let approx = unsafe { ArrayArg::from_raw_parts(self.approx.clone(), self.n_pad) };
        let target = unsafe { ArrayArg::from_raw_parts(self.target.clone(), self.n_pad) };
        let der = unsafe { ArrayArg::from_raw_parts(out.clone(), self.n_pad) };
        let param_arg = unsafe { ArrayArg::from_raw_parts(param_h, 1) };
        let c = &self.client;

        match (kind, hessian) {
            (ParamKernel::Lq, false) => lq_gradient_kernel::launch::<f64, cubecl::cpu::CpuRuntime>(
                c, count, dim, self.line, approx, target, der, param_arg,
            ),
            (ParamKernel::Lq, true) => lq_hessian_kernel::launch::<f64, cubecl::cpu::CpuRuntime>(
                c, count, dim, self.line, approx, target, der, param_arg,
            ),
            (ParamKernel::Huber, false) => {
                huber_gradient_kernel::launch::<f64, cubecl::cpu::CpuRuntime>(
                    c, count, dim, self.line, approx, target, der, param_arg,
                )
            }
            (ParamKernel::Huber, true) => {
                huber_hessian_kernel::launch::<f64, cubecl::cpu::CpuRuntime>(
                    c, count, dim, self.line, approx, target, der, param_arg,
                )
            }
            (ParamKernel::Expectile, false) => {
                expectile_gradient_kernel::launch::<f64, cubecl::cpu::CpuRuntime>(
                    c, count, dim, self.line, approx, target, der, param_arg,
                )
            }
            (ParamKernel::Expectile, true) => {
                expectile_hessian_kernel::launch::<f64, cubecl::cpu::CpuRuntime>(
                    c, count, dim, self.line, approx, target, der, param_arg,
                )
            }
            (ParamKernel::Tweedie, false) => {
                tweedie_gradient_kernel::launch::<f64, cubecl::cpu::CpuRuntime>(
                    c, count, dim, self.line, approx, target, der, param_arg,
                )
            }
            (ParamKernel::Tweedie, true) => {
                tweedie_hessian_kernel::launch::<f64, cubecl::cpu::CpuRuntime>(
                    c, count, dim, self.line, approx, target, der, param_arg,
                )
            }
        }

        self.read(out)
    }
}

/// Compute the per-object der1/der2 for `loss` over ONE dimension's already-uploaded
/// `(approx, target)` ([`DerInputs`], both length `n`). This is the scalar body of the
/// historical `compute_gradients` match, so the outer per-dimension loop in
/// [`CpuBackend::compute_gradients`] can call it once per dimension over the dim-major
/// slices. At `approx_dimension == 1` the loop runs this exactly once over
/// `approx[0..n]`, so the kernel inputs, the `cb_core::sum_f64` order downstream, and
/// the output are byte-identical to the pre-6.2 scalar path (RESEARCH Pitfall 1). No
/// new loss arm is added here.
///
/// It takes the uploaded inputs rather than the host slices so that BOTH derivative
/// launches of a loss — and, across the caller's loop, every dimension — read ONE upload
/// of each buffer (manual R6). See [`DerInputs`] for what that upload costs.
fn compute_gradients_one_dim(loss: &Loss, inputs: &DerInputs) -> CbResult<(Vec<f64>, Vec<f64>)> {
    match *loss {
        Loss::Rmse => {
            let der1 = inputs.binary(BinaryKernel::RmseGradient)?;
            // RMSE hessian is the constant -1.0 (no kernel needed).
            let der2 = vec![-1.0_f64; inputs.n];
            Ok((der1, der2))
        }
        // CrossEntropy shares Logloss's der1/der2 EXACTLY (D-09): reuse the
        // Logloss gradient + hessian kernels (no separate kernel needed).
        Loss::Logloss | Loss::CrossEntropy => {
            let der1 = inputs.binary(BinaryKernel::LoglossGradient)?;
            let der2 = inputs.unary(UnaryKernel::LoglossHessian)?;
            Ok((der1, der2))
        }
        Loss::Focal { alpha, gamma } => {
            // Upload alpha/gamma ONCE (manual R6): both the der1 and der2 launch
            // read the SAME handle, rather than each re-uploading its own copy.
            let alpha_h = inputs.scalar(alpha);
            let gamma_h = inputs.scalar(gamma);
            let der1 = inputs.focal(alpha_h.clone(), gamma_h.clone(), false)?;
            let der2 = inputs.focal(alpha_h, gamma_h, true)?;
            Ok((der1, der2))
        }
        // MAE == Quantile{alpha=0.5, delta=1e-6} (WR-04): route through the
        // parametric quantile kernel (alpha/delta as length-1 device arrays)
        // rather than a duplicate `mae_gradient_kernel` that hardcodes
        // `F::new(1e-6)` / `F::new(0.5)` — the hardcoded path would drift from
        // the host scalar under a future f32 instantiation. This makes MAE and
        // Quantile{0.5} bit-identical by construction.
        Loss::Mae => {
            let der1 = inputs.quantile(QUANTILE_ALPHA, QUANTILE_DELTA)?;
            // MAE / Quantile hessian is the constant 0.0 (no kernel needed).
            let der2 = vec![0.0_f64; inputs.n];
            Ok((der1, der2))
        }
        // Quantile{alpha, delta} (Wave 3): the alpha-general pinball gradient
        // (the alpha/delta passed as length-1 device arrays). der2 = 0 (the
        // constant-0 vec, the Mae precedent). At alpha=0.5,delta=1e-6 the
        // gradient equals the Mae arm above (MAE == Quantile{0.5}).
        Loss::Quantile { alpha, delta } => {
            let der1 = inputs.quantile(alpha, delta)?;
            let der2 = vec![0.0_f64; inputs.n];
            Ok((der1, der2))
        }
        // Wave-1 smooth losses (D-6.1-02): all four have a real der2, so each
        // launches BOTH a gradient and a hessian kernel.
        Loss::LogCosh => {
            let der1 = inputs.binary(BinaryKernel::LogCoshGradient)?;
            let der2 = inputs.binary(BinaryKernel::LogCoshHessian)?;
            Ok((der1, der2))
        }
        Loss::Lq { q } => {
            // Upload q ONCE (manual R6): both launches read the SAME handle.
            let q_h = inputs.scalar(q);
            let der1 = inputs.param(q_h.clone(), ParamKernel::Lq, false)?;
            let der2 = inputs.param(q_h, ParamKernel::Lq, true)?;
            Ok((der1, der2))
        }
        Loss::Huber { delta } => {
            // Upload delta ONCE (manual R6): both launches read the SAME handle.
            let delta_h = inputs.scalar(delta);
            let der1 = inputs.param(delta_h.clone(), ParamKernel::Huber, false)?;
            let der2 = inputs.param(delta_h, ParamKernel::Huber, true)?;
            Ok((der1, der2))
        }
        Loss::Expectile { alpha } => {
            // Upload alpha ONCE (manual R6): both launches read the SAME handle.
            let alpha_h = inputs.scalar(alpha);
            let der1 = inputs.param(alpha_h.clone(), ParamKernel::Expectile, false)?;
            let der2 = inputs.param(alpha_h, ParamKernel::Expectile, true)?;
            Ok((der1, der2))
        }
        // Wave-2 positive-domain / link losses (D-6.1-02 / Plan 06.1-02).
        // Poisson: exp-link der (inline F::exp); gradient is a binary kernel,
        // the hessian is the unary -exp(approx) kernel (no target input).
        Loss::Poisson => {
            let der1 = inputs.binary(BinaryKernel::PoissonGradient)?;
            let der2 = inputs.unary(UnaryKernel::PoissonHessian)?;
            Ok((der1, der2))
        }
        // Tweedie: exp INSIDE the der (raw approx, NOT exp-approx); both
        // gradient and hessian carry the variance_power scalar param.
        Loss::Tweedie { variance_power } => {
            // Upload variance_power ONCE (manual R6): both launches read the SAME
            // handle.
            let variance_power_h = inputs.scalar(variance_power);
            let der1 = inputs.param(variance_power_h.clone(), ParamKernel::Tweedie, false)?;
            let der2 = inputs.param(variance_power_h, ParamKernel::Tweedie, true)?;
            Ok((der1, der2))
        }
        // MAPE: der2 = 0 (Pitfall 5 — Newton undefined). Only a gradient
        // kernel; the hessian is the constant 0.0 vec (the Mae precedent).
        Loss::Mape => {
            let der1 = inputs.binary(BinaryKernel::MapeGradient)?;
            let der2 = vec![0.0_f64; inputs.n];
            Ok((der1, der2))
        }
        // MultiClass / MultiClassOneVsAll are multi-output losses handled in
        // `compute_gradients` BEFORE the per-dimension scalar loop reaches here
        // (softmax is cross-dimension-coupled; OneVsAll needs the per-object class
        // index to test `d == target_class`). They never enter this single-dimension
        // scalar dispatch, so reject them defensively rather than silently producing
        // a wrong gradient (no `unwrap`/panic — a typed CbError).
        Loss::MultiClass | Loss::MultiClassOneVsAll => Err(CbError::Degenerate(
            "multiclass losses are dispatched in compute_gradients, not the \
             single-dimension scalar path"
                .to_owned(),
        )),
        // MultiLogloss / MultiCrossEntropy are multi-output (multilabel) losses
        // dispatched in `compute_gradients` BEFORE the per-dimension scalar loop
        // (they need the dim-major target to read `target[d*n+i]`). They never enter
        // this single-dimension scalar dispatch; reject defensively (typed CbError,
        // no `unwrap`/panic).
        Loss::MultiLogloss | Loss::MultiCrossEntropy => Err(CbError::Degenerate(
            "multilabel losses are dispatched in compute_gradients, not the \
             single-dimension scalar path"
                .to_owned(),
        )),
        // MultiQuantile (Wave 3) is a multi-output loss whose der needs the
        // per-dimension `alpha[d]` (each dimension is an independent quantile at
        // its own level). It is dispatched in `compute_gradients` BEFORE this
        // single-dimension scalar loop (which has no `alpha` slice in scope), so
        // reject it defensively rather than silently producing a wrong gradient
        // (typed CbError, no `unwrap`/panic).
        Loss::MultiQuantile { .. } => Err(CbError::Degenerate(
            "MultiQuantile is dispatched in compute_gradients (per-dimension \
             alpha[d]), not the single-dimension scalar path"
                .to_owned(),
        )),
        // RMSEWithUncertainty (Wave B, LOSS-08) is a 2-dim DIAGONAL loss COUPLED
        // through the shared residual `target - approx[0]` (the log-scale der reads
        // the mean approx), dispatched in `compute_gradients` BEFORE this
        // single-dimension scalar loop (which sees one dim's slice in isolation, so
        // it cannot compute the cross-dim residual). Reject defensively (typed
        // CbError, no `unwrap`/panic).
        Loss::RmseWithUncertainty => Err(CbError::Degenerate(
            "RMSEWithUncertainty is dispatched in compute_gradients (2-dim coupled \
             residual), not the single-dimension scalar path"
                .to_owned(),
        )),
        // QueryRMSE / QuerySoftMax (Wave A ranking losses, LOSS-04) are QUERYWISE:
        // their der is computed PER GROUP via the grouped seam
        // (`Runtime::compute_gradients_grouped` →
        // `cb_compute::calc_ders_for_queries`), NOT the pointwise per-dimension
        // scalar path. The trainer routes ranking losses to `compute_gradients_grouped`
        // (boosting.rs der site), so they never enter this single-dimension scalar
        // dispatch; reject defensively (typed CbError, no `unwrap`/panic) rather
        // than silently producing a pointwise gradient that ignores the group
        // structure.
        // PairLogit / PairLogitPairwise / LambdaMart (Wave B ranking losses,
        // LOSS-04) are likewise PAIRWISE / QUERYWISE: their der is computed PER
        // GROUP via the grouped seam, NOT this pointwise single-dimension scalar
        // path. Reject defensively (typed CbError, no `unwrap`/panic).
        //
        // YetiRank / YetiRankPairwise / StochasticRank (Wave C randomized ranking
        // losses, LOSS-04) are the SAME: their der is the per-group RNG-stream
        // sampler (YetiRank) / Monte-Carlo estimator (StochasticRank) computed
        // through the grouped seam, never this pointwise scalar path.
        Loss::QueryRmse
        | Loss::QuerySoftMax { .. }
        | Loss::PairLogit
        | Loss::PairLogitPairwise
        | Loss::LambdaMart { .. }
        | Loss::YetiRank { .. }
        | Loss::YetiRankPairwise { .. }
        | Loss::StochasticRank { .. } => Err(CbError::Degenerate(
            "ranking losses (QueryRMSE / QuerySoftMax / PairLogit / \
             PairLogitPairwise / LambdaMart / YetiRank / YetiRankPairwise / \
             StochasticRank) are dispatched through the grouped der seam \
             (compute_gradients_grouped), not the pointwise single-dimension \
             scalar path"
                .to_owned(),
        )),
        // Custom (LOSS-07) is dispatched in `compute_gradients` BEFORE the
        // per-dimension scalar loop (the user trait fills `(der1, der2)` directly
        // via `calc_ders_range`). It never enters this single-dimension scalar
        // dispatch; reject defensively (typed CbError, no `unwrap`/panic).
        Loss::Custom(_) => Err(CbError::Degenerate(
            "custom objective is dispatched in compute_gradients, not the \
             single-dimension scalar path"
                .to_owned(),
        )),
    }
}

/// Compute the MultiLogloss / MultiCrossEntropy SEPARABLE per-dimension diagonal
/// der1/der2 over the dimension-major `approx` buffer. Both losses are the SAME
/// upstream `TMultiCrossEntropyError` class (`error_functions.h:781-820`), so they
/// share THIS one der path — only the admissible target range differs (validated
/// upstream of training). Each label dimension `d` is an independent binary sigmoid
/// cross-entropy with `der1 = target[d*n+i] - sigmoid(approx[d*n+i])`,
/// `der2 = -p*(1-p)`.
///
/// Unlike the multiclass losses (per-OBJECT class index), the multilabel `target`
/// is DIM-MAJOR length `dim*n` — one `{0,1}`/`[0,1]` label per dimension per object.
/// Both outputs are dimension-major length `dim*n` (`buf[d*n+i]`), reusing the
/// diagonal-loss leaf path per dimension.
fn compute_multilabel_gradients(
    approx: &[f64],
    target: &[f64],
    dim: usize,
    n: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut der1 = vec![0.0_f64; dim * n];
    let mut der2 = vec![0.0_f64; dim * n];
    for d in 0..dim {
        for i in 0..n {
            let idx = d * n + i;
            let a = approx.get(idx).copied().unwrap_or(0.0);
            let t = target.get(idx).copied().unwrap_or(0.0);
            let (od1, od2) = cb_compute::multi_crossentropy_ders(a, t);
            if let Some(slot) = der1.get_mut(idx) {
                *slot = od1;
            }
            if let Some(slot) = der2.get_mut(idx) {
                *slot = od2;
            }
        }
    }
    (der1, der2)
}

/// Compute the MultiClass softmax COUPLED der1 (dimension-major) + PACKED symmetric
/// Hessian (per-object) over the full dimension-major `approx` buffer.
///
/// `approx` is `approx[d*n + i]` (length `k*n`); `target[i]` is object `i`'s
/// REMAPPED contiguous class index `[0, k)` (cast from `f64`). Returns
/// `(der1, der2_packed)` where:
/// - `der1` is dimension-major length `k*n` (`der1[d*n + i] = softmax_ders(...).0[d]`),
///   matching the diagonal losses' layout, and
/// - `der2_packed` is PER-OBJECT length `n * k*(k+1)/2`, object `i`'s packed
///   lower-triangular Hessian at `der2_packed[i*pk .. i*pk + pk]` (`pk = k*(k+1)/2`).
///
/// The coupled Hessian cannot ride the dimension-major `der2[d*n+i]` layout (it is
/// not diagonal), so the boosting loop reads it per-object via the packed stride.
fn compute_softmax_gradients(
    approx: &[f64],
    target: &[f64],
    k: usize,
    n: usize,
) -> CbResult<(Vec<f64>, Vec<f64>)> {
    let pk = k * (k + 1) / 2;
    let mut der1 = vec![0.0_f64; k * n];
    let mut der2_packed = vec![0.0_f64; n * pk];
    // Per-object gather of the k-dimensional approx slice (dim-major → object view).
    let mut obj_approx = vec![0.0_f64; k];
    for i in 0..n {
        for d in 0..k {
            obj_approx[d] = approx.get(d * n + i).copied().unwrap_or(0.0);
        }
        let target_class = target.get(i).copied().unwrap_or(0.0) as usize;
        // WR-05 (06.2-07): `softmax_ders` leaves der1 at `-p[d]` (no `+1`) when
        // `target_class >= k`, silently producing a degenerate gradient. Reject
        // an out-of-range class here so a mismatched (target, remap) pair fails
        // loudly instead of training a no-`+1` softmax (loss.rs:478-499).
        if target_class >= k {
            return Err(CbError::OutOfRange(format!(
                "MultiClass target_class {target_class} (object {i}) >= approx_dimension {k}"
            )));
        }
        let (od1, od2) = cb_compute::softmax_ders(&obj_approx, target_class);
        for d in 0..k {
            if let Some(slot) = der1.get_mut(d * n + i) {
                *slot = od1.get(d).copied().unwrap_or(0.0);
            }
        }
        for (j, &v) in od2.iter().enumerate() {
            if let Some(slot) = der2_packed.get_mut(i * pk + j) {
                *slot = v;
            }
        }
    }
    Ok((der1, der2_packed))
}

/// Compute the MultiClassOneVsAll SEPARABLE per-dimension diagonal der1/der2 over
/// the dimension-major `approx` buffer. Each dimension `d` is an independent binary
/// one-vs-rest sigmoid with `der1 = δ(d == class_i) - sigmoid(approx_d)`,
/// `der2 = -p*(1-p)` (`error_functions.h:746-779`). Both outputs are dimension-major
/// length `k*n` (`buf[d*n + i]`), reusing the diagonal-loss leaf path per dimension.
fn compute_onevsall_gradients(
    approx: &[f64],
    target: &[f64],
    k: usize,
    n: usize,
) -> CbResult<(Vec<f64>, Vec<f64>)> {
    let mut der1 = vec![0.0_f64; k * n];
    let mut der2 = vec![0.0_f64; k * n];
    for i in 0..n {
        let class_i = target.get(i).copied().unwrap_or(0.0) as usize;
        // WR-05 (06.2-07): reject an out-of-range class. With `class_i >= k` no
        // dimension matches `d == class_i`, so every dimension would train the
        // "rest" sigmoid — a degenerate all-negative one-vs-all target. Fail
        // loudly instead (mirrors the softmax guard above).
        if class_i >= k {
            return Err(CbError::OutOfRange(format!(
                "MultiClassOneVsAll target_class {class_i} (object {i}) >= approx_dimension {k}"
            )));
        }
        for d in 0..k {
            let a = approx.get(d * n + i).copied().unwrap_or(0.0);
            let (od1, od2) = cb_compute::multiclass_onevsall_ders(a, d == class_i);
            if let Some(slot) = der1.get_mut(d * n + i) {
                *slot = od1;
            }
            if let Some(slot) = der2.get_mut(d * n + i) {
                *slot = od2;
            }
        }
    }
    Ok((der1, der2))
}

/// Compute the RMSEWithUncertainty 2-dim DIAGONAL der1/der2 over the
/// dimension-major `approx` buffer (LOSS-08, D-6.4-04). UNLIKE the separable
/// per-dimension losses, RMSEWithUncertainty COUPLES the two dims through the
/// shared residual `diff = target - approx[0]`: the log-scale (dim 1) der depends
/// on the mean (dim 0) approx, so it cannot run as `K` independent per-dim kernel
/// launches over `approx[d*n..]`. The hessian is still DIAGONAL (each dim is an
/// independent scalar Newton step), so the outputs ride the standard
/// dimension-major `buf[d*n+i]` diagonal layout (the MultiClassOneVsAll/MultiLogloss
/// leaf path), NOT the MultiClass packed symmetric Hessian (06.4-RESEARCH Pitfall 4).
///
/// `approx` is the dim-major `[mean(0..n), log-scale(n..2n)]` buffer; `target` is
/// PER-OBJECT length `n` (a single scalar target). Both outputs are dimension-major
/// length `2*n` (`buf[d*n+i]`). Unit object weights in scope (the boosting loop
/// folds the document weight into the leaf reduction; the upstream der weight `w`
/// here is the per-object weight, `1.0` for the unweighted fixture path — matching
/// the OneVsAll/multilabel precedents which also receive unit weights).
fn compute_rmse_uncertainty_gradients(
    approx: &[f64],
    target: &[f64],
    n: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut der1 = vec![0.0_f64; 2 * n];
    let mut der2 = vec![0.0_f64; 2 * n];
    for i in 0..n {
        let a0 = approx.get(i).copied().unwrap_or(0.0);
        let a1 = approx.get(n + i).copied().unwrap_or(0.0);
        let t = target.get(i).copied().unwrap_or(0.0);
        // Unit per-object weight (the document weight is applied in the leaf
        // reduction, like the OneVsAll/multilabel arms).
        let (od1, od2) = cb_compute::rmse_with_uncertainty_ders(a0, a1, t, 1.0);
        if let Some(slot) = der1.get_mut(i) {
            *slot = od1[0];
        }
        if let Some(slot) = der1.get_mut(n + i) {
            *slot = od1[1];
        }
        if let Some(slot) = der2.get_mut(i) {
            *slot = od2[0];
        }
        if let Some(slot) = der2.get_mut(n + i) {
            *slot = od2[1];
        }
    }
    (der1, der2)
}

/// Compute the per-object `(der1, der2)` for a user [`CustomObjectiveHandle`]
/// (LOSS-07, D-6.4-05) by calling its `calc_ders_range` over the scalar
/// (`approx_dimension == 1`) `approx`/`target`, then SPLITTING the `(der1, der2)`
/// tuples into the two parallel buffers the rest of the pipeline consumes.
///
/// Unit per-object weights are passed (the empty `weights` slice == all `1.0`,
/// the upstream convention); the document weight is folded into the leaf
/// reduction downstream, like the OneVsAll / RMSEWithUncertainty arms.
///
/// Every produced der is checked FINITE (T-06.4D-02 — Tampering: a user
/// objective returning NaN/Inf must surface a typed `CbError`, never silently
/// poison leaf values). No `unwrap`/`panic`/indexing — a typed `CbError` on any
/// failure (T-06.4D-01).
fn compute_custom_gradients(
    handle: &CustomObjectiveHandle,
    approx: &[f64],
    target: &[f64],
) -> CbResult<(Vec<f64>, Vec<f64>)> {
    let n = approx.len();
    let mut ders = vec![(0.0_f64, 0.0_f64); n];
    // Empty weights == uniform 1.0 (upstream convention). The user objective
    // returns a typed CbError on any precondition violation (no panic).
    handle.0.calc_ders_range(approx, target, &[], &mut ders)?;

    let mut der1 = Vec::with_capacity(n);
    let mut der2 = Vec::with_capacity(n);
    for (i, &(d1, d2)) in ders.iter().enumerate() {
        if !d1.is_finite() || !d2.is_finite() {
            return Err(CbError::Degenerate(format!(
                "custom objective produced a non-finite derivative at object {i}: \
                 der1={d1}, der2={d2}"
            )));
        }
        der1.push(d1);
        der2.push(d2);
    }
    Ok((der1, der2))
}

/// Compute the MultiQuantile SEPARABLE per-dimension der1/der2 over the
/// dimension-major `approx` buffer (D-6.2-05). MultiQuantile is `K` INDEPENDENT
/// [`Loss::Quantile`] dimensions: each dimension `d` reuses the SAME parametric
/// quantile gradient kernel ([`launch_quantile_f64`], the scalar `Loss::Quantile`
/// arm above) over the dim-major slice `approx[d*n .. d*n+n]` with its OWN level
/// `alpha[d]` and the shared `delta`; `der2 = 0` per dimension (the Mae/Quantile
/// precedent — Exact leaf, no hessian).
///
/// The `target` stays PER-OBJECT length `n` (every dimension predicts a quantile
/// of the SAME scalar target), so each per-dimension launch passes the full
/// `target`. Both outputs are dimension-major length `dim*n` (`buf[d*n + i]`).
/// At `dim == 1` with `alpha = [a]` this is byte-identical to the scalar
/// `Loss::Quantile { alpha: a, delta }` path (the degenerate-equivalence anchor).
fn compute_multiquantile_gradients(
    approx: &[f64],
    target: &[f64],
    alpha: &[f64],
    delta: f64,
    dim: usize,
    n: usize,
) -> CbResult<(Vec<f64>, Vec<f64>)> {
    let mut der1 = Vec::with_capacity(dim * n);
    // der2 = 0 across every dimension (QUANTILE_DER2 = 0 -> Exact leaf).
    let der2 = vec![0.0_f64; dim * n];
    // ONE upload of the shared per-object `target`, reused by every dimension (manual
    // R6): only `approx_d` changes across the loop. The first dimension establishes the
    // upload; every later one swaps in just its own `approx` slice via `with_approx`.
    let mut shared: Option<DerInputs> = None;
    for d in 0..dim {
        let approx_d = approx.get(d * n..d * n + n).unwrap_or(&[]);
        let alpha_d = alpha.get(d).copied().unwrap_or(QUANTILE_ALPHA);
        // Reuse the parametric quantile kernel VERBATIM per dimension with this
        // dimension's alpha (the Loss::Quantile launcher). PROPAGATE a device launch
        // failure as a typed CbError (WR-01 / WR-05): mapping it to a zero buffer
        // would masquerade as a valid all-zero gradient for that quantile dimension,
        // silently training a degenerate (no-gradient) tree instead of surfacing the
        // backend failure. The empty-input guard already short-circuits dim*n == 0.
        let inputs = match shared.as_ref() {
            Some(s) => s.with_approx(approx_d)?,
            None => DerInputs::new(approx_d, target)?,
        };
        let der1_d = inputs.quantile(alpha_d, delta)?;
        der1.extend_from_slice(&der1_d);
        if shared.is_none() {
            shared = Some(inputs);
        }
    }
    Ok((der1, der2))
}

impl Runtime for CpuBackend {
    fn compute_gradients(
        &self,
        loss: &Loss,
        approx: &[f64],
        target: &[f64],
        approx_dimension: usize,
    ) -> CbResult<Derivatives> {
        // Shape validation (T-6.2-01a): `approx_dimension` partitions the
        // dim-major `approx` into `approx_dimension` contiguous per-dimension
        // slices of length `n`. Reject a zero dimension or a non-divisible
        // length up front with a typed CbError (no panic / no `unwrap`).
        if approx_dimension == 0 {
            return Err(CbError::LengthMismatch {
                column: "approx_dimension".to_owned(),
                expected: 1,
                actual: 0,
            });
        }
        if approx.len() % approx_dimension != 0 {
            return Err(CbError::LengthMismatch {
                column: "approx".to_owned(),
                expected: approx.len() - (approx.len() % approx_dimension),
                actual: approx.len(),
            });
        }
        let n = approx.len() / approx_dimension;
        // The multilabel losses (MultiLogloss / MultiCrossEntropy) carry a DIM-MAJOR
        // target of length `dim*n` (one label per dimension per object), unlike the
        // scalar / multiclass losses whose target is per-object length `n`. Validate
        // and dispatch them here, BEFORE the per-object `target.len() == n` check.
        let is_multilabel = matches!(loss, Loss::MultiLogloss | Loss::MultiCrossEntropy);
        if is_multilabel {
            if target.len() != approx_dimension * n {
                return Err(CbError::LengthMismatch {
                    column: "target".to_owned(),
                    expected: approx_dimension * n,
                    actual: target.len(),
                });
            }
            if approx.is_empty() {
                return Ok(Derivatives {
                    der1: Vec::new(),
                    der2: Vec::new(),
                });
            }
            let (der1, der2) = compute_multilabel_gradients(approx, target, approx_dimension, n);
            return Ok(Derivatives { der1, der2 });
        }
        // `target` stays per-object length `n` for the scalar / class losses
        // dispatched in this wave (the dim-major target widening is a later plan).
        if target.len() != n {
            return Err(CbError::LengthMismatch {
                column: "target".to_owned(),
                expected: n,
                actual: target.len(),
            });
        }
        if approx.is_empty() {
            return Ok(Derivatives {
                der1: Vec::new(),
                der2: Vec::new(),
            });
        }

        // MULTICLASS dispatch (LOSS-02): handle the two multi-output classification
        // losses BEFORE the per-dimension scalar loop. MultiClass softmax is
        // cross-dimension-COUPLED — its `der2` is a PER-OBJECT packed symmetric
        // Hessian (length `n * k*(k+1)/2`), NOT the diagonal `der2[d*n+i]` layout;
        // the boosting loop reads it via the packed stride and runs the symmetric
        // Newton solve. MultiClassOneVsAll is SEPARABLE (per-dim diagonal sigmoid),
        // so its outputs ride the standard dimension-major `buf[d*n+i]` layout and
        // reuse the scalar Newton leaf path per dimension.
        match loss {
            Loss::MultiClass => {
                let (der1, der2) = compute_softmax_gradients(approx, target, approx_dimension, n)?;
                return Ok(Derivatives { der1, der2 });
            }
            Loss::MultiClassOneVsAll => {
                let (der1, der2) = compute_onevsall_gradients(approx, target, approx_dimension, n)?;
                return Ok(Derivatives { der1, der2 });
            }
            // MultiQuantile (Wave 3, D-6.2-05): K INDEPENDENT quantile dimensions.
            // SEPARABLE — each dimension `d` reuses the scalar quantile der with its
            // OWN `alpha[d]` (the shared `delta`), `der2 = 0`. The target stays
            // PER-OBJECT length `n` (every dimension predicts a quantile of the SAME
            // scalar target), unlike the dim-major target of the multilabel losses.
            Loss::MultiQuantile { alpha, delta } => {
                if alpha.len() != approx_dimension {
                    return Err(CbError::LengthMismatch {
                        column: "MultiQuantile alpha".to_owned(),
                        expected: approx_dimension,
                        actual: alpha.len(),
                    });
                }
                let (der1, der2) = compute_multiquantile_gradients(
                    approx,
                    target,
                    alpha,
                    *delta,
                    approx_dimension,
                    n,
                )?;
                return Ok(Derivatives { der1, der2 });
            }
            // RMSEWithUncertainty (Wave B, LOSS-08 / D-6.4-04): a 2-dim DIAGONAL
            // loss COUPLED through the shared residual `target - approx[0]` (the
            // log-scale der depends on the mean approx), so it dispatches here as a
            // dedicated arm rather than the per-dim scalar loop. The target stays
            // PER-OBJECT length `n` (a single scalar target). The diagonal hessian
            // outputs ride the standard dim-major `buf[d*n+i]` layout → the existing
            // per-dim scalar Newton leaf path (NOT the MultiClass dense solve).
            Loss::RmseWithUncertainty => {
                let (der1, der2) = compute_rmse_uncertainty_gradients(approx, target, n);
                return Ok(Derivatives { der1, der2 });
            }
            // Custom user objective (LOSS-07, D-6.4-05): the user trait fills the
            // per-object `(der1, der2)` directly via `calc_ders_range` (the SAME
            // one-code-path dispatch the built-ins ride, D-6.2-03). This is a
            // CPU-side trait call (user Rust, no kernel). Scalar (per-object)
            // only in this phase — `approx_dimension == 1`. Non-finite ders are
            // REJECTED before they reach leaf estimation (T-06.4D-02 — Tampering:
            // a NaN/Inf der from a user objective must not poison leaf values).
            Loss::Custom(handle) => {
                if approx_dimension != 1 {
                    return Err(CbError::Degenerate(format!(
                        "custom objective supports approx_dimension == 1 only, got \
                         {approx_dimension}"
                    )));
                }
                let (der1, der2) = compute_custom_gradients(handle, approx, target)?;
                return Ok(Derivatives { der1, der2 });
            }
            _ => {}
        }

        // Per-dimension kernel-launch loop (D-6.2-01 / RESEARCH Pitfall 1). The
        // reduction is an OUTER loop over dimensions; each iteration launches the
        // existing scalar kernel over the dim-major slice `approx[d*n..d*n+n]` and
        // concatenates into the dim-major output (`der1[d*n+i]`). This is NOT fused
        // into a single `0..approx_dimension * n` launch: at `approx_dimension==1`
        // the loop runs once over `approx[0..n]`, so the kernel inputs and outputs
        // are byte-identical to the pre-6.2 scalar path.
        let mut der1 = Vec::with_capacity(approx.len());
        let mut der2 = Vec::with_capacity(approx.len());
        // ONE upload of the shared per-object `target` for the WHOLE separable loop
        // (manual R6): a separable multi-dimension loss evaluates the same scalar loss
        // against the same target on each dimension's `approx` slice, so only `approx`
        // changes. The first dimension establishes the upload; every later one swaps in
        // just its own slice. At `approx_dimension == 1` this is exactly one
        // `DerInputs::new`, i.e. byte-for-byte the scalar path.
        let mut shared: Option<DerInputs> = None;
        for d in 0..approx_dimension {
            let approx_d = &approx[d * n..d * n + n];
            let inputs = match shared.as_ref() {
                Some(s) => s.with_approx(approx_d)?,
                None => DerInputs::new(approx_d, target)?,
            };
            let (der1_d, der2_d) = compute_gradients_one_dim(loss, &inputs)?;
            der1.extend_from_slice(&der1_d);
            der2.extend_from_slice(&der2_d);
            if shared.is_none() {
                shared = Some(inputs);
            }
        }
        Ok(Derivatives { der1, der2 })
    }
}
