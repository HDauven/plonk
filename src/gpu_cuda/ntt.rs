// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! Number-theoretic transforms and the quotient polynomial on the GPU.

use super::driver::{
    Arg, CUDA_ERROR_INVALID_VALUE, CuDevicePtr, CuResult, CudaBuf, CudaDriver,
    Kernel, Module, Stream,
};
use crate::fast_fr::FastFr;

/// Coefficients that [`NttTables::launch_quotient`] keeps past `4 * n`.
/// Blinded polynomials of a satisfied circuit need fewer.
pub(super) const QUOTIENT_TAIL: usize = 16;

pub(super) struct NttKernels {
    coset_fold_stage8: Kernel,
    bitrev_stage8: Kernel,
    stages: Kernel,
    quotient_eval: Kernel,
    quotient_combine: Kernel,
}

impl NttKernels {
    pub(super) fn new(module: &Module<'_>) -> Result<Self, CuResult> {
        Ok(Self {
            coset_fold_stage8: module.kernel(c"ntt_coset_fold_stage8", 128)?,
            bitrev_stage8: module.kernel(c"ntt_bitrev_stage8", 128)?,
            stages: module.kernel(c"ntt_stages", 128)?,
            quotient_eval: module.kernel(c"quotient_eval_wave", 256)?,
            quotient_combine: module.kernel(c"quotient_radix8_combine", 256)?,
        })
    }

    #[cfg(test)]
    pub(super) fn all(&self) -> [Kernel; 5] {
        [
            self.coset_fold_stage8,
            self.bitrev_stage8,
            self.stages,
            self.quotient_eval,
            self.quotient_combine,
        ]
    }
}

/// Host tables that [`NttTables::upload`] copies to the device.
pub(crate) struct NttTableSource<'a> {
    pub(crate) fft_roots: &'a [FastFr],
    pub(crate) ifft_roots: &'a [FastFr],
    pub(crate) size_inv: FastFr,
    pub(crate) coset_powers: [&'a [FastFr]; 8],
    pub(crate) coset_pow_n: [FastFr; 8],
    pub(crate) vanishing_inv: [FastFr; 8],
    pub(crate) inv_twiddles: [&'a [FastFr]; 7],
    pub(crate) gen_inv_t: &'a [FastFr],
    /// `[w1, w2, w3, sn[0..7]]` of the radix-8 combination.
    pub(crate) combine_consts: [FastFr; 10],
    /// Evaluations on the 8 cosets in the order that `quotient_eval_wave`
    /// expects: `q_m, q_l, q_r, q_o, q_f, q_c, q_arith, q_range, q_logic,
    /// q_fixed, q_var, s_sigma_1..4, linear_evals, l1_evals`. Selectors that
    /// are zero on a coset may be absent.
    pub(crate) selectors: [[Option<&'a [FastFr]>; 8]; 17],
}

/// Device tables for transforms of size `n` and the quotient of one circuit.
pub(crate) struct NttTables {
    n: usize,
    log_n: u32,
    fft_roots: CudaBuf,
    ifft_roots: CudaBuf,
    size_inv: CudaBuf,
    /// Powers of each coset's generator, `n` per coset.
    coset_powers: CudaBuf,
    coset_pow_n: CudaBuf,
    inv_twiddles: CudaBuf,
    gen_inv_t: CudaBuf,
    combine_consts: CudaBuf,
    _selectors: Vec<CudaBuf>,
    /// Address of each selector, or 0 if it is zero everywhere.
    selector_ptrs: CudaBuf,
    vanishing_inv: [FastFr; 8],
}

impl NttTables {
    pub(super) fn upload(
        stream: &Stream,
        source: &NttTableSource<'_>,
    ) -> Result<Self, CuResult> {
        let n = source.gen_inv_t.len();
        // The first kernel of each transform does 8 stages, and the last one
        // scales the result.
        if !n.is_power_of_two() || n <= 256 {
            return Err(CUDA_ERROR_INVALID_VALUE);
        }
        let mut flat = Vec::with_capacity(8 * n);
        flat.extend(source.coset_powers.iter().copied().flatten());
        let coset_powers = upload(stream, &flat)?;
        flat.clear();
        flat.extend(source.inv_twiddles.iter().copied().flatten());
        let inv_twiddles = upload(stream, &flat)?;

        let mut selectors = Vec::new();
        let mut selector_ptrs = [0; 17];
        for (ptr, cosets) in selector_ptrs.iter_mut().zip(&source.selectors) {
            if cosets.iter().all(Option::is_none) {
                continue;
            }
            flat.clear();
            for coset in cosets {
                match coset {
                    Some(evals) => flat.extend_from_slice(evals),
                    None => flat.resize(flat.len() + n, FastFr::ZERO),
                }
            }
            let selector = upload(stream, &flat)?;
            *ptr = selector.ptr;
            selectors.push(selector);
        }
        Ok(Self {
            n,
            log_n: n.trailing_zeros(),
            fft_roots: upload(stream, source.fft_roots)?,
            ifft_roots: upload(stream, source.ifft_roots)?,
            size_inv: upload(stream, &[source.size_inv])?,
            coset_powers,
            coset_pow_n: upload(stream, &source.coset_pow_n)?,
            inv_twiddles,
            gen_inv_t: upload(stream, source.gen_inv_t)?,
            combine_consts: upload(stream, &source.combine_consts)?,
            _selectors: selectors,
            selector_ptrs: upload(stream, &selector_ptrs)?,
            vanishing_inv: source.vanishing_inv,
        })
    }

    pub(super) fn n(&self) -> usize {
        self.n
    }

    /// Queues the stages that the first kernel of `batch` transforms leaves.
    ///
    /// # Safety
    /// `buf` must hold `batch` polynomials of `n` elements, at a distance of
    /// `stride`.
    unsafe fn launch_last_stages(
        &self,
        kernels: &NttKernels,
        stream: &Stream,
        (buf, stride): (CuDevicePtr, usize),
        batch: usize,
        inverse: bool,
    ) -> Result<(), CuResult> {
        let roots = match inverse {
            true => &self.ifft_roots,
            false => &self.fft_roots,
        };
        let mut first = 8;
        while first < self.log_n {
            // As few passes as possible, all of about the same size.
            let left = self.log_n - first;
            let stages = left.div_ceil(left.div_ceil(8));
            let scale = match inverse && stages == left {
                true => self.size_inv.ptr,
                false => 0,
            };
            // SAFETY: the arguments match the kernel. A block transforms 256
            // elements with 128 threads.
            unsafe {
                stream.launch(
                    kernels.stages,
                    batch * (self.n / 2),
                    &[
                        Arg::U64(buf),
                        roots.into(),
                        Arg::U64(scale),
                        Arg::U32(self.log_n),
                        Arg::U32(first),
                        Arg::U32(stages),
                        stride.try_into()?,
                    ],
                )
            }?;
            first += stages;
        }
        Ok(())
    }

    /// Queues `batch` inverse transforms. The inputs follow each other at
    /// `src`, and the outputs start `dst_stride` elements apart at `dst`.
    ///
    /// # Safety
    /// `src` and `dst` must be the addresses of distinct buffers that have room
    /// for that and live until the stream is synchronized.
    pub(super) unsafe fn launch_ifft(
        &self,
        kernels: &NttKernels,
        stream: &Stream,
        src: CuDevicePtr,
        (dst, dst_stride): (CuDevicePtr, usize),
        batch: usize,
    ) -> Result<(), CuResult> {
        // SAFETY: the arguments match the kernel. A block transforms 256
        // elements with 128 threads.
        unsafe {
            stream.launch(
                kernels.bitrev_stage8,
                batch * (self.n / 2),
                &[
                    Arg::U64(src),
                    (&self.ifft_roots).into(),
                    Arg::U64(dst),
                    self.n.try_into()?,
                    Arg::U32(self.log_n),
                    dst_stride.try_into()?,
                ],
            )?;
            self.launch_last_stages(
                kernels,
                stream,
                (dst, dst_stride),
                batch,
                true,
            )
        }
    }

    /// Queues evaluating `polys` polynomials of `stride` coefficients each on
    /// the 4 cosets from `first_coset` on.
    ///
    /// # Safety
    /// `src` must hold `polys * stride` elements that live until the stream is
    /// synchronized.
    pub(super) unsafe fn launch_coset_ffts(
        &self,
        kernels: &NttKernels,
        stream: &Stream,
        src: CuDevicePtr,
        stride: usize,
        polys: usize,
        first_coset: usize,
        dst: &CudaBuf,
    ) -> Result<(), CuResult> {
        let batch = 4 * polys;
        // The kernel folds at most one multiple of `X^n`.
        if !(self.n..=2 * self.n).contains(&stride)
            || first_coset + 4 > 8
            || dst.len::<FastFr>() < batch * self.n
        {
            return Err(CUDA_ERROR_INVALID_VALUE);
        }
        // SAFETY: the arguments match the kernel. A block transforms 256
        // elements with 128 threads.
        unsafe {
            stream.launch(
                kernels.coset_fold_stage8,
                batch * (self.n / 2),
                &[
                    Arg::U64(src),
                    Arg::U64(
                        self.coset_powers.at::<FastFr>(first_coset * self.n),
                    ),
                    Arg::U64(self.coset_pow_n.at::<FastFr>(first_coset)),
                    (&self.fft_roots).into(),
                    dst.into(),
                    self.n.try_into()?,
                    Arg::U32(self.log_n),
                    stride.try_into()?,
                    polys.try_into()?,
                ],
            )?;
            self.launch_last_stages(
                kernels,
                stream,
                (dst.ptr, self.n),
                batch,
                false,
            )
        }
    }

    /// The constants that [`Self::launch_quotient`] reads.
    pub(super) fn quotient_constants(
        &self,
        challenges: &[FastFr; 36],
    ) -> [FastFr; 44] {
        let mut constants = [FastFr::ZERO; 44];
        constants[..36].copy_from_slice(challenges);
        constants[36..].copy_from_slice(&self.vanishing_inv);
        constants
    }

    /// Roots of unity `omega^i` for `i < n / 2`.
    pub(super) fn fft_roots(&self) -> &CudaBuf {
        &self.fft_roots
    }

    /// Queues the quotient of a proof. `src` holds the coefficients of `z`, the
    /// wires `a, b, c, d` and optionally the public inputs, `stride` for each.
    ///
    /// The quotient's `4 * n + QUOTIENT_TAIL` coefficients end up in
    /// `scratch.quotient`, and the inverse transforms on the 8 cosets, which
    /// determine all coefficients, in `scratch.evals`. `scratch.flags` gets bit
    /// 0 if the division has a remainder, so the circuit is not satisfied, and
    /// bit 1 if the quotient has more coefficients.
    ///
    /// # Safety
    /// `src` must hold `polys * stride` elements, and `constants` the ones of
    /// [`Self::quotient_constants`]. Both must live until the stream is
    /// synchronized.
    pub(super) unsafe fn launch_quotient(
        &self,
        kernels: &NttKernels,
        stream: &Stream,
        src: CuDevicePtr,
        stride: usize,
        polys: usize,
        constants: CuDevicePtr,
        scratch: &mut QuotientScratch,
    ) -> Result<(), CuResult> {
        if !(5..=6).contains(&polys) {
            return Err(CUDA_ERROR_INVALID_VALUE);
        }
        let n = self.n;
        scratch.evals.ensure::<FastFr>(4 * polys * n)?;
        scratch.quotient.ensure::<FastFr>(8 * n)?;

        for first_coset in [0, 4] {
            // SAFETY: the caller vouches for `src` and `constants`. The
            // arguments match the kernel, and the buffers have room for 4 and
            // 8 cosets.
            unsafe {
                self.launch_coset_ffts(
                    kernels,
                    stream,
                    src,
                    stride,
                    polys,
                    first_coset,
                    &scratch.evals,
                )?;
                stream.launch(
                    kernels.quotient_eval,
                    4 * n,
                    &[
                        (&scratch.evals).into(),
                        (&self.selector_ptrs).into(),
                        Arg::U64(constants),
                        (&scratch.quotient).into(),
                        n.try_into()?,
                        Arg::U32(self.log_n),
                        first_coset.try_into()?,
                        polys.try_into()?,
                    ],
                )?;
            }
        }
        stream.zero::<u32>(&scratch.flags, 0..1)?;
        // SAFETY: both buffers hold `8 * n` elements, and the arguments match
        // the kernel.
        unsafe {
            self.launch_ifft(
                kernels,
                stream,
                scratch.quotient.ptr,
                (scratch.evals.ptr, n),
                8,
            )?;
            stream.launch(
                kernels.quotient_combine,
                n,
                &[
                    (&scratch.evals).into(),
                    (&self.inv_twiddles).into(),
                    (&self.gen_inv_t).into(),
                    (&self.combine_consts).into(),
                    (&scratch.quotient).into(),
                    (&scratch.flags).into(),
                    n.try_into()?,
                ],
            )
        }
    }
}

/// Buffers of [`NttTables::launch_quotient`].
pub(super) struct QuotientScratch {
    pub(super) evals: CudaBuf,
    pub(super) quotient: CudaBuf,
    pub(super) flags: CudaBuf,
}

impl QuotientScratch {
    pub(super) fn new(drv: &'static CudaDriver) -> Result<Self, CuResult> {
        Ok(Self {
            evals: CudaBuf::alloc(drv, 0)?,
            quotient: CudaBuf::alloc(drv, 0)?,
            flags: CudaBuf::alloc(drv, 4)?,
        })
    }
}

/// Copies `src` to a new buffer.
pub(super) fn upload<T: Copy>(
    stream: &Stream,
    src: &[T],
) -> Result<CudaBuf, CuResult> {
    let buf = CudaBuf::alloc(stream.driver(), size_of_val(src))?;
    stream.upload_and_wait(&buf, src)?;
    Ok(buf)
}
