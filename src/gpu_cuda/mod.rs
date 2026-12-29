// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! CUDA backend for proofs, batch verification and point decoding.
//!
//! Loads the NVIDIA driver at runtime and lets it compile the embedded PTX, so
//! neither a build nor a run needs the CUDA toolkit. Every entry point returns
//! `None` for the caller to use the CPU: without a GPU, below a minimum size,
//! or if the driver reports an error.

mod driver;
mod msm;
mod ntt;
mod prover;
mod ptx;
mod tables;

use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError, TryLockError};

use blst::{blst_p1, blst_p1_affine};
use driver::{
    CuResult, CudaBuf, CudaDriver, CudaHostBuf, Kernel, Stream, SyncOnDrop,
};
use dusk_bls12_381::{BlsScalar, G1Affine};
use msm::{Bases, MsmContext, MsmScratch, Scalars};
use ntt::NttKernels;
pub(crate) use ntt::NttTableSource;
pub(crate) use prover::{
    CircuitSource, GPU_PROVER_MIN_SIZE, GpuCircuit, GpuProof,
};
use prover::{ProverArena, ProverKernels};
use rayon::prelude::*;
pub(crate) use tables::{GpuNttTables, QuotientChallenges, gpu_challenges};

use crate::blst_backend::g1_affine_to_blst;
use crate::fast_fr::FastFr;

/// Minimum point count to offload a batch-verifier variable-base MSM to GPU.
pub(crate) const GPU_VERIFY_MSM_MIN_LEN: usize = 1024;
/// Number of proofs from which the GPU decodes a batch faster than the CPU.
pub(crate) const GPU_DECODE_MIN_PROOFS: usize = 64;

/// Buffers of the variable-base MSMs of one call, and the stream that uses
/// them.
struct MsmArena {
    points: CudaBuf,
    host_points: CudaHostBuf<blst_p1_affine>,
    sums: SumArena,
}

/// The part of [`MsmArena`] for MSMs over points on the GPU.
struct SumArena {
    stream: Stream,
    scratch: MsmScratch,
    scalars: CudaBuf,
    bases: Bases,
    host_scalars: CudaHostBuf<FastFr>,
}

impl MsmArena {
    fn new(drv: &'static CudaDriver) -> Result<Self, CuResult> {
        Ok(Self {
            points: CudaBuf::alloc(drv, 0)?,
            host_points: CudaHostBuf::new(drv),
            sums: SumArena {
                stream: Stream::new(drv)?,
                scratch: MsmScratch::new(drv)?,
                scalars: CudaBuf::alloc(drv, 0)?,
                bases: Bases::empty(drv)?,
                host_scalars: CudaHostBuf::new(drv),
            },
        })
    }
}

/// Buffers of one decoding pass, and the stream that uses them.
struct DecodeArena {
    stream: Stream,
    encoded: CudaBuf,
    points: CudaBuf,
    status: CudaBuf,
    host_encoded: CudaHostBuf<u8>,
    host_points: CudaHostBuf<blst_p1_affine>,
    host_status: CudaHostBuf<u8>,
}

impl DecodeArena {
    fn new(drv: &'static CudaDriver) -> Result<Self, CuResult> {
        Ok(Self {
            stream: Stream::new(drv)?,
            encoded: CudaBuf::alloc(drv, 0)?,
            points: CudaBuf::alloc(drv, 0)?,
            status: CudaBuf::alloc(drv, 0)?,
            host_encoded: CudaHostBuf::new(drv),
            host_points: CudaHostBuf::new(drv),
            host_status: CudaHostBuf::new(drv),
        })
    }
}

struct GpuRuntime {
    drv: &'static CudaDriver,
    #[cfg(test)]
    module: driver::Module<'static>,
    msm: MsmContext,
    ntt: NttKernels,
    prover: ProverKernels,
    decode: Kernel,
    prover_arena: Mutex<ProverArena>,
    msm_arena: Mutex<MsmArena>,
    decode_arena: Mutex<DecodeArena>,
}

impl GpuRuntime {
    fn new(drv: &'static CudaDriver) -> Result<Self, CuResult> {
        let module = drv.load_ptx(&ptx::generate())?;
        Ok(Self {
            drv,
            msm: MsmContext::new(&module)?,
            ntt: NttKernels::new(&module)?,
            prover: ProverKernels::new(&module)?,
            decode: module.kernel(c"decode_g1", 128)?,
            prover_arena: Mutex::new(ProverArena::new(drv)?),
            msm_arena: Mutex::new(MsmArena::new(drv)?),
            decode_arena: Mutex::new(DecodeArena::new(drv)?),
            #[cfg(test)]
            module,
        })
    }
}

fn gpu_runtime() -> Option<&'static GpuRuntime> {
    static DRIVER: OnceLock<Option<CudaDriver>> = OnceLock::new();
    static RUNTIME: OnceLock<Option<GpuRuntime>> = OnceLock::new();
    RUNTIME
        .get_or_init(|| {
            let drv = DRIVER.get_or_init(CudaDriver::load).as_ref()?;
            try_gpu(|| GpuRuntime::new(drv))
        })
        .as_ref()
}

/// Runs driver calls and returns `None` if one fails, for the caller to use the
/// CPU.
fn try_gpu<T>(calls: impl FnOnce() -> Result<T, CuResult>) -> Option<T> {
    calls()
        .inspect_err(|code| {
            if driver::verbose() {
                eprintln!("[gpu] CUDA error {code}, using the CPU");
            }
        })
        .ok()
}

/// Locks an arena, or returns `None` for the caller to use the CPU.
///
/// The holder runs Rayon work. A Rayon worker that blocked here could be the
/// one the holder waits for, with this call nested on top of the holder's own
/// job, so workers never block. Other threads take no part in Rayon's work
/// stealing and wait for their turn.
///
/// A panic in another holder leaves nothing to repair: every pass writes the
/// buffers it reads, and [`SyncOnDrop`] has stopped the kernels of the pass
/// that unwound.
fn lock_arena<T>(arena: &Mutex<T>) -> Option<MutexGuard<'_, T>> {
    if rayon::current_thread_index().is_none() {
        return Some(arena.lock().unwrap_or_else(PoisonError::into_inner));
    }
    match arena.try_lock() {
        Ok(guard) => Some(guard),
        Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    }
}

/// Returns `true` if a CUDA GPU is present and its driver compiled the kernels.
#[cfg(test)]
pub(crate) fn is_gpu_available() -> bool {
    gpu_runtime().is_some()
}

impl SumArena {
    /// Computes an MSM for each of the `scalars` over the first of the `len`
    /// points, and runs `while_gpu_busy` meanwhile.
    ///
    /// `upload` can queue a transfer to `points`. Everything queued is done
    /// when this returns.
    fn run<const K: usize, R>(
        &mut self,
        msm: &MsmContext,
        points: &CudaBuf,
        len: usize,
        upload: impl FnOnce(&Stream) -> Result<(), CuResult>,
        scalars: [&[BlsScalar]; K],
        while_gpu_busy: impl FnOnce() -> R,
    ) -> Result<([blst_p1; K], R), CuResult> {
        self.scalars.ensure::<FastFr>(K * len)?;
        let total = scalars.iter().map(|scalars| scalars.len()).sum();
        let mut host_scalars = self.host_scalars.ensure_len(total);

        let in_flight = SyncOnDrop::new(&self.stream);
        upload(&self.stream)?;
        // The scalars of the points that an MSM leaves out are zero.
        self.stream.zero::<FastFr>(&self.scalars, 0..K * len)?;
        for (i, scalars) in scalars.into_iter().enumerate() {
            assert!(scalars.len() <= len);
            let row;
            (row, host_scalars) = host_scalars.split_at_mut(scalars.len());
            // This is a copy, too short to wake other threads for it.
            for (dst, scalar) in row.iter_mut().zip(scalars) {
                *dst = FastFr::from_bls(scalar);
            }
            // SAFETY: `in_flight` keeps the buffers until the work is done, and
            // row `i` of `K` has space for `len` scalars.
            unsafe {
                self.stream.upload(self.scalars.at::<FastFr>(i * len), row)
            }?;
        }
        // SAFETY: as above, and the buffers have the sizes of the arguments.
        let pending = unsafe {
            msm.prepare(&self.stream, &mut self.bases, points, len)?;
            self.scratch.launch(
                msm,
                &self.stream,
                &self.bases,
                Scalars {
                    ptr: self.scalars.ptr,
                    stride: len,
                    len,
                    polys: K,
                },
            )
        }?;
        let overlapped = while_gpu_busy();
        let sums = self.scratch.finish(&self.stream, pending)?;
        in_flight.finish();
        self.stream.report_profile("var-msm");
        Ok((core::array::from_fn(|i| sums[i]), overlapped))
    }
}

impl DecodeArena {
    /// Decodes `count` points into `self.points`, and runs `while_gpu_busy`
    /// meanwhile. Also returns whether all points are valid.
    ///
    /// Everything queued is done when this returns.
    fn run<R>(
        &mut self,
        decode: Kernel,
        count: usize,
        encode: impl FnOnce(&mut [[u8; 48]]),
        while_gpu_busy: impl FnOnce() -> R,
    ) -> Result<(bool, R), CuResult> {
        self.encoded.ensure::<[u8; 48]>(count)?;
        self.points.ensure::<blst_p1_affine>(count)?;
        self.status.ensure::<u8>(count)?;
        let host_encoded = self.host_encoded.ensure_len(count * 48);
        encode(host_encoded.as_chunks_mut().0);

        let in_flight = SyncOnDrop::new(&self.stream);
        // SAFETY: `in_flight` keeps the buffers until the work is done. The
        // arguments match the kernel, and each buffer has `count` elements.
        unsafe {
            self.stream.upload(self.encoded.ptr, host_encoded)?;
            self.stream.launch(
                decode,
                count,
                &[
                    (&self.encoded).into(),
                    (&self.points).into(),
                    (&self.status).into(),
                    count.try_into()?,
                ],
            )?;
        }
        let overlapped = while_gpu_busy();

        let status = self.host_status.ensure_len(count);
        // SAFETY: every bit pattern is a valid `u8`.
        unsafe { self.stream.download(status, &self.status) }?;
        in_flight.finish();
        self.stream.report_profile("decode");
        Ok((status.iter().all(|&status| status == 0), overlapped))
    }
}

/// Computes MSMs over the first of the given points in one pass on the GPU, one
/// for each of the `scalars`, and runs `while_gpu_busy` meanwhile.
pub(crate) fn msms_on_gpu<const K: usize, R>(
    points: &[G1Affine],
    scalars: [&[BlsScalar]; K],
    while_gpu_busy: impl FnOnce() -> R,
) -> Option<([blst_p1; K], R)> {
    const CHUNK: usize = 1024;
    let rt = gpu_runtime()?;
    let mut guard = lock_arena(&rt.msm_arena)?;
    let arena = &mut *guard;
    try_gpu(|| {
        rt.drv.bind_ctx()?;
        arena.points.ensure::<blst_p1_affine>(points.len())?;
        let host_points = arena.host_points.ensure_len(points.len());
        host_points
            .par_chunks_mut(CHUNK)
            .zip(points.par_chunks(CHUNK))
            .for_each(|(dst, points)| {
                for (dst, point) in dst.iter_mut().zip(points) {
                    *dst = g1_affine_to_blst(point);
                }
            });
        // SAFETY: the buffer has the length of the points, and `run` returns
        // after the transfer.
        let upload = |stream: &Stream| unsafe {
            stream.upload(arena.points.ptr, host_points)
        };
        arena.sums.run(
            &rt.msm,
            &arena.points,
            points.len(),
            upload,
            scalars,
            while_gpu_busy,
        )
    })
}

/// Decodes `count` compressed G1 points on the GPU and checks that they lie in
/// the prime-order subgroup.
///
/// `encode` writes the encodings, `while_gpu_busy` runs while the GPU works,
/// and `finish` gets the points and the result of `while_gpu_busy`.
///
/// Returns `None` for the caller to use the CPU, or an error if any point is
/// invalid.
pub(crate) fn decode_g1_on_gpu<R, T>(
    count: usize,
    encode: impl FnOnce(&mut [[u8; 48]]),
    while_gpu_busy: impl FnOnce() -> R,
    finish: impl FnOnce(&[blst_p1_affine], R) -> T,
) -> Option<Result<T, dusk_bytes::Error>> {
    let rt = gpu_runtime()?;
    let mut guard = lock_arena(&rt.decode_arena)?;
    let arena = &mut *guard;
    try_gpu(|| {
        rt.drv.bind_ctx()?;
        let (is_valid, overlapped) =
            arena.run(rt.decode, count, encode, while_gpu_busy)?;
        if !is_valid {
            return Ok(Err(dusk_bytes::Error::InvalidData));
        }
        let points = arena.host_points.ensure_len(count);
        // SAFETY: every bit pattern is a valid `blst_p1_affine`.
        unsafe { arena.stream.download(points, &arena.points) }?;
        Ok(Ok(finish(points, overlapped)))
    })
}

/// Decodes points as [`decode_g1_on_gpu`] and computes MSMs over them as
/// [`msms_on_gpu`], without moving the points off the GPU.
///
/// `scalars` runs while the GPU decodes, and `while_gpu_busy` gets what it
/// returned beside the scalars. An invalid point takes precedence over an error
/// of `scalars`.
pub(crate) fn decode_and_msms_on_gpu<const K: usize, S, R, E>(
    count: usize,
    encode: impl FnOnce(&mut [[u8; 48]]),
    scalars: impl FnOnce() -> Result<([Vec<BlsScalar>; K], S), E>,
    while_gpu_busy: impl FnOnce(S) -> R,
) -> Option<Result<([blst_p1; K], R), E>>
where
    E: From<dusk_bytes::Error>,
{
    let rt = gpu_runtime()?;
    // Only this function holds two arenas, so the order cannot deadlock.
    let mut decode_guard = lock_arena(&rt.decode_arena)?;
    let mut msm_guard = lock_arena(&rt.msm_arena)?;
    let (decoder, msm) = (&mut *decode_guard, &mut *msm_guard);
    try_gpu(|| {
        rt.drv.bind_ctx()?;
        let (is_valid, scalars) =
            decoder.run(rt.decode, count, encode, scalars)?;
        if !is_valid {
            return Ok(Err(dusk_bytes::Error::InvalidData.into()));
        }
        let (scalars, rest) = match scalars {
            Ok(scalars) => scalars,
            Err(error) => return Ok(Err(error)),
        };
        msm.sums
            .run(
                &rt.msm,
                &decoder.points,
                count,
                |_| Ok(()),
                scalars.each_ref().map(|scalars| &scalars[..]),
                || while_gpu_busy(rest),
            )
            .map(Ok)
    })
}

#[cfg(test)]
mod tests;
