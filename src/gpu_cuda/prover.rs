// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! The rounds of a proof on the GPU.
//!
//! All polynomials stay in device memory from the first round to the last. Only
//! the witnesses go there, and only commitments and evaluations come back. See
//! [`ptx::poly`](super::ptx::poly) for the kernels.

use alloc::vec::Vec;
use std::sync::{MutexGuard, OnceLock};

use blst::{blst_p1, blst_p1_affine};
use dusk_bls12_381::{BlsScalar, G1Affine};
use rayon::prelude::*;

use super::driver::{
    Arg, CUDA_ERROR_INVALID_VALUE, CuDevicePtr, CuResult, CudaBuf, CudaDriver,
    CudaHostBuf, Kernel, Module, Stream,
};
use super::msm::{Bases, MsmScratch, Scalars};
use super::ntt::{NttTables, QUOTIENT_TAIL, QuotientScratch, upload};
use super::ptx::poly::{SWEEP_CHUNK, SWEEP_JOB_BYTES, TERM_BYTES};
use super::tables::GpuNttTables;
use super::{GpuRuntime, gpu_runtime, lock_arena, try_gpu};
use crate::blst_backend::{blst_p1s_to_g1_affines, fr_invert_nonzero};
use crate::composer::Composer;
use crate::composer::permutation::constants::{K1, K2, K3};
use crate::fast_fr::FastFr;

/// Smallest domain to prove on the GPU.
pub(crate) const GPU_PROVER_MIN_SIZE: usize = 4096;

/// Coefficients per polynomial above the domain size: blinders, or the tail of
/// the quotient's last part.
const TAIL: usize = QUOTIENT_TAIL;
/// Polynomials that one round folds at most.
const MAX_ROWS: usize = 15;
/// Room for the constants, jobs and terms of all kernels of a proof.
const STAGING_WORDS: usize = 4096;

pub(super) struct ProverKernels {
    gather_wires: Kernel,
    scatter: Kernel,
    blind: Kernel,
    permutation_factors: Kernel,
    permutation_products: Kernel,
    products: SweepKernels,
    horner: SweepKernels,
    split_quotient: Kernel,
    lincomb: Kernel,
}

#[derive(Clone, Copy)]
struct SweepKernels {
    fold: Kernel,
    scan: Kernel,
}

impl ProverKernels {
    pub(super) fn new(module: &Module<'_>) -> Result<Self, CuResult> {
        let kernel = |name| module.kernel(name, 256);
        Ok(Self {
            gather_wires: kernel(c"prover_gather_wires")?,
            scatter: kernel(c"prover_scatter")?,
            blind: kernel(c"prover_blind")?,
            permutation_factors: kernel(c"prover_permutation_factors")?,
            permutation_products: kernel(c"prover_permutation_products")?,
            products: SweepKernels {
                fold: kernel(c"prover_fold_product")?,
                scan: kernel(c"prover_scan_product")?,
            },
            horner: SweepKernels {
                fold: kernel(c"prover_fold_horner")?,
                scan: kernel(c"prover_scan_horner")?,
            },
            split_quotient: kernel(c"prover_split_quotient")?,
            lincomb: kernel(c"prover_lincomb")?,
        })
    }

    #[cfg(test)]
    pub(super) fn all(&self) -> [Kernel; 11] {
        [
            self.gather_wires,
            self.scatter,
            self.blind,
            self.permutation_factors,
            self.permutation_products,
            self.products.fold,
            self.products.scan,
            self.horner.fold,
            self.horner.scan,
            self.split_quotient,
            self.lincomb,
        ]
    }
}

/// Small inputs of the kernels of one proof. Each gets its own place, so
/// staging one never waits for kernels that read another.
struct Staging {
    host: CudaHostBuf<u64>,
    device: CudaBuf,
    used: usize,
}

impl Staging {
    fn new(drv: &'static CudaDriver) -> Result<Self, CuResult> {
        let mut host = CudaHostBuf::new(drv);
        // Allocate the full staging buffer once before any asynchronous upload
        // so `push` never reallocates or drops a fallback buffer mid-transfer.
        let _ = host.ensure_len(STAGING_WORDS);
        Ok(Self {
            host,
            device: CudaBuf::alloc(drv, STAGING_WORDS * size_of::<u64>())?,
            used: 0,
        })
    }

    /// Queues a copy of `words` to the device and returns their address.
    ///
    /// # Safety
    /// The stream must be synchronized before `self` is dropped and before
    /// `self.used` goes down.
    unsafe fn push(
        &mut self,
        stream: &Stream,
        words: impl Iterator<Item = u64>,
    ) -> Result<CuDevicePtr, CuResult> {
        let start = self.used;
        // SAFETY: `Staging::new` initialized `STAGING_WORDS` entries, and
        // `[start..STAGING_WORDS]` is disjoint from `[0..start]` in flight.
        let free = unsafe { self.host.tail_mut(start, STAGING_WORDS) };
        let mut len = 0;
        for word in words {
            *free.get_mut(len).ok_or(CUDA_ERROR_INVALID_VALUE)? = word;
            len += 1;
        }
        self.used += len;
        let address = self.device.at::<u64>(start);
        // SAFETY: the device buffer is as long as the host buffer, whose part
        // is not written again before `self.used` goes down.
        unsafe { stream.upload(address, &free[..len]) }?;
        Ok(address)
    }

    /// [`Self::push`] for scalars.
    ///
    /// # Safety
    /// Those of [`Self::push`].
    unsafe fn push_scalars(
        &mut self,
        stream: &Stream,
        scalars: impl IntoIterator<Item = FastFr>,
    ) -> Result<CuDevicePtr, CuResult> {
        // SAFETY: the caller's.
        unsafe { self.push(stream, scalars.into_iter().flat_map(|s| s.0)) }
    }
}

/// An array that a sweep folds or scans, and the point at which it takes a
/// polynomial.
#[derive(Clone, Copy)]
struct Row {
    src: CuDevicePtr,
    len: usize,
    x: FastFr,
}

/// Elements of all levels above an array of `len` elements.
const fn folded_len(mut len: usize) -> usize {
    let mut total = 0;
    loop {
        len = len.div_ceil(SWEEP_CHUNK);
        total += len;
        if len <= 1 {
            return total;
        }
    }
}

/// Queues folding `rows`, and the results, until one element of each is left.
/// Returns the rows of every level. The last elements follow each other.
///
/// # Safety
/// The rows must live until the stream is synchronized, `levels` must have room
/// for [`folded_len`] of each, and see [`Staging::push`].
unsafe fn launch_folds(
    kernels: SweepKernels,
    stream: &Stream,
    staging: &mut Staging,
    levels: &CudaBuf,
    rows: Vec<Row>,
) -> Result<Vec<Vec<Row>>, CuResult> {
    let mut used = 0;
    let mut below = rows;
    let mut out = Vec::new();
    loop {
        let chunks = below
            .iter()
            .map(|row| row.len.div_ceil(SWEEP_CHUNK))
            .max()
            .unwrap_or(0);
        let above: Vec<_> = below
            .iter()
            .enumerate()
            .map(|(i, row)| Row {
                src: levels.at::<FastFr>(used + i * chunks),
                len: row.len.div_ceil(SWEEP_CHUNK),
                x: (0..SWEEP_CHUNK.ilog2())
                    .fold(row.x, |x, _| crate::fast_fr::mul_portable(x, x)),
            })
            .collect();
        used += chunks * below.len();
        let dst = above.iter().map(|row| row.src);
        // SAFETY: the caller's, and `above` lies in `levels`.
        unsafe {
            launch_sweep(kernels.fold, stream, staging, &below, None, dst)?;
        }
        out.push(core::mem::replace(&mut below, above));
        if chunks <= 1 {
            out.push(below);
            return Ok(out);
        }
    }
}

/// Queues replacing each element of the rows that [`launch_folds`] returned
/// `levels` for by the accumulator before it.
///
/// # Safety
/// Those of [`launch_folds`].
unsafe fn launch_scans(
    kernels: SweepKernels,
    stream: &Stream,
    staging: &mut Staging,
    levels: &[Vec<Row>],
) -> Result<(), CuResult> {
    let (_totals, levels) = levels.split_last().expect("at least one level");
    let mut carries = None;
    for rows in levels.iter().rev() {
        let dst = rows.iter().map(|row| row.src);
        // SAFETY: the caller's.
        unsafe {
            launch_sweep(kernels.scan, stream, staging, rows, carries, dst)?;
        }
        carries = Some(&rows[..]);
    }
    Ok(())
}

/// Queues one fold or scan of `rows` to the addresses `dst`.
///
/// # Safety
/// `rows`, `carries` and `dst` must be addresses with room for the elements and
/// chunks of `rows`, which live until the stream is synchronized. See also
/// [`Staging::push`].
unsafe fn launch_sweep(
    kernel: Kernel,
    stream: &Stream,
    staging: &mut Staging,
    rows: &[Row],
    carries: Option<&[Row]>,
    dst: impl Iterator<Item = CuDevicePtr>,
) -> Result<(), CuResult> {
    let jobs = rows
        .iter()
        .zip(dst)
        .enumerate()
        .flat_map(|(i, (row, dst))| {
            let carry = carries.map_or(0, |carries| carries[i].src);
            let [x0, x1, x2, x3] = row.x.0;
            let job = [row.src, carry, dst, x0, x1, x2, x3, row.len as u64];
            const { assert!(size_of_val(&[0u64; 8]) == SWEEP_JOB_BYTES) };
            job
        });
    let chunks = rows
        .iter()
        .map(|row| row.len.div_ceil(SWEEP_CHUNK))
        .max()
        .unwrap_or(0);
    let threads = chunks * rows.len();
    // SAFETY: the caller's, and the arguments match the kernel.
    unsafe {
        let jobs = staging.push(stream, jobs)?;
        stream.launch(
            kernel,
            threads,
            &[Arg::U64(jobs), chunks.try_into()?, threads.try_into()?],
        )
    }
}

/// Host data of a circuit.
pub(crate) struct CircuitSource<'a> {
    /// The commitment key.
    pub(crate) powers: Vec<blst_p1_affine>,
    pub(crate) ntt: GpuNttTables,
    /// Evaluations of `s_sigma_1..4` on the domain.
    pub(crate) sigmas: [&'a [BlsScalar]; 4],
    /// Coefficients of `q_m, q_l, q_r, q_o, q_f, q_c, q_range, q_logic,
    /// q_fixed, q_var, s_sigma_4, s_sigma_1, s_sigma_2, s_sigma_3, q_arith`.
    pub(crate) polynomials: [&'a [BlsScalar]; 15],
    pub(crate) public_input_indexes: &'a [usize],
}

/// What the device keeps of a circuit between proofs.
pub(crate) struct GpuCircuit {
    bases: Bases,
    ntt: NttTables,
    sigmas: CudaBuf,
    /// `n` coefficients of each of [`CircuitSource::polynomials`].
    polynomials: CudaBuf,
    public_input_indexes: CudaBuf,
}

impl GpuCircuit {
    fn upload(
        rt: &GpuRuntime,
        stream: &Stream,
        source: &CircuitSource<'_>,
    ) -> Result<Self, CuResult> {
        let ntt = NttTables::upload(stream, &source.ntt.as_source())?;
        let n = ntt.n();
        let flatten = |polys: &[&[BlsScalar]]| {
            let mut flat = vec![FastFr::ZERO; polys.len() * n];
            flat.par_chunks_exact_mut(n)
                .zip(polys)
                .for_each(|(dst, src)| {
                    for (d, s) in dst.iter_mut().zip(*src) {
                        *d = FastFr::from_bls(s);
                    }
                });
            flat
        };
        let indexes = source
            .public_input_indexes
            .iter()
            .map(|&index| match index < n {
                true => Ok(index as u32),
                false => Err(CUDA_ERROR_INVALID_VALUE),
            })
            .collect::<Result<Vec<_>, _>>()?;
        if source.powers.len() < n + 3
            || source.sigmas.iter().any(|evals| evals.len() != n)
            || source.polynomials.iter().any(|poly| poly.len() > n)
        {
            return Err(CUDA_ERROR_INVALID_VALUE);
        }
        Ok(Self {
            bases: rt.msm.precompute(stream, &source.powers)?,
            ntt,
            sigmas: upload(stream, &flatten(&source.sigmas))?,
            polynomials: upload(stream, &flatten(&source.polynomials))?,
            public_input_indexes: upload(stream, &indexes)?,
        })
    }
}

/// Buffers of one proof, and the stream that uses them.
pub(super) struct ProverArena {
    pub(super) stream: Stream,
    staging: Staging,
    host_rows: CudaHostBuf<u32>,
    rows: CudaBuf,
    /// The witnesses, and the public inputs after them.
    host_scalars: CudaHostBuf<FastFr>,
    scalars: CudaBuf,
    /// Evaluations of the wires and the public inputs, `n` each.
    evals: CudaBuf,
    /// Factors of the permutation polynomial, then its evaluations.
    factors: CudaBuf,
    /// Coefficients of `z`, the wires and the public inputs, `n + TAIL` each.
    coeffs: CudaBuf,
    quotient: QuotientScratch,
    /// The 4 parts of the quotient, `n + TAIL` each.
    parts: CudaBuf,
    /// The 2 opening polynomials, `n + TAIL` each.
    openings: CudaBuf,
    levels: CudaBuf,
    msm: MsmScratch,
    host_flags: CudaHostBuf<u32>,
    host_values: CudaHostBuf<FastFr>,
}

impl ProverArena {
    pub(super) fn new(drv: &'static CudaDriver) -> Result<Self, CuResult> {
        let empty = || CudaBuf::alloc(drv, 0);
        Ok(Self {
            stream: Stream::new(drv)?,
            staging: Staging::new(drv)?,
            host_rows: CudaHostBuf::new(drv),
            rows: empty()?,
            host_scalars: CudaHostBuf::new(drv),
            scalars: empty()?,
            evals: empty()?,
            factors: empty()?,
            coeffs: empty()?,
            quotient: QuotientScratch::new(drv)?,
            parts: empty()?,
            openings: empty()?,
            levels: empty()?,
            msm: MsmScratch::new(drv)?,
            host_flags: CudaHostBuf::new(drv),
            host_values: CudaHostBuf::new(drv),
        })
    }

    /// Makes room for proofs on a domain of size `n`.
    fn ensure(&mut self, n: usize) -> Result<(), CuResult> {
        let stride = n + TAIL;
        self.rows.ensure::<[u32; 4]>(n)?;
        self.evals.ensure::<FastFr>(5 * n)?;
        self.factors.ensure::<FastFr>(2 * n)?;
        self.coeffs.ensure::<FastFr>(6 * stride)?;
        self.parts.ensure::<FastFr>(4 * stride)?;
        self.openings.ensure::<FastFr>(2 * stride)?;
        self.levels.ensure::<FastFr>(MAX_ROWS * folded_len(stride))
    }
}

/// A proof in progress, which has the GPU's prover buffers to itself.
///
/// Each round returns `None` if the driver fails, or if the CPU has to decide
/// what is wrong with the proof. Then drop this and prove on the CPU.
pub(crate) struct GpuProof<'a> {
    rt: &'static GpuRuntime,
    circuit: &'a GpuCircuit,
    /// Whether the public inputs are not all zero.
    has_public_inputs: bool,
    arena: MutexGuard<'static, ProverArena>,
}

impl Drop for GpuProof<'_> {
    fn drop(&mut self) {
        // Queued kernels must stop before another proof gets the buffers.
        let _ = self.arena.stream.synchronize();
        self.arena.stream.report_profile("proof");
    }
}

impl<'a> GpuProof<'a> {
    /// Starts a proof of the circuit in `cell`, which the first proof fills
    /// from `source`.
    pub(crate) fn start<'b>(
        cell: &'a OnceLock<GpuCircuit>,
        source: impl FnOnce() -> CircuitSource<'b>,
    ) -> Option<Self> {
        let rt = gpu_runtime()?;
        let mut arena = lock_arena(&rt.prover_arena)?;
        // The arena's lock keeps other proofs away from the cell, so this never
        // blocks a Rayon worker. Transient upload errors leave the cell empty
        // so later proofs can retry once VRAM is available.
        let circuit = match cell.get() {
            Some(circuit) => circuit,
            None => {
                let built = try_gpu(|| {
                    rt.drv.bind_ctx()?;
                    GpuCircuit::upload(rt, &arena.stream, &source())
                })?;
                let _ = cell.set(built);
                cell.get()?
            }
        };
        try_gpu(|| {
            rt.drv.bind_ctx()?;
            arena.ensure(circuit.ntt.n())
        })?;
        // The last proof synchronized the stream.
        arena.staging.used = 0;
        Some(Self {
            rt,
            circuit,
            has_public_inputs: false,
            arena,
        })
    }

    /// Round 1: interpolates and blinds the wires, and commits to them.
    ///
    /// The blinders are 3 for each of `a` and `b`, 2 for `c` and 3 for `d`.
    pub(crate) fn commit_wires(
        &mut self,
        composer: &Composer,
        public_inputs: &[BlsScalar],
        blinders: &[BlsScalar; 11],
    ) -> Option<[G1Affine; 4]> {
        // One thread copies this in the time that it takes to wake another.
        const CHUNK: usize = 1 << 15;
        let n = self.circuit.ntt.n();
        let kernels = &self.rt.prover;
        let arena = &mut *self.arena;
        let stream = &arena.stream;
        self.has_public_inputs =
            public_inputs.iter().any(|pi| *pi != BlsScalar::zero());
        let polys = if self.has_public_inputs { 5 } else { 4 };

        let witnesses = &composer.witnesses[..];
        let row_count = composer.constraints();
        let count = witnesses.len();
        let sums = try_gpu(|| {
            if row_count > n
                || self.circuit.public_input_indexes.len::<u32>()
                    < public_inputs.len()
            {
                return Err(CUDA_ERROR_INVALID_VALUE);
            }
            let scalars =
                arena.host_scalars.ensure_len(count + public_inputs.len());
            let (host_witnesses, host_inputs) = scalars.split_at_mut(count);
            host_witnesses
                .par_chunks_mut(CHUNK)
                .zip(witnesses.par_chunks(CHUNK))
                .for_each(|(dst, src)| {
                    for (d, s) in dst.iter_mut().zip(src) {
                        *d = FastFr::from_bls(s);
                    }
                });
            for (d, s) in host_inputs.iter_mut().zip(public_inputs) {
                *d = FastFr::from_bls(s);
            }
            let rows = arena.host_rows.ensure_len(4 * row_count);
            let in_range = rows
                .par_chunks_mut(4 * CHUNK)
                .enumerate()
                .map(|(chunk, dst)| {
                    let (dst, _) = dst.as_chunks_mut::<4>();
                    let mut in_range = true;
                    for (i, dst) in dst.iter_mut().enumerate() {
                        *dst = composer.wires(chunk * CHUNK + i).map(|wire| {
                            in_range &= wire.index() < count;
                            wire.index() as u32
                        });
                    }
                    in_range
                })
                .reduce(|| true, |a, b| a && b);
            // A witness index is a device address.
            if !in_range {
                return Err(CUDA_ERROR_INVALID_VALUE);
            }

            arena.scalars.ensure::<FastFr>(scalars.len())?;
            let input_evals = arena.evals.at::<FastFr>(4 * n);
            let mut tails = [[FastFr::ZERO; TAIL]; 5];
            for (tail, blinders) in tails.iter_mut().zip([
                &blinders[..3],
                &blinders[3..6],
                &blinders[6..8],
                &blinders[8..],
            ]) {
                for (d, s) in tail.iter_mut().zip(blinders) {
                    *d = FastFr::from_bls(s);
                }
            }
            // SAFETY: `self` synchronizes the stream before it releases the
            // buffers, which `ensure` made large enough. The arguments match
            // the kernels, and the indices are in range.
            let pending = unsafe {
                stream.upload(arena.scalars.ptr, scalars)?;
                stream.upload(arena.rows.ptr, rows)?;
                stream.launch(
                    kernels.gather_wires,
                    4 * n,
                    &[
                        (&arena.scalars).into(),
                        (&arena.rows).into(),
                        (&arena.evals).into(),
                        row_count.try_into()?,
                        n.try_into()?,
                        (4 * n).try_into()?,
                    ],
                )?;
                if polys == 5 {
                    stream.zero::<FastFr>(&arena.evals, 4 * n..5 * n)?;
                    stream.launch(
                        kernels.scatter,
                        public_inputs.len(),
                        &[
                            Arg::U64(arena.scalars.at::<FastFr>(count)),
                            (&self.circuit.public_input_indexes).into(),
                            Arg::U64(input_evals),
                            public_inputs.len().try_into()?,
                        ],
                    )?;
                }
                self.circuit.ntt.launch_ifft(
                    &self.rt.ntt,
                    stream,
                    arena.evals.ptr,
                    (arena.coeffs.at::<FastFr>(n + TAIL), n + TAIL),
                    polys,
                )?;
                launch_blind(
                    kernels,
                    stream,
                    &mut arena.staging,
                    (arena.coeffs.at::<FastFr>(n + TAIL), n),
                    tails[..polys].as_flattened(),
                )?;
                arena.msm.launch(
                    &self.rt.msm,
                    stream,
                    &self.circuit.bases,
                    Scalars {
                        ptr: arena.coeffs.at::<FastFr>(n + TAIL),
                        stride: n + TAIL,
                        len: n + 3,
                        polys: 4,
                    },
                )
            }?;
            arena.msm.finish(stream, pending)
        })?;
        Some(to_affine(&sums))
    }

    /// Round 2: computes the permutation polynomial and commits to it.
    pub(crate) fn commit_permutation(
        &mut self,
        beta: &BlsScalar,
        gamma: &BlsScalar,
        blinders: &[BlsScalar; 3],
    ) -> Option<G1Affine> {
        let n = self.circuit.ntt.n();
        let kernels = &self.rt.prover;
        let arena = &mut *self.arena;
        let stream = &arena.stream;
        let constants = [*beta, beta * K1, beta * K2, beta * K3, *gamma];
        let mut tail = [FastFr::ZERO; TAIL];
        for (d, s) in tail.iter_mut().zip(blinders) {
            *d = FastFr::from_bls(s);
        }
        let numerators = arena.factors.at::<FastFr>(0);
        let denominators = arena.factors.at::<FastFr>(n);
        let sums = try_gpu(|| {
            let product = arena.host_values.ensure_len(1);
            // SAFETY: `self` synchronizes the stream before it releases the
            // buffers, which `ensure` made large enough. The arguments match
            // the kernels, which write reduced elements.
            unsafe {
                let constants = arena.staging.push_scalars(
                    stream,
                    constants.iter().map(FastFr::from_bls),
                )?;
                stream.launch(
                    kernels.permutation_factors,
                    n,
                    &[
                        (&arena.evals).into(),
                        (&self.circuit.sigmas).into(),
                        self.circuit.ntt.fft_roots().into(),
                        Arg::U64(constants),
                        Arg::U64(numerators),
                        Arg::U64(denominators),
                        n.try_into()?,
                    ],
                )?;
                let rows = [numerators, denominators].map(|src| Row {
                    src,
                    len: n,
                    x: FastFr::ONE,
                });
                let levels = launch_folds(
                    kernels.products,
                    stream,
                    &mut arena.staging,
                    &arena.levels,
                    rows.to_vec(),
                )?;
                let totals = levels.last().expect("at least one level");
                stream.queue_download(product, totals[1].src)?;
                launch_scans(
                    kernels.products,
                    stream,
                    &mut arena.staging,
                    &levels,
                )?;
            }
            stream.synchronize()?;
            // The CPU reports a zero denominator.
            if product[0].is_zero() {
                return Ok(None);
            }
            let inverse = fr_invert_nonzero(&product[0].to_bls());
            // SAFETY: as above.
            let pending = unsafe {
                let inverse = arena
                    .staging
                    .push_scalars(stream, [FastFr::from_bls(&inverse)])?;
                stream.launch(
                    kernels.permutation_products,
                    n,
                    &[
                        Arg::U64(numerators),
                        Arg::U64(denominators),
                        Arg::U64(inverse),
                        Arg::U64(numerators),
                        n.try_into()?,
                    ],
                )?;
                self.circuit.ntt.launch_ifft(
                    &self.rt.ntt,
                    stream,
                    numerators,
                    (arena.coeffs.ptr, n + TAIL),
                    1,
                )?;
                launch_blind(
                    kernels,
                    stream,
                    &mut arena.staging,
                    (arena.coeffs.ptr, n),
                    &tail,
                )?;
                arena.msm.launch(
                    &self.rt.msm,
                    stream,
                    &self.circuit.bases,
                    Scalars {
                        ptr: arena.coeffs.ptr,
                        stride: n + TAIL,
                        len: n + 3,
                        polys: 1,
                    },
                )
            }?;
            arena.msm.finish(stream, pending).map(Some)
        })??;
        let [sum] = to_affine(&sums);
        Some(sum)
    }

    /// Round 3: computes the quotient, splits and blinds it, and commits to the
    /// parts.
    pub(crate) fn commit_quotient(
        &mut self,
        challenges: &[FastFr; 36],
        blinders: &[BlsScalar; 3],
    ) -> Option<[G1Affine; 4]> {
        let n = self.circuit.ntt.n();
        let limit = self.max_len();
        let arena = &mut *self.arena;
        let stream = &arena.stream;
        let sums = try_gpu(|| {
            let flags = arena.host_flags.ensure_len(1);
            // SAFETY: `self` synchronizes the stream before it releases the
            // buffers, which `ensure` made large enough. The arguments match
            // the kernels.
            let pending = unsafe {
                let constants = arena.staging.push_scalars(
                    stream,
                    self.circuit.ntt.quotient_constants(challenges),
                )?;
                self.circuit.ntt.launch_quotient(
                    &self.rt.ntt,
                    stream,
                    arena.coeffs.ptr,
                    n + TAIL,
                    if self.has_public_inputs { 6 } else { 5 },
                    constants,
                    &mut arena.quotient,
                )?;
                let blinders = arena.staging.push_scalars(
                    stream,
                    blinders.iter().map(FastFr::from_bls),
                )?;
                let threads = 4 * (n + TAIL);
                stream.launch(
                    self.rt.prover.split_quotient,
                    threads,
                    &[
                        (&arena.quotient.quotient).into(),
                        (&arena.parts).into(),
                        Arg::U64(blinders),
                        (&arena.quotient.flags).into(),
                        n.try_into()?,
                        (n + TAIL).try_into()?,
                        limit.try_into()?,
                        threads.try_into()?,
                    ],
                )?;
                stream.queue_download(flags, arena.quotient.flags.ptr)?;
                arena.msm.launch(
                    &self.rt.msm,
                    stream,
                    &self.circuit.bases,
                    Scalars {
                        ptr: arena.parts.ptr,
                        stride: n + TAIL,
                        len: limit,
                        polys: 4,
                    },
                )
            }?;
            let sums = arena.msm.finish(stream, pending)?;
            // The CPU finds out whether the circuit is not satisfied or the
            // quotient is too long.
            Ok((flags[0] == 0).then_some(sums))
        })??;
        Some(to_affine(&sums))
    }

    /// Round 4: evaluates `a, b, c, d, s_sigma_1, s_sigma_2, s_sigma_3` at `z`,
    /// then `z, a, b, d` at `z_w`, then `q_arith, q_c, q_l, q_r` at `z`.
    pub(crate) fn evaluate(
        &mut self,
        z: &BlsScalar,
        z_w: &BlsScalar,
    ) -> Option<[BlsScalar; 15]> {
        let (at_z, at_z_w) = (FastFr::from_bls(z), FastFr::from_bls(z_w));
        let fixed = |index| (self.polynomial(index), at_z);
        let rows: [_; MAX_ROWS] = [
            (self.coeffs(1), at_z),
            (self.coeffs(2), at_z),
            (self.coeffs(3), at_z),
            (self.coeffs(4), at_z),
            fixed(11),
            fixed(12),
            fixed(13),
            (self.coeffs(0), at_z_w),
            (self.coeffs(1), at_z_w),
            (self.coeffs(2), at_z_w),
            (self.coeffs(4), at_z_w),
            fixed(14),
            fixed(5),
            fixed(1),
            fixed(2),
        ]
        .map(|((src, len), x)| Row { src, len, x });

        let arena = &mut *self.arena;
        let stream = &arena.stream;
        try_gpu(|| {
            let values = arena.host_values.ensure_len(rows.len());
            // SAFETY: `self` synchronizes the stream before it releases the
            // buffers. The kernels write reduced elements.
            unsafe {
                let levels = launch_folds(
                    self.rt.prover.horner,
                    stream,
                    &mut arena.staging,
                    &arena.levels,
                    rows.to_vec(),
                )?;
                let totals = levels.last().expect("at least one level");
                stream.queue_download(values, totals[0].src)?;
            }
            stream.synchronize()?;
            Ok(core::array::from_fn(|i| values[i].to_bls()))
        })
    }

    /// Round 5: divides two sums of polynomials by `X - z` and `X - z_w`, and
    /// commits to the quotients.
    ///
    /// `w_z` holds the scalars of `q_m, q_l, q_r, q_o, q_f, q_c, q_range,
    /// q_logic, q_fixed, q_var, z, s_sigma_4`, the 4 parts of the quotient,
    /// `a, b, c, d, s_sigma_1, s_sigma_2, s_sigma_3, q_arith`, and `w_z_w`
    /// those of `z, a, b, d`.
    pub(crate) fn commit_openings(
        &mut self,
        [z, z_w]: [&BlsScalar; 2],
        w_z: &[BlsScalar; 24],
        w_z_w: &[BlsScalar; 4],
    ) -> Option<[G1Affine; 2]> {
        let n = self.circuit.ntt.n();
        let limit = self.max_len();
        let w_z_polys = [
            self.polynomial(0),
            self.polynomial(1),
            self.polynomial(2),
            self.polynomial(3),
            self.polynomial(4),
            self.polynomial(5),
            self.polynomial(6),
            self.polynomial(7),
            self.polynomial(8),
            self.polynomial(9),
            self.coeffs(0),
            self.polynomial(10),
            self.part(0),
            self.part(1),
            self.part(2),
            self.part(3),
            self.coeffs(1),
            self.coeffs(2),
            self.coeffs(3),
            self.coeffs(4),
            self.polynomial(11),
            self.polynomial(12),
            self.polynomial(13),
            self.polynomial(14),
        ];
        let w_z_w_polys = [0, 1, 2, 4].map(|index| self.coeffs(index));

        let arena = &mut *self.arena;
        let stream = &arena.stream;
        let openings =
            [0, 1].map(|i| arena.openings.at::<FastFr>(i * (n + TAIL)));
        let sums = try_gpu(|| {
            // SAFETY: `self` synchronizes the stream before it releases the
            // buffers, which `ensure` made large enough. The arguments match
            // the kernels.
            let pending = unsafe {
                for (polys, scalars, dst) in [
                    (&w_z_polys[..], &w_z[..], openings[0]),
                    (&w_z_w_polys[..], &w_z_w[..], openings[1]),
                ] {
                    let terms = polys.iter().zip(scalars).flat_map(
                        |(&(src, len), scalar)| {
                            let [s0, s1, s2, s3] = FastFr::from_bls(scalar).0;
                            [src, len as u64, s0, s1, s2, s3]
                        },
                    );
                    const { assert!(6 * size_of::<u64>() == TERM_BYTES) };
                    let terms = arena.staging.push(stream, terms)?;
                    stream.launch(
                        self.rt.prover.lincomb,
                        limit,
                        &[
                            Arg::U64(terms),
                            Arg::U64(dst),
                            polys.len().try_into()?,
                            limit.try_into()?,
                        ],
                    )?;
                }
                let rows =
                    [(openings[0], z), (openings[1], z_w)].map(|(src, x)| {
                        Row {
                            src,
                            len: limit,
                            x: FastFr::from_bls(x),
                        }
                    });
                // The accumulator before a coefficient is the quotient's
                // coefficient.
                let levels = launch_folds(
                    self.rt.prover.horner,
                    stream,
                    &mut arena.staging,
                    &arena.levels,
                    rows.to_vec(),
                )?;
                launch_scans(
                    self.rt.prover.horner,
                    stream,
                    &mut arena.staging,
                    &levels,
                )?;
                arena.msm.launch(
                    &self.rt.msm,
                    stream,
                    &self.circuit.bases,
                    Scalars {
                        ptr: openings[0],
                        stride: n + TAIL,
                        len: limit,
                        polys: 2,
                    },
                )
            }?;
            arena.msm.finish(stream, pending)
        })?;
        Some(to_affine(&sums))
    }

    /// Longest polynomial that the commitment key and the buffers allow.
    fn max_len(&self) -> usize {
        self.circuit.bases.len().min(self.circuit.ntt.n() + TAIL)
    }

    /// Address and length of `z`, `a`, `b`, `c` or `d`.
    fn coeffs(&self, index: usize) -> (CuDevicePtr, usize) {
        let n = self.circuit.ntt.n();
        let coeffs = &self.arena.coeffs;
        (coeffs.at::<FastFr>(index * (n + TAIL)), n + 3)
    }

    /// Address and length of a part of the quotient.
    fn part(&self, index: usize) -> (CuDevicePtr, usize) {
        let n = self.circuit.ntt.n();
        let parts = &self.arena.parts;
        (parts.at::<FastFr>(index * (n + TAIL)), self.max_len())
    }

    /// Address and length of one of [`CircuitSource::polynomials`].
    fn polynomial(&self, index: usize) -> (CuDevicePtr, usize) {
        let n = self.circuit.ntt.n();
        (self.circuit.polynomials.at::<FastFr>(index * n), n)
    }
}

/// Queues adding `b(X) * (X^n - 1)` to polynomials that are `n + TAIL` apart at
/// `coeffs`, given `TAIL` coefficients of `b` for each.
///
/// # Safety
/// `coeffs` must have room for them and live until the stream is synchronized.
/// See also [`Staging::push`].
unsafe fn launch_blind(
    kernels: &ProverKernels,
    stream: &Stream,
    staging: &mut Staging,
    (coeffs, n): (CuDevicePtr, usize),
    tails: &[FastFr],
) -> Result<(), CuResult> {
    // SAFETY: the caller's, and the arguments match the kernel.
    unsafe {
        let blinders = staging.push_scalars(stream, tails.iter().copied())?;
        stream.launch(
            kernels.blind,
            tails.len(),
            &[
                Arg::U64(coeffs),
                Arg::U64(blinders),
                n.try_into()?,
                (n + TAIL).try_into()?,
                tails.len().try_into()?,
            ],
        )
    }
}

fn to_affine<const K: usize>(sums: &[blst_p1]) -> [G1Affine; K] {
    blst_p1s_to_g1_affines(&core::array::from_fn(|i| sums[i]))
}

#[cfg(test)]
mod tests;
