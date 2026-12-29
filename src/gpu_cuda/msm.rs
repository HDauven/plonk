// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! Pippenger MSMs on the GPU. See [`ptx::msm`](super::ptx::msm) for the
//! kernels.

use blst::{
    blst_fp, blst_fp_mul, blst_fp_sqr, blst_p1, blst_p1_add_or_double,
    blst_p1_affine, blst_p1_double,
};

use super::driver::{
    Arg, CUDA_ERROR_INVALID_VALUE, CuDevicePtr, CuResult, CudaBuf, CudaDriver,
    CudaHostBuf, Kernel, Module, Stream,
};
use super::ptx::msm::{BASE_BYTES, LENGTH_CLASSES, POINT_BITS, RECORD_BYTES};

/// Bits of a scalar half, of which the highest is always zero.
const HALF_BITS: usize = 128;
/// Shortest bucket that is worth splitting among threads.
const MIN_SPLIT_LEN: usize = 16;

/// The point `(x / zz, y / zzz)` with `zz^3 = zzz^2`, or the identity if
/// `zz = 0`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Xyzz {
    x: [u64; 6],
    y: [u64; 6],
    zz: [u64; 6],
    zzz: [u64; 6],
}

impl From<&Xyzz> for blst_p1 {
    fn from(p: &Xyzz) -> Self {
        let mut out = blst_p1::default();
        if p.zz == [0; 6] {
            return out;
        }
        let [x, y, zz, zzz] = [p.x, p.y, p.zz, p.zzz].map(|l| blst_fp { l });
        // With `z = zzz`: `x / zz = x * zz^2 / z^2` and
        // `y / zzz = y * zzz^2 / z^3`.
        let (mut zz_sq, mut zzz_sq) = (blst_fp::default(), blst_fp::default());
        // SAFETY: valid pointers to distinct values.
        unsafe {
            blst_fp_sqr(&mut zz_sq, &zz);
            blst_fp_sqr(&mut zzz_sq, &zzz);
            blst_fp_mul(&mut out.x, &x, &zz_sq);
            blst_fp_mul(&mut out.y, &y, &zzz_sq);
        }
        out.z = zzz;
        out
    }
}

struct Kernels {
    digits: Kernel,
    scan_blocks: Kernel,
    scan_totals: Kernel,
    build_tasks: Kernel,
    scatter: Kernel,
    accumulate: Kernel,
    merge: Kernel,
    fold: Kernel,
    extend_bases: Kernel,
}

/// Kernels that all MSMs share.
pub(super) struct MsmContext {
    kernels: Kernels,
}

/// Points in device memory, prepared for MSMs.
///
/// Level `i` holds the multiples of the points by `2^(i * window)`. With a
/// level for every digit, all digits of an MSM share one set of buckets.
pub(super) struct Bases {
    points: CudaBuf,
    len: usize,
    window: usize,
    levels: usize,
}

impl Bases {
    pub(super) fn empty(drv: &'static CudaDriver) -> Result<Self, CuResult> {
        Ok(Self {
            points: CudaBuf::alloc(drv, 0)?,
            len: 0,
            window: 0,
            levels: 0,
        })
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }
}

fn digits_per_half(window: usize) -> usize {
    HALF_BITS.div_ceil(window)
}

/// Window with the fewest point additions: one per digit, and two per bucket
/// for the weighted sum of the buckets.
fn best_window(len: usize, precomputed: bool) -> usize {
    (8..=16)
        .min_by_key(|&w| {
            let digits = digits_per_half(w);
            let bucket_sets = if precomputed { 1 } else { digits };
            2 * digits * len + 2 * bucket_sets * (1 << (w - 1))
        })
        .expect("nonempty range")
}

impl MsmContext {
    pub(super) fn new(module: &Module<'_>) -> Result<Self, CuResult> {
        let kernels = Kernels {
            digits: module.kernel(c"msm_digits", 256)?,
            scan_blocks: module.kernel(c"msm_scan_blocks", 256)?,
            scan_totals: module.kernel(c"msm_scan_totals", 256)?,
            build_tasks: module.kernel(c"msm_build_tasks", 256)?,
            scatter: module.kernel(c"msm_scatter", 256)?,
            accumulate: module.kernel(c"msm_accumulate", 128)?,
            merge: module.kernel(c"msm_merge", 32)?,
            fold: module.kernel(c"msm_fold", 128)?,
            extend_bases: module.kernel(c"msm_extend_bases", 128)?,
        };
        Ok(Self { kernels })
    }

    #[cfg(test)]
    pub(super) fn kernels(&self) -> [Kernel; 9] {
        let k = &self.kernels;
        [
            k.digits,
            k.scan_blocks,
            k.scan_totals,
            k.build_tasks,
            k.scatter,
            k.accumulate,
            k.merge,
            k.fold,
            k.extend_bases,
        ]
    }

    /// Prepares `points` for many MSMs, with a level for every digit if a
    /// quarter of the free device memory has room for them.
    pub(super) fn precompute(
        &self,
        stream: &Stream,
        points: &[blst_p1_affine],
    ) -> Result<Bases, CuResult> {
        let drv = stream.driver();
        let mut window = best_window(points.len(), true);
        let mut levels = digits_per_half(window);
        if points.len() * levels * BASE_BYTES > drv.free_memory()? / 4 {
            (window, levels) = (best_window(points.len(), false), 1);
        }
        let mut bases = Bases::empty(drv)?;
        let affine = CudaBuf::alloc(drv, size_of_val(points))?;
        stream.upload_and_wait(&affine, points)?;
        self.fill(stream, &mut bases, &affine, points.len(), window, levels)?;
        stream.synchronize()?;
        Ok(bases)
    }

    /// Queues preparing the first `len` points of `affine` for a single MSM.
    pub(super) fn prepare(
        &self,
        stream: &Stream,
        bases: &mut Bases,
        affine: &CudaBuf,
        len: usize,
    ) -> Result<(), CuResult> {
        self.fill(stream, bases, affine, len, best_window(len, false), 1)
    }

    pub(super) fn fill(
        &self,
        stream: &Stream,
        bases: &mut Bases,
        affine: &CudaBuf,
        len: usize,
        window: usize,
        levels: usize,
    ) -> Result<(), CuResult> {
        let count = len.checked_mul(levels).ok_or(CUDA_ERROR_INVALID_VALUE)?;
        if count >= 1 << POINT_BITS || affine.len::<blst_p1_affine>() < len {
            return Err(CUDA_ERROR_INVALID_VALUE);
        }
        bases.points.ensure::<[u8; BASE_BYTES]>(count)?;
        (bases.len, bases.window, bases.levels) = (len, window, levels);
        for level in 0..levels {
            let at = |level| bases.points.at::<[u8; BASE_BYTES]>(level * len);
            let (src, src_bytes, doublings) = match level {
                0 => (affine.into(), size_of::<blst_p1_affine>(), 0),
                _ => (Arg::U64(at(level - 1)), BASE_BYTES, window),
            };
            // SAFETY: each level has room for `len` points, and the source is
            // the affine points or the level before.
            unsafe {
                stream.launch(
                    self.kernels.extend_bases,
                    len,
                    &[
                        src,
                        Arg::U64(at(level)),
                        len.try_into()?,
                        src_bytes.try_into()?,
                        doublings.try_into()?,
                    ],
                )
            }?;
        }
        Ok(())
    }
}

/// Buffers of one batch of MSMs at a time.
pub(super) struct MsmScratch {
    halves: CudaBuf,
    counts: CudaBuf,
    sums: CudaBuf,
    classes: CudaBuf,
    totals: CudaBuf,
    cursors: CudaBuf,
    entries: CudaBuf,
    tasks: CudaBuf,
    merges: CudaBuf,
    points: CudaBuf,
    folded: CudaBuf,
    host_sums: CudaHostBuf<Xyzz>,
}

/// Reduced scalars in Montgomery form on the device, for several MSMs.
#[derive(Clone, Copy)]
pub(super) struct Scalars {
    /// Address of the first MSM's scalars.
    pub(super) ptr: CuDevicePtr,
    /// Distance between the first scalars of two MSMs.
    pub(super) stride: usize,
    /// Number of scalars per MSM.
    pub(super) len: usize,
    /// Number of MSMs.
    pub(super) polys: usize,
}

/// Queued MSMs, whose results [`MsmScratch::finish`] collects.
#[must_use]
pub(super) struct PendingMsm {
    polys: usize,
    /// Bucket sets per MSM.
    groups: usize,
    window: usize,
    /// Whether the partial sums ended up in `folded`.
    in_folded: bool,
}

impl MsmScratch {
    pub(super) fn new(drv: &'static CudaDriver) -> Result<Self, CuResult> {
        let empty = || CudaBuf::alloc(drv, 0);
        Ok(Self {
            halves: empty()?,
            counts: empty()?,
            sums: empty()?,
            classes: CudaBuf::alloc(drv, LENGTH_CLASSES * 4)?,
            totals: CudaBuf::alloc(drv, 2 * 4)?,
            cursors: empty()?,
            entries: empty()?,
            tasks: empty()?,
            merges: empty()?,
            points: empty()?,
            folded: empty()?,
            host_sums: CudaHostBuf::new(drv),
        })
    }

    /// Queues MSMs over the first points of `bases`.
    ///
    /// # Safety
    /// `scalars` must describe reduced scalars that, like `bases`, live until
    /// the stream is synchronized.
    pub(super) unsafe fn launch(
        &mut self,
        ctx: &MsmContext,
        stream: &Stream,
        bases: &Bases,
        scalars: Scalars,
    ) -> Result<PendingMsm, CuResult> {
        let Scalars {
            ptr,
            stride,
            len,
            polys,
        } = scalars;
        if len > bases.len || len > stride {
            return Err(CUDA_ERROR_INVALID_VALUE);
        }
        let window = bases.window;
        let digits = digits_per_half(window);
        let separate = bases.levels != digits;
        let (groups, level_stride) = match separate {
            true => (digits, 0),
            false => (1, bases.len),
        };
        let buckets = 1 << (window - 1);
        let total_buckets = polys * groups * buckets;
        let total_scalars = polys * len;
        let max_entries = 2 * digits * total_scalars;
        // Twice the mean, so that few buckets are split unless the scalars are
        // far from random.
        let max_len = (2 * max_entries / total_buckets).max(MIN_SPLIT_LEN);
        let class_shift = (0..32)
            .find(|shift| max_len >> shift < LENGTH_CLASSES)
            .ok_or(CUDA_ERROR_INVALID_VALUE)?;
        // Only buckets with more than `max_len` entries are split, into less
        // than twice as many parts as their entries would fill.
        let max_splits = max_entries / max_len;
        let max_tasks = total_buckets + max_splits;
        let max_points = total_buckets + 2 * max_splits;

        self.halves.ensure::<[u64; 4]>(total_scalars)?;
        self.counts.ensure::<u32>(total_buckets)?;
        self.sums.ensure::<[u32; 3]>(total_buckets.div_ceil(256))?;
        self.cursors.ensure::<u32>(total_buckets)?;
        self.entries.ensure::<u32>(max_entries)?;
        self.tasks.ensure::<[u8; RECORD_BYTES]>(max_tasks)?;
        self.merges.ensure::<[u8; RECORD_BYTES]>(max_splits)?;
        self.points.ensure::<Xyzz>(max_points)?;
        self.folded.ensure::<Xyzz>(total_buckets)?;

        // A digit's bias, at every position but the last.
        let bias = (0..digits - 1)
            .fold(0u128, |sum, k| sum | 1 << (window * k + window - 1));
        let shape: [Arg; 7] = [
            len.try_into()?,
            polys.try_into()?,
            window.try_into()?,
            digits.try_into()?,
            buckets.try_into()?,
            groups.try_into()?,
            Arg::U32(separate.into()),
        ];
        let [total_buckets_arg, max_len_arg]: [Arg; 2] =
            [total_buckets.try_into()?, max_len.try_into()?];
        // Entry and point indices are 32 bits wide.
        let _: Arg = max_entries.try_into()?;

        stream.zero::<u32>(&self.counts, 0..total_buckets)?;
        stream.zero::<u32>(&self.classes, 0..LENGTH_CLASSES)?;
        let k = &ctx.kernels;
        // SAFETY: the arguments match the kernels, and the buffers have room
        // for the largest shape that the scalars can lead to.
        unsafe {
            let [a, b, c, d, e, f, g] = shape;
            stream.launch(
                k.digits,
                total_scalars,
                &[
                    (&self.halves).into(),
                    a,
                    b,
                    c,
                    d,
                    e,
                    f,
                    g,
                    Arg::U64(ptr),
                    stride.try_into()?,
                    Arg::U64(bias as u64),
                    Arg::U64((bias >> 64) as u64),
                    (&self.counts).into(),
                ],
            )?;
            stream.launch(
                k.scan_blocks,
                total_buckets,
                &[
                    (&self.counts).into(),
                    (&self.sums).into(),
                    (&self.classes).into(),
                    total_buckets_arg,
                    max_len_arg,
                    Arg::U32(class_shift),
                ],
            )?;
            stream.launch(
                k.scan_totals,
                1,
                &[
                    (&self.sums).into(),
                    (&self.classes).into(),
                    (&self.totals).into(),
                    total_buckets.div_ceil(256).try_into()?,
                ],
            )?;
            stream.launch(
                k.build_tasks,
                total_buckets,
                &[
                    (&self.counts).into(),
                    (&self.sums).into(),
                    (&self.classes).into(),
                    (&self.cursors).into(),
                    (&self.tasks).into(),
                    (&self.merges).into(),
                    (&self.points).into(),
                    total_buckets_arg,
                    max_len_arg,
                    Arg::U32(class_shift),
                ],
            )?;
            stream.launch(
                k.scatter,
                total_scalars,
                &[
                    (&self.halves).into(),
                    a,
                    b,
                    c,
                    d,
                    e,
                    f,
                    g,
                    level_stride.try_into()?,
                    (&self.cursors).into(),
                    (&self.entries).into(),
                ],
            )?;
            stream.launch(
                k.accumulate,
                max_tasks,
                &[
                    (&bases.points).into(),
                    (&self.tasks).into(),
                    (&self.entries).into(),
                    (&self.points).into(),
                    (&self.totals).into(),
                ],
            )?;
            stream.launch(
                k.merge,
                max_splits * 32,
                &[
                    (&self.points).into(),
                    (&self.merges).into(),
                    (&self.totals).into(),
                ],
            )?;
        }
        for step in 0..window - 1 {
            let (src, dst) = match step % 2 {
                0 => (&self.points, &self.folded),
                _ => (&self.folded, &self.points),
            };
            let (size, arrays) = (buckets >> step, step + 1);
            let total = polys * groups * (arrays + 1) * (size / 2);
            // SAFETY: neither side holds more than `total_buckets` points.
            unsafe {
                stream.launch(
                    k.fold,
                    total,
                    &[
                        src.into(),
                        dst.into(),
                        size.try_into()?,
                        arrays.try_into()?,
                        total.try_into()?,
                    ],
                )
            }?;
        }
        Ok(PendingMsm {
            polys,
            groups,
            window,
            in_folded: window.is_multiple_of(2),
        })
    }

    /// Waits for the stream and returns the sum of each MSM.
    pub(super) fn finish(
        &mut self,
        stream: &Stream,
        pending: PendingMsm,
    ) -> Result<Vec<blst_p1>, CuResult> {
        let PendingMsm {
            polys,
            groups,
            window,
            in_folded,
        } = pending;
        let sums = self.host_sums.ensure_len(polys * groups * window);
        let src = if in_folded {
            &self.folded
        } else {
            &self.points
        };
        // SAFETY: every bit pattern is a valid `Xyzz`.
        unsafe { stream.download(sums, src) }?;
        Ok(sums
            .chunks_exact(groups * window)
            .map(|sums| weighted_sum(sums, window))
            .collect())
    }
}

/// Combines the partial sums of the bucket groups of one MSM.
///
/// Group `k` has weight `2^(k * window)`. Its first sum is that of all buckets.
/// Sum `j + 1` is that of the buckets whose index has bit `j` set. Bucket `i`
/// counts `i + 1` times.
fn weighted_sum(sums: &[Xyzz], window: usize) -> blst_p1 {
    let mut acc = blst_p1::default();
    let add = |acc: &mut blst_p1, sum: &Xyzz| {
        let sum = blst_p1::from(sum);
        let acc: *mut blst_p1 = acc;
        // SAFETY: `blst` allows the output to alias an input.
        unsafe { blst_p1_add_or_double(acc, acc, &sum) };
    };
    for group in sums.chunks_exact(window).rev() {
        for bit in (0..window).rev() {
            let ptr: *mut blst_p1 = &mut acc;
            // SAFETY: `blst` allows the output to alias the input.
            unsafe { blst_p1_double(ptr, ptr) };
            if let Some(sum) = group.get(bit + 1) {
                add(&mut acc, sum);
            }
        }
        add(&mut acc, &group[0]);
    }
    acc
}
