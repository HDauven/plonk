// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! GLV Pippenger MSM over a table of precomputed base multiples, with
//! batched-affine bucket sums.
//!
//! Each scalar splits as `s = r + q * x^2 mod |G1|` with `r` and `q` below
//! `2^127` in magnitude, and `[x^2]P = -phi(P)` costs one `Fp` multiplication.
//! A window is `w` bits wide, so the halves have `ceil(128 / w)` signed digits.
//! The table stores `[2^(w * groups * k)]P` for `k in 0..copies`, which lets
//! `copies` windows share one set of `2^(w - 1)` buckets.
//!
//! The digits are partitioned by bucket first. Every task then owns a range of
//! buckets, reduces the points of each bucket pairwise, and folds the bucket
//! sums. The pairs of one round are independent, so a round needs one field
//! inversion per [`BATCH`] additions however skewed the digits are.

use alloc::vec::Vec;
use core::cell::RefCell;

use blst::{blst_p1, blst_p1_affine};
use dusk_bls12_381::BlsScalar;
use rayon::prelude::*;

use super::fp_vector::{
    Engine, FpVector, Kernel, Point, Words, fp_add, fp_invert, fp_mul, fp_sqr,
    fp_sub, with_vector,
};
use super::verify::glv_beta;
use super::{
    FP_ONE_MONT, fp_eq, fp_is_zero, fp_neg, p1_add, p1_double,
    scalar_to_blst_le_bytes,
};

/// Additions that share one field inversion.
const BATCH: usize = 1024;
/// Scalars recoded by one task.
const RECODE_CHUNK: usize = 1024;
/// Digits a bucket task aims for.
const TASK_DIGITS: usize = 12 * 1024;

const X_SQ: u128 = 0xac45_a401_0001_a402_0000_0001_0000_0000;
/// `floor(2^255 / x^2)`.
const X_SQ_INV: u128 = 0xbe35_f678_f00f_d56e_b1fb_7291_7b67_f717;

#[inline(always)]
pub(super) fn is_infinity(p: &blst_p1_affine) -> bool {
    fp_is_zero(&p.x) && fp_is_zero(&p.y)
}

/// Marks a table reference whose point is subtracted.
const NEGATE: u32 = 1 << 31;
const NO_POINT: u32 = u32::MAX;

/// Source of the operands of a round of additions.
#[derive(Clone, Copy)]
enum Operands<'a> {
    /// References into the table, possibly with [`NEGATE`]. The sum of pair
    /// `i` goes to arena slot `i`.
    Table(&'a [Point]),
    /// Arena slots. The sum replaces the first operand.
    Arena,
}

/// Per-thread buffers of the bucket tasks.
#[derive(Default)]
struct Workspace {
    /// Table references sorted by bucket and GLV half.
    refs: Vec<u32>,
    /// Start of each bucket half in `refs`.
    starts: Vec<u32>,
    arena: Vec<Point>,
    /// Arena slots that still have to be summed, grouped by bucket half.
    live: Vec<u32>,
    pairs: Vec<(u32, u32)>,
    /// Arena slot of each bucket sum, or [`NO_POINT`].
    slots: Vec<u32>,
    /// Denominators and partial products of a batch.
    saved: Vec<u64>,
}

std::thread_local! {
    static WORKSPACE: RefCell<Workspace> = RefCell::default();
}

/// Add pairs of points in any configuration, including equal, opposite and
/// infinite ones, with one inversion. Returns whether a sum is infinity.
fn add_pairs_complete<F: FpVector>(
    operands: Operands<'_>,
    arena: &mut [Point],
    pairs: &[(u32, u32)],
    first_slot: usize,
) -> bool {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Kind {
        Add,
        Double,
        Cancel,
        KeepFirst,
        KeepSecond,
    }

    let load = |arena: &[Point], r: u32| -> blst_p1_affine {
        match operands {
            Operands::Table(table) => {
                let mut p = table[(r & !NEGATE) as usize].export::<F>();
                if r & NEGATE != 0 {
                    fp_neg(&mut p.y);
                }
                p
            }
            Operands::Arena => arena[r as usize].export::<F>(),
        }
    };

    // The kind of each pair, the denominator of its slope, and the product of
    // all earlier denominators.
    let mut steps = Vec::with_capacity(pairs.len());
    let mut product = FP_ONE_MONT;
    for &(a, b) in pairs {
        let (p, q) = (load(arena, a), load(arena, b));
        let dx = fp_sub(&q.x, &p.x);
        let (kind, den) = if is_infinity(&p) {
            (Kind::KeepSecond, FP_ONE_MONT)
        } else if is_infinity(&q) {
            (Kind::KeepFirst, FP_ONE_MONT)
        } else if !fp_is_zero(&dx) {
            (Kind::Add, dx)
        } else if fp_eq(&p.y, &q.y) {
            // G1 has odd order, so `y` is not zero here.
            (Kind::Double, fp_add(&p.y, &p.y))
        } else {
            (Kind::Cancel, FP_ONE_MONT)
        };
        steps.push((kind, den, product));
        product = fp_mul(&product, &den);
    }

    let mut inverse = fp_invert(&product);
    let mut infinity = false;
    for (i, (&(a, b), &(kind, den, before))) in
        pairs.iter().zip(&steps).enumerate().rev()
    {
        let inv_den = fp_mul(&inverse, &before);
        inverse = fp_mul(&inverse, &den);
        let (p, q) = (load(arena, a), load(arena, b));
        let sum = match kind {
            Kind::KeepFirst => p,
            Kind::KeepSecond => q,
            Kind::Cancel => blst_p1_affine::default(),
            Kind::Add | Kind::Double => {
                let num = if kind == Kind::Add {
                    fp_sub(&q.y, &p.y)
                } else {
                    let xx = fp_sqr(&p.x);
                    fp_add(&fp_add(&xx, &xx), &xx)
                };
                let slope = fp_mul(&num, &inv_den);
                let x = fp_sub(&fp_sub(&fp_sqr(&slope), &p.x), &q.x);
                let y = fp_sub(&fp_mul(&slope, &fp_sub(&p.x, &x)), &p.y);
                blst_p1_affine { x, y }
            }
        };
        infinity |= is_infinity(&sum);
        let slot = match operands {
            Operands::Table(_) => first_slot + i,
            Operands::Arena => a as usize,
        };
        arena[slot] = Point::import::<F>(&sum);
    }
    infinity
}

/// Add every pair. `infinity` says whether an operand may be infinity, and the
/// result whether a sum is.
fn add_pairs<F: FpVector>(
    f: F,
    ws: &mut Workspace,
    operands: Operands<'_>,
    infinity: bool,
) -> bool {
    let mut any = false;
    for (k, pairs) in ws.pairs.chunks(BATCH).enumerate() {
        let first_slot = k * BATCH;
        let done = !infinity
            && f.run(AddBatch {
                operands,
                arena: &mut ws.arena,
                pairs,
                first_slot,
                saved: &mut ws.saved,
            });
        if !done {
            any |= add_pairs_complete::<F>(
                operands,
                &mut ws.arena,
                pairs,
                first_slot,
            );
        }
    }
    infinity || any
}

/// Operand pair that pads a partial vector: distinct abscissas, unused sum.
static PAD: [Point; 2] = [
    Point {
        x: [0; 6],
        y: [0; 6],
    },
    Point {
        x: [1, 0, 0, 0, 0, 0],
        y: [0; 6],
    },
];

/// Sum one batch of pairs of finite points. Returns `false`, with the arena
/// unchanged, if a pair has equal abscissas.
struct AddBatch<'a> {
    operands: Operands<'a>,
    arena: &'a mut [Point],
    pairs: &'a [(u32, u32)],
    first_slot: usize,
    saved: &'a mut Vec<u64>,
}

/// The operands of one vector of pairs.
struct Vector<'a> {
    x1: [&'a Words; 8],
    y1: [&'a Words; 8],
    x2: [&'a Words; 8],
    y2: [&'a Words; 8],
    neg1: [u64; 8],
    neg2: [u64; 8],
}

#[inline(always)]
fn operands_of<'a, F: FpVector>(
    operands: Operands<'a>,
    arena: &'a [Point],
    pairs: &[(u32, u32)],
) -> Vector<'a> {
    let mut v = Vector {
        x1: [&PAD[0].x; 8],
        y1: [&PAD[0].y; 8],
        x2: [&PAD[1].x; 8],
        y2: [&PAD[1].y; 8],
        neg1: [0; 8],
        neg2: [0; 8],
    };
    let mut l = 0;
    while l < F::LANES && l < pairs.len() {
        let (a, b) = pairs[l];
        let (p, q) = match operands {
            Operands::Table(table) => {
                v.neg1[l] = ((a as i32) >> 31) as i64 as u64;
                v.neg2[l] = ((b as i32) >> 31) as i64 as u64;
                (
                    &table[(a & !NEGATE) as usize],
                    &table[(b & !NEGATE) as usize],
                )
            }
            Operands::Arena => (&arena[a as usize], &arena[b as usize]),
        };
        v.x1[l] = &p.x;
        v.y1[l] = &p.y;
        v.x2[l] = &q.x;
        v.y2[l] = &q.y;
        l += 1;
    }
    v
}

/// Vectors of pairs between a prefetch and the use of its points.
const PREFETCH: usize = 6;

/// Fetch the table points of one vector of pairs into the cache.
#[inline(always)]
fn prefetch(table: &[Point], pairs: &[(u32, u32)]) {
    #[cfg(target_arch = "x86_64")]
    for &(a, b) in pairs {
        use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};

        for r in [a, b] {
            let line: *const i8 =
                (&raw const table[(r & !NEGATE) as usize]).cast();
            // SAFETY: every x86_64 CPU has SSE, and a prefetch never faults.
            // The second line starts inside the 96-byte point.
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(line);
                _mm_prefetch::<_MM_HINT_T0>(line.add(64));
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (table, pairs);
}

impl Kernel for AddBatch<'_> {
    type Out = bool;

    #[inline(always)]
    fn run<F: FpVector>(self, f: F) -> bool {
        let vectors = self.pairs.len().div_ceil(F::LANES);
        if self.saved.len() < 2 * F::SAVED * vectors {
            self.saved.resize(2 * F::SAVED * vectors, 0);
        }

        // Two interleaved product chains hide the multiplier latency.
        let mut product = [f.one(), f.one()];
        let mut v = 0;
        while v < vectors {
            if let Operands::Table(table) = self.operands {
                let ahead = (v + PREFETCH) * F::LANES;
                if let Some(pairs) = self.pairs.get(ahead..) {
                    prefetch(table, &pairs[..pairs.len().min(F::LANES)]);
                }
            }
            let at = operands_of::<F>(
                self.operands,
                self.arena,
                &self.pairs[v * F::LANES..],
            );
            let dx = f.sub(&f.load(&at.x2), &f.load(&at.x1));
            let slot =
                &mut self.saved[2 * F::SAVED * v..2 * F::SAVED * (v + 1)];
            f.save(&dx, slot);
            f.save(&product[v & 1], &mut slot[F::SAVED..]);
            product[v & 1] = f.mul(&product[v & 1], &dx);
            v += 1;
        }
        if !f.invert(&mut product) {
            return false;
        }

        while v > 0 {
            v -= 1;
            let slot = &self.saved[2 * F::SAVED * v..2 * F::SAVED * (v + 1)];
            let dx = f.restore(slot);
            let before = f.restore(&slot[F::SAVED..]);
            let inv_dx = f.mul(&product[v & 1], &before);
            product[v & 1] = f.mul(&product[v & 1], &dx);

            let pairs = &self.pairs[v * F::LANES..];
            let at = operands_of::<F>(self.operands, self.arena, pairs);
            let x1 = f.load(&at.x1);
            let x2 = f.load(&at.x2);
            let (y1, y2) = match self.operands {
                // Table ordinates are products.
                Operands::Table(_) => (
                    f.load_signed(&at.y1, &at.neg1),
                    f.load_signed(&at.y2, &at.neg2),
                ),
                Operands::Arena => (f.load(&at.y1), f.load(&at.y2)),
            };
            let slope = f.slope(&y1, &y2, &inv_dx);
            let (x3, y3) = f.chord(&slope, &x1, &y1, &x2);
            let mut xs = [[0u64; 6]; 8];
            let mut ys = [[0u64; 6]; 8];
            f.store(&x3, &mut xs);
            f.store(&y3, &mut ys);
            let mut l = 0;
            while l < F::LANES && l < pairs.len() {
                let slot = match self.operands {
                    Operands::Table(_) => self.first_slot + v * F::LANES + l,
                    Operands::Arena => pairs[l].0 as usize,
                };
                self.arena[slot] = Point { x: xs[l], y: ys[l] };
                l += 1;
            }
        }
        true
    }
}

/// Replace the arena points `live` by `-phi` of them.
struct NegPhi<'a> {
    arena: &'a mut [Point],
    live: &'a [u32],
}

impl Kernel for NegPhi<'_> {
    type Out = ();

    #[inline(always)]
    fn run<F: FpVector>(self, f: F) {
        let beta = f.load(&[&F::import(glv_beta()); 8]);
        let mut i = 0;
        while i < self.live.len() {
            let mut x = [&PAD[0].x; 8];
            let mut y = [&PAD[0].y; 8];
            let mut l = 0;
            while l < F::LANES && i + l < self.live.len() {
                let p = &self.arena[self.live[i + l] as usize];
                x[l] = &p.x;
                y[l] = &p.y;
                l += 1;
            }
            let px = f.mul(&f.load(&x), &beta);
            let py = f.mul(&f.neg(&f.load(&y)), &f.one());
            let mut xs = [[0u64; 6]; 8];
            let mut ys = [[0u64; 6]; 8];
            f.store(&px, &mut xs);
            f.store(&py, &mut ys);
            let mut l = 0;
            while l < F::LANES && i + l < self.live.len() {
                self.arena[self.live[i + l] as usize] =
                    Point { x: xs[l], y: ys[l] };
                l += 1;
            }
            i += F::LANES;
        }
    }
}

/// `(sum_b (b + 1) * B_b, sum_b B_b)` for the finite points in `slots`, by
/// running sums over one block of the slots per lane.
struct Fold<'a> {
    arena: &'a [Point],
    slots: &'a [u32],
}

impl Kernel for Fold<'_> {
    type Out = (blst_p1, blst_p1);

    #[inline(always)]
    fn run<F: FpVector>(self, f: F) -> Self::Out {
        let block = self.slots.len() / F::LANES;
        let mut running = f.infinity();
        let mut sum = f.infinity();
        let mut i = block;
        while i > 0 {
            i -= 1;
            let mut x = [&PAD[0].x; 8];
            let mut y = [&PAD[0].y; 8];
            let mut present = [0u64; 8];
            let mut any = 0;
            let mut l = 0;
            while l < F::LANES {
                let slot = self.slots[l * block + i];
                if slot != NO_POINT {
                    let p = &self.arena[slot as usize];
                    x[l] = &p.x;
                    y[l] = &p.y;
                    present[l] = u64::MAX;
                    any = 1;
                }
                l += 1;
            }
            if any != 0 {
                running = f.sum_add_affine(
                    &running,
                    &f.load(&x),
                    &f.load(&y),
                    &present,
                );
            }
            sum = f.sum_add(&sum, &running);
        }
        join_blocks(
            &f.sum_export(&sum)[..F::LANES],
            &f.sum_export(&running)[..F::LANES],
            block,
        )
    }
}

/// Combine the weighted and the plain sums of consecutive blocks of `size`
/// buckets, a power of two. Block `i` weighs its buckets from one, so it is
/// short by `i * size` times its plain sum.
fn join_blocks(
    weighted: &[blst_p1],
    plain: &[blst_p1],
    size: usize,
) -> (blst_p1, blst_p1) {
    let mut sum = blst_p1::default();
    let mut running = blst_p1::default();
    let mut offset = blst_p1::default();
    for (i, (w, p)) in weighted.iter().zip(plain).enumerate().rev() {
        p1_add(&mut sum, w);
        p1_add(&mut running, p);
        if i > 0 {
            p1_add(&mut offset, &running);
        }
    }
    for _ in 0..size.trailing_zeros() {
        p1_double(&mut offset);
    }
    p1_add(&mut sum, &offset);
    (sum, running)
}

/// Points of a [`DoubleAll`] run.
const DOUBLE_CHUNK: usize = 256;

/// Write `2^doublings` times each of up to [`DOUBLE_CHUNK`] finite points of
/// `src` to `dst`, with one inversion. The new coordinates are products.
struct DoubleAll<'a> {
    src: &'a [Point],
    dst: &'a mut [Point],
    doublings: usize,
}

impl Kernel for DoubleAll<'_> {
    type Out = ();

    #[inline(always)]
    fn run<F: FpVector>(self, f: F) {
        let (src, dst) = (self.src, self.dst);
        let count = src.len();
        assert!(count <= DOUBLE_CHUNK && count == dst.len());
        let mut points = Vec::with_capacity(count.div_ceil(F::LANES));
        let mut product = [f.one(), f.one()];
        let mut i = 0;
        while i < count {
            let mut x = [&src[0].x; 8];
            let mut y = [&src[0].y; 8];
            let mut l = 0;
            while l < F::LANES && i + l < count {
                x[l] = &src[i + l].x;
                y[l] = &src[i + l].y;
                l += 1;
            }
            let p = f.double_n(&f.load(&x), &f.load(&y), self.doublings);
            let chain = points.len() & 1;
            points.push((p, product[chain]));
            product[chain] = f.mul(&product[chain], &p[2]);
            i += F::LANES;
        }

        assert!(
            f.invert(&mut product),
            "a multiple of a finite point of odd order is finite"
        );
        while let Some(([x, y, z], before)) = points.pop() {
            let chain = points.len() & 1;
            let inv_z = f.mul(&product[chain], &before);
            product[chain] = f.mul(&product[chain], &z);
            let inv_zz = f.sqr(&inv_z);
            let x = f.mul(&x, &inv_zz);
            let y = f.mul(&f.mul(&y, &inv_zz), &inv_z);
            let mut xs = [[0u64; 6]; 8];
            let mut ys = [[0u64; 6]; 8];
            f.store(&x, &mut xs);
            f.store(&y, &mut ys);
            let first = points.len() * F::LANES;
            let mut l = 0;
            while l < F::LANES && first + l < count {
                dst[first + l] = Point { x: xs[l], y: ys[l] };
                l += 1;
            }
        }
    }
}

/// Split a canonical scalar into `(r, q)` with `s = r + q * x^2` modulo the
/// group order and both below `0.68 * 2^127` in magnitude.
#[inline(always)]
pub(super) fn split_scalar(bytes: &[u8; 32]) -> (i128, i128) {
    let (words, _) = bytes.as_chunks::<8>();
    let s = [0, 1, 2, 3].map(|i| u64::from_le_bytes(words[i]));

    // q = round(floor(s / 2^64) * floor(2^255 / x^2) / 2^191), which is within
    // 2^-60 of rounding s / x^2.
    let m = [X_SQ_INV as u64, (X_SQ_INV >> 64) as u64];
    let mut t = [0u64; 5];
    for (i, &mi) in m.iter().enumerate() {
        let mut carry = 0u64;
        for j in 0..3 {
            let v = u128::from(s[j + 1]) * u128::from(mi)
                + u128::from(t[i + j])
                + u128::from(carry);
            t[i + j] = v as u64;
            carry = (v >> 64) as u64;
        }
        t[i + 3] = carry;
    }
    let (t2, over) = t[2].overflowing_add(1 << 62);
    let hi = (u128::from(t[3]) | (u128::from(t[4]) << 64))
        .wrapping_add(u128::from(over));
    let q = (hi << 1) | u128::from(t2 >> 63);

    let low = u128::from(s[0]) | (u128::from(s[1]) << 64);
    let r = low.wrapping_sub(q.wrapping_mul(X_SQ)) as i128;
    if q > X_SQ / 2 {
        // x^4 = x^2 - 1 modulo the group order.
        (r - 1, (q.wrapping_sub(X_SQ) as i128) + 1)
    } else {
        (r, q as i128)
    }
}

/// Finite points in the memory form of `F`.
pub(super) fn import_all<F: FpVector>(
    _: F,
    points: &[blst_p1_affine],
) -> Vec<Point> {
    points.par_iter().map(Point::import::<F>).collect()
}

/// Precomputed multiples of fixed bases, and the MSM over them.
pub(crate) struct MsmTable {
    pub(super) engine: Engine,
    /// `copies` runs of `bases` points.
    points: Vec<Point>,
    bases: usize,
    window: usize,
    copies: usize,
    /// Bucket sets: `ceil(windows / copies)`.
    groups: usize,
}

/// Digits of one chunk of scalars, partitioned by bucket range.
struct Partition {
    /// Start of each range in `digits`, plus the end.
    starts: Vec<u32>,
    /// Fields: table reference in bits 0..32, bucket half within the range in
    /// bits 32..48, range in bits 48..64.
    digits: Vec<u64>,
}

impl Partition {
    fn range(&self, range: usize) -> &[u64] {
        &self.digits
            [self.starts[range] as usize..self.starts[range + 1] as usize]
    }
}

/// Bucket half of a [`Partition`] digit.
#[inline(always)]
fn key_of(digit: u64) -> usize {
    (digit >> 32) as usize & 0xffff
}

struct Task {
    poly: usize,
    range: usize,
    chunks: core::ops::Range<usize>,
}

impl MsmTable {
    /// Digits per half-scalar for windows of `w` bits. A signed digit of the
    /// top window cannot overflow because the halves stay below `2^127`.
    const fn windows(w: usize) -> usize {
        128usize.div_ceil(w)
    }

    /// Build a table that merges `copies` windows per bucket set. Returns
    /// `None` if a base is the point at infinity.
    pub(super) fn new(
        engine: Engine,
        bases: &[blst_p1_affine],
        window: usize,
        copies: usize,
    ) -> Option<Self> {
        if bases.iter().any(is_infinity) {
            return None;
        }
        let bases = with_vector!(engine, f => import_all(f, bases));
        Some(Self::from_points(engine, &bases, window, copies))
    }

    /// Build a table over finite points whose ordinates are products.
    pub(super) fn from_points(
        engine: Engine,
        bases: &[Point],
        window: usize,
        copies: usize,
    ) -> Self {
        assert!((5..=16).contains(&window));
        let copies = copies.clamp(1, Self::windows(window));
        let groups = Self::windows(window).div_ceil(copies);
        let n = bases.len();
        assert!(n * copies < NEGATE as usize);

        let mut points = vec![Point::default(); n * copies];
        points[..n].copy_from_slice(bases);
        for k in 1..copies {
            let (done, rest) = points.split_at_mut(n * k);
            rest[..n]
                .par_chunks_mut(DOUBLE_CHUNK)
                .zip(done[n * (k - 1)..].par_chunks(DOUBLE_CHUNK))
                .for_each(|(dst, src)| {
                    with_vector!(engine, f => f.run(DoubleAll {
                        src,
                        dst,
                        doublings: window * groups,
                    }));
                });
        }

        Self {
            engine,
            points,
            bases: n,
            window,
            copies,
            groups,
        }
    }

    /// The bases of the table.
    pub(super) fn bases(&self) -> &[Point] {
        &self.points[..self.bases]
    }

    /// Recode a chunk of scalars into signed digits and partition them.
    fn partition(
        &self,
        scalars: &[BlsScalar],
        first: usize,
        range_bits: usize,
    ) -> Partition {
        let ranges = self.groups << (self.window - 1 - range_bits);
        assert!(ranges <= 1 << 16);
        let windows = Self::windows(self.window);
        let half = 1u32 << (self.window - 1);
        let mask = (1u128 << self.window) - 1;
        let range_mask = (1u32 << range_bits) - 1;

        let mut starts = vec![0u32; ranges + 1];
        let mut unsorted = Vec::with_capacity(scalars.len() * 2 * windows);
        for (i, scalar) in scalars.iter().enumerate() {
            if *scalar == BlsScalar::zero() {
                continue;
            }
            let (r, q) = split_scalar(&scalar_to_blst_le_bytes(scalar));
            for (glv, part) in [(0u64, r), (1u64, q)] {
                let sign = if part < 0 { NEGATE } else { 0 };
                let mut rest = part.unsigned_abs();
                let mut carry = 0u32;
                let mut window = 0;
                while rest != 0 || carry != 0 {
                    let digit = (rest & mask) as u32 + carry;
                    rest >>= self.window;
                    let over = digit > half;
                    carry = u32::from(over);
                    let magnitude = if over { 2 * half - digit } else { digit };
                    if magnitude != 0 {
                        let bucket = magnitude - 1;
                        let range = (window % self.groups
                            * (ranges / self.groups))
                            as u32
                            + (bucket >> range_bits);
                        let copy = window / self.groups;
                        let point = (copy * self.bases + first + i) as u32;
                        let sign = if over { sign ^ NEGATE } else { sign };
                        let key = (u64::from(bucket & range_mask) << 1) | glv;
                        starts[range as usize + 1] += 1;
                        unsorted.push(
                            (u64::from(range) << 48)
                                | (key << 32)
                                | u64::from(point | sign),
                        );
                    }
                    window += 1;
                }
                debug_assert!(window <= windows);
            }
        }

        for r in 0..ranges {
            starts[r + 1] += starts[r];
        }
        let mut next = starts.clone();
        let mut digits = vec![0u64; unsorted.len()];
        for digit in unsorted {
            let slot = &mut next[(digit >> 48) as usize];
            digits[*slot as usize] = digit;
            *slot += 1;
        }
        Partition { starts, digits }
    }

    /// `(sum_b (b + 1) * B_b, sum_b B_b)` over the buckets of one range, with
    /// the digits of `parts`.
    fn sum_range<F: FpVector>(
        &self,
        f: F,
        ws: &mut Workspace,
        parts: &[Partition],
        range: usize,
        buckets: usize,
    ) -> (blst_p1, blst_p1) {
        // Counting sort by bucket and GLV half.
        ws.starts.clear();
        ws.starts.resize(2 * buckets + 1, 0);
        for part in parts {
            for &digit in part.range(range) {
                ws.starts[key_of(digit) + 1] += 1;
            }
        }
        for k in 0..2 * buckets {
            ws.starts[k + 1] += ws.starts[k];
        }
        let total = ws.starts[2 * buckets] as usize;
        ws.refs.clear();
        ws.refs.resize(total, 0);
        ws.slots.clear();
        ws.slots.extend_from_slice(&ws.starts[..2 * buckets]);
        for part in parts {
            for &digit in part.range(range) {
                let next = &mut ws.slots[key_of(digit)];
                ws.refs[*next as usize] = digit as u32;
                *next += 1;
            }
        }

        // First round: pairs of table points. A point without a partner is
        // copied behind the sums. `starts` then delimits arena slots in `live`.
        ws.pairs.clear();
        let odd: usize = (0..2 * buckets)
            .filter(|&k| (ws.starts[k + 1] - ws.starts[k]) & 1 == 1)
            .count();
        let sums = (total - odd) / 2;
        if ws.arena.len() < sums + odd {
            ws.arena.resize(sums + odd, Point::default());
        }
        ws.live.clear();
        let mut single = sums;
        let mut begin = 0usize;
        for k in 0..2 * buckets {
            let end = ws.starts[k + 1] as usize;
            let (pairs, rest) = ws.refs[begin..end].as_chunks::<2>();
            for &[a, b] in pairs {
                ws.live.push(ws.pairs.len() as u32);
                ws.pairs.push((a, b));
            }
            if let [r] = *rest {
                let mut p = self.points[(r & !NEGATE) as usize];
                if r & NEGATE != 0 {
                    F::negate(&mut p.y);
                }
                ws.arena[single] = p;
                ws.live.push(single as u32);
                single += 1;
            }
            ws.starts[k + 1] = ws.live.len() as u32;
            begin = end;
        }
        let mut infinity =
            add_pairs(f, ws, Operands::Table(&self.points), false);

        // Remaining rounds halve the slots of each bucket half in place.
        let mut keys = 2 * buckets;
        loop {
            ws.pairs.clear();
            let mut kept = 0usize;
            let mut begin = 0usize;
            for k in 0..keys {
                let end = ws.starts[k + 1] as usize;
                let mut i = begin;
                while i < end {
                    let slot = ws.live[i];
                    if i + 1 < end {
                        ws.pairs.push((slot, ws.live[i + 1]));
                    }
                    ws.live[kept] = slot;
                    kept += 1;
                    i += 2;
                }
                ws.starts[k + 1] = kept as u32;
                begin = end;
            }
            ws.live.truncate(kept);
            if !ws.pairs.is_empty() {
                infinity = add_pairs(f, ws, Operands::Arena, infinity);
                continue;
            }
            if keys == buckets {
                break;
            }

            // One sum per bucket half is left. Map the `x^2` halves through
            // the endomorphism, then merge the two halves of each bucket.
            ws.slots.clear();
            ws.slots.extend_from_slice(&ws.live);
            ws.live.clear();
            for k in (1..keys).step_by(2) {
                if ws.starts[k] != ws.starts[k + 1] {
                    ws.live.push(ws.slots[ws.starts[k] as usize]);
                }
            }
            f.run(NegPhi {
                arena: &mut ws.arena,
                live: &ws.live,
            });
            ws.live.clear();
            ws.live.extend_from_slice(&ws.slots);
            for b in 0..buckets {
                ws.starts[b + 1] = ws.starts[2 * b + 2];
            }
            keys = buckets;
        }

        ws.slots.clear();
        ws.slots.resize(buckets, NO_POINT);
        for b in 0..buckets {
            if ws.starts[b] != ws.starts[b + 1] {
                let slot = ws.live[ws.starts[b] as usize];
                if !infinity
                    || !is_infinity(&ws.arena[slot as usize].export::<F>())
                {
                    ws.slots[b] = slot;
                }
            }
        }
        f.run(Fold {
            arena: &ws.arena,
            slots: &ws.slots,
        })
    }

    /// Evaluate `sum_i polys[k][i] * bases[i]` for each `k`.
    pub(crate) fn msm<const K: usize>(
        &self,
        polys: [&[BlsScalar]; K],
    ) -> [blst_p1; K] {
        for poly in polys {
            assert!(poly.len() <= self.bases, "more scalars than bases");
        }

        let digits_per_set =
            polys.iter().map(|p| p.len()).max().unwrap_or(0) * 2 * self.copies;
        let bucket_bits = self.window - 1;
        // Aim for `TASK_DIGITS` per range, with at least 16 buckets so that
        // every vector width folds whole blocks.
        let wanted = digits_per_set.div_ceil(TASK_DIGITS).max(1);
        let range_bits =
            bucket_bits
                .saturating_sub(
                    wanted.next_power_of_two().trailing_zeros() as usize
                )
                .max(bucket_bits.min(4));
        let buckets = 1usize << range_bits;
        let ranges_per_set = 1usize << (bucket_bits - range_bits);
        let ranges = self.groups * ranges_per_set;

        let chunks: Vec<(usize, usize)> = polys
            .iter()
            .enumerate()
            .flat_map(|(k, poly)| {
                (0..poly.len()).step_by(RECODE_CHUNK).map(move |i| (k, i))
            })
            .collect();
        let parts: Vec<Partition> = chunks
            .par_iter()
            .map(|&(k, first)| {
                let end = (first + RECODE_CHUNK).min(polys[k].len());
                self.partition(&polys[k][first..end], first, range_bits)
            })
            .collect();

        // One task per polynomial and range. Ranges with skewed digits split
        // by scalar chunk, which is sound because the sums are linear.
        let mut tasks = Vec::with_capacity(polys.len() * ranges);
        let mut chunk = 0;
        for (poly, scalars) in polys.iter().enumerate() {
            let end = chunk + scalars.len().div_ceil(RECODE_CHUNK);
            for range in 0..ranges {
                let mut begin = chunk;
                let mut digits = 0;
                for (c, part) in parts[..end].iter().enumerate().skip(chunk) {
                    digits += part.range(range).len();
                    if digits >= 2 * TASK_DIGITS || (c + 1 == end && digits > 0)
                    {
                        tasks.push(Task {
                            poly,
                            range,
                            chunks: begin..c + 1,
                        });
                        begin = c + 1;
                        digits = 0;
                    }
                }
            }
            chunk = end;
        }

        let sums: Vec<(blst_p1, blst_p1)> = tasks
            .par_iter()
            .map(|task| {
                WORKSPACE.with(|ws| {
                    let ws = &mut *ws.borrow_mut();
                    let parts = &parts[task.chunks.clone()];
                    let r = task.range;
                    with_vector!(self.engine, f => {
                        self.sum_range(f, ws, parts, r, buckets)
                    })
                })
            })
            .collect();

        let mut out = [blst_p1::default(); K];
        out.par_iter_mut().enumerate().for_each(|(poly, out)| {
            let mut weighted = vec![blst_p1::default(); ranges];
            let mut plain = vec![blst_p1::default(); ranges];
            for (task, (w, p)) in tasks.iter().zip(&sums) {
                if task.poly == poly {
                    p1_add(&mut weighted[task.range], w);
                    p1_add(&mut plain[task.range], p);
                }
            }
            let mut total = blst_p1::default();
            for g in (0..self.groups).rev() {
                if g + 1 < self.groups {
                    for _ in 0..self.window {
                        p1_double(&mut total);
                    }
                }
                let set = g * ranges_per_set..(g + 1) * ranges_per_set;
                let (sum, _) =
                    join_blocks(&weighted[set.clone()], &plain[set], buckets);
                p1_add(&mut total, &sum);
            }
            *out = total;
        });
        out
    }
}
