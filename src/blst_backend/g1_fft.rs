// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! FFT over G1 points, which turns the powers of a commit key into its
//! Lagrange form.
//!
//! Every stage of the Stockham FFT reads one buffer and writes another, so its
//! `n / 2` butterflies `(a + [w]b, a - [w]b)` run in any order. A task takes a
//! run of them, keeps all points affine, and shares one field inversion per
//! doubling or addition step among them.
//!
//! `[w]b` splits `w` over the endomorphism, `w = r + q * x^2`, and recodes both
//! halves with odd digits only. The partial sums `[u]b + [v x^2]b` then keep
//! `v` odd and small, so in a group of prime order they never meet infinity or
//! the next addend. If the inputs still produce a degenerate step, its
//! denominator is zero and the transform reports failure.

use alloc::vec::Vec;

use dusk_bls12_381::BlsScalar;
use rayon::prelude::*;

use super::fp_vector::{FpVector, Kernel, Point, Words};
use super::msm_table::split_scalar;
use super::scalar_to_blst_le_bytes;
use super::verify::glv_beta;

/// Butterflies of one task.
const CHUNK: usize = 512;
/// 4-bit digits of a scalar half.
const DIGITS: usize = 32;
/// Index of `[2]b` in [`Multiples`].
const TWICE: usize = 8;

/// A twiddle `w = r + q * x^2`, with the halves rounded up to the odd numbers
/// `r + c` and `q + c'` for `c, c'` in `1..=2`.
struct Twiddle {
    /// Odd digits in `-15..=15`, least significant first, of both halves.
    digits: [[i8; DIGITS]; 2],
    /// Entry of [`Multiples`] that holds `[c]b` and `[c']b`.
    excess: [usize; 2],
}

impl Twiddle {
    fn new(w: &BlsScalar) -> Self {
        let (r, q) = split_scalar(&scalar_to_blst_le_bytes(w));
        let ((r, excess_r), (q, excess_q)) = (recode(r), recode(q));
        Self {
            digits: [r, q],
            excess: [excess_r, excess_q],
        }
    }
}

fn recode(half: i128) -> ([i8; DIGITS], usize) {
    let (odd, excess) = if half & 1 == 0 {
        (half + 1, 0)
    } else {
        (half + 2, TWICE)
    };
    let sign = if odd < 0 { -1 } else { 1 };
    let mut rest = odd.unsigned_abs();
    let mut digits = [0; DIGITS];
    for digit in &mut digits[..DIGITS - 1] {
        // `rest - digit` is an odd multiple of 16.
        *digit = sign * ((rest & 31) as i8 - 16);
        rest = ((rest >> 5) << 1) | 1;
    }
    // Halves are below 0.68 * 2^127, so the last digit is at most 7.
    digits[DIGITS - 1] = sign * rest as i8;
    (digits, excess)
}

/// A multiple `m` of a point and the abscissa of `[x^2]m = -phi(m)`.
#[derive(Clone, Copy, Default)]
struct Multiple {
    x: Words,
    phi_x: Words,
    /// Always a product, so that it may be negated on loading.
    y: Words,
}

/// `[1]b, [3]b, ..., [15]b, [2]b`.
type Multiples = [Multiple; 9];

/// An affine point per lane.
#[derive(Clone, Copy)]
struct Affine<F: FpVector> {
    x: F::El,
    y: F::El,
}

/// The second operands of a round of additions, by vector.
trait Addend<F: FpVector> {
    fn x(&self, f: F, vector: usize) -> F::El;
    /// Possibly negated by [`FpVector::load_signed`].
    fn y(&self, f: F, vector: usize) -> F::El;
}

struct Same<'a, F: FpVector>(&'a [Affine<F>]);

impl<F: FpVector> Addend<F> for Same<'_, F> {
    #[inline(always)]
    fn x(&self, _: F, vector: usize) -> F::El {
        self.0[vector].x
    }

    #[inline(always)]
    fn y(&self, _: F, vector: usize) -> F::El {
        self.0[vector].y
    }
}

/// Which multiple of its point each butterfly adds.
#[derive(Clone, Copy)]
enum Step {
    /// Digit `.1` of half `.0`.
    Digit(usize, usize),
    /// Minus the excess of half `.0`.
    Excess(usize),
}

#[derive(Clone, Copy)]
struct Lookup<'a> {
    multiples: &'a [Multiples],
    twiddles: &'a [&'a Twiddle],
    step: Step,
}

impl Lookup<'_> {
    /// The entry for butterfly `i`, and whether to subtract it. Indices past
    /// the end repeat the last butterfly.
    #[inline(always)]
    fn entry(&self, i: usize) -> (&Multiple, bool) {
        let i = i.min(self.twiddles.len() - 1);
        let twiddle = self.twiddles[i];
        let (entry, negative, half) = match self.step {
            Step::Digit(half, k) => {
                let digit = twiddle.digits[half][k];
                (digit.unsigned_abs() as usize >> 1, digit < 0, half)
            }
            Step::Excess(half) => (twiddle.excess[half], true, half),
        };
        // `-phi` negates the ordinate.
        (&self.multiples[i][entry], negative != (half == 1))
    }
}

impl<F: FpVector> Addend<F> for Lookup<'_> {
    #[inline(always)]
    fn x(&self, f: F, vector: usize) -> F::El {
        let (Step::Digit(half, _) | Step::Excess(half)) = self.step;
        let mut src = [&self.multiples[0][0].x; 8];
        let mut l = 0;
        while l < F::LANES {
            let (multiple, _) = self.entry(vector * F::LANES + l);
            src[l] = if half == 0 {
                &multiple.x
            } else {
                &multiple.phi_x
            };
            l += 1;
        }
        f.load(&src)
    }

    #[inline(always)]
    fn y(&self, f: F, vector: usize) -> F::El {
        let mut src = [&self.multiples[0][0].y; 8];
        let mut signs = [0; 8];
        let mut l = 0;
        while l < F::LANES {
            let (multiple, negative) = self.entry(vector * F::LANES + l);
            src[l] = &multiple.y;
            signs[l] = if negative { u64::MAX } else { 0 };
            l += 1;
        }
        f.load_signed(&src, &signs)
    }
}

/// The denominators of a round and the products of all earlier ones.
type Saved<F> = Vec<(<F as FpVector>::El, <F as FpVector>::El)>;

/// `acc += addend`, or `false` if a denominator is zero.
#[inline(always)]
fn add_all<F: FpVector, A: Addend<F>>(
    f: F,
    acc: &mut [Affine<F>],
    addend: &A,
    saved: &mut Saved<F>,
) -> bool {
    saved.clear();
    let mut product = [f.one(), f.one()];
    let mut v = 0;
    while v < acc.len() {
        let dx = f.sub(&addend.x(f, v), &acc[v].x);
        saved.push((dx, product[v & 1]));
        product[v & 1] = f.mul(&product[v & 1], &dx);
        v += 1;
    }
    if !f.invert(&mut product) {
        return false;
    }
    while v > 0 {
        v -= 1;
        let (dx, before) = saved[v];
        let inv_dx = f.mul(&product[v & 1], &before);
        product[v & 1] = f.mul(&product[v & 1], &dx);
        let Affine { x, y } = acc[v];
        let slope = f.slope(&y, &addend.y(f, v), &inv_dx);
        let (x, y) = f.chord(&slope, &x, &y, &addend.x(f, v));
        acc[v] = Affine { x, y };
    }
    true
}

/// `acc = 2 * acc`, or `false` if an ordinate is zero.
#[inline(always)]
fn double_all<F: FpVector>(
    f: F,
    acc: &mut [Affine<F>],
    saved: &mut Saved<F>,
) -> bool {
    saved.clear();
    let mut product = [f.one(), f.one()];
    let mut v = 0;
    while v < acc.len() {
        let dy = f.add(&acc[v].y, &acc[v].y);
        saved.push((dy, product[v & 1]));
        product[v & 1] = f.mul(&product[v & 1], &dy);
        v += 1;
    }
    if !f.invert(&mut product) {
        return false;
    }
    while v > 0 {
        v -= 1;
        let (dy, before) = saved[v];
        let inv_dy = f.mul(&product[v & 1], &before);
        product[v & 1] = f.mul(&product[v & 1], &dy);
        let Affine { x, y } = acc[v];
        let slope = f.mul(&f.triple(&f.sqr(&x)), &inv_dy);
        let (x, y) = f.chord(&slope, &x, &y, &x);
        acc[v] = Affine { x, y };
    }
    true
}

/// `count` points from `src[at..]`, repeating the last one to fill a vector.
#[inline(always)]
fn load_points<F: FpVector>(
    f: F,
    src: &[Point],
    count: usize,
) -> Vec<Affine<F>> {
    let vectors = count.div_ceil(F::LANES);
    let mut out = Vec::with_capacity(vectors);
    let mut v = 0;
    while v < vectors {
        let mut x = [&src[0].x; 8];
        let mut y = [&src[0].y; 8];
        let mut l = 0;
        while l < F::LANES {
            let p = &src[(v * F::LANES + l).min(count - 1)];
            x[l] = &p.x;
            y[l] = &p.y;
            l += 1;
        }
        out.push(Affine {
            x: f.load(&x),
            y: f.load(&y),
        });
        v += 1;
    }
    out
}

/// Store entry `entry` of every table of multiples.
#[inline(always)]
fn store_multiples<F: FpVector>(
    f: F,
    points: &[Affine<F>],
    multiples: &mut [Multiples],
    entry: usize,
    beta: &F::El,
) {
    let mut v = 0;
    while v < points.len() {
        let mut x = [[0; 6]; 8];
        let mut phi_x = [[0; 6]; 8];
        let mut y = [[0; 6]; 8];
        f.store(&points[v].x, &mut x);
        f.store(&f.mul(&points[v].x, beta), &mut phi_x);
        f.store(&f.mul(&points[v].y, &f.one()), &mut y);
        let mut l = 0;
        while l < F::LANES && v * F::LANES + l < multiples.len() {
            multiples[v * F::LANES + l][entry] = Multiple {
                x: x[l],
                phi_x: phi_x[l],
                y: y[l],
            };
            l += 1;
        }
        v += 1;
    }
}

#[inline(always)]
fn add_step<F: FpVector>(
    f: F,
    acc: &mut [Affine<F>],
    lookup: Lookup<'_>,
    step: Step,
    saved: &mut Saved<F>,
) -> bool {
    add_all(f, acc, &Lookup { step, ..lookup }, saved)
}

/// `[w]b` for each point and its twiddle, or `None` if a step is degenerate.
#[inline(always)]
fn scale<F: FpVector>(
    f: F,
    points: &[Affine<F>],
    twiddles: &[&Twiddle],
    saved: &mut Saved<F>,
) -> Option<Vec<Affine<F>>> {
    let beta = f.load(&[&F::import(glv_beta()); 8]);
    let mut multiples = vec![Multiples::default(); twiddles.len()];
    let mut acc = points.to_vec();
    store_multiples(f, &acc, &mut multiples, 0, &beta);
    let mut twice = acc.clone();
    if !double_all(f, &mut twice, saved) {
        return None;
    }
    store_multiples(f, &twice, &mut multiples, TWICE, &beta);
    let mut entry = 1;
    while entry < TWICE {
        if !add_all(f, &mut acc, &Same(&twice), saved) {
            return None;
        }
        store_multiples(f, &acc, &mut multiples, entry, &beta);
        entry += 1;
    }

    let mut k = DIGITS - 1;
    let digit = Lookup {
        multiples: &multiples,
        twiddles,
        step: Step::Digit(0, k),
    };
    let mut v = 0;
    while v < acc.len() {
        acc[v] = Affine {
            x: digit.x(f, v),
            y: digit.y(f, v),
        };
        v += 1;
    }
    let mut ok = add_step(f, &mut acc, digit, Step::Digit(1, k), saved);
    while k > 0 {
        k -= 1;
        ok = ok
            && double_all(f, &mut acc, saved)
            && double_all(f, &mut acc, saved)
            && double_all(f, &mut acc, saved)
            && double_all(f, &mut acc, saved)
            && add_step(f, &mut acc, digit, Step::Digit(0, k), saved)
            && add_step(f, &mut acc, digit, Step::Digit(1, k), saved);
    }
    ok = ok
        && add_step(f, &mut acc, digit, Step::Excess(0), saved)
        && add_step(f, &mut acc, digit, Step::Excess(1), saved);
    ok.then_some(acc)
}

/// The butterflies `first..first + sums.len()` of a stage. Returns `false` if
/// a step is degenerate.
struct Butterflies<'a> {
    src: &'a [Point],
    sums: &'a mut [Point],
    differences: &'a mut [Point],
    first: usize,
    /// Butterflies per twiddle, a power of two.
    block: usize,
    /// Powers of the root of order `n`. The first block has twiddle one.
    twiddles: &'a [Twiddle],
}

impl Kernel for Butterflies<'_> {
    type Out = bool;

    #[inline(always)]
    fn run<F: FpVector>(self, f: F) -> bool {
        let count = self.sums.len();
        if count == 0 {
            return true;
        }
        let mut a = Vec::with_capacity(count);
        let mut b = Vec::with_capacity(count);
        let mut twiddles = Vec::with_capacity(count);
        let mut i = 0;
        while i < count {
            let t = self.first + i;
            let start = t & !(self.block - 1);
            a.push(self.src[t + start]);
            b.push(self.src[t + start + self.block]);
            twiddles.push(&self.twiddles[start]);
            i += 1;
        }
        let a = load_points(f, &a, count);
        let mut b = load_points(f, &b, count);
        let mut saved = Vec::with_capacity(a.len());
        if self.first >= self.block {
            match scale(f, &b, &twiddles, &mut saved) {
                Some(scaled) => b = scaled,
                None => return false,
            }
        }

        // Both sums share the denominator.
        saved.clear();
        let mut product = [f.one(), f.one()];
        let mut v = 0;
        while v < a.len() {
            let dx = f.sub(&b[v].x, &a[v].x);
            saved.push((dx, product[v & 1]));
            product[v & 1] = f.mul(&product[v & 1], &dx);
            v += 1;
        }
        if !f.invert(&mut product) {
            return false;
        }
        while v > 0 {
            v -= 1;
            let (dx, before) = saved[v];
            let inv_dx = f.mul(&product[v & 1], &before);
            product[v & 1] = f.mul(&product[v & 1], &dx);
            let first = v * F::LANES;
            let (a, b) = (&a[v], &b[v]);
            let slope = f.slope(&a.y, &b.y, &inv_dx);
            let sum = f.chord(&slope, &a.x, &a.y, &b.x);
            store_points(f, sum, &mut self.sums[first..]);
            let slope = f.slope(&a.y, &f.neg(&b.y), &inv_dx);
            let difference = f.chord(&slope, &a.x, &a.y, &b.x);
            store_points(f, difference, &mut self.differences[first..]);
        }
        true
    }
}

/// Store a vector of points, whose ordinates become products, to as many slots
/// as there are.
#[inline(always)]
fn store_points<F: FpVector>(f: F, (x, y): (F::El, F::El), dst: &mut [Point]) {
    let mut xs = [[0; 6]; 8];
    let mut ys = [[0; 6]; 8];
    f.store(&x, &mut xs);
    f.store(&f.mul(&y, &f.one()), &mut ys);
    let mut l = 0;
    while l < F::LANES && l < dst.len() {
        dst[l] = Point { x: xs[l], y: ys[l] };
        l += 1;
    }
}

/// `sum_i [w^(i * j)] points[i]` for each `j`, where `roots` holds the first
/// `n / 2` powers of the root `w` of order `n = points.len()`.
///
/// Takes finite points whose ordinates are products and returns the same, or
/// `None` if the points are degenerate, such as equal or related by a root of
/// unity.
pub(super) fn fft<F: FpVector>(
    f: F,
    points: &[Point],
    roots: &[BlsScalar],
) -> Option<Vec<Point>> {
    let n = points.len();
    assert!(n.is_power_of_two() && roots.len() == n / 2);
    let twiddles: Vec<Twiddle> = roots.par_iter().map(Twiddle::new).collect();

    // Before a stage with blocks of size `m`, `src[2 * m * j + k]` is the
    // `j`-th output of the FFT over the points `k, k + 2 * m, k + 4 * m, ...`.
    let mut src = points.to_vec();
    let mut dst = vec![Point::default(); n];
    let mut block = n / 2;
    while block > 0 {
        let (sums, differences) = dst.split_at_mut(n / 2);
        let done = sums
            .par_chunks_mut(CHUNK)
            .zip(differences.par_chunks_mut(CHUNK))
            .enumerate()
            .all(|(chunk, (sums, differences))| {
                let first = chunk * CHUNK;
                let trivial = block.saturating_sub(first).min(sums.len());
                let (sums, more_sums) = sums.split_at_mut(trivial);
                let (differences, more_differences) =
                    differences.split_at_mut(trivial);
                f.run(Butterflies {
                    src: &src,
                    sums,
                    differences,
                    first,
                    block,
                    twiddles: &twiddles,
                }) && f.run(Butterflies {
                    src: &src,
                    sums: more_sums,
                    differences: more_differences,
                    first: first + trivial,
                    block,
                    twiddles: &twiddles,
                })
            });
        if !done {
            return None;
        }
        core::mem::swap(&mut src, &mut dst);
        block /= 2;
    }
    Some(src)
}
