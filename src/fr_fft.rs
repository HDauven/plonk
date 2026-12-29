// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! Fourier transforms on [`FrVector`]s.
//!
//! An input of `rows * columns` elements is a matrix in row-major order. The
//! first pass transforms its columns and multiplies each element by a power of
//! the root of unity, the second one transforms its rows. Both work on as many
//! columns or rows at once as there are lanes, with no shuffling of lanes.

use alloc::vec::Vec;

use dusk_bls12_381::BlsScalar;
use rayon::prelude::*;

use crate::fast_fr::{FastFr, mul_fast};
use crate::fr_vector::{Engine, FrVector, Kernel};

/// Elements that a task of a pass transforms at least, if there are as many.
const TASK_LEN: usize = 4096;

/// A Fourier transform of a fixed size, on a fixed coset.
pub(crate) struct Fft {
    engine: Engine,
    /// Powers of the roots of unity of order `rows` and `columns`.
    column_roots: Vec<FastFr>,
    row_roots: Vec<FastFr>,
    /// `shift^(row * columns)`, or nothing without a shift.
    row_shifts: Vec<FastFr>,
    /// `shift^len`
    shift_len: FastFr,
    /// `factor * shift^column * root^(column * frequency)`, for each frequency
    /// of each group of columns that the first pass works on at once.
    twiddles: Vec<FastFr>,
}

/// Reverse the low `len.ilog2()` bits of `i`.
#[inline(always)]
fn reverse_bits(i: usize, len: usize) -> usize {
    i.reverse_bits() >> 1 >> (usize::BITS - 1 - len.ilog2())
}

fn pow(x: &BlsScalar, exponent: usize) -> BlsScalar {
    x.pow_vartime(&[exponent as u64, 0, 0, 0])
}

impl Fft {
    /// The transform that evaluates polynomials of `2^log_len` coefficients,
    /// times `factor`, at `shift * root^i` for every `i`. `root` is a
    /// primitive root of unity of order `2^log_len`.
    pub(crate) fn new(
        engine: Engine,
        log_len: u32,
        root: &BlsScalar,
        shift: &BlsScalar,
        factor: &BlsScalar,
    ) -> Self {
        let len = 1usize << log_len;
        // A transform of four elements needs no multiplications.
        let columns = 1 << log_len.div_ceil(2).max(2).min(log_len);
        let rows = len / columns;
        let lanes = engine.lanes();
        assert!(columns.is_multiple_of(lanes) && rows.is_multiple_of(lanes));

        let powers = |x: BlsScalar, len: usize| -> Vec<FastFr> {
            let mut power = BlsScalar::one();
            (0..len)
                .map(|_| {
                    let scaled = engine.scale(&power);
                    power *= x;
                    scaled
                })
                .collect()
        };
        let mut twiddles = FastFr::zeros(len);
        twiddles.par_chunks_mut(rows * lanes).enumerate().for_each(
            |(group, twiddles)| {
                for lane in 0..lanes {
                    let column = group * lanes + lane;
                    let ratio = FastFr::from_bls(&pow(root, column));
                    let mut twiddle =
                        engine.scale(&(factor * pow(shift, column)));
                    for slot in twiddles.iter_mut().skip(lane).step_by(lanes) {
                        *slot = twiddle;
                        twiddle = mul_fast(twiddle, ratio);
                    }
                }
            },
        );

        Self {
            engine,
            column_roots: powers(pow(root, columns), rows),
            row_roots: powers(pow(root, rows), columns),
            row_shifts: match *shift == BlsScalar::one() {
                true => Vec::new(),
                false => powers(pow(shift, columns), rows),
            },
            shift_len: FastFr::from_bls(&pow(shift, len)),
            twiddles,
        }
    }

    /// The number of points.
    pub(crate) fn len(&self) -> usize {
        self.twiddles.len()
    }

    /// Transform `evaluations` into a vector with room for `extra` more
    /// elements.
    pub(crate) fn interpolate(
        &self,
        evaluations: &[BlsScalar],
        extra: usize,
    ) -> Vec<BlsScalar> {
        let mut out = FastFr::zeros(self.len() + extra);
        out.truncate(self.len());
        self.run(
            FastFr::slice_from_bls(evaluations),
            &mut out,
            &mut FastFr::zeros(self.len()),
        );
        FastFr::vec_to_bls(out)
    }

    /// Transform a polynomial, which may have a few coefficients more or less
    /// than there are points. `frequencies` is memory for as many elements.
    pub(crate) fn run(
        &self,
        polynomial: &[FastFr],
        out: &mut [FastFr],
        frequencies: &mut [FastFr],
    ) {
        let len = self.len();
        let (rows, columns) = (self.column_roots.len(), self.row_roots.len());
        let lanes = self.engine.lanes();

        let (low, high) = polynomial.split_at(len.min(polynomial.len()));
        let mut padded = Vec::new();
        let low = match low.len() < len {
            true => {
                padded.extend_from_slice(low);
                padded.resize(len, FastFr::ZERO);
                &padded
            }
            false => low,
        };
        // `X^len` is constant on the coset.
        let mut first_row = low[..columns].to_vec();
        let mut power = self.shift_len;
        for high in high.chunks(len) {
            assert!(high.len() <= columns);
            for (slot, x) in first_row.iter_mut().zip(high) {
                *slot = slot.add_portable(mul_fast(*x, power));
            }
            power = mul_fast(power, self.shift_len);
        }

        let group = rows * lanes;
        let task = group * (TASK_LEN / group).max(1);
        frequencies[..len]
            .par_chunks_mut(task)
            .zip(self.twiddles.par_chunks(task))
            .enumerate()
            .for_each(|(i, (out, twiddles))| {
                self.engine.run(Columns {
                    fft: self,
                    rest: low,
                    first_row: &first_row,
                    first_column: i * task / rows,
                    twiddles,
                    out,
                });
            });

        let task = (TASK_LEN / columns).max(lanes);
        let mut tasks: Vec<_> = (0..rows.div_ceil(task))
            .map(|_| Vec::with_capacity(columns))
            .collect();
        for out in out[..len].chunks_mut(rows) {
            for (task, out) in tasks.iter_mut().zip(out.chunks_mut(task)) {
                task.push(out);
            }
        }
        tasks.into_par_iter().enumerate().for_each(|(i, mut out)| {
            self.engine.run(Rows {
                fft: self,
                frequencies,
                first_row: i * task,
                out: &mut out,
            });
        });
    }
}

/// Transforms the columns of the input from `first_column` on.
struct Columns<'a> {
    fft: &'a Fft,
    first_row: &'a [FastFr],
    /// The input, of which the first row is not used.
    rest: &'a [FastFr],
    first_column: usize,
    twiddles: &'a [FastFr],
    out: &'a mut [FastFr],
}

impl Kernel for Columns<'_> {
    type Out = ();

    #[inline(always)]
    fn run<F: FrVector>(self, f: F) {
        let fft = self.fft;
        let (rows, columns) = (fft.column_roots.len(), fft.row_roots.len());
        let mut x = vec![f.splat(&FastFr::ZERO); rows];
        let group = rows * F::LANES;
        for (i, out) in self.out.chunks_exact_mut(group).enumerate() {
            let column = self.first_column + i * F::LANES;
            x[0] = f.load(&self.first_row[column..], 1);
            for row in 1..rows {
                x[row] = f.load(&self.rest[row * columns + column..], 1);
                if !fft.row_shifts.is_empty() {
                    x[row] = f.mul(&x[row], &f.splat(&fft.row_shifts[row]));
                }
            }
            transform::<F, false>(f, &mut x, &fft.column_roots);
            let twiddles = &self.twiddles[i * group..][..group];
            for frequency in 0..rows {
                let twiddle = f.load(&twiddles[frequency * F::LANES..], 1);
                let y = f.mul(&x[reverse_bits(frequency, rows)], &twiddle);
                f.store(&y, &mut out[frequency * F::LANES..], 1);
            }
        }
    }
}

/// Transforms the rows of the output of [`Columns`] from `first_row` on.
struct Rows<'a, 'b> {
    fft: &'a Fft,
    frequencies: &'a [FastFr],
    first_row: usize,
    /// These rows in each column of the output.
    out: &'a mut [&'b mut [FastFr]],
}

impl Kernel for Rows<'_, '_> {
    type Out = ();

    #[inline(always)]
    fn run<F: FrVector>(self, f: F) {
        let (rows, columns) =
            (self.fft.column_roots.len(), self.fft.row_roots.len());
        let mut x = vec![f.splat(&FastFr::ZERO); columns];
        for i in (0..self.out[0].len()).step_by(F::LANES) {
            let row = self.first_row + i;
            for group in 0..columns / F::LANES {
                let group_rows =
                    &self.frequencies[(group * rows + row) * F::LANES..];
                for lane in 0..F::LANES {
                    x[group * F::LANES + lane] =
                        f.load(&group_rows[lane..], F::LANES);
                }
            }
            transform::<F, true>(f, &mut x, &self.fft.row_roots);
            for (column, out) in self.out.iter_mut().enumerate() {
                let y = &x[reverse_bits(column, columns)];
                f.store(y, &mut out[i..], 1);
            }
        }
    }
}

/// Transform `x` in place, with the output in bit-reversed order. The input may
/// reach 2, and the output does not exceed 1 if `REDUCE` and 8 otherwise.
#[inline(always)]
fn transform<F: FrVector, const REDUCE: bool>(
    f: F,
    x: &mut [F::El],
    roots: &[FastFr],
) {
    let len = x.len();
    assert!(roots.len() == len);
    let mut size = len;
    if len.ilog2() % 2 == 1 {
        size /= 2;
        for i in 0..size {
            let (a, b) = (x[i], x[i + size]);
            x[i] = f.reduce(&f.add(&a, &b));
            x[i + size] = f.mul(&f.sub::<2>(&a, &b), &f.splat(&roots[i]));
        }
    }
    let quarter = f.splat(&roots[len / 4]);
    while size > 1 {
        let step = len / size;
        size /= 4;
        for i in 0..size {
            let w1 = f.splat(&roots[i * step]);
            let w2 = f.splat(&roots[2 * i * step]);
            let w3 = f.splat(&roots[3 * i * step]);
            let mut j = i;
            while j < len {
                let [a, b, c, d] = f.butterfly(
                    [&x[j], &x[j + size], &x[j + 2 * size], &x[j + 3 * size]],
                    &quarter,
                );
                let out = if i > 0 {
                    [
                        f.reduce(&a),
                        f.mul(&c, &w2),
                        f.mul(&b, &w1),
                        f.mul(&d, &w3),
                    ]
                } else if size > 1 || REDUCE {
                    [f.reduce(&a), f.reduce(&c), f.reduce(&b), f.reduce(&d)]
                } else {
                    [a, c, b, d]
                };
                x[j] = out[0];
                x[j + size] = out[1];
                x[j + 2 * size] = out[2];
                x[j + 3 * size] = out[3];
                j += 4 * size;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use dusk_bls12_381::GENERATOR;
    use ff::Field;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;
    use crate::fft::{EvaluationDomain, Polynomial};

    #[test]
    fn transforms_match_evaluations() {
        let mut rng = StdRng::seed_from_u64(0xff7);
        for log_len in 0..=9u32 {
            let domain = EvaluationDomain::new(1 << log_len).unwrap();
            let len = domain.size();
            let factor = BlsScalar::random(&mut rng);
            for engine in Engine::all() {
                if len < engine.lanes() * engine.lanes() {
                    continue;
                }
                for shift in [BlsScalar::one(), GENERATOR] {
                    let fft = Fft::new(
                        engine,
                        log_len,
                        &domain.group_gen,
                        &shift,
                        &factor,
                    );
                    for coefficients in [0, 1, len / 2 + 1, len, len + 3] {
                        let polynomial: Vec<_> = (0..coefficients)
                            .map(|_| BlsScalar::random(&mut rng))
                            .collect();
                        let mut out = FastFr::zeros(len);
                        let mut used = vec![FastFr::from_bls(&factor); len];
                        fft.run(
                            FastFr::slice_from_bls(&polynomial),
                            &mut out,
                            &mut used,
                        );
                        let polynomial =
                            Polynomial::from_coefficients_vec(polynomial);
                        let expected: Vec<_> = domain
                            .elements()
                            .map(|x| factor * polynomial.evaluate(&(shift * x)))
                            .collect();
                        assert_eq!(
                            FastFr::vec_to_bls(out),
                            expected,
                            "{engine:?} {len} {coefficients}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn large_transforms_match_the_domain_for_any_number_of_threads() {
        let mut rng = StdRng::seed_from_u64(0xff8);
        for log_len in [13, 14] {
            let domain = EvaluationDomain::new(1 << log_len).unwrap();
            let evaluations: Vec<_> = (0..domain.size())
                .map(|_| BlsScalar::random(&mut rng))
                .collect();
            let expected = domain.ifft(&evaluations);
            for engine in Engine::all() {
                let fft = Fft::new(
                    engine,
                    log_len,
                    &domain.group_gen_inv,
                    &BlsScalar::one(),
                    &domain.size_inv,
                );
                for threads in [1, 5] {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap();
                    let out = pool.install(|| fft.interpolate(&evaluations, 2));
                    assert_eq!(out, expected, "{engine:?} {log_len} {threads}");
                }
            }
        }
    }
}
