// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! Evaluation, linear combination and division of polynomials on
//! [`FrVector`]s.

use alloc::vec::Vec;

use dusk_bls12_381::BlsScalar;
use rayon::prelude::*;

use crate::fast_fr::{FastFr, mul_fast};
use crate::fr_vector::{Engine, FrVector, Kernel};

/// The number of points in [`Residue`], a multiple of the lanes of every
/// engine.
pub(crate) const RESIDUE_LEN: usize = 16;

/// Coefficients that a task of [`divide_combination`] works on.
const BLOCK_LEN: usize = 1024;

/// Computes the coefficients of `polynomial` modulo `X^RESIDUE_LEN - power`.
struct Residue<'a> {
    polynomial: &'a [FastFr],
    power: FastFr,
}

impl Kernel for Residue<'_> {
    type Out = [FastFr; RESIDUE_LEN];

    #[inline(always)]
    fn run<F: FrVector>(self, f: F) -> Self::Out {
        let (blocks, rest) = self.polynomial.as_chunks::<RESIDUE_LEN>();
        let mut out = [FastFr::ZERO; RESIDUE_LEN];
        out[..rest.len()].copy_from_slice(rest);

        let vectors = RESIDUE_LEN / F::LANES;
        let power = f.splat(&self.power);
        let mut sums = [power; RESIDUE_LEN];
        for i in 0..vectors {
            sums[i] = f.load(&out[i * F::LANES..], 1);
        }
        for block in blocks.iter().rev() {
            for i in 0..vectors {
                let x = f.load(&block[i * F::LANES..], 1);
                sums[i] = f.add(&f.mul(&sums[i], &power), &x);
            }
        }
        for i in 0..vectors {
            f.store(&f.reduce(&sums[i]), &mut out[i * F::LANES..], 1);
        }
        out
    }
}

/// The coefficients of `polynomial` modulo `X^RESIDUE_LEN - point^RESIDUE_LEN`,
/// which has the same value at `point`.
pub(crate) fn residue(
    engine: Engine,
    polynomial: &[FastFr],
    point: &BlsScalar,
) -> [FastFr; RESIDUE_LEN] {
    let power = point.pow_vartime(&[RESIDUE_LEN as u64, 0, 0, 0]);
    engine.run(Residue {
        polynomial,
        power: engine.scale(&power),
    })
}

/// Evaluate `polynomial` at `point` with Horner's rule.
pub(crate) fn horner(polynomial: &[FastFr], point: &FastFr) -> FastFr {
    polynomial.iter().rev().fold(FastFr::ZERO, |sum, x| {
        mul_fast(sum, *point).add_portable(*x)
    })
}

/// Evaluate `polynomial` at `point`.
pub(crate) fn evaluate(
    polynomial: &[BlsScalar],
    point: &BlsScalar,
) -> BlsScalar {
    let polynomial = FastFr::slice_from_bls(polynomial);
    let residue = residue(Engine::detect(polynomial.len()), polynomial, point);
    horner(&residue, &FastFr::from_bls(point)).to_bls()
}

/// `first * ratio^i` for `i` below `len`.
pub(crate) fn powers(
    first: &BlsScalar,
    ratio: &BlsScalar,
    len: usize,
) -> Vec<FastFr> {
    let mut out = FastFr::zeros(len);
    let fast_ratio = FastFr::from_bls(ratio);
    out.par_chunks_mut(BLOCK_LEN)
        .enumerate()
        .for_each(|(i, out)| {
            let start = ratio.pow_vartime(&[(i * BLOCK_LEN) as u64, 0, 0, 0]);
            let mut power = FastFr::from_bls(&(first * start));
            for slot in out {
                *slot = power;
                power = mul_fast(power, fast_ratio);
            }
        });
    out
}

/// Terms that [`Combination`] reduces at once.
const TERMS: usize = 8;

/// Computes the sum of `factor * coefficients` over all terms.
struct Combination<'a> {
    terms: &'a [([FastFr; TERMS], [&'a [FastFr]; TERMS])],
    out: &'a mut [FastFr],
}

impl Kernel for Combination<'_> {
    type Out = ();

    #[inline(always)]
    fn run<F: FrVector>(self, f: F) {
        let zero = f.splat(&FastFr::ZERO);
        for i in (0..self.out.len()).step_by(F::LANES) {
            let mut sum = zero;
            for (factors, coefficients) in self.terms {
                let mut a = [zero; TERMS];
                let mut b = [zero; TERMS];
                for j in 0..TERMS {
                    a[j] = f.splat(&factors[j]);
                    b[j] = f.load(&coefficients[j][i..], 1);
                }
                // Up to 1 + 8 / 35, so 28 of these could be added.
                sum = f.add(&sum, &f.dot(a.each_ref(), b.each_ref()));
            }
            f.store(&f.reduce(&sum), &mut self.out[i..], 1);
        }
    }
}

/// Divide the sum of `factor * polynomial` over all `terms` by `X - point`.
/// Returns the quotient, with leading zeros, and the remainder, which is the
/// value of the sum at `point`.
pub(crate) fn divide_combination(
    terms: &[(BlsScalar, &[BlsScalar])],
    point: &BlsScalar,
) -> (Vec<BlsScalar>, BlsScalar) {
    let len = terms.iter().map(|(_, x)| x.len()).max().unwrap_or(0);
    let len = len.next_multiple_of(BLOCK_LEN);
    let engine = Engine::detect(len);
    let terms: Vec<_> = terms
        .iter()
        .map(|(factor, x)| (engine.scale(factor), FastFr::slice_from_bls(x)))
        .collect();
    let point_fast = FastFr::from_bls(point);

    // Combine the terms and evaluate every block.
    let mut out = FastFr::zeros(len);
    let values: Vec<_> = out
        .par_chunks_mut(BLOCK_LEN)
        .enumerate()
        .map(|(i, out)| {
            combine_block(engine, &terms, i * BLOCK_LEN, out);
            horner(&residue(engine, out, point), &point_fast)
        })
        .collect();

    // The remainder of all coefficients from the end of each block on.
    let step = point.pow_vartime(&[BLOCK_LEN as u64, 0, 0, 0]);
    let step = FastFr::from_bls(&step);
    let mut remainder = FastFr::ZERO;
    let mut remainders = values;
    for slot in remainders.iter_mut().rev() {
        let value = *slot;
        *slot = remainder;
        remainder = mul_fast(remainder, step).add_portable(value);
    }

    // Every coefficient of the quotient is the remainder of those above it.
    let engine = Engine::detect(1);
    out.par_chunks_mut(BLOCK_LEN).zip(remainders).for_each(
        |(coefficients, remainder)| {
            engine.run(Divide {
                coefficients,
                remainder,
                point: engine.scale(point),
            });
        },
    );
    (FastFr::vec_to_bls(out), remainder.to_bls())
}

/// Combine the coefficients from `start` on.
fn combine_block(
    engine: Engine,
    terms: &[(FastFr, &[FastFr])],
    start: usize,
    out: &mut [FastFr],
) {
    // Pad the polynomials that end in this block.
    let end = start + BLOCK_LEN;
    let ends: Vec<_> = terms
        .iter()
        .filter(|(_, x)| (start + 1..end).contains(&x.len()))
        .map(|(factor, x)| {
            let mut padded = [FastFr::ZERO; BLOCK_LEN];
            padded[..x.len() - start].copy_from_slice(&x[start..]);
            (*factor, padded)
        })
        .collect();
    let ends = ends.iter().map(|(factor, x)| (*factor, &x[..]));
    let blocks: Vec<_> = terms
        .iter()
        .filter(|(_, x)| x.len() >= end)
        .map(|(factor, x)| (*factor, &x[start..end]))
        .chain(ends)
        .filter(|(factor, _)| !factor.is_zero())
        .collect();

    let zero = [FastFr::ZERO; BLOCK_LEN];
    let terms: Vec<_> = blocks
        .chunks(TERMS)
        .map(|chunk| {
            let mut factors = [FastFr::ZERO; TERMS];
            let mut coefficients = [&zero[..]; TERMS];
            for (i, (factor, x)) in chunk.iter().enumerate() {
                factors[i] = *factor;
                coefficients[i] = x;
            }
            (factors, coefficients)
        })
        .collect();
    engine.run(Combination { terms: &terms, out });
}

/// Divides by `X - point`, given the remainder of the coefficients above these.
struct Divide<'a> {
    coefficients: &'a mut [FastFr],
    remainder: FastFr,
    point: FastFr,
}

impl Kernel for Divide<'_> {
    type Out = ();

    #[inline(always)]
    fn run<F: FrVector>(self, f: F) {
        assert!(F::LANES == 1);
        let point = f.splat(&self.point);
        let mut remainder = f.splat(&self.remainder);
        for x in self.coefficients.iter_mut().rev() {
            let x = core::slice::from_mut(x);
            let coefficient = f.load(x, 1);
            f.store(&remainder, x, 1);
            remainder = f.add(&f.mul(&remainder, &point), &coefficient);
        }
    }
}

#[cfg(test)]
mod tests {
    use ff::Field;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;

    fn random(len: usize, rng: &mut StdRng) -> Vec<BlsScalar> {
        (0..len).map(|_| BlsScalar::random(&mut *rng)).collect()
    }

    fn reference(polynomial: &[BlsScalar], x: &BlsScalar) -> BlsScalar {
        polynomial
            .iter()
            .rev()
            .fold(BlsScalar::zero(), |sum, a| sum * x + a)
    }

    #[test]
    fn residues_have_the_value_of_the_polynomial() {
        let mut rng = StdRng::seed_from_u64(0xe7a1);
        let point = BlsScalar::random(&mut rng);
        for len in [0, 1, 15, 16, 17, 64, 1027] {
            let polynomial = random(len, &mut rng);
            let expected = reference(&polynomial, &point);
            assert_eq!(evaluate(&polynomial, &point), expected, "{len}");
            for engine in Engine::all() {
                let residue = residue(
                    engine,
                    FastFr::slice_from_bls(&polynomial),
                    &point,
                );
                let actual = horner(&residue, &FastFr::from_bls(&point));
                assert_eq!(actual.to_bls(), expected, "{engine:?} {len}");
            }
        }
    }

    #[test]
    fn blocks_combine_the_terms_that_reach_them() {
        let mut rng = StdRng::seed_from_u64(0xe7a2);
        let start = BLOCK_LEN;
        let lengths = [0, 1, start, start + 1, start + 700, 2 * start, 5000];
        // Enough terms for several reductions.
        let polynomials: Vec<_> = (0..4)
            .flat_map(|_| lengths)
            .map(|len| (BlsScalar::random(&mut rng), random(len, &mut rng)))
            .collect();
        let expected: Vec<_> = (start..2 * start)
            .map(|i| {
                polynomials
                    .iter()
                    .filter_map(|(factor, x)| Some(factor * x.get(i)?))
                    .sum::<BlsScalar>()
            })
            .collect();
        for engine in Engine::all() {
            let terms: Vec<_> = polynomials
                .iter()
                .map(|(factor, x)| {
                    (engine.scale(factor), FastFr::slice_from_bls(x))
                })
                .collect();
            let mut out = FastFr::zeros(BLOCK_LEN);
            combine_block(engine, &terms, start, &mut out);
            assert_eq!(FastFr::vec_to_bls(out), expected, "{engine:?}");
        }
    }

    #[test]
    fn quotient_and_remainder_make_up_the_combination() {
        let mut rng = StdRng::seed_from_u64(0xe7a3);
        for lengths in [[0, 0], [1, 0], [2, 3], [1024, 1025], [4099, 1700]] {
            let polynomials = lengths.map(|len| random(len, &mut rng));
            let factors = [BlsScalar::random(&mut rng), BlsScalar::one()];
            let terms = [
                (factors[0], &polynomials[0][..]),
                (factors[1], &polynomials[1][..]),
                (BlsScalar::zero(), &polynomials[0][..]),
            ];
            let point = BlsScalar::random(&mut rng);
            let (quotient, remainder) = divide_combination(&terms, &point);
            for x in [point, BlsScalar::random(&mut rng)] {
                let sum: BlsScalar =
                    terms.iter().map(|(a, p)| a * reference(p, &x)).sum();
                assert_eq!(
                    sum,
                    reference(&quotient, &x) * (x - point) + remainder,
                    "{lengths:?}"
                );
            }
            let len = lengths[0].max(lengths[1]);
            assert!(
                quotient
                    .iter()
                    .skip(len.saturating_sub(1))
                    .all(|x| *x == BlsScalar::zero())
            );
        }
    }
}
