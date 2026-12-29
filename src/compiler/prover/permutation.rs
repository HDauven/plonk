// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! The evaluations of the permutation polynomial `z`.
//!
//! With `num` and `den` for the numerator and denominator of each row,
//!
//! ```text
//! z[i] = num[0] * ... * num[i - 1] / (den[0] * ... * den[i - 1])
//!      = num[0] * ... * num[i - 1] * den[i] * ... * den[n - 1] / (all den)
//! ```
//!
//! needs only one inversion. The products within segments of the domain are
//! computed first, and then multiplied by those of the other segments.

use alloc::vec::Vec;

use dusk_bls12_381::BlsScalar;
use rayon::prelude::*;

use crate::fast_fr::{FastFr, invert_fast_fr_nonzero, mul_fast};
use crate::fr_vector::{Engine, FrVector, Kernel, MAX_LANES};

/// The most rows of a segment, of which a task has one for each lane.
const SEGMENT_LEN: usize = 256;

/// Compute `z` on the domain with the elements `roots`.
pub(super) fn evaluate(
    engine: Engine,
    roots: &[FastFr],
    wires: [&[BlsScalar]; 4],
    sigma: [&[BlsScalar]; 4],
    beta: &BlsScalar,
    gamma: &BlsScalar,
) -> Vec<BlsScalar> {
    let n = roots.len();
    let lanes = engine.lanes();
    let segment = SEGMENT_LEN.min(n / lanes);
    let task = segment * lanes;
    let wires = wires.map(FastFr::slice_from_bls);
    let sigma = sigma.map(FastFr::slice_from_bls);
    let beta = engine.scale(beta);
    let gamma = FastFr::from_bls(gamma);

    // Every row divides both products by the same power of the scale. It
    // cancels, as there are `n` rows in what is multiplied and in what is
    // divided by.
    let mut numerators = FastFr::zeros(n);
    let mut denominators = FastFr::zeros(n);
    let products: Vec<_> = numerators
        .par_chunks_mut(task)
        .zip(denominators.par_chunks_mut(task))
        .enumerate()
        .flat_map_iter(|(i, (numerators, denominators))| {
            let rows = i * task..(i + 1) * task;
            let products = engine.run(Products {
                roots: &roots[rows.clone()],
                wires: wires.map(|x| &x[rows.clone()]),
                sigma: sigma.map(|x| &x[rows.clone()]),
                beta,
                gamma,
                numerators,
                denominators,
            });
            products.into_iter().take(lanes)
        })
        .collect();

    // Multiply the numerators of the segments before each one with the
    // denominators of those after it.
    let mut factors = vec![FastFr::ONE; products.len()];
    let mut denominator = FastFr::ONE;
    for (factor, (_, product)) in factors.iter_mut().zip(&products).rev() {
        *factor = denominator;
        denominator = mul_fast(denominator, *product);
    }
    assert!(
        !denominator.is_zero(),
        "permutation denominator must be nonzero"
    );
    // The scale makes up for the two products in `Finish`.
    let mut numerator = invert_fast_fr_nonzero(denominator);
    for _ in 0..2 {
        numerator = engine.scale(&numerator.to_bls());
    }
    for (factor, (product, _)) in factors.iter_mut().zip(&products) {
        *factor = mul_fast(*factor, numerator);
        numerator = mul_fast(numerator, *product);
    }

    numerators
        .par_chunks_mut(task)
        .zip(denominators.par_chunks(task))
        .zip(factors.par_chunks(lanes))
        .for_each(|((numerators, denominators), factors)| {
            engine.run(Finish {
                numerators,
                denominators,
                factors,
            });
        });
    FastFr::vec_to_bls(numerators)
}

/// Computes the products of the numerators before each row, and those of the
/// denominators from each row on, in as many segments as there are lanes.
/// Returns the products of whole segments.
struct Products<'a> {
    roots: &'a [FastFr],
    wires: [&'a [FastFr]; 4],
    sigma: [&'a [FastFr]; 4],
    /// `beta` times [`FrVector::SCALE`]
    beta: FastFr,
    gamma: FastFr,
    numerators: &'a mut [FastFr],
    denominators: &'a mut [FastFr],
}

impl Kernel for Products<'_> {
    type Out = [(FastFr, FastFr); MAX_LANES];

    // The comments give the ranges of elements above 2.
    #[inline(always)]
    fn run<F: FrVector>(self, f: F) -> Self::Out {
        let segment = self.roots.len() / F::LANES;
        let beta = f.splat(&self.beta);
        let gamma = f.splat(&self.gamma);
        let one = f.splat(&FastFr::ONE);
        let mut numerator = one;
        let mut denominator = one;
        // Two products that depend on the previous row, in opposite
        // directions, leave time to compute the factors.
        for i in 0..segment {
            f.store(&numerator, &mut self.numerators[i..], segment);
            let x = f.mul(&beta, &f.load(&self.roots[i..], segment));
            let a = f.add(&f.load(&self.wires[0][i..], segment), &gamma);
            let b = f.add(&f.load(&self.wires[1][i..], segment), &gamma);
            let c = f.add(&f.load(&self.wires[2][i..], segment), &gamma);
            let d = f.add(&f.load(&self.wires[3][i..], segment), &gamma);
            let row = f.mul(
                &f.mul(
                    &f.add(&a, &x),                // 3.1
                    &f.add(&b, &f.times::<7>(&x)), // 9.2
                ),
                &f.mul(
                    &f.add(&c, &f.times::<13>(&x)), // 15.4
                    &f.add(&d, &f.times::<17>(&x)), // 19.5
                ), // 9.6
            );
            numerator = f.mul(&numerator, &row);

            let i = segment - 1 - i;
            let mut factors = [one; 4];
            for j in 0..4 {
                let wire = f.load(&self.wires[j][i..], segment);
                let sigma = f.load(&self.sigma[j][i..], segment);
                let sigma = f.mul(&beta, &sigma);
                factors[j] = f.add(&f.add(&wire, &gamma), &sigma); // 3.1
            }
            let row = f.mul(
                &f.mul(&factors[0], &factors[1]),
                &f.mul(&factors[2], &factors[3]),
            );
            denominator = f.mul(&denominator, &row);
            f.store(&denominator, &mut self.denominators[i..], segment);
        }

        let mut products = [[FastFr::ZERO; MAX_LANES]; 2];
        f.store(&numerator, &mut products[0], 1);
        f.store(&denominator, &mut products[1], 1);
        let mut out = [(FastFr::ZERO, FastFr::ZERO); MAX_LANES];
        for i in 0..MAX_LANES {
            out[i] = (products[0][i], products[1][i]);
        }
        out
    }
}

/// Multiplies each numerator by its denominator and the factor of its segment.
struct Finish<'a> {
    numerators: &'a mut [FastFr],
    denominators: &'a [FastFr],
    factors: &'a [FastFr],
}

impl Kernel for Finish<'_> {
    type Out = ();

    #[inline(always)]
    fn run<F: FrVector>(self, f: F) {
        let segment = self.numerators.len() / F::LANES;
        let factor = f.load(self.factors, 1);
        for i in 0..segment {
            let numerator = f.load(&self.numerators[i..], segment);
            let denominator = f.load(&self.denominators[i..], segment);
            let out = f.mul(&f.mul(&numerator, &denominator), &factor);
            f.store(&out, &mut self.numerators[i..], segment);
        }
    }
}

#[cfg(test)]
mod tests {
    use core::array;

    use ff::Field;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;
    use crate::composer::permutation::constants::{K1, K2, K3};
    use crate::fft::EvaluationDomain;

    /// The definition: a running product of ratios.
    fn reference(
        domain: &EvaluationDomain,
        wires: &[Vec<BlsScalar>; 4],
        sigma: &[Vec<BlsScalar>; 4],
        beta: &BlsScalar,
        gamma: &BlsScalar,
    ) -> Vec<BlsScalar> {
        let mut z = BlsScalar::one();
        let ks = [BlsScalar::one(), K1, K2, K3];
        domain
            .elements()
            .enumerate()
            .map(|(i, root)| {
                let value = z;
                for j in 0..4 {
                    let wire = wires[j][i] + gamma;
                    let copy = wire + beta * sigma[j][i];
                    z *= wire + beta * ks[j] * root;
                    z *= copy.invert().unwrap();
                }
                value
            })
            .collect()
    }

    #[test]
    fn products_match_the_running_ratio() {
        let mut rng = StdRng::seed_from_u64(0x9e23);
        for log_n in [0, 1, 2, 6, 7, 10, 12] {
            let domain = EvaluationDomain::new(1 << log_n).unwrap();
            let n = domain.size();
            let mut random = || -> [Vec<BlsScalar>; 4] {
                array::from_fn(|_| {
                    (0..n).map(|_| BlsScalar::random(&mut rng)).collect()
                })
            };
            let (wires, sigma) = (random(), random());
            let beta = BlsScalar::random(&mut rng);
            let gamma = BlsScalar::random(&mut rng);
            let expected = reference(&domain, &wires, &sigma, &beta, &gamma);
            let roots: Vec<_> =
                domain.elements().map(|x| FastFr::from_bls(&x)).collect();
            for engine in Engine::all() {
                if n < engine.lanes() {
                    continue;
                }
                let actual = evaluate(
                    engine,
                    &roots,
                    wires.each_ref().map(|x| &x[..]),
                    sigma.each_ref().map(|x| &x[..]),
                    &beta,
                    &gamma,
                );
                assert_eq!(actual, expected, "{engine:?} {n}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "permutation denominator must be nonzero")]
    fn zero_denominators_are_rejected() {
        let ones = [BlsScalar::one(); 64];
        let mut zero = ones;
        zero[9] = -BlsScalar::from(2);
        evaluate(
            Engine::detect(64),
            &[FastFr::ONE; 64],
            [&ones, &ones, &zero, &ones],
            [&ones; 4],
            &BlsScalar::one(),
            &BlsScalar::one(),
        );
    }
}
