// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! The quotient polynomial.
//!
//! Its `4n + TAIL` coefficients are `u + (X^4n - g^4n) * tail`, where `u` is
//! interpolated from the `4n` points of four cosets of the domain, on which
//! the factor of `tail` is zero, and `tail` from a few more points.

use alloc::vec::Vec;
use core::array;

use dusk_bls12_381::{BlsScalar, GENERATOR};
use dusk_jubjub::EDWARDS_D;
use rayon::prelude::*;

use crate::fast_fr::FastFr;
use crate::fft::{EvaluationDomain, Evaluations, Polynomial};
use crate::fr_fft::Fft;
use crate::fr_poly::{RESIDUE_LEN, horner, powers, residue};
use crate::fr_vector::{Engine, FrVector, Kernel, MAX_LANES, splat_all};
use crate::proof_system::ProverKey;
use crate::util::batch_inversion;

/// Coefficients of the quotient from `X^4n` on.
///
/// The numerator has at most the degree of the product of `z`, of degree
/// `n + 2`, with the wires `a`, `b` and `d`, of degree `n + 2`, and `c`, of
/// degree `n + 1`. The quotient has `n` less, so `4n + 9`.
const TAIL: usize = 10;

/// Points of a task.
const CHUNK_LEN: usize = 512;

/// The witness polynomials and the challenges that a quotient depends on.
pub(super) struct Witness<'a> {
    pub(super) wires: [&'a [BlsScalar]; 4],
    pub(super) z: &'a [BlsScalar],
    pub(super) public_inputs: &'a [BlsScalar],
    pub(super) alpha: BlsScalar,
    pub(super) beta: BlsScalar,
    pub(super) gamma: BlsScalar,
    pub(super) range: BlsScalar,
    pub(super) logic: BlsScalar,
    pub(super) fixed_base: BlsScalar,
    pub(super) variable_base: BlsScalar,
}

/// Transforms and evaluations of the circuit that every proof uses.
///
/// Unless noted otherwise, elements hold [`FrVector::SCALE`] times their value.
pub(super) struct QuotientTables {
    engine: Engine,
    cosets: [Coset; 4],
    /// The inverse of the primitive fourth root of unity that relates the
    /// `n`-th powers of the cosets.
    quarter_inv: FastFr,
    /// `g^(-n * i)`
    chunk_factors: [FastFr; 4],
    tail: Tail,
}

/// The points `shift * root^i`, where `root` generates the domain.
struct Coset {
    fft: Fft,
    circuit: Circuit,
    /// `shift^-i / (4 * (shift^n - 1))`, not scaled.
    unshift: Vec<FastFr>,
}

/// The points `shift * root^i`, where `root` has the order [`RESIDUE_LEN`].
struct Tail {
    shift: BlsScalar,
    next_shift: BlsScalar,
    points: [BlsScalar; RESIDUE_LEN],
    /// The points after these in the domain, times its generator.
    next_points: [BlsScalar; RESIDUE_LEN],
    circuit: Circuit,
    /// `1 / (point^n - 1)`
    vanishing_inv: [BlsScalar; RESIDUE_LEN],
    /// `point^n`
    chunk_powers: [BlsScalar; RESIDUE_LEN],
    /// `1 / (point^4n - g^4n)`
    factor_inv: [BlsScalar; RESIDUE_LEN],
    /// `g^4n`
    constant: BlsScalar,
    /// `point_i^-j / RESIDUE_LEN`
    interpolate: [[BlsScalar; RESIDUE_LEN]; TAIL],
}

/// Evaluations of the polynomials of a circuit.
struct Circuit {
    /// The points themselves.
    x: Vec<FastFr>,
    /// The first Lagrange polynomial.
    first: Vec<FastFr>,
    sigma: [Vec<FastFr>; 4],
    /// `q_m`, `q_l`, `q_r`, `q_o`, `q_f`, `q_c` and `q_arith`.
    arithmetic: [Vec<FastFr>; 7],
    /// The selectors of the range, logic, fixed-base and variable-base gates,
    /// if there are any such gates.
    widgets: [Option<Vec<FastFr>>; 4],
}

fn pow(x: &BlsScalar, exponent: usize) -> BlsScalar {
    x.pow_vartime(&[exponent as u64, 0, 0, 0])
}

/// Apply `f` to all `items` in parallel.
fn parallel<T: Sync, U: Default + Send, const N: usize>(
    items: [T; N],
    f: impl Fn(&T) -> U + Sync,
) -> [U; N] {
    let mut out = array::from_fn(|_| U::default());
    out.par_iter_mut()
        .zip(&items)
        .for_each(|(slot, item)| *slot = f(item));
    out
}

impl Circuit {
    /// Collect evaluations at the points `x`, given their `n`-th powers less
    /// one. `evaluate` returns the scaled ones of a polynomial, given its
    /// coefficients and its evaluations on `8n` points.
    fn new(
        engine: Engine,
        n: usize,
        key: &ProverKey,
        x: Vec<FastFr>,
        vanishing: impl Fn(usize) -> BlsScalar + Sync,
        evaluate: impl Fn(&[BlsScalar], &[BlsScalar]) -> Vec<FastFr> + Sync,
    ) -> Self {
        // (x^n - 1) / (n * (x - 1)). No point is in the domain.
        let n = BlsScalar::from(n as u64);
        let mut first = FastFr::zeros(x.len());
        first
            .par_chunks_mut(CHUNK_LEN)
            .zip(x.par_chunks(CHUNK_LEN))
            .enumerate()
            .for_each(|(i, (first, x))| {
                let mut inverses: Vec<_> = x
                    .iter()
                    .map(|x| n * (x.to_bls() - BlsScalar::one()))
                    .collect();
                batch_inversion(&mut inverses);
                for (j, slot) in first.iter_mut().enumerate() {
                    let vanishing = vanishing(i * CHUNK_LEN + j);
                    *slot = engine.scale(&(inverses[j] * vanishing));
                }
            });

        let arithmetic = &key.arithmetic;
        let permutation = &key.permutation;
        let evaluate = |(polynomial, evaluations): &&(Polynomial, _)| {
            let evaluations: &Evaluations = evaluations;
            evaluate(polynomial, &evaluations.evals)
        };
        Self {
            x: x.par_iter().map(|x| engine.scale(&x.to_bls())).collect(),
            first,
            sigma: parallel(
                [
                    &permutation.s_sigma_1,
                    &permutation.s_sigma_2,
                    &permutation.s_sigma_3,
                    &permutation.s_sigma_4,
                ],
                evaluate,
            ),
            arithmetic: parallel(
                [
                    &arithmetic.q_m,
                    &arithmetic.q_l,
                    &arithmetic.q_r,
                    &arithmetic.q_o,
                    &arithmetic.q_f,
                    &arithmetic.q_c,
                    &arithmetic.q_arith,
                ],
                evaluate,
            ),
            widgets: parallel(
                [
                    &key.range.q_range,
                    &key.logic.q_logic,
                    &key.fixed_base.q_fixed_group_add,
                    &key.variable_base.q_variable_group_add,
                ],
                |widget| (!widget.0.is_zero()).then(|| evaluate(widget)),
            ),
        }
    }
}

impl QuotientTables {
    pub(super) fn new(
        engine: Engine,
        domain: &EvaluationDomain,
        key: &ProverKey,
    ) -> Self {
        let n = domain.size();
        let root = EvaluationDomain::new(4 * n)
            .expect("the domain of the prover key is larger")
            .group_gen;

        let cosets = array::from_fn(|i| {
            let shift = GENERATOR * pow(&root, i);
            Coset::new(engine, domain, key, i, &shift)
        });

        let generator_inv = GENERATOR.invert().expect("nonzero");
        let quarter_inv = pow(&root, n).invert().expect("nonzero");
        Self {
            engine,
            cosets,
            quarter_inv: engine.scale(&quarter_inv),
            chunk_factors: array::from_fn(|i| {
                engine.scale(&pow(&generator_inv, i * n))
            }),
            tail: Tail::new(engine, domain, key),
        }
    }

    /// Compute the quotient, split in chunks of `n` coefficients. The last one
    /// has the remaining ones as well, without leading zeros.
    ///
    /// If the witness does not satisfy the circuit, there is no quotient and
    /// this returns other polynomials.
    pub(super) fn compute(
        &self,
        ifft: &Fft,
        witness: &Witness,
    ) -> [Vec<BlsScalar>; 4] {
        let n = ifft.len();
        let gates = Gates::new(self.engine, witness);
        let [a, b, c, d] = witness.wires;
        let polynomials = [a, b, c, d, witness.z, witness.public_inputs]
            .map(FastFr::slice_from_bls);

        let mut out: [Vec<FastFr>; 4] = array::from_fn(|i| {
            let len = n + if i == 3 { TAIL } else { 0 };
            // The caller blinds each chunk with one more coefficient.
            let mut out = FastFr::zeros(len + 1);
            out.truncate(len);
            out
        });
        let (numerator, ()) = rayon::join(
            || self.tail.numerator(self.engine, &gates, &polynomials),
            || {
                // One coset at a time, to reuse the memory.
                let mut workspace = Workspace::new(n);
                for (out, coset) in out.iter_mut().zip(&self.cosets) {
                    coset.numerator(
                        self.engine,
                        &gates,
                        &polynomials,
                        &mut workspace,
                    );
                    let [frequencies, ..] = &mut workspace.frequencies;
                    ifft.run(&workspace.numerator, &mut out[..n], frequencies);
                }
            },
        );

        let [low, mid, high, fourth] = &mut out;
        low.par_chunks_mut(CHUNK_LEN)
            .zip(mid.par_chunks_mut(CHUNK_LEN))
            .zip(high.par_chunks_mut(CHUNK_LEN))
            .zip(fourth[..n].par_chunks_mut(CHUNK_LEN))
            .enumerate()
            .for_each(|(i, (((low, mid), high), fourth))| {
                self.engine.run(Combine {
                    tables: self,
                    start: i * CHUNK_LEN,
                    chunks: [low, mid, high, fourth],
                });
            });

        let tail = self.tail.coefficients(
            self.engine,
            &numerator,
            out.each_ref().map(|chunk| &chunk[..n]),
        );
        let mut add = |i: usize, x: BlsScalar| {
            let chunk = (i / n).min(3);
            let slot = &mut out[chunk][i - chunk * n];
            *slot = slot.add_portable(FastFr::from_bls(&x));
        };
        for (i, x) in tail.into_iter().enumerate() {
            add(i, -(self.tail.constant * x));
            add(4 * n + i, x);
        }

        let mut out = out.map(FastFr::vec_to_bls);
        let fourth = &mut out[3];
        while fourth.len() > 1 && fourth.last() == Some(&BlsScalar::zero()) {
            fourth.pop();
        }
        out
    }
}

/// Memory that the cosets share.
struct Workspace {
    /// The evaluations of each polynomial. The first ones are repeated, so
    /// that every point is followed by the next one.
    evaluations: [Vec<FastFr>; 6],
    /// Intermediate values of the transform of each polynomial.
    frequencies: [Vec<FastFr>; 6],
    numerator: Vec<FastFr>,
}

impl Workspace {
    fn new(n: usize) -> Self {
        Self {
            evaluations: array::from_fn(|_| FastFr::zeros(n + MAX_LANES)),
            frequencies: array::from_fn(|_| FastFr::zeros(n)),
            numerator: FastFr::zeros(n),
        }
    }
}

impl Coset {
    fn new(
        engine: Engine,
        domain: &EvaluationDomain,
        key: &ProverKey,
        index: usize,
        shift: &BlsScalar,
    ) -> Self {
        let n = domain.size();
        let one = BlsScalar::one();
        let vanishing = pow(shift, n) - one;
        let unshift = (BlsScalar::from(4) * vanishing)
            .invert()
            .expect("no coset is the domain");
        Self {
            fft: Fft::new(
                engine,
                domain.log_size_of_group,
                &domain.group_gen,
                shift,
                &engine.scale(&one).to_bls(),
            ),
            circuit: Circuit::new(
                engine,
                n,
                key,
                powers(shift, &domain.group_gen, n),
                |_| vanishing,
                |_, evaluations| {
                    let mut out = FastFr::zeros(n);
                    engine.run(Deinterleave {
                        evaluations: FastFr::slice_from_bls(
                            &evaluations[2 * index..],
                        ),
                        scale_sq: engine.scale(&engine.scale(&one).to_bls()),
                        out: &mut out,
                    });
                    out
                },
            ),
            unshift: powers(&unshift, &shift.invert().expect("nonzero"), n),
        }
    }

    /// Evaluate the numerator of the quotient.
    fn numerator(
        &self,
        engine: Engine,
        gates: &Gates,
        polynomials: &[&[FastFr]; 6],
        workspace: &mut Workspace,
    ) {
        let n = self.fft.len();
        let Workspace {
            evaluations,
            frequencies,
            numerator,
        } = workspace;
        evaluations
            .par_iter_mut()
            .zip(frequencies)
            .zip(polynomials)
            .filter(|(_, polynomial)| !polynomial.is_empty())
            .for_each(|((out, frequencies), polynomial)| {
                let (points, repeated) = out.split_at_mut(n);
                self.fft.run(polynomial, points, frequencies);
                for (slot, x) in repeated.iter_mut().zip(points) {
                    *slot = *x;
                }
            });
        let [a, b, c, d, z, public_inputs] = evaluations.each_ref();
        numerator
            .par_chunks_mut(CHUNK_LEN)
            .enumerate()
            .for_each(|(i, out)| {
                engine.run(Numerator {
                    gates,
                    circuit: &self.circuit,
                    rows: [a, b, c, d, z, public_inputs],
                    next_rows: [&a[1..], &b[1..], &d[1..], &z[1..]],
                    start: i * CHUNK_LEN,
                    out,
                });
            });
    }
}

impl Tail {
    fn new(engine: Engine, domain: &EvaluationDomain, key: &ProverKey) -> Self {
        let n = domain.size();
        let one = BlsScalar::one();
        // This is on none of the cosets, and neither is a point that it
        // relates to by a root of unity.
        let shift = GENERATOR.square();
        let next_shift = shift * domain.group_gen;
        let root = EvaluationDomain::new(RESIDUE_LEN)
            .expect("the field has these roots of unity")
            .group_gen;
        let points: [_; RESIDUE_LEN] =
            array::from_fn(|i| shift * pow(&root, i));
        let constant = pow(&GENERATOR, 4 * n);
        let scale = engine.scale(&one).to_bls();
        let invert = |x: BlsScalar| x.invert().expect("not on a coset");
        let interpolate = |i: usize, j: usize| {
            invert(BlsScalar::from(RESIDUE_LEN as u64) * pow(&points[j], i))
        };
        Self {
            shift,
            next_shift,
            points,
            next_points: points.map(|x| x * domain.group_gen),
            circuit: Circuit::new(
                engine,
                n,
                key,
                points.iter().map(FastFr::from_bls).collect(),
                |i| pow(&points[i], n) - one,
                |polynomial, _| {
                    let polynomial = FastFr::slice_from_bls(polynomial);
                    evaluate(engine, polynomial, &shift, &points).to_vec()
                },
            ),
            vanishing_inv: points.map(|x| invert(scale * (pow(&x, n) - one))),
            chunk_powers: points.map(|x| pow(&x, n)),
            factor_inv: points.map(|x| invert(pow(&x, 4 * n) - constant)),
            constant,
            interpolate: array::from_fn(|i| {
                array::from_fn(|j| interpolate(i, j))
            }),
        }
    }

    /// Evaluate the numerator of the quotient.
    fn numerator(
        &self,
        engine: Engine,
        gates: &Gates,
        polynomials: &[&[FastFr]; 6],
    ) -> [FastFr; RESIDUE_LEN] {
        let mut rows = [[FastFr::ZERO; RESIDUE_LEN]; 6];
        let mut next_rows = [[FastFr::ZERO; RESIDUE_LEN]; 4];
        rayon::join(
            || {
                rows.par_iter_mut().zip(polynomials).for_each(
                    |(out, polynomial)| {
                        *out = evaluate(
                            engine,
                            polynomial,
                            &self.shift,
                            &self.points,
                        );
                    },
                )
            },
            || {
                next_rows.par_iter_mut().zip([0usize, 1, 3, 4]).for_each(
                    |(out, i)| {
                        *out = evaluate(
                            engine,
                            polynomials[i],
                            &self.next_shift,
                            &self.next_points,
                        );
                    },
                )
            },
        );
        let mut out = [FastFr::ZERO; RESIDUE_LEN];
        engine.run(Numerator {
            gates,
            circuit: &self.circuit,
            rows: rows.each_ref().map(|x| &x[..]),
            next_rows: next_rows.each_ref().map(|x| &x[..]),
            start: 0,
            out: &mut out,
        });
        out
    }

    /// The coefficients of `(numerator / (X^n - 1) - u) / (X^4n - g^4n)`, given
    /// the chunks of `n` coefficients of `u`.
    fn coefficients(
        &self,
        engine: Engine,
        numerator: &[FastFr; RESIDUE_LEN],
        chunks: [&[FastFr]; 4],
    ) -> [BlsScalar; TAIL] {
        let mut residues = [[FastFr::ZERO; RESIDUE_LEN]; 4];
        residues
            .par_iter_mut()
            .zip(chunks)
            .for_each(|(out, x)| *out = residue(engine, x, &self.shift));
        let values: [_; RESIDUE_LEN] = array::from_fn(|i| {
            let point = FastFr::from_bls(&self.points[i]);
            let u = residues.iter().rev().fold(BlsScalar::zero(), |u, x| {
                u * self.chunk_powers[i] + horner(x, &point).to_bls()
            });
            let quotient = numerator[i].to_bls() * self.vanishing_inv[i];
            (quotient - u) * self.factor_inv[i]
        });
        self.interpolate
            .map(|row| row.iter().zip(values).map(|(a, b)| a * b).sum())
    }
}

/// Scales every eighth of `evaluations`.
struct Deinterleave<'a> {
    evaluations: &'a [FastFr],
    /// The square of [`FrVector::SCALE`]
    scale_sq: FastFr,
    out: &'a mut [FastFr],
}

impl Kernel for Deinterleave<'_> {
    type Out = ();

    #[inline(always)]
    fn run<F: FrVector>(self, f: F) {
        let scale_sq = f.splat(&self.scale_sq);
        for i in (0..self.out.len()).step_by(F::LANES) {
            let x = f.load(&self.evaluations[8 * i..], 8);
            f.store(&f.mul(&x, &scale_sq), &mut self.out[i..], 1);
        }
    }
}

/// Evaluate `polynomial` at `points`, which are `shift` times a power of the
/// root of unity of order [`RESIDUE_LEN`]. Returns scaled values.
fn evaluate(
    engine: Engine,
    polynomial: &[FastFr],
    shift: &BlsScalar,
    points: &[BlsScalar; RESIDUE_LEN],
) -> [FastFr; RESIDUE_LEN] {
    let residue = residue(engine, polynomial, shift);
    points.map(|x| {
        engine.scale(&horner(&residue, &FastFr::from_bls(&x)).to_bls())
    })
}

/// The scaled constants of [`Numerator`].
struct Gates {
    /// `1`, `2`, `3`, `81`, `83`, `-36` and the parameter `d` of JubJub.
    constants: [FastFr; 7],
    /// `beta`, `gamma`, `alpha`, `-alpha` and `alpha^2`.
    permutation: [FastFr; 5],
    /// The factors of the constraints of each gate: odd powers of its
    /// separation challenge.
    range: [FastFr; 4],
    logic: [FastFr; 5],
    fixed_base: [FastFr; 4],
    variable_base: [FastFr; 3],
}

impl Gates {
    fn new(engine: Engine, witness: &Witness) -> Self {
        fn odd_powers<const N: usize>(
            engine: Engine,
            x: &BlsScalar,
        ) -> [FastFr; N] {
            array::from_fn(|i| engine.scale(&pow(x, 2 * i + 1)))
        }
        let alpha = witness.alpha;
        let small = |x: u64| BlsScalar::from(x);
        Self {
            constants: [
                small(1),
                small(2),
                small(3),
                small(81),
                small(83),
                -small(36),
                EDWARDS_D,
            ]
            .map(|x| engine.scale(&x)),
            permutation: [
                witness.beta,
                witness.gamma,
                alpha,
                -alpha,
                alpha.square(),
            ]
            .map(|x| engine.scale(&x)),
            range: odd_powers(engine, &witness.range),
            logic: odd_powers(engine, &witness.logic),
            fixed_base: odd_powers(engine, &witness.fixed_base),
            variable_base: odd_powers(engine, &witness.variable_base),
        }
    }
}

/// Evaluates the numerator of the quotient from `start` on: the constraints of
/// all gates and of the permutation, separated by the challenges.
struct Numerator<'a> {
    gates: &'a Gates,
    circuit: &'a Circuit,
    /// `a`, `b`, `c`, `d`, `z` and the public inputs.
    rows: [&'a [FastFr]; 6],
    /// `a`, `b`, `d` and `z` in the next row.
    next_rows: [&'a [FastFr]; 4],
    start: usize,
    out: &'a mut [FastFr],
}

/// `x * (x - 1) * (x - 2) * (x - 3)`, which is zero for two bits. `x` may reach
/// 5, and the result is below 1.2.
#[inline(always)]
fn quartic<F: FrVector>(f: F, x: &F::El, two: &F::El, three: &F::El) -> F::El {
    // The product of the outer factors, and of the inner ones less 2.
    let y = f.mul(x, &f.sub::<1>(x, three));
    f.mul(&y, &f.add(&y, two))
}

impl Kernel for Numerator<'_> {
    type Out = ();

    // The comments give the ranges of elements above 2.
    #[inline(always)]
    fn run<F: FrVector>(self, f: F) {
        let gates = self.gates;
        let zero = f.splat(&FastFr::ZERO);
        let [one, two, three, n81, n83, minus_36, edwards_d] =
            splat_all(f, &gates.constants);
        let [beta, gamma, alpha, minus_alpha, alpha_sq] =
            splat_all(f, &gates.permutation);
        let range = splat_all(f, &gates.range);
        let logic = splat_all(f, &gates.logic);
        let fixed_base = splat_all(f, &gates.fixed_base);
        let variable_base = splat_all(f, &gates.variable_base);

        let circuit = self.circuit;
        let [q_m, q_l, q_r, q_o, q_f, q_c, q_arith] = &circuit.arithmetic;
        let [q_range, q_logic, q_fixed_base, q_variable_base] =
            &circuit.widgets;

        for i in (0..self.out.len()).step_by(F::LANES) {
            let at = self.start + i;
            let a = f.load(&self.rows[0][at..], 1);
            let b = f.load(&self.rows[1][at..], 1);
            let c = f.load(&self.rows[2][at..], 1);
            let d = f.load(&self.rows[3][at..], 1);
            let z = f.load(&self.rows[4][at..], 1);
            let public_inputs = f.load(&self.rows[5][at..], 1);
            let next_a = f.load(&self.next_rows[0][at..], 1);
            let next_b = f.load(&self.next_rows[1][at..], 1);
            let next_d = f.load(&self.next_rows[2][at..], 1);
            let next_z = f.load(&self.next_rows[3][at..], 1);
            let q_l = f.load(&q_l[at..], 1);
            let q_r = f.load(&q_r[at..], 1);
            let q_c = f.load(&q_c[at..], 1);

            let ab = f.mul(&a, &b);
            let arithmetic_sum = f.add(
                &f.dot(
                    [&ab, &a, &b, &c, &d],
                    [
                        &f.load(&q_m[at..], 1),
                        &q_l,
                        &q_r,
                        &f.load(&q_o[at..], 1),
                        &f.load(&q_f[at..], 1),
                    ],
                ),
                &q_c,
            ); // 2.2

            // The sum of the constraints of each kind of gate, and its
            // selector.
            let mut widgets = [(zero, zero); 4];

            if let Some(q_range) = q_range {
                let quads = [
                    f.sub::<4>(&c, &f.times::<4>(&d)),
                    f.sub::<4>(&b, &f.times::<4>(&c)),
                    f.sub::<4>(&a, &f.times::<4>(&b)),
                    f.sub::<4>(&next_d, &f.times::<4>(&a)),
                ];
                let sum = f.dot(
                    [
                        &quartic(f, &quads[0], &two, &three),
                        &quartic(f, &quads[1], &two, &three),
                        &quartic(f, &quads[2], &two, &three),
                        &quartic(f, &quads[3], &two, &three),
                    ],
                    range.each_ref(),
                );
                widgets[0] = (sum, f.load(&q_range[at..], 1));
            }

            if let Some(q_logic) = q_logic {
                // The quads that this row appends to each accumulator, and the
                // product of those of the inputs in `c`.
                let x = f.sub::<4>(&next_a, &f.times::<4>(&a)); // 5
                let y = f.sub::<4>(&next_b, &f.times::<4>(&b)); // 5
                let out = f.sub::<4>(&next_d, &f.times::<4>(&d)); // 5
                let product = f.mul(&x, &y);

                // `out` is `x & y` or `x ^ y`, as `q_c` selects, if
                //   q_c * (9 * out - 3 * sum) + 3 * (sum + out)
                //     - 2 * c * (c * (4 * c - 18 * sum + 81)
                //       + 18 * (x^2 + y^2) - 81 * sum + 83)
                // is zero, where `c = x * y` and `sum = x + y`.
                let sum = f.reduce(&f.add(&x, &y));
                let out_quad = f.reduce(&out);
                let sum_18 = f.times::<18>(&sum);
                let inner = f.add(
                    &f.dot(
                        [&c, &sum, &product],
                        [
                            &f.sub::<18>(
                                &f.add(&f.times::<4>(&c), &n81),
                                &sum_18,
                            ), // 23
                            &f.sub::<1>(&sum_18, &n81), // 19
                            &minus_36,
                        ],
                    ),
                    &n83,
                ); // 3.3
                let sum_3 = f.times::<3>(&sum);
                let operation = f.add(
                    &f.dot(
                        [&q_c, &f.sub::<2>(&zero, &f.times::<2>(&c))],
                        [&f.sub::<3>(&f.times::<9>(&out_quad), &sum_3), &inner],
                    ),
                    &f.add(&sum_3, &f.times::<3>(&out_quad)),
                ); // 7.6
                let sum = f.dot(
                    [
                        &quartic(f, &x, &two, &three),
                        &quartic(f, &y, &two, &three),
                        &quartic(f, &out, &two, &three),
                        &f.sub::<2>(&c, &product),
                        &operation,
                    ],
                    logic.each_ref(),
                );
                widgets[1] = (sum, f.load(&q_logic[at..], 1));
            }

            if let Some(q_fixed_base) = q_fixed_base {
                // Add `bit` times the point (`q_l`, `q_r`), with the product
                // `q_c` of its coordinates, where `bit` is -1, 0 or 1.
                let bit = f.sub::<2>(&next_d, &f.times::<2>(&d)); // 3
                let bit_sq = f.mul(&bit, &bit);
                let x = f.mul(&bit, &q_l);
                let y = f.add(&f.mul(&bit_sq, &f.sub::<1>(&q_r, &one)), &one); // 2.1
                let xy = f.mul(&bit, &q_c);
                let product = f.mul(&f.mul(&c, &ab), &edwards_d);
                let minus_a = f.sub::<1>(&zero, &a);
                let minus_b = f.sub::<1>(&zero, &b);
                let sum = f.dot(
                    [
                        &f.mul(&bit, &f.sub::<1>(&bit_sq, &one)),
                        &f.sub::<1>(&xy, &c),
                        &f.dot(
                            [&next_a, &minus_a, &minus_b],
                            [&f.add(&one, &product), &y, &x],
                        ),
                        &f.dot(
                            [&next_b, &minus_b, &minus_a],
                            [&f.sub::<2>(&one, &product), &y, &x],
                        ),
                    ],
                    fixed_base.each_ref(),
                );
                widgets[2] = (sum, f.load(&q_fixed_base[at..], 1));
            }

            if let Some(q_variable_base) = q_variable_base {
                // Add the points (`a`, `b`) and (`c`, `d`), with the product
                // of `a` and `d` in the next `d`.
                let bc = f.mul(&b, &c);
                let product = f.mul(&f.mul(&next_d, &bc), &edwards_d);
                let minus_next_b = f.sub::<1>(&zero, &next_b);
                let sum = f.dot(
                    [
                        &f.sub::<1>(&f.mul(&a, &d), &next_d),
                        &f.sub::<2>(
                            &f.add(&next_d, &bc),
                            &f.mul(&next_a, &f.add(&one, &product)),
                        ), // 4.1
                        &f.dot(
                            [&b, &a, &minus_next_b],
                            [&d, &c, &f.sub::<2>(&one, &product)],
                        ),
                    ],
                    variable_base.each_ref(),
                );
                widgets[3] = (sum, f.load(&q_variable_base[at..], 1));
            }

            // The wires plus `gamma`, and `beta` times their positions.
            let a = f.add(&a, &gamma);
            let b = f.add(&b, &gamma);
            let c = f.add(&c, &gamma);
            let d = f.add(&d, &gamma);
            let x = f.mul(&beta, &f.load(&circuit.x[at..], 1));
            let identity = f.mul(
                &f.mul(
                    &f.add(&a, &x),                // 3.1
                    &f.add(&b, &f.times::<7>(&x)), // 9.2
                ),
                &f.mul(
                    &f.add(&c, &f.times::<13>(&x)), // 15.4
                    &f.add(&d, &f.times::<17>(&x)), // 19.5
                ), // 9.6
            );
            let sigma = [
                f.mul(&beta, &f.load(&circuit.sigma[0][at..], 1)),
                f.mul(&beta, &f.load(&circuit.sigma[1][at..], 1)),
                f.mul(&beta, &f.load(&circuit.sigma[2][at..], 1)),
                f.mul(&beta, &f.load(&circuit.sigma[3][at..], 1)),
            ];
            let copy = f.mul(
                &f.mul(&f.add(&a, &sigma[0]), &f.add(&b, &sigma[1])),
                &f.mul(&f.add(&c, &sigma[2]), &f.add(&d, &sigma[3])),
            );
            let first = f.mul(&alpha_sq, &f.load(&circuit.first[at..], 1));

            let sum = f.dot(
                [
                    &arithmetic_sum,
                    &widgets[0].0,
                    &widgets[1].0,
                    &widgets[2].0,
                    &widgets[3].0,
                    &identity,
                    &copy,
                    &f.sub::<1>(&z, &one),
                    &public_inputs,
                ],
                [
                    &f.load(&q_arith[at..], 1),
                    &widgets[0].1,
                    &widgets[1].1,
                    &widgets[2].1,
                    &widgets[3].1,
                    &f.mul(&alpha, &z),
                    &f.mul(&minus_alpha, &next_z),
                    &first,
                    &one,
                ],
            );
            f.store(&sum, &mut self.out[i..], 1);
        }
    }
}

/// Interpolates from the coefficients on each coset, `start` and following.
struct Combine<'a> {
    tables: &'a QuotientTables,
    start: usize,
    chunks: [&'a mut [FastFr]; 4],
}

impl Kernel for Combine<'_> {
    type Out = ();

    #[inline(always)]
    fn run<F: FrVector>(self, f: F) {
        let quarter_inv = f.splat(&self.tables.quarter_inv);
        let factors = splat_all(f, &self.tables.chunk_factors);
        let zero = f.splat(&FastFr::ZERO);
        for i in (0..self.chunks[0].len()).step_by(F::LANES) {
            let mut x = [zero; 4];
            for (j, coset) in self.tables.cosets.iter().enumerate() {
                let factor = f.load(&coset.unshift[self.start + i..], 1);
                x[j] = f.mul(&f.load(&self.chunks[j][i..], 1), &factor);
            }
            let chunks = f.butterfly(x.each_ref(), &quarter_inv);
            for j in 0..4 {
                let chunk = f.mul(&chunks[j], &factors[j]);
                f.store(&chunk, &mut self.chunks[j][i..], 1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use dusk_jubjub::{GENERATOR_EXTENDED, JubJubScalar};
    use ff::Field;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;
    use crate::compiler::Prover;
    use crate::error::Error;
    use crate::prelude::{
        Circuit, Compiler, Composer, Constraint, PublicParameters,
        TorsionFreeWitnessPoint,
    };
    use crate::proof_system::quotient_poly;

    /// `repeat` rounds with every kind of gate, or only arithmetic gates.
    struct Gadgets {
        repeat: usize,
        public_input: Option<BlsScalar>,
    }

    impl Circuit for Gadgets {
        fn circuit(&self, composer: &mut Composer) -> Result<(), Error> {
            let a = composer.append_witness(BlsScalar::from(2u64));
            let b = composer.append_witness(BlsScalar::from(3u64));
            if let Some(public_input) = self.public_input {
                composer.append_public(public_input);
            }
            composer.gate_mul(Constraint::new().mult(1).a(a).b(b));
            for _ in 0..self.repeat {
                let scalar = composer.append_witness(JubJubScalar::from(5u64));
                let point = composer.append_point(
                    GENERATOR_EXTENDED * JubJubScalar::from(5u64),
                )?;
                let point = TorsionFreeWitnessPoint::new_unchecked(point);
                composer.component_range_bits::<8>(a);
                composer.append_logic_xor::<8>(a, b);
                composer.append_logic_and::<8>(a, b);
                composer.component_add_point(point, point);
                composer.component_mul_generator(scalar, GENERATOR_EXTENDED)?;
            }
            Ok(())
        }
    }

    #[test]
    fn quotients_match_the_reference_on_every_engine() {
        let mut rng = StdRng::seed_from_u64(0x7777);
        let pp = PublicParameters::setup(1 << 11, &mut rng).unwrap();
        for (repeat, public_input) in [
            (0, None),
            (0, Some(BlsScalar::from(42u64))),
            (1, None),
            (1, Some(BlsScalar::from(99u64))),
        ] {
            let circuit = Gadgets {
                repeat,
                public_input,
            };
            let (prover, _) =
                Compiler::compile_with_circuit(&pp, b"quotient", &circuit)
                    .unwrap();
            let n = prover.size;
            let domain = EvaluationDomain::new(n).unwrap();

            let composer =
                Composer::prove(prover.constraints, &circuit).unwrap();
            let mut wires = [(); 4].map(|_| vec![BlsScalar::zero(); n]);
            for (i, gate) in composer.constraints.iter().enumerate() {
                let row = [gate.a, gate.b, gate.c, gate.d];
                for (wire, witness) in wires.iter_mut().zip(row) {
                    wire[i] = composer[witness];
                }
            }
            let public_inputs = Composer::dense_public_inputs(
                &composer.public_input_indexes(),
                &composer.public_inputs(),
                n,
            );

            let mut random = || BlsScalar::random(&mut rng);
            let (beta, gamma) = (random(), random());
            let permutation = &prover.prover_key.permutation;
            let sigma = [
                &permutation.s_sigma_1.0,
                &permutation.s_sigma_2.0,
                &permutation.s_sigma_3.0,
                &permutation.s_sigma_4.0,
            ]
            .map(|sigma| domain.fft(sigma));
            let z = composer.perm.compute_permutation_vec(
                &domain,
                wires.each_ref().map(|x| &x[..]),
                &beta,
                &gamma,
                sigma.each_ref().map(|x| &x[..]),
            );
            let challenges = [(); 5].map(|_| random());
            let [alpha, range, logic, fixed_base, variable_base] = challenges;

            let mut blind = |evaluations: &[BlsScalar], hiding_degree| {
                Prover::blind_poly(
                    &mut rng,
                    evaluations,
                    hiding_degree,
                    &domain,
                )
            };
            let a = blind(&wires[0], 2);
            let b = blind(&wires[1], 2);
            let c = blind(&wires[2], 1);
            let d = blind(&wires[3], 2);
            let z = blind(&z, 2);
            let public_inputs =
                Polynomial::from_coefficients_vec(domain.ifft(&public_inputs));

            let mut vanishing_inverses = [BlsScalar::zero(); 8];
            vanishing_inverses
                .copy_from_slice(&prover.prover_key.v_h_coset_8n().evals[..8]);
            batch_inversion(&mut vanishing_inverses);
            let reference = |a: &Polynomial| {
                quotient_poly::compute(
                    &EvaluationDomain::new(8 * n).unwrap(),
                    &prover.prover_key,
                    &z,
                    (a, &b, &c, &d),
                    &public_inputs,
                    &vanishing_inverses,
                    &(
                        alpha,
                        beta,
                        gamma,
                        range,
                        logic,
                        fixed_base,
                        variable_base,
                    ),
                )
            };
            let expected = reference(&a).unwrap();
            // The highest degree that blinding allows.
            assert_eq!(expected.len(), 4 * n + TAIL);

            for engine in Engine::all() {
                if n < engine.lanes() * engine.lanes() {
                    continue;
                }
                let tables =
                    QuotientTables::new(engine, &domain, &prover.prover_key);
                let ifft = Fft::new(
                    engine,
                    domain.log_size_of_group,
                    &domain.group_gen_inv,
                    &BlsScalar::one(),
                    &domain.size_inv,
                );
                let actual = tables.compute(
                    &ifft,
                    &Witness {
                        wires: [&a, &b, &c, &d],
                        z: &z,
                        public_inputs: &public_inputs,
                        alpha,
                        beta,
                        gamma,
                        range,
                        logic,
                        fixed_base,
                        variable_base,
                    },
                );
                assert!(actual[..3].iter().all(|chunk| chunk.len() == n));
                assert_eq!(actual.concat(), expected[..], "{engine:?} {n}");
            }

            let mut wrong = wires[0].clone();
            wrong[0] += BlsScalar::one();
            let wrong = Polynomial::from_coefficients_vec(domain.ifft(&wrong));
            assert_eq!(reference(&wrong), Err(Error::CircuitUnsatisfied));
        }
    }
}
