// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! Precomputed 8-coset tables and challenge layout uploaded once per `Prover`
//! into GPU VRAM.

use alloc::vec::Vec;

use dusk_bls12_381::{BlsScalar, GENERATOR};
use dusk_jubjub::EDWARDS_D;
use rayon::prelude::*;

use super::NttTableSource;
use crate::composer::permutation::constants::{K1, K2, K3};
use crate::fast_fr::FastFr;
use crate::fft::EvaluationDomain;
use crate::proof_system::ProverKey;
use crate::util::batch_inversion;

/// Quotient separation challenges `(alpha, beta, gamma, range, logic,
/// fixed_base, variable_base)`.
pub(crate) type QuotientChallenges = (
    BlsScalar,
    BlsScalar,
    BlsScalar,
    BlsScalar,
    BlsScalar,
    BlsScalar,
    BlsScalar,
);

struct CosetData {
    c_k_pow_n: FastFr,
    coset_powers: Vec<FastFr>,
    inv_twiddle: Vec<FastFr>,
    vanishing_inv: FastFr,
    q_m: Vec<FastFr>,
    q_l: Vec<FastFr>,
    q_r: Vec<FastFr>,
    q_o: Vec<FastFr>,
    q_f: Vec<FastFr>,
    q_c: Vec<FastFr>,
    q_arith: Vec<FastFr>,
    q_range: Option<Vec<FastFr>>,
    q_logic: Option<Vec<FastFr>>,
    q_fixed: Option<Vec<FastFr>>,
    q_var: Option<Vec<FastFr>>,
    s_sigma_1: Vec<FastFr>,
    s_sigma_2: Vec<FastFr>,
    s_sigma_3: Vec<FastFr>,
    s_sigma_4: Vec<FastFr>,
    linear_evals: Vec<FastFr>,
    l1_evals: Vec<FastFr>,
}

/// Host-side 8-coset tables built transiently for one-time GPU circuit upload.
pub(crate) struct GpuNttTables {
    domain_fft_roots: Vec<FastFr>,
    domain_ifft_roots: Vec<FastFr>,
    domain_size_inv: FastFr,
    cosets: [CosetData; 8],
    omega_8_inv_1: FastFr,
    omega_8_inv_2: FastFr,
    omega_8_inv_3: FastFr,
    gen_inv_t_scaled: Vec<FastFr>,
    gen_inv_sn: [FastFr; 8],
}

#[inline]
fn deinterleave_fast(evals: &[BlsScalar], k: usize, n: usize) -> Vec<FastFr> {
    let mut out = Vec::with_capacity(n);
    for j in 0..n {
        out.push(FastFr::from_bls(&evals[8 * j + k]));
    }
    out
}

#[inline]
fn deinterleave_opt_fast(
    evals: &[BlsScalar],
    k: usize,
    n: usize,
) -> Option<Vec<FastFr>> {
    let mut any_nonzero = false;
    let mut out = Vec::with_capacity(n);
    for j in 0..n {
        let v = FastFr::from_bls(&evals[8 * j + k]);
        if !v.is_zero() {
            any_nonzero = true;
        }
        out.push(v);
    }
    any_nonzero.then_some(out)
}

impl GpuNttTables {
    pub(crate) fn new(
        domain: &EvaluationDomain,
        prover_key: &ProverKey,
    ) -> Self {
        let n = domain.size();
        let quotient_domain = EvaluationDomain::new(8 * n)
            .expect("8n quotient domain is valid for any compiled Prover");
        let v_h_8n = &prover_key.v_h_coset_8n().evals;
        let mut vanishing_coset_inverses: [BlsScalar; 8] =
            v_h_8n[..8].try_into().expect("8n vanishing evaluations");
        batch_inversion(&mut vanishing_coset_inverses);

        let domain_fft_roots =
            FastFr::slice_from_bls(&domain.precompute_fft_roots()).to_vec();
        let domain_ifft_roots =
            FastFr::slice_from_bls(&domain.precompute_ifft_roots()).to_vec();
        let domain_size_inv = FastFr::from_bls(&domain.size_inv);

        let omega_8n = quotient_domain.group_gen;
        let omega_8n_inv = quotient_domain.group_gen_inv;
        let gen_inv = quotient_domain.generator_inv;
        let eight_inv = BlsScalar::from(8u64).invert().unwrap();

        let omega_8_inv = omega_8n_inv.pow_vartime(&[n as u64, 0, 0, 0]);
        let omega_8_inv_1 = FastFr::from_bls(&omega_8_inv);
        let omega_8_inv_2 = FastFr::from_bls(&omega_8_inv.square());
        let omega_8_inv_3 =
            FastFr::from_bls(&(omega_8_inv.square() * omega_8_inv));

        let mut gen_inv_t_scaled = Vec::with_capacity(n);
        let mut acc = eight_inv;
        for _ in 0..n {
            gen_inv_t_scaled.push(FastFr::from_bls(&acc));
            acc *= gen_inv;
        }

        let gen_inv_n = gen_inv.pow_vartime(&[n as u64, 0, 0, 0]);
        let mut gen_inv_sn = [FastFr::ONE; 8];
        let mut sn_acc = BlsScalar::one();
        for slot in &mut gen_inv_sn {
            *slot = FastFr::from_bls(&sn_acc);
            sn_acc *= gen_inv_n;
        }

        let linear_8n = &prover_key.permutation.linear_evaluations.evals;
        let n_inv = domain.size_inv;

        let coset_vec: Vec<CosetData> = (0..8usize)
            .into_par_iter()
            .map(|k| {
                let omega_k = omega_8n.pow_vartime(&[k as u64, 0, 0, 0]);
                let c_k = GENERATOR * omega_k;
                let c_k_pow_n =
                    FastFr::from_bls(&c_k.pow_vartime(&[n as u64, 0, 0, 0]));

                let mut coset_powers = Vec::with_capacity(n);
                let mut cp = BlsScalar::one();
                for _ in 0..n {
                    coset_powers.push(FastFr::from_bls(&cp));
                    cp *= c_k;
                }

                let omega_inv_k =
                    omega_8n_inv.pow_vartime(&[k as u64, 0, 0, 0]);
                let mut inv_twiddle = Vec::with_capacity(n);
                let mut tw = BlsScalar::one();
                for _ in 0..n {
                    inv_twiddle.push(FastFr::from_bls(&tw));
                    tw *= omega_inv_k;
                }

                let mut denoms = Vec::with_capacity(n);
                for j in 0..n {
                    denoms.push(linear_8n[8 * j + k] - BlsScalar::one());
                }
                batch_inversion(&mut denoms);
                let mut l1_evals = Vec::with_capacity(n);
                for j in 0..n {
                    let l1 = denoms[j] * v_h_8n[8 * j + k] * n_inv;
                    l1_evals.push(FastFr::from_bls(&l1));
                }

                CosetData {
                    c_k_pow_n,
                    coset_powers,
                    inv_twiddle,
                    vanishing_inv: FastFr::from_bls(
                        &vanishing_coset_inverses[k],
                    ),
                    q_m: deinterleave_fast(
                        &prover_key.arithmetic.q_m.1.evals,
                        k,
                        n,
                    ),
                    q_l: deinterleave_fast(
                        &prover_key.arithmetic.q_l.1.evals,
                        k,
                        n,
                    ),
                    q_r: deinterleave_fast(
                        &prover_key.arithmetic.q_r.1.evals,
                        k,
                        n,
                    ),
                    q_o: deinterleave_fast(
                        &prover_key.arithmetic.q_o.1.evals,
                        k,
                        n,
                    ),
                    q_f: deinterleave_fast(
                        &prover_key.arithmetic.q_f.1.evals,
                        k,
                        n,
                    ),
                    q_c: deinterleave_fast(
                        &prover_key.arithmetic.q_c.1.evals,
                        k,
                        n,
                    ),
                    q_arith: deinterleave_fast(
                        &prover_key.arithmetic.q_arith.1.evals,
                        k,
                        n,
                    ),
                    q_range: deinterleave_opt_fast(
                        &prover_key.range.q_range.1.evals,
                        k,
                        n,
                    ),
                    q_logic: deinterleave_opt_fast(
                        &prover_key.logic.q_logic.1.evals,
                        k,
                        n,
                    ),
                    q_fixed: deinterleave_opt_fast(
                        &prover_key.fixed_base.q_fixed_group_add.1.evals,
                        k,
                        n,
                    ),
                    q_var: deinterleave_opt_fast(
                        &prover_key.variable_base.q_variable_group_add.1.evals,
                        k,
                        n,
                    ),
                    s_sigma_1: deinterleave_fast(
                        &prover_key.permutation.s_sigma_1.1.evals,
                        k,
                        n,
                    ),
                    s_sigma_2: deinterleave_fast(
                        &prover_key.permutation.s_sigma_2.1.evals,
                        k,
                        n,
                    ),
                    s_sigma_3: deinterleave_fast(
                        &prover_key.permutation.s_sigma_3.1.evals,
                        k,
                        n,
                    ),
                    s_sigma_4: deinterleave_fast(
                        &prover_key.permutation.s_sigma_4.1.evals,
                        k,
                        n,
                    ),
                    linear_evals: deinterleave_fast(linear_8n, k, n),
                    l1_evals,
                }
            })
            .collect();

        let cosets: [CosetData; 8] = coset_vec
            .try_into()
            .unwrap_or_else(|_| unreachable!("8 cosets"));

        Self {
            domain_fft_roots,
            domain_ifft_roots,
            domain_size_inv,
            cosets,
            omega_8_inv_1,
            omega_8_inv_2,
            omega_8_inv_3,
            gen_inv_t_scaled,
            gen_inv_sn,
        }
    }

    pub(crate) fn as_source(&self) -> NttTableSource<'_> {
        let c = &self.cosets;
        let table = |f: fn(&CosetData) -> &Vec<FastFr>| {
            core::array::from_fn(|k| Some(f(&c[k]).as_slice()))
        };
        let sparse_table = |f: fn(&CosetData) -> &Option<Vec<FastFr>>| {
            core::array::from_fn(|k| f(&c[k]).as_deref())
        };
        let sn = &self.gen_inv_sn;
        NttTableSource {
            fft_roots: &self.domain_fft_roots,
            ifft_roots: &self.domain_ifft_roots,
            size_inv: self.domain_size_inv,
            coset_powers: c.each_ref().map(|c| &c.coset_powers[..]),
            coset_pow_n: c.each_ref().map(|c| c.c_k_pow_n),
            vanishing_inv: c.each_ref().map(|c| c.vanishing_inv),
            inv_twiddles: core::array::from_fn(|i| &c[i + 1].inv_twiddle[..]),
            gen_inv_t: &self.gen_inv_t_scaled,
            combine_consts: [
                self.omega_8_inv_1,
                self.omega_8_inv_2,
                self.omega_8_inv_3,
                sn[0],
                sn[1],
                sn[2],
                sn[3],
                sn[4],
                sn[5],
                sn[6],
            ],
            selectors: [
                table(|c| &c.q_m),
                table(|c| &c.q_l),
                table(|c| &c.q_r),
                table(|c| &c.q_o),
                table(|c| &c.q_f),
                table(|c| &c.q_c),
                table(|c| &c.q_arith),
                sparse_table(|c| &c.q_range),
                sparse_table(|c| &c.q_logic),
                sparse_table(|c| &c.q_fixed),
                sparse_table(|c| &c.q_var),
                table(|c| &c.s_sigma_1),
                table(|c| &c.s_sigma_2),
                table(|c| &c.s_sigma_3),
                table(|c| &c.s_sigma_4),
                table(|c| &c.linear_evals),
                table(|c| &c.l1_evals),
            ],
        }
    }
}

/// Converts quotient challenges into the 36-element array expected by the GPU
/// quotient kernel.
pub(crate) fn gpu_challenges(
    (alpha, beta, gamma, range_c, logic_c, fixed_c, var_c): &QuotientChallenges,
) -> [FastFr; 36] {
    let rk1 = range_c.square();
    let rk2 = rk1.square();
    let rk3 = rk2 * rk1;

    let lk1 = logic_c.square();
    let lk2 = lk1.square();
    let lk3 = lk2 * lk1;
    let lk4 = lk3 * lk1;

    let fk1 = fixed_c.square();
    let fk2 = fk1.square();
    let fk3 = fk2 * fk1;

    let vk1 = var_c.square();
    let vk2 = vk1.square();

    let (has_inv_beta, inv_beta, gamma_over_beta, beta4_alpha) =
        match beta.invert() {
            Some(ib) => {
                let b4 = beta.square().square();
                (
                    true,
                    FastFr::from_bls(&ib),
                    FastFr::from_bls(&(gamma * ib)),
                    FastFr::from_bls(&(b4 * alpha)),
                )
            }
            None => (false, FastFr::ZERO, FastFr::ZERO, FastFr::ZERO),
        };

    [
        FastFr::from_bls(alpha),
        FastFr::from_bls(&alpha.square()),
        FastFr::from_bls(beta),
        FastFr::from_bls(&(beta * K1)),
        FastFr::from_bls(&(beta * K2)),
        FastFr::from_bls(&(beta * K3)),
        FastFr::from_bls(gamma),
        inv_beta,
        gamma_over_beta,
        beta4_alpha,
        FastFr::from_bls(&K1),
        FastFr::from_bls(&K2),
        FastFr::from_bls(&K3),
        FastFr::ONE,
        FastFr::from_bls(&BlsScalar::from(2u64)),
        FastFr::from_bls(&BlsScalar::from(3u64)),
        FastFr::from_bls(range_c),
        FastFr::from_bls(&rk1),
        FastFr::from_bls(&rk2),
        FastFr::from_bls(&rk3),
        FastFr::from_bls(logic_c),
        FastFr::from_bls(&lk1),
        FastFr::from_bls(&lk2),
        FastFr::from_bls(&lk3),
        FastFr::from_bls(&lk4),
        FastFr::from_bls(&BlsScalar::from(81u64)),
        FastFr::from_bls(&BlsScalar::from(83u64)),
        FastFr::from_bls(fixed_c),
        FastFr::from_bls(&fk1),
        FastFr::from_bls(&fk2),
        FastFr::from_bls(&fk3),
        FastFr::from_bls(&EDWARDS_D),
        FastFr::from_bls(var_c),
        FastFr::from_bls(&vk1),
        FastFr::from_bls(&vk2),
        FastFr([u64::from(has_inv_beta), 0, 0, 0]),
    ]
}
