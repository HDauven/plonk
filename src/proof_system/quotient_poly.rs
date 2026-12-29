// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

use alloc::vec::Vec;

use dusk_bls12_381::BlsScalar;

use crate::error::Error;
use crate::fft::{EvaluationDomain, Polynomial};
use crate::proof_system::ProverKey;
use crate::proof_system::widget::ecc::curve_addition::proverkey::CurveAddChallenges;
use crate::proof_system::widget::ecc::scalar_mul::fixed_base::proverkey::FixedBaseChallenges;
use crate::proof_system::widget::logic::proverkey::LogicChallenges;
use crate::proof_system::widget::permutation::proverkey::PermutationChallenges;
use crate::proof_system::widget::range::proverkey::RangeChallenges;
use crate::util::batch_inversion_with_scratch;

const QUOTIENT_EVAL_CHUNK_SIZE: usize = 512;

/// Computes the Quotient [`Polynomial`] given the [`EvaluationDomain`], a
/// [`ProverKey`] and some other info.
pub(crate) fn compute(
    quotient_domain: &EvaluationDomain,
    prover_key: &ProverKey,
    z_poly: &Polynomial,
    (a_poly, b_poly, c_poly, d_poly): (
        &Polynomial,
        &Polynomial,
        &Polynomial,
        &Polynomial,
    ),
    public_inputs_poly: &Polynomial,
    vanishing_coset_inverses: &[BlsScalar; 8],
    (
        alpha,
        beta,
        gamma,
        range_challenge,
        logic_challenge,
        fixed_base_challenge,
        var_base_challenge,
    ): &(
        BlsScalar,
        BlsScalar,
        BlsScalar,
        BlsScalar,
        BlsScalar,
        BlsScalar,
        BlsScalar,
    ),
) -> Result<Polynomial, Error> {
    let fft_roots = quotient_domain.precompute_fft_roots();
    let evaluate = |polynomial: &Polynomial| {
        quotient_domain.coset_fft_with_roots(polynomial, &fft_roots)
    };
    let mut z_eval_8n = evaluate(z_poly);
    let mut a_eval_8n = evaluate(a_poly);
    let mut b_eval_8n = evaluate(b_poly);
    let c_eval_8n = evaluate(c_poly);
    let mut d_eval_8n = evaluate(d_poly);
    let public_eval_8n =
        (!public_inputs_poly.is_zero()).then(|| evaluate(public_inputs_poly));
    drop(fft_roots);

    for i in 0..8 {
        z_eval_8n.push(z_eval_8n[i]);
        a_eval_8n.push(a_eval_8n[i]);
        b_eval_8n.push(b_eval_8n[i]);
        // c_eval_8n push not required
        d_eval_8n.push(d_eval_8n[i]);
    }

    let range_challenges = RangeChallenges::new(range_challenge);
    let logic_challenges = LogicChallenges::new(logic_challenge);
    let fixed_challenges = FixedBaseChallenges::new(fixed_base_challenge);
    let var_challenges = CurveAddChallenges::new(var_base_challenge);
    let perm_challenges = PermutationChallenges::new(alpha, beta, gamma);

    // The quotient domain has size 8n, while L1 is defined over the n-sized
    // proving domain: L1(x) = (x^n - 1) / (n * (x - 1)).
    let proving_domain_size_inv =
        quotient_domain.size_inv * BlsScalar::from(8u64);
    let l1_alpha_sq_scale = proving_domain_size_inv * alpha.square();

    let linear_evals = &prover_key.permutation.linear_evaluations.evals;
    let v_h_evals = &prover_key.v_h_coset_8n().evals;
    let public_eval_slice = public_eval_8n.as_deref();

    let domain_size = quotient_domain.size();
    let mut quotient = vec![BlsScalar::zero(); domain_size];

    let process_chunk = |chunk_idx: usize,
                         out_chunk: &mut [BlsScalar],
                         denom: &mut Vec<BlsScalar>,
                         prod: &mut Vec<BlsScalar>| {
        let start = chunk_idx * QUOTIENT_EVAL_CHUNK_SIZE;
        let len = out_chunk.len();

        denom.clear();
        denom.extend(
            linear_evals[start..start + len]
                .iter()
                .map(|evaluation| *evaluation - BlsScalar::one()),
        );
        batch_inversion_with_scratch(denom, prod);

        for (offset, (slot, denom_inv)) in
            out_chunk.iter_mut().zip(denom.iter()).enumerate()
        {
            let i = start + offset;
            let a = &a_eval_8n[i];
            let b = &b_eval_8n[i];
            let c = &c_eval_8n[i];
            let d = &d_eval_8n[i];
            let a_w = &a_eval_8n[i + 8];
            let b_w = &b_eval_8n[i + 8];
            let d_w = &d_eval_8n[i + 8];

            let t_arith =
                prover_key.arithmetic.compute_quotient_i(i, a, b, c, d);
            let t_range = prover_key.range.compute_quotient_i_with_challenges(
                i,
                &range_challenges,
                a,
                b,
                c,
                d,
                d_w,
            );
            let t_logic = prover_key.logic.compute_quotient_i_with_challenges(
                i,
                &logic_challenges,
                a,
                a_w,
                b,
                b_w,
                c,
                d,
                d_w,
            );
            let t_fixed =
                prover_key.fixed_base.compute_quotient_i_with_challenges(
                    i,
                    &fixed_challenges,
                    a,
                    a_w,
                    b,
                    b_w,
                    c,
                    d,
                    d_w,
                );
            let t_var =
                prover_key.variable_base.compute_quotient_i_with_challenges(
                    i,
                    &var_challenges,
                    a,
                    a_w,
                    b,
                    b_w,
                    c,
                    d,
                    d_w,
                );

            let mut t_1 = t_arith + t_range + t_logic + t_fixed + t_var;
            if let Some(pi_evals) = public_eval_slice {
                t_1 += &pi_evals[i];
            }

            let l1_alpha_sq = *denom_inv * v_h_evals[i] * l1_alpha_sq_scale;
            let t_2 =
                prover_key.permutation.compute_quotient_i_with_challenges(
                    i,
                    a,
                    b,
                    c,
                    d,
                    &z_eval_8n[i],
                    &z_eval_8n[i + 8],
                    &l1_alpha_sq,
                    &perm_challenges,
                );

            *slot = (t_1 + t_2) * vanishing_coset_inverses[i & 7];
        }
    };

    let scratch_cap = domain_size.min(QUOTIENT_EVAL_CHUNK_SIZE);

    let mut denom = Vec::with_capacity(scratch_cap);
    let mut prod = Vec::with_capacity(scratch_cap);
    for (chunk_idx, out_chunk) in
        quotient.chunks_mut(QUOTIENT_EVAL_CHUNK_SIZE).enumerate()
    {
        process_chunk(chunk_idx, out_chunk, &mut denom, &mut prod);
    }

    drop((
        z_eval_8n,
        a_eval_8n,
        b_eval_8n,
        c_eval_8n,
        d_eval_8n,
        public_eval_8n,
    ));

    quotient_domain.coset_ifft_in_place(&mut quotient);
    let quotient_poly = Polynomial::from_coefficients_vec(quotient);

    // A satisfied assignment yields a numerator divisible by the vanishing
    // polynomial of the domain, and the quotient's degree is bounded by the
    // numerator's: the permutation product z(x) (degree n + 2, with hiding
    // degree 2) times the four wire factors (degree n + 2 for a, b and d,
    // and n + 1 for c) has degree 5n + 9, and every gate identity stays below
    // that. Dividing by the vanishing polynomial leaves at most 4n + 9.
    //
    // An unsatisfied assignment leaves a nonzero remainder r(x) with
    // deg r < n. On the 8n-sized coset the pointwise division then computes
    // q(x) + r(x)/z_H(x), and 1/z_H interpolates over that coset to
    // c_0 + c_1·x^n + ... + c_7·x^7n with c_7 nonzero (z_H only takes 8
    // distinct values there), pushing the interpolated result to a degree of
    // at least 7n. The check is anchored on that detection floor rather than
    // the honest ceiling, so it stays correct should blinding or a new gate
    // ever push the honest quotient past 4n + 9 — strictly below 7n.
    // Unsatisfied assignments are caught even when the commit key is roomy
    // enough (small circuits, deserialized oversized keys) that the split
    // quotient chunks would have committed fine and only failed at
    // verification.
    //
    // `from_coefficients_vec` trims trailing zero coefficients, so the
    // coefficient vector is either empty or ends on a non-zero coefficient
    // and `len() == degree + 1`. Comparing lengths therefore reads the
    // degree in constant time instead of rescanning the coefficients, and
    // `degree() >= 7n` becomes `len() > 7n` (the empty polynomial passes
    // either way).
    if quotient_poly.len() > 7 * (quotient_domain.size() / 8) {
        return Err(Error::CircuitUnsatisfied);
    }

    Ok(quotient_poly)
}

/// Evaluates the quotient polynomial on the 8n coset without checking degree.
#[cfg(all(test, feature = "gpu-cuda"))]
pub(crate) fn compute_evaluations(
    quotient_domain: &EvaluationDomain,
    prover_key: &ProverKey,
    z_poly: &Polynomial,
    (a_poly, b_poly, c_poly, d_poly): (
        &Polynomial,
        &Polynomial,
        &Polynomial,
        &Polynomial,
    ),
    public_inputs_poly: &Polynomial,
    vanishing_coset_inverses: &[BlsScalar; 8],
    (
        alpha,
        beta,
        gamma,
        range_challenge,
        logic_challenge,
        fixed_base_challenge,
        var_base_challenge,
    ): &(
        BlsScalar,
        BlsScalar,
        BlsScalar,
        BlsScalar,
        BlsScalar,
        BlsScalar,
        BlsScalar,
    ),
) -> Vec<BlsScalar> {
    let fft_roots = quotient_domain.precompute_fft_roots();
    let evaluate = |polynomial: &Polynomial| {
        quotient_domain.coset_fft_with_roots(polynomial, &fft_roots)
    };
    let mut z_eval_8n = evaluate(z_poly);
    let mut a_eval_8n = evaluate(a_poly);
    let mut b_eval_8n = evaluate(b_poly);
    let c_eval_8n = evaluate(c_poly);
    let mut d_eval_8n = evaluate(d_poly);
    let public_eval_8n =
        (!public_inputs_poly.is_zero()).then(|| evaluate(public_inputs_poly));
    drop(fft_roots);

    for i in 0..8 {
        z_eval_8n.push(z_eval_8n[i]);
        a_eval_8n.push(a_eval_8n[i]);
        b_eval_8n.push(b_eval_8n[i]);
        d_eval_8n.push(d_eval_8n[i]);
    }

    let range_challenges = RangeChallenges::new(range_challenge);
    let logic_challenges = LogicChallenges::new(logic_challenge);
    let fixed_challenges = FixedBaseChallenges::new(fixed_base_challenge);
    let var_challenges = CurveAddChallenges::new(var_base_challenge);
    let perm_challenges = PermutationChallenges::new(alpha, beta, gamma);

    let proving_domain_size_inv =
        quotient_domain.size_inv * BlsScalar::from(8u64);
    let l1_alpha_sq_scale = proving_domain_size_inv * alpha.square();

    let linear_evals = &prover_key.permutation.linear_evaluations.evals;
    let v_h_evals = &prover_key.v_h_coset_8n().evals;
    let public_eval_slice = public_eval_8n.as_deref();

    let domain_size = quotient_domain.size();
    let mut quotient = vec![BlsScalar::zero(); domain_size];
    let scratch_cap = domain_size.min(QUOTIENT_EVAL_CHUNK_SIZE);
    let mut denom = Vec::with_capacity(scratch_cap);
    let mut prod = Vec::with_capacity(scratch_cap);

    for (chunk_idx, out_chunk) in
        quotient.chunks_mut(QUOTIENT_EVAL_CHUNK_SIZE).enumerate()
    {
        let start = chunk_idx * QUOTIENT_EVAL_CHUNK_SIZE;
        let len = out_chunk.len();
        denom.clear();
        for &eval in &linear_evals[start..start + len] {
            denom.push(eval - BlsScalar::one());
        }
        batch_inversion_with_scratch(&mut denom, &mut prod);

        for (offset, (slot, denom_inv)) in
            out_chunk.iter_mut().zip(denom.iter()).enumerate()
        {
            let i = start + offset;
            let a = &a_eval_8n[i];
            let a_w = &a_eval_8n[i + 8];
            let b = &b_eval_8n[i];
            let b_w = &b_eval_8n[i + 8];
            let c = &c_eval_8n[i];
            let d = &d_eval_8n[i];
            let d_w = &d_eval_8n[i + 8];

            let t_arith =
                prover_key.arithmetic.compute_quotient_i(i, a, b, c, d);
            let t_range = prover_key.range.compute_quotient_i_with_challenges(
                i,
                &range_challenges,
                a,
                b,
                c,
                d,
                d_w,
            );
            let t_logic = prover_key.logic.compute_quotient_i_with_challenges(
                i,
                &logic_challenges,
                a,
                a_w,
                b,
                b_w,
                c,
                d,
                d_w,
            );
            let t_fixed =
                prover_key.fixed_base.compute_quotient_i_with_challenges(
                    i,
                    &fixed_challenges,
                    a,
                    a_w,
                    b,
                    b_w,
                    c,
                    d,
                    d_w,
                );
            let t_var =
                prover_key.variable_base.compute_quotient_i_with_challenges(
                    i,
                    &var_challenges,
                    a,
                    a_w,
                    b,
                    b_w,
                    c,
                    d,
                    d_w,
                );

            let mut t_1 = t_arith + t_range + t_logic + t_fixed + t_var;
            if let Some(pi_evals) = public_eval_slice {
                t_1 += &pi_evals[i];
            }

            let l1_alpha_sq = *denom_inv * v_h_evals[i] * l1_alpha_sq_scale;
            let t_2 =
                prover_key.permutation.compute_quotient_i_with_challenges(
                    i,
                    a,
                    b,
                    c,
                    d,
                    &z_eval_8n[i],
                    &z_eval_8n[i + 8],
                    &l1_alpha_sq,
                    &perm_challenges,
                );

            *slot = (t_1 + t_2) * vanishing_coset_inverses[i & 7];
        }
    }

    quotient
}
