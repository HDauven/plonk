// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! The pairing check of proofs.

#[cfg(feature = "gpu-cuda")]
use blst::blst_p1_add_or_double;
use blst::{
    blst_fp6, blst_fp12, blst_fp12_finalverify, blst_miller_loop_lines,
    blst_p1, blst_p1_affine, blst_p1_affine_is_inf, blst_p1_to_affine,
};
use dusk_bls12_381::{BlsScalar, G1Affine};

#[cfg(feature = "gpu-cuda")]
use super::msm_small::Comb;
use super::msm_small::{CombTerms, msm};
#[cfg(feature = "gpu-cuda")]
use crate::compiler::BatchScalars;
#[cfg(feature = "gpu-cuda")]
use crate::error::Error;

/// Checks the pairing equation of one or more proofs, given their points and
/// the scalars of these in both of its G1 sums. The left sum only covers the
/// first points, and `fixed` belongs to the right one.
pub(crate) fn verify_blst(
    points: &[G1Affine],
    left: &[BlsScalar],
    right: &[BlsScalar],
    fixed: Option<CombTerms<'_>>,
    lines_x_h: &[blst_fp6; 68],
    lines_h: &[blst_fp6; 68],
) -> bool {
    #[cfg(feature = "gpu-cuda")]
    if points.len() >= crate::gpu_cuda::GPU_VERIFY_MSM_MIN_LEN
        && let Some((sums, static_sum)) =
            crate::gpu_cuda::msms_on_gpu(points, [left, right], || {
                fixed.map(|terms| msm(&[], &[], Some(terms)))
            })
    {
        return sums_are_paired(sums, static_sum, lines_x_h, lines_h);
    }

    let left = || {
        let sum = msm(&points[..left.len()], left, None);
        miller_loop(&sum, lines_x_h)
    };
    let right = || miller_loop(&msm(points, right, fixed), lines_h);
    let (left, right) = if rayon::current_num_threads() > 1 {
        rayon::join(left, right)
    } else {
        (left(), right())
    };
    pairings_are_equal(left, right)
}

/// Decodes the points of a batch on the GPU and checks its pairing equation as
/// [`verify_blst`]. `encode` writes the encoded points, and `scalars` runs
/// while the GPU decodes them.
///
/// Returns `None` if the GPU cannot do it.
#[cfg(feature = "gpu-cuda")]
pub(crate) fn verify_encoded_batch_on_gpu(
    count: usize,
    encode: impl FnOnce(&mut [[u8; 48]]),
    scalars: impl FnOnce() -> Result<BatchScalars, Error>,
    static_table: &Comb,
    lines_x_h: &[blst_fp6; 68],
    lines_h: &[blst_fp6; 68],
) -> Option<Result<(), Error>> {
    let sums = crate::gpu_cuda::decode_and_msms_on_gpu(
        count,
        encode,
        || {
            scalars().map(|scalars| {
                ([scalars.left, scalars.right], scalars.static_scalars)
            })
        },
        |scalars| msm(&[], &[], Some((static_table, &scalars))),
    )?;
    Some(sums.and_then(|(sums, static_sum)| {
        sums_are_paired(sums, Some(static_sum), lines_x_h, lines_h)
            .then_some(())
            .ok_or(Error::ProofVerificationError)
    }))
}

/// Checks the pairing equation of two sums.
#[cfg(feature = "gpu-cuda")]
fn sums_are_paired(
    [left, right]: [blst_p1; 2],
    static_sum: Option<blst_p1>,
    lines_x_h: &[blst_fp6; 68],
    lines_h: &[blst_fp6; 68],
) -> bool {
    let (left, right) = rayon::join(
        || miller_loop(&left, lines_x_h),
        || right_miller_loop(right, static_sum, lines_h),
    );
    pairings_are_equal(left, right)
}

#[cfg(feature = "gpu-cuda")]
fn right_miller_loop(
    mut right: blst_p1,
    static_sum: Option<blst_p1>,
    lines_h: &[blst_fp6; 68],
) -> Option<blst_fp12> {
    if let Some(static_sum) = static_sum {
        let sum = &raw mut right;
        // SAFETY: valid Jacobian points, and `blst` allows the output to alias
        // an input.
        unsafe { blst_p1_add_or_double(sum, sum, &static_sum) };
    }
    miller_loop(&right, lines_h)
}

/// Returns the Miller loop of a point with precomputed lines, or `None` for the
/// identity, whose pairing is 1.
fn miller_loop(point: &blst_p1, lines: &[blst_fp6; 68]) -> Option<blst_fp12> {
    let mut affine = blst_p1_affine::default();
    let mut result = blst_fp12::default();
    // SAFETY: valid pointers, a table of 68 lines, and a finite point.
    unsafe {
        blst_p1_to_affine(&mut affine, point);
        if blst_p1_affine_is_inf(&affine) {
            return None;
        }
        blst_miller_loop_lines(&mut result, lines.as_ptr(), &affine);
    }
    Some(result)
}

/// Returns `true` if the pairings with these Miller loops are equal.
fn pairings_are_equal(
    left: Option<blst_fp12>,
    right: Option<blst_fp12>,
) -> bool {
    match (left, right) {
        // SAFETY: valid Miller loop outputs.
        (Some(left), Some(right)) => unsafe {
            blst_fp12_finalverify(&left, &right)
        },
        (None, None) => true,
        // The pairing of a finite point with these lines is not 1.
        _ => false,
    }
}
