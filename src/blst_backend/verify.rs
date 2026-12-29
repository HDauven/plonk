// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! The pairing check of proofs.

use blst::{
    blst_fp6, blst_fp12, blst_fp12_finalverify, blst_miller_loop_lines,
    blst_p1, blst_p1_affine, blst_p1_affine_is_inf, blst_p1_to_affine,
};
use dusk_bls12_381::{BlsScalar, G1Affine};

use super::msm_small::{CombTerms, msm};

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
