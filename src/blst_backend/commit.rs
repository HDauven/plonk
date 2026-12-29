// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! Commitments of one prover through precomputed [`MsmTable`]s.

use alloc::vec::Vec;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use blst::{blst_p1, blst_p1_affine, blst_p1_mult};
use dusk_bls12_381::{BlsScalar, G1Affine};
use rayon::prelude::*;

use super::fp_vector::{Engine, FpVector, Point, with_vector};
use super::g1_fft::fft;
use super::msm_table::{MsmTable, is_infinity};
use super::{
    SCALAR_NBITS, blst_p1s_to_g1_affines, fp_neg, g1_affines_to_blst,
    normalize_into, p1_add_affine, p1_double, scalar_to_blst_le_bytes,
};
use crate::fft::EvaluationDomain;
use crate::util::get_or_build;

/// Most blinding scalars of a wire.
const BLINDERS: usize = 3;

/// Proofs after which a prover builds the Lagrange table.
///
/// The table costs about as much time as it saves in 20 proofs of `2^16`
/// gates. Building it at this point bounds the total to about twice that of
/// the better choice, whether a prover makes one proof or thousands.
pub(super) const PROOFS_BEFORE_WIRE_TABLE: u32 = 16;

/// Tables over the powers `[τ^i]` of a commit key, built by the first
/// commitment, and over their Lagrange form, built once enough wires have been
/// committed to.
///
/// A table is `None` if its bases are degenerate, which does not happen for a
/// usable setup. The caller then commits without it.
#[derive(Default)]
pub(crate) struct CommitTables {
    powers: OnceLock<Option<MsmTable>>,
    wires: OnceLock<Option<MsmTable>>,
    wire_commitments: AtomicU32,
}

impl CommitTables {
    fn powers(&self, powers: &[G1Affine]) -> Option<&MsmTable> {
        get_or_build(&self.powers, || {
            let engine = Engine::available().last()?;
            let (window, copies) = shape(powers.len());
            MsmTable::new(engine, &g1_affines_to_blst(powers), window, copies)
        })
        .as_ref()
    }

    /// Commit to polynomials in coefficient form.
    pub(crate) fn commit<const K: usize>(
        &self,
        powers: &[G1Affine],
        polynomials: [&[BlsScalar]; K],
    ) -> Option<[G1Affine; K]> {
        let commitments = self.powers(powers)?.msm(polynomials);
        Some(blst_p1s_to_g1_affines(&commitments))
    }

    /// Commit to blinded wires `w(X) + b(X) * (X^n - 1)`, each given as its `n`
    /// evaluations followed by the coefficients of `b`.
    ///
    /// Witnesses have many small values, so the Lagrange form needs fewer
    /// additions than the coefficients. Returns `None` while its table does not
    /// pay off yet, see [`PROOFS_BEFORE_WIRE_TABLE`].
    pub(crate) fn commit_wires<const K: usize>(
        &self,
        powers: &[G1Affine],
        domain: &EvaluationDomain,
        wires: [&[BlsScalar]; K],
    ) -> Option<[G1Affine; K]> {
        if self.wires.get().is_none()
            && self.wire_commitments.fetch_add(1, Ordering::Relaxed)
                < PROOFS_BEFORE_WIRE_TABLE
        {
            return None;
        }
        let powers = self.powers(powers)?;
        let table = get_or_build(&self.wires, || {
            let engine = powers.engine;
            let bases =
                with_vector!(engine, f => wire_bases(f, powers, domain))?;
            let (window, copies) = shape(bases.len());
            Some(MsmTable::from_points(engine, &bases, window, copies))
        })
        .as_ref()?;

        let mut commitments = table.msm(wires);
        let n_inv = scalar_to_blst_le_bytes(&domain.size_inv);
        commitments.par_iter_mut().for_each(|commitment| {
            let scaled = *commitment;
            // SAFETY: valid point pointers and a 32-byte scalar.
            unsafe {
                blst_p1_mult(commitment, &scaled, n_inv.as_ptr(), SCALAR_NBITS);
            }
        });
        Some(blst_p1s_to_g1_affines(&commitments))
    }
}

/// Window width and copies for `n` bases. 13 bits balance the bucket folding of
/// small tables. 16 bits need the fewest additions, and all their windows share
/// one bucket set with 8 copies.
fn shape(n: usize) -> (usize, usize) {
    let window = if n < 1 << 15 { 13 } else { 16 };
    (window, 128usize.div_ceil(window))
}

/// `n` times the bases of blinded wires: `[L_i(τ)]` for each `i < n`, followed
/// by `[τ^(n + j)] - [τ^j]` for each `j < BLINDERS`.
///
/// Leaving the factor `n` in place saves a scalar multiplication per base.
fn wire_bases<F: FpVector>(
    f: F,
    powers: &MsmTable,
    domain: &EvaluationDomain,
) -> Option<Vec<Point>> {
    let n = domain.size();
    let powers = powers.bases().get(..n + BLINDERS)?;
    let mut bases = fft(f, &powers[..n], &domain.precompute_ifft_roots())?;

    let blinders: [blst_p1; BLINDERS] = core::array::from_fn(|j| {
        let mut low = powers[j].export::<F>();
        fp_neg(&mut low.y);
        let mut sum = blst_p1::default();
        p1_add_affine(&mut sum, &powers[n + j].export::<F>());
        p1_add_affine(&mut sum, &low);
        for _ in 0..domain.log_size_of_group {
            p1_double(&mut sum);
        }
        sum
    });
    let mut affine = [blst_p1_affine::default(); BLINDERS];
    normalize_into(&blinders, &mut affine);
    if affine.iter().any(is_infinity) {
        return None;
    }
    bases.extend(affine.iter().map(Point::import::<F>));
    Some(bases)
}
