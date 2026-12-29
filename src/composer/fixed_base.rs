// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! Fixed-base scalar multiplication: the signed-digit widget behind
//! `component_mul_generator`, its width bounds, and the canonicality check on
//! the input scalar.

use dusk_bls12_381::BlsScalar;
use dusk_jubjub::{JubJubAffine, JubJubExtended, JubJubScalar};
use subtle::{Choice, ConditionallyNegatable, ConditionallySelectable};

use super::jubjub::FixedBase;
use super::{
    Composer, Constraint, TorsionFreeWitnessPoint, Witness, WitnessPoint,
    jubjub,
};
use crate::error::Error;

/// Bit width of a canonical Jubjub scalar.
pub(super) const JUBJUB_SCALAR_BITS: usize = 252;

/// Number of signed-digit rows emitted by the fixed-base scalar-multiplication
/// widget.
pub(super) const FIXED_BASE_SIGNED_DIGIT_ROUNDS: usize = 256;

/// A width-2 NAF of a 252-bit scalar may carry into bit 252, so 253 signed
/// digits are required. The remaining three most-significant rows must encode
/// zero.
pub(super) const FIXED_BASE_LEADING_ZERO_ROUNDS: usize =
    FIXED_BASE_SIGNED_DIGIT_ROUNDS - (JUBJUB_SCALAR_BITS + 1);

/// Widest effective signed-digit width at which the fixed-base accumulator
/// endpoint cannot encode a modulus wrap: `2^254 - 1 < q - (r - 1)`, verified
/// against the actual moduli by the width-bound test in
/// `tests::soundness::fixed_base`. Specific to the `(q, r)` pair — unrelated to
/// the 254-bit caps of the logic and truncation gadgets, which derive from
/// `q < 2^255` alone.
pub(super) const FIXED_BASE_MAX_SOUND_WIDTH: usize = 254;

// The leading rounds forced to zero cap the effective signed-digit width of
// `component_mul_generator`. At the width above or below, the accumulator
// endpoint cannot reach the claimed Jubjub scalar plus or minus the BLS
// scalar modulus, so the closing check is an integer equality rather than an
// equality modulo the BLS scalar field, ruling out modulus-wrap forgeries.
// One bit more and the forgery would compile clean, so an incompatible width
// change must fail the build.
const _: () = assert!(
    FIXED_BASE_SIGNED_DIGIT_ROUNDS - FIXED_BASE_LEADING_ZERO_ROUNDS
        <= FIXED_BASE_MAX_SOUND_WIDTH,
    "the fixed-base signed-digit width must stay too narrow to encode a modulus wrap"
);

// The zero-pin on `leading_accumulator` forces the top digits to zero as
// integers only while the leading block itself cannot wrap: `2^L - 1 < q`.
// `L <= FIXED_BASE_MAX_SOUND_WIDTH` suffices, since the width-bound test
// proves `2^254 - 1 < q - (r - 1) < q`. The cap is sufficient, not tight —
// the leading count sits far below it.
const _: () = assert!(
    FIXED_BASE_LEADING_ZERO_ROUNDS <= FIXED_BASE_MAX_SOUND_WIDTH,
    "the fixed-base leading-zero block must stay too narrow to wrap the BLS modulus"
);

/// Fixed-base scalar-multiplication gadgets
impl Composer {
    /// Evaluate `jubjub · generator` as a [`TorsionFreeWitnessPoint`].
    ///
    /// `generator` is appended to the circuit description as a constant. It
    /// is validated to be an on-curve point of exact prime order, so every
    /// multiple of it lies in the prime-order subgroup and the result carries
    /// the [`TorsionFreeWitnessPoint`] membership by construction; see that
    /// type for the boundary rule.
    ///
    /// The circuit constrains `jubjub` to the canonical Jubjub scalar interval
    /// `[0, r)`, where `r` is the prime-order subgroup modulus. It also bounds
    /// the signed-digit recurrence to 253 effective digits. Together these
    /// constraints make the closing equality an integer equality rather than
    /// merely an equality modulo the BLS scalar-field modulus `q`: the signed
    /// integer has absolute value below `2^253`, the input is below `2^252`,
    /// and therefore their difference has absolute value below `2^254 < q`.
    ///
    /// Without both bounds, a malicious prover could encode `q` in the 256
    /// signed digits. The scalar accumulator would then close at public zero
    /// in the BLS field while the point accumulator closes at the generally
    /// nonidentity point `[q]generator`.
    ///
    /// The three leading zero rows are retained because the fixed-base widget
    /// uses shifted wires between consecutive rows. This preserves its
    /// 256-row shifted-wire structure while constraining it to the 253 digits
    /// needed by a width-2 NAF of any canonical Jubjub scalar, including the
    /// carry for `r - 1`.
    ///
    /// # Circuit compatibility
    ///
    /// The added constraints change the circuit shape. Circuit-specific
    /// proving and verifier keys, and cached compressed circuit descriptions,
    /// must be regenerated. They add 70 gates per call, so the universal SRS
    /// does not need regeneration but the supplied parameters must have
    /// capacity for the larger circuit.
    ///
    /// # Errors
    ///
    /// Returns [`Error::JubJubGeneratorNotPrimeOrder`] if `generator` is not
    /// an on-curve point of exact prime order. In particular, the identity,
    /// small-order points, and points with a nontrivial torsion component are
    /// rejected.
    ///
    /// Returns [`Error::JubJubScalarMalformed`] during honest witness
    /// generation if `jubjub` is not a canonical Jubjub scalar. Soundness does
    /// not rely on that host-side check: the same canonicality and signed-digit
    /// bounds are enforced by circuit constraints.
    pub fn component_mul_generator<P: Into<JubJubExtended>>(
        &mut self,
        jubjub: Witness,
        generator: P,
    ) -> Result<TorsionFreeWitnessPoint, Error> {
        let generator = generator.into();

        if known_table(&generator).is_none() {
            let is_prime_order = bool::from(generator.is_on_curve())
                && jubjub::to_affine(&generator).is_some_and(|affine| {
                    affine != JubJubAffine::identity()
                        && jubjub::is_torsion_free(&affine)
                });
            if !is_prime_order {
                return Err(Error::JubJubGeneratorNotPrimeOrder);
            }
        }

        // Reject malformed values during honest witness generation instead of
        // panicking or producing an invalid proof. This is only an API guard;
        // `append_fixed_base_signed_digits` enforces canonicality in-circuit.
        let scalar: JubJubScalar =
            match JubJubScalar::from_bytes(&self[jubjub].to_bytes()).into() {
                Some(s) => s,
                None => return Err(Error::JubJubScalarMalformed),
            };

        let wnaf_entries = jubjub::naf(&scalar);

        // The generator passed the exact prime-order validation above, so
        // its multiples cannot leave the prime-order subgroup.
        self.append_fixed_base_signed_digits(jubjub, generator, &wnaf_entries)
            .map(TorsionFreeWitnessPoint::new_unchecked)
    }

    /// Constrain a fixed-base multiplication for a supplied signed-digit
    /// witness assignment.
    ///
    /// Split from honest wNAF generation, and reachable from the `composer`
    /// subtree for its unit tests. The constraints, not the provenance of
    /// `signed_digits`, must reject noncanonical and field-wrapping
    /// representations.
    pub(super) fn append_fixed_base_signed_digits(
        &mut self,
        jubjub: Witness,
        generator: JubJubExtended,
        signed_digits: &[i8; FIXED_BASE_SIGNED_DIGIT_ROUNDS],
    ) -> Result<WitnessPoint, Error> {
        self.assert_canonical_jubjub_scalar(jubjub);

        if signed_digits.iter().any(|digit| !(-1..=1).contains(digit)) {
            return Err(Error::UnsupportedWNAF2k);
        }

        // The multiples [2^i]generator, in the most-significant-first order of
        // the Horner recurrence of the scalar accumulator.
        let owned;
        let base = match known_table(&generator) {
            Some(base) => base,
            None => {
                owned = jubjub::to_affine(&generator)
                    .map(|generator| jubjub::fixed_base(&generator))
                    .ok_or(Error::JubJubPointDegenerate)?;
                &owned
            }
        };
        let point_acc = jubjub::fixed_base_sums(base, signed_digits);

        let mut scalar_acc = BlsScalar::zero();
        let mut leading_accumulator = Self::ZERO;

        for i in 0..FIXED_BASE_SIGNED_DIGIT_ROUNDS {
            let acc_x = self.append_witness(point_acc[i].get_u());
            let acc_y = self.append_witness(point_acc[i].get_v());
            let accumulated_bit = self.append_witness(scalar_acc);

            if i == FIXED_BASE_LEADING_ZERO_ROUNDS {
                leading_accumulator = accumulated_bit;
            }

            // the point accumulator must start from identity and its scalar
            // from zero
            if i == 0 {
                self.assert_equal_constant(acc_x, BlsScalar::zero(), None);
                self.assert_equal_constant(acc_y, BlsScalar::one(), None);
                self.assert_equal_constant(
                    accumulated_bit,
                    BlsScalar::zero(),
                    None,
                );
            }

            let xy_beta = base.uv[i];

            // Honest digits are secret: select what they add without branching
            // on them. The auxiliary product helps with checks on the backend.
            let digit = signed_digits[FIXED_BASE_SIGNED_DIGIT_ROUNDS - 1 - i];
            let [scalar_to_add, xy_alpha] =
                [&BlsScalar::one(), &xy_beta].map(|positive| {
                    let mut value = BlsScalar::conditional_select(
                        &BlsScalar::zero(),
                        positive,
                        Choice::from((digit & 1) as u8),
                    );
                    value.conditional_negate(Choice::from(digit as u8 >> 7));
                    value
                });
            scalar_acc = scalar_acc.double() + scalar_to_add;

            let xy_alpha = self.append_witness(xy_alpha);

            self.append_row([acc_x, acc_y, xy_alpha, accumulated_bit], |c| {
                Constraint::group_add_fixed_base(&c)
                    .left(base.multiples[i].get_u())
                    .right(base.multiples[i].get_v())
                    .constant(xy_beta)
            });
        }

        // This row is a shifted-wire anchor for the last fixed-base step.
        // The previous q_fixed_group_add row constrains these as a_w/b_w/d_w.
        let acc_x = self
            .append_witness(point_acc[FIXED_BASE_SIGNED_DIGIT_ROUNDS].get_u());
        let acc_y = self
            .append_witness(point_acc[FIXED_BASE_SIGNED_DIGIT_ROUNDS].get_v());

        // This is the final scalar recurrence state
        // It is constrained by the previous fixed-base row as d_w and by
        // assert_equal below
        let last_accumulated_bit = self.append_witness(scalar_acc);

        // Keep this anchor row since removing it would break the shifted-wire
        // chain.
        self.append_arithmetic_row(
            [acc_x, acc_y, Self::ZERO, last_accumulated_bit],
            |c| c,
        );

        // The first three signed digits (bits 255, 254, and 253) must all be
        // zero. Starting from zero, their weighted sum lies in [-7, 7], so it
        // cannot wrap the BLS field; the only {-1, 0, 1} assignment with
        // accumulator zero after these rounds is (0, 0, 0). This leaves 253
        // effective digits, enough for the width-2 NAF carry of a 252-bit
        // Jubjub scalar but too few to encode ±q.
        self.assert_equal_constant(
            leading_accumulator,
            BlsScalar::zero(),
            None,
        );

        // constrain the last element in the accumulator to be equal to the
        // input jubjub scalar
        self.assert_equal(last_accumulated_bit, jubjub);

        Ok(WitnessPoint::new(acc_x, acc_y))
    }

    /// Constrain `scalar` to the canonical Jubjub scalar interval `[0, r)`.
    ///
    /// The first range check establishes `scalar < 2^252`. The second checks
    /// `(r - 1) - scalar < 2^252`; if `scalar >= r`, that subtraction
    /// underflows modulo the much larger BLS scalar-field modulus and cannot
    /// satisfy the range check.
    ///
    /// Reachable from the `composer` subtree for its unit tests.
    pub(super) fn assert_canonical_jubjub_scalar(&mut self, scalar: Witness) {
        self.range_check(scalar, JUBJUB_SCALAR_BITS);

        let max_jubjub_scalar = BlsScalar::from(-JubJubScalar::one());
        let distance_from_max = self.gate_add(
            Constraint::new()
                .left(-BlsScalar::one())
                .a(scalar)
                .constant(max_jubjub_scalar),
        );
        self.range_check(distance_from_max, JUBJUB_SCALAR_BITS);
    }
}

/// The table of `generator` if it is one of the generators that most circuits
/// use, whose tables are kept.
fn known_table(generator: &JubJubExtended) -> Option<&'static FixedBase> {
    #[cfg(feature = "std")]
    {
        static TABLES: [std::sync::OnceLock<FixedBase>; 2] =
            [const { std::sync::OnceLock::new() }; 2];
        let coordinates = |point: &JubJubExtended| {
            [
                point.get_u(),
                point.get_v(),
                point.get_z(),
                point.get_t1(),
                point.get_t2(),
            ]
        };
        [
            (dusk_jubjub::GENERATOR_EXTENDED, dusk_jubjub::GENERATOR),
            (
                dusk_jubjub::GENERATOR_NUMS_EXTENDED,
                dusk_jubjub::GENERATOR_NUMS,
            ),
        ]
        .iter()
        .zip(&TABLES)
        .find(|((known, _), _)| coordinates(known) == coordinates(generator))
        .map(|((_, affine), table)| {
            table.get_or_init(|| jubjub::fixed_base(affine))
        })
    }
    #[cfg(not(feature = "std"))]
    {
        let _ = generator;
        None
    }
}
