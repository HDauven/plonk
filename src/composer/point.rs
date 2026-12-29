// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! Embedded-curve point gadgets: allocation, equality, the prime-order
//! subgroup check, group arithmetic, variable-base scalar multiplication and
//! the two point muxes.

use dusk_bls12_381::BlsScalar;
use dusk_jubjub::{EDWARDS_D, JubJubAffine, JubJubExtended, JubJubScalar};
use subtle::ConstantTimeEq;

use super::{
    Composer, Constraint, TorsionFreeWitnessPoint, Witness, WitnessPoint,
    jubjub,
};
use crate::error::Error;

/// The inverse of the curve cofactor in the scalar field: `8⁻¹ mod r`, with
/// `r` the order of the prime-order subgroup. Used to derive the honest
/// witness `Q = [8⁻¹]·P` for [`Composer::assert_torsion_free_point`].
pub(super) const EIGHT_INV: JubJubScalar = JubJubScalar::from_raw([
    0x5a12e1cbdadee597,
    0x14cd041279990210,
    0x20cce76020268760,
    0x01cfb69d4ca675f5,
]);

/// Returns the affine image of an extended point.
///
/// A `JubJubExtended` represents the affine point `(U/Z, V/Z)`, so `Z = 0`
/// denotes no point at all, which this rejects.
fn affine_image(point: &JubJubExtended) -> Result<JubJubAffine, Error> {
    jubjub::to_affine(point).ok_or(Error::JubJubPointDegenerate)
}

/// Embedded-curve point gadgets
impl Composer {
    /// Appends a point as [`WitnessPoint`], its coordinates allocated as
    /// private witnesses.
    ///
    /// The returned point is untyped, and allocation validates nothing beyond
    /// the point being representable: neither the curve equation nor subgroup
    /// membership is established here. For a prover-controlled point that is
    /// [`Composer::assert_torsion_free_point`]'s job — see
    /// [`TorsionFreeWitnessPoint`] for the boundary rule.
    ///
    /// # Errors
    ///
    /// Returns [`Error::JubJubPointDegenerate`] if `point` is an extended
    /// point with a zero `Z` coordinate, which denotes no affine point.
    pub fn append_point<P: Into<JubJubExtended>>(
        &mut self,
        point: P,
    ) -> Result<WitnessPoint, Error> {
        let affine = affine_image(&point.into())?;

        Ok(self.append_affine_point(affine))
    }

    /// Allocate the coordinates of an affine point as private witnesses.
    ///
    /// The in-crate seam behind [`Self::append_point`], taking the projected
    /// point so gadgets that already hold one carry no error path.
    pub(super) fn append_affine_point(
        &mut self,
        affine: JubJubAffine,
    ) -> WitnessPoint {
        let x = self.append_witness(affine.get_u());
        let y = self.append_witness(affine.get_v());

        WitnessPoint::new(x, y)
    }

    /// Constrain a point into the circuit description and return an allocated
    /// [`TorsionFreeWitnessPoint`] with its coordinates.
    ///
    /// The constant is validated natively at circuit build: a point outside
    /// the prime-order subgroup errors with
    /// [`Error::JubJubPointNotTorsionFree`] instead of baking an invalid
    /// group element into the circuit description. This is the constant-point
    /// arm of the boundary rule documented on [`TorsionFreeWitnessPoint`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::JubJubPointDegenerate`] if `point` is an extended
    /// point with a zero `Z` coordinate, which denotes no affine point.
    ///
    /// Returns [`Error::JubJubPointNotTorsionFree`] if `point` is not an
    /// on-curve member of the prime-order subgroup.
    pub fn append_constant_point<P: Into<JubJubExtended>>(
        &mut self,
        point: P,
    ) -> Result<TorsionFreeWitnessPoint, Error> {
        let point = point.into();
        let affine = affine_image(&point)?;

        // `is_torsion_free` alone accepts some off-curve coordinate pairs
        // (e.g. `(0, 0)`, which the order-multiplication ladder collapses
        // onto the identity), so the curve equation is checked separately.
        // Checked on the extended point, `is_on_curve` also ties `T1 · T2` to
        // the affine coordinates, rejecting an inconsistent extended
        // representation of an otherwise honest point.
        if !bool::from(point.is_on_curve()) || !jubjub::is_torsion_free(&affine)
        {
            return Err(Error::JubJubPointNotTorsionFree);
        }

        let x = self.append_constant(affine.get_u());
        let y = self.append_constant(affine.get_v());

        Ok(TorsionFreeWitnessPoint::new_unchecked(WitnessPoint::new(
            x, y,
        )))
    }

    /// Appends a point as [`WitnessPoint`]
    ///
    /// Creates two public inputs as `(x, y)`
    ///
    /// The returned point is untyped: whether a public point is a prime-order
    /// subgroup element is established outside the circuit, as part of the
    /// verifier's protocol, so no membership check is performed here. A caller
    /// whose protocol performs that check can wrap the result with
    /// [`TorsionFreeWitnessPoint::new_unchecked`]; see
    /// [`TorsionFreeWitnessPoint`] for the boundary rule.
    ///
    /// # Errors
    ///
    /// Returns [`Error::JubJubPointDegenerate`] if `point` is an extended
    /// point with a zero `Z` coordinate, which denotes no affine point.
    pub fn append_public_point<P: Into<JubJubExtended>>(
        &mut self,
        point: P,
    ) -> Result<WitnessPoint, Error> {
        let affine = affine_image(&point.into())?;
        let witness = self.append_affine_point(affine);

        self.assert_equal_constant(
            *witness.x(),
            BlsScalar::zero(),
            Some(affine.get_u()),
        );

        self.assert_equal_constant(
            *witness.y(),
            BlsScalar::zero(),
            Some(affine.get_v()),
        );

        Ok(witness)
    }

    /// Asserts that the coordinates of the two points `a` and `b` are the same
    /// by appending two gates
    pub fn assert_equal_point(&mut self, a: WitnessPoint, b: WitnessPoint) {
        self.assert_equal(*a.x(), *b.x());
        self.assert_equal(*a.y(), *b.y());
    }

    /// Asserts `point == public`.
    ///
    /// Will add `public` affine coordinates `(x,y)` as public inputs
    ///
    /// `public` is compared against rather than allocated, but it is still
    /// projected to read the two coordinates the public inputs carry, so the
    /// representability guard applies exactly as it does when allocating. It
    /// establishes no membership, matching [`Self::append_public_point`]: for
    /// a public point that is the verifier's protocol to settle, and this
    /// gadget constrains `point` to a value that protocol already covers.
    ///
    /// # Errors
    ///
    /// Returns [`Error::JubJubPointDegenerate`] if `public` is an extended
    /// point with a zero `Z` coordinate, which denotes no affine point.
    pub fn assert_equal_public_point<P: Into<JubJubExtended>>(
        &mut self,
        point: WitnessPoint,
        public: P,
    ) -> Result<(), Error> {
        let public = affine_image(&public.into())?;

        self.assert_equal_constant(
            *point.x(),
            BlsScalar::zero(),
            Some(public.get_u()),
        );

        self.assert_equal_constant(
            *point.y(),
            BlsScalar::zero(),
            Some(public.get_v()),
        );

        Ok(())
    }

    /// Constrain `point` to lie in the prime-order subgroup of the embedded
    /// curve by consuming 12 gates, returning it as a
    /// [`TorsionFreeWitnessPoint`].
    ///
    /// This is the in-circuit arm of the boundary rule documented on
    /// [`TorsionFreeWitnessPoint`]: call it once, where an untrusted
    /// (prover-supplied) point enters the circuit — group closure then keeps
    /// every derived point valid, so the arithmetic gates never re-check
    /// their inputs.
    ///
    /// The check appends a witness `Q`, constrains it to the curve equation
    /// `-u² + v² = 1 + d·u²·v²` and enforces `point == [8]·Q` through three
    /// constrained doublings. On a cofactor-8 curve the image of
    /// multiplication-by-8 is exactly the prime-order subgroup, so a
    /// satisfying assignment exists if and only if `point` is a prime-order
    /// subgroup element — the identity included, being the subgroup's neutral
    /// element. The semantics match dusk-jubjub's `is_torsion_free`, not its
    /// `is_prime_order` (which additionally excludes the identity): a
    /// consumer that must also rule out the identity point has to constrain
    /// that separately. Soundness rests on the appended constraints alone,
    /// which bind every intermediate witness: the honest witness value
    /// `Q = [8⁻¹]·point` computed here is only structural, and the doubling
    /// chain relies on the completeness of the twisted Edwards addition law
    /// (`a = -1` a square, `d` a non-square), which leaves no exceptional
    /// case with a free witness.
    pub fn assert_torsion_free_point(
        &mut self,
        point: WitnessPoint,
    ) -> TorsionFreeWitnessPoint {
        let u = self[*point.x()];
        let v = self[*point.y()];

        // Honest witness Q = [8⁻¹]·point. An off-curve `point` admits no
        // satisfying `Q` at all; the identity stands in for it so that
        // witness generation stays panic-free and the proof fails at the
        // constraints instead. The branch is on witness data, but it is
        // constant for every honest prover (the point is always on-curve);
        // a dishonest assignment only changes which constraint rejects.
        let point_value = JubJubAffine::from_raw_unchecked(u, v);
        let q = if bool::from(point_value.is_on_curve()) {
            jubjub::mul_public_scalar(&point_value, &jubjub::naf(&EIGHT_INV))
        } else {
            None
        }
        .unwrap_or(JubJubAffine::identity());

        self.assert_torsion_free_gates(point, q);

        TorsionFreeWitnessPoint::new_unchecked(point)
    }

    /// The constraints behind [`Self::assert_torsion_free_point`], taking the
    /// witness `Q` as a parameter. Kept separate so the soundness tests can
    /// stand in for a malicious prover and inject an arbitrary `Q`.
    pub(super) fn assert_torsion_free_gates(
        &mut self,
        point: WitnessPoint,
        q: JubJubAffine,
    ) {
        let q_aff = q;
        let q = self.append_affine_point(q_aff);
        let qu = *q.x();
        let qv = *q.y();

        // Constrain Q to the curve: -u² + v² - d·u²·v² - 1 = 0
        let u2 = self.gate_mul(Constraint::new().mult(1).a(qu).b(qu));
        let v2 = self.gate_mul(Constraint::new().mult(1).a(qv).b(qv));
        let u2v2 = self.gate_mul(Constraint::new().mult(1).a(u2).b(v2));
        self.append_gate(
            Constraint::new()
                .left(-BlsScalar::one())
                .a(u2)
                .right(1)
                .b(v2)
                .output(-EDWARDS_D)
                .c(u2v2)
                .constant(-BlsScalar::one()),
        );

        // Constrain point == [8]·Q
        let multiples = match bool::from(q_aff.is_on_curve()) {
            true => jubjub::doublings(&q_aff),
            false => None,
        };
        if let Some(multiples) = multiples {
            let [q2, q4, q8] = multiples;
            let q2 = self.add_point_gates_with_sum(q, q, q2);
            let q4 = self.add_point_gates_with_sum(q2, q2, q4);
            let q8 = self.add_point_gates_with_sum(q4, q4, q8);
            self.assert_equal_point(point, q8);
        } else {
            let q2 = self.add_point_gates(q, q);
            let q4 = self.add_point_gates(q2, q2);
            let q8 = self.add_point_gates(q4, q4);
            self.assert_equal_point(point, q8);
        }
    }

    /// Negates a curve point by consuming 1 gate.
    ///
    /// Negation preserves subgroup membership, so the
    /// [`TorsionFreeWitnessPoint`] type carries through.
    pub fn component_neg_point(
        &mut self,
        p: TorsionFreeWitnessPoint,
    ) -> TorsionFreeWitnessPoint {
        // We negate the 'x' coordinate of the point 'p', so that
        // neg_point = (-p.x, p.y)
        let constraint = Constraint::new().left(-BlsScalar::one()).a(*p.x());
        let neg_p_x = self.gate_mul(constraint);

        TorsionFreeWitnessPoint::new_unchecked(WitnessPoint::new(
            neg_p_x,
            *p.y(),
        ))
    }

    /// Subtracts a curve point from another by consuming 3 gates.
    ///
    /// Subgroup membership of the inputs is carried by the
    /// [`TorsionFreeWitnessPoint`] type — see its documentation for the
    /// boundary rule on how membership is established. Group closure keeps
    /// the difference in the subgroup, hence the typed return.
    pub fn component_sub_point(
        &mut self,
        a: TorsionFreeWitnessPoint,
        b: TorsionFreeWitnessPoint,
    ) -> TorsionFreeWitnessPoint {
        // We negate the point 'b'
        let neg_b = self.component_neg_point(b);

        // We return a + (-b)
        self.component_add_point(a, neg_b)
    }

    /// Adds two curve points by consuming 2 gates.
    ///
    /// The gate constrains only the twisted-Edwards addition identity; it
    /// does **not** re-check that `a`/`b` lie on the curve or in the
    /// prime-order subgroup. Subgroup membership of the inputs is instead
    /// carried by the [`TorsionFreeWitnessPoint`] type — see its
    /// documentation for the boundary rule on how membership is established.
    /// Group closure keeps the sum in the subgroup, hence the typed return.
    pub fn component_add_point(
        &mut self,
        a: TorsionFreeWitnessPoint,
        b: TorsionFreeWitnessPoint,
    ) -> TorsionFreeWitnessPoint {
        let sum = self.add_point_gates(a.into(), b.into());

        TorsionFreeWitnessPoint::new_unchecked(sum)
    }

    /// The gates behind [`Self::component_add_point`], operating on untyped
    /// points. Kept separate so in-crate gadgets (the torsion-free check and
    /// its soundness tests) can emit the addition gates for points whose
    /// membership is not yet established.
    pub(super) fn add_point_gates(
        &mut self,
        a: WitnessPoint,
        b: WitnessPoint,
    ) -> WitnessPoint {
        // In order to verify that two points were correctly added
        // without going over a degree 4 polynomial, we will need
        // x_1, y_1, x_2, y_2
        // x_3, y_3, x_1 * y_2

        let x_1 = *a.x();
        let y_1 = *a.y();
        let x_2 = *b.x();
        let y_2 = *b.y();

        let p1 = JubJubAffine::from_raw_unchecked(self[x_1], self[y_1]);
        let p2 = JubJubAffine::from_raw_unchecked(self[x_2], self[y_2]);

        // Malformed witness coordinates can produce an extended sum with no
        // affine image. Keep witness generation total and let the gates reject
        // the assignment. Honest curve additions always have one.
        let point = jubjub::add(&p1, &p2).unwrap_or(JubJubAffine::identity());

        self.add_point_gates_with_sum(a, b, point)
    }

    fn add_point_gates_with_sum(
        &mut self,
        a: WitnessPoint,
        b: WitnessPoint,
        point: JubJubAffine,
    ) -> WitnessPoint {
        let x_1 = *a.x();
        let y_1 = *a.y();
        let x_2 = *b.x();
        let y_2 = *b.y();

        let x_3 = point.get_u();
        let y_3 = point.get_v();

        let x1_y2 = self[x_1] * self[y_2];

        let x_1_y_2 = self.append_witness(x1_y2);
        let x_3 = self.append_witness(x_3);
        let y_3 = self.append_witness(y_3);

        // Add the rest of the prepared points into the composer
        self.append_row([x_1, y_1, x_2, y_2], |c| {
            Constraint::group_add_variable_base(&c)
        });
        self.append_row([x_3, y_3, Self::ZERO, x_1_y_2], |c| c);

        WitnessPoint::new(x_3, y_3)
    }

    /// Conditionally selects identity as [`TorsionFreeWitnessPoint`] based on
    /// an input bit, consuming 3 gates.
    ///
    /// bit == 1 => a,
    /// bit == 0 => identity,
    ///
    /// `bit` is constrained to be boolean by this component: both outcomes
    /// are then subgroup members, so the [`TorsionFreeWitnessPoint`] type
    /// carries through. Without that constraint a non-boolean assignment `t`
    /// would evaluate to `(t·x, 1 - t + t·y)` — generally not even on the
    /// curve — while still carrying the membership type.
    pub fn component_select_identity(
        &mut self,
        bit: Witness,
        a: TorsionFreeWitnessPoint,
    ) -> TorsionFreeWitnessPoint {
        self.component_boolean(bit);
        let selected = self.select_identity_gates(bit, a);

        // With `bit` constrained boolean, both mux outcomes are `a` and the
        // identity — subgroup members either way.
        TorsionFreeWitnessPoint::new_unchecked(selected)
    }

    /// The gates behind [`Self::component_select_identity`] without the
    /// boolean constraint on `bit`. Like the other private seams, it returns
    /// the untyped point: the caller owns the boolean constraint that makes
    /// the selection a subgroup member.
    fn select_identity_gates(
        &mut self,
        bit: Witness,
        a: TorsionFreeWitnessPoint,
    ) -> WitnessPoint {
        let x = self.component_select_zero(bit, *a.x());
        let y = self.component_select_one(bit, *a.y());

        WitnessPoint::new(x, y)
    }

    /// Evaluate `jubjub · point` as a [`TorsionFreeWitnessPoint`]
    ///
    /// The scalar multiplication does **not** re-check that the `point` base
    /// lies on the curve or in the prime-order subgroup. Subgroup membership
    /// of the base is instead carried by the [`TorsionFreeWitnessPoint`] type
    /// — see its documentation for the boundary rule on how membership is
    /// established. Group closure keeps every multiple in the subgroup, hence
    /// the typed return.
    pub fn component_mul_point(
        &mut self,
        jubjub: Witness,
        point: TorsionFreeWitnessPoint,
    ) -> TorsionFreeWitnessPoint {
        // Turn scalar into bits
        let scalar_bits = self.component_decomposition::<252>(jubjub);

        let mut result = WitnessPoint::from(Self::IDENTITY);

        let p_aff = JubJubAffine::from_raw_unchecked(
            self[*point.x()],
            self[*point.y()],
        );
        let (zero, one) = (BlsScalar::zero(), BlsScalar::one());
        let all_bits_boolean = scalar_bits
            .iter()
            .all(|&bit| self[bit] == zero || self[bit] == one);

        // All 504 intermediate points share a single inversion.
        let points = if bool::from(p_aff.is_on_curve()) && all_bits_boolean {
            let bits = scalar_bits.map(|bit| self[bit].ct_eq(&one));
            jubjub::double_and_add(&p_aff, &bits)
        } else {
            None
        };
        if let Some(points) = points {
            let (points, _) = points.as_chunks::<2>();
            for ([doubled, sum], bit) in
                points.iter().zip(scalar_bits.iter().rev())
            {
                result =
                    self.add_point_gates_with_sum(result, result, *doubled);

                // The bits are already boolean-constrained by the
                // decomposition, so the unconstrained seam is sound here
                // and saves a gate per round.
                let point_to_add = self.select_identity_gates(*bit, point);
                result =
                    self.add_point_gates_with_sum(result, point_to_add, *sum);
            }

            return TorsionFreeWitnessPoint::new_unchecked(result);
        }

        for bit in scalar_bits.iter().rev() {
            result = self.add_point_gates(result, result);

            // The bits are already boolean-constrained by the decomposition,
            // so the unconstrained seam is sound here and saves a gate per
            // round.
            let point_to_add = self.select_identity_gates(*bit, point);
            result = self.add_point_gates(result, point_to_add);
        }

        TorsionFreeWitnessPoint::new_unchecked(result)
    }

    /// Conditionally selects a [`WitnessPoint`] based on an input bit.
    ///
    /// bit == 1 => a,
    /// bit == 0 => b,
    ///
    /// `bit` is expected to be constrained by
    /// [`Composer::component_boolean`]
    ///
    /// This mux deliberately stays untyped: it is not a group operation, and
    /// selecting between unvalidated points is legitimate. Consequently the
    /// output is only as validated as the chosen input — where the boundary
    /// rule on [`TorsionFreeWitnessPoint`] requires membership, establish it
    /// on the selected point.
    pub fn component_select_point(
        &mut self,
        bit: Witness,
        a: WitnessPoint,
        b: WitnessPoint,
    ) -> WitnessPoint {
        let x = self.component_select(bit, *a.x(), *b.x());
        let y = self.component_select(bit, *a.y(), *b.y());

        WitnessPoint::new(x, y)
    }
}
