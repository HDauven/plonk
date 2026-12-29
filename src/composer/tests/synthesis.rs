// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! Proving synthesizes a circuit without its selectors. These tests hold it to
//! the witnesses, wires and public inputs of the full synthesis, and to those
//! of earlier versions.

use alloc::vec::Vec;

use dusk_bls12_381::BlsScalar;
use dusk_jubjub::{
    GENERATOR_EXTENDED, GENERATOR_NUMS_EXTENDED, JubJubAffine, JubJubExtended,
    JubJubScalar,
};
use ff::Field;
use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::composer::Composer;
use crate::prelude::{Circuit, Constraint, Error, TorsionFreeWitnessPoint};

/// Calls every gadget, at widths on both sides of its special cases.
struct EveryGadget {
    x: BlsScalar,
    y: BlsScalar,
    key: JubJubScalar,
    /// On the curve.
    point: JubJubExtended,
    /// Need not be on the curve.
    any_point: JubJubAffine,
}

impl Circuit for EveryGadget {
    fn circuit(&self, composer: &mut Composer) -> Result<(), Error> {
        let x = composer.append_witness(self.x);
        let y = composer.append_public(self.y);
        let key = composer.append_witness(self.key);
        let bit = composer.append_witness(self.x.to_bits()[0] as u64);

        // Arithmetic.
        let two = BlsScalar::from(2u64);
        let all = Constraint::new()
            .mult(self.x)
            .left(two)
            .right(-BlsScalar::one())
            .fourth(self.y)
            .constant(7)
            .a(x)
            .b(y)
            .d(key);
        let sum = composer.gate_add(all);
        composer.gate_mul(all.mult(1).left(-BlsScalar::one()).a(sum));
        composer.gate_add(all.public(self.x));
        composer.gate_add(all.public(0));
        composer.gate_mul(Constraint::new());
        for q_o in [BlsScalar::zero(), BlsScalar::one(), two, self.x] {
            composer.append_evaluated_output(all.output(q_o));
        }
        composer.append_gate(all.c(sum).public(self.y));
        composer.append_constant(self.x);
        composer.assert_equal(x, y);
        composer.assert_equal_constant(x, self.x, None);
        composer.assert_equal_constant(x, two, Some(self.x - two));

        // Bits.
        composer.component_boolean(bit);
        composer.component_decomposition::<1>(x);
        composer.component_decomposition::<252>(key);
        composer.component_decomposition::<254>(x);
        composer.component_decomposition::<255>(x);
        composer.component_decomposition::<256>(y);
        composer.component_range_bits::<0>(x);
        composer.component_range_bits::<1>(x);
        composer.component_range_bits::<2>(x);
        composer.component_range_bits::<7>(x);
        composer.component_range_bits::<8>(x);
        composer.component_range_bits::<10>(x);
        composer.component_range_bits::<64>(y);
        composer.component_range_bits::<253>(y);
        composer.component_range_bits::<254>(y);
        composer.component_range_bits::<255>(x);
        composer.component_range_bits::<256>(x);
        composer.append_logic_and::<0>(x, y);
        composer.append_logic_xor::<1>(x, y);
        composer.append_logic_and::<32>(x, y);
        composer.append_logic_xor::<33>(x, key);
        composer.append_logic_and::<127>(x, y);
        composer.append_logic_xor::<127>(x, y);
        composer.component_truncate::<1>(x);
        composer.component_truncate::<64>(y);
        composer.component_truncate::<253>(x);
        composer.component_truncate::<254>(x);

        // Points.
        let any = composer.append_point(self.any_point)?;
        let untyped = composer.append_point(self.point)?;
        let point = composer.assert_torsion_free_point(untyped);
        composer.assert_torsion_free_point(any);
        let constant = composer.append_constant_point(self.point)?;
        let public = composer.append_public_point(self.point)?;
        composer.assert_equal_point(public, any);
        composer.assert_equal_public_point(any, self.point)?;
        let negated = composer.component_neg_point(point);
        composer.component_add_point(point, negated);
        composer.component_add_point(point, point);
        let difference = composer.component_sub_point(constant, negated);
        // Gadgets that take a member also run on malformed assignments.
        let any = TorsionFreeWitnessPoint::new_unchecked(any);
        composer.component_add_point(any, difference);
        for generator in [
            GENERATOR_EXTENDED,
            GENERATOR_NUMS_EXTENDED,
            GENERATOR_NUMS_EXTENDED.double(),
        ] {
            composer.component_mul_generator(key, generator)?;
        }
        composer.component_mul_point(key, point);
        composer.component_mul_point(x, difference);
        composer.component_mul_point(key, any);

        // Selections.
        composer.component_select(bit, x, y);
        composer.component_select(x, y, key);
        composer.component_select_one(bit, x);
        composer.component_select_one(x, y);
        composer.component_select_zero(bit, x);
        composer.component_select_zero(x, y);
        composer.component_select_identity(bit, point);
        composer.component_select_point(bit, untyped, public);
        Ok(())
    }
}

fn circuits() -> Vec<EveryGadget> {
    let mut rng = StdRng::seed_from_u64(0x57e7);
    let generator = GENERATOR_EXTENDED;
    let off_curve = |u: u64, v: u64| {
        JubJubAffine::from_raw_unchecked(BlsScalar::from(u), BlsScalar::from(v))
    };
    let mut circuits = vec![
        EveryGadget {
            x: BlsScalar::zero(),
            y: BlsScalar::one(),
            key: JubJubScalar::zero(),
            point: JubJubExtended::identity(),
            any_point: JubJubAffine::identity(),
        },
        EveryGadget {
            x: -BlsScalar::one(),
            y: -BlsScalar::from(2u64),
            key: -JubJubScalar::one(),
            point: generator,
            any_point: off_curve(0, 0),
        },
        EveryGadget {
            x: BlsScalar::pow_of_2(254),
            y: BlsScalar::pow_of_2(254) - BlsScalar::one(),
            key: JubJubScalar::one(),
            point: -generator,
            // On the curve, of order 2.
            any_point: JubJubAffine::from_raw_unchecked(
                BlsScalar::zero(),
                -BlsScalar::one(),
            ),
        },
    ];
    circuits.extend((0..3).map(|i| EveryGadget {
        x: BlsScalar::random(&mut rng),
        y: BlsScalar::random(&mut rng),
        key: JubJubScalar::random(&mut rng),
        // Not normalized, unlike the points above.
        point: generator * JubJubScalar::random(&mut rng),
        any_point: off_curve(i, 5),
    }));
    circuits
}

type Synthesis = (Vec<BlsScalar>, Vec<[usize; 4]>, Vec<(usize, BlsScalar)>);

fn synthesis(composer: &Composer) -> Synthesis {
    let wires = (0..composer.constraints())
        .map(|row| composer.wires(row).map(|wire| wire.index()))
        .collect();
    let public_inputs = composer
        .public_input_indexes()
        .into_iter()
        .zip(composer.public_inputs())
        .collect();
    (composer.witnesses.clone(), wires, public_inputs)
}

#[test]
fn proving_synthesizes_like_compiling() {
    for (i, circuit) in circuits().iter().enumerate() {
        let mut full = Composer::initialized();
        circuit.circuit(&mut full).unwrap();
        let fast = Composer::prove_fast(full.constraints(), circuit).unwrap();
        assert!(synthesis(&fast) == synthesis(&full), "circuit {i}");
    }
}

/// Covers the selectors as well. The digest comes from the version that built
/// every constraint in full and did all arithmetic with `BlsScalar` and
/// `JubJubExtended`.
#[test]
fn synthesis_matches_golden() {
    let mut state = blake2b_simd::Params::new().hash_length(32).to_state();
    for circuit in circuits() {
        let mut composer = Composer::initialized();
        circuit.circuit(&mut composer).unwrap();
        let (witnesses, wires, public_inputs) = synthesis(&composer);
        for witness in witnesses {
            state.update(&witness.to_bytes());
        }
        for wire in wires.into_iter().flatten() {
            state.update(&(wire as u64).to_le_bytes());
        }
        for (row, public_input) in public_inputs {
            state.update(&(row as u64).to_le_bytes());
            state.update(&public_input.to_bytes());
        }
        for gate in &composer.constraints {
            for selector in [
                gate.q_m,
                gate.q_l,
                gate.q_r,
                gate.q_o,
                gate.q_f,
                gate.q_c,
                gate.q_arith,
                gate.q_range,
                gate.q_logic,
                gate.q_fixed_group_add,
                gate.q_variable_group_add,
            ] {
                state.update(&selector.to_bytes());
            }
        }
    }
    assert_eq!(
        state.finalize().to_hex().as_str(),
        "b7dc3e51a1573415dbc9117df07a782c00ab62b8a1b92da10df4e1b174092774"
    );
}
