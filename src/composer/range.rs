// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! Range-check gadgets: the shared base-4 decomposition and the two public
//! entry points that delegate to it.

use core::cmp;

use dusk_bls12_381::BlsScalar;

use super::bits::{
    accumulator, canonical_limbs, low_bits, power_of_two, shift_right,
};
use super::{Composer, Constraint, Witness};

/// Range-check gadgets
impl Composer {
    /// Constrains a [`Witness`] to the range `[0, 2^BITS)`, for any (possibly
    /// odd) compile-time `BITS` up to `256`.
    ///
    /// This is the bit-width-native range check. Even widths use the base-4
    /// quad decomposition; an odd width peels off the most-significant bit as a
    /// boolean and quad-checks the even remainder, so the cost is essentially
    /// that of the even check.
    ///
    /// Prefer this over the bit-pair-counted [`Self::component_range`]: `BITS`
    /// is the actual bit width, with no `× 2` to track.
    ///
    /// A canonical `BlsScalar` is below `2^255`, so any `BITS >= 255` is
    /// satisfied by every witness: the check still emits its gates but
    /// constrains nothing.
    pub fn component_range_bits<const BITS: usize>(
        &mut self,
        witness: Witness,
    ) {
        // `range_check` recomposes a witness < 2^256, so wider checks are
        // meaningless; reject them at compile time rather than silently
        // capping.
        const {
            assert!(
                BITS <= 256,
                "BITS must be <= 256: a witness is at most 256 bits wide"
            )
        };

        self.range_check(witness, BITS);
    }

    /// Adds a range-constraint gate that checks and constrains a [`Witness`]
    /// to be encoded in at most `num_bits = BIT_PAIRS * 2` bits, which means
    /// that the underlying [`BlsScalar`] of the [`Witness`] will be within the
    /// range `[0, 2^num_bits[`, where `num_bits` is dividable by two.
    ///
    /// This function adds:
    /// (num_bits - 1)/8 + 9 gates, when num_bits > 0,
    /// and 7 gates, when num_bits = 0
    /// to the circuit description.
    /// Widths above `BIT_PAIRS = 128` are clamped to 256 bits rather than
    /// rejected, so they all mean the same check.
    #[deprecated(note = "this counts bit-pairs, an easy 2x footgun. Use \
        `component_range_bits::<BITS>`, which counts bits directly: for \
        `N <= 128` replace `component_range::<N>` with \
        `component_range_bits::<2 * N>`; a wider `N` was clamped to 256 bits, \
        so it becomes `component_range_bits::<256>`.")]
    pub fn component_range<const BIT_PAIRS: usize>(
        &mut self,
        witness: Witness,
    ) {
        // Delegates to the shared base-4 core: `BIT_PAIRS` bit-pairs is `2 *
        // BIT_PAIRS` bits, capped at 256. The core emits the same base-4
        // decomposition this entry point checks, so the gate layout — and thus
        // the verifier key — is identical for every caller.
        self.range_check_even(witness, cmp::min(BIT_PAIRS * 2, 256));
    }

    /// Constrain `value` to lie in `[0, 2^num_bits)`, for any (possibly odd)
    /// runtime `num_bits`. A runtime-sized, odd-capable counterpart to
    /// [`Self::component_range`], whose `const BIT_PAIRS` entry point can only
    /// size even widths known at compile time.
    ///
    /// Even widths use the quad-based [`Self::range_check_even`] (the same
    /// width-4 base-4 decomposition as `component_range`); an odd width peels
    /// off the most-significant bit as a boolean and quad-checks the even
    /// remainder, so the cost is essentially that of the even check.
    pub(super) fn range_check(&mut self, value: Witness, num_bits: usize) {
        if num_bits.is_multiple_of(2) {
            self.range_check_even(value, num_bits);
            return;
        }

        // value == lower + top_bit * 2^(num_bits - 1), with `lower` in
        // `[0, 2^(num_bits - 1))` and `top_bit` boolean — so value <
        // 2^num_bits.
        let top = num_bits - 1;
        let limbs = canonical_limbs(&self[value]);
        let lower_value = BlsScalar::from_raw(low_bits(&limbs, top));
        let top_bit_value = BlsScalar::from(shift_right(&limbs, top)[0] & 1);

        let lower = self.append_witness(lower_value);
        self.range_check_even(lower, top);

        let top_bit = self.append_witness(top_bit_value);
        self.component_boolean(top_bit);

        let recomposed = self.gate_add(
            Constraint::new()
                .left(1)
                .right(power_of_two(top))
                .a(lower)
                .b(top_bit),
        );
        self.assert_equal(recomposed, value);
    }

    /// Constrain `value` to lie in `[0, 2^num_bits)` for an even runtime
    /// `num_bits` (`<= 256`). This is the shared base-4 decomposition that
    /// [`Self::component_range`] and the even path of [`Self::range_check`]
    /// delegate to — the single source of truth for the width-4 range layout.
    fn range_check_even(&mut self, witness: Witness, num_bits: usize) {
        // if num_bits = 0 constrain witness to 0
        if num_bits == 0 {
            let constraint = Constraint::new().left(1).a(witness);
            self.append_gate(constraint);
            return;
        }

        // each gate holds 4 quads (2 bits each), so one gate accumulates 8 bits
        let num_gates = num_bits.div_ceil(8);
        let num_quads = num_gates * 4;

        // the wires are left-padded with the difference between the quads count
        // and the bits argument
        let pad = 1 + (num_quads - num_bits / 2);

        let value = low_bits(&canonical_limbs(&self[witness]), num_bits);
        // the last row is reserved for the last accumulator
        let mut rows = [[Self::ZERO; 4]; 256 / 8 + 1];
        let mut accumulator_var = Self::ZERO;
        for i in pad..=num_quads {
            let value = accumulator(&value, num_bits, i - pad);
            accumulator_var = self.append_witness(value);

            // wires fill D, C, B, A within each gate as `i` advances
            rows[i / 4][3 - i % 4] = accumulator_var;
        }

        for row in &rows[..num_gates] {
            self.append_row(*row, |c| Constraint::range(&c));
        }
        self.append_row(rows[num_gates], |c| c);

        self.assert_equal(accumulator_var, witness);
    }
}
