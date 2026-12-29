// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! The kernel that decodes G1 points.

use core::fmt::Write as _;

use super::{
    CALLS, FP_P, emit_entry, emit_fp_add, emit_fp_copy, emit_fp_eq,
    emit_fp_is_zero, emit_fp_lt, emit_fp_neg, emit_fp_pow, emit_fp_set_one,
    emit_fp_set_zero, emit_fp_store, emit_fp_sub, emit_index, emit_set,
    fp_p_shifted,
};
use crate::blst_backend::glv_beta;

/// `4` in Montgomery form, the constant of the curve `y^2 = x^3 + 4`.
const FOUR_MONT: [u64; 6] = [
    0xaa27_0000_000c_fff3,
    0x53cc_0032_fc34_000a,
    0x478f_e97a_6b0a_807f,
    0xb1d3_7ebe_e6ba_24d7,
    0x8ec9_733b_bf78_ab2f,
    0x09d6_4551_3d83_de7e,
];

/// `2^768 mod p`, which converts to Montgomery form.
const R2: [u64; 6] = [
    0xf4df_1f34_1c34_1746,
    0x0a76_e6a6_09d1_04f1,
    0x8de5_476c_4c95_b6d5,
    0x67eb_88a9_939d_83c0,
    0x9a79_3e85_b519_952d,
    0x1198_8fe5_92ca_e3aa,
];

/// `(p + 1) / 4`, the exponent that takes square roots.
const SQRT_EXP: [u64; 6] = {
    let mut exp = fp_p_shifted(2);
    exp[0] += 1;
    exp
};

/// `|x|` for the curve parameter `x`. Bit 63 is the highest one.
const X_ABS: u64 = 0xd201_0000_0001_0000;

/// Decodes 48-byte compressed points in Zcash's format to affine points in
/// Montgomery form. Writes status 0, or 1 and no point if the encoding is not
/// canonical, or the point is not on the curve or not in the subgroup of prime
/// order.
///
/// A point `P` of the curve is in the subgroup if and only if `x^2 * P` is
/// `-phi(P) = (beta * X, -Y)`.
pub(super) fn emit_kernel(out: &mut String) {
    let params = [
        ("encoded", "u64"),
        ("points", "u64"),
        ("statuses", "u64"),
        ("count", "u32"),
    ];
    let decls = "    \
        .reg .u32 %status, %flags, %flag, %lo, %hi, %bit;\n    \
        .reg .u64 %addr, %limb, %x<6>, %y<6>, %rhs<6>;\n    \
        .reg .u64 %ax<6>, %ay<6>, %az<6>;\n    \
        .reg .u64 %bx<6>, %by<6>, %bz<6>, %bzz<6>, %bzzz<6>;\n    \
        .reg .u64 %ta<6>, %tb<6>, %tc<6>, %td<6>, %te<6>;\n    \
        .reg .pred %p, %larger, %wanted;\n";
    emit_entry(out, "decode_g1", &params, decls, |out| {
        let _ = writeln!(
            out,
            "    setp.ge.u32 %p, %gid, %count;\n    @%p ret;\n    \
             mov.u32 %status, 1;"
        );
        // The big-endian bytes hold 3 flags and `x`.
        emit_index(out, "addr", "encoded", "gid", 48);
        for i in 0..6 {
            let _ = writeln!(
                out,
                "    ld.global.u64 %limb, [%addr + {}];\n    \
                 mov.b64 {{%lo, %hi}}, %limb;\n    \
                 prmt.b32 %lo, %lo, 0, 0x0123;\n    \
                 prmt.b32 %hi, %hi, 0, 0x0123;\n    \
                 mov.b64 %x{i}, {{%hi, %lo}};",
                (5 - i) * 8
            );
        }
        let _ = writeln!(
            out,
            "    shr.u64 %limb, %x5, 61;\n    cvt.u32.u64 %flags, %limb;\n    \
             and.b64 %x5, %x5, 0x1fffffffffffffff;"
        );
        // Compressed points have the highest flag.
        emit_test_flag(out, "p", 4);
        let _ = writeln!(out, "    @!%p bra DONE;");
        emit_test_flag(out, "p", 2);
        let _ = writeln!(out, "    @!%p bra FINITE;");
        // The identity has no other flag, and all other bits are zero.
        emit_test_flag(out, "p", 1);
        let _ = writeln!(out, "    @%p bra DONE;");
        emit_fp_is_zero(out, "p", "x");
        let _ = writeln!(out, "    @!%p bra DONE;");
        emit_fp_set_zero(out, "y");
        let _ = writeln!(out, "    bra VALID;\nFINITE:");
        emit_set(out, "ta", &FP_P);
        emit_fp_lt(out, "p", "x", "ta");
        let _ = writeln!(out, "    @!%p bra DONE;");

        // `y` is a square root of `x^3 + 4`, if there is one.
        emit_set(out, "ta", &R2);
        (CALLS.mul)(out, "x", "x", "ta");
        (CALLS.sqr)(out, "ta", "x");
        (CALLS.mul)(out, "ta", "ta", "x");
        emit_set(out, "tb", &FOUR_MONT);
        emit_fp_add(out, "rhs", "ta", "tb");
        emit_fp_pow(out, "SQRT", "y", "rhs", &SQRT_EXP);
        (CALLS.sqr)(out, "ta", "y");
        emit_fp_eq(out, "p", "ta", "rhs");
        let _ = writeln!(out, "    @!%p bra DONE;");

        // The lowest flag selects the root above `(p - 1) / 2`.
        emit_set(out, "ta", &[1, 0, 0, 0, 0, 0]);
        (CALLS.mul)(out, "ta", "y", "ta");
        emit_set(out, "tb", &fp_p_shifted(1));
        emit_fp_lt(out, "larger", "tb", "ta");
        emit_test_flag(out, "wanted", 1);
        let _ = writeln!(
            out,
            "    xor.pred %p, %larger, %wanted;\n    @!%p bra SUBGROUP;"
        );
        emit_fp_neg(out, "y", "y");
        let _ = writeln!(out, "SUBGROUP:");
        emit_subgroup_check(out);

        let _ = writeln!(out, "VALID:\n    mov.u32 %status, 0;");
        emit_index(out, "addr", "points", "gid", 96);
        emit_fp_store(out, "global", "addr", 0, "x");
        emit_fp_store(out, "global", "addr", 48, "y");
        let _ = writeln!(out, "DONE:");
        emit_index(out, "addr", "statuses", "gid", 1);
        let _ = writeln!(out, "    st.global.u8 [%addr], %status;\n    ret;");
    });
}

/// Emits `pred = (flags & mask != 0)`.
fn emit_test_flag(out: &mut String, pred: &str, mask: u32) {
    let _ = writeln!(
        out,
        "    and.b32 %flag, %flags, {mask};\n    \
         setp.ne.u32 %{pred}, %flag, 0;"
    );
}

/// Emits a jump to `DONE` unless `x^2 * (x, y) = (beta * x, -y)`.
///
/// Computes `a = |x| * |x| * (x, y)` in Jacobian coordinates, with formulas
/// that are wrong if an operand of an addition is the identity or both have the
/// same `X`. Then the result has `Z = 0`, which all later steps keep and the
/// final check rejects. That is correct: it takes a point with a multiple below
/// `2^64` that is the identity, and no such point is in the subgroup.
fn emit_subgroup_check(out: &mut String) {
    emit_fp_copy(out, "ax", "x");
    emit_fp_copy(out, "ay", "y");
    emit_fp_set_one(out, "az");
    for round in 0..2 {
        // The first round adds the affine point.
        let affine = round == 0;
        emit_fp_copy(out, "bx", "ax");
        emit_fp_copy(out, "by", "ay");
        if !affine {
            emit_fp_copy(out, "bz", "az");
            (CALLS.sqr)(out, "bzz", "az");
            (CALLS.mul)(out, "bzzz", "bzz", "az");
        }
        let _ = writeln!(out, "    mov.u32 %bit, 63;\nBITS_{round}:");
        emit_double(out);
        let _ = writeln!(
            out,
            "    sub.u32 %bit, %bit, 1;\n    \
             shr.u64 %limb, 0x{X_ABS:016x}, %bit;\n    \
             and.b64 %limb, %limb, 1;\n    \
             setp.eq.u64 %p, %limb, 0;\n    @%p bra NEXT_{round};"
        );
        emit_add(out, affine);
        let _ = writeln!(
            out,
            "NEXT_{round}:\n    \
             setp.ne.u32 %p, %bit, 0;\n    @%p bra BITS_{round};"
        );
    }

    emit_fp_is_zero(out, "p", "az");
    let _ = writeln!(out, "    @%p bra DONE;");
    (CALLS.sqr)(out, "ta", "az");
    (CALLS.mul)(out, "tb", "ta", "az");
    emit_set(out, "tc", &glv_beta().l);
    (CALLS.mul)(out, "tc", "tc", "x");
    (CALLS.mul)(out, "tc", "tc", "ta");
    emit_fp_eq(out, "p", "ax", "tc");
    let _ = writeln!(out, "    @!%p bra DONE;");
    (CALLS.mul)(out, "tc", "y", "tb");
    emit_fp_neg(out, "tc", "tc");
    emit_fp_eq(out, "p", "ay", "tc");
    let _ = writeln!(out, "    @!%p bra DONE;");
}

/// Emits `a = 2 * a`.
fn emit_double(out: &mut String) {
    // ta = 2 * Y^2, tb = 4 * Y^2, tc = S = X * tb, td = M = 3 * X^2
    (CALLS.sqr)(out, "ta", "ay");
    emit_fp_add(out, "ta", "ta", "ta");
    emit_fp_add(out, "tb", "ta", "ta");
    (CALLS.mul)(out, "tc", "ax", "tb");
    (CALLS.sqr)(out, "te", "ax");
    emit_fp_add(out, "td", "te", "te");
    emit_fp_add(out, "td", "td", "te");
    // Z3 = 2 * Y * Z
    (CALLS.mul)(out, "az", "ay", "az");
    emit_fp_add(out, "az", "az", "az");
    // X3 = M^2 - 2 * S
    (CALLS.sqr)(out, "ax", "td");
    emit_fp_sub(out, "ax", "ax", "tc");
    emit_fp_sub(out, "ax", "ax", "tc");
    // Y3 = M * (S - X3) - 8 * Y^4
    emit_fp_sub(out, "tc", "tc", "ax");
    (CALLS.mul_sub)(out, "ay", ("td", "tc"), ("ta", "tb"));
}

/// Emits `a = a + b`, where an affine `b` has no `bz`, `bzz = bz^2` and
/// `bzzz = bz^3`. Sets `az = 0` if `a` or `b` is the identity or `a = +-b`.
fn emit_add(out: &mut String, affine: bool) {
    // te = H = X2 * Z1^2 - X1, td = R = Y2 * Z1^3 - Y1 over a common Z
    (CALLS.sqr)(out, "ta", "az");
    (CALLS.mul)(out, "tb", "ta", "az");
    (CALLS.mul)(out, "te", "bx", "ta");
    (CALLS.mul)(out, "td", "by", "tb");
    if !affine {
        (CALLS.mul)(out, "ax", "ax", "bzz");
        (CALLS.mul)(out, "ay", "ay", "bzzz");
        (CALLS.mul)(out, "az", "az", "bz");
    }
    emit_fp_sub(out, "te", "te", "ax");
    emit_fp_sub(out, "td", "td", "ay");
    // Z3 = Z1 * Z2 * H
    (CALLS.mul)(out, "az", "az", "te");
    // ta = H^2, tb = H^3, tc = V = X1 * H^2
    (CALLS.sqr)(out, "ta", "te");
    (CALLS.mul)(out, "tb", "te", "ta");
    (CALLS.mul)(out, "tc", "ax", "ta");
    // X3 = R^2 - H^3 - 2 * V
    (CALLS.sqr)(out, "ax", "td");
    emit_fp_sub(out, "ax", "ax", "tb");
    emit_fp_sub(out, "ax", "ax", "tc");
    emit_fp_sub(out, "ax", "ax", "tc");
    // Y3 = R * (V - X3) - Y1 * H^3
    emit_fp_sub(out, "tc", "tc", "ax");
    (CALLS.mul_sub)(out, "ay", ("td", "tc"), ("ay", "tb"));
}
