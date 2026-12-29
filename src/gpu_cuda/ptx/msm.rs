// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! Pippenger MSM kernels.
//!
//! A scalar `s` splits into two signed halves with `s = r + q * x^2` and
//! `|r|, |q| < 2^127`, where `x` is the curve parameter and
//! `x^2 * P = -phi(P) = (beta * X, -Y)`. Every half is cut into signed digits,
//! and each digit adds one point to a bucket.
//!
//! A bucket group belongs to one MSM and one digit position. With precomputed
//! multiples of the bases, all digit positions of an MSM share one group.

use core::fmt::Write as _;

use super::{
    CALLS, FP_P_MINUS_2, FR_R, INLINE, XYZZ_TEMPS, chain, emit_entry,
    emit_fp_is_zero, emit_fp_load, emit_fp_mul, emit_fp_neg, emit_fp_pow,
    emit_fp_set_one, emit_fp_sqr, emit_fp_store, emit_fr_load, emit_fr_mul,
    emit_index, emit_set, emit_xyzz_add, emit_xyzz_add_affine, emit_xyzz_dbl,
    emit_xyzz_load, emit_xyzz_set_zero, emit_xyzz_store,
};
use crate::blst_backend::{GLV_X_SQ, glv_beta};

/// Bytes of an XYZZ point: `x, y, zz, zzz`.
const XYZZ: usize = 192;
/// Bytes of a base table entry: `x, y, beta * x`.
pub(crate) const BASE_BYTES: usize = 144;
/// Bytes of a task or merge record.
pub(crate) const RECORD_BYTES: usize = 12;
/// Task length classes that the longest-first order distinguishes.
pub(crate) const LENGTH_CLASSES: usize = 256;
/// Bits of an entry for the index of its point. The next bit selects
/// `(beta * x, y)` over `(x, y)`, and the highest one negates `y`.
pub(crate) const POINT_BITS: usize = 30;

/// Registers of the points `a` and `b`.
const POINT_REGS: &str = "    \
    .reg .u64 %ax<6>, %ay<6>, %azz<6>, %azzz<6>;\n    \
    .reg .u64 %bx<6>, %by<6>, %bzz<6>, %bzzz<6>;\n";

pub(super) fn emit_kernels(out: &mut String) {
    emit_digits(out);
    emit_scan_blocks(out);
    emit_scan_totals(out);
    emit_build_tasks(out);
    emit_scatter(out);
    emit_accumulate(out);
    emit_merge(out);
    emit_fold(out);
    emit_extend_bases(out);
}

/// `floor(2^256 / x^2)`, which has 129 bits.
fn glv_reciprocal() -> [u64; 3] {
    let (mut quotient, mut remainder) = ([0u64; 3], 0u128);
    for bit in (0..=256usize).rev() {
        let carry = remainder >> 127 == 1;
        remainder = remainder << 1 | u128::from(bit == 256);
        if carry || remainder >= GLV_X_SQ {
            remainder = remainder.wrapping_sub(GLV_X_SQ);
            quotient[bit / 64] |= 1 << (bit % 64);
        }
    }
    quotient
}

/// Emits `dst = a * b mod 2^(64 * n)` for operands of `na` and `nb` limbs.
fn emit_mul_low(
    out: &mut String,
    (dst, n): (&str, usize),
    (a, na): (&str, usize),
    (b, nb): (&str, usize),
) {
    emit_set(out, dst, &vec![0; n]);
    for j in 0..nb {
        for (half, shift) in [("lo", 0), ("hi", 1)] {
            for at in j + shift..n {
                let c = chain(at - j - shift, n).0;
                let i = at - j - shift;
                let _ = if i < na {
                    writeln!(
                        out,
                        "    mad{c}.{half}.cc.u64 %{dst}{at}, %{a}{i}, \
                         %{b}{j}, %{dst}{at};"
                    )
                } else {
                    writeln!(out, "    addc.cc.u64 %{dst}{at}, %{dst}{at}, 0;")
                };
            }
        }
    }
}

/// Emits `pred = (a > b)` for limbs as integers.
fn emit_gt(out: &mut String, limbs: usize, pred: &str, a: &str, b: &str) {
    for i in 0..limbs {
        let c = chain(i, limbs).0;
        let _ = writeln!(out, "    sub{c}.cc.u64 %tmp, %{b}{i}, %{a}{i};");
    }
    let _ = writeln!(
        out,
        "    subc.u64 %tmp, 0, 0;\n    setp.ne.u64 %{pred}, %tmp, 0;"
    );
}

/// Emits `a = select(pred, b - a, a)`.
fn emit_sub_from_if(
    out: &mut String,
    limbs: usize,
    pred: &str,
    a: &str,
    b: &str,
) {
    for i in 0..limbs {
        let (c, cc) = chain(i, limbs);
        let _ = writeln!(out, "    sub{c}{cc}.u64 %d{i}, %{b}{i}, %{a}{i};");
    }
    for i in 0..limbs {
        let _ = writeln!(out, "    selp.u64 %{a}{i}, %d{i}, %{a}{i}, %{pred};");
    }
}

/// Splits a reduced standard-form scalar `sc` into `h0 + h1 * x^2`, up to the
/// signs in the predicates `neg0` and `neg1`. Clobbers `sc`.
fn emit_glv_split(out: &mut String) {
    let half = |limbs: &[u64]| -> Vec<u64> {
        (0..limbs.len())
            .map(|i| {
                limbs[i] >> 1 | limbs.get(i + 1).map_or(0, |next| next << 63)
            })
            .collect()
    };
    let x_sq = [GLV_X_SQ as u64, (GLV_X_SQ >> 64) as u64, 0];
    let _ = writeln!(
        out,
        "    {{ .reg .u64 %r_<4>, %half_<4>, %mu_<3>, %wide_<7>, %xsq_<3>, \
         %rem_<3>, %d<4>, %tmp;\n    .reg .pred %big_;"
    );
    emit_set(out, "r_", &FR_R);
    emit_set(out, "xsq_", &x_sq);
    emit_set(out, "mu_", &glv_reciprocal());

    // Take the representative of `s` with the smaller absolute value.
    emit_set(out, "half_", &half(&FR_R));
    emit_gt(out, 4, "neg1", "sc", "half_");
    emit_sub_from_if(out, 4, "neg1", "sc", "r_");

    // The estimate is the quotient or one less.
    emit_mul_low(out, ("wide_", 7), ("sc", 4), ("mu_", 3));
    let _ =
        writeln!(out, "    mov.u64 %h1_0, %wide_4; mov.u64 %h1_1, %wide_5;");
    emit_mul_low(out, ("rem_", 3), ("h1_", 2), ("xsq_", 2));
    for i in 0..3 {
        let (c, cc) = chain(i, 3);
        let _ = writeln!(out, "    sub{c}{cc}.u64 %rem_{i}, %sc{i}, %rem_{i};");
    }

    // Round to nearest: `rem < 2 * x^2` moves to `|rem| <= x^2 / 2`.
    let _ = writeln!(out, "    mov.pred %neg0, %neg1;");
    let bump = |out: &mut String| {
        let _ = writeln!(
            out,
            "    selp.u64 %tmp, 1, 0, %big_;\n    \
             add.cc.u64 %h1_0, %h1_0, %tmp;\n    \
             addc.u64 %h1_1, %h1_1, 0;"
        );
    };
    emit_gt(out, 3, "big_", "xsq_", "rem_");
    let _ = writeln!(out, "    not.pred %big_, %big_;");
    for i in 0..3 {
        let _ = writeln!(out, "    selp.u64 %mu_{i}, %xsq_{i}, 0, %big_;");
    }
    for i in 0..3 {
        let (c, cc) = chain(i, 3);
        let _ =
            writeln!(out, "    sub{c}{cc}.u64 %rem_{i}, %rem_{i}, %mu_{i};");
    }
    bump(out);
    emit_set(out, "half_", &half(&x_sq));
    emit_gt(out, 3, "big_", "rem_", "half_");
    emit_sub_from_if(out, 3, "big_", "rem_", "xsq_");
    bump(out);
    let _ = writeln!(
        out,
        "    xor.pred %neg0, %neg0, %big_;\n    \
         mov.u64 %h0_0, %rem_0; mov.u64 %h0_1, %rem_1;\n    }}"
    );
}

/// Registers of the loop that [`emit_digit_loop`] emits.
const DIGIT_REGS: &str = "    \
    .reg .u32 %total, %poly, %index, %phi, %k, %last, %digit, %mask, %half, \
    %dneg, %hneg, %mag, %group, %bucket;\n    \
    .reg .u64 %h0_<2>, %h1_<2>, %lo, %hi, %tmp64, %addr;\n    \
    .reg .pred %p, %skip;\n";

/// Emits `poly` and `index` of this thread's scalar, or returns.
fn emit_scalar_index(out: &mut String) {
    let _ = writeln!(
        out,
        "    mul.lo.u32 %total, %len, %polys;\n    \
         setp.ge.u32 %p, %gid, %total;\n    @%p ret;\n    \
         div.u32 %poly, %gid, %len;\n    \
         mul.lo.u32 %index, %poly, %len;\n    \
         sub.u32 %index, %gid, %index;"
    );
}

/// Emits `body` for every nonzero digit of the halves `h0_` and `h1_`, with
/// `%phi` (0 or 1), the digit position `%k`, the digit's sign `%dneg` and its
/// `%bucket`.
///
/// The halves hold `|h|` plus `2^(w - 1)` at every digit position but the last,
/// so subtracting that offset from an unsigned digit gives the signed one
/// without a carry between digits. Bit 127 holds the sign of the half, which
/// `%dneg` includes.
fn emit_digit_loop(out: &mut String, body: impl FnOnce(&mut String)) {
    let _ = writeln!(
        out,
        "    mov.u32 %half, 1;\n    shl.b32 %mask, %half, %w;\n    \
         sub.u32 %mask, %mask, 1;\n    \
         sub.u32 %last, %w, 1;\n    shl.b32 %half, %half, %last;\n    \
         sub.u32 %last, %windows, 1;\n    \
         mov.u32 %phi, 0;\n    \
         mov.u64 %lo, %h0_0;\n    mov.u64 %hi, %h0_1;\n\
         HALF:\n    \
         shr.u64 %tmp64, %hi, 63;\n    cvt.u32.u64 %hneg, %tmp64;\n    \
         and.b64 %hi, %hi, 0x7fffffffffffffff;\n    \
         mov.u32 %k, 0;\n\
         DIGIT:\n    \
         cvt.u32.u64 %digit, %lo;\n    and.b32 %digit, %digit, %mask;\n    \
         shr.u64 %lo, %lo, %w;\n    \
         sub.u32 %mag, 64, %w;\n    shl.b64 %tmp64, %hi, %mag;\n    \
         or.b64 %lo, %lo, %tmp64;\n    shr.u64 %hi, %hi, %w;\n    \
         setp.eq.u32 %p, %k, %last;\n    \
         selp.u32 %mag, 0, %half, %p;\n    \
         sub.u32 %digit, %digit, %mag;\n    \
         shr.u32 %dneg, %digit, 31;\n    xor.b32 %dneg, %dneg, %hneg;\n    \
         abs.s32 %mag, %digit;\n    \
         setp.eq.u32 %skip, %mag, 0;\n    @%skip bra NEXT;\n    \
         // Bucket `mag - 1` of group `poly * groups + k * separate`.\n    \
         mul.lo.u32 %group, %k, %separate;\n    \
         mad.lo.u32 %group, %poly, %groups, %group;\n    \
         mad.lo.u32 %bucket, %group, %buckets, %mag;\n    \
         sub.u32 %bucket, %bucket, 1;"
    );
    body(out);
    let _ = writeln!(
        out,
        "NEXT:\n    \
         add.u32 %k, %k, 1;\n    \
         setp.lt.u32 %p, %k, %windows;\n    @%p bra DIGIT;\n    \
         mov.u64 %lo, %h1_0;\n    mov.u64 %hi, %h1_1;\n    \
         add.u32 %phi, %phi, 1;\n    \
         setp.eq.u32 %p, %phi, 1;\n    @%p bra HALF;\n    ret;"
    );
}

const DIGIT_PARAMS: [(&str, &str); 8] = [
    ("halves", "u64"),
    ("len", "u32"),
    ("polys", "u32"),
    ("w", "u32"),
    ("windows", "u32"),
    ("buckets", "u32"),
    ("groups", "u32"),
    ("separate", "u32"),
];

/// Splits the scalars and counts the points of every bucket.
fn emit_digits(out: &mut String) {
    let mut params = DIGIT_PARAMS.to_vec();
    params.extend([
        ("scalars", "u64"),
        ("stride", "u32"),
        ("offset_lo", "u64"),
        ("offset_hi", "u64"),
        ("counts", "u64"),
    ]);
    let decls = format!(
        "{DIGIT_REGS}    .reg .u64 %sc<4>, %one<4>;\n    .reg .u32 %at;\n    \
         .reg .pred %neg0, %neg1;\n"
    );
    emit_entry(out, "msm_digits", &params, &decls, |out| {
        emit_scalar_index(out);
        let _ = writeln!(out, "    mad.lo.u32 %at, %poly, %stride, %index;");
        emit_index(out, "addr", "scalars", "at", 32);
        emit_fr_load(out, "global", "sc", "addr", 0);
        emit_set(out, "one", &[1, 0, 0, 0]);
        emit_fr_mul(out, "sc", "sc", "one");
        emit_glv_split(out);
        for half in 0..2 {
            let _ = writeln!(
                out,
                "    add.cc.u64 %h{half}_0, %h{half}_0, %offset_lo;\n    \
                 addc.u64 %h{half}_1, %h{half}_1, %offset_hi;\n    \
                 selp.u64 %tmp64, 0x8000000000000000, 0, %neg{half};\n    \
                 or.b64 %h{half}_1, %h{half}_1, %tmp64;"
            );
        }
        emit_index(out, "addr", "halves", "gid", 32);
        let _ = writeln!(
            out,
            "    st.global.u64 [%addr + 0], %h0_0;\n    \
             st.global.u64 [%addr + 8], %h0_1;\n    \
             st.global.u64 [%addr + 16], %h1_0;\n    \
             st.global.u64 [%addr + 24], %h1_1;"
        );
        emit_digit_loop(out, |out| {
            emit_index(out, "addr", "counts", "bucket", 4);
            let _ = writeln!(out, "    atom.global.add.u32 %mag, [%addr], 1;");
        });
    });
}

/// Writes each digit's point index and flags into its bucket's range.
fn emit_scatter(out: &mut String) {
    let mut params = DIGIT_PARAMS.to_vec();
    params.extend([
        ("level_stride", "u32"),
        ("cursors", "u64"),
        ("entries", "u64"),
    ]);
    emit_entry(out, "msm_scatter", &params, DIGIT_REGS, |out| {
        emit_scalar_index(out);
        emit_index(out, "addr", "halves", "gid", 32);
        let _ = writeln!(
            out,
            "    ld.global.u64 %h0_0, [%addr + 0];\n    \
             ld.global.u64 %h0_1, [%addr + 8];\n    \
             ld.global.u64 %h1_0, [%addr + 16];\n    \
             ld.global.u64 %h1_1, [%addr + 24];"
        );
        emit_digit_loop(out, |out| {
            // `-phi(P)` also flips the sign of `y`.
            let _ = writeln!(
                out,
                "    xor.b32 %dneg, %dneg, %phi;\n    \
                 shl.b32 %dneg, %dneg, 31;\n    \
                 shl.b32 %mag, %phi, {POINT_BITS};\n    \
                 or.b32 %dneg, %dneg, %mag;\n    \
                 mad.lo.u32 %mag, %k, %level_stride, %index;\n    \
                 or.b32 %dneg, %dneg, %mag;"
            );
            emit_index(out, "addr", "cursors", "bucket", 4);
            let _ = writeln!(out, "    atom.global.add.u32 %mag, [%addr], 1;");
            emit_index(out, "addr", "entries", "mag", 4);
            let _ = writeln!(out, "    st.global.u32 [%addr], %dneg;");
        });
    });
}

/// Declares what [`emit_block_scan`] uses in a block of 256 threads.
const SCAN_REGS: &str = "    .shared .align 4 .b8 scan_mem[1024];\n    \
    .reg .u64 %scan_base, %scan_own, %scan_peer;\n    \
    .reg .u32 %step, %peer, %other;\n    .reg .pred %scan_p;\n";

fn emit_scan_setup(out: &mut String) {
    let _ = writeln!(out, "    mov.u64 %scan_base, scan_mem;");
    emit_index(out, "scan_own", "scan_base", "lane", 4);
}

/// Emits a prefix sum of the register `value` over the 256 threads of a block.
/// Afterwards `value` is the sum over the lower threads and `total` the sum
/// over the block.
fn emit_block_scan(out: &mut String, label: &str, value: &str, total: &str) {
    let _ = writeln!(
        out,
        "    {{ .reg .u32 %own_;\n    mov.u32 %own_, %{value};\n    \
         mov.u32 %step, 1;\n\
         SCAN_{label}:\n    \
         st.shared.u32 [%scan_own], %{value};\n    bar.sync 0;\n    \
         mov.u32 %other, 0;\n    \
         setp.lt.u32 %scan_p, %lane, %step;\n    \
         @%scan_p bra SCAN_{label}_LOW;\n    \
         sub.u32 %peer, %lane, %step;"
    );
    emit_index(out, "scan_peer", "scan_base", "peer", 4);
    let _ = writeln!(
        out,
        "    ld.shared.u32 %other, [%scan_peer];\n\
         SCAN_{label}_LOW:\n    \
         bar.sync 0;\n    \
         add.u32 %{value}, %{value}, %other;\n    \
         shl.b32 %step, %step, 1;\n    \
         setp.lt.u32 %scan_p, %step, 256;\n    \
         @%scan_p bra SCAN_{label};\n    \
         st.shared.u32 [%scan_own], %{value};\n    bar.sync 0;\n    \
         ld.shared.u32 %{total}, [%scan_base + 1020];\n    \
         sub.u32 %{value}, %{value}, %own_;\n    bar.sync 0;\n    }}"
    );
}

/// Emits for bucket `%gid`: its point count `%c`, the number of tasks
/// `%pieces`, and for a bucket with several tasks `%split` = 1 and as many
/// `%slots`. All are 0 past the last bucket.
fn emit_bucket_shape(out: &mut String) {
    let _ = writeln!(
        out,
        "    mov.u32 %c, 0;\n    setp.ge.u32 %oob, %gid, %total;\n    \
         @%oob bra SHAPE;"
    );
    emit_index(out, "addr", "counts", "gid", 4);
    let _ = writeln!(
        out,
        "    ld.global.u32 %c, [%addr];\n\
         SHAPE:\n    \
         add.u32 %pieces, %c, %max_len;\n    sub.u32 %pieces, %pieces, 1;\n    \
         div.u32 %pieces, %pieces, %max_len;\n    \
         setp.gt.u32 %p, %pieces, 1;\n    \
         selp.u32 %split, 1, 0, %p;\n    \
         selp.u32 %slots, %pieces, 0, %p;"
    );
}

const SHAPE_REGS: &str = "    .reg .u32 %c, %pieces, %split, %slots;\n    \
    .reg .u64 %addr;\n    .reg .pred %oob, %p;\n";

/// Emits the address of the length class of `len` in `classes`. Class 0 holds
/// the longest tasks.
fn emit_class_index(out: &mut String, dst: &str, len: &str) {
    let _ = writeln!(
        out,
        "    {{ .reg .u32 %class_;\n    \
         shr.u32 %class_, %{len}, %class_shift;\n    \
         sub.u32 %class_, {}, %class_;",
        LENGTH_CLASSES - 1
    );
    emit_index(out, dst, "classes", "class_", 4);
    let _ = writeln!(out, "    }}");
}

/// Sums points, splits and slots over blocks of 256 buckets, and counts the
/// tasks of each length class.
fn emit_scan_blocks(out: &mut String) {
    let params = [
        ("counts", "u64"),
        ("sums", "u64"),
        ("classes", "u64"),
        ("total", "u32"),
        ("max_len", "u32"),
        ("class_shift", "u32"),
    ];
    let decls = format!(
        "{SCAN_REGS}{SHAPE_REGS}    .reg .u32 %rest, %sum0, %sum1, %sum2;\n"
    );
    emit_entry(out, "msm_scan_blocks", &params, &decls, |out| {
        emit_bucket_shape(out);
        // All tasks of a bucket but the last have the full length.
        let _ = writeln!(
            out,
            "    setp.eq.u32 %p, %c, 0;\n    @%p bra COUNTED;\n    \
             sub.u32 %pieces, %pieces, 1;\n    \
             mul.lo.u32 %rest, %pieces, %max_len;\n    \
             sub.u32 %rest, %c, %rest;"
        );
        emit_class_index(out, "addr", "rest");
        let _ = writeln!(
            out,
            "    atom.global.add.u32 %rest, [%addr], 1;\n    \
             setp.eq.u32 %p, %pieces, 0;\n    @%p bra COUNTED;"
        );
        emit_class_index(out, "addr", "max_len");
        let _ = writeln!(
            out,
            "    atom.global.add.u32 %rest, [%addr], %pieces;\nCOUNTED:"
        );
        emit_scan_setup(out);
        emit_block_scan(out, "C", "c", "sum0");
        emit_block_scan(out, "M", "split", "sum1");
        emit_block_scan(out, "S", "slots", "sum2");
        let _ = writeln!(out, "    setp.ne.u32 %p, %lane, 0;\n    @%p ret;");
        emit_index(out, "addr", "sums", "block", 12);
        let _ = writeln!(
            out,
            "    st.global.u32 [%addr + 0], %sum0;\n    \
             st.global.u32 [%addr + 4], %sum1;\n    \
             st.global.u32 [%addr + 8], %sum2;\n    ret;"
        );
    });
}

/// Turns the block sums and the class counts into prefix sums, in one block.
/// Writes the numbers of tasks and splits to `totals`.
fn emit_scan_totals(out: &mut String) {
    let params = [
        ("sums", "u64"),
        ("classes", "u64"),
        ("totals", "u64"),
        ("blocks", "u32"),
    ];
    let decls = format!(
        "{SCAN_REGS}    .reg .u32 %tile, %at, %v<3>, %sum, %run<3>;\n    \
         .reg .u64 %addr;\n    .reg .pred %in, %p;\n"
    );
    emit_entry(out, "msm_scan_totals", &params, &decls, |out| {
        emit_scan_setup(out);
        for i in 0..3 {
            let _ = writeln!(out, "    mov.u32 %run{i}, 0;");
        }
        let _ = writeln!(
            out,
            "    mov.u32 %tile, 0;\n\
             TILE:\n    \
             add.u32 %at, %tile, %lane;\n    setp.lt.u32 %in, %at, %blocks;\n    \
             mov.u32 %v0, 0; mov.u32 %v1, 0; mov.u32 %v2, 0;\n    \
             @!%in bra LOADED;"
        );
        emit_index(out, "addr", "sums", "at", 12);
        for i in 0..3 {
            let _ =
                writeln!(out, "    ld.global.u32 %v{i}, [%addr + {}];", i * 4);
        }
        let _ = writeln!(out, "LOADED:");
        for i in 0..3 {
            emit_block_scan(out, &format!("V{i}"), &format!("v{i}"), "sum");
            let _ = writeln!(
                out,
                "    add.u32 %v{i}, %v{i}, %run{i};\n    \
                 add.u32 %run{i}, %run{i}, %sum;"
            );
        }
        let _ = writeln!(out, "    @!%in bra STORED;");
        for i in 0..3 {
            let _ =
                writeln!(out, "    st.global.u32 [%addr + {}], %v{i};", i * 4);
        }
        let _ = writeln!(
            out,
            "STORED:\n    \
             add.u32 %tile, %tile, 256;\n    \
             setp.lt.u32 %p, %tile, %blocks;\n    @%p bra TILE;"
        );
        const { assert!(LENGTH_CLASSES == 256) };
        emit_index(out, "addr", "classes", "lane", 4);
        let _ = writeln!(out, "    ld.global.u32 %v0, [%addr];");
        emit_block_scan(out, "L", "v0", "sum");
        let _ = writeln!(
            out,
            "    st.global.u32 [%addr], %v0;\n    \
             setp.ne.u32 %p, %lane, 0;\n    @%p ret;\n    \
             st.global.u32 [%totals + 0], %sum;\n    \
             st.global.u32 [%totals + 4], %run1;\n    ret;"
        );
    });
}

/// Writes for every bucket the start of its entries, its accumulation tasks,
/// and a merge record if it has several tasks. Clears empty buckets.
fn emit_build_tasks(out: &mut String) {
    let params = [
        ("counts", "u64"),
        ("sums", "u64"),
        ("classes", "u64"),
        ("cursors", "u64"),
        ("tasks", "u64"),
        ("merges", "u64"),
        ("points", "u64"),
        ("total", "u32"),
        ("max_len", "u32"),
        ("class_shift", "u32"),
    ];
    let decls = format!(
        "{SCAN_REGS}{SHAPE_REGS}    \
         .reg .u32 %start, %left, %slot, %merge, %len, %at, %tmp, %is_split;\n"
    );
    emit_entry(out, "msm_build_tasks", &params, &decls, |out| {
        emit_bucket_shape(out);
        emit_scan_setup(out);
        let _ = writeln!(
            out,
            "    mov.u32 %left, %c;\n    mov.u32 %is_split, %split;"
        );
        emit_block_scan(out, "C", "c", "tmp");
        emit_block_scan(out, "M", "split", "tmp");
        emit_block_scan(out, "S", "slots", "tmp");
        let _ = writeln!(out, "    @%oob ret;");
        emit_index(out, "addr", "sums", "block", 12);
        let _ = writeln!(
            out,
            "    ld.global.u32 %tmp, [%addr + 0];\n    \
             add.u32 %start, %c, %tmp;\n    \
             ld.global.u32 %tmp, [%addr + 4];\n    \
             add.u32 %merge, %split, %tmp;\n    \
             ld.global.u32 %tmp, [%addr + 8];\n    \
             add.u32 %slot, %slots, %tmp;\n    \
             add.u32 %slot, %slot, %total;"
        );
        emit_index(out, "addr", "cursors", "gid", 4);
        let _ = writeln!(
            out,
            "    st.global.u32 [%addr], %start;\n    \
             setp.ne.u32 %p, %left, 0;\n    @%p bra FILLED;"
        );
        emit_index(out, "addr", "points", "gid", XYZZ);
        for i in 0..6 {
            let at = 96 + i * 8;
            let _ = writeln!(out, "    st.global.u64 [%addr + {at}], 0;");
        }
        let _ = writeln!(
            out,
            "    ret;\n\
             FILLED:\n    \
             setp.ne.u32 %p, %is_split, 0;\n    @%p bra SPLIT;\n    \
             mov.u32 %slot, %gid;\n    bra TASK;\n\
             SPLIT:"
        );
        emit_index(out, "addr", "merges", "merge", RECORD_BYTES);
        let _ = writeln!(
            out,
            "    st.global.u32 [%addr + 0], %gid;\n    \
             st.global.u32 [%addr + 4], %slot;\n    \
             st.global.u32 [%addr + 8], %pieces;\n\
             TASK:\n    \
             min.u32 %len, %left, %max_len;"
        );
        emit_class_index(out, "addr", "len");
        let _ = writeln!(out, "    atom.global.add.u32 %at, [%addr], 1;");
        emit_index(out, "addr", "tasks", "at", RECORD_BYTES);
        let _ = writeln!(
            out,
            "    st.global.u32 [%addr + 0], %start;\n    \
             st.global.u32 [%addr + 4], %len;\n    \
             st.global.u32 [%addr + 8], %slot;\n    \
             add.u32 %start, %start, %len;\n    \
             add.u32 %slot, %slot, 1;\n    \
             sub.u32 %left, %left, %len;\n    \
             setp.ne.u32 %p, %left, 0;\n    @%p bra TASK;\n    ret;"
        );
    });
}

/// Adds up the points of task `%gid`. Threads past the last task do nothing.
fn emit_accumulate(out: &mut String) {
    let params = [
        ("bases", "u64"),
        ("tasks", "u64"),
        ("entries", "u64"),
        ("points", "u64"),
        ("totals", "u64"),
    ];
    let decls = format!(
        "{POINT_REGS}{XYZZ_TEMPS}    \
         .reg .u32 %count, %at, %left, %dst, %entry, %index;\n    \
         .reg .u64 %addr, %next;\n    .reg .pred %p, %phi;\n"
    );
    emit_entry(out, "msm_accumulate", &params, &decls, |out| {
        let _ = writeln!(
            out,
            "    ld.global.u32 %count, [%totals];\n    \
             setp.ge.u32 %p, %gid, %count;\n    @%p ret;"
        );
        emit_index(out, "addr", "tasks", "gid", RECORD_BYTES);
        let _ = writeln!(
            out,
            "    ld.global.u32 %at, [%addr + 0];\n    \
             ld.global.u32 %left, [%addr + 4];\n    \
             ld.global.u32 %dst, [%addr + 8];"
        );
        emit_index(out, "next", "entries", "at", 4);
        emit_xyzz_set_zero(out, "a");
        let _ = writeln!(
            out,
            "POINT:\n    \
             ld.global.u32 %entry, [%next];\n    \
             and.b32 %index, %entry, 0x{:08x};",
            (1u32 << POINT_BITS) - 1
        );
        emit_index(out, "addr", "bases", "index", BASE_BYTES);
        let _ = writeln!(
            out,
            "    and.b32 %index, %entry, 0x{:08x};\n    \
             setp.ne.u32 %phi, %index, 0;",
            1u32 << POINT_BITS
        );
        emit_fp_load(out, "global", "by", "addr", 48);
        let _ = writeln!(
            out,
            "    {{ .reg .u64 %x_;\n    selp.u64 %x_, 96, 0, %phi;\n    \
             add.u64 %addr, %addr, %x_;\n    }}"
        );
        emit_fp_load(out, "global", "bx", "addr", 0);
        let _ = writeln!(out, "    setp.lt.s32 %p, %entry, 0;");
        emit_fp_neg(out, "ta", "by");
        for i in 0..6 {
            let _ = writeln!(out, "    selp.u64 %by{i}, %ta{i}, %by{i}, %p;");
        }
        emit_xyzz_add_affine(out, "ACC", "a", "bx", "by");
        let _ = writeln!(
            out,
            "    add.u64 %next, %next, 4;\n    \
             sub.u32 %left, %left, 1;\n    \
             setp.ne.u32 %p, %left, 0;\n    @%p bra POINT;"
        );
        emit_index(out, "addr", "points", "dst", XYZZ);
        emit_xyzz_store(out, "global", "addr", 0, "a");
        let _ = writeln!(out, "    ret;");
    });
}

/// Adds up the task results of split bucket `%block`. Blocks past the last one
/// do nothing.
fn emit_merge(out: &mut String) {
    let params = [("points", "u64"), ("merges", "u64"), ("totals", "u64")];
    let decls = format!(
        "{POINT_REGS}{XYZZ_TEMPS}    .shared .align 8 .b8 sums[{}];\n    \
         .reg .u32 %count, %dst, %first, %slots, %at, %stride;\n    \
         .reg .u64 %addr, %base, %own;\n    .reg .pred %p;\n",
        32 * XYZZ
    );
    emit_entry(out, "msm_merge", &params, &decls, |out| {
        let _ = writeln!(out, "    mov.u64 %base, sums;");
        emit_index(out, "own", "base", "lane", XYZZ);
        let _ = writeln!(
            out,
            "    ld.global.u32 %count, [%totals + 4];\n    \
             setp.ge.u32 %p, %block, %count;\n    @%p ret;"
        );
        emit_index(out, "addr", "merges", "block", RECORD_BYTES);
        let _ = writeln!(
            out,
            "    ld.global.u32 %dst, [%addr + 0];\n    \
             ld.global.u32 %first, [%addr + 4];\n    \
             ld.global.u32 %slots, [%addr + 8];\n    \
             mov.u32 %at, %lane;"
        );
        emit_xyzz_set_zero(out, "a");
        let _ = writeln!(
            out,
            "SLOT:\n    \
             setp.ge.u32 %p, %at, %slots;\n    @%p bra TREE;"
        );
        let _ = writeln!(out, "    add.u32 %stride, %first, %at;");
        emit_index(out, "addr", "points", "stride", XYZZ);
        emit_xyzz_load(out, "global", "b", "addr", 0);
        emit_xyzz_add(out, "SLOTS", "a", "b", &CALLS);
        let _ = writeln!(
            out,
            "    add.u32 %at, %at, 32;\n    bra SLOT;\n\
             TREE:"
        );
        emit_xyzz_store(out, "shared", "own", 0, "a");
        let _ = writeln!(
            out,
            "    bar.sync 0;\n    mov.u32 %stride, 16;\n\
             LEVEL:\n    \
             setp.ge.u32 %p, %lane, %stride;\n    @%p bra IDLE;\n    \
             add.u32 %at, %lane, %stride;"
        );
        emit_index(out, "addr", "base", "at", XYZZ);
        emit_xyzz_load(out, "shared", "b", "addr", 0);
        emit_xyzz_add(out, "TREES", "a", "b", &CALLS);
        emit_xyzz_store(out, "shared", "own", 0, "a");
        let _ = writeln!(
            out,
            "IDLE:\n    \
             bar.sync 0;\n    shr.u32 %stride, %stride, 1;\n    \
             setp.ne.u32 %p, %stride, 0;\n    @%p bra LEVEL;\n    \
             setp.ne.u32 %p, %lane, 0;\n    @%p ret;"
        );
        emit_index(out, "addr", "points", "dst", XYZZ);
        emit_xyzz_store(out, "global", "addr", 0, "a");
        let _ = writeln!(out, "    ret;");
    });
}

/// Halves the bucket index range of every group.
///
/// Before step `j`, a group consists of `arrays = j + 1` arrays of `size`
/// points: the bucket sums `A`, and for each of the `j` lowest index bits the
/// partial sums of the buckets that have the bit set. Adding neighbours halves
/// all of them, and the odd elements of `A` start the array of bit `j`. This
/// takes two additions per bucket in total, like a running sum, but only one
/// per step in sequence.
fn emit_fold(out: &mut String) {
    let params = [
        ("src", "u64"),
        ("dst", "u64"),
        ("size", "u32"),
        ("arrays", "u32"),
        ("total", "u32"),
    ];
    let decls = format!(
        "{POINT_REGS}{XYZZ_TEMPS}    \
         .reg .u32 %next, %per_group, %group, %at, %array, %k;\n    \
         .reg .u64 %addr;\n    .reg .pred %p, %new;\n"
    );
    emit_entry(out, "msm_fold", &params, &decls, |out| {
        let _ = writeln!(
            out,
            "    setp.ge.u32 %p, %gid, %total;\n    @%p ret;\n    \
             shr.u32 %next, %size, 1;\n    \
             mad.lo.u32 %per_group, %arrays, %next, %next;\n    \
             div.u32 %group, %gid, %per_group;\n    \
             mul.lo.u32 %at, %group, %per_group;\n    \
             sub.u32 %at, %gid, %at;\n    \
             div.u32 %array, %at, %next;\n    \
             mul.lo.u32 %k, %array, %next;\n    sub.u32 %k, %at, %k;\n    \
             setp.eq.u32 %new, %array, %arrays;\n    \
             selp.u32 %array, 0, %array, %new;\n    \
             mad.lo.u32 %at, %group, %arrays, %array;\n    \
             shl.b32 %k, %k, 1;\n    \
             mad.lo.u32 %at, %at, %size, %k;"
        );
        emit_index(out, "addr", "src", "at", XYZZ);
        emit_xyzz_load(out, "global", "a", "addr", XYZZ);
        let _ = writeln!(out, "    @%new bra STORE;");
        emit_xyzz_load(out, "global", "b", "addr", 0);
        emit_xyzz_add(out, "FOLD", "a", "b", &INLINE);
        let _ = writeln!(out, "STORE:");
        emit_index(out, "addr", "dst", "gid", XYZZ);
        emit_xyzz_store(out, "global", "addr", 0, "a");
        let _ = writeln!(out, "    ret;");
    });
}

/// Writes table entries `(x, y, beta * x)` of `2^doublings` times the points at
/// `src`, which are `src_stride` bytes apart and start with `x, y`.
fn emit_extend_bases(out: &mut String) {
    let params = [
        ("src", "u64"),
        ("dst", "u64"),
        ("count", "u32"),
        ("src_stride", "u32"),
        ("doublings", "u32"),
    ];
    let decls = format!(
        "{POINT_REGS}{XYZZ_TEMPS}    .reg .u32 %left;\n    .reg .u64 %addr;\n    \
         .reg .pred %p;\n"
    );
    emit_entry(out, "msm_extend_bases", &params, &decls, |out| {
        let _ = writeln!(
            out,
            "    setp.ge.u32 %p, %gid, %count;\n    @%p ret;\n    \
             mul.wide.u32 %addr, %gid, %src_stride;\n    \
             add.u64 %addr, %addr, %src;"
        );
        emit_fp_load(out, "global", "ax", "addr", 0);
        emit_fp_load(out, "global", "ay", "addr", 48);
        let _ = writeln!(
            out,
            "    setp.eq.u32 %p, %doublings, 0;\n    @%p bra AFFINE;"
        );
        // The identity is `(0, 0)` and must stay so.
        emit_fp_is_zero(out, "pz0", "ax");
        emit_fp_is_zero(out, "pz1", "ay");
        let _ = writeln!(
            out,
            "    and.pred %p, %pz0, %pz1;\n    @%p bra AFFINE;\n    \
             mov.u32 %left, %doublings;"
        );
        emit_fp_set_one(out, "azz");
        emit_fp_set_one(out, "azzz");
        let _ = writeln!(out, "DOUBLE:");
        emit_xyzz_dbl(out, "DBL", "a", &CALLS);
        let _ = writeln!(
            out,
            "    sub.u32 %left, %left, 1;\n    \
             setp.ne.u32 %p, %left, 0;\n    @%p bra DOUBLE;"
        );
        // `1 / zz = (zz / zzz)^2` because `zz^3 = zzz^2`.
        emit_fp_pow(out, "INV", "bx", "azzz", &FP_P_MINUS_2);
        emit_fp_mul(out, "ay", "ay", "bx");
        emit_fp_mul(out, "bx", "bx", "azz");
        emit_fp_sqr(out, "bx", "bx");
        emit_fp_mul(out, "ax", "ax", "bx");
        let _ = writeln!(out, "AFFINE:");
        emit_set(out, "bx", &glv_beta().l);
        emit_fp_mul(out, "bx", "ax", "bx");
        emit_index(out, "addr", "dst", "gid", BASE_BYTES);
        emit_fp_store(out, "global", "addr", 0, "ax");
        emit_fp_store(out, "global", "addr", 48, "ay");
        emit_fp_store(out, "global", "addr", 96, "bx");
        let _ = writeln!(out, "    ret;");
    });
}
