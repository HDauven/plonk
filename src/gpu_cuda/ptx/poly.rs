// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! Kernels of the prover that work on whole polynomials.

use core::fmt::Write as _;

use super::{
    emit_entry, emit_fr_add, emit_fr_is_zero, emit_fr_load, emit_fr_mul,
    emit_fr_set_zero, emit_fr_store, emit_fr_sub, emit_index, emit_set,
};
use crate::fast_fr::FastFr;

/// Bytes of a scalar.
const FR: usize = 32;
/// Elements that one thread of a sweep handles.
pub(crate) const SWEEP_CHUNK: usize = 64;
/// Bytes of a sweep job: `src, carry, dst, x, len`.
pub(crate) const SWEEP_JOB_BYTES: usize = 64;
/// Bytes of a term of a linear combination: `src, len, scalar`.
pub(crate) const TERM_BYTES: usize = 48;

pub(super) fn emit_kernels(out: &mut String) {
    emit_gather_wires(out);
    emit_scatter(out);
    emit_blind(out);
    emit_permutation_factors(out);
    emit_permutation_products(out);
    for product in [true, false] {
        for scan in [false, true] {
            emit_sweep(out, product, scan);
        }
    }
    emit_split_quotient(out);
    emit_lincomb(out);
}

/// Emits a return for threads from `count` on.
fn emit_bound(out: &mut String, count: &str) {
    let _ = writeln!(out, "    setp.ge.u32 %p, %gid, %{count};\n    @%p ret;");
}

/// Emits `quot, rest = %gid / by, %gid % by`.
fn emit_split_index(out: &mut String, quot: &str, rest: &str, by: &str) {
    let _ = writeln!(
        out,
        "    div.u32 %{quot}, %gid, %{by};\n    \
         mul.lo.u32 %{rest}, %{quot}, %{by};\n    \
         sub.u32 %{rest}, %gid, %{rest};"
    );
}

/// Writes the evaluations of the 4 wires, `n` each, given the witnesses and 4
/// witness indices per row. Rows from `row_count` on are zero.
fn emit_gather_wires(out: &mut String) {
    let params = [
        ("witnesses", "u64"),
        ("rows", "u64"),
        ("out", "u64"),
        ("row_count", "u32"),
        ("n", "u32"),
        ("total", "u32"),
    ];
    let decls = "    .reg .u32 %wire, %row, %at;\n    \
         .reg .u64 %addr, %v<4>;\n    .reg .pred %p;\n";
    emit_entry(out, "prover_gather_wires", &params, decls, |out| {
        emit_bound(out, "total");
        emit_split_index(out, "wire", "row", "n");
        emit_fr_set_zero(out, "v");
        let _ = writeln!(
            out,
            "    setp.ge.u32 %p, %row, %row_count;\n    @%p bra STORE;\n    \
             shl.b32 %row, %row, 2;\n    add.u32 %row, %row, %wire;"
        );
        emit_index(out, "addr", "rows", "row", 4);
        let _ = writeln!(out, "    ld.global.u32 %at, [%addr];");
        emit_index(out, "addr", "witnesses", "at", FR);
        emit_fr_load(out, "global", "v", "addr", 0);
        let _ = writeln!(out, "STORE:");
        emit_index(out, "addr", "out", "gid", FR);
        emit_fr_store(out, "global", "addr", 0, "v");
        let _ = writeln!(out, "    ret;");
    });
}

/// Writes `values[i]` to `out[indices[i]]`.
fn emit_scatter(out: &mut String) {
    let params = [
        ("values", "u64"),
        ("indices", "u64"),
        ("out", "u64"),
        ("total", "u32"),
    ];
    let decls = "    .reg .u32 %at;\n    .reg .u64 %addr, %v<4>;\n    \
         .reg .pred %p;\n";
    emit_entry(out, "prover_scatter", &params, decls, |out| {
        emit_bound(out, "total");
        emit_index(out, "addr", "values", "gid", FR);
        emit_fr_load(out, "global", "v", "addr", 0);
        emit_index(out, "addr", "indices", "gid", 4);
        let _ = writeln!(out, "    ld.global.u32 %at, [%addr];");
        emit_index(out, "addr", "out", "at", FR);
        emit_fr_store(out, "global", "addr", 0, "v");
        let _ = writeln!(out, "    ret;");
    });
}

/// Adds `b(X) * (X^n - 1)` to polynomials of degree below `n`. Each takes
/// `stride` elements, and its `b` has `stride - n` coefficients.
fn emit_blind(out: &mut String) {
    let params = [
        ("coeffs", "u64"),
        ("blinders", "u64"),
        ("n", "u32"),
        ("stride", "u32"),
        ("total", "u32"),
    ];
    let decls = "    .reg .u32 %tail, %poly, %j, %at;\n    \
         .reg .u64 %addr, %v<4>, %b<4>;\n    .reg .pred %p;\n";
    emit_entry(out, "prover_blind", &params, decls, |out| {
        emit_bound(out, "total");
        let _ = writeln!(out, "    sub.u32 %tail, %stride, %n;");
        emit_split_index(out, "poly", "j", "tail");
        emit_index(out, "addr", "blinders", "gid", FR);
        emit_fr_load(out, "global", "b", "addr", 0);
        let _ = writeln!(out, "    mad.lo.u32 %at, %poly, %stride, %j;");
        emit_index(out, "addr", "coeffs", "at", FR);
        emit_fr_load(out, "global", "v", "addr", 0);
        emit_fr_sub(out, "v", "v", "b");
        emit_fr_store(out, "global", "addr", 0, "v");
        let _ = writeln!(out, "    add.u32 %at, %at, %n;");
        emit_index(out, "addr", "coeffs", "at", FR);
        emit_fr_store(out, "global", "addr", 0, "b");
        let _ = writeln!(out, "    ret;");
    });
}

/// Writes row `i`'s factor `prod_j (w_j + beta * k_j * omega^i + gamma)` to
/// `numerators[i]` and `prod_j (w_j + beta * sigma_j + gamma)` to
/// `denominators[n - 1 - i]`. `constants` holds `beta * k_j` for the 4 wires
/// and `gamma`, and `k_0 = 1`.
fn emit_permutation_factors(out: &mut String) {
    let params = [
        ("wires", "u64"),
        ("sigmas", "u64"),
        ("roots", "u64"),
        ("constants", "u64"),
        ("numerators", "u64"),
        ("denominators", "u64"),
        ("n", "u32"),
    ];
    let decls = "    .reg .u32 %half, %at;\n    \
         .reg .u64 %addr, %root<4>, %beta<4>, %c<4>, %w<4>, %v<4>;\n    \
         .reg .u64 %num<4>, %den<4>, %zero<4>;\n    .reg .pred %p;\n";
    emit_entry(out, "prover_permutation_factors", &params, decls, |out| {
        emit_bound(out, "n");
        // The table has `omega^i` for the first half, and
        // `omega^(i + n / 2) = -omega^i`.
        let _ = writeln!(
            out,
            "    shr.u32 %half, %n, 1;\n    sub.u32 %at, %half, 1;\n    \
             and.b32 %at, %gid, %at;"
        );
        emit_index(out, "addr", "roots", "at", FR);
        emit_fr_load(out, "global", "root", "addr", 0);
        let _ = writeln!(
            out,
            "    setp.lt.u32 %p, %gid, %half;\n    @%p bra ROOT;"
        );
        emit_fr_set_zero(out, "zero");
        emit_fr_sub(out, "root", "zero", "root");
        let _ = writeln!(out, "ROOT:");
        emit_fr_load(out, "global", "beta", "constants", 0);
        for wire in 0..4 {
            let _ = writeln!(out, "    mad.lo.u32 %at, %n, {wire}, %gid;");
            emit_index(out, "addr", "wires", "at", FR);
            emit_fr_load(out, "global", "w", "addr", 0);
            emit_fr_load(out, "global", "c", "constants", 4 * FR);
            emit_fr_add(out, "w", "w", "c");
            emit_fr_load(out, "global", "c", "constants", wire * FR);
            emit_fr_mul(out, "c", "c", "root");
            emit_fr_add(out, "c", "c", "w");
            emit_index(out, "addr", "sigmas", "at", FR);
            emit_fr_load(out, "global", "v", "addr", 0);
            emit_fr_mul(out, "v", "v", "beta");
            emit_fr_add(out, "v", "v", "w");
            if wire == 0 {
                for i in 0..4 {
                    let _ = writeln!(
                        out,
                        "    mov.u64 %num{i}, %c{i};\n    \
                         mov.u64 %den{i}, %v{i};"
                    );
                }
            } else {
                emit_fr_mul(out, "num", "num", "c");
                emit_fr_mul(out, "den", "den", "v");
            }
        }
        emit_index(out, "addr", "numerators", "gid", FR);
        emit_fr_store(out, "global", "addr", 0, "num");
        let _ = writeln!(
            out,
            "    sub.u32 %at, %n, 1;\n    sub.u32 %at, %at, %gid;"
        );
        emit_index(out, "addr", "denominators", "at", FR);
        emit_fr_store(out, "global", "addr", 0, "den");
        let _ = writeln!(out, "    ret;");
    });
}

/// Writes the products of the first `i` ratios. `numerators` and `denominators`
/// hold the products of all elements before each one, and `inverse` the inverse
/// of the product of all denominators.
fn emit_permutation_products(out: &mut String) {
    let params = [
        ("numerators", "u64"),
        ("denominators", "u64"),
        ("inverse", "u64"),
        ("out", "u64"),
        ("n", "u32"),
    ];
    let decls = "    .reg .u32 %at;\n    .reg .u64 %addr, %v<4>, %f<4>;\n    \
         .reg .pred %p;\n";
    emit_entry(out, "prover_permutation_products", &params, decls, |out| {
        emit_bound(out, "n");
        emit_set(out, "v", &FastFr::ONE.0);
        let _ =
            writeln!(out, "    setp.eq.u32 %p, %gid, 0;\n    @%p bra STORE;");
        // The denominators are in reverse order, so the product before element
        // `n - i` is the one of rows `i..n`.
        let _ = writeln!(out, "    sub.u32 %at, %n, %gid;");
        emit_index(out, "addr", "denominators", "at", FR);
        emit_fr_load(out, "global", "v", "addr", 0);
        emit_fr_load(out, "global", "f", "inverse", 0);
        emit_fr_mul(out, "v", "v", "f");
        emit_index(out, "addr", "numerators", "gid", FR);
        emit_fr_load(out, "global", "f", "addr", 0);
        emit_fr_mul(out, "v", "v", "f");
        let _ = writeln!(out, "STORE:");
        emit_index(out, "addr", "out", "gid", FR);
        emit_fr_store(out, "global", "addr", 0, "v");
        let _ = writeln!(out, "    ret;");
    });
}

/// Folds or scans arrays, one thread per chunk of [`SWEEP_CHUNK`] elements.
///
/// The accumulator goes up through a chunk with `acc = acc * v` for a product,
/// and down with `acc = acc * x + v` for a polynomial. It starts from the
/// neutral element, or from `carry[chunk]` if there is a carry.
///
/// A fold writes the final accumulator to `dst[chunk]`. A scan writes the
/// accumulator before each element to the element's place in `dst`, which may
/// be `src`. So a scan of the folded chunks gives the carries for a scan of the
/// elements.
fn emit_sweep(out: &mut String, product: bool, scan: bool) {
    let name = format!(
        "prover_{}_{}",
        if scan { "scan" } else { "fold" },
        if product { "product" } else { "horner" }
    );
    let params = [("jobs", "u64"), ("chunks", "u32"), ("total", "u32")];
    let decls = "    .reg .u32 %job, %chunk, %start, %left, %len, %at;\n    \
         .reg .u64 %addr, %src, %carry, %dst;\n    \
         .reg .u64 %acc<4>, %x<4>, %v<4>;\n    .reg .pred %p;\n";
    emit_entry(out, &name, &params, decls, |out| {
        emit_bound(out, "total");
        emit_split_index(out, "job", "chunk", "chunks");
        emit_index(out, "addr", "jobs", "job", SWEEP_JOB_BYTES);
        let _ = writeln!(
            out,
            "    ld.global.u32 %len, [%addr + 56];\n    \
             mul.lo.u32 %start, %chunk, {SWEEP_CHUNK};\n    \
             setp.ge.u32 %p, %start, %len;\n    @%p ret;\n    \
             sub.u32 %left, %len, %start;\n    \
             min.u32 %left, %left, {SWEEP_CHUNK};\n    \
             ld.global.u64 %src, [%addr + 0];\n    \
             ld.global.u64 %carry, [%addr + 8];\n    \
             ld.global.u64 %dst, [%addr + 16];"
        );
        if !product {
            emit_fr_load(out, "global", "x", "addr", 24);
        }
        let neutral = if product { FastFr::ONE } else { FastFr::ZERO };
        emit_set(out, "acc", &neutral.0);
        let _ = writeln!(
            out,
            "    setp.eq.u64 %p, %carry, 0;\n    @%p bra STARTED;"
        );
        emit_index(out, "addr", "carry", "chunk", FR);
        emit_fr_load(out, "global", "acc", "addr", 0);
        let _ = writeln!(out, "STARTED:\n    mov.u32 %at, %start;");
        if !product {
            let _ = writeln!(
                out,
                "    add.u32 %at, %at, %left;\n    sub.u32 %at, %at, 1;"
            );
        }
        let _ = writeln!(out, "ELEMENT:");
        emit_index(out, "addr", "src", "at", FR);
        emit_fr_load(out, "global", "v", "addr", 0);
        if scan {
            emit_index(out, "addr", "dst", "at", FR);
            emit_fr_store(out, "global", "addr", 0, "acc");
        }
        if product {
            emit_fr_mul(out, "acc", "acc", "v");
        } else {
            emit_fr_mul(out, "acc", "acc", "x");
            emit_fr_add(out, "acc", "acc", "v");
        }
        let _ = writeln!(
            out,
            "    {}.u32 %at, %at, 1;\n    \
             sub.u32 %left, %left, 1;\n    \
             setp.ne.u32 %p, %left, 0;\n    @%p bra ELEMENT;",
            if product { "add" } else { "sub" }
        );
        if !scan {
            emit_index(out, "addr", "dst", "chunk", FR);
            emit_fr_store(out, "global", "addr", 0, "acc");
        }
        let _ = writeln!(out, "    ret;");
    });
}

/// Splits the `4 * n` coefficients at `src`, and the `stride - n` after them,
/// into 4 polynomials of `stride` elements each:
///
/// - `t_0 + b_0 * X^n`
/// - `t_1 - b_0 + b_1 * X^n`
/// - `t_2 - b_1 + b_2 * X^n`
/// - `t_3 - b_2`, with the remaining coefficients
///
/// Sets bit 1 of `flags` if the last one has a nonzero coefficient from `limit`
/// on.
fn emit_split_quotient(out: &mut String) {
    let params = [
        ("src", "u64"),
        ("dst", "u64"),
        ("blinders", "u64"),
        ("flags", "u64"),
        ("n", "u32"),
        ("stride", "u32"),
        ("limit", "u32"),
        ("total", "u32"),
    ];
    let decls = "    .reg .u32 %poly, %i, %at;\n    \
         .reg .u64 %addr, %v<4>, %b<4>;\n    .reg .pred %p, %q;\n";
    emit_entry(out, "prover_split_quotient", &params, decls, |out| {
        emit_bound(out, "total");
        emit_split_index(out, "poly", "i", "stride");
        // The high part of all but the last one is only a blinder.
        let _ = writeln!(
            out,
            "    setp.lt.u32 %p, %i, %n;\n    setp.eq.u32 %q, %poly, 3;\n    \
             or.pred %p, %p, %q;\n    @%p bra COEFFICIENT;"
        );
        emit_fr_set_zero(out, "v");
        let _ =
            writeln!(out, "    setp.ne.u32 %p, %i, %n;\n    @%p bra STORE;");
        emit_index(out, "addr", "blinders", "poly", FR);
        emit_fr_load(out, "global", "v", "addr", 0);
        let _ = writeln!(
            out,
            "    bra STORE;\n\
             COEFFICIENT:\n    \
             mad.lo.u32 %at, %poly, %n, %i;"
        );
        emit_index(out, "addr", "src", "at", FR);
        emit_fr_load(out, "global", "v", "addr", 0);
        let _ =
            writeln!(out, "    setp.lt.u32 %p, %i, %limit;\n    @%p bra FITS;");
        emit_fr_is_zero(out, "p", "v");
        let _ = writeln!(
            out,
            "    @%p bra FITS;\n    atom.global.or.b32 %at, [%flags], 2;\n\
             FITS:\n    \
             setp.ne.u32 %p, %i, 0;\n    @%p bra STORE;\n    \
             setp.eq.u32 %p, %poly, 0;\n    @%p bra STORE;\n    \
             sub.u32 %at, %poly, 1;"
        );
        emit_index(out, "addr", "blinders", "at", FR);
        emit_fr_load(out, "global", "b", "addr", 0);
        emit_fr_sub(out, "v", "v", "b");
        let _ = writeln!(out, "STORE:");
        emit_index(out, "addr", "dst", "gid", FR);
        emit_fr_store(out, "global", "addr", 0, "v");
        let _ = writeln!(out, "    ret;");
    });
}

/// Adds up polynomials times scalars. Polynomials end at their `len`.
fn emit_lincomb(out: &mut String) {
    let params = [
        ("terms", "u64"),
        ("out", "u64"),
        ("count", "u32"),
        ("total", "u32"),
    ];
    let decls = "    .reg .u32 %left, %len;\n    .reg .u64 %addr, %src;\n    \
         .reg .u64 %sum<4>, %v<4>, %c<4>;\n    .reg .pred %p;\n";
    emit_entry(out, "prover_lincomb", &params, decls, |out| {
        emit_bound(out, "total");
        emit_fr_set_zero(out, "sum");
        let _ = writeln!(
            out,
            "    mov.u32 %left, %count;\n\
             TERM:\n    \
             ld.global.u64 %src, [%terms + 0];\n    \
             ld.global.u32 %len, [%terms + 8];\n    \
             setp.ge.u32 %p, %gid, %len;\n    @%p bra NEXT;"
        );
        emit_index(out, "addr", "src", "gid", FR);
        emit_fr_load(out, "global", "v", "addr", 0);
        emit_fr_load(out, "global", "c", "terms", 16);
        emit_fr_mul(out, "v", "v", "c");
        emit_fr_add(out, "sum", "sum", "v");
        let _ = writeln!(
            out,
            "NEXT:\n    \
             add.u64 %terms, %terms, {TERM_BYTES};\n    \
             sub.u32 %left, %left, 1;\n    \
             setp.ne.u32 %p, %left, 0;\n    @%p bra TERM;"
        );
        emit_index(out, "addr", "out", "gid", FR);
        emit_fr_store(out, "global", "addr", 0, "sum");
        let _ = writeln!(out, "    ret;");
    });
}
