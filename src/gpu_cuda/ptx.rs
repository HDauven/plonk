// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! Generates the PTX of all kernels: `Fp` (384 bits) and `Fr` (256 bits)
//! arithmetic in Montgomery form, G1 formulas in XYZZ coordinates, MSMs,
//! transforms, the quotient polynomial and point decoding.
//!
//! Targets `sm_70`, which the driver compiles for every GPU from Volta on. The
//! kernels keep all values in registers and need no stack.

mod decode;
pub(crate) mod msm;
pub(crate) mod poly;
#[cfg(test)]
mod tests;

use core::fmt::Write as _;
use core::ops::Range;

/// BLS12-381 base field modulus `p` (little-endian `[u64; 6]`).
pub(crate) const FP_P: [u64; 6] = [
    0xb9fe_ffff_ffff_aaab,
    0x1eab_fffe_b153_ffff,
    0x6730_d2a0_f6b0_f624,
    0x6477_4b84_f385_12bf,
    0x4b1b_a7b6_434b_acd7,
    0x1a01_11ea_397f_e69a,
];

/// `1` in BLS12-381 `Fp` Montgomery form (`2^384 mod p`).
pub(crate) const FP_ONE_MONT: [u64; 6] = [
    0x7609_0000_0002_fffd,
    0xebf4_000b_c40c_0002,
    0x5f48_9857_53c7_58ba,
    0x77ce_5853_7052_5745,
    0x5c07_1a97_a256_ec6d,
    0x15f6_5ec3_fa80_e493,
];

/// `p - 2`, the exponent that inverts.
const FP_P_MINUS_2: [u64; 6] =
    [FP_P[0] - 2, FP_P[1], FP_P[2], FP_P[3], FP_P[4], FP_P[5]];

/// `floor(p / 2^bits)` for `0 < bits < 64`.
const fn fp_p_shifted(bits: u32) -> [u64; 6] {
    let mut limbs = FP_P;
    let mut i = 0;
    while i < 5 {
        limbs[i] = FP_P[i] >> bits | FP_P[i + 1] << (64 - bits);
        i += 1;
    }
    limbs[5] >>= bits;
    limbs
}

/// BLS12-381 scalar field modulus `r` (little-endian `[u64; 4]`).
pub(crate) const FR_R: [u64; 4] = crate::fast_fr::MODULUS;

const HEADER: &str = ".version 7.5\n.target sm_70\n.address_size 64\n\n";

/// Emits `ld` of the 64-bit registers `dst0..dst{limbs}`.
fn emit_load(
    out: &mut String,
    limbs: usize,
    space: &str,
    dst: &str,
    ptr: &str,
    off: usize,
) {
    for i in 0..limbs {
        let at = off + i * 8;
        let _ = writeln!(out, "    ld.{space}.u64 %{dst}{i}, [%{ptr} + {at}];");
    }
}

/// Emits `st` of the 64-bit registers `src0..src{limbs}`.
fn emit_store(
    out: &mut String,
    limbs: usize,
    space: &str,
    ptr: &str,
    off: usize,
    src: &str,
) {
    for i in 0..limbs {
        let at = off + i * 8;
        let _ = writeln!(out, "    st.{space}.u64 [%{ptr} + {at}], %{src}{i};");
    }
}

/// Suffixes that make instruction `i` of `n` part of one carry chain.
fn chain(i: usize, n: usize) -> (&'static str, &'static str) {
    (
        if i == 0 { "" } else { "c" },
        if i + 1 == n { "" } else { ".cc" },
    )
}

/// Emits `dst = (a + b) mod p` for reduced operands. Operands may alias.
fn emit_mod_add(out: &mut String, p: &[u64], dst: &str, a: &str, b: &str) {
    let n = p.len();
    let _ = writeln!(
        out,
        "    {{ .reg .u64 %t_<{n}>, %s_<{n}>, %br_; .reg .pred %ge_;"
    );
    for i in 0..n {
        let (c, cc) = chain(i, n);
        let _ = writeln!(out, "    add{c}{cc}.u64 %t_{i}, %{a}{i}, %{b}{i};");
    }
    emit_reduce_once(out, p, dst);
    let _ = writeln!(out, "    }}");
}

/// Emits `dst = %t_ mod p` for `%t_ < 2p`, using `%s_`, `%br_` and `%ge_`.
fn emit_reduce_once(out: &mut String, p: &[u64], dst: &str) {
    for (i, limb) in p.iter().enumerate() {
        let c = chain(i, p.len()).0;
        let _ =
            writeln!(out, "    sub{c}.cc.u64 %s_{i}, %t_{i}, 0x{limb:016x};");
    }
    let _ = writeln!(
        out,
        "    subc.u64 %br_, 0, 0;\n    setp.eq.u64 %ge_, %br_, 0;"
    );
    for i in 0..p.len() {
        let _ = writeln!(out, "    selp.u64 %{dst}{i}, %s_{i}, %t_{i}, %ge_;");
    }
}

/// Emits `dst = (a - b) mod p` for reduced operands. Operands may alias.
fn emit_mod_sub(out: &mut String, p: &[u64], dst: &str, a: &str, b: &str) {
    let n = p.len();
    let _ = writeln!(
        out,
        "    {{ .reg .u64 %t_<{n}>, %br_, %m_<{n}>; .reg .pred %ge_;"
    );
    for i in 0..n {
        let c = chain(i, n).0;
        let _ = writeln!(out, "    sub{c}.cc.u64 %t_{i}, %{a}{i}, %{b}{i};");
    }
    let _ = writeln!(out, "    subc.u64 %br_, 0, 0;");
    for (i, limb) in p.iter().enumerate() {
        let _ = writeln!(out, "    and.b64 %m_{i}, %br_, 0x{limb:016x};");
    }
    for i in 0..n {
        let (c, cc) = chain(i, n);
        let _ = writeln!(out, "    add{c}{cc}.u64 %{dst}{i}, %t_{i}, %m_{i};");
    }
    let _ = writeln!(out, "    }}");
}

/// The 32-bit words of `p`, and `-p^-1 mod 2^32`.
fn mont_words(p: &[u64]) -> (Vec<u32>, u32) {
    let words: Vec<u32> = p
        .iter()
        .flat_map(|limb| [*limb as u32, (*limb >> 32) as u32])
        .collect();
    // Newton iteration.
    let mut inv = 1u32;
    for _ in 0..5 {
        inv = inv.wrapping_mul(2u32.wrapping_sub(words[0].wrapping_mul(inv)));
    }
    (words, inv.wrapping_neg())
}

/// Emits the split of the limbs `src` into 32-bit words.
fn emit_split(out: &mut String, limbs: usize, words: &str, src: &str) {
    for i in 0..limbs {
        let (lo, hi) = (2 * i, 2 * i + 1);
        let _ = writeln!(
            out,
            "    mov.b64 {{%{words}{lo}, %{words}{hi}}}, %{src}{i};"
        );
    }
}

/// Emits `acc[i..] = x * y(i) + addend(i..)` over every second word `i` of
/// `words` as one carry chain. A product has two words, so the row covers all
/// words from the first to the last one. `carry_in` adds the carry flag to it,
/// and `carry_out` leaves its carry in the flag.
fn emit_row(
    out: &mut String,
    acc: &str,
    words: Range<usize>,
    (x, y): (&str, impl Fn(usize) -> String),
    addend: impl Fn(usize) -> String,
    (carry_in, carry_out): (bool, bool),
) {
    for i in words.clone().step_by(2) {
        let c = if i > words.start || carry_in { "c" } else { "" };
        let cc = if i + 2 < words.end || carry_out {
            ".cc"
        } else {
            ""
        };
        let y = y(i);
        let _ = writeln!(
            out,
            "    mad{c}.lo.cc.u32 {acc}{i}, {x}, {y}, {};\n    \
             madc.hi{cc}.u32 {acc}{}, {x}, {y}, {};",
            addend(i),
            i + 1,
            addend(i + 1)
        );
    }
}

/// Emits the part of a Montgomery round that clears the lowest word of the
/// columns: adds `q * p` with `q = -even[0] / p mod 2^32`. The odd column
/// becomes `odd_addend` plus its products.
fn emit_clear_word(
    out: &mut String,
    (p, inv): (&[u32], u32),
    (even, odd): (&str, &str),
    odd_addend: impl Fn(usize) -> String,
    carry_in: bool,
) {
    let n = p.len();
    let _ = writeln!(out, "    mul.lo.u32 %q_, {even}0, 0x{inv:08x};");
    let y = |i: usize| format!("0x{:08x}", p[i]);
    let odd_row = ("%q_", |i| y(i + 1));
    emit_row(out, odd, 0..n, odd_row, odd_addend, (carry_in, false));
    let even_addend = |i| format!("{even}{i}");
    emit_row(out, even, 0..n, ("%q_", y), even_addend, (false, true));
    let _ = writeln!(out, "    addc.u32 {odd}{0}, {odd}{0}, 0;", n - 1);
}

/// Emits `dst = (sum of a * b) * R^-1 mod p` over the pairs `(a, b)` of
/// `products`, with `R = 2^(64 * p.len())`. The sum has to be below `R * p`,
/// and the sum of the `a` below `R - p`. Operands may alias.
///
/// Works on 32-bit words. Products with even and odd word offsets accumulate in
/// separate columns, so each `lo`/`hi` pair lands on two adjacent words and the
/// driver merges it into one wide multiply-add with carry. Each round adds
/// `a * b[w]` and one multiple of `p` that clears the lowest word, then the two
/// columns swap roles because the lowest word is dropped.
fn emit_mont_dot(out: &mut String, p: &[u64], dst: &str, products: &[Factors]) {
    let (words, inv) = mont_words(p);
    let n = words.len();
    let _ = writeln!(
        out,
        "    {{ .reg .u32 %e_<{n}>, %o_<{n}>, %q_;\n    \
         .reg .u64 %t_<{0}>, %s_<{0}>, %br_; .reg .pred %ge_;",
        p.len()
    );
    for (k, (a, b)) in products.iter().enumerate() {
        let _ = writeln!(out, "    .reg .u32 %a{k}_<{n}>, %b{k}_<{n}>;");
        emit_split(out, p.len(), &format!("a{k}_"), a);
        emit_split(out, p.len(), &format!("b{k}_"), b);
    }

    let (mut even, mut odd) = ("%e_", "%o_");
    for w in 0..n {
        if w > 0 {
            // Drop the cleared lowest word: the old odd column becomes the even
            // one, and the old even column moves down by two words.
            (even, odd) = (odd, even);
            let _ = writeln!(out, "    add.cc.u32 {even}0, {even}0, {odd}1;");
        }
        for k in 0..products.len() {
            let b = format!("%b{k}_{w}");
            let a = |i: usize| format!("%a{k}_{i}");
            if (w, k) == (0, 0) {
                for i in (0..n).step_by(2) {
                    let (a0, a1, next) = (a(i), a(i + 1), i + 1);
                    let _ = writeln!(
                        out,
                        "    mul.lo.u32 {even}{i}, {a0}, {b};\n    \
                         mul.hi.u32 {even}{next}, {a0}, {b};\n    \
                         mul.lo.u32 {odd}{i}, {a1}, {b};\n    \
                         mul.hi.u32 {odd}{next}, {a1}, {b};"
                    );
                }
                continue;
            }
            let down = if k == 0 { 2 } else { 0 };
            let odd_row = (b.as_str(), |i| a(i + 1));
            let odd_addend = |i| word_or_zero(odd, i + down, n);
            emit_row(out, odd, 0..n, odd_row, odd_addend, (k == 0, false));
            let even_addend = |i| format!("{even}{i}");
            emit_row(out, even, 0..n, (&b, a), even_addend, (false, true));
            let _ = writeln!(out, "    addc.u32 {odd}{0}, {odd}{0}, 0;", n - 1);
        }
        let odd_addend = |i| format!("{odd}{i}");
        emit_clear_word(out, (&words, inv), (even, odd), odd_addend, false);
    }
    emit_merge_columns(out, n, even, odd);
    emit_join_and_reduce(out, p, dst, odd);
    let _ = writeln!(out, "    }}");
}

/// Emits `dst = a^2 * R^-1 mod p` for `a < 2^(64 * p.len() - 1)` and
/// `a^2 < R * p`. `dst` may alias `a`.
///
/// Computes the whole square first, which needs about half the products because
/// row `i` multiplies `a[i]` by `a[i]` and by twice the words above it. Then
/// clears the low half as [`emit_mont_dot`] does.
fn emit_mont_sqr(out: &mut String, p: &[u64], dst: &str, a: &str) {
    let (words, inv) = mont_words(p);
    let n = words.len();
    let _ = writeln!(
        out,
        "    {{ .reg .u32 %a_<{n}>, %d_<{n}>, %f_<{n}>, %q_;\n    \
         .reg .u32 %e_<{0}>, %o_<{0}>;\n    \
         .reg .u64 %t_<{1}>, %s_<{1}>, %br_; .reg .pred %ge_;",
        2 * n,
        p.len()
    );
    emit_split(out, p.len(), "a_", a);
    // `d = 2 * a`, and `f[i]` is `d[i]` without the bit from `a[i - 1]`.
    for i in 1..n {
        let _ = writeln!(
            out,
            "    shl.b32 %f_{i}, %a_{i}, 1;\n    \
             shf.l.clamp.b32 %d_{i}, %a_{}, %a_{i}, 1;",
            i - 1
        );
    }

    // The products of row `i` start at word `2 * i` and end below `n + i + 1`.
    // Even word offsets go to `e`, odd ones to `o`.
    let mut len = [0; 2];
    for i in 0..n {
        for (parity, acc) in ["%e_", "%o_"].into_iter().enumerate() {
            let start = 2 * i + parity;
            let end = start + (n + i - start).next_multiple_of(2);
            if start >= n + i {
                continue;
            }
            let y = |at: usize| match at - 2 * i {
                0 => format!("%a_{i}"),
                1 => format!("%f_{}", i + 1),
                _ => format!("%d_{}", at - i),
            };
            let x = format!("%a_{i}");
            let addend = |at| word_or_zero(acc, at, len[parity]);
            // Without an addend in its last word the row has no carry.
            let carry_out = end < 2 * n && len[parity] >= end;
            emit_row(out, acc, start..end, (&x, y), addend, (false, carry_out));
            if carry_out {
                let top = word_or_zero(acc, end, len[parity]);
                let _ = writeln!(out, "    addc.u32 {acc}{end}, {top}, 0;");
            }
            len[parity] = len[parity].max(end + usize::from(carry_out));
        }
    }
    for i in 1..2 * n {
        let (c, cc) = (chain(i - 1, 2 * n).0, chain(i, 2 * n).1);
        let [e, o] = [("%e_", 0), ("%o_", 1)]
            .map(|(acc, parity)| word_or_zero(acc, i, len[parity]));
        let _ = writeln!(out, "    add{c}{cc}.u32 %e_{i}, {e}, {o};");
    }

    let (mut even, mut odd) = ("%e_", "%o_");
    for w in 0..n {
        if w > 0 {
            (even, odd) = (odd, even);
            let _ = writeln!(out, "    add.cc.u32 {even}0, {even}0, {odd}1;");
        }
        let odd_addend = |i| match w {
            0 => "0".into(),
            _ => word_or_zero(odd, i + 2, n),
        };
        emit_clear_word(out, (&words, inv), (even, odd), odd_addend, w > 0);
    }
    emit_merge_columns(out, n, even, odd);
    for i in 0..n {
        let (c, cc) = chain(i, n);
        let _ = writeln!(
            out,
            "    add{c}{cc}.u32 {odd}{i}, {odd}{i}, %e_{};",
            n + i
        );
    }
    emit_join_and_reduce(out, p, dst, odd);
    let _ = writeln!(out, "    }}");
}

/// Word `i` of a register array with `len` words, or 0 above its end.
fn word_or_zero(array: &str, i: usize, len: usize) -> String {
    if i < len {
        format!("{array}{i}")
    } else {
        "0".into()
    }
}

/// Emits the sum of both columns without the cleared lowest word into `odd`.
fn emit_merge_columns(out: &mut String, n: usize, even: &str, odd: &str) {
    for i in 0..n {
        let (c, cc) = chain(i, n);
        let high = word_or_zero(even, i + 1, n);
        let _ = writeln!(out, "    add{c}{cc}.u32 {odd}{i}, {odd}{i}, {high};");
    }
}

/// Emits `dst = words mod p` for `words < 2p`, using the registers of
/// [`emit_reduce_once`].
fn emit_join_and_reduce(out: &mut String, p: &[u64], dst: &str, words: &str) {
    for i in 0..p.len() {
        let (lo, hi) = (2 * i, 2 * i + 1);
        let _ =
            writeln!(out, "    mov.b64 %t_{i}, {{{words}{lo}, {words}{hi}}};");
    }
    emit_reduce_once(out, p, dst);
}

fn emit_fp_load(
    out: &mut String,
    space: &str,
    dst: &str,
    ptr: &str,
    off: usize,
) {
    emit_load(out, 6, space, dst, ptr, off);
}

fn emit_fp_store(
    out: &mut String,
    space: &str,
    ptr: &str,
    off: usize,
    src: &str,
) {
    emit_store(out, 6, space, ptr, off, src);
}

/// Emits `dst = limbs`.
fn emit_set(out: &mut String, dst: &str, limbs: &[u64]) {
    for (i, limb) in limbs.iter().enumerate() {
        let _ = writeln!(out, "    mov.u64 %{dst}{i}, 0x{limb:016x};");
    }
}

/// Emits `pred = (a == 0)`.
fn emit_is_zero(out: &mut String, limbs: usize, pred: &str, a: &str) {
    let _ = writeln!(
        out,
        "    {{ .reg .u64 %or_;\n    or.b64 %or_, %{a}0, %{a}1;"
    );
    for i in 2..limbs {
        let _ = writeln!(out, "    or.b64 %or_, %or_, %{a}{i};");
    }
    let _ = writeln!(out, "    setp.eq.u64 %{pred}, %or_, 0;\n    }}");
}

/// Emits `pred = (a == b)`.
fn emit_fp_eq(out: &mut String, pred: &str, a: &str, b: &str) {
    let _ = writeln!(out, "    {{ .reg .u64 %x_<6>;");
    for i in 0..6 {
        let _ = writeln!(out, "    xor.b64 %x_{i}, %{a}{i}, %{b}{i};");
    }
    emit_is_zero(out, 6, pred, "x_");
    let _ = writeln!(out, "    }}");
}

/// Emits `pred = (a < b)` on the limbs as integers.
fn emit_fp_lt(out: &mut String, pred: &str, a: &str, b: &str) {
    let _ = writeln!(out, "    {{ .reg .u64 %x_;");
    for i in 0..6 {
        let c = chain(i, 6).0;
        let _ = writeln!(out, "    sub{c}.cc.u64 %x_, %{a}{i}, %{b}{i};");
    }
    let _ = writeln!(
        out,
        "    subc.u64 %x_, 0, 0;\n    setp.ne.u64 %{pred}, %x_, 0;\n    }}"
    );
}

fn emit_fp_copy(out: &mut String, dst: &str, src: &str) {
    for i in 0..6 {
        let _ = writeln!(out, "    mov.u64 %{dst}{i}, %{src}{i};");
    }
}

fn emit_fp_set_zero(out: &mut String, dst: &str) {
    emit_set(out, dst, &[0; 6]);
}

fn emit_fp_set_one(out: &mut String, dst: &str) {
    emit_set(out, dst, &FP_ONE_MONT);
}

fn emit_fp_is_zero(out: &mut String, pred: &str, a: &str) {
    emit_is_zero(out, 6, pred, a);
}

fn emit_fp_add(out: &mut String, dst: &str, a: &str, b: &str) {
    emit_mod_add(out, &FP_P, dst, a, b);
}

fn emit_fp_sub(out: &mut String, dst: &str, a: &str, b: &str) {
    emit_mod_sub(out, &FP_P, dst, a, b);
}

/// Emits `dst = -a mod p` for a reduced operand, which may alias `dst`.
fn emit_fp_neg(out: &mut String, dst: &str, a: &str) {
    let _ = writeln!(out, "    {{ .reg .u64 %n_<6>; .reg .pred %z_;");
    emit_fp_is_zero(out, "z_", a);
    emit_fp_from_p(out, "n_", a);
    for i in 0..6 {
        let _ = writeln!(out, "    selp.u64 %{dst}{i}, 0, %n_{i}, %z_;");
    }
    let _ = writeln!(out, "    }}");
}

fn emit_fp_mul(out: &mut String, dst: &str, a: &str, b: &str) {
    emit_mont_dot(out, &FP_P, dst, &[(a, b)]);
}

fn emit_fp_sqr(out: &mut String, dst: &str, a: &str) {
    emit_mont_sqr(out, &FP_P, dst, a);
}

/// Emits `dst = a * b - c * d` with a single Montgomery reduction.
fn emit_fp_mul_sub(
    out: &mut String,
    dst: &str,
    (a, b): Factors,
    (c, d): Factors,
) {
    // `p - c` is at most `p`, which `emit_mont_dot` allows.
    let _ = writeln!(out, "    {{ .reg .u64 %n_<6>;");
    emit_fp_from_p(out, "n_", c);
    emit_mont_dot(out, &FP_P, dst, &[(a, b), ("n_", d)]);
    let _ = writeln!(out, "    }}");
}

/// Emits `dst = p - a` for a reduced operand.
fn emit_fp_from_p(out: &mut String, dst: &str, a: &str) {
    for (i, limb) in FP_P.iter().enumerate() {
        let (c, cc) = chain(i, 6);
        let _ = writeln!(
            out,
            "    sub{c}{cc}.u64 %{dst}{i}, 0x{limb:016x}, %{a}{i};"
        );
    }
}

/// Registers of the two factors of a product.
type Factors<'a> = (&'a str, &'a str);

/// The products that point formulas use, as code or as calls.
#[derive(Clone, Copy)]
struct FpOps {
    mul: fn(&mut String, &str, &str, &str),
    sqr: fn(&mut String, &str, &str),
    mul_sub: fn(&mut String, &str, Factors, Factors),
}

/// Fast, but large.
const INLINE: FpOps = FpOps {
    mul: emit_fp_mul,
    sqr: emit_fp_sqr,
    mul_sub: emit_fp_mul_sub,
};

/// Calls the functions of [`emit_fp_funcs`], which keeps kernels small.
const CALLS: FpOps = FpOps {
    mul: |out, dst, a, b| emit_fp_call(out, "fp_mul_val", dst, &[a, b]),
    sqr: |out, dst, a| emit_fp_call(out, "fp_sqr_val", dst, &[a]),
    mul_sub: |out, dst, (a, b), (c, d)| {
        emit_fp_call(out, "fp_mul_sub_val", dst, &[a, b, c, d]);
    },
};

/// Emits the functions that [`CALLS`] uses. Their parameters are registers, so
/// they need no stack.
fn emit_fp_funcs(out: &mut String) {
    let mut func = |name: &str, args: &[&str], body: fn(&mut String)| {
        let regs = |arg: &str| {
            let regs: [_; 6] =
                core::array::from_fn(|i| format!(".reg .u64 %{arg}{i}"));
            regs.join(", ")
        };
        let args: Vec<_> = args.iter().map(|arg| regs(arg)).collect();
        let _ = writeln!(
            out,
            ".func ({}) {name}(\n    {}\n)\n{{",
            regs("r"),
            args.join(",\n    ")
        );
        body(out);
        let _ = writeln!(out, "    ret;\n}}\n");
    };
    func("fp_mul_val", &["a", "b"], |out| {
        emit_fp_mul(out, "r", "a", "b")
    });
    func("fp_sqr_val", &["a"], |out| emit_fp_sqr(out, "r", "a"));
    func("fp_mul_sub_val", &["a", "b", "c", "d"], |out| {
        emit_fp_mul_sub(out, "r", ("a", "b"), ("c", "d"));
    });
}

fn emit_fp_call(out: &mut String, func: &str, dst: &str, args: &[&str]) {
    let regs = |arg: &str| {
        let regs: [_; 6] = core::array::from_fn(|i| format!("%{arg}{i}"));
        regs.join(", ")
    };
    let args: Vec<_> = args.iter().map(|arg| regs(arg)).collect();
    let _ = writeln!(
        out,
        "    call ({}), {func}, ({});",
        regs(dst),
        args.join(", ")
    );
}

/// Emits `dst = base^exp` for a nonzero constant exponent, by squaring and
/// multiplying with odd powers below 16. `dst` may alias `base`.
fn emit_fp_pow(
    out: &mut String,
    label: &str,
    dst: &str,
    base: &str,
    exp: &[u64],
) {
    const WINDOW: usize = 4;
    let bit = |i: usize| (exp[i / 64] >> (i % 64) & 1) as usize;
    let _ = writeln!(
        out,
        "    {{ .reg .u64 %square_<6>; .reg .u32 %left_; .reg .pred %more_;"
    );
    for odd in (1..1 << WINDOW).step_by(2) {
        let _ = writeln!(out, "    .reg .u64 %pow{odd}_<6>;");
    }
    emit_fp_copy(out, "pow1_", base);
    (CALLS.sqr)(out, "square_", base);
    for odd in (3..1 << WINDOW).step_by(2) {
        let (power, prev) = (format!("pow{odd}_"), format!("pow{}_", odd - 2));
        (CALLS.mul)(out, &power, &prev, "square_");
    }

    let mut steps = 0;
    let mut square = |out: &mut String, times: usize| {
        if times == 0 {
            return;
        }
        let _ = writeln!(out, "    mov.u32 %left_, {times};\n{label}_{steps}:");
        (CALLS.sqr)(out, dst, dst);
        let _ = writeln!(
            out,
            "    sub.u32 %left_, %left_, 1;\n    \
             setp.ne.u32 %more_, %left_, 0;\n    \
             @%more_ bra {label}_{steps};"
        );
        steps += 1;
    };
    let mut top = (0..exp.len() * 64).rfind(|&i| bit(i) == 1).map(|i| i + 1);
    let (mut started, mut squarings) = (false, 0);
    // `top` is the number of exponent bits left.
    while let Some(bits @ 1..) = top {
        if bit(bits - 1) == 0 {
            squarings += 1;
            top = Some(bits - 1);
            continue;
        }
        let mut low = bits.saturating_sub(WINDOW);
        while bit(low) == 0 {
            low += 1;
        }
        let digit = (low..bits).rev().fold(0, |acc, i| acc << 1 | bit(i));
        let power = format!("pow{digit}_");
        if started {
            square(out, squarings + bits - low);
            (CALLS.mul)(out, dst, dst, &power);
        } else {
            emit_fp_copy(out, dst, &power);
            started = true;
        }
        squarings = 0;
        top = Some(low);
    }
    square(out, squarings);
    let _ = writeln!(out, "    }}");
}

/// Emits a kernel. `params` are loaded into registers of the same name, and
/// `%lane`, `%block` and `%gid` hold the thread's index in its block, the
/// block's index, and the thread's index overall.
fn emit_entry(
    out: &mut String,
    name: &str,
    params: &[(&str, &str)],
    decls: &str,
    body: impl FnOnce(&mut String),
) {
    let _ = writeln!(out, ".visible .entry {name}(");
    for (i, (param, ty)) in params.iter().enumerate() {
        let comma = if i + 1 == params.len() { "" } else { "," };
        let _ = writeln!(out, "    .param .{ty} p_{param}{comma}");
    }
    let _ = writeln!(out, ")\n{{\n    .reg .u32 %lane, %block, %gid;");
    for (param, ty) in params {
        let _ = writeln!(out, "    .reg .{ty} %{param};");
    }
    out.push_str(decls);
    let _ = writeln!(
        out,
        "    mov.u32 %lane, %tid.x;\n    mov.u32 %block, %ctaid.x;\n    \
         mov.u32 %gid, %ntid.x;\n    \
         mad.lo.u32 %gid, %block, %gid, %lane;"
    );
    for (param, ty) in params {
        let _ = writeln!(out, "    ld.param.{ty} %{param}, [p_{param}];");
    }
    body(out);
    let _ = writeln!(out, "}}\n");
}

/// Emits `dst = base + index * size` for a 32-bit index.
fn emit_index(
    out: &mut String,
    dst: &str,
    base: &str,
    index: &str,
    size: usize,
) {
    let _ = writeln!(
        out,
        "    mul.wide.u32 %{dst}, %{index}, {size};\n    \
         add.u64 %{dst}, %{dst}, %{base};"
    );
}

/// Coordinates of a point `(x / zz, y / zzz)` with `zz^3 = zzz^2`. The identity
/// has `zz = 0` and unspecified other coordinates.
const XYZZ_COORDS: [&str; 4] = ["x", "y", "zz", "zzz"];

fn emit_xyzz_load(
    out: &mut String,
    space: &str,
    p: &str,
    ptr: &str,
    off: usize,
) {
    for (i, c) in XYZZ_COORDS.iter().enumerate() {
        emit_fp_load(out, space, &format!("{p}{c}"), ptr, off + i * 48);
    }
}

fn emit_xyzz_store(
    out: &mut String,
    space: &str,
    ptr: &str,
    off: usize,
    p: &str,
) {
    for (i, c) in XYZZ_COORDS.iter().enumerate() {
        emit_fp_store(out, space, ptr, off + i * 48, &format!("{p}{c}"));
    }
}

fn emit_xyzz_copy(out: &mut String, dst: &str, src: &str) {
    for c in XYZZ_COORDS {
        emit_fp_copy(out, &format!("{dst}{c}"), &format!("{src}{c}"));
    }
}

fn emit_xyzz_set_zero(out: &mut String, p: &str) {
    for c in XYZZ_COORDS {
        emit_fp_set_zero(out, &format!("{p}{c}"));
    }
}

/// Registers that the point formulas below use besides their operands.
const XYZZ_TEMPS: &str = "    \
    .reg .u64 %ta<6>, %tb<6>, %tc<6>, %td<6>, %te<6>;\n    \
    .reg .pred %pz0, %pz1;\n";

/// Emits `a = 2 * a` (`dbl-2008-s-1`).
fn emit_xyzz_dbl(out: &mut String, lbl: &str, a: &str, ops: &FpOps) {
    let [ax, ay, azz, azzz] = &XYZZ_COORDS.map(|c| format!("{a}{c}"));
    emit_fp_is_zero(out, "pz0", azz);
    let _ = writeln!(out, "    @%pz0 bra L_{lbl}_DONE;");
    // ta = U = 2 * Y
    emit_fp_add(out, "ta", ay, ay);
    // tb = V = U^2
    (ops.sqr)(out, "tb", "ta");
    // tc = W = U * V
    (ops.mul)(out, "tc", "ta", "tb");
    // td = S = X * V
    (ops.mul)(out, "td", ax, "tb");
    // te = M = 3 * X^2
    (ops.sqr)(out, "ta", ax);
    emit_fp_add(out, "te", "ta", "ta");
    emit_fp_add(out, "te", "te", "ta");
    // X3 = M^2 - 2 * S
    (ops.sqr)(out, "ta", "te");
    emit_fp_add(out, ax, "td", "td");
    emit_fp_sub(out, ax, "ta", ax);
    // Y3 = M * (S - X3) - W * Y
    emit_fp_sub(out, "ta", "td", ax);
    (ops.mul_sub)(out, ay, ("te", "ta"), ("tc", ay));
    // ZZ3 = V * ZZ, ZZZ3 = W * ZZZ
    (ops.mul)(out, azz, "tb", azz);
    (ops.mul)(out, azzz, "tc", azzz);
    let _ = writeln!(out, "L_{lbl}_DONE:");
}

/// Emits `a = a + (bx, by)` for any two points (`madd-2008-s`). The affine
/// identity is `(0, 0)`.
fn emit_xyzz_add_affine(
    out: &mut String,
    lbl: &str,
    a: &str,
    bx: &str,
    by: &str,
) {
    let [ax, ay, azz, azzz] = &XYZZ_COORDS.map(|c| format!("{a}{c}"));
    emit_fp_is_zero(out, "pz0", bx);
    emit_fp_is_zero(out, "pz1", by);
    let _ = writeln!(
        out,
        "    and.pred %pz0, %pz0, %pz1;\n    @%pz0 bra L_{lbl}_DONE;"
    );

    // Identity + B = B.
    emit_fp_is_zero(out, "pz0", azz);
    let _ = writeln!(out, "    @!%pz0 bra L_{lbl}_NONINF;");
    emit_fp_copy(out, ax, bx);
    emit_fp_copy(out, ay, by);
    emit_fp_set_one(out, azz);
    emit_fp_set_one(out, azzz);
    let _ = writeln!(out, "    bra L_{lbl}_DONE;");

    let _ = writeln!(out, "L_{lbl}_NONINF:");
    // ta = P = U2 - X1, tb = R = S2 - Y1
    emit_fp_mul(out, "ta", bx, azz);
    emit_fp_mul(out, "tb", by, azzz);
    emit_fp_sub(out, "ta", "ta", ax);
    emit_fp_sub(out, "tb", "tb", ay);
    emit_xyzz_equal_x(out, lbl, a, ("ta", "tb"));

    // tc = PP = P^2, td = PPP = P * PP, te = Q = X1 * PP
    emit_fp_sqr(out, "tc", "ta");
    emit_fp_mul(out, "td", "ta", "tc");
    emit_fp_mul(out, "te", ax, "tc");
    // X3 = R^2 - PPP - 2 * Q
    emit_fp_sqr(out, "ta", "tb");
    emit_fp_sub(out, "ta", "ta", "td");
    emit_fp_add(out, ax, "te", "te");
    emit_fp_sub(out, ax, "ta", ax);
    // Y3 = R * (Q - X3) - Y1 * PPP
    emit_fp_sub(out, "ta", "te", ax);
    emit_fp_mul_sub(out, ay, ("tb", "ta"), (ay, "td"));
    // ZZ3 = ZZ1 * PP, ZZZ3 = ZZZ1 * PPP
    emit_fp_mul(out, azz, azz, "tc");
    emit_fp_mul(out, azzz, azzz, "td");

    let _ = writeln!(out, "L_{lbl}_DONE:");
}

/// Emits the part of an addition for operands with equal `x`, where the
/// difference `p` of the `x` is zero: a doubling if the difference `r` of the
/// `y` is zero too, and the identity otherwise. Falls through if `p != 0`.
fn emit_xyzz_equal_x(
    out: &mut String,
    lbl: &str,
    a: &str,
    (p, r): (&str, &str),
) {
    emit_fp_is_zero(out, "pz0", p);
    let _ = writeln!(out, "    @!%pz0 bra L_{lbl}_GEN;");
    emit_fp_is_zero(out, "pz1", r);
    let _ = writeln!(out, "    @!%pz1 bra L_{lbl}_CANCEL;");
    emit_xyzz_dbl(out, &format!("{lbl}_DBL"), a, &CALLS);
    let _ = writeln!(out, "    bra L_{lbl}_DONE;\nL_{lbl}_CANCEL:");
    emit_xyzz_set_zero(out, a);
    let _ = writeln!(out, "    bra L_{lbl}_DONE;\nL_{lbl}_GEN:");
}

/// Emits `a = a + b` for any two points (`add-2008-s`). Overwrites `b`.
fn emit_xyzz_add(out: &mut String, lbl: &str, a: &str, b: &str, ops: &FpOps) {
    let [ax, ay, azz, azzz] = &XYZZ_COORDS.map(|c| format!("{a}{c}"));
    let [bx, by, bzz, bzzz] = &XYZZ_COORDS.map(|c| format!("{b}{c}"));
    // A + identity = A, identity + B = B.
    emit_fp_is_zero(out, "pz0", bzz);
    let _ = writeln!(out, "    @%pz0 bra L_{lbl}_DONE;");
    emit_fp_is_zero(out, "pz0", azz);
    let _ = writeln!(out, "    @!%pz0 bra L_{lbl}_NONINF;");
    emit_xyzz_copy(out, a, b);
    let _ = writeln!(out, "    bra L_{lbl}_DONE;");

    let _ = writeln!(out, "L_{lbl}_NONINF:");
    // ta = U1, tc = S1, tb = P = U2 - U1, td = R = S2 - S1
    (ops.mul)(out, "ta", ax, bzz);
    (ops.mul)(out, "tb", bx, azz);
    (ops.mul)(out, "tc", ay, bzzz);
    (ops.mul)(out, "td", by, azzz);
    emit_fp_sub(out, "tb", "tb", "ta");
    emit_fp_sub(out, "td", "td", "tc");
    emit_xyzz_equal_x(out, lbl, a, ("tb", "td"));

    // te = PP = P^2, tb = PPP = P * PP, ta = Q = U1 * PP
    (ops.sqr)(out, "te", "tb");
    (ops.mul)(out, "tb", "tb", "te");
    (ops.mul)(out, "ta", "ta", "te");
    // X3 = R^2 - PPP - 2 * Q
    (ops.sqr)(out, bx, "td");
    emit_fp_sub(out, bx, bx, "tb");
    emit_fp_add(out, by, "ta", "ta");
    emit_fp_sub(out, ax, bx, by);
    // Y3 = R * (Q - X3) - S1 * PPP
    emit_fp_sub(out, bx, "ta", ax);
    (ops.mul_sub)(out, ay, ("td", bx), ("tc", "tb"));
    // ZZ3 = ZZ1 * ZZ2 * PP, ZZZ3 = ZZZ1 * ZZZ2 * PPP
    (ops.mul)(out, azz, azz, bzz);
    (ops.mul)(out, azz, azz, "te");
    (ops.mul)(out, azzz, azzz, bzzz);
    (ops.mul)(out, azzz, azzz, "tb");

    let _ = writeln!(out, "L_{lbl}_DONE:");
}

fn emit_fr_load(
    out: &mut String,
    space: &str,
    dst: &str,
    ptr: &str,
    off: usize,
) {
    emit_load(out, 4, space, dst, ptr, off);
}

fn emit_fr_store(
    out: &mut String,
    space: &str,
    ptr: &str,
    off: usize,
    src: &str,
) {
    emit_store(out, 4, space, ptr, off, src);
}

fn emit_fr_add(out: &mut String, dst: &str, a: &str, b: &str) {
    emit_mod_add(out, &FR_R, dst, a, b);
}

fn emit_fr_sub(out: &mut String, dst: &str, a: &str, b: &str) {
    emit_mod_sub(out, &FR_R, dst, a, b);
}

fn emit_fr_mul(out: &mut String, dst: &str, a: &str, b: &str) {
    emit_mont_dot(out, &FR_R, dst, &[(a, b)]);
}

/// Emits radix-2 stages on 256 elements in shared memory with 128 threads.
///
/// Runs the `%stages` stages of a transform from stage `%first` on. Element `i`
/// of tile `t`, at `t * 2^stages + i`, stands for the position with bits
/// `%first..` equal to `i` and lower bits equal to `%column + t`.
fn emit_shared_stages(out: &mut String, lbl: &str) {
    let _ = writeln!(
        out,
        r#"    mov.u32 %st, 0;
L_{lbl}_ST:
    setp.ge.u32 %p_done, %st, %stages;
    @%p_done bra L_{lbl}_STORE;
    mov.u32 %m, 1;
    shl.b32 %m, %m, %st;
    sub.u32 %mask, %m, 1;
    and.b32 %jj, %lane, %mask;
    shr.u32 %grp, %lane, %st;
    add.u32 %st1, %st, 1;
    shl.b32 %i0, %grp, %st1;
    add.u32 %i0, %i0, %jj;
    add.u32 %i1, %i0, %m;
    shr.u32 %ridx, %i0, %stages;
    add.u32 %ridx, %ridx, %column;
    shl.b32 %jj, %jj, %first;
    add.u32 %ridx, %ridx, %jj;
    sub.u32 %rsh, %log_n, %first;
    sub.u32 %rsh, %rsh, %st1;
    shl.b32 %ridx, %ridx, %rsh;

    mul.wide.u32 %off, %ridx, 32;
    add.u64 %addr, %roots, %off;"#
    );
    emit_fr_load(out, "global", "rw", "addr", 0);
    let _ = writeln!(
        out,
        "    mul.wide.u32 %off, %i0, 32;\n    add.u64 %shp0, %sh_base, %off;\n    \
         mul.wide.u32 %off, %i1, 32;\n    add.u64 %shp1, %sh_base, %off;"
    );
    emit_fr_load(out, "shared", "ru", "shp0", 0);
    emit_fr_load(out, "shared", "rv", "shp1", 0);
    emit_fr_mul(out, "rv", "rv", "rw");
    emit_fr_add(out, "roa", "ru", "rv");
    emit_fr_sub(out, "rob", "ru", "rv");
    emit_fr_store(out, "shared", "shp0", 0, "roa");
    emit_fr_store(out, "shared", "shp1", 0, "rob");
    let _ = writeln!(
        out,
        "    bar.sync 0;\n    add.u32 %st, %st, 1;\n    bra L_{lbl}_ST;"
    );
}

/// Emit the 3 batched BLS12-381 `Fr` NTT kernels:
/// 1. `ntt_coset_fold_stage8`: fused bit-reverse + coset fold (`lo + hi*c_k^n`)
///    + `coset_powers` multiply + first 8 shared-memory radix-2 stages.
/// 2. `ntt_bitrev_stage8`: fused bit-reverse + first 8 shared-memory radix-2
///    stages (for batched IFFTs).
/// 3. `ntt_stages`: up to 8 later stages, with optional `size_inv` scaling.
fn emit_ntt_kernels(out: &mut String) {
    // Kernel 1: ntt_coset_fold_stage8
    let _ = writeln!(
        out,
        r#"
.visible .entry ntt_coset_fold_stage8(
    .param .u64 p_src,
    .param .u64 p_coset_powers,
    .param .u64 p_ck_pown,
    .param .u64 p_roots,
    .param .u64 p_out,
    .param .u32 p_n,
    .param .u32 p_log_n,
    .param .u32 p_src_stride,
    .param .u32 p_num_polys
)
{{
    .shared .align 8 .b8 sh_ntt[8192];
    .reg .u32 %blk, %lane, %n, %log_n, %stride, %npolys, %tiles_per_poly, %out_idx, %tile, %base;
    .reg .u32 %local_k, %p_idx, %rev_sh, %half, %slot, %pos, %j, %jn, %sidx, %cidx;
    .reg .u32 %st, %st1, %m, %mask, %jj, %grp, %i0, %i1, %rsh, %ridx;
    .reg .u32 %first, %stages, %column;
    .reg .u64 %src, %cpows, %ckp, %roots, %out_p, %sh_base, %shp0, %shp1, %off, %addr;
    .reg .u64 %ru<4>, %rv<4>, %rw<4>, %roa<4>, %rob<4>, %rck<4>;
    .reg .pred %p_hi, %p_done;"#
    );
    let _ = writeln!(
        out,
        r#"
    mov.u32 %blk, %ctaid.x;
    mov.u32 %lane, %tid.x;
    ld.param.u64 %src, [p_src];
    ld.param.u64 %cpows, [p_coset_powers];
    ld.param.u64 %ckp, [p_ck_pown];
    ld.param.u64 %roots, [p_roots];
    ld.param.u64 %out_p, [p_out];
    ld.param.u32 %n, [p_n];
    ld.param.u32 %log_n, [p_log_n];
    ld.param.u32 %stride, [p_src_stride];
    ld.param.u32 %npolys, [p_num_polys];

    shr.u32 %tiles_per_poly, %n, 8;
    div.u32 %out_idx, %blk, %tiles_per_poly;
    rem.u32 %tile, %blk, %tiles_per_poly;
    shl.b32 %base, %tile, 8;
    div.u32 %local_k, %out_idx, %npolys;
    rem.u32 %p_idx, %out_idx, %npolys;
    sub.u32 %rev_sh, 32, %log_n;
    mov.u32 %first, 0;
    mov.u32 %stages, 8;
    mov.u32 %column, 0;

    mul.wide.u32 %off, %local_k, 32;
    add.u64 %addr, %ckp, %off;"#
    );
    emit_fr_load(out, "global", "rck", "addr", 0);
    let _ = writeln!(
        out,
        r#"    mov.u64 %sh_base, sh_ntt;
    mov.u32 %half, 0;
L_CF_LOAD:
    setp.ge.u32 %p_done, %half, 2;
    @%p_done bra L_CF_SYNC;
    shl.b32 %slot, %half, 7;
    add.u32 %slot, %slot, %lane;
    add.u32 %pos, %base, %slot;
    brev.b32 %j, %pos;
    shr.u32 %j, %j, %rev_sh;

    mad.lo.u32 %sidx, %p_idx, %stride, %j;
    mul.wide.u32 %off, %sidx, 32;
    add.u64 %addr, %src, %off;"#
    );
    emit_fr_load(out, "global", "ru", "addr", 0);
    let _ = writeln!(
        out,
        r#"    add.u32 %jn, %j, %n;
    setp.lt.u32 %p_hi, %jn, %stride;
    @!%p_hi bra L_CF_NOHI;
    mad.lo.u32 %sidx, %p_idx, %stride, %jn;
    mul.wide.u32 %off, %sidx, 32;
    add.u64 %addr, %src, %off;"#
    );
    emit_fr_load(out, "global", "rv", "addr", 0);
    emit_fr_mul(out, "rv", "rv", "rck");
    emit_fr_add(out, "ru", "ru", "rv");
    let _ = writeln!(
        out,
        r#"L_CF_NOHI:
    mad.lo.u32 %cidx, %local_k, %n, %j;
    mul.wide.u32 %off, %cidx, 32;
    add.u64 %addr, %cpows, %off;"#
    );
    emit_fr_load(out, "global", "rw", "addr", 0);
    emit_fr_mul(out, "ru", "ru", "rw");
    let _ = writeln!(
        out,
        "    mul.wide.u32 %off, %slot, 32;\n    add.u64 %shp0, %sh_base, %off;"
    );
    emit_fr_store(out, "shared", "shp0", 0, "ru");
    let _ = writeln!(
        out,
        "    add.u32 %half, %half, 1;\n    bra L_CF_LOAD;\nL_CF_SYNC:\n    bar.sync 0;"
    );
    emit_shared_stages(out, "CF");
    let _ = writeln!(
        out,
        r#"L_CF_STORE:
    mov.u32 %half, 0;
L_CF_ST_LOOP:
    setp.ge.u32 %p_done, %half, 2;
    @%p_done ret;
    shl.b32 %slot, %half, 7;
    add.u32 %slot, %slot, %lane;
    mul.wide.u32 %off, %slot, 32;
    add.u64 %shp0, %sh_base, %off;"#
    );
    emit_fr_load(out, "shared", "ru", "shp0", 0);
    let _ = writeln!(
        out,
        "    add.u32 %pos, %base, %slot;\n    \
         mad.lo.u32 %sidx, %out_idx, %n, %pos;\n    \
         mul.wide.u32 %off, %sidx, 32;\n    \
         add.u64 %addr, %out_p, %off;"
    );
    emit_fr_store(out, "global", "addr", 0, "ru");
    let _ = writeln!(
        out,
        "    add.u32 %half, %half, 1;\n    bra L_CF_ST_LOOP;\n}}"
    );

    // Kernel 2: ntt_bitrev_stage8 (fused bit-reverse + first 8 shared-mem
    // stages)
    let _ = writeln!(
        out,
        r#"
.visible .entry ntt_bitrev_stage8(
    .param .u64 p_src,
    .param .u64 p_roots,
    .param .u64 p_out,
    .param .u32 p_n,
    .param .u32 p_log_n,
    .param .u32 p_stride
)
{{
    .shared .align 8 .b8 sh_ntt[8192];
    .reg .u32 %blk, %lane, %n, %log_n, %stride, %tiles_per_poly, %out_idx, %tile, %base, %rev_sh;
    .reg .u32 %half, %slot, %pos, %j, %sidx;
    .reg .u32 %st, %st1, %m, %mask, %jj, %grp, %i0, %i1, %rsh, %ridx;
    .reg .u32 %first, %stages, %column;
    .reg .u64 %src, %roots, %out_p, %sh_base, %shp0, %shp1, %off, %addr;
    .reg .u64 %ru<4>, %rv<4>, %rw<4>, %roa<4>, %rob<4>;
    .reg .pred %p_done;"#
    );
    let _ = writeln!(
        out,
        r#"
    mov.u32 %blk, %ctaid.x;
    mov.u32 %lane, %tid.x;
    ld.param.u64 %src, [p_src];
    ld.param.u64 %roots, [p_roots];
    ld.param.u64 %out_p, [p_out];
    ld.param.u32 %n, [p_n];
    ld.param.u32 %log_n, [p_log_n];
    ld.param.u32 %stride, [p_stride];

    shr.u32 %tiles_per_poly, %n, 8;
    div.u32 %out_idx, %blk, %tiles_per_poly;
    rem.u32 %tile, %blk, %tiles_per_poly;
    shl.b32 %base, %tile, 8;
    sub.u32 %rev_sh, 32, %log_n;
    mov.u32 %first, 0;
    mov.u32 %stages, 8;
    mov.u32 %column, 0;

    mov.u64 %sh_base, sh_ntt;
    mov.u32 %half, 0;
L_BR_LOAD:
    setp.ge.u32 %p_done, %half, 2;
    @%p_done bra L_BR_SYNC;
    shl.b32 %slot, %half, 7;
    add.u32 %slot, %slot, %lane;
    add.u32 %pos, %base, %slot;
    brev.b32 %j, %pos;
    shr.u32 %j, %j, %rev_sh;
    mad.lo.u32 %sidx, %out_idx, %n, %j;
    mul.wide.u32 %off, %sidx, 32;
    add.u64 %addr, %src, %off;"#
    );
    emit_fr_load(out, "global", "ru", "addr", 0);
    let _ = writeln!(
        out,
        "    mul.wide.u32 %off, %slot, 32;\n    add.u64 %shp0, %sh_base, %off;"
    );
    emit_fr_store(out, "shared", "shp0", 0, "ru");
    let _ = writeln!(
        out,
        "    add.u32 %half, %half, 1;\n    bra L_BR_LOAD;\nL_BR_SYNC:\n    bar.sync 0;"
    );
    emit_shared_stages(out, "BR");
    let _ = writeln!(
        out,
        r#"L_BR_STORE:
    mov.u32 %half, 0;
L_BR_ST_LOOP:
    setp.ge.u32 %p_done, %half, 2;
    @%p_done ret;
    shl.b32 %slot, %half, 7;
    add.u32 %slot, %slot, %lane;
    mul.wide.u32 %off, %slot, 32;
    add.u64 %shp0, %sh_base, %off;"#
    );
    emit_fr_load(out, "shared", "ru", "shp0", 0);
    let _ = writeln!(
        out,
        "    add.u32 %pos, %base, %slot;\n    \
         mad.lo.u32 %sidx, %out_idx, %stride, %pos;\n    \
         mul.wide.u32 %off, %sidx, 32;\n    \
         add.u64 %addr, %out_p, %off;"
    );
    emit_fr_store(out, "global", "addr", 0, "ru");
    let _ = writeln!(
        out,
        "    add.u32 %half, %half, 1;\n    bra L_BR_ST_LOOP;\n}}"
    );

    // Kernel 3: ntt_stages
    let params = [
        ("buf", "u64"),
        ("roots", "u64"),
        ("scale", "u64"),
        ("log_n", "u32"),
        ("first", "u32"),
        ("stages", "u32"),
        ("stride", "u32"),
    ];
    let decls = "    .shared .align 8 .b8 sh_ntt[8192];\n    \
         .reg .u32 %st, %st1, %m, %mask, %jj, %grp, %i0, %i1, %rsh, %ridx;\n    \
         .reg .u32 %column, %columns, %poly, %base, %half, %slot, %pos;\n    \
         .reg .u64 %sh_base, %shp0, %shp1, %off, %addr;\n    \
         .reg .u64 %ru<4>, %rv<4>, %rw<4>, %roa<4>, %rob<4>;\n    \
         .reg .pred %p_done, %p_scale;\n";
    emit_entry(out, "ntt_stages", &params, decls, |out| {
        // A block has `2^(8 - stages)` adjacent columns of one group, which
        // has `2^first` columns.
        let _ = writeln!(
            out,
            r#"    sub.u32 %rsh, %log_n, 8;
    shr.u32 %poly, %block, %rsh;
    mov.u32 %mask, 1;
    shl.b32 %mask, %mask, %rsh;
    sub.u32 %mask, %mask, 1;
    and.b32 %base, %block, %mask;
    sub.u32 %columns, 8, %stages;
    sub.u32 %rsh, %first, %columns;
    mov.u32 %mask, 1;
    shl.b32 %mask, %mask, %rsh;
    sub.u32 %mask, %mask, 1;
    and.b32 %column, %base, %mask;
    shl.b32 %column, %column, %columns;
    shr.u32 %base, %base, %rsh;
    add.u32 %rsh, %first, %stages;
    shl.b32 %base, %base, %rsh;
    add.u32 %base, %base, %column;
    mad.lo.u32 %base, %poly, %stride, %base;
    mov.u64 %sh_base, sh_ntt;
    setp.ne.u64 %p_scale, %scale, 0;
    mov.u32 %half, 0;"#
        );
        // Sets `%addr` and `%shp0` to an element's two places.
        let places = |out: &mut String| {
            let _ = writeln!(
                out,
                r#"    shl.b32 %slot, %half, 7;
    add.u32 %slot, %slot, %lane;
    mov.u32 %mask, 1;
    shl.b32 %mask, %mask, %stages;
    sub.u32 %mask, %mask, 1;
    and.b32 %pos, %slot, %mask;
    shl.b32 %pos, %pos, %first;
    add.u32 %pos, %pos, %base;
    shr.u32 %grp, %slot, %stages;
    add.u32 %pos, %pos, %grp;"#
            );
            emit_index(out, "addr", "buf", "pos", 32);
            emit_index(out, "shp0", "sh_base", "slot", 32);
        };
        let _ = writeln!(out, "LOAD:");
        places(out);
        emit_fr_load(out, "global", "ru", "addr", 0);
        emit_fr_store(out, "shared", "shp0", 0, "ru");
        let _ = writeln!(
            out,
            "    add.u32 %half, %half, 1;\n    \
             setp.lt.u32 %p_done, %half, 2;\n    @%p_done bra LOAD;\n    \
             bar.sync 0;"
        );
        emit_shared_stages(out, "NS");
        let _ = writeln!(out, "L_NS_STORE:\n    mov.u32 %half, 0;\nSTORE:");
        places(out);
        emit_fr_load(out, "shared", "ru", "shp0", 0);
        let _ = writeln!(out, "    @!%p_scale bra SCALED;");
        emit_fr_load(out, "global", "rw", "scale", 0);
        emit_fr_mul(out, "ru", "ru", "rw");
        let _ = writeln!(out, "SCALED:");
        emit_fr_store(out, "global", "addr", 0, "ru");
        let _ = writeln!(
            out,
            "    add.u32 %half, %half, 1;\n    \
             setp.lt.u32 %p_done, %half, 2;\n    @%p_done bra STORE;\n    ret;"
        );
    });
}

/// Emit a register-only `.func fr_mul_val` (`.reg` state-space parameters,
/// 0 bytes `.local`, 0 pointers) used by `quotient_eval_wave` so `ptxas`
/// compiles the full 6-widget quotient kernel in `< 0.1s`.
fn emit_fr_mul_val_func(out: &mut String) {
    let _ = writeln!(
        out,
        r#"
.func (
    .reg .u64 %r0, .reg .u64 %r1, .reg .u64 %r2, .reg .u64 %r3
) fr_mul_val(
    .reg .u64 %a0, .reg .u64 %a1, .reg .u64 %a2, .reg .u64 %a3,
    .reg .u64 %b0, .reg .u64 %b1, .reg .u64 %b2, .reg .u64 %b3
)
{{"#
    );
    emit_fr_mul(out, "r", "a", "b");
    let _ = writeln!(out, "    ret;\n}}");
}

fn emit_fr_mul_call(out: &mut String, dst: &str, a: &str, b: &str) {
    let _ = writeln!(
        out,
        "    call (%{dst}0, %{dst}1, %{dst}2, %{dst}3), fr_mul_val, (\
         %{a}0, %{a}1, %{a}2, %{a}3, %{b}0, %{b}1, %{b}2, %{b}3);"
    );
}

fn emit_fr_is_zero(out: &mut String, pred: &str, a: &str) {
    emit_is_zero(out, 4, pred, a);
}

fn emit_fr_set_zero(out: &mut String, dst: &str) {
    emit_set(out, dst, &[0; 4]);
}

/// Load challenge `idx` from `p_ch` (`[FastFr; 44]`) into register bank `dst`.
fn emit_ch_load(out: &mut String, dst: &str, idx: usize) {
    emit_fr_load(out, "global", dst, "ch_p", idx * 32);
}

/// Load selector `sel_idx` (`0..17`) at flat offset `%sel_off` (`(k*n + j) *
/// 32`) into register bank `dst` using `%addr` as scratch.
fn emit_sel_load(out: &mut String, dst: &str, sel_idx: usize) {
    let _ = writeln!(
        out,
        "    ld.global.u64 %addr, [%sel_ptrs + {}];\n    \
         add.u64 %addr, %addr, %sel_off;",
        sel_idx * 8
    );
    emit_fr_load(out, "global", dst, "addr", 0);
}

/// `dst = delta(f) = (f*(f - 3)) * (f*(f - 3) + 2)` using `tmp` as scratch.
fn emit_fr_delta(out: &mut String, dst: &str, f: &str, tmp: &str) {
    emit_ch_load(out, tmp, 15); // three
    emit_fr_sub(out, tmp, f, tmp);
    emit_fr_mul_call(out, dst, f, tmp);
    emit_ch_load(out, tmp, 14); // two
    emit_fr_add(out, tmp, dst, tmp);
    emit_fr_mul_call(out, dst, dst, tmp);
}

/// Emit `quotient_eval_wave`: evaluates ALL 6 Dusk PLONK widgets (arithmetic,
/// range, logic, fixed-base ECC, variable-base ECC, permutation + L_1) and
/// divides by `v_H` for 4 cosets (`4 * n` points in parallel) directly in VRAM!
fn emit_quotient_eval_kernel(out: &mut String) {
    let _ = writeln!(
        out,
        r#"
.visible .entry quotient_eval_wave(
    .param .u64 p_wave_evals,
    .param .u64 p_sel_ptrs,
    .param .u64 p_ch,
    .param .u64 p_q_out,
    .param .u32 p_n,
    .param .u32 p_log_n,
    .param .u32 p_k_base,
    .param .u32 p_num_polys
)
{{
    .reg .u32 %tid_g, %r_ctaid, %r_ntid, %n, %log_n, %k_base, %npolys, %total_pts;
    .reg .u32 %local_k, %coset_k, %j, %jw, %mask, %base_p, %idx;
    .reg .u64 %wev, %sel_ptrs, %ch_p, %q_out, %off, %sel_off, %addr, %sp, %has_ib;
    .reg .u64 %ra<4>, %rb<4>, %rc<4>, %rd<4>, %raw<4>, %rbw<4>, %rdw<4>;
    .reg .u64 %rt<4>, %rab<4>, %rx<4>, %ry<4>, %rz<4>, %rp<4>, %rq<4>, %rs<4>, %ru<4>, %rv<4>, %rw<4>;
    .reg .pred %oob, %pz, %p_has;"#
    );
    let _ = writeln!(
        out,
        r#"
    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mov.u32 %tid_g, %tid.x;
    mad.lo.u32 %tid_g, %r_ctaid, %r_ntid, %tid_g;

    ld.param.u32 %n, [p_n];
    shl.b32 %total_pts, %n, 2;
    setp.ge.u32 %oob, %tid_g, %total_pts;
    @%oob ret;

    ld.param.u64 %wev, [p_wave_evals];
    ld.param.u64 %sel_ptrs, [p_sel_ptrs];
    ld.param.u64 %ch_p, [p_ch];
    ld.param.u64 %q_out, [p_q_out];
    ld.param.u32 %log_n, [p_log_n];
    ld.param.u32 %k_base, [p_k_base];
    ld.param.u32 %npolys, [p_num_polys];

    shr.u32 %local_k, %tid_g, %log_n;
    add.u32 %coset_k, %k_base, %local_k;
    sub.u32 %mask, %n, 1;
    and.b32 %j, %tid_g, %mask;
    add.u32 %jw, %j, 1;
    and.b32 %jw, %jw, %mask;

    // Flat byte offset into `8 * n` selector arrays: `(coset_k * n + j) * 32`.
    shl.b32 %idx, %coset_k, %log_n;
    add.u32 %idx, %idx, %j;
    mul.wide.u32 %sel_off, %idx, 32;

    // Load wire evaluations `a, b, c, d` at `j` and `a_w, b_w, d_w` at `j_w`.
    // Layout in `wev`: polynomial `(local_k * npolys + p)` is `[z, a, b, c, d, (pi)]`.
    mul.lo.u32 %base_p, %local_k, %npolys;"#
    );

    // Helper closure to load wave poly `(base_p + p_off)` at index reg (`%j` or
    // `%jw`)
    let load_wave_poly =
        |out: &mut String, dst: &str, p_off: u32, idx_reg: &str| {
            let _ = writeln!(
                out,
                "    add.u32 %idx, %base_p, {p_off};\n    \
             shl.b32 %idx, %idx, %log_n;\n    \
             add.u32 %idx, %idx, %{idx_reg};\n    \
             mul.wide.u32 %off, %idx, 32;\n    \
             add.u64 %addr, %wev, %off;"
            );
            emit_fr_load(out, "global", dst, "addr", 0);
        };

    load_wave_poly(out, "ra", 1, "j");
    load_wave_poly(out, "rb", 2, "j");
    load_wave_poly(out, "rc", 3, "j");
    load_wave_poly(out, "rd", 4, "j");
    load_wave_poly(out, "raw", 1, "jw");
    load_wave_poly(out, "rbw", 2, "jw");
    load_wave_poly(out, "rdw", 4, "jw");

    emit_fr_set_zero(out, "rt");
    emit_fr_mul_call(out, "rab", "ra", "rb");

    // 1. Arithmetic widget (`q_arith` = sel[6])
    emit_sel_load(out, "rp", 6);
    emit_fr_is_zero(out, "pz", "rp");
    let _ = writeln!(out, "    @%pz bra L_Q_RANGE;");
    emit_sel_load(out, "rx", 0); // q_m
    emit_fr_mul_call(out, "rx", "rab", "rx");
    emit_sel_load(out, "ry", 1); // q_l
    emit_fr_mul_call(out, "ry", "ra", "ry");
    emit_fr_add(out, "rx", "rx", "ry");
    emit_sel_load(out, "ry", 2); // q_r
    emit_fr_mul_call(out, "ry", "rb", "ry");
    emit_fr_add(out, "rx", "rx", "ry");
    emit_sel_load(out, "ry", 3); // q_o
    emit_fr_mul_call(out, "ry", "rc", "ry");
    emit_fr_add(out, "rx", "rx", "ry");
    emit_sel_load(out, "ry", 4); // q_f
    emit_fr_mul_call(out, "ry", "rd", "ry");
    emit_fr_add(out, "rx", "rx", "ry");
    emit_sel_load(out, "ry", 5); // q_c
    emit_fr_add(out, "rx", "rx", "ry");
    emit_fr_mul_call(out, "rx", "rx", "rp");
    emit_fr_add(out, "rt", "rt", "rx");

    // 2. Range widget (`q_range` = sel[7], optional)
    let _ = writeln!(
        out,
        "L_Q_RANGE:\n    ld.global.u64 %sp, [%sel_ptrs + 56];\n    \
         setp.eq.u64 %pz, %sp, 0;\n    @%pz bra L_Q_LOGIC;\n    \
         add.u64 %addr, %sp, %sel_off;"
    );
    emit_fr_load(out, "global", "rp", "addr", 0);
    emit_fr_is_zero(out, "pz", "rp");
    let _ = writeln!(out, "    @%pz bra L_Q_LOGIC;");
    // b1 = delta(c - 4*d)
    emit_fr_add(out, "ry", "rd", "rd");
    emit_fr_add(out, "ry", "ry", "ry");
    emit_fr_sub(out, "ry", "rc", "ry");
    emit_fr_delta(out, "rx", "ry", "rz");
    // b2 = delta(b - 4*c) * range_k1
    emit_fr_add(out, "ry", "rc", "rc");
    emit_fr_add(out, "ry", "ry", "ry");
    emit_fr_sub(out, "ry", "rb", "ry");
    emit_fr_delta(out, "ry", "ry", "rz");
    emit_ch_load(out, "rz", 17);
    emit_fr_mul_call(out, "ry", "ry", "rz");
    emit_fr_add(out, "rx", "rx", "ry");
    // b3 = delta(a - 4*b) * range_k2
    emit_fr_add(out, "ry", "rb", "rb");
    emit_fr_add(out, "ry", "ry", "ry");
    emit_fr_sub(out, "ry", "ra", "ry");
    emit_fr_delta(out, "ry", "ry", "rz");
    emit_ch_load(out, "rz", 18);
    emit_fr_mul_call(out, "ry", "ry", "rz");
    emit_fr_add(out, "rx", "rx", "ry");
    // b4 = delta(d_w - 4*a) * range_k3
    emit_fr_add(out, "ry", "ra", "ra");
    emit_fr_add(out, "ry", "ry", "ry");
    emit_fr_sub(out, "ry", "rdw", "ry");
    emit_fr_delta(out, "ry", "ry", "rz");
    emit_ch_load(out, "rz", 19);
    emit_fr_mul_call(out, "ry", "ry", "rz");
    emit_fr_add(out, "rx", "rx", "ry");
    // t_1 += rsum * q_range * range_ch
    emit_fr_mul_call(out, "rx", "rx", "rp");
    emit_ch_load(out, "rz", 16);
    emit_fr_mul_call(out, "rx", "rx", "rz");
    emit_fr_add(out, "rt", "rt", "rx");

    // 3. Logic widget (`q_logic` = sel[8], optional)
    let _ = writeln!(
        out,
        "L_Q_LOGIC:\n    ld.global.u64 %sp, [%sel_ptrs + 64];\n    \
         setp.eq.u64 %pz, %sp, 0;\n    @%pz bra L_Q_FIXED;\n    \
         add.u64 %addr, %sp, %sel_off;"
    );
    emit_fr_load(out, "global", "rw", "addr", 0); // q_logic in %rw
    emit_fr_is_zero(out, "pz", "rw");
    let _ = writeln!(out, "    @%pz bra L_Q_FIXED;");
    // rp = la = a_w - 4*a, rq = lb = b_w - 4*b, rs = ld = d_w - 4*d
    emit_fr_add(out, "ry", "ra", "ra");
    emit_fr_add(out, "ry", "ry", "ry");
    emit_fr_sub(out, "rp", "raw", "ry");
    emit_fr_add(out, "ry", "rb", "rb");
    emit_fr_add(out, "ry", "ry", "ry");
    emit_fr_sub(out, "rq", "rbw", "ry");
    emit_fr_add(out, "ry", "rd", "rd");
    emit_fr_add(out, "ry", "ry", "ry");
    emit_fr_sub(out, "rs", "rdw", "ry");
    // rx = c0 + c1 + c2 + c3
    emit_fr_delta(out, "rx", "rp", "rz"); // c0
    emit_fr_delta(out, "ry", "rq", "rz");
    emit_ch_load(out, "rz", 21); // logic_k1
    emit_fr_mul_call(out, "ry", "ry", "rz");
    emit_fr_add(out, "rx", "rx", "ry");
    emit_fr_delta(out, "ry", "rs", "rz");
    emit_ch_load(out, "rz", 22); // logic_k2
    emit_fr_mul_call(out, "ry", "ry", "rz");
    emit_fr_add(out, "rx", "rx", "ry");
    // ru = la * lb; c3 = (c - la_lb) * logic_k3
    emit_fr_mul_call(out, "ru", "rp", "rq");
    emit_fr_sub(out, "ry", "rc", "ru");
    emit_ch_load(out, "rz", 23); // logic_k3
    emit_fr_mul_call(out, "ry", "ry", "rz");
    emit_fr_add(out, "rx", "rx", "ry");
    // delta_xor_and:
    // rv = apb = la + lb; rp = apb_sq = apb * apb; rq = sq_sum = apb_sq -
    // 2*la_lb
    emit_fr_add(out, "rv", "rp", "rq");
    emit_fr_mul_call(out, "rp", "rv", "rv");
    emit_fr_add(out, "ru", "ru", "ru");
    emit_fr_sub(out, "rq", "rp", "ru"); // sq_sum
    // rq = eighteen_sq_sum = 2 * (8 * sq_sum + sq_sum)
    emit_fr_add(out, "ru", "rq", "rq");
    emit_fr_add(out, "ru", "ru", "ru");
    emit_fr_add(out, "ru", "ru", "ru");
    emit_fr_add(out, "rq", "ru", "rq");
    emit_fr_add(out, "rq", "rq", "rq");
    // rv = three_apb = 2*apb + apb
    emit_fr_add(out, "ru", "rv", "rv");
    emit_fr_add(out, "rv", "ru", "rv");
    // ru = nine_apb = 2*three_apb + three_apb; ry = eighteen_apb = 2*nine_apb
    emit_fr_add(out, "ru", "rv", "rv");
    emit_fr_add(out, "ru", "ru", "rv");
    emit_fr_add(out, "ry", "ru", "ru"); // eighteen_apb
    // rp = eighty_one_apb = 3 * (eighteen_apb + nine_apb)
    emit_fr_add(out, "rp", "ry", "ru");
    emit_fr_add(out, "rz", "rp", "rp");
    emit_fr_add(out, "rp", "rz", "rp");
    // inner0 = 4*c - eighteen_apb + 81
    emit_fr_add(out, "ru", "rc", "rc");
    emit_fr_add(out, "ru", "ru", "ru");
    emit_fr_sub(out, "ru", "ru", "ry");
    emit_ch_load(out, "rz", 25); // 81
    emit_fr_add(out, "ru", "ru", "rz");
    // inner1 = c * inner0 + eighteen_sq_sum
    emit_fr_mul_call(out, "ru", "rc", "ru");
    emit_fr_add(out, "ru", "ru", "rq");
    // f_inner = inner1 - eighty_one_apb + 83
    emit_fr_sub(out, "ru", "ru", "rp");
    emit_ch_load(out, "rz", 26); // 83
    emit_fr_add(out, "ru", "ru", "rz");
    // f_val = c * f_inner; 2*f_val in ru
    emit_fr_mul_call(out, "ru", "rc", "ru");
    emit_fr_add(out, "ru", "ru", "ru");
    // rp = three_c = 3*ld; rq = nine_c = 3*three_c
    emit_fr_add(out, "rp", "rs", "rs");
    emit_fr_add(out, "rp", "rp", "rs");
    emit_fr_add(out, "rq", "rp", "rp");
    emit_fr_add(out, "rq", "rq", "rp");
    // e_val = (three_apb + three_c) - 2*f_val (in ry)
    emit_fr_add(out, "ry", "rv", "rp");
    emit_fr_sub(out, "ry", "ry", "ru");
    // b_val = q_c * (nine_c - three_apb) (in rz)
    emit_fr_sub(out, "rz", "rq", "rv");
    emit_sel_load(out, "rp", 5); // q_c
    emit_fr_mul_call(out, "rz", "rp", "rz");
    // c4 = (b_val + e_val) * logic_k4
    emit_fr_add(out, "ry", "rz", "ry");
    emit_ch_load(out, "rz", 24); // logic_k4
    emit_fr_mul_call(out, "ry", "ry", "rz");
    // t_1 += (l_sum * q_logic) * logic_ch
    emit_fr_add(out, "rx", "rx", "ry");
    emit_fr_mul_call(out, "rx", "rw", "rx");
    emit_ch_load(out, "rz", 20); // logic_ch
    emit_fr_mul_call(out, "rx", "rx", "rz");
    emit_fr_add(out, "rt", "rt", "rx");

    // 4. Fixed-base ECC widget (`q_fixed` = sel[9], optional)
    let _ = writeln!(
        out,
        "L_Q_FIXED:\n    ld.global.u64 %sp, [%sel_ptrs + 72];\n    \
         setp.eq.u64 %pz, %sp, 0;\n    @%pz bra L_Q_VAR;\n    \
         add.u64 %addr, %sp, %sel_off;"
    );
    emit_fr_load(out, "global", "rw", "addr", 0); // q_fixed
    emit_fr_is_zero(out, "pz", "rw");
    let _ = writeln!(out, "    @%pz bra L_Q_VAR;");
    // rp = bit = d_w - 2*d; rq = bit^2; rx = bit * (bit^2 - 1)
    emit_fr_add(out, "ry", "rd", "rd");
    emit_fr_sub(out, "rp", "rdw", "ry");
    emit_fr_mul_call(out, "rq", "rp", "rp");
    emit_ch_load(out, "rv", 13); // one
    emit_fr_sub(out, "ry", "rq", "rv");
    emit_fr_mul_call(out, "rx", "rp", "ry");
    // rs = y_alpha = bit_sq * (q_r - 1) + 1
    emit_sel_load(out, "ry", 2); // q_r
    emit_fr_sub(out, "ry", "ry", "rv");
    emit_fr_mul_call(out, "rs", "rq", "ry");
    emit_fr_add(out, "rs", "rs", "rv");
    // ru = x_alpha = bit * q_l
    emit_sel_load(out, "ry", 1); // q_l
    emit_fr_mul_call(out, "ru", "rp", "ry");
    // xy_cons = (bit * q_c - c) * fixed_k1
    emit_sel_load(out, "ry", 5); // q_c
    emit_fr_mul_call(out, "ry", "rp", "ry");
    emit_fr_sub(out, "ry", "ry", "rc");
    emit_ch_load(out, "rz", 28); // fixed_k1
    emit_fr_mul_call(out, "ry", "ry", "rz");
    emit_fr_add(out, "rx", "rx", "ry");
    // rv = d_term = (c * ab) * edwards_d
    emit_fr_mul_call(out, "rv", "rc", "rab");
    emit_ch_load(out, "rz", 31); // edwards_d
    emit_fr_mul_call(out, "rv", "rv", "rz");
    // x_cons = ((a_w + a_w * d_term) - (a * y_alpha + b * x_alpha)) * fixed_k2
    emit_fr_mul_call(out, "ry", "raw", "rv");
    emit_fr_add(out, "ry", "raw", "ry");
    emit_fr_mul_call(out, "rz", "ra", "rs");
    emit_fr_mul_call(out, "rp", "rb", "ru");
    emit_fr_add(out, "rz", "rz", "rp");
    emit_fr_sub(out, "ry", "ry", "rz");
    emit_ch_load(out, "rz", 29); // fixed_k2
    emit_fr_mul_call(out, "ry", "ry", "rz");
    emit_fr_add(out, "rx", "rx", "ry");
    // y_cons = ((b_w - b_w * d_term) - (b * y_alpha + a * x_alpha)) * fixed_k3
    emit_fr_mul_call(out, "ry", "rbw", "rv");
    emit_fr_sub(out, "ry", "rbw", "ry");
    emit_fr_mul_call(out, "rz", "rb", "rs");
    emit_fr_mul_call(out, "rp", "ra", "ru");
    emit_fr_add(out, "rz", "rz", "rp");
    emit_fr_sub(out, "ry", "ry", "rz");
    emit_ch_load(out, "rz", 30); // fixed_k3
    emit_fr_mul_call(out, "ry", "ry", "rz");
    emit_fr_add(out, "rx", "rx", "ry");
    // t_1 += id * q_fixed * fixed_ch
    emit_fr_mul_call(out, "rx", "rx", "rw");
    emit_ch_load(out, "rz", 27); // fixed_ch
    emit_fr_mul_call(out, "rx", "rx", "rz");
    emit_fr_add(out, "rt", "rt", "rx");

    // 5. Variable-base ECC widget (`q_var` = sel[10], optional)
    let _ = writeln!(
        out,
        "L_Q_VAR:\n    ld.global.u64 %sp, [%sel_ptrs + 80];\n    \
         setp.eq.u64 %pz, %sp, 0;\n    @%pz bra L_Q_PI;\n    \
         add.u64 %addr, %sp, %sel_off;"
    );
    emit_fr_load(out, "global", "rw", "addr", 0); // q_var
    emit_fr_is_zero(out, "pz", "rw");
    let _ = writeln!(out, "    @%pz bra L_Q_PI;");
    // rx = xy_cons = a * d - d_w
    emit_fr_mul_call(out, "rx", "ra", "rd");
    emit_fr_sub(out, "rx", "rx", "rdw");
    // rp = y1_x2 = b * c; rq = y1_y2 = b * d; rs = x1_x2 = a * c
    emit_fr_mul_call(out, "rp", "rb", "rc");
    emit_fr_mul_call(out, "rq", "rb", "rd");
    emit_fr_mul_call(out, "rs", "ra", "rc");
    // ru = d_prod = (edwards_d * d_w) * y1_x2
    emit_ch_load(out, "rz", 31); // edwards_d
    emit_fr_mul_call(out, "ru", "rz", "rdw");
    emit_fr_mul_call(out, "ru", "ru", "rp");
    // x3_cons = ((d_w + y1_x2) - (a_w + a_w * d_prod)) * var_k1
    emit_fr_add(out, "ry", "rdw", "rp");
    emit_fr_mul_call(out, "rz", "raw", "ru");
    emit_fr_add(out, "rz", "raw", "rz");
    emit_fr_sub(out, "ry", "ry", "rz");
    emit_ch_load(out, "rz", 33); // var_k1
    emit_fr_mul_call(out, "ry", "ry", "rz");
    emit_fr_add(out, "rx", "rx", "ry");
    // y3_cons = ((y1_y2 + x1_x2) - (b_w - b_w * d_prod)) * var_k2
    emit_fr_add(out, "ry", "rq", "rs");
    emit_fr_mul_call(out, "rz", "rbw", "ru");
    emit_fr_sub(out, "rz", "rbw", "rz");
    emit_fr_sub(out, "ry", "ry", "rz");
    emit_ch_load(out, "rz", 34); // var_k2
    emit_fr_mul_call(out, "ry", "ry", "rz");
    emit_fr_add(out, "rx", "rx", "ry");
    // t_1 += id * q_var * var_ch
    emit_fr_mul_call(out, "rx", "rx", "rw");
    emit_ch_load(out, "rz", 32); // var_ch
    emit_fr_mul_call(out, "rx", "rx", "rz");
    emit_fr_add(out, "rt", "rt", "rx");

    // 6. Public inputs (`pi_ev`, present iff `npolys == 6`)
    let _ = writeln!(
        out,
        "L_Q_PI:\n    setp.eq.u32 %p_has, %npolys, 6;\n    @!%p_has bra L_Q_PERM;"
    );
    load_wave_poly(out, "rx", 5, "j");
    emit_fr_add(out, "rt", "rt", "rx");

    // 7. Permutation widget + L_1 check (`raw, rbw, rdw, rab` are now free!)
    let _ = writeln!(out, "L_Q_PERM:");
    load_wave_poly(out, "raw", 0, "j"); // z_j
    load_wave_poly(out, "rbw", 0, "jw"); // z_jw
    emit_sel_load(out, "rdw", 15); // x = linear_evals[k*n + j]

    let _ = writeln!(
        out,
        "    ld.global.u64 %has_ib, [%ch_p + {}];\n    \
         setp.eq.u64 %pz, %has_ib, 0;\n    @%pz bra L_Q_PERM_NOINV;",
        35 * 32
    );
    // Factored beta path (`has_inv_beta == true`)
    emit_ch_load(out, "rp", 7); // inv_beta
    emit_ch_load(out, "rq", 8); // gamma_over_beta
    emit_fr_mul_call(out, "ra", "ra", "rp");
    emit_fr_add(out, "ra", "ra", "rq"); // a_gb
    emit_fr_mul_call(out, "rb", "rb", "rp");
    emit_fr_add(out, "rb", "rb", "rq"); // b_gb
    emit_fr_mul_call(out, "rc", "rc", "rp");
    emit_fr_add(out, "rc", "rc", "rq"); // c_gb
    emit_fr_mul_call(out, "rd", "rd", "rp");
    emit_fr_add(out, "rd", "rd", "rq"); // d_gb
    // id_term = (a_gb + x)(b_gb + k1*x)(c_gb + k2*x)(d_gb + k3*x) * z_j
    emit_fr_add(out, "rx", "ra", "rdw");
    emit_ch_load(out, "rz", 10); // k1
    emit_fr_mul_call(out, "ry", "rz", "rdw");
    emit_fr_add(out, "ry", "rb", "ry");
    emit_fr_mul_call(out, "rx", "rx", "ry");
    emit_ch_load(out, "rz", 11); // k2
    emit_fr_mul_call(out, "ry", "rz", "rdw");
    emit_fr_add(out, "ry", "rc", "ry");
    emit_ch_load(out, "rz", 12); // k3
    emit_fr_mul_call(out, "ru", "rz", "rdw");
    emit_fr_add(out, "ru", "rd", "ru");
    emit_fr_mul_call(out, "ry", "ry", "ru");
    emit_fr_mul_call(out, "rx", "rx", "ry");
    emit_fr_mul_call(out, "rx", "rx", "raw"); // id_term
    // copy_term = (a_gb + s1)(b_gb + s2)(c_gb + s3)(d_gb + s4) * z_jw
    emit_sel_load(out, "rz", 11);
    emit_fr_add(out, "ry", "ra", "rz");
    emit_sel_load(out, "rz", 12);
    emit_fr_add(out, "ru", "rb", "rz");
    emit_fr_mul_call(out, "ry", "ry", "ru");
    emit_sel_load(out, "rz", 13);
    emit_fr_add(out, "rv", "rc", "rz");
    emit_sel_load(out, "rz", 14);
    emit_fr_add(out, "ru", "rd", "rz");
    emit_fr_mul_call(out, "rv", "rv", "ru");
    emit_fr_mul_call(out, "ry", "ry", "rv");
    emit_fr_mul_call(out, "ry", "ry", "rbw"); // copy_term
    emit_fr_sub(out, "rx", "rx", "ry");
    emit_ch_load(out, "rz", 9); // beta4_alpha
    emit_fr_mul_call(out, "rx", "rx", "rz");
    let _ = writeln!(out, "    bra L_Q_L1;");

    // Unfactored beta == 0 fallback path
    let _ = writeln!(out, "L_Q_PERM_NOINV:");
    emit_ch_load(out, "rq", 6); // gamma
    emit_fr_add(out, "ra", "ra", "rq");
    emit_fr_add(out, "rb", "rb", "rq");
    emit_fr_add(out, "rc", "rc", "rq");
    emit_fr_add(out, "rd", "rd", "rq");
    emit_ch_load(out, "rp", 2); // beta
    emit_fr_mul_call(out, "ry", "rp", "rdw");
    emit_fr_add(out, "rx", "ra", "ry");
    emit_ch_load(out, "rz", 3); // beta_k1
    emit_fr_mul_call(out, "ry", "rz", "rdw");
    emit_fr_add(out, "ry", "rb", "ry");
    emit_fr_mul_call(out, "rx", "rx", "ry");
    emit_ch_load(out, "rz", 4); // beta_k2
    emit_fr_mul_call(out, "ry", "rz", "rdw");
    emit_fr_add(out, "ry", "rc", "ry");
    emit_ch_load(out, "rz", 5); // beta_k3
    emit_fr_mul_call(out, "ru", "rz", "rdw");
    emit_fr_add(out, "ru", "rd", "ru");
    emit_fr_mul_call(out, "ry", "ry", "ru");
    emit_fr_mul_call(out, "rx", "rx", "ry");
    emit_fr_mul_call(out, "rx", "rx", "raw");
    emit_sel_load(out, "rz", 11);
    emit_fr_mul_call(out, "rz", "rp", "rz");
    emit_fr_add(out, "ry", "ra", "rz");
    emit_sel_load(out, "rz", 12);
    emit_fr_mul_call(out, "rz", "rp", "rz");
    emit_fr_add(out, "ru", "rb", "rz");
    emit_fr_mul_call(out, "ry", "ry", "ru");
    emit_sel_load(out, "rz", 13);
    emit_fr_mul_call(out, "rz", "rp", "rz");
    emit_fr_add(out, "rv", "rc", "rz");
    emit_sel_load(out, "rz", 14);
    emit_fr_mul_call(out, "rz", "rp", "rz");
    emit_fr_add(out, "ru", "rd", "rz");
    emit_fr_mul_call(out, "rv", "rv", "ru");
    emit_fr_mul_call(out, "ry", "ry", "rv");
    emit_fr_mul_call(out, "ry", "ry", "rbw");
    emit_fr_sub(out, "rx", "rx", "ry");
    emit_ch_load(out, "rz", 0); // alpha
    emit_fr_mul_call(out, "rx", "rx", "rz");

    // 8. L_1 check + vanishing_inv[coset_k] multiply + store to
    //    `q_out[coset_k*n + j]`
    let _ = writeln!(out, "L_Q_L1:");
    emit_sel_load(out, "ry", 16); // l1_evals
    emit_ch_load(out, "rz", 1); // alpha_sq
    emit_fr_mul_call(out, "ry", "ry", "rz");
    emit_ch_load(out, "rz", 13); // one
    emit_fr_sub(out, "rz", "raw", "rz"); // z_j - 1
    emit_fr_mul_call(out, "ry", "rz", "ry");
    emit_fr_add(out, "rx", "rx", "ry");
    emit_fr_add(out, "rt", "rt", "rx");
    // Load vanishing_inv[coset_k] from ch_p + (36 + coset_k) * 32
    let _ = writeln!(
        out,
        "    add.u32 %idx, %coset_k, 36;\n    \
         mul.wide.u32 %off, %idx, 32;\n    \
         add.u64 %addr, %ch_p, %off;"
    );
    emit_fr_load(out, "global", "ry", "addr", 0);
    emit_fr_mul_call(out, "rt", "rt", "ry");
    let _ = writeln!(out, "    add.u64 %addr, %q_out, %sel_off;");
    emit_fr_store(out, "global", "addr", 0, "rt");
    let _ = writeln!(out, "    ret;\n}}");

    // Kernel: quotient_radix8_combine — performs the 8-point inverse DFT +
    // coset inv_twiddle + gen_inv_t_scaled + gen_inv_sn directly in VRAM,
    // writing `[t_low, t_mid, t_high, t_fourth[0..n], extra_v4[0..16]]`
    // (halving DtoH bandwidth from 16 MB -> 8 MB at 2^16!) and setting atomic
    // flags bit 0 (`v7 != 0`, unsatisfied) or bit 1 (`extra_tail` overflow).
    let _ = writeln!(
        out,
        r#"
.visible .entry quotient_radix8_combine(
    .param .u64 p_iffts,
    .param .u64 p_inv_twiddles,
    .param .u64 p_gen_inv_t,
    .param .u64 p_consts,
    .param .u64 p_t_out,
    .param .u64 p_flags,
    .param .u32 p_n
)
{{
    .reg .u32 %t, %r_ctaid, %r_ntid, %n, %idx, %dummy;
    .reg .u64 %iffts, %inv_tw, %gen_t, %consts, %t_out, %flags, %off, %addr;
    .reg .u64 %ra<4>, %rb<4>, %rc<4>, %rd<4>;
    .reg .u64 %eva<4>, %evb<4>, %evc<4>, %evd<4>;
    .reg .u64 %oda<4>, %odb<4>, %odc<4>, %odd<4>;
    .reg .u64 %rw<4>, %rgt<4>, %rv<4>, %rsn<4>;
    .reg .pred %oob, %pz, %p_lt16;"#
    );
    let _ = writeln!(
        out,
        r#"
    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mov.u32 %t, %tid.x;
    mad.lo.u32 %t, %r_ctaid, %r_ntid, %t;

    ld.param.u32 %n, [p_n];
    setp.ge.u32 %oob, %t, %n;
    @%oob ret;

    ld.param.u64 %iffts, [p_iffts];
    ld.param.u64 %inv_tw, [p_inv_twiddles];
    ld.param.u64 %gen_t, [p_gen_inv_t];
    ld.param.u64 %consts, [p_consts];
    ld.param.u64 %t_out, [p_t_out];
    ld.param.u64 %flags, [p_flags];"#
    );

    let emit_u_load = |out: &mut String, dst: &str, k: u32| {
        if k == 0 {
            let _ = writeln!(
                out,
                "    mul.wide.u32 %off, %t, 32;\n    add.u64 %addr, %iffts, %off;"
            );
            emit_fr_load(out, "global", dst, "addr", 0);
        } else {
            let _ = writeln!(
                out,
                "    mad.lo.u32 %idx, {k}, %n, %t;\n    mul.wide.u32 %off, %idx, 32;\n    add.u64 %addr, %iffts, %off;"
            );
            emit_fr_load(out, "global", dst, "addr", 0);
            let tw_k = k - 1;
            let _ = writeln!(
                out,
                "    mad.lo.u32 %idx, {tw_k}, %n, %t;\n    mul.wide.u32 %off, %idx, 32;\n    add.u64 %addr, %inv_tw, %off;"
            );
            emit_fr_load(out, "global", "rv", "addr", 0);
            emit_fr_mul_call(out, dst, dst, "rv");
        }
    };

    // Load w2 from consts[1] (+32)
    emit_fr_load(out, "global", "rw", "consts", 32);

    // Even 4-point DFT: u0, u4, u2, u6 -> eva, evb, evc, evd (ev0..ev3)
    emit_u_load(out, "ra", 0);
    emit_u_load(out, "rb", 4);
    emit_fr_add(out, "rc", "ra", "rb"); // e0
    emit_fr_sub(out, "rd", "ra", "rb"); // e1
    emit_u_load(out, "ra", 2);
    emit_u_load(out, "rb", 6);
    emit_fr_add(out, "eva", "ra", "rb"); // e2 (temp)
    emit_fr_sub(out, "evb", "ra", "rb");
    emit_fr_mul_call(out, "evb", "evb", "rw"); // e3 = (u2 - u6) * w2
    emit_fr_sub(out, "evc", "rc", "eva"); // ev2 = e0 - e2
    emit_fr_add(out, "eva", "rc", "eva"); // ev0 = e0 + e2
    emit_fr_sub(out, "evd", "rd", "evb"); // ev3 = e1 - e3
    emit_fr_add(out, "evb", "rd", "evb"); // ev1 = e1 + e3

    // Odd 4-point DFT: u1, u5, u3, u7 -> oda, odb, odc, odd (od0..od3)
    emit_u_load(out, "ra", 1);
    emit_u_load(out, "rb", 5);
    emit_fr_add(out, "rc", "ra", "rb"); // o0
    emit_fr_sub(out, "rd", "ra", "rb"); // o1
    emit_u_load(out, "ra", 3);
    emit_u_load(out, "rb", 7);
    emit_fr_add(out, "oda", "ra", "rb"); // o2 (temp)
    emit_fr_sub(out, "odb", "ra", "rb");
    emit_fr_mul_call(out, "odb", "odb", "rw"); // o3 = (u3 - u7) * w2
    emit_fr_sub(out, "odc", "rc", "oda");
    emit_fr_mul_call(out, "odc", "odc", "rw"); // od2 = (o0 - o2) * w2
    emit_fr_add(out, "oda", "rc", "oda"); // od0 = o0 + o2
    emit_fr_add(out, "ra", "rd", "odb"); // o1 + o3
    emit_fr_sub(out, "rb", "rd", "odb"); // o1 - o3
    emit_fr_load(out, "global", "rw", "consts", 0); // w1
    emit_fr_mul_call(out, "odb", "ra", "rw"); // od1 = (o1 + o3) * w1
    emit_fr_load(out, "global", "rw", "consts", 64); // w3
    emit_fr_mul_call(out, "odd", "rb", "rw"); // od3 = (o1 - o3) * w3

    // Load gen_inv_t_scaled[t]
    let _ = writeln!(
        out,
        "    mul.wide.u32 %off, %t, 32;\n    add.u64 %addr, %gen_t, %off;"
    );
    emit_fr_load(out, "global", "rgt", "addr", 0);

    // Emit v0..v3 scaled by gt * sn[0..4] to t_out[s*n + t]
    for (s, (ev, od)) in [
        ("eva", "oda"),
        ("evb", "odb"),
        ("evc", "odc"),
        ("evd", "odd"),
    ]
    .into_iter()
    .enumerate()
    {
        let sn_off = (3 + s) * 32;
        emit_fr_add(out, "rv", ev, od);
        emit_fr_mul_call(out, "rv", "rv", "rgt");
        emit_fr_load(out, "global", "rsn", "consts", sn_off);
        emit_fr_mul_call(out, "rv", "rv", "rsn");
        let _ = writeln!(
            out,
            "    mad.lo.u32 %idx, {s}, %n, %t;\n    mul.wide.u32 %off, %idx, 32;\n    add.u64 %addr, %t_out, %off;"
        );
        emit_fr_store(out, "global", "addr", 0, "rv");
    }

    // v4 = ev0 - od0 -> store scaled into t_out[4*n + t] if t < 16, else flag
    // overflow if nonzero
    emit_fr_sub(out, "rv", "eva", "oda");
    let _ = writeln!(
        out,
        "    setp.lt.u32 %p_lt16, %t, 16;\n    @!%p_lt16 bra L_R8_V4_HI;"
    );
    emit_fr_mul_call(out, "rv", "rv", "rgt");
    emit_fr_load(out, "global", "rsn", "consts", 7 * 32); // sn[4]
    emit_fr_mul_call(out, "rv", "rv", "rsn");
    let _ = writeln!(
        out,
        "    mad.lo.u32 %idx, 4, %n, %t;\n    mul.wide.u32 %off, %idx, 32;\n    add.u64 %addr, %t_out, %off;"
    );
    emit_fr_store(out, "global", "addr", 0, "rv");
    let _ = writeln!(out, "    bra L_R8_V5;\nL_R8_V4_HI:");
    emit_fr_is_zero(out, "pz", "rv");
    let _ = writeln!(
        out,
        "    @%pz bra L_R8_V5;\n    atom.global.or.b32 %dummy, [%flags], 2;"
    );

    // v5 = ev1 - od1, v6 = ev2 - od2 -> flag overflow (bit 1) if nonzero
    let _ = writeln!(out, "L_R8_V5:");
    emit_fr_sub(out, "rv", "evb", "odb");
    emit_fr_is_zero(out, "pz", "rv");
    let _ = writeln!(
        out,
        "    @%pz bra L_R8_V6;\n    atom.global.or.b32 %dummy, [%flags], 2;"
    );
    let _ = writeln!(out, "L_R8_V6:");
    emit_fr_sub(out, "rv", "evc", "odc");
    emit_fr_is_zero(out, "pz", "rv");
    let _ = writeln!(
        out,
        "    @%pz bra L_R8_V7;\n    atom.global.or.b32 %dummy, [%flags], 2;"
    );

    // v7 = ev3 - od3 -> flag unsatisfied (bit 0) if nonzero
    let _ = writeln!(out, "L_R8_V7:");
    emit_fr_sub(out, "rv", "evd", "odd");
    emit_fr_is_zero(out, "pz", "rv");
    let _ = writeln!(
        out,
        "    @%pz ret;\n    atom.global.or.b32 %dummy, [%flags], 1;\n    ret;\n}}"
    );
}

/// Returns the PTX module with all kernels.
pub(crate) fn generate() -> String {
    let mut out = String::from(HEADER);
    emit_fp_funcs(&mut out);
    emit_fr_mul_val_func(&mut out);
    msm::emit_kernels(&mut out);
    poly::emit_kernels(&mut out);
    emit_ntt_kernels(&mut out);
    emit_quotient_eval_kernel(&mut out);
    decode::emit_kernel(&mut out);
    out
}
