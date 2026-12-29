// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! Field arithmetic against the CPU.

use blst::{
    blst_fp, blst_fp_add, blst_fp_cneg, blst_fp_eucl_inverse, blst_fp_mul,
    blst_fp_sqr, blst_fp_sub,
};

use super::*;
use crate::fast_fr::{FastFr, mul_portable};
use crate::gpu_cuda::driver::{CudaBuf, Kernel, Stream};
use crate::gpu_cuda::gpu_runtime;

type Emit = fn(&mut String, &str, &str, &str);

/// Emits a module whose kernel applies every operation of `ops` to each pair
/// `(a, b)`.
fn emit_module(limbs: usize, ops: &[Emit]) -> String {
    let mut out = String::from(HEADER);
    emit_fp_funcs(&mut out);
    let bytes = limbs * 8;
    let params = [("a", "u64"), ("b", "u64"), ("out", "u64"), ("n", "u32")];
    let decls = format!(
        "    .reg .u64 %x<{limbs}>, %y<{limbs}>, %z<{limbs}>, %addr;\n    \
         .reg .pred %p;\n"
    );
    emit_entry(&mut out, "field_ops", &params, &decls, |out| {
        let _ = writeln!(out, "    setp.ge.u32 %p, %gid, %n;\n    @%p ret;");
        emit_index(out, "addr", "a", "gid", bytes);
        emit_load(out, limbs, "global", "x", "addr", 0);
        emit_index(out, "addr", "b", "gid", bytes);
        emit_load(out, limbs, "global", "y", "addr", 0);
        emit_index(out, "addr", "out", "gid", bytes * ops.len());
        for (i, op) in ops.iter().enumerate() {
            op(out, "z", "x", "y");
            emit_store(out, limbs, "global", "addr", i * bytes, "z");
        }
        let _ = writeln!(out, "    ret;");
    });
    out
}

/// Runs `ops` on all pairs of `values`, and passes each pair with its results
/// to `check`.
fn for_all_pairs<const N: usize, const OPS: usize>(
    values: &[[u64; N]],
    ops: [Emit; OPS],
    check: impl Fn([u64; N], [u64; N], [[u64; N]; OPS]),
) {
    let Some(rt) = gpu_runtime() else {
        eprintln!("skipped: no CUDA GPU");
        return;
    };
    rt.drv.bind_ctx().unwrap();
    let module = rt.drv.load_ptx(&emit_module(N, &ops)).unwrap();
    let kernel: Kernel = module.kernel(c"field_ops", 128).unwrap();
    assert_eq!(module.local_bytes(&kernel), 0);

    let pairs = values.iter().flat_map(|a| values.iter().map(|b| (*a, *b)));
    let (a, b): (Vec<_>, Vec<_>) = pairs.unzip();
    let mut results = vec![[[0; N]; OPS]; a.len()];
    let stream = Stream::new(rt.drv).unwrap();
    let bufs = [size_of_val(&a[..]), size_of_val(&b[..])]
        .into_iter()
        .chain([size_of_val(&results[..])])
        .map(|bytes| CudaBuf::alloc(rt.drv, bytes).unwrap())
        .collect::<Vec<_>>();
    stream.upload_and_wait(&bufs[0], &a).unwrap();
    stream.upload_and_wait(&bufs[1], &b).unwrap();
    // SAFETY: the arguments match the kernel and the sizes of the buffers.
    unsafe {
        stream
            .launch(
                kernel,
                a.len(),
                &[
                    (&bufs[0]).into(),
                    (&bufs[1]).into(),
                    (&bufs[2]).into(),
                    a.len().try_into().unwrap(),
                ],
            )
            .unwrap();
        stream.download(&mut results, &bufs[2]).unwrap();
    }
    for ((a, b), results) in a.into_iter().zip(b).zip(results) {
        check(a, b, results);
    }
}

/// Reduced values at the ends of the range, with long carry chains, and
/// without structure.
fn samples<const N: usize>(p: [u64; N], one: [u64; N]) -> Vec<[u64; N]> {
    let minus = |mut a: [u64; N], by: u64| {
        let (limb, mut borrow) = a[0].overflowing_sub(by);
        a[0] = limb;
        for limb in &mut a[1..] {
            (*limb, borrow) = limb.overflowing_sub(borrow.into());
        }
        a
    };
    let half = core::array::from_fn(|i| {
        p[i] >> 1 | p.get(i + 1).map_or(0, |next| next << 63)
    });
    let small = |low| {
        let mut a = [0; N];
        a[0] = low;
        a
    };
    let mut values = vec![
        small(0),
        small(1),
        small(2),
        small(u64::MAX),
        one,
        minus(one, 1),
        minus(p, 1),
        minus(p, 2),
        half,
        minus(half, 1),
    ];
    // Every limb boundary, just below and just above.
    for limb in 1..N {
        let mut power = [0; N];
        power[limb] = 1;
        values.extend([power, minus(power, 1), minus(p, 1 << limb)]);
    }
    for pattern in [u64::MAX, 0xffff_ffff, 0xffff_ffff_0000_0000] {
        let mut a = [pattern; N];
        a[N - 1] = p[N - 1] - 1;
        values.push(a);
    }
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    values.extend((0..64).map(|_| {
        let mut a = core::array::from_fn(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        });
        a[N - 1] %= p[N - 1];
        a
    }));
    values
}

#[test]
fn gpu_cuda_fp_ops_match_blst() {
    let ops: [Emit; 8] = [
        emit_fp_mul,
        |out, dst, a, _| emit_fp_sqr(out, dst, a),
        |out, dst, a, b| emit_fp_mul_sub(out, dst, (a, b), (b, b)),
        // The largest sum of products: `b * b + (p - a) * b` for small `a`.
        |out, dst, a, b| emit_fp_mul_sub(out, dst, (b, b), (a, b)),
        emit_fp_add,
        emit_fp_sub,
        |out, dst, a, _| emit_fp_neg(out, dst, a),
        |out, dst, a, _| emit_fp_pow(out, "INV", dst, a, &FP_P_MINUS_2),
    ];
    for_all_pairs(&samples(FP_P, FP_ONE_MONT), ops, |a, b, results| {
        let (x, y) = (blst_fp { l: a }, blst_fp { l: b });
        let mut expected = [blst_fp::default(); 8];
        let [mul, sqr, diff, diff_rev, add, sub, neg, inv] = &mut expected;
        let mut b_sqr = blst_fp::default();
        // SAFETY: valid pointers to distinct values.
        unsafe {
            blst_fp_mul(mul, &x, &y);
            blst_fp_sqr(sqr, &x);
            blst_fp_sqr(&mut b_sqr, &y);
            blst_fp_sub(diff, mul, &b_sqr);
            blst_fp_sub(diff_rev, &b_sqr, mul);
            blst_fp_add(add, &x, &y);
            blst_fp_sub(sub, &x, &y);
            blst_fp_cneg(neg, &x, true);
            blst_fp_eucl_inverse(inv, &x);
        }
        assert_eq!(results, expected.map(|v| v.l), "{a:x?} {b:x?}");
    });
}

#[test]
fn gpu_cuda_fr_ops_match_cpu() {
    let ops: [Emit; 3] = [emit_fr_mul, emit_fr_add, emit_fr_sub];
    for_all_pairs(&samples(FR_R, FastFr::ONE.0), ops, |a, b, results| {
        let (x, y) = (FastFr(a), FastFr(b));
        let expected =
            [mul_portable(x, y), x.add_portable(y), x.sub_portable(y)];
        assert_eq!(results, expected.map(|v| v.0), "{a:x?} {b:x?}");
    });
}
