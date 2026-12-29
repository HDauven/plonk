// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

use dusk_bls12_381::multiscalar_mul::msm_variable_base;
use dusk_bls12_381::{G1Projective, G2Projective};
use dusk_bytes::Serializable;
use ff::Field;
use rand::SeedableRng;
use rand::rngs::StdRng;

use super::commit::PROOFS_BEFORE_WIRE_TABLE;
use super::fp_vector::{Engine, FpVector, Point, with_vector};
use super::g1_fft::fft;
use super::msm_table::{MsmTable, import_all};
use super::verify::{
    GLV_X_SQ_HI, GLV_X_SQ_LO, glv_straus_blst, msm_variable_base_proj,
};
use super::*;
use crate::fft::EvaluationDomain;
use crate::proof_system::verifier_msm::{
    DYNAMIC_POINT_COUNT, STATIC_POINT_COUNT,
};

#[test]
fn blst_g1_and_scalar_conversions_roundtrip() {
    let mut rng = StdRng::seed_from_u64(0x1234_abcd);
    assert_eq!(
        blst_p1_affine_to_g1(&g1_affine_to_blst(&G1Affine::identity())),
        G1Affine::identity()
    );
    assert_eq!(
        blst_p1_affine_to_g1(&g1_affine_to_blst(&G1Affine::generator())),
        G1Affine::generator()
    );

    for _ in 0..32 {
        let s = BlsScalar::random(&mut rng);
        assert_eq!(scalar_to_blst_le_bytes(&s), s.to_bytes());
        let p = G1Affine::from(G1Projective::generator() * s);
        assert_eq!(blst_p1_affine_to_g1(&g1_affine_to_blst(&p)), p);
        assert_eq!(decode_g1_compressed(&p.to_bytes()), Ok(p));
    }
    assert_eq!(
        decode_g1_compressed(&G1Affine::identity().to_bytes()),
        Ok(G1Affine::identity())
    );

    // Malformed compressed points must be rejected identically.
    let mut no_comp = G1Affine::generator().to_bytes();
    no_comp[0] &= !0x80;
    let mut nonzero_inf = G1Affine::identity().to_bytes();
    nonzero_inf[47] = 1;
    assert!(decode_g1_compressed(&no_comp).is_err());
    assert!(decode_g1_compressed(&nonzero_inf).is_err());
    assert!(decode_g1_compressed(&[0u8; 48]).is_err());
}

#[test]
fn blst_msm_matches_reference_across_sizes() {
    let mut rng = StdRng::seed_from_u64(0xbeef_5678);
    for n in [0usize, 1, 2, 17, 64, 129, 513] {
        let pts: Vec<G1Affine> = (0..n)
            .map(|_| {
                G1Affine::from(
                    G1Projective::generator() * BlsScalar::random(&mut rng),
                )
            })
            .collect();
        let scs: Vec<BlsScalar> =
            (0..n).map(|_| BlsScalar::random(&mut rng)).collect();
        let blst_pts = g1_affines_to_blst(&pts);

        let expected = G1Affine::from(msm_variable_base(&pts, &scs));
        assert_eq!(msm_g1(&blst_pts, &scs), expected, "n={n}");
        assert_eq!(msm_g1_variable_base(&pts, &scs), expected, "var n={n}");
    }

    // Batch of 4 polynomials with different lengths and trailing zeros.
    let n = 300;
    let pts: Vec<G1Affine> = (0..n)
        .map(|_| {
            G1Affine::from(
                G1Projective::generator() * BlsScalar::random(&mut rng),
            )
        })
        .collect();
    let blst_pts = g1_affines_to_blst(&pts);
    let p0: Vec<BlsScalar> =
        (0..n).map(|_| BlsScalar::random(&mut rng)).collect();
    let mut p1: Vec<BlsScalar> =
        (0..150).map(|_| BlsScalar::random(&mut rng)).collect();
    p1.extend_from_slice(&[BlsScalar::zero(); 50]);
    let p2: Vec<BlsScalar> = vec![BlsScalar::zero(); 80];
    let p3: Vec<BlsScalar> =
        (0..11).map(|_| BlsScalar::random(&mut rng)).collect();

    let got = msm_g1_batch(&blst_pts, [&p0, &p1, &p2, &p3]);
    assert_eq!(got[0], G1Affine::from(msm_variable_base(&pts, &p0)));
    assert_eq!(got[1], G1Affine::from(msm_variable_base(&pts, &p1)));
    assert_eq!(got[2], G1Affine::identity());
    assert_eq!(got[3], G1Affine::from(msm_variable_base(&pts, &p3)));
}

#[test]
fn blst_pairing_matches_reference_including_identities() {
    let mut rng = StdRng::seed_from_u64(0xcafe_9999);
    let x = BlsScalar::random(&mut rng);
    let h = G2Affine::generator();
    let x_h = G2Affine::from(G2Projective::generator() * x);
    let lines_h = precompute_g2_lines(&h);
    let lines_x_h = precompute_g2_lines(&x_h);

    // Valid pair: e(-s*G, x*H) * e(s*x*G, H) == 1
    let s = BlsScalar::random(&mut rng);
    let left = G1Affine::from(-(G1Projective::generator() * s));
    let right = G1Affine::from(G1Projective::generator() * (s * x));
    assert!(verify_pairing_lines(&left, &right, &lines_x_h, &lines_h));

    // Invalid pair
    let bad_right = G1Affine::from(G1Projective::generator() * s);
    assert!(!verify_pairing_lines(
        &left, &bad_right, &lines_x_h, &lines_h
    ));

    // Identity edge cases
    assert!(verify_pairing_lines(
        &G1Affine::identity(),
        &G1Affine::identity(),
        &lines_x_h,
        &lines_h
    ));
    assert!(!verify_pairing_lines(
        &G1Affine::identity(),
        &right,
        &lines_x_h,
        &lines_h
    ));
    assert!(!verify_pairing_lines(
        &left,
        &G1Affine::identity(),
        &lines_x_h,
        &lines_h
    ));
}

#[test]
fn wire_commitments_match_polynomial_commitments() {
    let mut rng = StdRng::seed_from_u64(0x1a6e_0001);
    let edges: Vec<BlsScalar> =
        [0, 1, 2, 15, 16, 32767, 32768, (1 << 63) - 1, 1 << 63]
            .into_iter()
            .flat_map(|e| [BlsScalar::from(e), -BlsScalar::from(e)])
            .collect();
    for n in [4usize, 64, 2048] {
        let domain = EvaluationDomain::new(n).unwrap();
        let powers = kzg_powers(BlsScalar::random(&mut rng), n + 6);
        let mut random = |len: usize| -> Vec<BlsScalar> {
            (0..len).map(|_| BlsScalar::random(&mut rng)).collect()
        };

        // Dense, small and mixed witnesses with three or two blinders.
        let mut mixed = random(n);
        for (i, value) in mixed.iter_mut().enumerate() {
            if i % 3 != 0 {
                *value = edges[i % edges.len()];
            }
        }
        let small = (0..n).map(|i| edges[i % edges.len()]).collect();
        let evaluations = [random(n), small, mixed, vec![BlsScalar::zero(); n]];
        let blinders = [random(3), random(3), random(2), random(3)];
        let polynomials: [Vec<BlsScalar>; 4] = core::array::from_fn(|i| {
            let mut polynomial = domain.ifft(&evaluations[i]);
            for (j, b) in blinders[i].iter().enumerate() {
                polynomial[j] -= b;
                polynomial.push(*b);
            }
            polynomial
        });
        let wires: [Vec<BlsScalar>; 4] = core::array::from_fn(|i| {
            [&evaluations[i][..], &blinders[i]].concat()
        });

        let polynomials = polynomials.each_ref().map(Vec::as_slice);
        let wires = wires.each_ref().map(Vec::as_slice);
        let expected = polynomials
            .map(|p| G1Affine::from(msm_variable_base(&powers[..p.len()], p)));
        let tables = CommitTables::default();
        assert_eq!(tables.commit(&powers, polynomials), Some(expected));
        for _ in 0..PROOFS_BEFORE_WIRE_TABLE {
            assert_eq!(tables.commit_wires(&powers, &domain, wires), None);
        }
        for _ in 0..2 {
            let got = tables.commit_wires(&powers, &domain, wires);
            assert_eq!(got, Some(expected), "{n} gates");
        }
    }
}

#[test]
fn degenerate_powers_are_left_to_the_caller() {
    let domain = EvaluationDomain::new(8).unwrap();
    let ones = [BlsScalar::one(); 8];

    // `[τ^i]` is infinity for every `i > 0`.
    let powers = kzg_powers(BlsScalar::zero(), 14);
    assert_eq!(CommitTables::default().commit(&powers, [&ones]), None);

    // `[L_i(τ)]` is infinity for every `i` but one.
    let powers = kzg_powers(domain.group_gen, 14);
    let tables = CommitTables::default();
    assert!(tables.commit(&powers, [&ones]).is_some());
    for _ in 0..=PROOFS_BEFORE_WIRE_TABLE {
        assert_eq!(tables.commit_wires(&powers, &domain, [&ones]), None);
    }
}

#[test]
fn blst_fr_invert_and_glv_match_reference() {
    let mut rng = StdRng::seed_from_u64(0x6176_0001);
    let x_sq_scalar = BlsScalar::from_raw([GLV_X_SQ_LO, GLV_X_SQ_HI, 0, 0]);
    let edge_scalars = [
        BlsScalar::one(),
        -BlsScalar::one(),
        x_sq_scalar,
        x_sq_scalar - BlsScalar::one(),
        x_sq_scalar + BlsScalar::one(),
        -x_sq_scalar,
    ];
    for &s in &edge_scalars {
        let inv = fr_invert_nonzero(&s);
        assert_eq!(inv * s, BlsScalar::one());
        assert_eq!(inv, s.invert().unwrap());
    }
    for _ in 0..64 {
        let s = BlsScalar::random(&mut rng);
        if s != BlsScalar::zero() {
            assert_eq!(fr_invert_nonzero(&s), s.invert().unwrap());
        }
    }

    // Test GLV Straus and GLV 129-bit Pippenger across small and large sizes.
    for n in [1usize, 2, 11, 16, 24, 64, 176] {
        let pts: Vec<G1Affine> = (0..n)
            .map(|_| {
                G1Affine::from(
                    G1Projective::generator() * BlsScalar::random(&mut rng),
                )
            })
            .collect();
        let mut scs: Vec<BlsScalar> =
            (0..n).map(|_| BlsScalar::random(&mut rng)).collect();
        for (i, &es) in edge_scalars.iter().enumerate() {
            if i < n {
                scs[i] = es;
            }
        }
        let blst_pts = g1_affines_to_blst(&pts);
        let sbytes = scalars_to_le_bytes_vec(&scs);
        let expected = G1Affine::from(msm_variable_base(&pts, &scs));
        if n <= 24 {
            assert_eq!(
                blst_p1_to_g1_affine(&glv_straus_blst(&blst_pts, &sbytes)),
                expected,
                "glv_straus mismatch n={n}"
            );
        }
        assert_eq!(
            blst_p1_to_g1_affine(&msm_variable_base_proj(&pts, &scs)),
            expected,
            "msm_variable_base_proj mismatch n={n}"
        );
    }
}

#[test]
fn blst_static_comb_table_matches_reference() {
    let mut rng = StdRng::seed_from_u64(0xc0ab_0001);
    let mut pts: [G1Affine; STATIC_POINT_COUNT] = core::array::from_fn(|_| {
        G1Affine::from(G1Projective::generator() * BlsScalar::random(&mut rng))
    });
    // Include identity slots to exercise `active_mask` skipping.
    pts[2] = G1Affine::identity();
    pts[9] = G1Affine::identity();
    pts[15] = G1Affine::identity();

    let tbl = BlstStaticVerifierTable::new(&pts);
    for trial in 0..8 {
        let mut scs: [BlsScalar; STATIC_POINT_COUNT] =
            core::array::from_fn(|_| BlsScalar::random(&mut rng));
        if trial == 0 {
            scs.fill(BlsScalar::zero());
        } else if trial == 1 {
            scs[0] = BlsScalar::zero();
            scs[7] = -BlsScalar::one();
            scs[8] = BlsScalar::one();
        }
        let expected = G1Affine::from(msm_variable_base(&pts, &scs));
        assert_eq!(
            blst_p1_to_g1_affine(&tbl.eval_serial(&scs)),
            expected,
            "comb table mismatch trial={trial}"
        );
    }

    // All-identity static table edge case.
    let empty_tbl = BlstStaticVerifierTable::new(
        &[G1Affine::identity(); STATIC_POINT_COUNT],
    );
    let scs: [BlsScalar; STATIC_POINT_COUNT] =
        core::array::from_fn(|_| BlsScalar::random(&mut rng));
    assert_eq!(
        blst_p1_to_g1_affine(&empty_tbl.eval_serial(&scs)),
        G1Affine::identity()
    );
}

#[test]
fn blst_pipelined_verify_matches_split() {
    let mut rng = StdRng::seed_from_u64(0x919e_0001);
    let x = BlsScalar::random(&mut rng);
    let h = G2Affine::generator();
    let x_h = G2Affine::from(G2Projective::generator() * x);
    let lines_h = precompute_g2_lines(&h);
    let lines_x_h = precompute_g2_lines(&x_h);

    let static_pts: [G1Affine; STATIC_POINT_COUNT] =
        core::array::from_fn(|i| {
            if i == 3 {
                G1Affine::identity()
            } else {
                G1Affine::from(
                    G1Projective::generator() * BlsScalar::random(&mut rng),
                )
            }
        });
    let static_tbl = BlstStaticVerifierTable::new(&static_pts);
    let static_scs: [BlsScalar; STATIC_POINT_COUNT] =
        core::array::from_fn(|_| BlsScalar::random(&mut rng));
    let mut dyn_pts: [G1Affine; DYNAMIC_POINT_COUNT] =
        core::array::from_fn(|_| {
            G1Affine::from(
                G1Projective::generator() * BlsScalar::random(&mut rng),
            )
        });
    let mut dyn_scs: [BlsScalar; DYNAMIC_POINT_COUNT] =
        core::array::from_fn(|_| BlsScalar::random(&mut rng));
    let w_z =
        G1Affine::from(G1Projective::generator() * BlsScalar::random(&mut rng));
    let w_zw =
        G1Affine::from(G1Projective::generator() * BlsScalar::random(&mut rng));
    let u = BlsScalar::random(&mut rng);

    // Adjust the last dynamic slot so `right == x * (w_z + u * w_zw)`,
    // satisfying `e(-(w_z + u * w_zw), x * H) * e(right, H) == 1`.
    let neg_left_proj = G1Projective::from(w_z) + G1Projective::from(w_zw) * u;
    let target_right = neg_left_proj * x;
    let partial_right = msm_variable_base(&static_pts, &static_scs)
        + msm_variable_base(
            &dyn_pts[..DYNAMIC_POINT_COUNT - 1],
            &dyn_scs[..DYNAMIC_POINT_COUNT - 1],
        );
    dyn_pts[DYNAMIC_POINT_COUNT - 1] =
        G1Affine::from(target_right - partial_right);
    dyn_scs[DYNAMIC_POINT_COUNT - 1] = BlsScalar::one();

    assert!(verify_single_pipelined_blst(
        &static_tbl,
        &static_scs,
        &dyn_pts,
        &dyn_scs,
        &w_z,
        &w_zw,
        &u,
        &lines_x_h,
        &lines_h,
    ));
    // The points of the left sum come first.
    let batch_pts = [&[w_z, w_zw], &dyn_pts[..]].concat();
    let batch_scs = |scs: &[BlsScalar]| [&[BlsScalar::zero(); 2], scs].concat();
    assert!(verify_batch_pipelined_blst(
        &batch_pts,
        &[BlsScalar::one(), u],
        &batch_scs(&dyn_scs),
        Some((&static_tbl, &static_scs)),
        &lines_x_h,
        &lines_h,
    ));

    // Perturb scalar -> both must reject.
    let mut bad_dyn_scs = dyn_scs;
    bad_dyn_scs[0] += BlsScalar::one();
    assert!(!verify_single_pipelined_blst(
        &static_tbl,
        &static_scs,
        &dyn_pts,
        &bad_dyn_scs,
        &w_z,
        &w_zw,
        &u,
        &lines_x_h,
        &lines_h,
    ));
    assert!(!verify_batch_pipelined_blst(
        &batch_pts,
        &[BlsScalar::one(), u],
        &batch_scs(&bad_dyn_scs),
        Some((&static_tbl, &static_scs)),
        &lines_x_h,
        &lines_h,
    ));

    // Identity edge cases: both identity -> accept; only one -> reject.
    let zero_static = [BlsScalar::zero(); STATIC_POINT_COUNT];
    let zero_dyn = [BlsScalar::zero(); DYNAMIC_POINT_COUNT];
    assert!(verify_single_pipelined_blst(
        &static_tbl,
        &zero_static,
        &dyn_pts,
        &zero_dyn,
        &G1Affine::identity(),
        &G1Affine::identity(),
        &u,
        &lines_x_h,
        &lines_h,
    ));
    assert!(!verify_single_pipelined_blst(
        &static_tbl,
        &static_scs,
        &dyn_pts,
        &dyn_scs,
        &G1Affine::identity(),
        &G1Affine::identity(),
        &u,
        &lines_x_h,
        &lines_h,
    ));
    assert!(verify_batch_pipelined_blst(
        &[],
        &[],
        &[],
        None,
        &lines_x_h,
        &lines_h,
    ));
    assert!(!verify_batch_pipelined_blst(
        &[w_z],
        &[BlsScalar::one()],
        &[BlsScalar::zero()],
        None,
        &lines_x_h,
        &lines_h,
    ));
}

fn random_points(rng: &mut StdRng, n: usize) -> Vec<G1Affine> {
    // A random walk is as good as independent points here, and faster.
    let step = G1Projective::generator() * BlsScalar::random(&mut *rng);
    let mut p = G1Projective::generator() * BlsScalar::random(&mut *rng);
    let walk: Vec<_> = (0..n)
        .map(|_| {
            p += step;
            p
        })
        .collect();
    let mut out = vec![G1Affine::identity(); n];
    G1Projective::batch_normalize(&walk, &mut out);
    out
}

#[test]
fn table_msm_matches_reference_for_every_engine_and_shape() {
    let mut rng = StdRng::seed_from_u64(0x7ab1_0001);
    let x_sq = BlsScalar::from_raw([GLV_X_SQ_LO, GLV_X_SQ_HI, 0, 0]);
    let mut edges = vec![BlsScalar::zero(), BlsScalar::one(), x_sq];
    // Scalars whose GLV halves sit at the rounding and sign boundaries, and
    // digits at the signed-window boundaries.
    let half = BlsScalar::from(2).invert().unwrap();
    edges.extend([x_sq * half, x_sq * x_sq * half, x_sq * x_sq]);
    edges.extend((1..18).map(|k| BlsScalar::from(1u64 << (3 * k))));
    let near: Vec<_> = edges
        .iter()
        .flat_map(|e| [*e, e + BlsScalar::one(), e - BlsScalar::one(), -e])
        .collect();

    for n in [1usize, 2, 31, 300, 2100] {
        let mut points = random_points(&mut rng, n);
        let mut dense: Vec<_> =
            (0..n).map(|_| BlsScalar::random(&mut rng)).collect();
        for (d, e) in dense.iter_mut().zip(&near) {
            *d = *e;
        }
        // Equal and opposite points in the same buckets force the doubling,
        // cancellation and infinity paths.
        let mut repeated = dense.clone();
        if n > 200 {
            for k in 0..40 {
                points[100 + k] = points[99];
                repeated[100 + k] = BlsScalar::from(3);
                points[140 + k] = -points[99];
                repeated[140 + k] = BlsScalar::from(3);
            }
            repeated[99] = BlsScalar::from(3);
        }
        let skewed: Vec<_> =
            (0..n).map(|i| BlsScalar::from((i % 3) as u64)).collect();
        let cancelled: Vec<_> = (0..n)
            .map(|i| BlsScalar::from(u64::from((100..180).contains(&i))))
            .collect();
        let short = &dense[..n / 2];
        let polys = [&dense[..], &repeated, &skewed, &cancelled, short, &[]];
        let expected = polys
            .map(|p| G1Affine::from(msm_variable_base(&points[..p.len()], p)));

        let bases = g1_affines_to_blst(&points);
        for engine in Engine::available() {
            for (window, copies) in [(5, 1), (8, 16), (11, 3), (13, 2), (16, 8)]
            {
                let table =
                    MsmTable::new(engine, &bases, window, copies).unwrap();
                let got = table.msm(polys);
                for (k, (g, e)) in got.iter().zip(&expected).enumerate() {
                    assert_eq!(
                        blst_p1_to_g1_affine(g),
                        *e,
                        "{engine:?} n={n} w={window} c={copies} poly={k}"
                    );
                }
            }
        }
    }

    let mut bases = g1_affines_to_blst(&random_points(&mut rng, 3));
    bases[1] = blst_p1_affine::default();
    for engine in Engine::available() {
        assert!(MsmTable::new(engine, &bases, 8, 1).is_none());
    }
}

/// `cargo test --release table_msm_timing -- --ignored --nocapture`
#[test]
#[ignore = "timing"]
fn table_msm_timing() {
    use std::time::Instant;
    let env = |k: &str, d: usize| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let mut rng = StdRng::seed_from_u64(0x7ab1_0002);
    let max = 1usize << env("LOG_MAX", 16);
    let points = g1_affines_to_blst(&random_points(&mut rng, max));
    let polys: [Vec<BlsScalar>; 4] = core::array::from_fn(|_| {
        (0..max).map(|_| BlsScalar::random(&mut rng)).collect()
    });
    let fastest = |f: &mut dyn FnMut()| {
        f();
        let t: Vec<f64> = (0..env("ITERS", 9))
            .map(|_| {
                let t = Instant::now();
                f();
                t.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        t.into_iter().fold(f64::MAX, f64::min)
    };
    for log_n in env("LOG_MIN", 12)..=env("LOG_MAX", 16) {
        let n = 1usize << log_n;
        let p: [&[BlsScalar]; 4] = core::array::from_fn(|i| &polys[i][..n]);
        if env("OLD", 1) == 1 {
            let one = fastest(&mut || {
                core::hint::black_box(msm_g1_batch(&points[..n], [p[0]]));
            });
            let four = fastest(&mut || {
                core::hint::black_box(msm_g1_batch(&points[..n], p));
            });
            println!("2^{log_n} current: 1x {one:7.2} ms, 4x {four:7.2} ms");
        }
        for engine in Engine::available().rev().take(env("ENGINES", 9)) {
            if env("FFT", 1) == 1 {
                let roots =
                    EvaluationDomain::new(n).unwrap().precompute_ifft_roots();
                let ms = with_vector!(engine, f => {
                    let points = import_all(f, &points[..n]);
                    fastest(&mut || {
                        core::hint::black_box(fft(f, &points, &roots));
                    })
                });
                println!("2^{log_n} {engine:?} fft {ms:7.2} ms");
            }
            for window in env("W_MIN", 13)..=env("W_MAX", 16) {
                let windows = 128usize.div_ceil(window);
                for sets in [1, 2, 4] {
                    if sets > env("SETS", 1) {
                        continue;
                    }
                    let copies = windows.div_ceil(sets);
                    let t = Instant::now();
                    let table =
                        MsmTable::new(engine, &points[..n], window, copies)
                            .unwrap();
                    let build = t.elapsed().as_secs_f64() * 1e3;
                    let one = fastest(&mut || {
                        core::hint::black_box(table.msm([p[0]]));
                    });
                    let four = fastest(&mut || {
                        core::hint::black_box(table.msm(p));
                    });
                    println!(
                        "2^{log_n} {engine:?} w={window} copies={copies}: \
                         1x {one:7.2} ms, 4x {four:7.2} ms, build {build:7.2} ms"
                    );
                }
            }
        }
    }
}

/// `[scalars[i]] G` for each `i`, and the same in the memory form of `F`.
fn multiples_of_g<F: FpVector>(f: F, scalars: &[BlsScalar]) -> Vec<Point> {
    let points: Vec<G1Affine> = scalars
        .par_iter()
        .map(|s| G1Affine::from(G1Projective::generator() * s))
        .collect();
    import_all(f, &g1_affines_to_blst(&points))
}

fn powers_of(tau: BlsScalar, n: usize) -> Vec<BlsScalar> {
    crate::util::powers_of(&tau, n - 1)
}

/// `[tau^i] G` for each `i < n`.
fn kzg_powers(tau: BlsScalar, n: usize) -> Vec<G1Affine> {
    powers_of(tau, n)
        .iter()
        .map(|s| G1Affine::from(G1Projective::generator() * s))
        .collect()
}

#[test]
fn g1_fft_matches_scalar_fft_for_every_engine() {
    fn check<F: FpVector>(f: F, tau: BlsScalar, n: usize) {
        let domain = EvaluationDomain::new(n).unwrap();
        let powers = powers_of(tau, n);
        let roots = domain.precompute_ifft_roots();
        let got = fft(f, &multiples_of_g(f, &powers), &roots).unwrap();

        // The transform leaves out the factor `1 / n`.
        let expected: Vec<BlsScalar> = domain
            .ifft(&powers)
            .into_iter()
            .map(|s| s * BlsScalar::from(n as u64))
            .collect();
        let expected = multiples_of_g(f, &expected);
        for (i, (got, expected)) in got.iter().zip(&expected).enumerate() {
            let (got, expected) = (got.export::<F>(), expected.export::<F>());
            assert_eq!(got, expected, "{n} points, output {i}");
        }
    }

    let mut rng = StdRng::seed_from_u64(0x7ab1_0003);
    for engine in Engine::available() {
        // Runs of butterflies that are smaller, equal to and larger than a
        // task, and partial vectors.
        for n in [1, 2, 4, 8, 64, 1024, 4096] {
            let tau = BlsScalar::random(&mut rng);
            with_vector!(engine, f => check(f, tau, n));
        }
    }
}

#[test]
fn g1_fft_rejects_degenerate_points() {
    fn check<F: FpVector>(f: F, n: usize) {
        let domain = EvaluationDomain::new(n).unwrap();
        let roots = domain.precompute_ifft_roots();
        for tau in [BlsScalar::one(), domain.group_gen] {
            let points = multiples_of_g(f, &powers_of(tau, n));
            assert!(fft(f, &points, &roots).is_none());
        }
    }

    for engine in Engine::available() {
        with_vector!(engine, f => check(f, 64));
    }
}

#[test]
#[ignore = "timing"]
fn verifier_component_timing() {
    use std::time::Instant;

    let mut rng = StdRng::seed_from_u64(0x7ab1_0004);
    let points = random_points(&mut rng, 32);
    let scalars: Vec<BlsScalar> =
        (0..32).map(|_| BlsScalar::random(&mut rng)).collect();
    let fixed: &[G1Affine; STATIC_POINT_COUNT] =
        points[..16].try_into().unwrap();
    let fixed_scalars: &[BlsScalar; STATIC_POINT_COUNT] =
        scalars[..16].try_into().unwrap();
    let table = BlstStaticVerifierTable::new(fixed);
    let blst_points = g1_affines_to_blst(&points);
    let bytes = scalars_to_le_bytes_vec(&scalars);
    let lines = precompute_g2_lines(&G2Affine::generator());
    let mut ml = blst::blst_fp12::default();
    let ml_ptr = &raw mut ml;

    let time = |name: &str, f: &mut dyn FnMut()| {
        let mut best = f64::MAX;
        for _ in 0..200 {
            let t = Instant::now();
            f();
            best = best.min(t.elapsed().as_secs_f64() * 1e6);
        }
        println!("{name:24} {best:7.1} us");
    };
    time("static comb (16)", &mut || {
        core::hint::black_box(table.eval_serial(fixed_scalars));
    });
    time("GLV Straus (11)", &mut || {
        core::hint::black_box(glv_straus_blst(
            &blst_points[..11],
            &bytes[..11 * 32],
        ));
    });
    time("GLV Straus (1)", &mut || {
        core::hint::black_box(glv_straus_blst(&blst_points[..1], &bytes[..32]));
    });
    time("Miller loop", &mut || unsafe {
        blst::blst_miller_loop_lines(ml_ptr, lines.as_ptr(), &blst_points[0]);
    });
    time("final verify", &mut || unsafe {
        core::hint::black_box(blst::blst_fp12_finalverify(ml_ptr, ml_ptr));
    });
    time("G1 decode", &mut || {
        let _ = core::hint::black_box(decode_g1_compressed(
            &points[0].to_compressed(),
        ));
    });
    time("G1 uncompress only", &mut || unsafe {
        let mut p = blst_p1_affine::default();
        blst_p1_uncompress(&mut p, points[0].to_compressed().as_ptr());
        core::hint::black_box(p);
    });
}
