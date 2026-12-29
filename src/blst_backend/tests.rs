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
use super::msm_small::{msm, msm_small};
use super::msm_table::{MsmTable, X_SQ, import_all};
use super::*;
use crate::fft::EvaluationDomain;
use crate::proof_system::verifier_msm::STATIC_POINT_COUNT;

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
fn fr_inverses_match_the_reference() {
    let mut rng = StdRng::seed_from_u64(0x6176_0001);
    let mut scalars = vec![BlsScalar::one(), -BlsScalar::one()];
    scalars.resize_with(64, || BlsScalar::random(&mut rng));
    for s in scalars {
        assert_eq!(fr_invert_nonzero(&s), s.invert().unwrap());
    }
}

#[test]
fn pairing_checks_compare_both_sums() {
    let mut rng = StdRng::seed_from_u64(0x919e_0001);
    let x = BlsScalar::random(&mut rng);
    let x_h = G2Affine::from(G2Projective::generator() * x);
    let lines_h = precompute_g2_lines(&G2Affine::generator());
    let lines_x_h = precompute_g2_lines(&x_h);
    let verify = |points: &[_], left: &[_], right: &[_], fixed| {
        verify_blst(points, left, right, fixed, &lines_x_h, &lines_h)
    };

    let fixed = random_points(&mut rng, STATIC_POINT_COUNT);
    let fixed_scalars =
        [(); STATIC_POINT_COUNT].map(|_| BlsScalar::random(&mut rng));
    let comb = Comb::new(fixed[..].try_into().unwrap());
    let fixed_sum = msm_variable_base(&fixed, &fixed_scalars);
    let fixed = Some((&comb, &fixed_scalars));
    for n in [2, 11, 100] {
        let mut points = random_points(&mut rng, n);
        let mut random = |n| -> Vec<_> {
            (0..n).map(|_| BlsScalar::random(&mut rng)).collect()
        };
        let left = random(n / 2);
        let mut right = random(n);

        // Choose the last point so that the right sum is `x` times the left.
        right[n - 1] = BlsScalar::one();
        let left_sum = msm_variable_base(&points[..n / 2], &left);
        let others = msm_variable_base(&points[..n - 1], &right[..n - 1]);
        points[n - 1] = (left_sum * x - fixed_sum - others).into();

        assert!(verify(&points, &left, &right, fixed));
        assert!(!verify(&points, &left, &right, None));
        right[0] += BlsScalar::one();
        assert!(!verify(&points, &left, &right, fixed));
    }

    // A sum may be infinity only if both are.
    let point = [G1Affine::generator()];
    let (zero, one) = ([BlsScalar::zero()], [BlsScalar::one()]);
    assert!(verify(&[], &[], &[], None));
    assert!(verify(&point, &zero, &zero, None));
    assert!(!verify(&point, &one, &zero, None));
    assert!(!verify(&point, &zero, &one, None));
}

pub(super) fn random_points(rng: &mut StdRng, n: usize) -> Vec<G1Affine> {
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
    let x_sq = BlsScalar::from_raw([X_SQ as u64, (X_SQ >> 64) as u64, 0, 0]);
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
    // Multiples of one point would meet in additions.
    let points: Vec<G1Affine> = (0..1 << 12)
        .map(|_| {
            (G1Projective::generator() * BlsScalar::random(&mut rng)).into()
        })
        .collect();
    let scalars: Vec<BlsScalar> =
        (0..32).map(|_| BlsScalar::random(&mut rng)).collect();
    let fixed: &[G1Affine; STATIC_POINT_COUNT] =
        points[..16].try_into().unwrap();
    let fixed_scalars: &[BlsScalar; STATIC_POINT_COUNT] =
        scalars[..16].try_into().unwrap();
    let comb = Comb::new(fixed);
    let blst_points = g1_affines_to_blst(&points);
    let lines = precompute_g2_lines(&G2Affine::generator());
    let mut ml = blst::blst_fp12::default();
    let ml_ptr = &raw mut ml;

    let time = |name: &str, f: &mut dyn FnMut()| {
        let mut best = f64::MAX;
        for _ in 0..100 {
            let t = Instant::now();
            f();
            best = best.min(t.elapsed().as_secs_f64() * 1e6);
        }
        println!("{name:24} {best:7.1} us");
    };
    for engine in Engine::available() {
        println!("{engine:?}");
        for (n, comb) in [
            (0, Some((&comb, fixed_scalars))),
            (1, None),
            (2, None),
            (11, None),
            (11, Some((&comb, fixed_scalars))),
            (32, None),
        ] {
            time(&format!("{n} points, comb {}", comb.is_some()), &mut || {
                core::hint::black_box(msm_small(
                    engine,
                    &blst_points[..n],
                    &scalars[..n],
                    comb,
                ));
            });
        }
    }
    for n in [16, 32, 33, 64, 128, 352, 1408, 4096] {
        let scalars: Vec<_> =
            (0..n).map(|_| BlsScalar::random(&mut rng)).collect();
        time(&format!("MSM of {n} points"), &mut || {
            core::hint::black_box(msm(&points[..n], &scalars, None));
        });
    }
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
