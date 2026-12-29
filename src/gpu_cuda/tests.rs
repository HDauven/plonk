// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

use std::sync::atomic::{AtomicBool, Ordering};

use dusk_bls12_381::G1Projective;
use ff::Field;
use rand::SeedableRng;
use rand::rngs::StdRng;

use super::ntt::{NttTables, QuotientScratch, upload};
use super::*;
use crate::blst_backend::{blst_p1s_to_g1_affines, verifier_msm};

fn g1_affines_to_blst(points: &[G1Affine]) -> Vec<blst_p1_affine> {
    points.iter().map(g1_affine_to_blst).collect()
}

fn cpu_msm_batch<const K: usize>(
    points: &[G1Affine],
    polys: [&[BlsScalar]; K],
) -> [G1Affine; K] {
    polys.map(|scalars| {
        let len = scalars.len().min(points.len());
        verifier_msm(&points[..len], &scalars[..len], None)
    })
}

/// Reserves the GPU for one test, or returns `None` without a GPU.
pub(super) fn gpu_for_test() -> Option<(MutexGuard<'static, ()>, Stream)> {
    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());
    let Some(rt) = gpu_runtime() else {
        eprintln!("skipped: no CUDA GPU");
        return None;
    };
    rt.drv.bind_ctx().unwrap();
    let guard = ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner);
    Some((guard, Stream::new(rt.drv).unwrap()))
}

/// Polynomials zero-padded to the length of the longest, and that length.
fn pad(polys: &[&[BlsScalar]]) -> (Vec<FastFr>, usize) {
    let stride = polys.iter().map(|poly| poly.len()).max().unwrap();
    let mut flat = vec![FastFr::ZERO; polys.len() * stride];
    for (dst, src) in flat.chunks_exact_mut(stride).zip(polys) {
        dst[..src.len()].copy_from_slice(FastFr::slice_from_bls(src));
    }
    (flat, stride)
}

fn msm_on_gpu<const K: usize>(
    stream: &Stream,
    bases: &Bases,
    polys: [&[BlsScalar]; K],
) -> [G1Affine; K] {
    let rt = gpu_runtime().unwrap();
    let mut scratch = MsmScratch::new(rt.drv).unwrap();
    let (flat, stride) = pad(&polys);
    let scalars = upload(stream, &flat).unwrap();
    // SAFETY: `scalars` outlives the synchronization in `finish`.
    let pending = unsafe {
        scratch.launch(
            &rt.msm,
            stream,
            bases,
            Scalars {
                ptr: scalars.ptr,
                stride,
                len: stride,
                polys: K,
            },
        )
    }
    .unwrap();
    let sums = scratch.finish(stream, pending).unwrap();
    blst_p1s_to_g1_affines(&sums.try_into().unwrap())
}

#[test]
fn gpu_cuda_msm_matches_blst_including_collisions() {
    let Some((_gpu, stream)) = gpu_for_test() else {
        return;
    };
    let rt = gpu_runtime().unwrap();

    let mut rng = StdRng::seed_from_u64(0xc0da_5070);
    for n in [4096usize, 16384] {
        let mut pts: Vec<G1Affine> = (0..n + 6)
            .map(|_| {
                G1Affine::from(
                    G1Projective::generator() * BlsScalar::random(&mut rng),
                )
            })
            .collect();
        // Inject repeated base & identity points to test doubling and
        // cancellation inside GPU XYZZ accumulation!
        pts[1] = pts[0];
        pts[2] = pts[0];
        pts[3] = G1Affine::identity();

        let blst_pts = g1_affines_to_blst(&pts);
        let bases = rt.msm.precompute(&stream, &blst_pts).unwrap();

        let mut p0: Vec<BlsScalar> =
            (0..n + 3).map(|_| BlsScalar::random(&mut rng)).collect();
        p0[1] = p0[0];
        p0[2] = -p0[0];
        let p1: Vec<BlsScalar> =
            (0..n).map(|_| BlsScalar::random(&mut rng)).collect();
        let p2: Vec<BlsScalar> = vec![BlsScalar::zero(); n];
        let mut p3: Vec<BlsScalar> =
            (0..n + 6).map(|_| BlsScalar::random(&mut rng)).collect();
        p3[0] = BlsScalar::one();
        p3[1] = BlsScalar::one();
        p3[2] = -BlsScalar::one();

        let polys = [&p0[..], &p1[..], &p2[..], &p3[..]];
        let expected = cpu_msm_batch(&pts, polys);
        let got = msm_on_gpu(&stream, &bases, polys);
        assert_eq!(got, expected, "GPU batched MSM mismatch at n={n}");
    }
}

/// Scalars at the ends of the range, and where a half of the endomorphism split
/// changes sign or rounds differently.
fn split_edge_scalars() -> Vec<BlsScalar> {
    let x_sq = BlsScalar::from_raw([
        crate::blst_backend::GLV_X_SQ as u64,
        (crate::blst_backend::GLV_X_SQ >> 64) as u64,
        0,
        0,
    ]);
    let half = BlsScalar::from(2).invert().unwrap();
    let mut scalars = Vec::new();
    // `r = x^4 - x^2 + 1`, so the largest quotient is about `x^2 / 2`.
    for quotient in [
        BlsScalar::zero(),
        BlsScalar::one(),
        x_sq * half,
        x_sq - BlsScalar::one(),
    ] {
        for rest in [BlsScalar::zero(), x_sq * half, x_sq, half] {
            for by in 0..3 {
                let at = quotient * x_sq + rest;
                scalars.push(at + BlsScalar::from(by));
                scalars.push(at - BlsScalar::from(by));
                scalars.push(-at + BlsScalar::from(by));
                scalars.push(-at - BlsScalar::from(by));
            }
        }
    }
    for bit in (0..255).step_by(3) {
        scalars.push(BlsScalar::pow_of_2(bit));
        scalars.push(BlsScalar::pow_of_2(bit) - BlsScalar::one());
    }
    scalars
}

/// Runs the MSM kernels for every window, with and without precomputed
/// multiples, on random scalars, edge cases, and scalars that fill few buckets.
#[test]
fn gpu_cuda_msm_matches_cpu_for_all_windows() {
    let Some((_gpu, stream)) = gpu_for_test() else {
        return;
    };
    let rt = gpu_runtime().unwrap();
    let mut rng = StdRng::seed_from_u64(0x610f_7ab1);

    let mut points: Vec<G1Affine> = (0..1500)
        .map(|_| {
            G1Affine::from(
                G1Projective::generator() * BlsScalar::random(&mut rng),
            )
        })
        .collect();
    points[1] = points[0];
    points[2] = -points[0];
    points[3] = G1Affine::identity();
    let len = points.len();
    let blst_points = g1_affines_to_blst(&points);

    let mut edges = split_edge_scalars();
    assert!(edges.len() < len);
    edges.resize(len, BlsScalar::zero());
    let random = (0..len).map(|_| BlsScalar::random(&mut rng)).collect();
    let equal = vec![BlsScalar::random(&mut rng); len];
    let ones = vec![BlsScalar::one(); len];
    let polys: [Vec<BlsScalar>; 5] =
        [random, edges, equal, ones, vec![BlsScalar::zero(); len]];
    let polys = polys.each_ref().map(Vec::as_slice);
    let expected = cpu_msm_batch(&points, polys);

    let affine = upload(&stream, &blst_points).unwrap();
    for window in 8..=16usize {
        for levels in [1, 128usize.div_ceil(window)] {
            let mut bases = Bases::empty(rt.drv).unwrap();
            rt.msm
                .fill(&stream, &mut bases, &affine, len, window, levels)
                .unwrap();
            let sums = msm_on_gpu(&stream, &bases, polys);
            assert_eq!(sums, expected, "window {window}, {levels} levels");
        }
    }
}

/// Stack memory is slow, and running out of it would corrupt a proof.
#[test]
fn gpu_cuda_kernels_use_no_stack() {
    let Some(_gpu) = gpu_for_test() else { return };
    let rt = gpu_runtime().unwrap();
    let kernels = rt.msm.kernels().into_iter().chain(rt.ntt.all());
    for kernel in kernels.chain(rt.prover.all()).chain([rt.decode]) {
        assert_eq!(rt.module.local_bytes(&kernel), 0, "{:?}", kernel.name);
    }
}

#[test]
fn gpu_cuda_ntt_matches_cpu_fast_fr() {
    let Some((_gpu, stream)) = gpu_for_test() else {
        return;
    };
    // The kernels after the first do 1, 4, 5, 8 and 5 + 4 stages.
    for log_n in [9, 12, 13, 16, 17] {
        check_transforms(&stream, 1 << log_n);
    }
}

fn check_transforms(stream: &Stream, n: usize) {
    use crate::fft::EvaluationDomain;

    let domain = EvaluationDomain::new(n).unwrap();
    let qdomain = EvaluationDomain::new(8 * n).unwrap();
    let fft_roots =
        FastFr::slice_from_bls(&domain.precompute_fft_roots()).to_vec();
    let ifft_roots =
        FastFr::slice_from_bls(&domain.precompute_ifft_roots()).to_vec();
    let size_inv = FastFr::from_bls(&domain.size_inv);

    let mut cp_vecs: Vec<Vec<FastFr>> = Vec::with_capacity(8);
    let mut c_k_scalars = [BlsScalar::one(); 8];
    let mut ck_pown = [FastFr::ONE; 8];
    for (k, ck_slot) in ck_pown.iter_mut().enumerate() {
        let omega_k = qdomain.group_gen.pow_vartime(&[k as u64, 0, 0, 0]);
        let c_k = dusk_bls12_381::GENERATOR * omega_k;
        c_k_scalars[k] = c_k;
        *ck_slot = FastFr::from_bls(&c_k.pow_vartime(&[n as u64, 0, 0, 0]));
        let mut cp = Vec::with_capacity(n);
        let mut acc = BlsScalar::one();
        for _ in 0..n {
            cp.push(FastFr::from_bls(&acc));
            acc *= c_k;
        }
        cp_vecs.push(cp);
    }
    let cp_refs: [&[FastFr]; 8] =
        core::array::from_fn(|k| cp_vecs[k].as_slice());

    let zero_n = vec![FastFr::ZERO; n];
    let source = NttTableSource {
        fft_roots: &fft_roots,
        ifft_roots: &ifft_roots,
        size_inv,
        coset_powers: cp_refs,
        coset_pow_n: ck_pown,
        vanishing_inv: [FastFr::ONE; 8],
        inv_twiddles: [&zero_n; 7],
        gen_inv_t: &zero_n,
        combine_consts: [FastFr::ZERO; 10],
        selectors: [[None; 8]; 17],
    };
    let tables = NttTables::upload(stream, &source).unwrap();

    let mut rng = StdRng::seed_from_u64(0x5070_a770);
    let p0: Vec<BlsScalar> =
        (0..n + 6).map(|_| BlsScalar::random(&mut rng)).collect();
    let p1: Vec<BlsScalar> =
        (0..n + 2).map(|_| BlsScalar::random(&mut rng)).collect();
    let p2: Vec<BlsScalar> =
        (0..n).map(|_| BlsScalar::random(&mut rng)).collect();
    let p3: Vec<BlsScalar> =
        (0..n / 2).map(|_| BlsScalar::random(&mut rng)).collect();
    let p4: Vec<BlsScalar> = vec![BlsScalar::zero(); n];
    let src: [&[BlsScalar]; 5] = [&p0, &p1, &p2, &p3, &p4];

    for wave in 0..2usize {
        let k_base = wave * 4;
        let got = tables.coset_ffts(stream, k_base, &src);
        let mut got = got.chunks_exact(n);
        for local_k in 0..4 {
            let c_k = c_k_scalars[k_base + local_k];
            for (p_idx, poly) in src.iter().enumerate() {
                let mut folded = vec![BlsScalar::zero(); n];
                let mut pow = BlsScalar::one();
                for (i, &coeff) in poly.iter().enumerate() {
                    folded[i % n] += coeff * pow;
                    pow *= c_k;
                }
                let expected =
                    FastFr::slice_from_bls(&domain.fft(&folded)).to_vec();
                assert_eq!(
                    got.next().unwrap(),
                    expected,
                    "GPU coset FFT mismatch at wave={wave} k={local_k} p={p_idx}"
                );
            }
        }
    }

    let evals: [Vec<BlsScalar>; 8] = core::array::from_fn(|_| {
        (0..n).map(|_| BlsScalar::random(&mut rng)).collect()
    });
    // The outputs may be apart.
    let (batch, stride) = (evals.len(), n + 16);
    let evals_fast = FastFr::slice_from_bls(&evals.concat()).to_vec();
    let inputs = upload(stream, &evals_fast).unwrap();
    let marker = FastFr([7; 4]);
    let outputs = upload(stream, &vec![marker; batch * stride]).unwrap();
    let mut got = vec![FastFr::ZERO; batch * stride];
    // SAFETY: the buffers have the sizes of the arguments.
    unsafe {
        tables
            .launch_ifft(
                &gpu_runtime().unwrap().ntt,
                stream,
                inputs.ptr,
                (outputs.ptr, stride),
                batch,
            )
            .unwrap();
        stream.download(&mut got, &outputs).unwrap();
    }
    for (evals, got) in evals.iter().zip(got.chunks_exact(stride)) {
        let expected = FastFr::slice_from_bls(&domain.ifft(evals)).to_vec();
        assert_eq!(got[..n], expected);
        assert_eq!(got[n..], vec![marker; stride - n], "between outputs");
    }
}

impl NttTables {
    /// Evaluations of all `polys` on each of 4 cosets.
    fn coset_ffts(
        &self,
        stream: &Stream,
        first_coset: usize,
        polys: &[&[BlsScalar]],
    ) -> Vec<FastFr> {
        let rt = gpu_runtime().unwrap();
        let (flat, stride) = pad(polys);
        let src = upload(stream, &flat).unwrap();
        let mut evals = vec![FastFr::ZERO; 4 * polys.len() * self.n()];
        let out = CudaBuf::alloc(rt.drv, size_of_val(&evals[..])).unwrap();
        // SAFETY: the buffers have the sizes of the arguments.
        unsafe {
            self.launch_coset_ffts(
                &rt.ntt,
                stream,
                src.ptr,
                stride,
                polys.len(),
                first_coset,
                &out,
            )
            .unwrap();
            stream.download(&mut evals, &out).unwrap();
        }
        evals
    }

    /// Inverse transforms of the quotient's evaluations on all 8 cosets.
    fn quotient_iffts(
        &self,
        stream: &Stream,
        polys: &[&[BlsScalar]],
        challenges: &[FastFr; 36],
    ) -> Vec<FastFr> {
        let rt = gpu_runtime().unwrap();
        let (flat, stride) = pad(polys);
        let src = upload(stream, &flat).unwrap();
        let constants =
            upload(stream, &self.quotient_constants(challenges)).unwrap();
        let mut scratch = QuotientScratch::new(rt.drv).unwrap();
        let mut evals = vec![FastFr::ZERO; 8 * self.n()];
        // SAFETY: the buffers have the sizes of the arguments.
        unsafe {
            self.launch_quotient(
                &rt.ntt,
                stream,
                src.ptr,
                stride,
                polys.len(),
                constants.ptr,
                &mut scratch,
            )
            .unwrap();
            stream.download(&mut evals, &scratch.evals).unwrap();
        }
        evals
    }
}

#[test]
fn gpu_cuda_full_quotient_matches_cpu_all_widgets() {
    let Some((_gpu, stream)) = gpu_for_test() else {
        return;
    };
    use dusk_jubjub::JubJubScalar;

    use crate::composer::{Composer, Constraint, TorsionFreeWitnessPoint};
    use crate::fft::{EvaluationDomain, Polynomial};
    use crate::prelude::{Circuit, Compiler, Error, PublicParameters};
    use crate::proof_system::quotient_poly;

    #[derive(Default)]
    struct AllWidgetsCircuit;
    impl Circuit for AllWidgetsCircuit {
        fn circuit(&self, composer: &mut Composer) -> Result<(), Error> {
            let a = composer.append_witness(BlsScalar::from(2u64));
            let b = composer.append_witness(BlsScalar::from(3u64));
            let x = composer.append_witness(BlsScalar::from(6u64));
            let y = composer.append_witness(JubJubScalar::from(7u64));
            let pt = dusk_jubjub::GENERATOR_EXTENDED * JubJubScalar::from(7u64);
            let z = composer.append_point(pt)?;
            let tf_z = TorsionFreeWitnessPoint::new_unchecked(z);
            composer.append_public(42u64);
            while composer.constraints() < 2500 {
                let r = composer.gate_mul(Constraint::new().mult(1).a(a).b(b));
                composer.assert_equal(x, r);
                composer.append_logic_and::<63>(a, b);
                composer.append_logic_xor::<63>(a, b);
                composer.component_range_bits::<64>(a);
                composer.component_mul_generator(
                    y,
                    dusk_jubjub::GENERATOR_EXTENDED,
                )?;
                composer.component_mul_point(y, tf_z);
            }
            Ok(())
        }
    }

    let mut rng = StdRng::seed_from_u64(0x9070_cafe);
    let pp = PublicParameters::setup(1 << 13, &mut rng).unwrap();
    let (prover, verifier) =
        Compiler::compile::<AllWidgetsCircuit>(&pp, b"gpu-quot-test").unwrap();

    // 1) End-to-end prove + verify exercises all 6 widgets + PI on GPU.
    let (proof, pi) = prover
        .prove(&mut StdRng::seed_from_u64(7), &AllWidgetsCircuit)
        .unwrap();
    verifier.verify(&proof, &pi).unwrap();

    // 2) Direct bit-for-bit GPU vs CPU comparison for both `beta != 0`
    // (factored path) and `beta == 0` (unfactored fallback), with and
    // without public inputs.
    let domain = EvaluationDomain::new(prover.constraints).unwrap();
    let qdomain = EvaluationDomain::new(8 * domain.size()).unwrap();
    let n = domain.size();
    assert!(n >= GPU_PROVER_MIN_SIZE);

    let v_h = &prover.prover_key.v_h_coset_8n().evals;
    let van_inv: [BlsScalar; 8] =
        core::array::from_fn(|k| v_h[k].invert().unwrap());
    let host_tables = GpuNttTables::new(&domain, &prover.prover_key);
    let tables = NttTables::upload(&stream, &host_tables.as_source()).unwrap();

    let rand_poly = |len: usize, r: &mut StdRng| {
        Polynomial::from_coefficients_vec(
            (0..len).map(|_| BlsScalar::random(&mut *r)).collect(),
        )
    };
    let z_p = rand_poly(n + 3, &mut rng);
    let a_p = rand_poly(n + 2, &mut rng);
    let b_p = rand_poly(n + 2, &mut rng);
    let c_p = rand_poly(n + 2, &mut rng);
    let d_p = rand_poly(n + 2, &mut rng);
    let pi_p = rand_poly(n, &mut rng);
    let zero_pi = Polynomial::zero();

    for (beta, pi_ref) in [
        (BlsScalar::random(&mut rng), &pi_p),
        (BlsScalar::zero(), &zero_pi),
    ] {
        let ch = (
            BlsScalar::random(&mut rng),
            beta,
            BlsScalar::random(&mut rng),
            BlsScalar::random(&mut rng),
            BlsScalar::random(&mut rng),
            BlsScalar::random(&mut rng),
            BlsScalar::random(&mut rng),
        );
        let all_polys: [&[BlsScalar]; 6] =
            [&z_p, &a_p, &b_p, &c_p, &d_p, pi_ref].map(|poly| &poly[..]);
        let nonzero = &all_polys[..if pi_ref.is_zero() { 5 } else { 6 }];
        let gpu_res =
            tables.quotient_iffts(&stream, nonzero, &gpu_challenges(&ch));
        let evals_8n = quotient_poly::compute_evaluations(
            &qdomain,
            &prover.prover_key,
            &z_p,
            (&a_p, &b_p, &c_p, &d_p),
            pi_ref,
            &van_inv,
            &ch,
        );
        let mut cpu_res = Vec::with_capacity(8 * n);
        for k in 0..8 {
            let coset: Vec<BlsScalar> =
                (0..n).map(|j| evals_8n[8 * j + k]).collect();
            cpu_res.extend_from_slice(FastFr::slice_from_bls(
                &domain.ifft(&coset),
            ));
        }
        assert_eq!(
            gpu_res,
            cpu_res,
            "GPU full quotient IFFTs mismatch CPU (beta_zero={})",
            beta == BlsScalar::zero()
        );
    }
}

/// Decodes points on the GPU and runs `while_gpu_busy` meanwhile.
fn decode_while<R>(
    encoded: &[[u8; 48]],
    while_gpu_busy: impl FnOnce() -> R,
) -> Option<Result<(Vec<G1Affine>, R), dusk_bytes::Error>> {
    decode_g1_on_gpu(
        encoded.len(),
        |buffer| buffer.copy_from_slice(encoded),
        while_gpu_busy,
        |points, result| {
            let points = points.iter();
            let points = points.map(crate::blst_backend::blst_p1_affine_to_g1);
            (points.collect(), result)
        },
    )
}

/// Primes that divide the cofactor of G1: 3 once, and the others twice.
const COFACTOR_PRIMES: [u64; 5] = [3, 11, 10_177, 859_267, 52_437_899];

/// Returns the encoding of a point with the given order out of
/// [`COFACTOR_PRIMES`].
fn point_of_small_order(order: u64) -> [u8; 48] {
    // `scalar` is little-endian.
    let multiply = |point: &blst_p1, scalar: &[u64]| {
        let mut product = blst_p1::default();
        for bit in (0..64 * scalar.len()).rev() {
            let current = product;
            // SAFETY: valid pointers to points of the curve. The formulas have
            // no exceptions.
            unsafe {
                blst::blst_p1_double(&mut product, &current);
                if scalar[bit / 64] >> (bit % 64) & 1 == 1 {
                    let current = product;
                    blst::blst_p1_add_or_double(&mut product, &current, point);
                }
            }
        }
        product
    };
    // SAFETY: valid pointer.
    let is_identity = |point: &blst_p1| unsafe { blst::blst_p1_is_inf(point) };

    for x in 1u8.. {
        let mut raw = [0; 48];
        (raw[0], raw[47]) = (0x80, x);
        let mut affine = blst_p1_affine::default();
        let mut point = blst_p1::default();
        // SAFETY: valid 48-byte buffer and output pointers.
        unsafe {
            if blst::blst_p1_uncompress(&mut affine, raw.as_ptr())
                != blst::BLST_ERROR::BLST_SUCCESS
            {
                continue;
            }
            blst::blst_p1_from_affine(&mut point, &affine);
        }
        point = multiply(&point, &ptx::FR_R);
        for prime in COFACTOR_PRIMES.into_iter().filter(|&p| p != order) {
            point = multiply(&point, &[prime]);
            point = multiply(&point, &[prime]);
        }
        if !is_identity(&point) {
            assert!(is_identity(&multiply(&point, &[order])));
            // SAFETY: valid pointers.
            unsafe { blst::blst_p1_compress(raw.as_mut_ptr(), &point) };
            return raw;
        }
    }
    unreachable!("a point without a component of order {order} is rare")
}

#[test]
fn gpu_cuda_g1_decompress_and_subgroup_check_adversarial() {
    let Some(_gpu) = gpu_for_test() else { return };
    use dusk_bytes::Serializable;

    let mut rng = StdRng::seed_from_u64(0xdead_b157);
    let mut valid_bytes = Vec::with_capacity(600);
    let mut expected_pts = Vec::with_capacity(600);

    // Identity + generator + -generator + 512 random G1 points (both signs)
    valid_bytes.push(G1Affine::identity().to_bytes());
    expected_pts.push(G1Affine::identity());
    let g = G1Affine::generator();
    valid_bytes.push(g.to_bytes());
    expected_pts.push(g);
    valid_bytes.push((-g).to_bytes());
    expected_pts.push(-g);

    for _ in 0..512 {
        let s = BlsScalar::random(&mut rng);
        let p = G1Affine::from(G1Projective::generator() * s);
        valid_bytes.push(p.to_bytes());
        expected_pts.push(p);
    }

    let (gpu_pts, ()) = decode_while(&valid_bytes, || ())
        .expect("GPU available")
        .expect("all valid G1 points must decode cleanly");
    assert_eq!(gpu_pts, expected_pts);

    // Adversarial invalid encodings: every single one MUST be rejected!
    let mut invalids: Vec<(&'static str, [u8; 48])> = Vec::new();
    // 1) Missing compression flag (bit 7 = 0)
    let mut no_comp = g.to_bytes();
    no_comp[0] &= 0x7f;
    invalids.push(("missing_comp_flag", no_comp));
    // 2) Infinity with sort bit set (0xe0...)
    let mut inf_sort = [0u8; 48];
    inf_sort[0] = 0xe0;
    invalids.push(("inf_with_sort", inf_sort));
    // 3) Infinity with nonzero payload (0xc0...01)
    let mut inf_payload = [0u8; 48];
    inf_payload[0] = 0xc0;
    inf_payload[47] = 1;
    invalids.push(("inf_nonzero_payload", inf_payload));
    // 4) Non-canonical x == p
    let mut x_eq_p = [0u8; 48];
    for (i, &limb) in ptx::FP_P.iter().enumerate() {
        x_eq_p[(5 - i) * 8..(6 - i) * 8].copy_from_slice(&limb.to_be_bytes());
    }
    x_eq_p[0] |= 0x80;
    invalids.push(("x_eq_p", x_eq_p));
    // 5) Non-canonical x == p + 1
    let mut x_gt_p = x_eq_p;
    x_gt_p[47] = x_gt_p[47].wrapping_add(1);
    invalids.push(("x_gt_p", x_gt_p));

    // 6) Off-curve points AND on-curve non-subgroup torsion points!
    let mut found_off_curve = 0usize;
    let mut found_non_subgroup = 0usize;
    for x_val in 0u64..2000 {
        let mut raw = [0u8; 48];
        raw[40..48].copy_from_slice(&x_val.to_be_bytes());
        raw[0] |= 0x80;
        let mut pt = blst_p1_affine::default();
        // SAFETY: valid 48-byte buffer and output pointer.
        let err = unsafe { blst::blst_p1_uncompress(&mut pt, raw.as_ptr()) };
        if err != blst::BLST_ERROR::BLST_SUCCESS {
            if found_off_curve < 5 {
                invalids.push(("off_curve", raw));
                found_off_curve += 1;
            }
        } else {
            // SAFETY: `pt` was decoded on-curve by `blst_p1_uncompress`.
            let in_g1 = unsafe { blst::blst_p1_affine_in_g1(&pt) };
            if !in_g1 && found_non_subgroup < 10 {
                invalids.push(("non_subgroup_torsion", raw));
                let mut raw_flip = raw;
                raw_flip[0] ^= 0x20;
                invalids.push(("non_subgroup_torsion_neg", raw_flip));
                found_non_subgroup += 1;
            }
        }
        if found_off_curve >= 5 && found_non_subgroup >= 10 {
            break;
        }
    }
    assert!(found_off_curve >= 5);
    assert!(found_non_subgroup >= 10);
    // 7) Points of each prime order that divides the cofactor. The subgroup
    // check meets the exceptional cases of its addition formulas on them.
    for order in COFACTOR_PRIMES {
        invalids.push(("small_order", point_of_small_order(order)));
    }

    for (label, bad) in invalids {
        let mut batch = vec![g.to_bytes(); 32];
        batch[17] = bad;
        let res = decode_while(&batch, || ()).expect("GPU available");
        assert!(
            res.is_err(),
            "GPU G1 decoder failed to reject adversarial case: {label}"
        );
    }
}

/// Runs `body` on its own thread and fails if it does not finish.
fn assert_finishes(body: impl FnOnce() + Send + 'static) {
    let (done, finished) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        body();
        done.send(()).unwrap();
    });
    match finished.recv_timeout(std::time::Duration::from_secs(60)) {
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
            panic!("deadlock")
        }
        _ => worker.join().unwrap(),
    }
}

#[test]
fn gpu_cuda_passes_nested_in_rayon_jobs_do_not_deadlock() {
    let Some(_gpu) = gpu_for_test() else { return };
    use dusk_bytes::Serializable;

    assert_finishes(|| {
        let batch = vec![G1Affine::generator().to_bytes(); 256];
        let started = AtomicBool::new(false);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        pool.scope(|scope| {
            // This pass waits for its overlapped work on the other worker.
            // The job queued there is the only one left to steal, so the
            // second pass runs on top of the first one's scratch lock.
            let queue_second_pass = || {
                let (batch, started) = (&batch, &started);
                scope.spawn(move |_| {
                    let second = decode_while(batch, || ());
                    assert!(second.is_none(), "the GPU is taken");
                });
                started.store(true, Ordering::Release);
                std::thread::sleep(std::time::Duration::from_millis(200));
            };
            let first = decode_while(&batch, || {
                rayon::join(
                    || {
                        while !started.load(Ordering::Acquire) {
                            std::hint::spin_loop();
                        }
                    },
                    queue_second_pass,
                )
            });
            assert!(first.is_some_and(|res| res.is_ok()));
        });
    });
}

/// Whether the kernels of the last decoding pass have finished.
fn decode_stream_is_idle() -> bool {
    lock_arena(&gpu_runtime().unwrap().decode_arena)
        .unwrap()
        .stream
        .is_idle()
}

#[test]
fn gpu_cuda_survives_a_panic_in_overlapped_cpu_work() {
    let Some(_gpu) = gpu_for_test() else { return };
    use dusk_bytes::Serializable;

    let batch = vec![G1Affine::generator().to_bytes(); 16384];
    let unwound = std::panic::catch_unwind(|| {
        decode_while(&batch, || panic!("overlapped work failed"))
    });
    assert!(unwound.is_err());
    assert!(
        decode_stream_is_idle(),
        "kernels must stop before their buffers are released"
    );

    let (points, ()) = decode_while(&batch, || ())
        .expect("a panic must not disable the GPU")
        .unwrap();
    assert_eq!(points, vec![G1Affine::generator(); batch.len()]);
}

#[test]
fn gpu_cuda_batch_verify_and_from_bytes_batch_end_to_end() {
    let Some(_gpu) = gpu_for_test() else { return };
    use dusk_bytes::Serializable;

    use crate::composer::{Composer, Constraint};
    use crate::prelude::{Circuit, Compiler, Error, Proof, PublicParameters};

    // 1) Direct GPU variable-base MSMs vs CPU blst with zeros & identities,
    //    over all points, and with a second MSM over the first points.
    let mut rng = StdRng::seed_from_u64(0xba7c_b007);
    let n = 2500usize;
    let mut pts: Vec<G1Affine> = (0..n)
        .map(|_| {
            G1Affine::from(
                G1Projective::generator() * BlsScalar::random(&mut rng),
            )
        })
        .collect();
    let mut scs: Vec<BlsScalar> =
        (0..n).map(|_| BlsScalar::random(&mut rng)).collect();
    pts[0] = G1Affine::identity();
    pts[1337] = G1Affine::identity();
    scs[42] = BlsScalar::zero();
    scs[n - 1] = BlsScalar::zero();

    let on_cpu = |scs: &[BlsScalar]| verifier_msm(&pts[..scs.len()], scs, None);
    let (sum, tag) = msms_on_gpu(&pts, [&scs], || 12345u32).unwrap();
    assert_eq!(tag, 12345u32);
    assert_eq!(blst_p1s_to_g1_affines(&sum), [on_cpu(&scs)]);
    let parts = [&scs[n - 400..], &scs[..]];
    let (sums, ()) = msms_on_gpu(&pts, parts, || ()).unwrap();
    assert_eq!(blst_p1s_to_g1_affines(&sums), parts.map(on_cpu));

    // 2) End-to-end 256-proof `from_bytes_batch` + `verify_batch` (triggers
    // BOTH GPU batch decompression and GPU variable-base batch verify
    // MSM!).
    #[derive(Default)]
    struct TinyCircuit;
    impl Circuit for TinyCircuit {
        fn circuit(&self, composer: &mut Composer) -> Result<(), Error> {
            let a = composer.append_witness(BlsScalar::from(7u64));
            let b = composer.append_witness(BlsScalar::from(9u64));
            let c = composer.gate_mul(Constraint::new().mult(1).a(a).b(b));
            composer.assert_equal_constant(c, 0, Some(BlsScalar::from(63u64)));
            Ok(())
        }
    }
    let pp = PublicParameters::setup(1 << 6, &mut rng).unwrap();
    let (prover, verifier) =
        Compiler::compile::<TinyCircuit>(&pp, b"gpu-batch-verify").unwrap();
    let base_proofs: Vec<(Proof, Vec<BlsScalar>)> = (0..8)
        .map(|_| prover.prove(&mut rng, &TinyCircuit).unwrap())
        .collect();
    let batch_bytes: Vec<[u8; Proof::SIZE]> = (0..256)
        .map(|i| base_proofs[i % base_proofs.len()].0.to_bytes())
        .collect();

    let decoded = Proof::from_bytes_batch(&batch_bytes)
        .expect("GPU from_bytes_batch should decode 256 valid proofs");
    assert_eq!(decoded.len(), 256);
    for (i, p) in decoded.iter().enumerate() {
        assert_eq!(*p, base_proofs[i % base_proofs.len()].0);
    }

    let items: Vec<(&Proof, &[BlsScalar])> = decoded
        .iter()
        .enumerate()
        .map(|(i, p)| (p, base_proofs[i % base_proofs.len()].1.as_slice()))
        .collect();
    verifier
        .verify_batch(&items)
        .expect("GPU-accelerated 256-proof batch verify must pass");

    // Corrupt one proof in the 256-proof batch -> MUST reject!
    let mut raw_bad = decoded[199].to_bytes();
    // Flip the sign bit of `a_comm` (still a valid G1 point `-a_comm`,
    // wrong proof!)
    raw_bad[0] ^= 0x20;
    let bad_proof = Proof::from_bytes(&raw_bad).unwrap();
    let mut bad_items = items;
    bad_items[199].0 = &bad_proof;
    assert!(
        verifier.verify_batch(&bad_items).is_err(),
        "corrupted proof inside 256-proof GPU batch must be rejected"
    );
}
