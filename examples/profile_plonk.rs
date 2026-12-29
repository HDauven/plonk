// Stage-by-stage performance profiler for fast-plonk proving and verification.
//
// Arguments select sections: `12` to `16` to prove circuits of that many
// gates, as a power of two, `single` to decode and verify one proof, and
// `batch` to verify many at once. All of them run without arguments.

use std::hint::black_box;
use std::time::Instant;

use dusk_bytes::Serializable;
use dusk_plonk::prelude::*;
use rand::SeedableRng;
use rand::rngs::StdRng;

#[derive(Debug, Clone, Copy)]
struct BenchCircuit<const DEGREE: usize> {
    a: BlsScalar,
    b: BlsScalar,
    x: BlsScalar,
    y: JubJubScalar,
    z: JubJubExtended,
}

impl<const DEGREE: usize> Default for BenchCircuit<DEGREE> {
    fn default() -> Self {
        Self {
            a: BlsScalar::from(2u64),
            b: BlsScalar::from(3u64),
            x: BlsScalar::from(6u64),
            y: JubJubScalar::from(7u64),
            z: dusk_jubjub::GENERATOR_EXTENDED * JubJubScalar::from(7u64),
        }
    }
}

impl<const DEGREE: usize> Circuit for BenchCircuit<DEGREE> {
    fn circuit(&self, composer: &mut Composer) -> Result<(), Error> {
        let w_a = composer.append_witness(self.a);
        let w_b = composer.append_witness(self.b);
        let w_x = composer.append_witness(self.x);
        let w_y = composer.append_witness(self.y);
        let w_z = composer.append_point(self.z)?;

        let mut diff = 0;
        let mut prev = composer.constraints();

        while prev + diff < DEGREE {
            let r_w =
                composer.gate_mul(Constraint::new().mult(1).a(w_a).b(w_b));

            composer.append_constant(15);
            composer.append_constant_point(self.z)?;

            composer.assert_equal(w_x, r_w);
            composer.assert_equal_point(w_z, w_z);

            composer.gate_add(Constraint::new().left(1).right(1).a(w_a).b(w_b));

            let tf_z = TorsionFreeWitnessPoint::new_unchecked(w_z);
            composer.component_add_point(tf_z, tf_z);
            composer.append_logic_and::<127>(w_a, w_b);
            composer.append_logic_xor::<127>(w_a, w_b);
            composer.component_boolean(Composer::ONE);
            composer.component_decomposition::<254>(w_a);
            composer.component_mul_generator(
                w_y,
                dusk_jubjub::GENERATOR_EXTENDED,
            )?;
            composer.component_mul_point(w_y, tf_z);
            composer.component_range_bits::<256>(w_a);
            composer.component_select(Composer::ONE, w_a, w_b);
            composer.component_select_identity(Composer::ONE, tf_z);
            composer.component_select_one(Composer::ONE, w_a);
            composer.component_select_point(Composer::ONE, w_z, w_z);
            composer.component_select_zero(Composer::ONE, w_a);

            diff = composer.constraints() - prev;
            prev = composer.constraints();
        }

        Ok(())
    }
}

#[derive(Default)]
struct VerificationCircuit;

impl Circuit for VerificationCircuit {
    fn circuit(&self, composer: &mut Composer) -> Result<(), Error> {
        for input in 1..=32u64 {
            composer.append_public(input);
        }
        Ok(())
    }
}

fn median(mut times: Vec<f64>) -> f64 {
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    times[times.len() / 2]
}

/// Proofs after which a prover has built all its tables.
const WARM_UP: usize = 20;

fn bench_prove<const DEGREE: usize>(pp: &PublicParameters, iters: usize) {
    let label = b"dusk-network";
    let (prover, verifier) =
        Compiler::compile::<BenchCircuit<DEGREE>>(pp, label)
            .expect("compile failed");
    let circuit = BenchCircuit::<DEGREE>::default();

    // Cold first proof (builds most lazy tables) + correctness check
    let mut rng = StdRng::seed_from_u64(0x1234_5678);
    let t0 = Instant::now();
    let (proof, pi) = prover.prove(&mut rng, &circuit).expect("prove failed");
    let cold = t0.elapsed().as_secs_f64() * 1e3;
    verifier.verify(&proof, &pi).expect("verify failed");

    for _ in 1..WARM_UP {
        prover.prove(&mut rng, &circuit).unwrap();
    }

    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let res = black_box(prover.prove(&mut rng, &circuit)).unwrap();
        samples.push(t0.elapsed().as_secs_f64() * 1e3);
        black_box(res);
    }
    let pow = DEGREE.trailing_zeros();
    println!(
        "Prove 2^{pow:2} ({DEGREE:6} gates): median = {:8.2} ms  (min = {:8.2} ms, first = {cold:8.2} ms)",
        median(samples.clone()),
        samples.iter().copied().fold(f64::INFINITY, f64::min),
    );
}

fn main() {
    let sections: Vec<String> = std::env::args().skip(1).collect();
    let run = |name: &str| {
        sections.is_empty() || sections.iter().any(|section| section == name)
    };
    println!(
        "Threads: {} (RAYON_NUM_THREADS={:?})",
        rayon::current_num_threads(),
        std::env::var("RAYON_NUM_THREADS").ok()
    );

    if let Some(max) = (12..=16).rev().find(|pow| run(&pow.to_string())) {
        let mut rng = StdRng::seed_from_u64(42);
        let pp =
            PublicParameters::setup(1 << max, &mut rng).expect("setup failed");
        if run("12") {
            bench_prove::<{ 1 << 12 }>(&pp, 31);
        }
        if run("13") {
            bench_prove::<{ 1 << 13 }>(&pp, 31);
        }
        if run("14") {
            bench_prove::<{ 1 << 14 }>(&pp, 21);
        }
        if run("15") {
            bench_prove::<{ 1 << 15 }>(&pp, 15);
        }
        if run("16") {
            bench_prove::<{ 1 << 16 }>(&pp, 15);
        }
    }

    // Verification benchmarks (32 public inputs, matching
    // benches/verification.rs)
    let pp = PublicParameters::setup(1 << 6, &mut StdRng::seed_from_u64(99))
        .expect("setup failed");
    let (prover, verifier) =
        Compiler::compile::<VerificationCircuit>(&pp, b"dusk-network")
            .expect("compile failed");
    let mut rng = StdRng::seed_from_u64(777);
    let mut prove = |count: usize| -> Vec<(Proof, Vec<BlsScalar>)> {
        (0..count)
            .map(|_| {
                prover
                    .prove(&mut rng, &VerificationCircuit)
                    .expect("prove failed")
            })
            .collect()
    };
    if run("single") {
        let (proof, public_inputs) = &prove(1)[0];
        bench_single(&verifier, proof, public_inputs);
    }
    if run("batch") || run("decode") || run("wire") {
        let proofs = prove(64);
        if run("batch") {
            bench_batch(&verifier, &proofs);
        }
        if run("decode") {
            bench_decode(&proofs);
        }
        if run("wire") {
            bench_wire(&verifier, &proofs);
        }
    }
}

fn bench_single(
    verifier: &Verifier,
    proof: &Proof,
    public_inputs: &[BlsScalar],
) {
    let bytes = proof.to_bytes();
    let time = |name: &str, f: &dyn Fn()| {
        for _ in 0..100 {
            f();
        }
        let samples = (0..15)
            .map(|_| {
                let t0 = Instant::now();
                for _ in 0..50 {
                    f();
                }
                t0.elapsed().as_secs_f64() * 1e6 / 50.0
            })
            .collect();
        println!("{name}: median = {:8.1} us", median(samples));
    };
    time("Proof::from_bytes           ", &|| {
        black_box(Proof::from_bytes(black_box(&bytes)).unwrap());
    });
    time("Verify single (32 PI)       ", &|| {
        verifier
            .verify(black_box(proof), black_box(public_inputs))
            .unwrap();
    });
}

fn bench_batch(verifier: &Verifier, proofs: &[(Proof, Vec<BlsScalar>)]) {
    let time = |name: &str, len: usize, f: &dyn Fn()| {
        f();
        let repeat = (512 / len).max(1);
        let samples = (0..11)
            .map(|_| {
                let t0 = Instant::now();
                for _ in 0..repeat {
                    f();
                }
                t0.elapsed().as_secs_f64() * 1e3 / repeat as f64
            })
            .collect();
        let median = median(samples);
        println!(
            "{name} {len:4}: median = {median:8.2} ms  ({:6.1} us/proof)",
            median * 1e3 / len as f64
        );
    };
    for len in [16, 32, 64, 256, 1024, 4096] {
        let items: Vec<(&Proof, &[BlsScalar])> = (0..len)
            .map(|i| {
                let (proof, public_inputs) = &proofs[i % proofs.len()];
                (proof, public_inputs.as_slice())
            })
            .collect();
        time("Verify batch (32 PI)   ", len, &|| {
            verifier.verify_batch(black_box(&items)).unwrap();
        });
    }
}

fn bench_decode(proofs: &[(Proof, Vec<BlsScalar>)]) {
    for len in [64usize, 256, 1024, 4096] {
        let batch_bytes: Vec<[u8; Proof::SIZE]> = (0..len)
            .map(|i| proofs[i % proofs.len()].0.to_bytes())
            .collect();
        let _ = Proof::from_bytes_batch(&batch_bytes).unwrap();
        let repeat = if len <= 256 { 5 } else { 3 };
        let samples = (0..7)
            .map(|_| {
                let t0 = Instant::now();
                for _ in 0..repeat {
                    black_box(
                        Proof::from_bytes_batch(black_box(&batch_bytes))
                            .unwrap(),
                    );
                }
                t0.elapsed().as_secs_f64() * 1e3 / repeat as f64
            })
            .collect();
        let med = median(samples);
        println!(
            "from_bytes_batch {len:4}:        median = {med:8.2} ms  ({:6.1} us/proof)",
            med * 1e3 / len as f64
        );
    }
}

fn bench_wire(verifier: &Verifier, proofs: &[(Proof, Vec<BlsScalar>)]) {
    for len in [256usize, 1024, 4096] {
        let batch_bytes: Vec<[u8; Proof::SIZE]> = (0..len)
            .map(|i| proofs[i % proofs.len()].0.to_bytes())
            .collect();
        let public_inputs = |i: usize| proofs[i % proofs.len()].1.as_slice();

        let mut separate = Vec::new();
        let mut fused = Vec::new();
        for _ in 0..16 {
            let t0 = Instant::now();
            let decoded =
                Proof::from_bytes_batch(black_box(&batch_bytes)).unwrap();
            let items: Vec<(&Proof, &[BlsScalar])> = decoded
                .iter()
                .enumerate()
                .map(|(i, p)| (p, public_inputs(i)))
                .collect();
            verifier.verify_batch(&items).unwrap();
            separate.push(t0.elapsed().as_secs_f64() * 1e3);

            let t0 = Instant::now();
            let items: Vec<(&[u8; Proof::SIZE], &[BlsScalar])> = batch_bytes
                .iter()
                .enumerate()
                .map(|(i, b)| (b, public_inputs(i)))
                .collect();
            verifier.verify_batch_from_bytes(&items).unwrap();
            fused.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let sep_med = median(separate[1..].to_vec());
        let fused_med = median(fused[1..].to_vec());
        println!(
            "Wire->verified {len:4} (32 PI):  fused = {fused_med:7.2} ms ({:5.1} us/proof) | separate = {sep_med:7.2} ms",
            fused_med * 1e3 / len as f64
        );
    }
}
