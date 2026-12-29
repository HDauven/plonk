// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

use alloc::vec::Vec;

use dusk_bls12_381::BlsScalar;
use merlin::Transcript;

use super::{
    Blinders, Prover, StageProfile, assemble_proof, evaluation_challenge,
    opening_challenges, permutation_challenges, proof_evaluations,
    quotient_challenges,
};
use crate::blst_backend::g1_affine_to_blst;
use crate::commitment_scheme::Commitment;
use crate::composer::Composer;
use crate::gpu_cuda::{
    CircuitSource, GPU_PROVER_MIN_SIZE, GpuNttTables, GpuProof, gpu_challenges,
};
use crate::proof_system::proof::Proof;

impl Prover {
    /// Proves on the GPU, or returns `None` for the caller to use the CPU:
    /// without a GPU, for a small circuit, if the driver fails, and also if the
    /// proof is impossible, for the CPU to say why.
    pub(super) fn prove_on_gpu(
        &self,
        composer: &Composer,
        public_inputs: &[BlsScalar],
        blinders: &Blinders,
        mut transcript: Transcript,
        profile: &mut StageProfile,
    ) -> Option<Proof> {
        if self.size < GPU_PROVER_MIN_SIZE {
            return None;
        }
        let mut gpu =
            GpuProof::start(&self.gpu_circuit, || self.circuit_source())?;

        // round 1
        let wire_comms = gpu
            .commit_wires(composer, public_inputs, &blinders.wires)?
            .map(Commitment::from);
        profile.mark("gpu_wires");

        // round 2
        let (beta, gamma) =
            permutation_challenges(&mut transcript, &wire_comms);
        let z_comm = Commitment::from(gpu.commit_permutation(
            &beta,
            &gamma,
            &blinders.z,
        )?);
        profile.mark("gpu_perm");

        // round 3
        let challenges =
            quotient_challenges(&mut transcript, &z_comm, beta, gamma);
        let t_comms = gpu
            .commit_quotient(&gpu_challenges(&challenges), &blinders.quotient)?
            .map(Commitment::from);
        profile.mark("gpu_quot");

        // round 4
        let z = evaluation_challenge(&mut transcript, &t_comms);
        let z_w = z * self.domain.group_gen;
        let evaluations = proof_evaluations(gpu.evaluate(&z, &z_w)?);
        profile.mark("gpu_evals");

        // round 5
        let (v, v_w) = opening_challenges(&mut transcript, &evaluations);
        let w_z = self.opening_scalars(&challenges, &z, &evaluations, &v);
        let v_w_sq = v_w.square();
        let w_z_w = [BlsScalar::one(), v_w, v_w_sq, v_w_sq * v_w];
        let opening_comms = gpu
            .commit_openings([&z, &z_w], &w_z, &w_z_w)?
            .map(Commitment::from);
        profile.mark("gpu_open");

        Some(assemble_proof(
            wire_comms,
            z_comm,
            t_comms,
            opening_comms,
            evaluations,
        ))
    }

    fn circuit_source(&self) -> CircuitSource<'_> {
        let key = &self.prover_key;
        let powers = self
            .commit_key
            .powers_of_g
            .iter()
            .map(g1_affine_to_blst)
            .collect();
        let ntt = GpuNttTables::new(&self.domain, key);
        CircuitSource {
            powers,
            ntt,
            sigmas: self.sigma_evaluations.each_ref().map(Vec::as_slice),
            polynomials: [
                &key.arithmetic.q_m.0,
                &key.arithmetic.q_l.0,
                &key.arithmetic.q_r.0,
                &key.arithmetic.q_o.0,
                &key.arithmetic.q_f.0,
                &key.arithmetic.q_c.0,
                &key.range.q_range.0,
                &key.logic.q_logic.0,
                &key.fixed_base.q_fixed_group_add.0,
                &key.variable_base.q_variable_group_add.0,
                &key.permutation.s_sigma_4.0,
                &key.permutation.s_sigma_1.0,
                &key.permutation.s_sigma_2.0,
                &key.permutation.s_sigma_3.0,
                &key.arithmetic.q_arith.0,
            ]
            .map(|poly| &poly[..]),
            public_input_indexes: &self.public_input_indexes,
        }
    }
}

#[cfg(test)]
mod tests {
    use dusk_bytes::Serializable;
    use dusk_jubjub::JubJubScalar;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;
    use crate::error::Error;
    use crate::gpu_cuda::is_gpu_available;
    use crate::prelude::{Circuit, Compiler, Constraint, PublicParameters};

    /// Uses every widget, and `rounds` public inputs.
    struct Mixed {
        rounds: u64,
        witness: u64,
        public_input: u64,
        satisfied: bool,
    }

    impl Circuit for Mixed {
        fn circuit(&self, composer: &mut Composer) -> Result<(), Error> {
            for round in 1..=self.rounds {
                let a = composer.append_witness(self.witness + round);
                let b = composer.append_witness(self.witness * round);
                let product =
                    composer.gate_mul(Constraint::new().mult(1).a(a).b(b));
                let expected = if self.satisfied {
                    composer[product]
                } else {
                    composer[product] + BlsScalar::one()
                };
                let expected = composer.append_witness(expected);
                composer.assert_equal(product, expected);
                composer.component_range_bits::<64>(a);
                composer.append_logic_and::<32>(a, b);
                composer.append_logic_xor::<32>(a, b);
                let key = JubJubScalar::from(self.witness + round);
                let key = composer.append_witness(key);
                let point = composer.component_mul_generator(
                    key,
                    dusk_jubjub::GENERATOR_EXTENDED,
                )?;
                composer.component_add_point(point, point);
                composer.append_public(self.public_input * round);
            }
            Ok(())
        }
    }

    fn proofs(
        prover: &Prover,
        circuit: &Mixed,
        seed: u64,
    ) -> (Option<Proof>, Result<Proof, Error>) {
        let mut rng = StdRng::seed_from_u64(seed);
        let composer = Composer::prove_fast(prover.constraints, circuit);
        let composer = composer.unwrap();
        let public_inputs: Vec<_> = prover
            .public_input_indexes
            .iter()
            .map(|index| composer.public_input(*index).unwrap())
            .collect();
        let blinders = Blinders::sample(&mut rng);
        let args = (&composer, &public_inputs[..], &blinders);
        let mut profile = StageProfile::start();
        let on_gpu = prover.prove_on_gpu(
            args.0,
            args.1,
            args.2,
            prover.transcript.clone(),
            &mut profile,
        );
        let on_cpu = prover.prove_on_cpu(
            args.0,
            args.1,
            args.2,
            prover.transcript.clone(),
            &mut profile,
        );
        (on_gpu, on_cpu)
    }

    #[test]
    fn gpu_cuda_proofs_equal_cpu_proofs() {
        if !is_gpu_available() {
            eprintln!("skipped: no CUDA GPU");
            return;
        }
        let pp = PublicParameters::setup(
            1 << 15,
            &mut StdRng::seed_from_u64(0x91c0_0001),
        )
        .unwrap();
        // From large to small, for each proof to meet the rest of a longer one
        // in the buffers.
        for (rounds, log2_size) in [(16, 14), (8, 13), (4, 12)] {
            let circuit = |witness, public_input, satisfied| Mixed {
                rounds,
                witness,
                public_input,
                satisfied,
            };
            let (prover, _) = Compiler::compile_with_circuit(
                &pp,
                b"gpu-proof",
                &circuit(0, 0, true),
            )
            .unwrap();
            assert_eq!(prover.size, 1 << log2_size);
            for (witness, public_input) in [(5, 9), (77, 0), (1 << 40, 3)] {
                let circuit = circuit(witness, public_input, true);
                let (on_gpu, on_cpu) = proofs(&prover, &circuit, witness);
                assert_eq!(
                    on_gpu.expect("the GPU is free").to_bytes(),
                    on_cpu.unwrap().to_bytes(),
                    "2^{log2_size}, witness {witness}"
                );
            }
            let (on_gpu, on_cpu) =
                proofs(&prover, &circuit(5, 9, false), 0x91c0_0002);
            assert!(on_gpu.is_none(), "the circuit is not satisfied");
            assert!(matches!(on_cpu, Err(Error::CircuitUnsatisfied)));
        }
    }
}
