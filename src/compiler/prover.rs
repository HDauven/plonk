// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

use alloc::vec::Vec;
use core::ops;

use dusk_bls12_381::BlsScalar;
use dusk_bytes::{DeserializableSlice, Serializable};
use ff::Field;
use merlin::Transcript;
use rand_core::{CryptoRng, RngCore};

use super::{Circuit, Composer, PlonkVersion};
use crate::commitment_scheme::{CommitKey, Commitment};
use crate::compiler::prover::linearization_poly::ProofEvaluations;
use crate::error::Error;
use crate::fft::{EvaluationDomain, Polynomial};
use crate::proof_system::proof::Proof;
#[cfg(not(feature = "std"))]
use crate::proof_system::quotient_poly;
use crate::proof_system::{ProverKey, VerifierKey, linearization_poly};
use crate::transcript::TranscriptProtocol;
#[cfg(not(feature = "std"))]
use crate::util::batch_inversion;

#[cfg(feature = "gpu-cuda")]
mod gpu;
#[cfg(feature = "std")]
mod permutation;
#[cfg(feature = "std")]
mod quotient;

/// Immutable prover state shared by every clone of a [`Prover`].
///
/// Targets without `std` may lack the atomics `Arc` needs, so there a clone
/// copies the state.
#[cfg(feature = "std")]
type Shared<T> = alloc::sync::Arc<T>;
#[cfg(not(feature = "std"))]
type Shared<T> = alloc::boxed::Box<T>;

/// Turbo Prover with processed keys
///
/// Proving is not constant-time: an attacker who can observe the proving
/// machine may learn about the witness. See the crate README.
#[derive(Clone)]
pub struct Prover {
    label: Vec<u8>,
    pub(crate) prover_key: Shared<ProverKey>,
    pub(crate) commit_key: Shared<CommitKey>,
    #[cfg(feature = "blst-backend")]
    commit_tables: Shared<crate::blst_backend::CommitTables>,
    pub(crate) verifier_key: VerifierKey,
    pub(crate) transcript: Transcript,
    sigma_evaluations: Shared<[Vec<BlsScalar>; 4]>,
    domain: EvaluationDomain,
    #[cfg(not(feature = "std"))]
    quotient_domain: EvaluationDomain,
    #[cfg(not(feature = "std"))]
    vanishing_coset_inverses: [BlsScalar; 8],
    #[cfg(feature = "std")]
    tables: Shared<std::sync::OnceLock<Tables>>,
    #[cfg(feature = "gpu-cuda")]
    gpu_circuit: Shared<std::sync::OnceLock<crate::gpu_cuda::GpuCircuit>>,
    pub(crate) size: usize,
    pub(crate) constraints: usize,
    public_input_indexes: Vec<usize>,
}

/// Tables that speed up every proof.
#[cfg(feature = "std")]
struct Tables {
    engine: crate::fr_vector::Engine,
    /// The elements of the domain.
    roots: Vec<crate::fast_fr::FastFr>,
    /// Interpolates evaluations on the domain.
    ifft: crate::fr_fft::Fft,
    quotient: quotient::QuotientTables,
}

// The low 32 bits are deliberately all ones. Previous 32-bit decoders read
// this as the label length and must reject new-format provers instead of
// truncating away a version bit and silently dropping the row layout.
const PROVER_FORMAT_V2_MAGIC: u64 = 0x5052_5632_FFFF_FFFF;

impl ops::Deref for Prover {
    type Target = ProverKey;

    fn deref(&self) -> &Self::Target {
        &self.prover_key
    }
}

impl Prover {
    pub(crate) fn new(
        label: Vec<u8>,
        prover_key: ProverKey,
        commit_key: CommitKey,
        verifier_key: VerifierKey,
        size: usize,
        constraints: usize,
        public_input_indexes: Vec<usize>,
    ) -> Result<Self, Error> {
        if constraints.checked_next_power_of_two() != Some(size)
            || prover_key.n != size
            || public_input_indexes
                .iter()
                .any(|index| *index >= constraints)
            || public_input_indexes
                .windows(2)
                .any(|indexes| indexes[0] >= indexes[1])
        {
            return Err(dusk_bytes::Error::InvalidData.into());
        }

        let domain = EvaluationDomain::new(constraints)?;
        let quotient_size = domain
            .size()
            .checked_mul(8)
            .ok_or(dusk_bytes::Error::InvalidData)?;
        let quotient_domain = EvaluationDomain::new(quotient_size)?;

        // Compilation constructs these evaluations for this exact quotient
        // domain, while checked decoding validates their domain, length, and
        // values before construction reaches here. Keep the checks local too,
        // so malformed source data can never become cached proving state.
        let vanishing_evaluations = &prover_key.v_h_coset_8n().evals;
        if vanishing_evaluations.len() != quotient_domain.size()
            || vanishing_evaluations
                .iter()
                .any(|evaluation| *evaluation == BlsScalar::zero())
        {
            return Err(dusk_bytes::Error::InvalidData.into());
        }
        #[cfg(not(feature = "std"))]
        let vanishing_coset_inverses = {
            let mut inverses: [_; 8] = vanishing_evaluations
                .get(..8)
                .and_then(|evaluations| evaluations.try_into().ok())
                .ok_or(dusk_bytes::Error::InvalidData)?;
            batch_inversion(&mut inverses);
            inverses
        };

        let transcript =
            Transcript::base(label.as_slice(), &verifier_key, constraints);
        let sigma_evaluations = Shared::new([
            domain.fft(&prover_key.permutation.s_sigma_1.0),
            domain.fft(&prover_key.permutation.s_sigma_2.0),
            domain.fft(&prover_key.permutation.s_sigma_3.0),
            domain.fft(&prover_key.permutation.s_sigma_4.0),
        ]);

        Ok(Self {
            label,
            prover_key: Shared::new(prover_key),
            commit_key: Shared::new(commit_key),
            #[cfg(feature = "blst-backend")]
            commit_tables: Shared::default(),
            verifier_key,
            transcript,
            sigma_evaluations,
            domain,
            #[cfg(not(feature = "std"))]
            quotient_domain,
            #[cfg(not(feature = "std"))]
            vanishing_coset_inverses,
            #[cfg(feature = "std")]
            tables: Shared::default(),
            #[cfg(feature = "gpu-cuda")]
            gpu_circuit: Shared::default(),
            size,
            constraints,
            public_input_indexes,
        })
    }

    /// Tables built by the first proof of this prover or of any of its clones.
    #[cfg(feature = "std")]
    fn tables(&self) -> &Tables {
        crate::util::get_or_build(&self.tables, || {
            let domain = &self.domain;
            let engine = crate::fr_vector::Engine::detect(self.size);
            Tables {
                engine,
                roots: crate::fr_poly::powers(
                    &BlsScalar::one(),
                    &domain.group_gen,
                    self.size,
                ),
                ifft: crate::fr_fft::Fft::new(
                    engine,
                    domain.log_size_of_group,
                    &domain.group_gen_inv,
                    &BlsScalar::one(),
                    &domain.size_inv,
                ),
                quotient: quotient::QuotientTables::new(
                    engine,
                    domain,
                    &self.prover_key,
                ),
            }
        })
    }

    /// Adds `blinders` times `X^n - 1` to a polynomial with `n` coefficients,
    /// preserving every evaluation on the domain.
    ///
    /// appends:
    ///
    /// with two blinders: (b2*X^(n+1) + b1*X^n - b2*X - b1) + witnesses
    /// with three: (b3*X^(n+2) + b2*X^(n+1) + b1*X^n - b3*X^2 - b2*X - b1) +
    /// witnesses
    fn blind(
        mut coefficients: Vec<BlsScalar>,
        blinders: &[BlsScalar],
    ) -> Polynomial {
        for (i, blinder) in blinders.iter().enumerate() {
            coefficients[i] -= blinder;
            coefficients.push(*blinder);
        }
        Polynomial::from_coefficients_vec(coefficients)
    }

    /// Interpolates `witnesses` and blinds them with `hiding_degree + 1` random
    /// scalars.
    #[cfg(test)]
    pub(crate) fn blind_poly<R>(
        rng: &mut R,
        witnesses: &[BlsScalar],
        hiding_degree: usize,
        domain: &EvaluationDomain,
    ) -> Polynomial
    where
        R: RngCore + CryptoRng,
    {
        let blinders: Vec<_> = (0..=hiding_degree)
            .map(|_| BlsScalar::random(&mut *rng))
            .collect();
        Self::blind(domain.ifft(witnesses), &blinders)
    }

    fn sample_wire_blinders<R>(rng: &mut R) -> [BlsScalar; 11]
    where
        R: RngCore + CryptoRng,
    {
        core::array::from_fn(|_| BlsScalar::random(&mut *rng))
    }

    /// The blinders of each wire.
    fn split_wire_blinders(blinders: &[BlsScalar; 11]) -> [&[BlsScalar]; 4] {
        // The shifted wires a, b and d are opened at both z and z * omega.
        // Quadratic masks leave one random coefficient after those two
        // evaluations to hide the commitment. The c wire needs a linear mask.
        [
            &blinders[..3],
            &blinders[3..6],
            &blinders[6..8],
            &blinders[8..],
        ]
    }

    fn evaluate_polynomials<const N: usize>(
        targets: &[(&Polynomial, BlsScalar); N],
        domain_size: usize,
    ) -> [BlsScalar; N] {
        #[cfg(feature = "std")]
        {
            const PARALLEL_EVAL_MIN_DOMAIN: usize = 1 << 10;
            if domain_size >= PARALLEL_EVAL_MIN_DOMAIN
                && rayon::current_num_threads() > 1
            {
                use rayon::prelude::*;

                let mut values = [BlsScalar::zero(); N];
                values.par_iter_mut().zip(&targets[..]).for_each(
                    |(slot, (poly, point))| {
                        *slot = poly.evaluate(point);
                    },
                );
                return values;
            }
        }

        let _ = domain_size;
        core::array::from_fn(|i| targets[i].0.evaluate(&targets[i].1))
    }

    /// Commit to several polynomials at once.
    fn commit<const K: usize>(
        &self,
        polynomials: [&Polynomial; K],
    ) -> Result<[Commitment; K], Error> {
        #[cfg(feature = "blst-backend")]
        {
            let powers = &self.commit_key.powers_of_g;
            if polynomials.iter().any(|poly| poly.len() > powers.len()) {
                return Err(Error::PolynomialDegreeTooLarge);
            }
            if let Some(commitments) = self
                .commit_tables
                .commit(powers, polynomials.map(|poly| &poly[..]))
            {
                return Ok(commitments.map(Commitment::from));
            }
        }

        let mut out = [Commitment::default(); K];
        #[cfg(feature = "std")]
        {
            use rayon::prelude::*;

            out.par_iter_mut().zip(&polynomials[..]).try_for_each(
                |(slot, poly)| {
                    *slot = self.commit_key.commit(poly)?;
                    Ok::<_, Error>(())
                },
            )?;
        }
        #[cfg(not(feature = "std"))]
        for (slot, poly) in out.iter_mut().zip(polynomials) {
            *slot = self.commit_key.commit(poly)?;
        }
        Ok(out)
    }

    fn prepare_serialize(
        &self,
    ) -> (usize, Vec<u8>, Vec<u8>, [u8; VerifierKey::SIZE]) {
        // Quotient caches are derived state. Omitting them preserves the
        // format and ensures checked decoding always rebuilds fresh values.
        let prover_key = self.prover_key.to_var_bytes();
        let commit_key = self.commit_key.to_raw_var_bytes();
        let verifier_key = self.verifier_key.to_bytes();

        let label_len = self.label.len();
        let prover_key_len = prover_key.len();
        let commit_key_len = commit_key.len();
        let verifier_key_len = verifier_key.len();

        let public_input_indexes_len =
            self.public_input_indexes.len() * u64::SIZE;
        let size = 8 * u64::SIZE
            + label_len
            + prover_key_len
            + commit_key_len
            + verifier_key_len
            + public_input_indexes_len;

        (size, prover_key, commit_key, verifier_key)
    }

    /// Serialized size in bytes
    pub fn serialized_size(&self) -> usize {
        self.prepare_serialize().0
    }

    /// Serialize the prover into bytes
    pub fn to_bytes(&self) -> Vec<u8> {
        let (size, prover_key, commit_key, verifier_key) =
            self.prepare_serialize();
        let mut bytes = Vec::with_capacity(size);

        let label_len = self.label.len() as u64;
        let prover_key_len = prover_key.len() as u64;
        let commit_key_len = commit_key.len() as u64;
        let verifier_key_len = verifier_key.len() as u64;
        let size = self.size as u64;
        let constraints = self.constraints as u64;

        bytes.extend(PROVER_FORMAT_V2_MAGIC.to_be_bytes());
        bytes.extend(label_len.to_be_bytes());
        bytes.extend(prover_key_len.to_be_bytes());
        bytes.extend(commit_key_len.to_be_bytes());
        bytes.extend(verifier_key_len.to_be_bytes());
        bytes.extend(size.to_be_bytes());
        bytes.extend(constraints.to_be_bytes());

        bytes.extend(self.label.as_slice());
        bytes.extend(prover_key);
        bytes.extend(commit_key);
        bytes.extend(verifier_key);
        bytes.extend((self.public_input_indexes.len() as u64).to_be_bytes());
        for index in &self.public_input_indexes {
            bytes.extend((*index as u64).to_be_bytes());
        }

        bytes
    }

    /// Attempt to deserialize the prover from bytes generated via
    /// [`Self::to_bytes`]
    pub fn try_from_bytes<B>(bytes: B) -> Result<Self, Error>
    where
        B: AsRef<[u8]>,
    {
        let mut bytes = bytes.as_ref();

        if bytes.len() < 56 {
            return Err(Error::NotEnoughBytes);
        }

        let (magic, remainder) = bytes
            .split_first_chunk::<8>()
            .ok_or(Error::NotEnoughBytes)?;
        if u64::from_be_bytes(*magic) != PROVER_FORMAT_V2_MAGIC {
            return Err(dusk_bytes::Error::InvalidData.into());
        }
        bytes = remainder;

        let label_len = <[u8; 8]>::try_from(&bytes[..8]).expect("checked len");
        let label_len = usize::try_from(u64::from_be_bytes(label_len))
            .map_err(|_| dusk_bytes::Error::InvalidData)?;
        bytes = &bytes[8..];

        let prover_key_len =
            <[u8; 8]>::try_from(&bytes[..8]).expect("checked len");
        let prover_key_len =
            usize::try_from(u64::from_be_bytes(prover_key_len))
                .map_err(|_| dusk_bytes::Error::InvalidData)?;
        bytes = &bytes[8..];

        let commit_key_len =
            <[u8; 8]>::try_from(&bytes[..8]).expect("checked len");
        let commit_key_len =
            usize::try_from(u64::from_be_bytes(commit_key_len))
                .map_err(|_| dusk_bytes::Error::InvalidData)?;
        bytes = &bytes[8..];

        let verifier_key_len =
            <[u8; 8]>::try_from(&bytes[..8]).expect("checked len");
        let verifier_key_len =
            usize::try_from(u64::from_be_bytes(verifier_key_len))
                .map_err(|_| dusk_bytes::Error::InvalidData)?;
        bytes = &bytes[8..];

        let size = <[u8; 8]>::try_from(&bytes[..8]).expect("checked len");
        let size = usize::try_from(u64::from_be_bytes(size))
            .map_err(|_| dusk_bytes::Error::InvalidData)?;
        bytes = &bytes[8..];

        let constraints =
            <[u8; 8]>::try_from(&bytes[..8]).expect("checked len");
        let constraints = usize::try_from(u64::from_be_bytes(constraints))
            .map_err(|_| dusk_bytes::Error::InvalidData)?;
        bytes = &bytes[8..];

        let required_len = label_len
            .checked_add(prover_key_len)
            .and_then(|len| len.checked_add(commit_key_len))
            .and_then(|len| len.checked_add(verifier_key_len))
            .ok_or(dusk_bytes::Error::InvalidData)?;

        if bytes.len() < required_len {
            return Err(Error::NotEnoughBytes);
        }

        if constraints.checked_next_power_of_two() != Some(size) {
            return Err(dusk_bytes::Error::InvalidData.into());
        }

        // The verifier key has a fixed-size encoding: a longer segment would
        // decode from its prefix.
        if verifier_key_len > VerifierKey::SIZE {
            return Err(dusk_bytes::Error::InvalidData.into());
        }

        let label = &bytes[..label_len];
        bytes = &bytes[label_len..];

        let prover_key = &bytes[..prover_key_len];
        bytes = &bytes[prover_key_len..];

        let commit_key = &bytes[..commit_key_len];
        bytes = &bytes[commit_key_len..];

        let verifier_key = &bytes[..verifier_key_len];
        bytes = &bytes[verifier_key_len..];

        let (public_input_indexes_len, remainder) = bytes
            .split_first_chunk::<8>()
            .ok_or(Error::NotEnoughBytes)?;
        let public_input_indexes_len =
            u64::from_be_bytes(*public_input_indexes_len);
        let public_input_indexes_len =
            usize::try_from(public_input_indexes_len)
                .map_err(|_| dusk_bytes::Error::InvalidData)?;
        bytes = remainder;

        if public_input_indexes_len > constraints {
            return Err(dusk_bytes::Error::InvalidData.into());
        }
        let indexes_bytes_len = public_input_indexes_len
            .checked_mul(u64::SIZE)
            .ok_or(dusk_bytes::Error::InvalidData)?;
        if bytes.len() < indexes_bytes_len {
            return Err(Error::NotEnoughBytes);
        }
        if bytes.len() > indexes_bytes_len {
            return Err(dusk_bytes::Error::InvalidData.into());
        }
        let public_input_indexes = bytes
            .as_chunks::<{ u64::SIZE }>()
            .0
            .iter()
            .map(|bytes| {
                let index = u64::from_be_bytes(*bytes);
                usize::try_from(index)
                    .map_err(|_| dusk_bytes::Error::InvalidData)
            })
            .collect::<Result<Vec<_>, _>>()?;

        let label = label.to_vec();
        let prover_key = ProverKey::from_slice(prover_key)?;

        if prover_key.n != size {
            return Err(dusk_bytes::Error::InvalidData.into());
        }

        let commit_key = CommitKey::from_raw_var_bytes(commit_key)?;

        let verifier_key = VerifierKey::from_slice(verifier_key)?;

        Self::new(
            label,
            prover_key,
            commit_key,
            verifier_key,
            size,
            constraints,
            public_input_indexes,
        )
    }

    /// Prove the circuit using the current (latest) proving behavior.
    pub fn prove<C, R>(
        &self,
        rng: &mut R,
        circuit: &C,
    ) -> Result<(Proof, Vec<BlsScalar>), Error>
    where
        C: Circuit,
        R: RngCore + CryptoRng,
    {
        self.prove_with_version(rng, circuit, PlonkVersion::current())
    }

    /// Prove the circuit using an explicitly selected version.
    pub fn prove_with_version<C, R>(
        &self,
        rng: &mut R,
        circuit: &C,
        version: PlonkVersion,
    ) -> Result<(Proof, Vec<BlsScalar>), Error>
    where
        C: Circuit,
        R: RngCore + CryptoRng,
    {
        match version {
            PlonkVersion::V1 => Err(Error::UnsupportedProvingVersion),
            PlonkVersion::V2 => self.prove_legacy(rng, circuit, version),
            PlonkVersion::V3 => self.prove_inner(rng, circuit, version),
        }
    }

    fn prove_legacy<C, R>(
        &self,
        rng: &mut R,
        circuit: &C,
        version: PlonkVersion,
    ) -> Result<(Proof, Vec<BlsScalar>), Error>
    where
        C: Circuit,
        R: RngCore + CryptoRng,
    {
        #[cfg(feature = "legacy-proving")]
        {
            self.prove_inner(rng, circuit, version)
        }

        #[cfg(not(feature = "legacy-proving"))]
        {
            let _ = (rng, circuit, version);
            Err(Error::LegacyProvingDisabled)
        }
    }

    fn transcript_for_version(&self, version: PlonkVersion) -> Transcript {
        match version {
            PlonkVersion::V1 | PlonkVersion::V2 => self.transcript.clone(),
            PlonkVersion::V3 => Transcript::base_v3(
                self.label.as_slice(),
                &self.verifier_key,
                self.constraints,
            ),
        }
    }

    fn prove_inner<C, R>(
        &self,
        rng: &mut R,
        circuit: &C,
        version: PlonkVersion,
    ) -> Result<(Proof, Vec<BlsScalar>), Error>
    where
        C: Circuit,
        R: RngCore + CryptoRng,
    {
        let mut profile = StageProfile::start();

        let composer = Composer::prove_fast(self.constraints, circuit)?;
        profile.mark("composer");

        let mut transcript = self.transcript_for_version(version);

        let public_inputs_len = composer.public_inputs.len();
        if public_inputs_len != self.public_input_indexes.len() {
            return Err(Error::InconsistentPublicInputsLen {
                expected: self.public_input_indexes.len(),
                provided: public_inputs_len,
            });
        }
        let public_inputs = self
            .public_input_indexes
            .iter()
            .map(|index| {
                composer
                    .public_input(*index)
                    .ok_or(Error::PublicInputNotFound { index: *index })
            })
            .collect::<Result<Vec<_>, _>>()?;
        public_inputs
            .iter()
            .for_each(|pi| transcript.append_scalar(b"pi", pi));

        let blinders = Blinders::sample(rng);

        #[cfg(feature = "gpu-cuda")]
        if let Some(proof) = self.prove_on_gpu(
            &composer,
            &public_inputs,
            &blinders,
            transcript.clone(),
            &mut profile,
        ) {
            profile.finish(self.size);
            return Ok((proof, public_inputs));
        }

        let proof = self.prove_on_cpu(
            &composer,
            &public_inputs,
            &blinders,
            transcript,
            &mut profile,
        )?;
        profile.finish(self.size);
        Ok((proof, public_inputs))
    }

    fn prove_on_cpu(
        &self,
        prover: &Composer,
        public_inputs: &[BlsScalar],
        blinders: &Blinders,
        mut transcript: Transcript,
        profile: &mut StageProfile,
    ) -> Result<Proof, Error> {
        let size = self.size;
        let domain = self.domain;
        #[cfg(feature = "std")]
        let tables = self.tables();
        #[cfg(not(feature = "std"))]
        let ifft_roots = domain.precompute_ifft_roots();
        let interpolate = |evaluations: &[BlsScalar],
                           blinders: &[BlsScalar]| {
            #[cfg(feature = "std")]
            let coefficients =
                tables.ifft.interpolate(evaluations, blinders.len());
            #[cfg(not(feature = "std"))]
            let coefficients = domain.ifft_with_roots(evaluations, &ifft_roots);
            Self::blind(coefficients, blinders)
        };

        // round 1
        // convert wires to padded scalars
        let mut a_scalars = vec![BlsScalar::zero(); size];
        let mut b_scalars = vec![BlsScalar::zero(); size];
        let mut c_scalars = vec![BlsScalar::zero(); size];
        let mut d_scalars = vec![BlsScalar::zero(); size];

        for i in 0..prover.constraints() {
            let [a, b, c, d] = prover.wires(i);
            a_scalars[i] = prover[a];
            b_scalars[i] = prover[b];
            c_scalars[i] = prover[c];
            d_scalars[i] = prover[d];
        }

        let wire_blinders = Self::split_wire_blinders(&blinders.wires);
        let wires = [&a_scalars, &b_scalars, &c_scalars, &d_scalars];
        let [a_poly, b_poly, c_poly, d_poly] = {
            let mut polynomials = [const { Polynomial::zero() }; 4];
            #[cfg(feature = "std")]
            rayon::scope(|scope| {
                for ((slot, wire), blinders) in
                    polynomials.iter_mut().zip(wires).zip(wire_blinders)
                {
                    let interpolate = &interpolate;
                    scope.spawn(move |_| *slot = interpolate(wire, blinders));
                }
            });
            #[cfg(not(feature = "std"))]
            for ((slot, wire), blinders) in
                polynomials.iter_mut().zip(wires).zip(wire_blinders)
            {
                *slot = interpolate(wire, blinders);
            }
            polynomials
        };
        profile.mark("wire_ifft");

        // commit to wire polynomials
        // ([a(x)]_1, [b(x)]_1, [c(x)]_1, [d(x)]_1)
        #[cfg(feature = "blst-backend")]
        let wire_commitments = {
            for (wire, blinders) in [
                &mut a_scalars,
                &mut b_scalars,
                &mut c_scalars,
                &mut d_scalars,
            ]
            .into_iter()
            .zip(wire_blinders)
            {
                wire.extend_from_slice(blinders);
            }
            let commitments = self.commit_tables.commit_wires(
                &self.commit_key.powers_of_g,
                &domain,
                [&a_scalars, &b_scalars, &c_scalars, &d_scalars],
            );
            for wire in [
                &mut a_scalars,
                &mut b_scalars,
                &mut c_scalars,
                &mut d_scalars,
            ] {
                wire.truncate(size);
            }
            commitments.map(|c| c.map(Commitment::from))
        };
        #[cfg(not(feature = "blst-backend"))]
        let wire_commitments = None;
        let wire_comms = match wire_commitments {
            Some(commitments) => commitments,
            None => self.commit([&a_poly, &b_poly, &c_poly, &d_poly])?,
        };
        profile.mark("wire_msm");

        // round 2
        let (beta, gamma) =
            permutation_challenges(&mut transcript, &wire_comms);
        let sigma = [
            self.sigma_evaluations[0].as_slice(),
            self.sigma_evaluations[1].as_slice(),
            self.sigma_evaluations[2].as_slice(),
            self.sigma_evaluations[3].as_slice(),
        ];
        let wires = [
            a_scalars.as_slice(),
            b_scalars.as_slice(),
            c_scalars.as_slice(),
            d_scalars.as_slice(),
        ];
        #[cfg(feature = "std")]
        let permutation = permutation::evaluate(
            tables.engine,
            &tables.roots,
            wires,
            sigma,
            &beta,
            &gamma,
        );
        #[cfg(not(feature = "std"))]
        let permutation = prover
            .perm
            .compute_permutation_vec(&domain, wires, &beta, &gamma, sigma);

        let z_poly = interpolate(&permutation, &blinders.z);
        profile.mark("perm+z_ifft");
        let [z_comm] = self.commit([&z_poly])?;
        profile.mark("z_msm");

        // round 3
        let (
            alpha,
            beta,
            gamma,
            range_sep_challenge,
            logic_sep_challenge,
            fixed_base_sep_challenge,
            var_base_sep_challenge,
        ) = quotient_challenges(&mut transcript, &z_comm, beta, gamma);

        // compute public inputs polynomial
        let pi_poly = if public_inputs.iter().all(|pi| *pi == BlsScalar::zero())
        {
            Polynomial::zero()
        } else {
            let dense_public_inputs = Composer::dense_public_inputs(
                &self.public_input_indexes,
                public_inputs,
                self.size,
            );
            interpolate(&dense_public_inputs, &[])
        };

        // compute quotient polynomial
        #[cfg(feature = "std")]
        let [
            mut t_low_vec,
            mut t_mid_vec,
            mut t_high_vec,
            mut t_fourth_vec,
        ] = tables.quotient.compute(
            &tables.ifft,
            &quotient::Witness {
                wires: [&a_poly, &b_poly, &c_poly, &d_poly],
                z: &z_poly,
                public_inputs: &pi_poly,
                alpha,
                beta,
                gamma,
                range: range_sep_challenge,
                logic: logic_sep_challenge,
                fixed_base: fixed_base_sep_challenge,
                variable_base: var_base_sep_challenge,
            },
        );
        #[cfg(not(feature = "std"))]
        let [
            mut t_low_vec,
            mut t_mid_vec,
            mut t_high_vec,
            mut t_fourth_vec,
        ] = {
            let t_poly = quotient_poly::compute(
                &self.quotient_domain,
                &self.prover_key,
                &z_poly,
                (&a_poly, &b_poly, &c_poly, &d_poly),
                &pi_poly,
                &self.vanishing_coset_inverses,
                &(
                    alpha,
                    beta,
                    gamma,
                    range_sep_challenge,
                    logic_sep_challenge,
                    fixed_base_sep_challenge,
                    var_base_sep_challenge,
                ),
            )?;
            let domain_size = domain.size();
            [
                t_poly[0..domain_size].to_vec(),
                t_poly[domain_size..2 * domain_size].to_vec(),
                t_poly[2 * domain_size..3 * domain_size].to_vec(),
                t_poly[3 * domain_size..].to_vec(),
            ]
        };
        profile.mark("quot");

        // blind the quotient split polynomials
        let [b_12, b_13, b_14] = blinders.quotient;

        // t_low'(X) + b_12*X^n
        t_low_vec.push(b_12);

        // t_mid'(X) - b_12 + b_13*X^n
        t_mid_vec[0] -= b_12;
        t_mid_vec.push(b_13);

        // t_high'(X) - b_13 + b_14*X^n
        t_high_vec[0] -= b_13;
        t_high_vec.push(b_14);

        // t_fourth'(X) - b_14
        t_fourth_vec[0] -= b_14;

        let t_low_poly = Polynomial::from_coefficients_vec(t_low_vec);
        let t_mid_poly = Polynomial::from_coefficients_vec(t_mid_vec);
        let t_high_poly = Polynomial::from_coefficients_vec(t_high_vec);
        let t_fourth_poly = Polynomial::from_coefficients_vec(t_fourth_vec);

        // commit to split quotient polynomial
        let t_comms = self.commit([
            &t_low_poly,
            &t_mid_poly,
            &t_high_poly,
            &t_fourth_poly,
        ])?;
        profile.mark("quot_msm");

        // round 4
        // compute evaluation challenge 'z'
        let z_challenge = evaluation_challenge(&mut transcript, &t_comms);
        let z_w_challenge = z_challenge * domain.group_gen;

        // compute opening, shifted, and selector evaluations
        let eval_targets: [(&Polynomial, BlsScalar); 16] = [
            (&a_poly, z_challenge),
            (&b_poly, z_challenge),
            (&c_poly, z_challenge),
            (&d_poly, z_challenge),
            (&self.prover_key.permutation.s_sigma_1.0, z_challenge),
            (&self.prover_key.permutation.s_sigma_2.0, z_challenge),
            (&self.prover_key.permutation.s_sigma_3.0, z_challenge),
            (&z_poly, z_w_challenge),
            (&a_poly, z_w_challenge),
            (&b_poly, z_w_challenge),
            (&d_poly, z_w_challenge),
            // These selector/constant polynomials are shared across widgets.
            // Evaluate them from the arithmetic key to match transcript-seeded
            // commitments under the corresponding labels.
            (&self.prover_key.arithmetic.q_arith.0, z_challenge),
            (&self.prover_key.arithmetic.q_c.0, z_challenge),
            (&self.prover_key.arithmetic.q_l.0, z_challenge),
            (&self.prover_key.arithmetic.q_r.0, z_challenge),
            (&pi_poly, z_challenge),
        ];

        let eval_values = Self::evaluate_polynomials(&eval_targets, size);
        let [
            a_eval,
            b_eval,
            c_eval,
            d_eval,
            s_sigma_1_eval,
            s_sigma_2_eval,
            s_sigma_3_eval,
            z_eval,
            a_w_eval,
            b_w_eval,
            d_w_eval,
            q_arith_eval,
            q_c_eval,
            q_l_eval,
            q_r_eval,
            pi_eval,
        ] = eval_values;
        let evaluations = proof_evaluations([
            a_eval,
            b_eval,
            c_eval,
            d_eval,
            s_sigma_1_eval,
            s_sigma_2_eval,
            s_sigma_3_eval,
            z_eval,
            a_w_eval,
            b_w_eval,
            d_w_eval,
            q_arith_eval,
            q_c_eval,
            q_l_eval,
            q_r_eval,
        ]);

        // round 5
        // compute the opening challenges 'v' and 'v_w'
        let (v_challenge, v_w_challenge) =
            opening_challenges(&mut transcript, &evaluations);

        // The terms of the linearization polynomial, which are also those of
        // the opening proof polynomial 'W_z(X)'. This leaves out the
        // constant term, which has no effect on that polynomial.
        let mut terms = linearization_poly::terms(
            &self.prover_key,
            &linearization_poly::LinearizationChallenges {
                alpha,
                beta,
                gamma,
                range_separation: range_sep_challenge,
                logic_separation: logic_sep_challenge,
                fixed_base_separation: fixed_base_sep_challenge,
                variable_base_separation: var_base_sep_challenge,
                z: z_challenge,
            },
            &z_poly,
            &evaluations,
            &domain,
            [&t_low_poly, &t_mid_poly, &t_high_poly, &t_fourth_poly],
        )
        .to_vec();
        let mut opening_eval = -evaluations.linearization_constant(
            &domain.evaluate_first_lagrange_coefficient(z_challenge),
            &pi_eval,
            &alpha,
            &beta,
            &gamma,
        );
        let mut power = v_challenge;
        for (polynomial, evaluation) in [
            (&a_poly, a_eval),
            (&b_poly, b_eval),
            (&c_poly, c_eval),
            (&d_poly, d_eval),
            (&self.prover_key.permutation.s_sigma_1.0, s_sigma_1_eval),
            (&self.prover_key.permutation.s_sigma_2.0, s_sigma_2_eval),
            (&self.prover_key.permutation.s_sigma_3.0, s_sigma_3_eval),
            // Bind selector evaluations (q_*) used inside the verifier
            // linearization commitment to their committed polynomials by
            // including them in the same batched opening at `z`.
            (&self.prover_key.arithmetic.q_arith.0, q_arith_eval),
            (&self.prover_key.arithmetic.q_c.0, q_c_eval),
            (&self.prover_key.arithmetic.q_l.0, q_l_eval),
            (&self.prover_key.arithmetic.q_r.0, q_r_eval),
        ] {
            terms.push((power, polynomial));
            opening_eval += power * evaluation;
            power *= v_challenge;
        }
        // The shifted opening proof polynomial 'W_zw(X)'
        let shifted_terms = [
            (BlsScalar::one(), &z_poly),
            (v_w_challenge, &a_poly),
            (v_w_challenge.square(), &b_poly),
            (v_w_challenge.square() * v_w_challenge, &d_poly),
        ];

        let open = || Polynomial::divide_combination(&terms, &z_challenge);
        let open_shifted =
            || Polynomial::divide_combination(&shifted_terms, &z_w_challenge).0;
        #[cfg(feature = "std")]
        let ((aggregate_witness, remainder), shifted_aggregate_witness) =
            rayon::join(open, open_shifted);
        #[cfg(not(feature = "std"))]
        let ((aggregate_witness, remainder), shifted_aggregate_witness) =
            (open(), open_shifted());

        // This is what the verifier checks: at the random point `z`, the
        // constraints are the quotient times the vanishing polynomial. For
        // constraints that do not hold there is no such quotient.
        if remainder != opening_eval {
            return Err(Error::CircuitUnsatisfied);
        }

        let opening_comms =
            self.commit([&aggregate_witness, &shifted_aggregate_witness])?;
        profile.mark("r4+r5");

        Ok(assemble_proof(
            wire_comms,
            z_comm,
            t_comms,
            opening_comms,
            evaluations,
        ))
    }

    /// Scalars of the 24 polynomials whose sum the opening proof at `z` divides
    /// by `X - z`: the 16 of [`linearization_poly::compute_scalars`], then
    /// `a, b, c, d, s_sigma_1, s_sigma_2, s_sigma_3, q_arith`.
    #[cfg(feature = "gpu-cuda")]
    fn opening_scalars(
        &self,
        challenges: &crate::gpu_cuda::QuotientChallenges,
        z: &BlsScalar,
        evaluations: &ProofEvaluations,
        v: &BlsScalar,
    ) -> [BlsScalar; 24] {
        let &(alpha, beta, gamma, range, logic, fixed_base, variable_base) =
            challenges;
        let linearization = linearization_poly::compute_scalars(
            &linearization_poly::LinearizationChallenges {
                alpha,
                beta,
                gamma,
                range_separation: range,
                logic_separation: logic,
                fixed_base_separation: fixed_base,
                variable_base_separation: variable_base,
                z: *z,
            },
            evaluations,
            &self.domain,
        );
        let v_powers = crate::util::powers_of(v, 11);
        let mut scalars = [BlsScalar::zero(); 24];
        scalars[..16].copy_from_slice(&linearization);
        scalars[16..].copy_from_slice(&v_powers[1..9]);
        scalars[5] += v_powers[9];
        scalars[1] += v_powers[10];
        scalars[2] += v_powers[11];
        scalars
    }
}

/// The random scalars of a proof.
struct Blinders {
    /// 3 for `a`, 3 for `b`, 2 for `c` and 3 for `d`.
    wires: [BlsScalar; 11],
    z: [BlsScalar; 3],
    /// `b_12`, `b_13` and `b_14`, which join the parts of the quotient.
    quotient: [BlsScalar; 3],
}

impl Blinders {
    /// The order of the samples is part of the proofs that the tests pin.
    fn sample<R>(rng: &mut R) -> Self
    where
        R: RngCore + CryptoRng,
    {
        Self {
            wires: Prover::sample_wire_blinders(rng),
            z: core::array::from_fn(|_| BlsScalar::random(&mut *rng)),
            quotient: core::array::from_fn(|_| BlsScalar::random(&mut *rng)),
        }
    }
}

/// Adds the wire commitments and returns `beta` and `gamma`.
fn permutation_challenges(
    transcript: &mut Transcript,
    [a_comm, b_comm, c_comm, d_comm]: &[Commitment; 4],
) -> (BlsScalar, BlsScalar) {
    transcript.append_commitment(b"a_comm", a_comm);
    transcript.append_commitment(b"b_comm", b_comm);
    transcript.append_commitment(b"c_comm", c_comm);
    transcript.append_commitment(b"d_comm", d_comm);

    let beta = transcript.challenge_scalar(b"beta");
    transcript.append_scalar(b"beta", &beta);
    let gamma = transcript.challenge_scalar(b"gamma");
    (beta, gamma)
}

/// Adds the commitment to `z` and returns all challenges of the quotient.
fn quotient_challenges(
    transcript: &mut Transcript,
    z_comm: &Commitment,
    beta: BlsScalar,
    gamma: BlsScalar,
) -> (
    BlsScalar,
    BlsScalar,
    BlsScalar,
    BlsScalar,
    BlsScalar,
    BlsScalar,
    BlsScalar,
) {
    transcript.append_commitment(b"z_comm", z_comm);
    (
        transcript.challenge_scalar(b"alpha"),
        beta,
        gamma,
        transcript.challenge_scalar(b"range separation challenge"),
        transcript.challenge_scalar(b"logic separation challenge"),
        transcript.challenge_scalar(b"fixed base separation challenge"),
        transcript.challenge_scalar(b"variable base separation challenge"),
    )
}

/// Adds the commitments to the parts of the quotient and returns `z`.
fn evaluation_challenge(
    transcript: &mut Transcript,
    [t_low_comm, t_mid_comm, t_high_comm, t_fourth_comm]: &[Commitment; 4],
) -> BlsScalar {
    transcript.append_commitment(b"t_low_comm", t_low_comm);
    transcript.append_commitment(b"t_mid_comm", t_mid_comm);
    transcript.append_commitment(b"t_high_comm", t_high_comm);
    transcript.append_commitment(b"t_fourth_comm", t_fourth_comm);
    transcript.challenge_scalar(b"z_challenge")
}

/// Builds [`ProofEvaluations`] from the 15 evaluations in transcript order.
fn proof_evaluations(evals: [BlsScalar; 15]) -> ProofEvaluations {
    let [
        a_eval,
        b_eval,
        c_eval,
        d_eval,
        s_sigma_1_eval,
        s_sigma_2_eval,
        s_sigma_3_eval,
        z_eval,
        a_w_eval,
        b_w_eval,
        d_w_eval,
        q_arith_eval,
        q_c_eval,
        q_l_eval,
        q_r_eval,
    ] = evals;
    ProofEvaluations {
        a_eval,
        b_eval,
        c_eval,
        d_eval,
        a_w_eval,
        b_w_eval,
        d_w_eval,
        q_arith_eval,
        q_c_eval,
        q_l_eval,
        q_r_eval,
        s_sigma_1_eval,
        s_sigma_2_eval,
        s_sigma_3_eval,
        z_eval,
    }
}

/// Adds all evaluations to the transcript and returns `(v, v_w)`.
fn opening_challenges(
    transcript: &mut Transcript,
    evaluations: &ProofEvaluations,
) -> (BlsScalar, BlsScalar) {
    transcript.append_scalar(b"a_eval", &evaluations.a_eval);
    transcript.append_scalar(b"b_eval", &evaluations.b_eval);
    transcript.append_scalar(b"c_eval", &evaluations.c_eval);
    transcript.append_scalar(b"d_eval", &evaluations.d_eval);

    transcript.append_scalar(b"s_sigma_1_eval", &evaluations.s_sigma_1_eval);
    transcript.append_scalar(b"s_sigma_2_eval", &evaluations.s_sigma_2_eval);
    transcript.append_scalar(b"s_sigma_3_eval", &evaluations.s_sigma_3_eval);

    transcript.append_scalar(b"z_eval", &evaluations.z_eval);

    transcript.append_scalar(b"a_w_eval", &evaluations.a_w_eval);
    transcript.append_scalar(b"b_w_eval", &evaluations.b_w_eval);
    transcript.append_scalar(b"d_w_eval", &evaluations.d_w_eval);

    transcript.append_scalar(b"q_arith_eval", &evaluations.q_arith_eval);
    transcript.append_scalar(b"q_c_eval", &evaluations.q_c_eval);
    transcript.append_scalar(b"q_l_eval", &evaluations.q_l_eval);
    transcript.append_scalar(b"q_r_eval", &evaluations.q_r_eval);

    (
        transcript.challenge_scalar(b"v_challenge"),
        transcript.challenge_scalar(b"v_w_challenge"),
    )
}

fn assemble_proof(
    [a_comm, b_comm, c_comm, d_comm]: [Commitment; 4],
    z_comm: Commitment,
    [t_low_comm, t_mid_comm, t_high_comm, t_fourth_comm]: [Commitment; 4],
    [w_z_chall_comm, w_z_chall_w_comm]: [Commitment; 2],
    evaluations: ProofEvaluations,
) -> Proof {
    Proof {
        a_comm,
        b_comm,
        c_comm,
        d_comm,
        z_comm,
        t_low_comm,
        t_mid_comm,
        t_high_comm,
        t_fourth_comm,
        w_z_chall_comm,
        w_z_chall_w_comm,
        evaluations,
    }
}

/// Optional per-stage profiler enabled via `PLONK_STAGE_PROFILE=1`.
struct StageProfile {
    #[cfg(feature = "std")]
    start: Option<std::time::Instant>,
    #[cfg(feature = "std")]
    last: Option<std::time::Instant>,
    #[cfg(feature = "std")]
    marks: Vec<(&'static str, f64)>,
}

impl StageProfile {
    fn start() -> Self {
        #[cfg(feature = "std")]
        {
            static ENABLED: std::sync::OnceLock<bool> =
                std::sync::OnceLock::new();
            let enabled = *ENABLED.get_or_init(|| {
                std::env::var_os("PLONK_STAGE_PROFILE").is_some()
            });
            let now = enabled.then(std::time::Instant::now);
            Self {
                start: now,
                last: now,
                marks: Vec::new(),
            }
        }
        #[cfg(not(feature = "std"))]
        Self {}
    }

    fn mark(&mut self, name: &'static str) {
        #[cfg(feature = "std")]
        if let Some(prev) = self.last {
            let now = std::time::Instant::now();
            self.marks
                .push((name, now.duration_since(prev).as_secs_f64() * 1e3));
            self.last = Some(now);
        }
        #[cfg(not(feature = "std"))]
        let _ = name;
    }

    fn finish(&self, size: usize) {
        #[cfg(feature = "std")]
        if let (Some(start), Some(last)) = (self.start, self.last) {
            let total = last.duration_since(start).as_secs_f64() * 1e3;
            let mut line =
                alloc::format!("[stage n={size:5}] total={total:6.2}ms |");
            for (name, ms) in &self.marks {
                line.push_str(&alloc::format!(" {name}={ms:5.2}"));
            }
            std::eprintln!("{line}");
        }
        #[cfg(not(feature = "std"))]
        let _ = size;
    }
}

#[cfg(test)]
mod blinding_tests;

#[cfg(test)]
mod tests {
    use dusk_bls12_381::BlsScalar;
    use dusk_bytes::{DeserializableSlice, Serializable};
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::{Prover, Shared};
    use crate::error::Error;
    use crate::fft::{EvaluationDomain, Evaluations, Polynomial};
    use crate::prelude::{
        Circuit, Compiler, Composer, Constraint, PublicParameters,
    };
    use crate::proof_system::widget::prover_key_pairs;

    #[derive(Default)]
    struct MinimalCircuit;

    impl Circuit for MinimalCircuit {
        fn circuit(&self, composer: &mut Composer) -> Result<(), Error> {
            let w = composer.append_witness(BlsScalar::from(7u64));
            composer.assert_equal_constant(w, BlsScalar::from(7u64), None);
            Ok(())
        }
    }

    struct PublicInputRows {
        rows: [bool; 2],
        value: BlsScalar,
    }

    impl Default for PublicInputRows {
        fn default() -> Self {
            Self {
                rows: [true, false],
                value: BlsScalar::zero(),
            }
        }
    }

    impl Circuit for PublicInputRows {
        fn circuit(&self, composer: &mut Composer) -> Result<(), Error> {
            for include_public_input in self.rows {
                let constraint = Constraint::new()
                    .left(1)
                    .a(Composer::ONE)
                    .right(1)
                    .b(Composer::ZERO);
                let constraint = if include_public_input {
                    constraint.public(self.value)
                } else {
                    constraint
                };
                composer.gate_add(constraint);
            }
            Ok(())
        }
    }

    fn assert_deserialization_error_without_panic(bytes: &[u8]) {
        let result = std::panic::catch_unwind(|| Prover::try_from_bytes(bytes));
        assert!(result.is_ok(), "deserializer should never panic");
        assert!(
            result.expect("checked above").is_err(),
            "malformed input must be rejected"
        );
    }

    fn serialized_label_len(bytes: &[u8]) -> usize {
        let encoded = u64::from_be_bytes(
            bytes[u64::SIZE..2 * u64::SIZE]
                .try_into()
                .expect("header is complete"),
        );
        encoded as usize
    }

    #[test]
    fn prover_rebuilds_quotient_cache_after_checked_round_trip() {
        let mut setup_rng = StdRng::seed_from_u64(47);
        let pp = PublicParameters::setup(1 << 10, &mut setup_rng)
            .expect("public parameters should build");
        let (prover, _) = Compiler::compile::<MinimalCircuit>(&pp, b"p1.4-3")
            .expect("circuit should compile");

        let bytes = prover.to_bytes();
        let decoded = Prover::try_from_bytes(&bytes)
            .expect("checked prover bytes should decode");

        assert_eq!(decoded.to_bytes(), bytes);
        assert_eq!(decoded.domain, prover.domain);

        let mut original_rng = StdRng::seed_from_u64(48);
        let mut decoded_rng = StdRng::seed_from_u64(48);
        let original_proof = prover
            .prove(&mut original_rng, &MinimalCircuit)
            .expect("compiled prover should prove");
        let decoded_proof = decoded
            .prove(&mut decoded_rng, &MinimalCircuit)
            .expect("decoded prover should prove");
        assert_eq!(decoded_proof, original_proof);
    }

    #[cfg(feature = "std")]
    #[test]
    fn clones_share_state_and_derived_tables_are_built_by_the_first_proof() {
        let mut rng = StdRng::seed_from_u64(51);
        let pp = PublicParameters::setup(1 << 6, &mut rng)
            .expect("public parameters should build");
        let (compiled, _) = Compiler::compile::<MinimalCircuit>(&pp, b"lazy")
            .expect("circuit should compile");
        let decoded = Prover::try_from_bytes(compiled.to_bytes())
            .expect("prover bytes should decode");

        for prover in [compiled, decoded] {
            let clone = prover.clone();
            assert!(Shared::ptr_eq(&prover.prover_key, &clone.prover_key));
            assert!(Shared::ptr_eq(&prover.commit_key, &clone.commit_key));
            assert!(Shared::ptr_eq(
                &prover.sigma_evaluations,
                &clone.sigma_evaluations
            ));
            assert!(prover.tables.get().is_none());

            // A proof by a clone fills the tables for the original, whose
            // proofs do not change.
            let proof = clone
                .prove(&mut StdRng::seed_from_u64(52), &MinimalCircuit)
                .expect("clone should prove");
            let built = prover.tables.get().expect("tables are shared");
            assert!(core::ptr::eq(built, clone.tables()));
            assert_eq!(
                prover
                    .prove(&mut StdRng::seed_from_u64(52), &MinimalCircuit)
                    .expect("original should prove"),
                proof
            );
        }
    }

    #[test]
    fn prover_rejects_public_inputs_moved_from_compiled_rows() {
        let mut setup_rng = StdRng::seed_from_u64(50);
        let pp = PublicParameters::setup(1 << 10, &mut setup_rng)
            .expect("public parameters should build");
        let (prover, _) = Compiler::compile::<PublicInputRows>(&pp, b"pi-rows")
            .expect("circuit should compile");
        let compiled_row = Composer::initialized().constraints();

        for value in [BlsScalar::zero(), BlsScalar::one()] {
            let circuit = PublicInputRows {
                rows: [false, true],
                value,
            };
            let mut rng = StdRng::seed_from_u64(51);
            assert_eq!(
                prover.prove(&mut rng, &circuit),
                Err(Error::PublicInputNotFound {
                    index: compiled_row
                })
            );
        }
    }

    #[test]
    fn decoded_prover_preserves_public_input_rows() {
        let mut setup_rng = StdRng::seed_from_u64(52);
        let pp = PublicParameters::setup(1 << 10, &mut setup_rng)
            .expect("public parameters should build");
        let (prover, verifier) =
            Compiler::compile::<PublicInputRows>(&pp, b"pi-rows")
                .expect("circuit should compile");
        let bytes = prover.to_bytes();
        let decoded = Prover::try_from_bytes(&bytes)
            .expect("serialized prover should decode");
        assert_eq!(decoded.to_bytes(), bytes);

        let original = PublicInputRows {
            rows: [true, false],
            value: BlsScalar::one(),
        };
        let mut rng = StdRng::seed_from_u64(53);
        let (proof, public_inputs) = decoded
            .prove(&mut rng, &original)
            .expect("decoded prover should prove");
        verifier
            .verify(&proof, &public_inputs)
            .expect("proof from decoded prover should verify");

        let moved = PublicInputRows {
            rows: [false, true],
            value: BlsScalar::one(),
        };
        let mut rng = StdRng::seed_from_u64(54);
        assert!(matches!(
            decoded.prove(&mut rng, &moved),
            Err(Error::PublicInputNotFound { .. })
        ));
    }

    #[test]
    fn prover_rejects_public_input_count_mismatch() {
        let mut setup_rng = StdRng::seed_from_u64(54);
        let pp = PublicParameters::setup(1 << 10, &mut setup_rng)
            .expect("public parameters should build");
        let (prover, _) = Compiler::compile::<PublicInputRows>(&pp, b"pi-rows")
            .expect("circuit should compile");

        for (rows, provided) in [([false, false], 0), ([true, true], 2)] {
            let circuit = PublicInputRows {
                rows,
                value: BlsScalar::one(),
            };
            let mut rng = StdRng::seed_from_u64(55);
            assert_eq!(
                prover.prove(&mut rng, &circuit),
                Err(Error::InconsistentPublicInputsLen {
                    expected: 1,
                    provided,
                })
            );
        }
    }

    #[test]
    fn prover_serialization_requires_valid_public_input_layout() {
        let mut setup_rng = StdRng::seed_from_u64(56);
        let pp = PublicParameters::setup(1 << 10, &mut setup_rng)
            .expect("public parameters should build");
        let (prover, _) = Compiler::compile::<PublicInputRows>(&pp, b"pi-rows")
            .expect("circuit should compile");

        let mut legacy = prover.to_bytes();
        legacy[..u64::SIZE].copy_from_slice(&0u64.to_be_bytes());
        assert_deserialization_error_without_panic(&legacy);

        let mut out_of_range = prover.to_bytes();
        let last = out_of_range.len() - u64::SIZE;
        out_of_range[last..]
            .copy_from_slice(&(prover.constraints as u64).to_be_bytes());
        assert_deserialization_error_without_panic(&out_of_range);

        let mut truncated = prover.to_bytes();
        truncated.pop();
        assert!(matches!(
            Prover::try_from_bytes(&truncated),
            Err(Error::NotEnoughBytes)
        ));

        let count_offset = prover.to_bytes().len() - 2 * u64::SIZE;
        let malformed_indexes = |indexes: &[u64]| {
            let mut bytes = prover.to_bytes();
            bytes.truncate(count_offset);
            bytes.extend_from_slice(&(indexes.len() as u64).to_be_bytes());
            for index in indexes {
                bytes.extend_from_slice(&index.to_be_bytes());
            }
            bytes
        };
        assert_deserialization_error_without_panic(&malformed_indexes(&[0, 0]));
        assert_deserialization_error_without_panic(&malformed_indexes(&[1, 0]));

        let mut excessive_count = prover.to_bytes();
        excessive_count.truncate(count_offset);
        excessive_count.extend_from_slice(
            &((prover.constraints + 1) as u64).to_be_bytes(),
        );
        assert_deserialization_error_without_panic(&excessive_count);

        let mut trailing = prover.to_bytes();
        trailing.push(0);
        assert_deserialization_error_without_panic(&trailing);
    }

    #[test]
    fn new_prover_format_is_rejected_by_old_32_bit_header_logic() {
        let mut setup_rng = StdRng::seed_from_u64(57);
        let pp = PublicParameters::setup(1 << 10, &mut setup_rng)
            .expect("public parameters should build");
        let (prover, _) = Compiler::compile::<PublicInputRows>(&pp, b"pi-rows")
            .expect("circuit should compile");
        let bytes = prover.to_bytes();

        // The previous decoder interpreted the first six words as lengths
        // and used truncating u64-to-usize casts. Simulate that logic with
        // u32 so this regression is exercised on every CI target.
        let old_label_len = u64::from_be_bytes(
            bytes[..u64::SIZE].try_into().expect("header is complete"),
        ) as u32;
        let old_prover_key_len = u64::from_be_bytes(
            bytes[u64::SIZE..2 * u64::SIZE]
                .try_into()
                .expect("header is complete"),
        ) as u32;

        assert_eq!(old_label_len, u32::MAX);
        assert!(old_label_len.checked_add(old_prover_key_len).is_none());
    }

    #[cfg(target_pointer_width = "32")]
    #[test]
    fn prover_rejects_header_lengths_that_do_not_fit_usize() {
        let mut bytes = vec![0u8; 56];
        bytes[..u64::SIZE]
            .copy_from_slice(&super::PROVER_FORMAT_V2_MAGIC.to_be_bytes());
        bytes[u64::SIZE..2 * u64::SIZE]
            .copy_from_slice(&(u32::MAX as u64 + 1).to_be_bytes());

        assert_deserialization_error_without_panic(&bytes);
    }

    #[test]
    fn prover_rejects_malformed_derived_cache_inputs() {
        let mut setup_rng = StdRng::seed_from_u64(49);
        let pp = PublicParameters::setup(1 << 10, &mut setup_rng)
            .expect("public parameters should build");
        let (prover, _) = Compiler::compile::<MinimalCircuit>(&pp, b"p1.4-4")
            .expect("circuit should compile");

        let rebuild = |prover_key, size, constraints| {
            Prover::new(
                prover.label.clone(),
                prover_key,
                (*prover.commit_key).clone(),
                prover.verifier_key,
                size,
                constraints,
                prover.public_input_indexes.clone(),
            )
        };
        let assert_invalid_data = |result| {
            assert!(matches!(
                result,
                Err(Error::BytesError(dusk_bytes::Error::InvalidData))
            ));
        };

        let mut short_evaluations = (*prover.prover_key).clone();
        short_evaluations.v_h_coset_8n.evals.pop();
        assert_invalid_data(rebuild(
            short_evaluations,
            prover.size,
            prover.constraints,
        ));

        let mut zero_evaluation = (*prover.prover_key).clone();
        zero_evaluation.v_h_coset_8n.evals[0] = BlsScalar::zero();
        assert_invalid_data(rebuild(
            zero_evaluation,
            prover.size,
            prover.constraints,
        ));

        assert_invalid_data(rebuild(
            (*prover.prover_key).clone(),
            prover.size,
            prover.size + 1,
        ));
    }

    #[test]
    fn prover_try_from_bytes_rejects_malformed_commit_key_without_panicking() {
        let mut rng = StdRng::seed_from_u64(42);
        let pp = PublicParameters::setup(1 << 10, &mut rng)
            .expect("public parameters should build");
        let (prover, _) = Compiler::compile::<MinimalCircuit>(&pp, b"p1.4-3")
            .expect("circuit should compile");

        let mut bytes = prover.to_bytes();
        bytes[24..32].copy_from_slice(&(0u64).to_be_bytes()); // commit-key length

        assert_deserialization_error_without_panic(&bytes);
    }

    #[test]
    fn prover_try_from_bytes_rejects_empty_inner_commit_key() {
        let mut rng = StdRng::seed_from_u64(44);
        let pp = PublicParameters::setup(1 << 10, &mut rng)
            .expect("public parameters should build");
        let (prover, _) = Compiler::compile::<MinimalCircuit>(&pp, b"p1.4-3")
            .expect("circuit should compile");
        let bytes = prover.to_bytes();

        let label_len = serialized_label_len(&bytes);
        let prover_key_len = u64::from_be_bytes(
            bytes[2 * u64::SIZE..3 * u64::SIZE]
                .try_into()
                .expect("header is complete"),
        ) as usize;
        let commit_key_len = u64::from_be_bytes(
            bytes[3 * u64::SIZE..4 * u64::SIZE]
                .try_into()
                .expect("header is complete"),
        ) as usize;
        let commit_key_offset = 7 * u64::SIZE + label_len + prover_key_len;
        let verifier_key_offset = commit_key_offset + commit_key_len;

        let mut malformed = bytes[..commit_key_offset].to_vec();
        malformed.extend_from_slice(&0u64.to_le_bytes());
        malformed.extend_from_slice(&bytes[verifier_key_offset..]);
        malformed[3 * u64::SIZE..4 * u64::SIZE]
            .copy_from_slice(&(u64::SIZE as u64).to_be_bytes());

        assert_deserialization_error_without_panic(&malformed);
    }

    #[test]
    fn prover_try_from_bytes_rejects_malformed_inner_key_without_panicking() {
        let mut rng = StdRng::seed_from_u64(43);
        let pp = PublicParameters::setup(1 << 10, &mut rng)
            .expect("public parameters should build");
        let (prover, _) = Compiler::compile::<MinimalCircuit>(&pp, b"p1.4-3")
            .expect("circuit should compile");
        let bytes = prover.to_bytes();

        let label_len = serialized_label_len(&bytes);
        let prover_key_offset = 7 * u64::SIZE + label_len;
        let evaluations_size_offset = prover_key_offset + u64::SIZE;
        let first_polynomial_len_offset = prover_key_offset + 2 * u64::SIZE;

        let mut zero_size = bytes.clone();
        zero_size[5 * u64::SIZE..6 * u64::SIZE]
            .copy_from_slice(&0u64.to_bytes());
        assert_deserialization_error_without_panic(&zero_size);

        let size = u64::from_slice(&bytes[5 * u64::SIZE..6 * u64::SIZE])
            .expect("serialized circuit size should decode");
        let mut mismatched_prover_key_size = bytes.clone();
        mismatched_prover_key_size[5 * u64::SIZE..6 * u64::SIZE]
            .copy_from_slice(&(size * 2).to_bytes());
        mismatched_prover_key_size[6 * u64::SIZE..7 * u64::SIZE]
            .copy_from_slice(&(size + 1).to_bytes());
        assert_deserialization_error_without_panic(&mismatched_prover_key_size);

        let mut oversized_evaluations = bytes.clone();
        oversized_evaluations
            [evaluations_size_offset..evaluations_size_offset + u64::SIZE]
            .copy_from_slice(&u64::MAX.to_bytes());
        assert_deserialization_error_without_panic(&oversized_evaluations);

        let mut undersized_evaluations = bytes.clone();
        undersized_evaluations
            [evaluations_size_offset..evaluations_size_offset + u64::SIZE]
            .copy_from_slice(&0u64.to_bytes());
        assert_deserialization_error_without_panic(&undersized_evaluations);

        let mut oversized_polynomial = bytes.clone();
        oversized_polynomial[first_polynomial_len_offset
            ..first_polynomial_len_offset + u64::SIZE]
            .copy_from_slice(&u64::MAX.to_bytes());
        assert_deserialization_error_without_panic(&oversized_polynomial);

        let polynomial_len = u64::from_slice(
            &bytes[first_polynomial_len_offset
                ..first_polynomial_len_offset + u64::SIZE],
        )
        .expect("serialized polynomial length should decode")
            as usize;
        let first_evaluations_offset = first_polynomial_len_offset
            + u64::SIZE
            + polynomial_len * BlsScalar::SIZE;
        let mut malformed_domain = bytes;
        malformed_domain[first_evaluations_offset + u64::SIZE
            ..first_evaluations_offset + u64::SIZE + u32::SIZE]
            .copy_from_slice(&0u32.to_bytes());
        assert_deserialization_error_without_panic(&malformed_domain);
    }

    #[test]
    fn prover_try_from_bytes_rejects_incorrect_nonzero_linear_evaluation() {
        let mut rng = StdRng::seed_from_u64(46);
        let pp = PublicParameters::setup(1 << 10, &mut rng)
            .expect("public parameters should build");
        let (prover, _) = Compiler::compile::<MinimalCircuit>(&pp, b"p1.4-3")
            .expect("circuit should compile");
        let mut bytes = prover.to_bytes();

        let label_len = serialized_label_len(&bytes);
        let prover_key_len = u64::from_be_bytes(
            bytes[2 * u64::SIZE..3 * u64::SIZE]
                .try_into()
                .expect("header is complete"),
        ) as usize;
        let prover_key_offset = 7 * u64::SIZE + label_len;
        let evaluations_size = u64::from_slice(
            &bytes[prover_key_offset + u64::SIZE
                ..prover_key_offset + 2 * u64::SIZE],
        )
        .expect("serialized evaluation size should decode")
            as usize;
        let first_linear_evaluation = prover_key_offset + prover_key_len
            - 2 * evaluations_size
            + EvaluationDomain::SIZE;
        let second_linear_evaluation =
            first_linear_evaluation + BlsScalar::SIZE;
        let replacement = bytes[second_linear_evaluation
            ..second_linear_evaluation + BlsScalar::SIZE]
            .to_vec();
        bytes[first_linear_evaluation
            ..first_linear_evaluation + BlsScalar::SIZE]
            .copy_from_slice(&replacement);

        assert_deserialization_error_without_panic(&bytes);
    }

    #[test]
    fn prover_try_from_bytes_rejects_zero_vanishing_evaluation() {
        let mut rng = StdRng::seed_from_u64(44);
        let pp = PublicParameters::setup(1 << 10, &mut rng)
            .expect("public parameters should build");
        let (prover, _) = Compiler::compile::<MinimalCircuit>(&pp, b"p1.4-3")
            .expect("circuit should compile");
        let mut bytes = prover.to_bytes();

        let label_len = serialized_label_len(&bytes);
        let prover_key_len = u64::from_be_bytes(
            bytes[2 * u64::SIZE..3 * u64::SIZE]
                .try_into()
                .expect("header is complete"),
        ) as usize;
        let prover_key_offset = 7 * u64::SIZE + label_len;
        let evaluations_size = u64::from_slice(
            &bytes[prover_key_offset + u64::SIZE
                ..prover_key_offset + 2 * u64::SIZE],
        )
        .expect("serialized evaluation size should decode")
            as usize;
        let first_vanishing_evaluation = prover_key_offset + prover_key_len
            - evaluations_size
            + EvaluationDomain::SIZE;
        bytes[first_vanishing_evaluation
            ..first_vanishing_evaluation + BlsScalar::SIZE]
            .fill(0);

        assert_deserialization_error_without_panic(&bytes);
    }

    #[test]
    fn prover_try_from_bytes_rejects_incorrect_nonzero_vanishing_evaluation() {
        let mut rng = StdRng::seed_from_u64(45);
        let pp = PublicParameters::setup(1 << 10, &mut rng)
            .expect("public parameters should build");
        let (prover, _) = Compiler::compile::<MinimalCircuit>(&pp, b"p1.4-3")
            .expect("circuit should compile");
        let mut bytes = prover.to_bytes();

        let label_len = serialized_label_len(&bytes);
        let prover_key_len = u64::from_be_bytes(
            bytes[2 * u64::SIZE..3 * u64::SIZE]
                .try_into()
                .expect("header is complete"),
        ) as usize;
        let prover_key_offset = 7 * u64::SIZE + label_len;
        let evaluations_size = u64::from_slice(
            &bytes[prover_key_offset + u64::SIZE
                ..prover_key_offset + 2 * u64::SIZE],
        )
        .expect("serialized evaluation size should decode")
            as usize;
        let first_vanishing_evaluation = prover_key_offset + prover_key_len
            - evaluations_size
            + EvaluationDomain::SIZE;
        let second_vanishing_evaluation =
            first_vanishing_evaluation + BlsScalar::SIZE;
        let replacement = bytes[second_vanishing_evaluation
            ..second_vanishing_evaluation + BlsScalar::SIZE]
            .to_vec();
        bytes[first_vanishing_evaluation
            ..first_vanishing_evaluation + BlsScalar::SIZE]
            .copy_from_slice(&replacement);

        assert_deserialization_error_without_panic(&bytes);
    }

    #[test]
    fn deterministic_v3_proof_matches_blinding_digest() {
        let mut setup_rng = StdRng::seed_from_u64(0x9235_e700);
        let pp = PublicParameters::setup(1 << 10, &mut setup_rng)
            .expect("public parameters should build");
        let (prover, verifier) =
            Compiler::compile::<MinimalCircuit>(&pp, b"proof-compatibility")
                .expect("circuit should compile");
        let mut proving_rng = StdRng::seed_from_u64(0x9235_e701);
        let (proof, inputs) = prover
            .prove_with_version(
                &mut proving_rng,
                &MinimalCircuit,
                crate::compiler::PlonkVersion::V3,
            )
            .expect("V3 proof should build");

        // Pins proof bytes after the shifted-wire blinding fix, including
        // transcript challenges and the additional proving RNG draws.
        verifier.verify(&proof, &inputs).unwrap();
        let expected = [
            0x4f, 0xaf, 0xf9, 0xf9, 0x78, 0xfe, 0x95, 0x28, 0xab, 0xb9, 0x42,
            0xd0, 0x8d, 0x07, 0x02, 0x69, 0x6b, 0xb4, 0xa3, 0x9f, 0xfa, 0x86,
            0xa9, 0x53, 0x1f, 0xbd, 0x56, 0xcd, 0x17, 0x29, 0x7f, 0x4f, 0xaf,
            0x83, 0xce, 0xf5, 0x26, 0xe8, 0xc6, 0xfb, 0x45, 0x4f, 0x39, 0x2f,
            0x9f, 0x8a, 0xda, 0x53, 0x09, 0x62, 0x47, 0xbd, 0x36, 0x35, 0xb5,
            0x19, 0x75, 0xf0, 0xf4, 0xfc, 0x04, 0xcc, 0x83, 0x82,
        ];
        let digest = blake2b_simd::blake2b(&proof.to_bytes());

        assert_eq!(digest.as_array(), &expected);
    }

    #[test]
    fn prover_roundtrip_reconstructs_sigma_evaluations() {
        let mut rng = StdRng::seed_from_u64(47);
        let pp = PublicParameters::setup(1 << 10, &mut rng)
            .expect("public parameters should build");
        let (prover, verifier) =
            Compiler::compile::<MinimalCircuit>(&pp, b"sigma-cache")
                .expect("circuit should compile");
        let bytes = prover.to_bytes();

        let decoded = Prover::try_from_bytes(&bytes)
            .expect("serialized prover should decode");
        assert_eq!(decoded.sigma_evaluations, prover.sigma_evaluations);
        assert_eq!(decoded.to_bytes(), bytes);

        let (proof, public_inputs) = decoded
            .prove(&mut rng, &MinimalCircuit)
            .expect("decoded prover should prove");
        verifier
            .verify(&proof, &public_inputs)
            .expect("proof from decoded prover should verify");
    }

    #[test]
    fn prover_roundtrip_accepts_uneven_polynomial_lengths() {
        let mut rng = StdRng::seed_from_u64(50);
        let pp = PublicParameters::setup(1 << 10, &mut rng)
            .expect("public parameters should build");
        let (mut prover, _) =
            Compiler::compile::<MinimalCircuit>(&pp, b"p1.4-5")
                .expect("circuit should compile");

        // Shorten q_m with coset evaluations that still match it.
        let mut key = (*prover.prover_key).clone();
        let q_m = &mut key.arithmetic.q_m;
        assert!(q_m.0.len() > 1);
        let domain = q_m.1.domain();
        let shorter = Polynomial::from_coefficients_vec(q_m.0[1..].to_vec());
        let evaluations = domain.coset_fft(&shorter);
        *q_m = (
            shorter,
            Evaluations::from_vec_and_domain(evaluations, domain),
        );
        prover.prover_key = Shared::new(key);
        let bytes = prover.to_bytes();

        let decoded = Prover::try_from_bytes(&bytes)
            .expect("prover with uneven polynomial lengths should decode");
        assert_eq!(decoded.to_bytes(), bytes);

        // Evaluations that no longer match their polynomial are rejected,
        // for every selector and sigma the encoding stores.
        for i in 0..prover_key_pairs!(prover.prover_key, &).len() {
            let mut prover = prover.clone();
            let mut key = (*prover.prover_key).clone();
            prover_key_pairs!(key, &mut)[i].1.evals[0] += BlsScalar::one();
            prover.prover_key = Shared::new(key);
            assert!(matches!(
                Prover::try_from_bytes(prover.to_bytes()),
                Err(Error::BytesError(dusk_bytes::Error::InvalidData))
            ));
        }
    }

    #[test]
    fn prover_try_from_bytes_rejects_overflow_lengths_without_panicking() {
        let mut bytes = Vec::with_capacity(56);
        bytes.extend_from_slice(&super::PROVER_FORMAT_V2_MAGIC.to_be_bytes());
        bytes.extend_from_slice(&0u64.to_be_bytes()); // label_len
        bytes.extend_from_slice(&u64::MAX.to_be_bytes()); // prover_key_len
        bytes.extend_from_slice(&u64::MAX.to_be_bytes()); // commit_key_len
        bytes.extend_from_slice(&u64::MAX.to_be_bytes()); // verifier_key_len
        bytes.extend_from_slice(&0u64.to_be_bytes()); // size
        bytes.extend_from_slice(&0u64.to_be_bytes()); // constraints

        let result =
            std::panic::catch_unwind(|| Prover::try_from_bytes(&bytes));
        assert!(result.is_ok(), "deserializer should never panic");
        assert!(matches!(
            result.expect("checked above"),
            Err(Error::BytesError(dusk_bytes::Error::InvalidData))
        ));
    }

    #[test]
    fn prover_try_from_bytes_rejects_truncated_segments_without_panicking() {
        let mut rng = StdRng::seed_from_u64(57);
        let pp = PublicParameters::setup(1 << 5, &mut rng)
            .expect("public parameters should build");
        let (prover, _) =
            Compiler::compile::<MinimalCircuit>(&pp, b"truncated-segments")
                .expect("circuit should compile");
        let bytes = prover.to_bytes();

        // The label and the three keys follow the 56-byte header, so a cut
        // inside them leaves fewer bytes than the header declares.
        let segments: usize = (1..5)
            .map(|i| {
                let word = &bytes[i * u64::SIZE..(i + 1) * u64::SIZE];
                u64::from_be_bytes(word.try_into().expect("header word"))
                    as usize
            })
            .sum();
        for len in [56, 56 + segments / 2, 56 + segments - 1] {
            let result = std::panic::catch_unwind(|| {
                Prover::try_from_bytes(&bytes[..len])
            });
            assert!(result.is_ok(), "deserializer should never panic");
            assert!(matches!(
                result.expect("checked above"),
                Err(Error::NotEnoughBytes)
            ));
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn deterministic_proof_is_bit_identical_across_thread_counts_and_pi_modes()
    {
        use dusk_jubjub::{JubJubExtended, JubJubScalar};

        use crate::composer::TorsionFreeWitnessPoint;

        struct MixedCircuit {
            public_value: Option<BlsScalar>,
            bad_witness: bool,
        }

        impl Circuit for MixedCircuit {
            fn circuit(&self, composer: &mut Composer) -> Result<(), Error> {
                let a_val = if self.bad_witness {
                    BlsScalar::from(3u64)
                } else {
                    BlsScalar::from(2u64)
                };
                let a = composer.append_witness(a_val);
                let b = composer.append_witness(BlsScalar::from(3u64));
                let y = composer.append_witness(JubJubScalar::from(7u64));
                let z = composer.append_point(
                    JubJubExtended::from(dusk_jubjub::GENERATOR_EXTENDED)
                        * JubJubScalar::from(7u64),
                )?;
                let tf_z = TorsionFreeWitnessPoint::new_unchecked(z);

                if let Some(pi) = self.public_value {
                    composer.append_public(pi);
                }

                for _ in 0..4 {
                    let prod =
                        composer.gate_mul(Constraint::new().mult(1).a(a).b(b));
                    composer.assert_equal_constant(
                        prod,
                        BlsScalar::from(6u64),
                        None,
                    );
                    composer.component_range_bits::<32>(a);
                    composer.append_logic_and::<16>(a, b);
                    composer.append_logic_xor::<16>(a, b);
                    composer.component_add_point(tf_z, tf_z);
                    composer.component_mul_generator(
                        y,
                        dusk_jubjub::GENERATOR_EXTENDED,
                    )?;
                }
                Ok(())
            }
        }

        let mut setup_rng = StdRng::seed_from_u64(0xCAFE_BABE);
        let pp = PublicParameters::setup(1 << 12, &mut setup_rng).unwrap();

        for public_value in [
            None,
            Some(BlsScalar::zero()),
            Some(BlsScalar::from(12345u64)),
        ] {
            let circuit = MixedCircuit {
                public_value,
                bad_witness: false,
            };
            let (prover, verifier) =
                Compiler::compile_with_circuit(&pp, b"det-threads", &circuit)
                    .unwrap();
            // Ensure that every parallel step has several tasks.
            assert!(prover.size >= (1 << 11));

            let ref_pool = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap();
            let (ref_proof, ref_pi) = ref_pool.install(|| {
                let mut rng = StdRng::seed_from_u64(0xDEAD_BEEF);
                prover.prove(&mut rng, &circuit).unwrap()
            });
            verifier.verify(&ref_proof, &ref_pi).unwrap();
            let ref_bytes = ref_proof.to_bytes();

            for threads in [3, 4, 8, 9] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let (proof, pi) = pool.install(|| {
                    let mut rng = StdRng::seed_from_u64(0xDEAD_BEEF);
                    prover.prove(&mut rng, &circuit).unwrap()
                });
                assert_eq!(
                    proof.to_bytes(),
                    ref_bytes,
                    "proof bytes differed for pi={public_value:?} with {threads} threads"
                );
                assert_eq!(pi, ref_pi);
                verifier.verify(&proof, &pi).unwrap();
            }

            let bad_circuit = MixedCircuit {
                public_value,
                bad_witness: true,
            };
            let mut bad_rng = StdRng::seed_from_u64(0xBAD0_C0DE);
            assert_eq!(
                prover.prove(&mut bad_rng, &bad_circuit),
                Err(Error::CircuitUnsatisfied)
            );
        }
    }
}
