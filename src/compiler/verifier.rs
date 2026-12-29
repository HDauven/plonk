// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

use alloc::vec::Vec;

use dusk_bls12_381::{BlsScalar, G1Affine};
use dusk_bytes::{DeserializableSlice, Serializable};
use merlin::Transcript;

use super::PlonkVersion;
use crate::commitment_scheme::OpeningKey;
use crate::error::Error;
use crate::fft::EvaluationDomain;
#[cfg(feature = "gpu-cuda")]
use crate::proof_system::linearization_poly::ProofEvaluations;
use crate::proof_system::proof::alloc::PreparedVerification;
#[cfg(feature = "gpu-cuda")]
use crate::proof_system::proof::alloc::{
    EncodedCommitments, prepare_verification,
};
#[cfg(not(feature = "blst-backend"))]
use crate::proof_system::verifier_msm::msm_public_variable_base;
use crate::proof_system::verifier_msm::{
    DYNAMIC_POINT_COUNT, STATIC_POINT_COUNT, StaticVerifierTables,
};
use crate::proof_system::{Proof, VerifierKey};
use crate::transcript::TranscriptProtocol;
/// Verify proofs of a given circuit
pub struct Verifier {
    label: Vec<u8>,
    verifier_key: VerifierKey,
    opening_key: OpeningKey,
    public_input_indexes: Vec<usize>,
    public_input_roots: Vec<BlsScalar>,
    domain: EvaluationDomain,
    transcript: Transcript,
    transcript_v3: Transcript,
    static_points: [G1Affine; STATIC_POINT_COUNT],
    static_tables: StaticVerifierTables,
    size: usize,
    constraints: usize,
}

impl Verifier {
    pub(crate) fn new(
        label: Vec<u8>,
        verifier_key: VerifierKey,
        opening_key: OpeningKey,
        public_input_indexes: Vec<usize>,
        size: usize,
        constraints: usize,
    ) -> Result<Self, Error> {
        let domain = EvaluationDomain::new(verifier_key.n)?;

        if constraints.checked_next_power_of_two() != Some(size)
            || verifier_key.n != constraints
            || public_input_indexes
                .iter()
                .any(|index| *index >= constraints)
            || public_input_indexes
                .windows(2)
                .any(|indexes| indexes[0] >= indexes[1])
        {
            return Err(dusk_bytes::Error::InvalidData.into());
        }
        let public_input_roots = public_input_indexes
            .iter()
            .map(|index| domain.group_gen_inv.pow(&[*index as u64, 0, 0, 0]))
            .collect();
        let transcript =
            Transcript::base(label.as_slice(), &verifier_key, constraints);
        let transcript_v3 =
            Transcript::base_v3(label.as_slice(), &verifier_key, constraints);
        let static_points = verifier_key.static_points(opening_key.g);
        let static_tables = StaticVerifierTables::new(&static_points);

        Ok(Self {
            label,
            verifier_key,
            opening_key,
            public_input_indexes,
            public_input_roots,
            domain,
            transcript,
            transcript_v3,
            static_points,
            static_tables,
            size,
            constraints,
        })
    }

    fn prepare_serialize(
        &self,
    ) -> (usize, [u8; VerifierKey::SIZE], [u8; OpeningKey::SIZE]) {
        let verifier_key = self.verifier_key.to_bytes();
        let opening_key = self.opening_key.to_bytes();

        let label_len = self.label.len();
        let verifier_key_len = verifier_key.len();
        let opening_key_len = opening_key.len();
        let public_input_indexes_len = self.public_input_indexes.len() * 8;

        let size = 48
            + label_len
            + verifier_key_len
            + opening_key_len
            + public_input_indexes_len;

        (size, verifier_key, opening_key)
    }

    /// Serialized size in bytes
    pub fn serialized_size(&self) -> usize {
        self.prepare_serialize().0
    }

    /// Serialize the verifier into bytes
    pub fn to_bytes(&self) -> Vec<u8> {
        let (size, verifier_key, opening_key) = self.prepare_serialize();
        let mut bytes = Vec::with_capacity(size);

        let label_len = self.label.len() as u64;
        let verifier_key_len = verifier_key.len() as u64;
        let opening_key_len = opening_key.len() as u64;
        let public_input_indexes_len = self.public_input_indexes.len() as u64;
        let size = self.size as u64;
        let constraints = self.constraints as u64;

        bytes.extend(label_len.to_be_bytes());
        bytes.extend(verifier_key_len.to_be_bytes());
        bytes.extend(opening_key_len.to_be_bytes());
        bytes.extend(public_input_indexes_len.to_be_bytes());
        bytes.extend(size.to_be_bytes());
        bytes.extend(constraints.to_be_bytes());

        bytes.extend(self.label.as_slice());
        bytes.extend(verifier_key);
        bytes.extend(opening_key);

        self.public_input_indexes
            .iter()
            .map(|i| *i as u64)
            .map(u64::to_be_bytes)
            .for_each(|i| bytes.extend(i));

        bytes
    }

    /// Attempt to deserialize the verifier from bytes generated via
    /// [`Self::to_bytes`].
    ///
    /// Serialized values and byte-length arithmetic that overflow `usize`
    /// return [`Error::BytesError`] containing
    /// [`dusk_bytes::Error::InvalidData`]. Short reads retain
    /// [`Error::NotEnoughBytes`] or nested [`dusk_bytes::Error::BadLength`].
    pub fn try_from_bytes<B>(bytes: B) -> Result<Self, Error>
    where
        B: AsRef<[u8]>,
    {
        let mut bytes = bytes.as_ref();

        if bytes.len() < 48 {
            return Err(Error::NotEnoughBytes);
        }

        let label_len = <[u8; 8]>::try_from(&bytes[..8]).expect("checked len");
        let label_len = usize::try_from(u64::from_be_bytes(label_len))
            .map_err(|_| dusk_bytes::Error::InvalidData)?;
        bytes = &bytes[8..];

        let verifier_key_len =
            <[u8; 8]>::try_from(&bytes[..8]).expect("checked len");
        let verifier_key_len =
            usize::try_from(u64::from_be_bytes(verifier_key_len))
                .map_err(|_| dusk_bytes::Error::InvalidData)?;
        bytes = &bytes[8..];

        let opening_key_len =
            <[u8; 8]>::try_from(&bytes[..8]).expect("checked len");
        let opening_key_len =
            usize::try_from(u64::from_be_bytes(opening_key_len))
                .map_err(|_| dusk_bytes::Error::InvalidData)?;
        bytes = &bytes[8..];

        let public_input_indexes_len =
            <[u8; 8]>::try_from(&bytes[..8]).expect("checked len");
        let public_input_indexes_len =
            usize::try_from(u64::from_be_bytes(public_input_indexes_len))
                .map_err(|_| dusk_bytes::Error::InvalidData)?;
        bytes = &bytes[8..];
        let public_input_indexes_bytes_len = public_input_indexes_len
            .checked_mul(8)
            .ok_or(dusk_bytes::Error::InvalidData)?;

        let size = <[u8; 8]>::try_from(&bytes[..8]).expect("checked len");
        let size = usize::try_from(u64::from_be_bytes(size))
            .map_err(|_| dusk_bytes::Error::InvalidData)?;
        bytes = &bytes[8..];

        let constraints =
            <[u8; 8]>::try_from(&bytes[..8]).expect("checked len");
        let constraints = usize::try_from(u64::from_be_bytes(constraints))
            .map_err(|_| dusk_bytes::Error::InvalidData)?;
        bytes = &bytes[8..];

        if public_input_indexes_len > constraints {
            return Err(dusk_bytes::Error::InvalidData.into());
        }

        let required_len = label_len
            .checked_add(verifier_key_len)
            .and_then(|len| len.checked_add(opening_key_len))
            .and_then(|len| len.checked_add(public_input_indexes_bytes_len))
            .ok_or(dusk_bytes::Error::InvalidData)?;

        if bytes.len() < required_len {
            return Err(Error::NotEnoughBytes);
        }
        if bytes.len() > required_len {
            return Err(dusk_bytes::Error::InvalidData.into());
        }

        // Both keys have fixed-size encodings: a longer segment would decode
        // from its prefix.
        if verifier_key_len > VerifierKey::SIZE
            || opening_key_len > OpeningKey::SIZE
        {
            return Err(dusk_bytes::Error::InvalidData.into());
        }

        let label = &bytes[..label_len];
        bytes = &bytes[label_len..];

        let verifier_key = &bytes[..verifier_key_len];
        bytes = &bytes[verifier_key_len..];

        let opening_key = &bytes[..opening_key_len];
        bytes = &bytes[opening_key_len..];

        let public_input_indexes = &bytes[..public_input_indexes_bytes_len];

        let label = label.to_vec();
        let verifier_key = VerifierKey::from_slice(verifier_key)?;
        let opening_key = OpeningKey::from_slice(opening_key)?;
        let public_input_indexes = public_input_indexes
            .as_chunks::<{ u64::SIZE }>()
            .0
            .iter()
            .map(|bytes| {
                let index = u64::from_be_bytes(*bytes);
                usize::try_from(index)
                    .map_err(|_| dusk_bytes::Error::InvalidData)
            })
            .collect::<Result<Vec<_>, _>>()?;

        Self::new(
            label,
            verifier_key,
            opening_key,
            public_input_indexes,
            size,
            constraints,
        )
    }

    /// Verify a generated proof using the current (latest) verification
    /// behavior.
    pub fn verify(
        &self,
        proof: &Proof,
        public_inputs: &[BlsScalar],
    ) -> Result<(), Error> {
        self.verify_with_version(proof, public_inputs, PlonkVersion::current())
    }

    /// Verify a generated proof using an explicitly selected version.
    pub fn verify_with_version(
        &self,
        proof: &Proof,
        public_inputs: &[BlsScalar],
        version: PlonkVersion,
    ) -> Result<(), Error> {
        if public_inputs.len() != self.public_input_indexes.len() {
            return Err(Error::InconsistentPublicInputsLen {
                expected: self.public_input_indexes.len(),
                provided: public_inputs.len(),
            });
        }

        let mut transcript = self.transcript_for_version(version);

        public_inputs
            .iter()
            .for_each(|pi| transcript.append_scalar(b"pi", pi));

        match version {
            PlonkVersion::V1 => proof.verify_legacy(
                &self.verifier_key,
                &mut transcript,
                &self.opening_key,
                &self.domain,
                &self.public_input_roots,
                public_inputs,
                &self.static_points,
                &self.static_tables,
            ),
            PlonkVersion::V2 | PlonkVersion::V3 => proof.verify(
                &self.verifier_key,
                &mut transcript,
                &self.opening_key,
                &self.domain,
                &self.public_input_roots,
                public_inputs,
                &self.static_points,
                &self.static_tables,
            ),
        }
    }

    /// Verify a batch of proofs for this circuit using the current (latest)
    /// verification behavior.
    ///
    /// Shares a single BLS12-381 pairing check and merges the 16 static
    /// verifier commitments across the batch. Returns `Ok(())` when `items` is
    /// empty or every proof is valid.
    pub fn verify_batch<P>(&self, items: &[(&Proof, P)]) -> Result<(), Error>
    where
        P: AsRef<[BlsScalar]> + Sync,
    {
        self.verify_batch_with_version(items, PlonkVersion::current())
    }

    /// Verify a batch of proofs for this circuit using an explicitly selected
    /// version.
    ///
    /// Shares a single BLS12-381 pairing check and merges the 16 static
    /// verifier commitments across the batch. Returns `Ok(())` when `items` is
    /// empty or every proof is valid.
    pub fn verify_batch_with_version<P>(
        &self,
        items: &[(&Proof, P)],
        version: PlonkVersion,
    ) -> Result<(), Error>
    where
        P: AsRef<[BlsScalar]> + Sync,
    {
        if items.is_empty() {
            return Ok(());
        }
        if items.len() == 1 {
            return self.verify_with_version(
                items[0].0,
                items[0].1.as_ref(),
                version,
            );
        }

        self.check_public_input_lens(items)?;

        let proofs: Vec<_> = items.iter().map(|(proof, _)| *proof).collect();
        let (prepared, points) = join(
            || {
                prepare_all(items, |(proof, public_inputs)| {
                    self.prepare_one(proof, public_inputs.as_ref(), version)
                })
            },
            || batch_points(&proofs),
        );
        let scalars = self.combine_batch(&prepared?, version);

        #[cfg(feature = "blst-backend")]
        {
            let is_valid = crate::blst_backend::verify_blst(
                &points,
                &scalars.left,
                &scalars.right,
                Some((&self.static_tables.blst, &scalars.static_scalars)),
                &self.opening_key.blst_lines_x_h,
                &self.opening_key.blst_lines_h,
            );
            is_valid.then_some(()).ok_or(Error::ProofVerificationError)
        }
        #[cfg(not(feature = "blst-backend"))]
        {
            let BatchScalars {
                static_scalars,
                left,
                mut right,
            } = scalars;
            let mut points = points;
            points.extend_from_slice(&self.static_points);
            right.extend_from_slice(&static_scalars);

            let left = -msm_public_variable_base(&points[..left.len()], &left);
            let right = msm_public_variable_base(&points, &right);
            Proof::verify_pairing(&self.opening_key, left, right)
        }
    }

    /// Verify a batch of encoded proofs for this circuit using the current
    /// (latest) verification behavior.
    ///
    /// See [`Self::verify_batch_from_bytes_with_version`].
    pub fn verify_batch_from_bytes<P>(
        &self,
        items: &[(&[u8; Proof::SIZE], P)],
    ) -> Result<(), Error>
    where
        P: AsRef<[BlsScalar]> + Sync,
    {
        self.verify_batch_from_bytes_with_version(
            items,
            PlonkVersion::current(),
        )
    }

    /// Verify a batch of encoded proofs for this circuit using an explicitly
    /// selected version.
    ///
    /// Has the result of [`Proof::from_bytes_batch`] followed by
    /// [`Self::verify_batch_with_version`], and with the `gpu-cuda` feature and
    /// a usable GPU decodes and verifies large batches directly in device
    /// memory.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InconsistentPublicInputsLen`] for a wrong number of
    /// public inputs, or else [`Error::BytesError`] if a proof is malformed, or
    /// else [`Error::ProofVerificationError`] if a proof is invalid.
    pub fn verify_batch_from_bytes_with_version<P>(
        &self,
        items: &[(&[u8; Proof::SIZE], P)],
        version: PlonkVersion,
    ) -> Result<(), Error>
    where
        P: AsRef<[BlsScalar]> + Sync,
    {
        self.check_public_input_lens(items)?;

        #[cfg(feature = "gpu-cuda")]
        if items.len() >= crate::gpu_cuda::GPU_DECODE_MIN_PROOFS
            && let Some(result) = self.verify_encoded_on_gpu(items, version)
        {
            return result;
        }

        let encoded: Vec<_> = items.iter().map(|(proof, _)| **proof).collect();
        let proofs = Proof::from_bytes_batch(&encoded)?;
        let items: Vec<_> = proofs
            .iter()
            .zip(items)
            .map(|(proof, (_, public_inputs))| (proof, public_inputs.as_ref()))
            .collect();
        self.verify_batch_with_version(&items, version)
    }

    /// Verifies encoded proofs without moving their points off the GPU, or
    /// returns `None` to leave them to the CPU.
    #[cfg(feature = "gpu-cuda")]
    fn verify_encoded_on_gpu<P>(
        &self,
        items: &[(&[u8; Proof::SIZE], P)],
        version: PlonkVersion,
    ) -> Option<Result<(), Error>>
    where
        P: AsRef<[BlsScalar]> + Sync,
    {
        use rayon::prelude::*;

        crate::blst_backend::verify_encoded_batch_on_gpu(
            items.len() * DYNAMIC_POINT_COUNT,
            |encoded| {
                arrange_batch(encoded, |i| *Proof::split_encoding(items[i].0).0)
            },
            // The transcripts only need the encoding, so the CPU replays them
            // while the GPU decodes the points.
            || {
                let evaluations = |proof| {
                    ProofEvaluations::from_slice(Proof::split_encoding(proof).1)
                };
                let prepared = items
                    .par_iter()
                    .map(|(proof, public_inputs)| {
                        self.prepare_encoded(
                            Proof::split_encoding(proof).0,
                            &evaluations(proof)?,
                            public_inputs.as_ref(),
                            version,
                        )
                    })
                    .collect::<Result<Vec<_>, Error>>()
                    // A malformed proof takes precedence over an invalid one.
                    .map_err(|error| {
                        let mut proofs = items.iter().map(|(proof, _)| *proof);
                        proofs
                            .find_map(|proof| evaluations(proof).err())
                            .map_or(error, Error::from)
                    })?;
                Ok(self.combine_batch(&prepared, version))
            },
            &self.static_tables.blst,
            &self.opening_key.blst_lines_x_h,
            &self.opening_key.blst_lines_h,
        )
    }

    #[cfg(feature = "gpu-cuda")]
    fn prepare_encoded(
        &self,
        commitments: &EncodedCommitments,
        evaluations: &ProofEvaluations,
        public_inputs: &[BlsScalar],
        version: PlonkVersion,
    ) -> Result<PreparedVerification, Error> {
        let mut transcript = self.transcript_for_version(version);
        for pi in public_inputs {
            transcript.append_scalar(b"pi", pi);
        }
        let bind_selectors = !matches!(version, PlonkVersion::V1);
        prepare_verification(
            commitments,
            evaluations,
            &mut transcript,
            &self.domain,
            &self.public_input_roots,
            public_inputs,
            bind_selectors,
        )
    }

    fn check_public_input_lens<T, P>(
        &self,
        items: &[(T, P)],
    ) -> Result<(), Error>
    where
        P: AsRef<[BlsScalar]>,
    {
        let expected = self.public_input_indexes.len();
        match items
            .iter()
            .map(|(_, public_inputs)| public_inputs.as_ref().len())
            .find(|provided| *provided != expected)
        {
            Some(provided) => {
                Err(Error::InconsistentPublicInputsLen { expected, provided })
            }
            None => Ok(()),
        }
    }

    /// Weighs the proofs of a batch with randomizers from its transcript.
    fn combine_batch(
        &self,
        prepared: &[PreparedVerification],
        version: PlonkVersion,
    ) -> BatchScalars {
        let mut transcript = Transcript::new(b"dusk-plonk-verify-batch-v1");
        self.opening_key.append_to_transcript(&mut transcript);
        transcript.append_u64(b"version", version_tag(version));
        self.append_context_to_batch_transcript(&mut transcript);
        transcript.append_u64(b"batch-len", prepared.len() as u64);
        let rhos = sample_batch_randomizers(&mut transcript, prepared);

        BatchScalars::new(prepared, &rhos)
    }

    fn prepare_one(
        &self,
        proof: &Proof,
        public_inputs: &[BlsScalar],
        version: PlonkVersion,
    ) -> Result<PreparedVerification, Error> {
        let mut transcript = self.transcript_for_version(version);
        for pi in public_inputs {
            transcript.append_scalar(b"pi", pi);
        }
        let bind_selectors = !matches!(version, PlonkVersion::V1);
        proof.prepare_verification(
            &mut transcript,
            &self.domain,
            &self.public_input_roots,
            public_inputs,
            bind_selectors,
        )
    }

    fn append_context_to_batch_transcript(&self, transcript: &mut Transcript) {
        transcript.append_message(b"label", &self.label);
        transcript.append_u64(b"constraints", self.constraints as u64);
        transcript
            .append_u64(b"pi-idx-len", self.public_input_indexes.len() as u64);
        for &idx in &self.public_input_indexes {
            transcript.append_u64(b"pi-idx", idx as u64);
        }
        self.verifier_key.seed_transcript(transcript);
    }

    fn transcript_for_version(&self, version: PlonkVersion) -> Transcript {
        match version {
            PlonkVersion::V1 | PlonkVersion::V2 => self.transcript.clone(),
            PlonkVersion::V3 => self.transcript_v3.clone(),
        }
    }
}

const fn version_tag(version: PlonkVersion) -> u64 {
    match version {
        PlonkVersion::V1 => 1,
        PlonkVersion::V2 => 2,
        PlonkVersion::V3 => 3,
    }
}

/// Derives the weight of each proof in the combined check of a batch: the
/// powers of a challenge, starting with 1.
///
/// `transcript` has to bind the opening key and the circuit and version of
/// every proof. The proofs themselves are bound through `u_challenge`, the
/// last challenge of their own transcripts: it depends on the public inputs
/// and on every commitment and evaluation. The transcripts are replayed in
/// parallel, so only one scalar per proof is absorbed serially.
///
/// The combined check evaluates a polynomial at the challenge, whose
/// coefficients are the defects of the proofs. If one of the `n` proofs is
/// invalid, this polynomial is not zero and has fewer than `n` roots, so the
/// check passes with a probability below `n / 2^254`.
fn sample_batch_randomizers(
    transcript: &mut Transcript,
    prepared: &[PreparedVerification],
) -> Vec<BlsScalar> {
    for proof in prepared {
        transcript.append_scalar(b"u_challenge", &proof.u_challenge);
    }

    // The first proof would be the only one that counts with a zero.
    let mut rho = transcript.challenge_scalar(b"batch-rho");
    while rho == BlsScalar::zero() {
        rho = transcript.challenge_scalar(b"batch-rho");
    }
    core::iter::successors(Some(BlsScalar::one()), |power| Some(power * rho))
        .take(prepared.len())
        .collect()
}

/// Prepares every proof of a batch, in parallel with `std`.
fn prepare_all<T: Sync>(
    items: &[T],
    prepare: impl Fn(&T) -> Result<PreparedVerification, Error> + Sync,
) -> Result<Vec<PreparedVerification>, Error> {
    #[cfg(feature = "std")]
    {
        use rayon::prelude::*;

        items.par_iter().with_min_len(2).map(&prepare).collect()
    }
    #[cfg(not(feature = "std"))]
    items.iter().map(prepare).collect()
}

/// Runs both closures, in parallel with `std`.
///
/// This wakes the threads once for the parallel work of both.
fn join<A: Send, B: Send>(
    a: impl FnOnce() -> A + Send,
    b: impl FnOnce() -> B + Send,
) -> (A, B) {
    #[cfg(feature = "std")]
    {
        rayon::join(a, b)
    }
    #[cfg(not(feature = "std"))]
    (a(), b())
}

/// Last commitments of a proof, which are the points of the left sum of a
/// check.
const OPENING_COUNT: usize = 2;

/// Fills `batch` with values for the commitments of all proofs: first those of
/// the openings of each proof, then those of its other commitments.
fn arrange_batch<T: Copy + Send>(
    batch: &mut [T],
    of_proof: impl Fn(usize) -> [T; DYNAMIC_POINT_COUNT] + Sync,
) {
    const OTHER_COUNT: usize = DYNAMIC_POINT_COUNT - OPENING_COUNT;

    let len = batch.len() / DYNAMIC_POINT_COUNT;
    let (openings, others) = batch.split_at_mut(OPENING_COUNT * len);
    let fill = |(i, (openings, others)): (usize, (&mut [T], &mut [T]))| {
        let values = of_proof(i);
        others.copy_from_slice(&values[..OTHER_COUNT]);
        openings.copy_from_slice(&values[OTHER_COUNT..]);
    };
    #[cfg(feature = "std")]
    {
        use rayon::prelude::*;

        openings
            .par_chunks_exact_mut(OPENING_COUNT)
            .zip(others.par_chunks_exact_mut(OTHER_COUNT))
            .enumerate()
            .with_min_len(32)
            .for_each(fill);
    }
    #[cfg(not(feature = "std"))]
    for i in 0..len {
        fill((
            i,
            (
                &mut openings[OPENING_COUNT * i..][..OPENING_COUNT],
                &mut others[OTHER_COUNT * i..][..OTHER_COUNT],
            ),
        ));
    }
}

/// The commitments of all proofs, in the order of [`arrange_batch`].
fn batch_points(proofs: &[&Proof]) -> Vec<G1Affine> {
    let mut points =
        vec![G1Affine::identity(); DYNAMIC_POINT_COUNT * proofs.len()];
    arrange_batch(&mut points, |i| proofs[i].commitments());
    points
}

/// Scalars of the points in the combined check of a batch.
pub(crate) struct BatchScalars {
    /// Of the static points of the circuit in the right sum.
    pub(crate) static_scalars: [BlsScalar; STATIC_POINT_COUNT],
    /// Of the first points of the batch in the left sum.
    pub(crate) left: Vec<BlsScalar>,
    /// Of all points of the batch in the right sum.
    pub(crate) right: Vec<BlsScalar>,
}

impl BatchScalars {
    /// Adds up the checks of all proofs, weighted with `rhos`.
    fn new(prepared: &[PreparedVerification], rhos: &[BlsScalar]) -> Self {
        const ZEROS: [BlsScalar; STATIC_POINT_COUNT] =
            [BlsScalar::zero(); STATIC_POINT_COUNT];

        let weigh = |(proof, rho): (&PreparedVerification, &BlsScalar)| {
            proof.static_scalars.map(|scalar| rho * scalar)
        };
        let add = |a: [BlsScalar; STATIC_POINT_COUNT],
                   b: [BlsScalar; STATIC_POINT_COUNT]| {
            core::array::from_fn(|i| a[i] + b[i])
        };
        let static_sum = || {
            #[cfg(feature = "std")]
            {
                use rayon::prelude::*;

                prepared
                    .par_iter()
                    .zip(rhos)
                    .with_min_len(32)
                    .map(weigh)
                    .reduce(|| ZEROS, add)
            }
            #[cfg(not(feature = "std"))]
            prepared.iter().zip(rhos).map(weigh).fold(ZEROS, add)
        };
        let (static_scalars, [left, right]) =
            join(static_sum, || weigh_points(prepared, rhos));

        Self {
            static_scalars,
            left,
            right,
        }
    }
}

/// Returns the scalars of the points of a batch in the left and right sums of
/// its check, in the order of [`arrange_batch`].
fn weigh_points(
    prepared: &[PreparedVerification],
    rhos: &[BlsScalar],
) -> [Vec<BlsScalar>; 2] {
    let left = prepared
        .iter()
        .zip(rhos)
        .flat_map(|(proof, rho)| [*rho, rho * proof.u_challenge])
        .collect();
    let mut right =
        vec![BlsScalar::zero(); DYNAMIC_POINT_COUNT * prepared.len()];
    arrange_batch(&mut right, |i| {
        prepared[i].dynamic_scalars.map(|scalar| rhos[i] * scalar)
    });
    [left, right]
}

struct BatchEntry<'a> {
    verifier: &'a Verifier,
    proof: &'a Proof,
    public_inputs: &'a [BlsScalar],
    version: PlonkVersion,
}

/// Accumulates proofs across one or more [`Verifier`] instances that share the
/// same SRS opening key and verifies them together in a single batched
/// multi-scalar multiplication and BLS12-381 pairing check.
///
/// Proofs sharing the same circuit verification key automatically fold their
/// static verifier-key commitments together, while all proofs across all
/// circuits share the opening-key generator and a single 2-pair pairing.
#[derive(Default)]
pub struct BatchVerifier<'a> {
    opening_key: Option<&'a OpeningKey>,
    entries: Vec<BatchEntry<'a>>,
}

impl<'a> BatchVerifier<'a> {
    /// Creates an empty batch verifier.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty batch verifier with preallocated entry capacity.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            opening_key: None,
            entries: Vec::with_capacity(capacity),
        }
    }

    /// Returns the number of proofs currently queued in the batch.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no proofs have been pushed to the batch.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Adds a proof and its public inputs for `verifier` using
    /// [`PlonkVersion::current`].
    ///
    /// Returns [`Error::InconsistentPublicInputsLen`] if `public_inputs` does
    /// not match `verifier`, or [`Error::IncompatibleOpeningKey`] if
    /// `verifier` uses a different SRS opening key than previously pushed
    /// verifiers.
    pub fn push(
        &mut self,
        verifier: &'a Verifier,
        proof: &'a Proof,
        public_inputs: &'a [BlsScalar],
    ) -> Result<(), Error> {
        self.push_with_version(
            verifier,
            proof,
            public_inputs,
            PlonkVersion::current(),
        )
    }

    /// Adds a proof and its public inputs for `verifier` under an explicitly
    /// selected [`PlonkVersion`].
    ///
    /// Returns [`Error::InconsistentPublicInputsLen`] if `public_inputs` does
    /// not match `verifier`, or [`Error::IncompatibleOpeningKey`] if
    /// `verifier` uses a different SRS opening key than previously pushed
    /// verifiers.
    pub fn push_with_version(
        &mut self,
        verifier: &'a Verifier,
        proof: &'a Proof,
        public_inputs: &'a [BlsScalar],
        version: PlonkVersion,
    ) -> Result<(), Error> {
        if public_inputs.len() != verifier.public_input_indexes.len() {
            return Err(Error::InconsistentPublicInputsLen {
                expected: verifier.public_input_indexes.len(),
                provided: public_inputs.len(),
            });
        }

        match self.opening_key {
            Some(existing) if !existing.matches(&verifier.opening_key) => {
                return Err(Error::IncompatibleOpeningKey);
            }
            None => self.opening_key = Some(&verifier.opening_key),
            Some(_) => {}
        }

        self.entries.push(BatchEntry {
            verifier,
            proof,
            public_inputs,
            version,
        });
        Ok(())
    }

    /// Verifies all queued proofs in a single batched check.
    ///
    /// Returns `Ok(())` when the batch is empty or every queued proof is
    /// valid, or [`Error::ProofVerificationError`] if any proof fails.
    pub fn verify(self) -> Result<(), Error> {
        const VK_STATIC_COUNT: usize = STATIC_POINT_COUNT - 1;

        if self.entries.is_empty() {
            return Ok(());
        }
        if self.entries.len() == 1 {
            let entry = &self.entries[0];
            return entry.verifier.verify_with_version(
                entry.proof,
                entry.public_inputs,
                entry.version,
            );
        }

        let opening_key = self
            .opening_key
            .expect("non-empty batch has a validated opening key");

        let mut batch_transcript =
            Transcript::new(b"dusk-plonk-batch-verifier-v1");
        opening_key.append_to_transcript(&mut batch_transcript);
        batch_transcript.append_u64(b"batch-len", self.entries.len() as u64);
        for entry in &self.entries {
            batch_transcript.append_u64(b"version", version_tag(entry.version));
            entry
                .verifier
                .append_context_to_batch_transcript(&mut batch_transcript);
        }

        let prepared = prepare_all(&self.entries, |entry| {
            entry.verifier.prepare_one(
                entry.proof,
                entry.public_inputs,
                entry.version,
            )
        })?;
        let rhos = sample_batch_randomizers(&mut batch_transcript, &prepared);

        let mut points = batch_points(
            &self
                .entries
                .iter()
                .map(|entry| entry.proof)
                .collect::<Vec<_>>(),
        );
        let [left, mut right] = weigh_points(&prepared, &rhos);

        // Proofs of the same circuit share their static points, and all proofs
        // the last one, the generator of the opening key.
        let mut groups: Vec<(&'a Verifier, [BlsScalar; VK_STATIC_COUNT])> =
            Vec::new();
        let mut g_scalar = BlsScalar::zero();
        for ((entry, proof), rho) in
            self.entries.iter().zip(&prepared).zip(&rhos)
        {
            let key = &entry.verifier.verifier_key;
            let group = groups
                .iter()
                .position(|(verifier, _)| verifier.verifier_key == *key)
                .unwrap_or_else(|| {
                    let scalars = [BlsScalar::zero(); VK_STATIC_COUNT];
                    groups.push((entry.verifier, scalars));
                    groups.len() - 1
                });
            let [scalars @ .., g] = &proof.static_scalars;
            for (sum, scalar) in groups[group].1.iter_mut().zip(scalars) {
                *sum += rho * scalar;
            }
            g_scalar += rho * g;
        }
        for (verifier, scalars) in &groups {
            points
                .extend_from_slice(&verifier.static_points[..VK_STATIC_COUNT]);
            right.extend_from_slice(scalars);
        }
        points.push(opening_key.g);
        right.push(g_scalar);

        #[cfg(feature = "blst-backend")]
        {
            let is_valid = crate::blst_backend::verify_blst(
                &points,
                &left,
                &right,
                None,
                &opening_key.blst_lines_x_h,
                &opening_key.blst_lines_h,
            );
            is_valid.then_some(()).ok_or(Error::ProofVerificationError)
        }
        #[cfg(not(feature = "blst-backend"))]
        {
            let left = -msm_public_variable_base(&points[..left.len()], &left);
            let right = msm_public_variable_base(&points, &right);
            Proof::verify_pairing(opening_key, left, right)
        }
    }
}

#[cfg(test)]
mod tests {
    use dusk_bls12_381::BlsScalar;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;
    use crate::commitment_scheme::Commitment;
    use crate::prelude::{
        Circuit, Compiler, Composer, Prover, PublicParameters,
    };

    #[derive(Default)]
    struct MinimalCircuit;

    impl Circuit for MinimalCircuit {
        fn circuit(&self, composer: &mut Composer) -> Result<(), Error> {
            let witness = composer.append_witness(BlsScalar::from(7u64));
            composer.assert_equal_constant(
                witness,
                BlsScalar::from(7u64),
                None,
            );
            Ok(())
        }
    }

    #[derive(Default)]
    struct PublicInputCircuit;

    impl Circuit for PublicInputCircuit {
        fn circuit(&self, composer: &mut Composer) -> Result<(), Error> {
            for value in [7u64, 11] {
                let value = BlsScalar::from(value);
                let witness = composer.append_witness(value);
                composer.assert_equal_constant(witness, 0u64, Some(value));
            }
            Ok(())
        }
    }

    fn header_word(bytes: &[u8], index: usize) -> usize {
        let offset = index * u64::SIZE;
        u64::from_be_bytes(
            bytes[offset..offset + u64::SIZE]
                .try_into()
                .expect("header is complete"),
        ) as usize
    }

    fn assert_invalid_verifier(bytes: &[u8]) {
        assert!(matches!(
            Verifier::try_from_bytes(bytes),
            Err(Error::BytesError(dusk_bytes::Error::InvalidData))
        ));
    }

    #[test]
    fn verifier_try_from_bytes_rejects_overflow_lengths_without_panicking() {
        let mut bytes = Vec::with_capacity(48);
        bytes.extend_from_slice(&0u64.to_be_bytes()); // label_len
        bytes.extend_from_slice(&0u64.to_be_bytes()); // verifier_key_len
        bytes.extend_from_slice(&0u64.to_be_bytes()); // opening_key_len
        bytes.extend_from_slice(&u64::MAX.to_be_bytes()); // public_input_indexes_len
        bytes.extend_from_slice(&0u64.to_be_bytes()); // size
        bytes.extend_from_slice(&0u64.to_be_bytes()); // constraints

        let result =
            std::panic::catch_unwind(|| Verifier::try_from_bytes(&bytes));
        assert!(
            result.is_ok(),
            "try_from_bytes panicked on overflow lengths"
        );
        assert!(matches!(
            result.unwrap(),
            Err(Error::BytesError(dusk_bytes::Error::InvalidData))
        ));
    }

    #[test]
    fn verifier_try_from_bytes_rejects_oversized_domain_without_panicking() {
        let mut rng = StdRng::seed_from_u64(42);
        let pp = PublicParameters::setup(1 << 5, &mut rng)
            .expect("public parameters should build");
        let (_, verifier) =
            Compiler::compile::<MinimalCircuit>(&pp, b"oversized-domain")
                .expect("circuit should compile");

        let mut bytes = verifier.to_bytes();
        let label_len = u64::from_be_bytes(
            bytes[..u64::SIZE].try_into().expect("header is complete"),
        ) as usize;
        let verifier_key_offset = 48 + label_len;
        bytes[verifier_key_offset..verifier_key_offset + u64::SIZE].fill(0xff);

        let result =
            std::panic::catch_unwind(|| Verifier::try_from_bytes(&bytes));
        assert!(result.is_ok(), "deserializer should never panic");
        let result = result.expect("checked above");
        if usize::BITS == 32 {
            assert!(matches!(
                result,
                Err(Error::BytesError(dusk_bytes::Error::InvalidData))
            ));
        } else {
            assert!(matches!(result, Err(Error::InvalidEvalDomainSize { .. })));
        }
    }

    #[test]
    fn verifier_rejects_public_input_count_mismatch() {
        let mut rng = StdRng::seed_from_u64(43);
        let pp = PublicParameters::setup(1 << 5, &mut rng)
            .expect("public parameters should build");
        let (prover, verifier) =
            Compiler::compile::<MinimalCircuit>(&pp, b"pi-count")
                .expect("circuit should compile");
        let (proof, public_inputs) = prover
            .prove(&mut rng, &MinimalCircuit)
            .expect("proof should build");

        assert!(public_inputs.is_empty());
        assert_eq!(
            verifier.verify(&proof, &[BlsScalar::from(1u64)]),
            Err(Error::InconsistentPublicInputsLen {
                expected: 0,
                provided: 1,
            })
        );
    }

    #[test]
    fn verifier_serialization_requires_valid_public_input_layout() {
        let mut rng = StdRng::seed_from_u64(44);
        let pp = PublicParameters::setup(1 << 5, &mut rng)
            .expect("public parameters should build");
        let (_, verifier) =
            Compiler::compile::<PublicInputCircuit>(&pp, b"verifier-layout")
                .expect("circuit should compile");
        let bytes = verifier.to_bytes();
        let index_offset = 6 * u64::SIZE
            + header_word(&bytes, 0)
            + header_word(&bytes, 1)
            + header_word(&bytes, 2);
        let first: [u8; u64::SIZE] = bytes
            [index_offset..index_offset + u64::SIZE]
            .try_into()
            .expect("first index is complete");
        let second: [u8; u64::SIZE] = bytes
            [index_offset + u64::SIZE..index_offset + 2 * u64::SIZE]
            .try_into()
            .expect("second index is complete");

        let mut duplicate = bytes.clone();
        duplicate[index_offset + u64::SIZE..index_offset + 2 * u64::SIZE]
            .copy_from_slice(&first);

        let mut descending = bytes.clone();
        descending[index_offset..index_offset + u64::SIZE]
            .copy_from_slice(&second);
        descending[index_offset + u64::SIZE..index_offset + 2 * u64::SIZE]
            .copy_from_slice(&first);

        let mut out_of_range = bytes.clone();
        out_of_range[index_offset..index_offset + u64::SIZE]
            .copy_from_slice(&(verifier.constraints as u64).to_be_bytes());

        let mut excessive_count = bytes.clone();
        excessive_count[3 * u64::SIZE..4 * u64::SIZE].copy_from_slice(
            &((verifier.constraints + 1) as u64).to_be_bytes(),
        );

        let mut incoherent_size = bytes.clone();
        incoherent_size[4 * u64::SIZE..5 * u64::SIZE]
            .copy_from_slice(&((verifier.size + 1) as u64).to_be_bytes());

        let mut incoherent_key = bytes.clone();
        let verifier_key_offset = 6 * u64::SIZE + header_word(&bytes, 0);
        incoherent_key[verifier_key_offset..verifier_key_offset + u64::SIZE]
            .copy_from_slice(&((verifier.constraints + 1) as u64).to_bytes());

        let mut trailing = bytes;
        trailing.push(0);

        for malformed in [
            duplicate,
            descending,
            out_of_range,
            excessive_count,
            incoherent_size,
            incoherent_key,
            trailing,
        ] {
            assert_invalid_verifier(&malformed);
        }
    }

    #[test]
    fn try_from_bytes_requires_canonical_key_encodings() {
        let mut rng = StdRng::seed_from_u64(46);
        let pp = PublicParameters::setup(1 << 5, &mut rng).expect("setup");
        let (prover, verifier) =
            Compiler::compile::<MinimalCircuit>(&pp, b"keys").expect("compile");

        // Declare the key segment ending at `end` one byte longer, zero-padded.
        let pad = |bytes: &[u8], header: usize, end: usize| {
            let mut padded = bytes.to_vec();
            let len = header_word(bytes, header) as u64 + 1;
            padded[header * 8..][..8].copy_from_slice(&len.to_be_bytes());
            padded.insert(end, 0);
            padded
        };

        let bytes = verifier.to_bytes();
        let key_end = 48 + header_word(&bytes, 0) + VerifierKey::SIZE;
        assert_invalid_verifier(&pad(&bytes, 1, key_end));
        assert_invalid_verifier(&pad(&bytes, 2, key_end + OpeningKey::SIZE));
        // A nonzero byte at either end of the five retired slots.
        for byte in [key_end - 5 * Commitment::SIZE, key_end - 1] {
            let mut retired_slot = bytes.clone();
            retired_slot[byte] = 1;
            assert_invalid_verifier(&retired_slot);
        }

        // Padded prover-key and verifier-key segments of a prover.
        let bytes = prover.to_bytes();
        let prover_key_end =
            56 + (1..3).map(|i| header_word(&bytes, i)).sum::<usize>();
        let key_end =
            56 + (1..5).map(|i| header_word(&bytes, i)).sum::<usize>();
        for padded in [pad(&bytes, 2, prover_key_end), pad(&bytes, 4, key_end)]
        {
            assert!(matches!(
                Prover::try_from_bytes(padded),
                Err(Error::BytesError(dusk_bytes::Error::InvalidData))
            ));
        }
    }

    #[test]
    fn decoded_verifier_preserves_public_input_layout() {
        let mut rng = StdRng::seed_from_u64(45);
        let pp = PublicParameters::setup(1 << 5, &mut rng)
            .expect("public parameters should build");
        let (prover, verifier) =
            Compiler::compile::<PublicInputCircuit>(&pp, b"verifier-roundtrip")
                .expect("circuit should compile");
        let bytes = verifier.to_bytes();
        let decoded = Verifier::try_from_bytes(&bytes)
            .expect("serialized verifier should decode");
        let (proof, public_inputs) = prover
            .prove(&mut rng, &PublicInputCircuit)
            .expect("proof should build");

        assert_eq!(decoded.to_bytes(), bytes);
        decoded
            .verify(&proof, &public_inputs)
            .expect("decoded verifier should verify the proof");
    }

    #[test]
    fn batch_verification_rejects_cancelling_invalid_proofs() {
        // Construct two invalid proofs whose individual pairing defects cancel
        // if summed with equal weights (P1 = valid + delta*G, P2 = valid -
        // delta*G). The Fiat-Shamir randomizers must still reject the pair.
        use dusk_bls12_381::G1Projective;

        let mut rng = StdRng::seed_from_u64(0xca0c_e101);
        let pp = PublicParameters::setup(1 << 5, &mut rng).expect("setup");
        let (prover, verifier) =
            Compiler::compile::<PublicInputCircuit>(&pp, b"cancel-pair")
                .expect("compile");
        let (proof, pi) =
            prover.prove(&mut rng, &PublicInputCircuit).expect("prove");

        let delta = G1Projective::generator() * BlsScalar::from(12345u64);
        let mut p_plus = proof.clone();
        p_plus.a_comm = Commitment(G1Affine::from(
            G1Projective::from(proof.a_comm.0) + delta,
        ));
        let mut p_minus = proof;
        p_minus.a_comm = Commitment(G1Affine::from(
            G1Projective::from(p_minus.a_comm.0) - delta,
        ));

        assert_eq!(
            verifier.verify(&p_plus, &pi),
            Err(Error::ProofVerificationError)
        );
        assert_eq!(
            verifier.verify(&p_minus, &pi),
            Err(Error::ProofVerificationError)
        );
        assert_eq!(
            verifier.verify_batch(&[(&p_plus, &pi), (&p_minus, &pi)]),
            Err(Error::ProofVerificationError)
        );

        let mut batch = BatchVerifier::new();
        batch.push(&verifier, &p_plus, &pi).unwrap();
        batch.push(&verifier, &p_minus, &pi).unwrap();
        assert_eq!(batch.verify(), Err(Error::ProofVerificationError));
    }

    /// Checks that a batch of encoded proofs has the `expected` result, also
    /// when it is decoded first.
    fn assert_encoded_batch(
        verifier: &Verifier,
        batch: &[([u8; Proof::SIZE], Vec<BlsScalar>)],
        version: PlonkVersion,
        expected: Result<(), Error>,
        case: &str,
    ) {
        let case = format!("{case}, {version:?}, {} proofs", batch.len());
        let items: Vec<_> = batch
            .iter()
            .map(|(proof, inputs)| (proof, inputs))
            .collect();
        assert_eq!(
            verifier.verify_batch_from_bytes_with_version(&items, version),
            expected,
            "{case}"
        );
        #[cfg(feature = "gpu-cuda")]
        if crate::gpu_cuda::is_gpu_available() {
            assert_eq!(
                verifier.verify_encoded_on_gpu(&items, version),
                Some(expected.clone()),
                "{case}, on the GPU"
            );
        }

        let encoded: Vec<_> = batch.iter().map(|(proof, _)| *proof).collect();
        let separate = Proof::from_bytes_batch(&encoded)
            .map_err(Error::from)
            .and_then(|proofs| {
                let items: Vec<_> = proofs
                    .iter()
                    .zip(batch)
                    .map(|(proof, (_, inputs))| (proof, inputs))
                    .collect();
                verifier.verify_batch_with_version(&items, version)
            });
        assert_eq!(separate, expected, "{case}, decoded first");
    }

    #[test]
    fn encoded_batch_has_the_result_of_the_decoded_one() {
        const COMMITMENTS: usize = DYNAMIC_POINT_COUNT * Commitment::SIZE;

        let mut rng = StdRng::seed_from_u64(0xe2c0);
        let pp = PublicParameters::setup(1 << 5, &mut rng).expect("setup");
        let (prover, verifier) =
            Compiler::compile::<PublicInputCircuit>(&pp, b"encoded")
                .expect("compile");
        let invalid = || Err(Error::ProofVerificationError);
        let malformed =
            || Err(Error::BytesError(dusk_bytes::Error::InvalidData));

        for len in [1, 3, 96] {
            let valid: Vec<_> = (0..len)
                .map(|_| {
                    let (proof, inputs) = prover
                        .prove(&mut rng, &PublicInputCircuit)
                        .expect("prove");
                    (proof.to_bytes(), inputs)
                })
                .collect();
            let v3 = PlonkVersion::V3;
            assert_encoded_batch(&verifier, &valid, v3, Ok(()), "valid");
            for version in [PlonkVersion::V1, PlonkVersion::V2] {
                assert_encoded_batch(
                    &verifier,
                    &valid,
                    version,
                    invalid(),
                    "valid for another version",
                );
            }

            let check = |case: &str, expected, change: &dyn Fn(&mut _)| {
                let mut batch = valid.clone();
                change(&mut batch);
                assert_encoded_batch(&verifier, &batch, v3, expected, case);
            };
            type Batch = Vec<([u8; Proof::SIZE], Vec<BlsScalar>)>;
            let last = len - 1;
            for i in 0..DYNAMIC_POINT_COUNT {
                let start = i * Commitment::SIZE;
                let field = start..start + Commitment::SIZE;
                check("negated", invalid(), &|batch: &mut Batch| {
                    batch[last].0[start] ^= 0x20;
                });
                check("identity", invalid(), &|batch: &mut Batch| {
                    batch[last].0[field.clone()].fill(0);
                    batch[last].0[start] = 0xc0;
                });
                check("not reduced", malformed(), &|batch: &mut Batch| {
                    batch[last].0[field.clone()].fill(0xff);
                    batch[last].0[start] = 0x9f;
                });
            }
            for start in (COMMITMENTS..Proof::SIZE).step_by(BlsScalar::SIZE) {
                let field = start..start + BlsScalar::SIZE;
                check("another evaluation", invalid(), &|batch: &mut Batch| {
                    batch[last].0[start] ^= 1;
                });
                check("not reduced", malformed(), &|batch: &mut Batch| {
                    batch[last].0[field.clone()].fill(0xff);
                });
            }
            for i in 0..2 {
                check("another input", invalid(), &|batch: &mut Batch| {
                    batch[last].1[i] += BlsScalar::one();
                });
            }
            check(
                "invalid and malformed",
                malformed(),
                &|batch: &mut Batch| {
                    batch[0].0[COMMITMENTS] ^= 1;
                    batch[last].0[..Commitment::SIZE].fill(0xff);
                },
            );

            let mut batch = valid.clone();
            batch[last].0.fill(0xff);
            batch[last].1.pop();
            let items: Vec<_> = batch
                .iter()
                .map(|(proof, inputs)| (proof, inputs))
                .collect();
            assert_eq!(
                verifier.verify_batch_from_bytes(&items),
                Err(Error::InconsistentPublicInputsLen {
                    expected: 2,
                    provided: 1
                })
            );
        }
        let empty: [(&[u8; Proof::SIZE], Vec<BlsScalar>); 0] = [];
        assert_eq!(verifier.verify_batch_from_bytes(&empty), Ok(()));
    }

    #[test]
    fn batch_randomizers_bind_every_proof_field_and_public_input() {
        use dusk_bls12_381::G1Projective;

        let mut rng = StdRng::seed_from_u64(0xb17d);
        let pp = PublicParameters::setup(1 << 5, &mut rng).expect("setup");
        let (_, verifier) =
            Compiler::compile::<PublicInputCircuit>(&pp, b"binding")
                .expect("compile");

        let base = Proof::default();
        let base_inputs = [BlsScalar::from(7u64), BlsScalar::from(11u64)];
        // The weight of the second proof in a batch of two, with the given
        // proof as the first and as the second one.
        let randomizers = |proof: &Proof, inputs: &[BlsScalar]| {
            [PlonkVersion::V1, PlonkVersion::V2, PlonkVersion::V3].map(
                |version| {
                    let prepare = |proof: &Proof, inputs: &[BlsScalar]| {
                        verifier
                            .prepare_one(proof, inputs, version)
                            .expect("prepare")
                    };
                    let weight = |batch: [PreparedVerification; 2]| {
                        let mut transcript = Transcript::new(b"binding-test");
                        sample_batch_randomizers(&mut transcript, &batch)[1]
                    };
                    let given = || prepare(proof, inputs);
                    let other = || prepare(&base, &base_inputs);
                    [weight([given(), other()]), weight([other(), given()])]
                },
            )
        };
        let baseline = randomizers(&base, &base_inputs);
        let assert_bound = |name: &str, changed: [[BlsScalar; 2]; 3]| {
            for (changed, baseline) in
                changed.as_flattened().iter().zip(baseline.as_flattened())
            {
                assert_ne!(changed, baseline, "{name} is not bound");
            }
        };
        let g = Commitment(G1Affine::from(G1Projective::generator()));
        let one = BlsScalar::one();

        let mut mutated_proofs = Vec::new();
        macro_rules! push_comm_mutation {
            ($field:ident) => {{
                let mut p = base.clone();
                p.$field = g;
                mutated_proofs.push((stringify!($field), p));
            }};
        }
        macro_rules! push_eval_mutation {
            ($field:ident) => {{
                let mut p = base.clone();
                p.evaluations.$field = one;
                mutated_proofs.push((stringify!($field), p));
            }};
        }

        push_comm_mutation!(a_comm);
        push_comm_mutation!(b_comm);
        push_comm_mutation!(c_comm);
        push_comm_mutation!(d_comm);
        push_comm_mutation!(z_comm);
        push_comm_mutation!(t_low_comm);
        push_comm_mutation!(t_mid_comm);
        push_comm_mutation!(t_high_comm);
        push_comm_mutation!(t_fourth_comm);
        push_comm_mutation!(w_z_chall_comm);
        push_comm_mutation!(w_z_chall_w_comm);
        push_eval_mutation!(a_eval);
        push_eval_mutation!(b_eval);
        push_eval_mutation!(c_eval);
        push_eval_mutation!(d_eval);
        push_eval_mutation!(a_w_eval);
        push_eval_mutation!(b_w_eval);
        push_eval_mutation!(d_w_eval);
        push_eval_mutation!(q_arith_eval);
        push_eval_mutation!(q_c_eval);
        push_eval_mutation!(q_l_eval);
        push_eval_mutation!(q_r_eval);
        push_eval_mutation!(s_sigma_1_eval);
        push_eval_mutation!(s_sigma_2_eval);
        push_eval_mutation!(s_sigma_3_eval);
        push_eval_mutation!(z_eval);

        assert_eq!(mutated_proofs.len(), 26);
        for (name, mutated) in mutated_proofs {
            assert_bound(name, randomizers(&mutated, &base_inputs));
        }
        for i in 0..base_inputs.len() {
            let mut inputs = base_inputs;
            inputs[i] += one;
            assert_bound("public input", randomizers(&base, &inputs));
        }
    }
}
