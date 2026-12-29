// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

use ff::Field;
use rand::SeedableRng;
use rand::rngs::StdRng;

use super::*;
use crate::gpu_cuda::tests::gpu_for_test;

/// Lengths at which the sweeps get another chunk or level.
const LENGTHS: [usize; 9] = [1, 2, 63, 64, 65, 4095, 4096, 4097, 5000];

/// Folds arrays of [`LENGTHS`] and scans them. Returns the accumulators before
/// each element, and the last one.
fn sweep(
    stream: &Stream,
    kernels: SweepKernels,
    arrays: &[Vec<BlsScalar>],
    x: &BlsScalar,
) -> Vec<(Vec<BlsScalar>, BlsScalar)> {
    let rt = gpu_runtime().unwrap();
    let flat = FastFr::slice_from_bls(&arrays.concat()).to_vec();
    let elements = upload(stream, &flat).unwrap();
    let mut at = 0;
    let rows: Vec<_> = arrays
        .iter()
        .map(|array| {
            let src = elements.at::<FastFr>(at);
            at += array.len();
            Row {
                src,
                len: array.len(),
                x: FastFr::from_bls(x),
            }
        })
        .collect();
    let mut staging = Staging::new(rt.drv).unwrap();
    let longest = arrays.iter().map(Vec::len).max().unwrap();
    let room = arrays.len() * folded_len(longest);
    let levels = CudaBuf::alloc(rt.drv, room * size_of::<FastFr>()).unwrap();
    let mut scans = vec![FastFr::ZERO; flat.len()];
    let mut totals = vec![FastFr::ZERO; arrays.len()];
    // SAFETY: the buffers have the sizes of the arguments and outlive the
    // download, which synchronizes the stream.
    unsafe {
        let rows =
            launch_folds(kernels, stream, &mut staging, &levels, rows).unwrap();
        let last = rows.last().unwrap();
        stream.queue_download(&mut totals, last[0].src).unwrap();
        launch_scans(kernels, stream, &mut staging, &rows).unwrap();
        stream.download(&mut scans, &elements).unwrap();
    }
    let mut scans = scans.into_iter().map(FastFr::to_bls);
    arrays
        .iter()
        .zip(totals)
        .map(|(array, total)| {
            (scans.by_ref().take(array.len()).collect(), total.to_bls())
        })
        .collect()
}

#[test]
fn gpu_cuda_sweeps_match_serial_loops() {
    let Some((_gpu, stream)) = gpu_for_test() else {
        return;
    };
    let rt = gpu_runtime().unwrap();
    let mut rng = StdRng::seed_from_u64(0x5ca2_0001);
    let arrays = LENGTHS.map(|len| {
        (0..len)
            .map(|_| BlsScalar::random(&mut rng))
            .collect::<Vec<_>>()
    });
    let x = BlsScalar::random(&mut rng);

    let products = sweep(&stream, rt.prover.products, &arrays, &x);
    let quotients = sweep(&stream, rt.prover.horner, &arrays, &x);
    for ((array, products), quotients) in
        arrays.iter().zip(products).zip(quotients)
    {
        let len = array.len();
        let mut product = BlsScalar::one();
        for (i, value) in array.iter().enumerate() {
            assert_eq!(products.0[i], product, "product before {i} of {len}");
            product *= value;
        }
        assert_eq!(products.1, product, "product of {len}");

        let mut value = BlsScalar::zero();
        for (i, coeff) in array.iter().enumerate().rev() {
            assert_eq!(quotients.0[i], value, "quotient at {i} of {len}");
            value = value * x + coeff;
        }
        assert_eq!(quotients.1, value, "value of {len}");
    }
}

/// The last part of the quotient may be longer than the commitment key.
#[test]
fn gpu_cuda_split_quotient_flags_coefficients_above_the_limit() {
    let Some((_gpu, stream)) = gpu_for_test() else {
        return;
    };
    let rt = gpu_runtime().unwrap();
    let mut rng = StdRng::seed_from_u64(0x5ca2_0002);
    let (n, limit) = (64, 64 + 7);
    let stride = n + TAIL;
    let blinders: [BlsScalar; 3] =
        core::array::from_fn(|_| BlsScalar::random(&mut rng));
    let device_blinders = upload(&stream, FastFr::slice_from_bls(&blinders));
    let device_blinders = device_blinders.unwrap();

    for len in [4 * n, 3 * n + limit, 3 * n + limit + 1, 3 * n + stride] {
        let mut quotient: Vec<_> =
            (0..len).map(|_| BlsScalar::random(&mut rng)).collect();
        quotient.resize(3 * n + stride, BlsScalar::zero());
        let src = upload(&stream, FastFr::slice_from_bls(&quotient)).unwrap();
        let flags = upload(&stream, &[0u32]).unwrap();
        let mut parts = vec![FastFr::ZERO; 4 * stride];
        let dst = upload(&stream, &vec![FastFr([7; 4]); parts.len()]).unwrap();
        let mut flag = [0u32];
        // SAFETY: the buffers have the sizes of the arguments.
        unsafe {
            stream
                .launch(
                    rt.prover.split_quotient,
                    parts.len(),
                    &[
                        (&src).into(),
                        (&dst).into(),
                        (&device_blinders).into(),
                        (&flags).into(),
                        n.try_into().unwrap(),
                        stride.try_into().unwrap(),
                        limit.try_into().unwrap(),
                        parts.len().try_into().unwrap(),
                    ],
                )
                .unwrap();
            stream.download(&mut parts, &dst).unwrap();
            stream.download(&mut flag, &flags).unwrap();
        }
        assert_eq!(flag[0] != 0, len > 3 * n + limit, "{len} coefficients");

        let mut expected = vec![vec![BlsScalar::zero(); stride]; 4];
        for (i, coeff) in quotient.iter().enumerate() {
            let part = (i / n).min(3);
            expected[part][i - part * n] = *coeff;
        }
        for (i, blinder) in blinders.iter().enumerate() {
            expected[i][n] += blinder;
            expected[i + 1][0] -= blinder;
        }
        assert_eq!(parts, FastFr::slice_from_bls(&expected.concat()));
    }
}
