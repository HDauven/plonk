// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use dusk_bls12_381::{
    BlsScalar, G1Affine, G1Projective, G2Affine, G2Projective,
};
use ff::Field;
use rand_core::{CryptoRng, RngCore};

/// Whether `check` holds for every item, checked in parallel with `std`.
pub(crate) fn all_parallel<T: Sync>(
    items: &[T],
    check: impl Fn(&T) -> bool + Sync + Send,
) -> bool {
    #[cfg(feature = "std")]
    {
        use rayon::prelude::*;

        items.par_iter().all(check)
    }
    #[cfg(not(feature = "std"))]
    items.iter().all(check)
}

/// The value of `cell`, which the first caller fills by running `build` on a
/// thread pool of its own.
///
/// `build` must not use the caller's pool: a worker that waits for its share of
/// the build runs other jobs in the meantime, such as another proof that needs
/// this cell, and would then wait for itself.
#[cfg(feature = "std")]
pub(crate) fn get_or_build<T: Send + Sync>(
    cell: &std::sync::OnceLock<T>,
    build: impl FnOnce() -> T + Send,
) -> &T {
    cell.get_or_init(|| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(rayon::current_num_threads())
            .build();
        // Without threads there are no other jobs either.
        let Ok(pool) = pool else { return build() };
        // Calling `install` from a worker would run other jobs as well.
        std::thread::scope(|scope| scope.spawn(|| pool.install(build)).join())
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    })
}

/// Returns a vector of BlsScalars of increasing powers of x from x^0 to x^d.
pub(crate) fn powers_of(
    scalar: &BlsScalar,
    max_degree: usize,
) -> Vec<BlsScalar> {
    let mut powers = Vec::with_capacity(max_degree + 1);
    powers.push(BlsScalar::one());
    for i in 1..=max_degree {
        powers.push(powers[i - 1] * scalar);
    }
    powers
}

/// Generates a random G1 Point using an RNG seed.
pub(crate) fn random_g1_point<R: RngCore + CryptoRng>(
    rng: &mut R,
) -> G1Projective {
    G1Affine::generator() * random_nonzero_bls_scalar(rng)
}
/// Generates a random G2 point using an RNG seed.
pub(crate) fn random_g2_point<R: RngCore + CryptoRng>(
    rng: &mut R,
) -> G2Projective {
    G2Affine::generator() * random_nonzero_bls_scalar(rng)
}

/// Generates a nonzero random BLS scalar using an RNG seed.
pub(crate) fn random_nonzero_bls_scalar<R: RngCore + CryptoRng>(
    rng: &mut R,
) -> BlsScalar {
    loop {
        let scalar = BlsScalar::random(&mut *rng);
        if scalar != BlsScalar::zero() {
            return scalar;
        }
    }
}

/// This function is only used to generate the SRS.
/// The intention is just to compute the resulting points
/// of the operation `a*P, b*P, c*P ... (n-1)*P` into a `Vec`.
pub(crate) fn slow_multiscalar_mul_single_base(
    scalars: &[BlsScalar],
    base: G1Projective,
) -> Vec<G1Projective> {
    scalars.iter().map(|s| base * *s).collect()
}

// while we do not have batch inversion for scalars
use core::ops::MulAssign;

pub fn batch_inversion(v: &mut [BlsScalar]) {
    let mut prod = Vec::with_capacity(v.len());
    batch_inversion_with_scratch(v, &mut prod);
}

pub(crate) fn batch_inversion_with_scratch(
    v: &mut [BlsScalar],
    prod: &mut Vec<BlsScalar>,
) {
    // Montgomery’s Trick and Fast Implementation of Masked AES
    // Genelle, Prouff and Quisquater
    // Section 3.2

    // First pass: compute [a, ab, abc, ...]
    prod.clear();
    prod.reserve(v.len());
    let mut tmp = BlsScalar::one();
    for f in v.iter().filter(|f| f != &&BlsScalar::zero()) {
        tmp.mul_assign(f);
        prod.push(tmp);
    }

    // Invert `tmp`.
    #[cfg(feature = "blst-backend")]
    {
        tmp = crate::blst_backend::fr_invert_nonzero(&tmp);
    }
    #[cfg(not(feature = "blst-backend"))]
    {
        tmp = tmp.invert().unwrap(); // Guaranteed to be nonzero.
    }

    // Second pass: iterate backwards to compute inverses
    for (f, s) in v
        .iter_mut()
        // Backwards
        .rev()
        // Ignore normalized elements
        .filter(|f| f != &&BlsScalar::zero())
        // Backwards, skip last element, fill in one for last term.
        .zip(
            prod.iter()
                .rev()
                .skip(1)
                .copied()
                .chain(Some(BlsScalar::one())),
        )
    {
        // tmp := tmp * f; f := tmp * s = 1/f
        let new_tmp = tmp * *f;
        *f = tmp * s;
        tmp = new_tmp;
    }
}
#[cfg(test)]
mod test {
    use super::*;

    #[derive(Default)]
    struct ZeroThenOneRng {
        fills: usize,
    }

    impl RngCore for ZeroThenOneRng {
        fn next_u32(&mut self) -> u32 {
            unimplemented!("scalar sampling uses fill_bytes")
        }

        fn next_u64(&mut self) -> u64 {
            unimplemented!("scalar sampling uses fill_bytes")
        }

        fn fill_bytes(&mut self, dest: &mut [u8]) {
            dest.fill(0);
            if self.fills > 0 {
                dest[0] = 1;
            }
            self.fills += 1;
        }

        fn try_fill_bytes(
            &mut self,
            dest: &mut [u8],
        ) -> Result<(), rand_core::Error> {
            self.fill_bytes(dest);
            Ok(())
        }
    }

    impl CryptoRng for ZeroThenOneRng {}

    #[test]
    fn random_nonzero_scalar_resamples_zero() {
        let mut rng = ZeroThenOneRng::default();
        let scalar = random_nonzero_bls_scalar(&mut rng);

        assert_eq!(scalar, BlsScalar::one());
        assert_eq!(rng.fills, 2);
    }

    /// Three workers: one builds the cell and waits for a share that the second
    /// one took, while the third is busy and has jobs queued that need the
    /// cell.
    #[cfg(feature = "std")]
    #[test]
    fn building_a_cell_does_not_run_jobs_that_wait_for_it() {
        use std::sync::OnceLock;
        use std::sync::mpsc::channel;
        use std::time::Duration;

        let sleep = |ms| std::thread::sleep(Duration::from_millis(ms));
        let (done, finished) = channel();
        std::thread::spawn(move || {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(3)
                .build()
                .unwrap();
            let cell = OnceLock::new();
            let get = || {
                get_or_build(&cell, || {
                    rayon::join(|| sleep(20), || sleep(60));
                    7
                })
            };
            pool.scope(|scope| {
                scope.spawn(|scope| {
                    sleep(5);
                    for _ in 0..4 {
                        scope.spawn(|_| assert_eq!(*get(), 7));
                    }
                    sleep(100);
                });
                assert_eq!(*get(), 7);
            });
            done.send(()).unwrap();
        });
        finished
            .recv_timeout(Duration::from_secs(20))
            .expect("a worker waits for the cell that it is building");
    }

    #[test]
    fn test_batch_inversion() {
        let one = BlsScalar::from(1);
        let two = BlsScalar::from(2);
        let three = BlsScalar::from(3);
        let four = BlsScalar::from(4);
        let five = BlsScalar::from(5);

        let original_scalars = [one, two, three, four, five];
        let mut inverted_scalars = vec![one, two, three, four, five];

        batch_inversion(&mut inverted_scalars);
        for (x, x_inv) in original_scalars.iter().zip(inverted_scalars.iter()) {
            assert_eq!(x.invert().unwrap(), *x_inv);
        }
    }
}
