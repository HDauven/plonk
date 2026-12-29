// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! Jubjub arithmetic for witnesses.
//!
//! The formulas are those of `dusk_jubjub`, so points off the curve also lead
//! to the same coordinates.

use dusk_bls12_381::BlsScalar;
use dusk_jubjub::{EDWARDS_D, JubJubAffine, JubJubExtended, JubJubScalar};
use subtle::{Choice, ConditionallySelectable};

use crate::fast_fr::{FastFr, invert_fast_fr_nonzero, mul_portable};
#[cfg(target_arch = "x86_64")]
use crate::fast_fr::{
    add_adx_ref, dbl_adx_inner, has_adx_bmi2, mul_adx_ref, sub_adx_ref,
};

/// Digits of a signed-digit scalar.
pub(super) const DIGITS: usize = 256;

/// `2 * EDWARDS_D`.
const D2: FastFr = {
    let d2 = EDWARDS_D.double();
    FastFr(*d2.internal_repr())
};

/// Field operations.
trait Arith: Copy {
    fn add(self, a: FastFr, b: &FastFr) -> FastFr;
    fn sub(self, a: FastFr, b: &FastFr) -> FastFr;
    fn double(self, a: FastFr) -> FastFr;
    fn mul(self, a: &FastFr, b: &FastFr) -> FastFr;
}

#[derive(Clone, Copy)]
struct Portable;

impl Arith for Portable {
    #[inline(always)]
    fn add(self, a: FastFr, b: &FastFr) -> FastFr {
        a.add_portable(*b)
    }

    #[inline(always)]
    fn sub(self, a: FastFr, b: &FastFr) -> FastFr {
        a.sub_portable(*b)
    }

    #[inline(always)]
    fn double(self, a: FastFr) -> FastFr {
        a.add_portable(a)
    }

    #[inline(always)]
    fn mul(self, a: &FastFr, b: &FastFr) -> FastFr {
        mul_portable(*a, *b)
    }
}

/// Exists only if the CPU has ADX and BMI2.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Adx(());

#[cfg(target_arch = "x86_64")]
impl Adx {
    fn detect() -> Option<Self> {
        has_adx_bmi2().then_some(Self(()))
    }
}

#[cfg(target_arch = "x86_64")]
impl Arith for Adx {
    #[inline(always)]
    fn add(self, a: FastFr, b: &FastFr) -> FastFr {
        // SAFETY: `self` proves that the CPU has the features.
        unsafe { add_adx_ref(a, b) }
    }

    #[inline(always)]
    fn sub(self, a: FastFr, b: &FastFr) -> FastFr {
        // SAFETY: as above.
        unsafe { sub_adx_ref(a, b) }
    }

    #[inline(always)]
    fn double(self, a: FastFr) -> FastFr {
        // SAFETY: as above.
        unsafe { dbl_adx_inner(a) }
    }

    #[inline(always)]
    fn mul(self, a: &FastFr, b: &FastFr) -> FastFr {
        // SAFETY: as above.
        unsafe { mul_adx_ref(a, b) }
    }
}

/// Defines a function that runs its body with the fastest [`Arith`], `$f`.
macro_rules! kernel {
    (
        $(#[$meta:meta])*
        fn $name:ident($f:ident $(, $arg:ident: $ty:ty)*) -> $ret:ty $body:block
    ) => {
        $(#[$meta])*
        pub(super) fn $name($($arg: $ty),*) -> $ret {
            #[inline(always)]
            fn generic<A: Arith>($f: A, $($arg: $ty),*) -> $ret $body

            #[cfg(target_arch = "x86_64")]
            if let Some(adx) = Adx::detect() {
                #[target_feature(enable = "adx,bmi2")]
                fn with_adx(adx: Adx, $($arg: $ty),*) -> $ret {
                    generic(adx, $($arg),*)
                }
                // SAFETY: the CPU has the features.
                return unsafe { with_adx(adx, $($arg),*) };
            }
            generic(Portable, $($arg),*)
        }
    };
}

/// The point `(u / z, v / z)` with `t1 * t2 = u * v / z`.
#[derive(Clone, Copy)]
struct Point {
    u: FastFr,
    v: FastFr,
    z: FastFr,
    t1: FastFr,
    t2: FastFr,
}

impl Point {
    const IDENTITY: Self = Self {
        u: FastFr::ZERO,
        v: FastFr::ONE,
        z: FastFr::ONE,
        t1: FastFr::ZERO,
        t2: FastFr::ZERO,
    };

    #[inline(always)]
    fn from_affine(point: &JubJubAffine) -> Self {
        let u = FastFr::from_bls(&point.get_u());
        let v = FastFr::from_bls(&point.get_v());
        Self {
            u,
            v,
            z: FastFr::ONE,
            t1: u,
            t2: v,
        }
    }

    /// The point `(u / z, v / t)`.
    #[inline(always)]
    fn complete(f: impl Arith, [u, v, z, t]: [FastFr; 4]) -> Self {
        Self {
            u: f.mul(&u, &t),
            v: f.mul(&v, &z),
            z: f.mul(&z, &t),
            t1: u,
            t2: v,
        }
    }

    #[inline(always)]
    fn double(&self, f: impl Arith) -> Self {
        let uu = f.mul(&self.u, &self.u);
        let vv = f.mul(&self.v, &self.v);
        let zz2 = f.double(f.mul(&self.z, &self.z));
        let sum = f.add(self.u, &self.v);
        let uv2 = f.mul(&sum, &sum);
        let v = f.add(vv, &uu);
        let z = f.sub(vv, &uu);
        Self::complete(f, [f.sub(uv2, &v), v, z, f.sub(zz2, &z)])
    }

    #[inline(always)]
    fn add(&self, f: impl Arith, other: &Addend) -> Self {
        let a = f.mul(&f.sub(self.v, &self.u), &other.v_minus_u);
        let b = f.mul(&f.add(self.v, &self.u), &other.v_plus_u);
        let c = f.mul(&f.mul(&self.t1, &self.t2), &other.uv2d);
        let d = f.double(self.z);
        Self::complete(
            f,
            [f.sub(b, &a), f.add(b, &a), f.add(d, &c), f.sub(d, &c)],
        )
    }
}

/// An affine point, prepared for additions.
#[derive(Clone, Copy)]
struct Addend {
    v_plus_u: FastFr,
    v_minus_u: FastFr,
    uv2d: FastFr,
}

impl Addend {
    const IDENTITY: Self = Self {
        v_plus_u: FastFr::ONE,
        v_minus_u: FastFr::ONE,
        uv2d: FastFr::ZERO,
    };

    #[inline(always)]
    fn new(f: impl Arith, point: &JubJubAffine) -> Self {
        let u = FastFr::from_bls(&point.get_u());
        let v = FastFr::from_bls(&point.get_v());
        Self {
            v_plus_u: f.add(v, &u),
            v_minus_u: f.sub(v, &u),
            uv2d: f.mul(&f.mul(&u, &v), &D2),
        }
    }

    #[inline(always)]
    fn neg(&self, f: impl Arith) -> Self {
        Self {
            v_plus_u: self.v_minus_u,
            v_minus_u: self.v_plus_u,
            uv2d: f.sub(FastFr::ZERO, &self.uv2d),
        }
    }

    #[inline(always)]
    fn select(a: &Self, b: &Self, choice: Choice) -> Self {
        let select = |a: &FastFr, b: &FastFr| {
            FastFr(core::array::from_fn(|i| {
                u64::conditional_select(&a.0[i], &b.0[i], choice)
            }))
        };
        Self {
            v_plus_u: select(&a.v_plus_u, &b.v_plus_u),
            v_minus_u: select(&a.v_minus_u, &b.v_minus_u),
            uv2d: select(&a.uv2d, &b.uv2d),
        }
    }
}

/// Converts points to affine coordinates with a single inversion, or returns
/// `None` if one of them has no affine image.
#[inline(always)]
fn normalize<const N: usize>(
    f: impl Arith,
    points: &[Point; N],
) -> Option<[JubJubAffine; N]> {
    let mut products = [FastFr::ONE; N];
    let mut product = FastFr::ONE;
    for (slot, point) in products.iter_mut().zip(points) {
        *slot = product;
        product = f.mul(&product, &point.z);
    }
    if product.is_zero() {
        return None;
    }
    let mut inverse = invert_fast_fr_nonzero(product);
    let mut affine = [JubJubAffine::identity(); N];
    for i in (0..N).rev() {
        let point = &points[i];
        let z_inv = f.mul(&inverse, &products[i]);
        inverse = f.mul(&inverse, &point.z);
        affine[i] = JubJubAffine::from_raw_unchecked(
            f.mul(&point.u, &z_inv).to_bls(),
            f.mul(&point.v, &z_inv).to_bls(),
        );
    }
    Some(affine)
}

kernel! {
    /// Returns the affine image of `point`, or `None` if it has none.
    fn to_affine(f, point: &JubJubExtended) -> Option<JubJubAffine> {
        let point = Point {
            u: FastFr::from_bls(&point.get_u()),
            v: FastFr::from_bls(&point.get_v()),
            z: FastFr::from_bls(&point.get_z()),
            t1: FastFr::ZERO,
            t2: FastFr::ZERO,
        };
        normalize(f, &[point]).map(|[affine]| affine)
    }
}

kernel! {
    /// Returns `a + b`, or `None` for coordinates off the curve whose sum has
    /// no affine image.
    fn add(f, a: &JubJubAffine, b: &JubJubAffine) -> Option<JubJubAffine> {
        let sum = Point::from_affine(a).add(f, &Addend::new(f, b));
        normalize(f, &[sum]).map(|[affine]| affine)
    }
}

kernel! {
    /// Returns `[2 * point, 4 * point, 8 * point]` for a point on the curve.
    fn doublings(f, point: &JubJubAffine) -> Option<[JubJubAffine; 3]> {
        let two = Point::from_affine(point).double(f);
        let four = two.double(f);
        normalize(f, &[two, four, four.double(f)])
    }
}

kernel! {
    /// Returns `scalar * point` for a point on the curve, given the signed
    /// digits of a scalar that is no secret.
    fn mul_public_scalar(
        f,
        point: &JubJubAffine,
        digits: &[i8; DIGITS]
    ) -> Option<JubJubAffine> {
        let positive = Addend::new(f, point);
        let negative = positive.neg(f);
        let mut acc = Point::IDENTITY;
        for digit in digits.iter().rev().skip_while(|digit| **digit == 0) {
            acc = acc.double(f);
            acc = match digit {
                0 => acc,
                1.. => acc.add(f, &positive),
                _ => acc.add(f, &negative),
            };
        }
        normalize(f, &[acc]).map(|[affine]| affine)
    }
}

kernel! {
    /// Returns the accumulators of a double-and-add over the little-endian
    /// `bits`, two for each bit from the highest to the lowest: the one before
    /// it doubled, and that plus `bit * point`.
    fn double_and_add(
        f,
        point: &JubJubAffine,
        bits: &[Choice; 252]
    ) -> Option<[JubJubAffine; 504]> {
        let point = Addend::new(f, point);
        let mut points = [Point::IDENTITY; 504];
        let mut acc = Point::IDENTITY;
        let (pairs, _) = points.as_chunks_mut::<2>();
        for ([doubled, sum], bit) in pairs.iter_mut().zip(bits.iter().rev()) {
            *doubled = acc.double(f);
            let addend = Addend::select(&Addend::IDENTITY, &point, *bit);
            acc = doubled.add(f, &addend);
            *sum = acc;
        }
        normalize(f, &points)
    }
}

/// The multiples `[2^i]G` of a generator, from the highest to the lowest.
pub(super) struct FixedBase {
    pub(super) multiples: [JubJubAffine; DIGITS],
    /// The product of the coordinates of each multiple.
    pub(super) uv: [BlsScalar; DIGITS],
    addends: [Addend; DIGITS],
}

kernel! {
    /// Computes the table of a generator on the curve.
    fn fixed_base(f, generator: &JubJubAffine) -> FixedBase {
        let mut points = [Point::from_affine(generator); DIGITS];
        for i in (0..DIGITS - 1).rev() {
            points[i] = points[i + 1].double(f);
        }
        let multiples = normalize(f, &points)
            .expect("points on the curve have an affine image");
        FixedBase {
            uv: multiples.each_ref().map(|point| {
                let u = FastFr::from_bls(&point.get_u());
                f.mul(&u, &FastFr::from_bls(&point.get_v())).to_bls()
            }),
            addends: multiples.each_ref().map(|point| Addend::new(f, point)),
            multiples,
        }
    }
}

kernel! {
    /// Returns the partial sums of `sum digits[i] * 2^i * G`, starting
    /// with the identity. The little-endian digits are -1, 0 or 1.
    fn fixed_base_sums(
        f,
        base: &FixedBase,
        digits: &[i8; DIGITS]
    ) -> [JubJubAffine; DIGITS + 1] {
        let mut points = [Point::IDENTITY; DIGITS + 1];
        for (i, digit) in digits.iter().rev().enumerate() {
            // Honest digits are secret: select without branching on them.
            let nonzero = Choice::from((digit & 1) as u8);
            let negative = Choice::from(*digit as u8 >> 7);
            let addend = &base.addends[i];
            let addend = Addend::select(addend, &addend.neg(f), negative);
            let addend = Addend::select(&Addend::IDENTITY, &addend, nonzero);
            points[i + 1] = points[i].add(f, &addend);
        }
        normalize(f, &points).expect("points on the curve have an affine image")
    }
}

/// Whether a point on the curve lies in the subgroup of prime order `r`.
pub(super) fn is_torsion_free(point: &JubJubAffine) -> bool {
    // `[r - 1]P = -P`
    mul_public_scalar(point, &naf(&-JubJubScalar::one())) == Some(-*point)
}

/// Width-2 NAF of `scalar`, as `compute_windowed_naf(2)` but without
/// branching on the scalar: digit `i` is bit `i + 1` of `3 * scalar` minus
/// bit `i + 1` of `scalar`.
pub(super) fn naf(scalar: &JubJubScalar) -> [i8; DIGITS] {
    let bytes = scalar.to_bytes();
    let scalar_limbs: [u64; 4] = core::array::from_fn(|i| {
        u64::from_le_bytes(core::array::from_fn(|j| bytes[8 * i + j]))
    });
    // The scalar is below 2^252, so its triple fits four limbs.
    let mut triple = [0u64; 4];
    let mut carry = 0u128;
    for i in 0..4 {
        let double = scalar_limbs[i] << 1
            | scalar_limbs.get(i.wrapping_sub(1)).map_or(0, |l| l >> 63);
        let sum = scalar_limbs[i] as u128 + double as u128 + carry;
        triple[i] = sum as u64;
        carry = sum >> 64;
    }
    let bit = |limbs: &[u64; 4], i: usize| {
        limbs.get(i / 64).map_or(0, |l| (l >> (i % 64) & 1) as i8)
    };
    core::array::from_fn(|i| bit(&triple, i + 1) - bit(&scalar_limbs, i + 1))
}

#[cfg(test)]
mod tests {
    use ff::Field;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;

    #[test]
    fn naf_matches_windowed_naf() {
        let mut rng = StdRng::seed_from_u64(0xdead);
        let edges = [
            JubJubScalar::zero(),
            JubJubScalar::one(),
            -JubJubScalar::one(),
            JubJubScalar::from(3u64),
            JubJubScalar::from(u64::MAX),
        ];
        for scalar in edges
            .into_iter()
            .chain((0..10_000).map(|_| JubJubScalar::random(&mut rng)))
        {
            assert_eq!(naf(&scalar), scalar.compute_windowed_naf(2));
        }
    }
}
