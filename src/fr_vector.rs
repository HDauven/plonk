// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! Vectors of scalar field elements: [`FrVector`] is implemented by
//! [`Portable`] and [`Adx`] on one element at a time, and by [`Ifma`] on 4
//! (AVX-IFMA) or 8 (AVX-512 IFMA) of them.

#[cfg(test)]
use alloc::vec::Vec;

use dusk_bls12_381::BlsScalar;

use crate::fast_fr::{FastFr, mul_fast, mul_portable};
#[cfg(target_arch = "x86_64")]
use crate::fast_fr::{
    MODULUS, add_adx_ref, has_adx_bmi2, mul_adx_ref, sub_adx_ref,
};
#[cfg(target_arch = "x86_64")]
use crate::simd::{Avx512Ifma, AvxIfma, Lanes, Task};

/// The most lanes of any [`FrVector`].
pub(crate) const MAX_LANES: usize = 8;

/// Kernels may assume this many elements, a square, if there is more than one
/// lane.
#[cfg(target_arch = "x86_64")]
const MIN_VECTOR_LEN: usize = MAX_LANES * MAX_LANES;

/// Code that is compiled once per [`FrVector`].
///
/// `run` and everything it calls with a [`FrVector`] argument must be
/// `#[inline(always)]` and must not use closures: only code inlined into
/// [`FrVector::run`] is compiled with the vector instructions enabled.
pub(crate) trait Kernel {
    type Out;
    fn run<F: FrVector>(self, f: F) -> Self::Out;
}

/// Arithmetic on vectors of scalar field elements.
///
/// # Scale
///
/// [`mul`] returns `a * b / SCALE`. Products of elements that hold `SCALE`
/// times their value hold `SCALE` times theirs, and a product with one such
/// element keeps the scale of the other one.
///
/// # Range
///
/// Vector units leave elements unreduced. In multiples of the modulus:
///
/// - Every element has to stay below 35.
/// - Elements from [`load`], [`splat`] and [`reduce`] are at most 1.
/// - [`mul`] and [`dot`] return less than `1 + s / 35`, where `s` is the sum of
///   the products of the ranges of the operands.
/// - `add`, `sub`, `times` and `butterfly` return what their formulas say.
///
/// The tests run every kernel on an implementation that checks this.
///
/// [`mul`]: FrVector::mul
/// [`dot`]: FrVector::dot
/// [`load`]: FrVector::load
/// [`splat`]: FrVector::splat
/// [`reduce`]: FrVector::reduce
pub(crate) trait FrVector: Copy + Send + Sync + 'static {
    /// Elements in a vector.
    const LANES: usize;
    /// See [`FrVector`].
    const SCALE: FastFr;
    /// A vector of elements.
    type El: Copy;

    /// Run `kernel` with this instruction set.
    fn run<K: Kernel>(self, kernel: K) -> K::Out;

    fn splat(self, x: &FastFr) -> Self::El;
    /// Load `src[0]`, `src[stride]`, ...
    fn load(self, src: &[FastFr], stride: usize) -> Self::El;
    /// Store elements in the range up to 2 to `dst[0]`, `dst[stride]`, ...
    fn store(self, v: &Self::El, dst: &mut [FastFr], stride: usize);

    fn mul(self, a: &Self::El, b: &Self::El) -> Self::El;
    /// `a[0] * b[0] + a[1] * b[1] + ...`
    fn dot<const K: usize>(
        self,
        a: [&Self::El; K],
        b: [&Self::El; K],
    ) -> Self::El;
    fn add(self, a: &Self::El, b: &Self::El) -> Self::El;
    /// `a - b + M * modulus`, where `M` is at least the range of `b`.
    fn sub<const M: u64>(self, a: &Self::El, b: &Self::El) -> Self::El;
    /// `N * a`.
    fn times<const N: u64>(self, a: &Self::El) -> Self::El;
    fn reduce(self, a: &Self::El) -> Self::El;
    /// The discrete Fourier transform of four elements in the range up to 2,
    /// where `i` is a square root of -1. The results are below 8.
    fn butterfly(self, x: [&Self::El; 4], i: &Self::El) -> [Self::El; 4];
}

/// An [`FrVector`] chosen at runtime.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Engine {
    Portable(Portable),
    #[cfg(target_arch = "x86_64")]
    Adx(Adx),
    #[cfg(target_arch = "x86_64")]
    AvxIfma(Ifma<AvxIfma>),
    #[cfg(target_arch = "x86_64")]
    Avx512Ifma(Ifma<Avx512Ifma>),
    #[cfg(test)]
    Checked(checked::Checked),
}

/// Evaluate `$body` with `$f` bound to the [`FrVector`] in `$engine`.
macro_rules! with_vector {
    ($engine:expr, $f:ident => $body:expr) => {
        match $engine {
            Engine::Portable($f) => $body,
            #[cfg(target_arch = "x86_64")]
            Engine::Adx($f) => $body,
            #[cfg(target_arch = "x86_64")]
            Engine::AvxIfma($f) => $body,
            #[cfg(target_arch = "x86_64")]
            Engine::Avx512Ifma($f) => $body,
            #[cfg(test)]
            Engine::Checked($f) => $body,
        }
    };
}

impl Engine {
    /// The fastest engine of this CPU for vectors of `len` elements.
    pub(crate) fn detect(len: usize) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if len >= MIN_VECTOR_LEN {
                if let Some(f) = Ifma::detect() {
                    return Self::Avx512Ifma(f);
                }
                if let Some(f) = Ifma::detect() {
                    return Self::AvxIfma(f);
                }
            }
            if let Some(f) = Adx::detect() {
                return Self::Adx(f);
            }
        }
        let _ = len;
        Self::Portable(Portable)
    }

    /// Every engine that this CPU supports, and one that checks ranges.
    #[cfg(test)]
    pub(crate) fn all() -> Vec<Self> {
        let all = [Self::Portable(Portable), Self::Checked(checked::Checked)];
        #[cfg(target_arch = "x86_64")]
        let all = all
            .into_iter()
            .chain(Adx::detect().map(Self::Adx))
            .chain(Ifma::detect().map(Self::AvxIfma))
            .chain(Ifma::detect().map(Self::Avx512Ifma));
        all.into_iter().collect()
    }

    pub(crate) fn run<K: Kernel>(self, kernel: K) -> K::Out {
        with_vector!(self, f => f.run(kernel))
    }

    /// [`FrVector::LANES`]
    pub(crate) fn lanes(self) -> usize {
        fn lanes<F: FrVector>(_: F) -> usize {
            F::LANES
        }
        with_vector!(self, f => lanes(f))
    }

    /// `x` times [`FrVector::SCALE`].
    pub(crate) fn scale(self, x: &BlsScalar) -> FastFr {
        fn scale<F: FrVector>(_: F) -> FastFr {
            F::SCALE
        }
        mul_fast(FastFr::from_bls(x), with_vector!(self, f => scale(f)))
    }
}

/// Splat every element of `x`.
#[inline(always)]
pub(crate) fn splat_all<F: FrVector, const N: usize>(
    f: F,
    x: &[FastFr; N],
) -> [F::El; N] {
    let mut out = [f.splat(&FastFr::ZERO); N];
    let mut i = 0;
    while i < N {
        out[i] = f.splat(&x[i]);
        i += 1;
    }
    out
}

/// Implements the methods of an [`FrVector`] with one lane.
macro_rules! one_lane {
    () => {
        const LANES: usize = 1;
        const SCALE: FastFr = FastFr::ONE;
        type El = FastFr;

        #[inline(always)]
        fn splat(self, x: &FastFr) -> FastFr {
            *x
        }

        #[inline(always)]
        fn load(self, src: &[FastFr], _stride: usize) -> FastFr {
            src[0]
        }

        #[inline(always)]
        fn store(self, v: &FastFr, dst: &mut [FastFr], _stride: usize) {
            dst[0] = *v;
        }

        #[inline(always)]
        fn dot<const K: usize>(
            self,
            a: [&FastFr; K],
            b: [&FastFr; K],
        ) -> FastFr {
            let mut sum = self.mul(a[0], b[0]);
            let mut k = 1;
            while k < K {
                sum = self.add(&sum, &self.mul(a[k], b[k]));
                k += 1;
            }
            sum
        }

        #[inline(always)]
        fn times<const N: u64>(self, a: &FastFr) -> FastFr {
            let mut out = *a;
            let mut bit = N.ilog2();
            while bit > 0 {
                bit -= 1;
                out = self.add(&out, &out);
                if N >> bit & 1 == 1 {
                    out = self.add(&out, a);
                }
            }
            out
        }

        #[inline(always)]
        fn reduce(self, a: &FastFr) -> FastFr {
            *a
        }

        #[inline(always)]
        fn butterfly(self, x: [&FastFr; 4], i: &FastFr) -> [FastFr; 4] {
            let a = self.add(x[0], x[2]);
            let b = self.sub::<1>(x[0], x[2]);
            let c = self.add(x[1], x[3]);
            let d = self.mul(&self.sub::<1>(x[1], x[3]), i);
            [
                self.add(&a, &c),
                self.add(&b, &d),
                self.sub::<1>(&a, &c),
                self.sub::<1>(&b, &d),
            ]
        }
    };
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Portable;

impl FrVector for Portable {
    one_lane!();

    #[inline(always)]
    fn run<K: Kernel>(self, kernel: K) -> K::Out {
        kernel.run(self)
    }

    #[inline(always)]
    fn mul(self, a: &FastFr, b: &FastFr) -> FastFr {
        mul_portable(*a, *b)
    }

    #[inline(always)]
    fn add(self, a: &FastFr, b: &FastFr) -> FastFr {
        a.add_portable(*b)
    }

    #[inline(always)]
    fn sub<const M: u64>(self, a: &FastFr, b: &FastFr) -> FastFr {
        a.sub_portable(*b)
    }
}

/// Exists only if the CPU has ADX and BMI2.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Adx(());

#[cfg(target_arch = "x86_64")]
impl Adx {
    pub(crate) fn detect() -> Option<Self> {
        has_adx_bmi2().then_some(Self(()))
    }
}

#[cfg(target_arch = "x86_64")]
impl FrVector for Adx {
    one_lane!();

    #[inline(always)]
    fn run<K: Kernel>(self, kernel: K) -> K::Out {
        #[target_feature(enable = "adx,bmi2")]
        fn enabled<K: Kernel>(f: Adx, kernel: K) -> K::Out {
            kernel.run(f)
        }
        // SAFETY: `self` proves that the CPU has the features.
        unsafe { enabled(self, kernel) }
    }

    #[inline(always)]
    fn mul(self, a: &FastFr, b: &FastFr) -> FastFr {
        // SAFETY: `self` proves that the CPU has the features.
        unsafe { mul_adx_ref(a, b) }
    }

    #[inline(always)]
    fn add(self, a: &FastFr, b: &FastFr) -> FastFr {
        // SAFETY: as above.
        unsafe { add_adx_ref(*a, b) }
    }

    #[inline(always)]
    fn sub<const M: u64>(self, a: &FastFr, b: &FastFr) -> FastFr {
        // SAFETY: as above.
        unsafe { sub_adx_ref(*a, b) }
    }
}

/// Elements in 52-bit limbs with the Montgomery radix `2^260`, one per lane of
/// `S`.
///
/// The radix is 35.3 times the modulus. Elements are stored in canonical form,
/// and packed ones of a [`FastFr`] have the radix `2^256`, hence `SCALE`.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ifma<S>(S);

#[cfg(target_arch = "x86_64")]
mod ifma {
    use super::*;

    /// An element per lane, as five 52-bit limbs.
    type Fe<S> = [<S as Lanes>::V; 5];

    const LIMB_MASK: u64 = (1 << 52) - 1;

    /// The modulus in 52-bit limbs.
    const R: [u64; 5] = multiple(1);

    /// `2^260` minus the modulus.
    const R_NEG: [u64; 5] = {
        let mut out = [0; 5];
        let mut borrow = 0;
        let mut i = 0;
        while i < 5 {
            let v = (1 << 52) - R[i] - borrow;
            out[i] = v & LIMB_MASK;
            borrow = 1 - (v >> 52);
            i += 1;
        }
        out
    };

    /// `floor(2^98 / (R[4] + 1))`.
    const QUOTIENT: u64 = ((1 << 98) / (R[4] as u128 + 1)) as u64;

    /// `m` times the modulus in 52-bit limbs.
    const fn multiple(m: u64) -> [u64; 5] {
        let r = [
            MODULUS[0] & LIMB_MASK,
            (MODULUS[0] >> 52 | MODULUS[1] << 12) & LIMB_MASK,
            (MODULUS[1] >> 40 | MODULUS[2] << 24) & LIMB_MASK,
            (MODULUS[2] >> 28 | MODULUS[3] << 36) & LIMB_MASK,
            MODULUS[3] >> 16,
        ];
        let mut out = [0; 5];
        let mut carry = 0;
        let mut i = 0;
        while i < 5 {
            let v = r[i] * m + carry;
            out[i] = if i < 4 { v & LIMB_MASK } else { v };
            carry = v >> 52;
            i += 1;
        }
        out
    }

    /// [`multiple`] with every limb but the top one at least `2^53 - 2`, so up
    /// to two clean limbs can be subtracted from each without a borrow.
    const fn bias(m: u64) -> [u64; 5] {
        let mut out = multiple(m);
        let mut i = 0;
        while i < 4 {
            out[i] += 2 << 52;
            // The top limb may wrap, but not in a sum that is positive.
            out[i + 1] = out[i + 1].wrapping_sub(2);
            i += 1;
        }
        out
    }

    impl<S: Lanes> Ifma<S> {
        pub(crate) fn detect() -> Option<Self> {
            S::detect().map(Self)
        }

        /// Propagate carries, which leaves every limb but the top one below
        /// `2^52`. That one is too if the value is below `2^260`.
        #[inline(always)]
        fn carry(self, mut t: Fe<S>) -> Fe<S> {
            let s = self.0;
            let mask = s.splat(LIMB_MASK);
            let mut i = 0;
            while i < 4 {
                t[i + 1] = s.add(t[i + 1], s.shr(t[i], 52));
                t[i] = s.and(t[i], mask);
                i += 1;
            }
            t
        }

        /// Limbwise `a + M * modulus - b`.
        #[inline(always)]
        fn sub_limbs<const M: u64>(self, a: &Fe<S>, b: &Fe<S>) -> Fe<S> {
            let s = self.0;
            let mut out = *a;
            let mut i = 0;
            while i < 5 {
                let bias = s.splat(const { bias(M) }[i]);
                out[i] = s.sub(s.add(a[i], bias), b[i]);
                i += 1;
            }
            out
        }

        #[inline(always)]
        fn add_limbs(self, a: &Fe<S>, b: &Fe<S>) -> Fe<S> {
            let mut out = *a;
            let mut i = 0;
            while i < 5 {
                out[i] = self.0.add(a[i], b[i]);
                i += 1;
            }
            out
        }
    }

    /// A [`Kernel`] as a [`Task`].
    struct Run<K>(K);

    impl<S: Lanes, K: Kernel> Task<S> for Run<K> {
        type Out = K::Out;

        #[inline(always)]
        fn run(self, s: S) -> K::Out {
            self.0.run(Ifma(s))
        }
    }

    impl<S: Lanes> FrVector for Ifma<S> {
        const LANES: usize = S::LANES;
        /// `2^260 / 2^256`
        const SCALE: FastFr = SIXTEEN;
        type El = Fe<S>;

        #[inline(always)]
        fn run<K: Kernel>(self, kernel: K) -> K::Out {
            self.0.run(Run(kernel))
        }

        #[inline(always)]
        fn splat(self, x: &FastFr) -> Fe<S> {
            let [a, b, c, d] = x.0;
            [
                self.0.splat(a & LIMB_MASK),
                self.0.splat((a >> 52 | b << 12) & LIMB_MASK),
                self.0.splat((b >> 40 | c << 24) & LIMB_MASK),
                self.0.splat((c >> 28 | d << 36) & LIMB_MASK),
                self.0.splat(d >> 16),
            ]
        }

        #[inline(always)]
        fn load(self, src: &[FastFr], stride: usize) -> Fe<S> {
            let s = self.0;
            let [a, b, c, d] = s.gather4(FastFr::as_limbs(src), stride);
            let mask = s.splat(LIMB_MASK);
            [
                s.and(a, mask),
                s.and(s.or(s.shr(a, 52), s.shl(b, 12)), mask),
                s.and(s.or(s.shr(b, 40), s.shl(c, 24)), mask),
                s.and(s.or(s.shr(c, 28), s.shl(d, 36)), mask),
                s.shr(d, 16),
            ]
        }

        #[inline(always)]
        fn store(self, v: &Fe<S>, dst: &mut [FastFr], stride: usize) {
            let s = self.0;
            // `v + 2^260 - R` reaches `2^260` if `v` is at least `R`.
            let mut less = *v;
            let mut i = 0;
            while i < 5 {
                less[i] = s.add(v[i], s.splat(R_NEG[i]));
                i += 1;
            }
            let less = self.carry(less);
            let is_less = s.gt(less[4], s.splat(LIMB_MASK));
            let mut l = *v;
            let mut i = 0;
            while i < 5 {
                l[i] = s.select(is_less, less[i], v[i]);
                i += 1;
            }
            let top = s.and(l[4], s.splat(LIMB_MASK));
            let words = [
                s.or(l[0], s.shl(l[1], 52)),
                s.or(s.shr(l[1], 12), s.shl(l[2], 40)),
                s.or(s.shr(l[2], 24), s.shl(l[3], 28)),
                s.or(s.shr(l[3], 36), s.shl(top, 16)),
            ];
            s.scatter4(&words, FastFr::as_limbs_mut(dst), stride);
        }

        #[inline(always)]
        fn mul(self, a: &Fe<S>, b: &Fe<S>) -> Fe<S> {
            self.dot([a], [b])
        }

        #[inline(always)]
        fn dot<const K: usize>(self, a: [&Fe<S>; K], b: [&Fe<S>; K]) -> Fe<S> {
            // Every column sums up at most `9 * K + 10` halves of products and
            // a carry, which stays below `2^64`.
            const { assert!(K <= 16) };
            let s = self.0;
            let zero = s.splat(0);
            let mut t = [zero; 10];
            let mut k = 0;
            while k < K {
                let mut i = 0;
                while i < 5 {
                    let mut j = 0;
                    while j < 5 {
                        t[i + j] = s.madd_lo(t[i + j], a[k][j], b[k][i]);
                        t[i + j + 1] =
                            s.madd_hi(t[i + j + 1], a[k][j], b[k][i]);
                        j += 1;
                    }
                    i += 1;
                }
                k += 1;
            }

            // Add multiples of the modulus that clear one column after the
            // other. Each step waits for the one before, so it has as few
            // operations in a row as possible.
            let mut i = 0;
            while i < 5 {
                // The low 52 bits of `-t / R`, as `R` is `1 - 2^32` modulo
                // `2^52` and `(1 - 2^32) * (1 + 2^32)` is 1.
                let q = s.sub(zero, s.add(t[i], s.shl(t[i], 32)));
                // The low bits of the column cancel, with a carry unless they
                // are zero.
                let carry = s.shr(s.add(t[i], s.splat(LIMB_MASK)), 52);
                let carry = s.madd_hi(carry, q, s.splat(R[0]));
                t[i + 1] = s.add(s.madd_lo(t[i + 1], q, s.splat(R[1])), carry);
                let mut j = 2;
                while j < 5 {
                    t[i + j] = s.madd_lo(t[i + j], q, s.splat(R[j]));
                    t[i + j] = s.madd_hi(t[i + j], q, s.splat(R[j - 1]));
                    j += 1;
                }
                t[i + 5] = s.madd_hi(t[i + 5], q, s.splat(R[4]));
                i += 1;
            }
            self.carry([t[5], t[6], t[7], t[8], t[9]])
        }

        #[inline(always)]
        fn add(self, a: &Fe<S>, b: &Fe<S>) -> Fe<S> {
            self.carry(self.add_limbs(a, b))
        }

        #[inline(always)]
        fn sub<const M: u64>(self, a: &Fe<S>, b: &Fe<S>) -> Fe<S> {
            self.carry(self.sub_limbs::<M>(a, b))
        }

        #[inline(always)]
        fn times<const N: u64>(self, a: &Fe<S>) -> Fe<S> {
            let s = self.0;
            let mut out = [s.splat(0); 5];
            let mut i = 0;
            while i < 5 {
                let mut bit = 0;
                while bit <= N.ilog2() {
                    if N >> bit & 1 == 1 {
                        out[i] = s.add(out[i], s.shl(a[i], bit as i64));
                    }
                    bit += 1;
                }
                i += 1;
            }
            self.carry(out)
        }

        #[inline(always)]
        fn reduce(self, a: &Fe<S>) -> Fe<S> {
            let s = self.0;
            // The quotient by the modulus, or one less if the remainder is
            // within `2^-40` of the modulus.
            let q = s.madd_hi(s.splat(0), a[4], s.splat(QUOTIENT));
            let q = s.shr(q, 46);
            let mut t = *a;
            let mut i = 0;
            while i < 5 {
                t[i] = s.madd_lo(t[i], q, s.splat(R_NEG[i]));
                if i > 0 {
                    t[i] = s.madd_hi(t[i], q, s.splat(R_NEG[i - 1]));
                }
                i += 1;
            }
            let mut t = self.carry(t);
            // This drops `q * 2^260`.
            t[4] = s.and(t[4], s.splat(LIMB_MASK));
            t
        }

        #[inline(always)]
        fn butterfly(self, x: [&Fe<S>; 4], i: &Fe<S>) -> [Fe<S>; 4] {
            let a = self.add_limbs(x[0], x[2]);
            let b = self.sub_limbs::<2>(x[0], x[2]);
            let c = self.carry(self.add_limbs(x[1], x[3]));
            let d = self.mul(&self.sub::<2>(x[1], x[3]), i);
            [
                self.carry(self.add_limbs(&a, &c)),
                self.carry(self.add_limbs(&b, &d)),
                self.carry(self.sub_limbs::<4>(&a, &c)),
                self.carry(self.sub_limbs::<2>(&b, &d)),
            ]
        }
    }

    /// `16` in the form of a [`FastFr`].
    const SIXTEEN: FastFr = FastFr([
        0x0000_0022_ffff_ffdd,
        0x8d12_9397_0039_6c23,
        0xff17_76e6_aedf_7745,
        0x2682_1fa1_4f77_df20,
    ]);
}

#[cfg(test)]
mod checked {
    use super::*;
    use crate::fast_fr::R2;

    /// Four lanes that track the ranges of their elements and assert that
    /// they are what the documentation of [`FrVector`] demands.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Checked;

    /// The radix `2^260` in multiples of the modulus, rounded down.
    const LIMIT: f64 = 35.3;

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct El {
        lanes: [FastFr; 4],
        range: f64,
    }

    impl El {
        fn new(range: f64, lane: impl Fn(usize) -> FastFr) -> Self {
            assert!(range < LIMIT, "an element may reach {range}");
            Self {
                lanes: core::array::from_fn(lane),
                range,
            }
        }
    }

    impl FrVector for Checked {
        const LANES: usize = 4;
        /// `2^512 / 2^256`
        const SCALE: FastFr = R2;
        type El = El;

        fn run<K: Kernel>(self, kernel: K) -> K::Out {
            kernel.run(self)
        }

        fn splat(self, x: &FastFr) -> El {
            El::new(1.0, |_| *x)
        }

        fn load(self, src: &[FastFr], stride: usize) -> El {
            El::new(1.0, |i| src[i * stride])
        }

        fn store(self, v: &El, dst: &mut [FastFr], stride: usize) {
            assert!(v.range < 2.0, "stored an element up to {}", v.range);
            for (i, x) in v.lanes.iter().enumerate() {
                dst[i * stride] = *x;
            }
        }

        fn mul(self, a: &El, b: &El) -> El {
            self.dot([a], [b])
        }

        fn dot<const K: usize>(self, a: [&El; K], b: [&El; K]) -> El {
            let sum: f64 =
                a.iter().zip(b).map(|(a, b)| a.range * b.range).sum();
            El::new(1.0 + sum / LIMIT, |i| {
                a.iter().zip(b).fold(FastFr::ZERO, |sum, (a, b)| {
                    // Multiply by one without its Montgomery factor.
                    let product = mul_portable(a.lanes[i], b.lanes[i]);
                    sum.add_portable(mul_portable(
                        product,
                        FastFr([1, 0, 0, 0]),
                    ))
                })
            })
        }

        fn add(self, a: &El, b: &El) -> El {
            El::new(a.range + b.range, |i| a.lanes[i].add_portable(b.lanes[i]))
        }

        fn sub<const M: u64>(self, a: &El, b: &El) -> El {
            assert!(b.range <= M as f64, "subtracted up to {}", b.range);
            El::new(a.range + M as f64, |i| a.lanes[i].sub_portable(b.lanes[i]))
        }

        fn times<const N: u64>(self, a: &El) -> El {
            El::new(a.range * N as f64, |i| Portable.times::<N>(&a.lanes[i]))
        }

        fn reduce(self, a: &El) -> El {
            El::new(1.0, |i| a.lanes[i])
        }

        fn butterfly(self, x: [&El; 4], i: &El) -> [El; 4] {
            assert!(x.iter().all(|x| x.range <= 2.0));
            let odd = self.mul(&self.sub::<2>(x[1], x[3]), i);
            let [a, b, c, d] = [
                self.add(x[0], x[2]),
                self.sub::<2>(x[0], x[2]),
                self.add(x[1], x[3]),
                odd,
            ];
            [
                self.add(&a, &c),
                self.add(&b, &d),
                self.sub::<4>(&a, &c),
                self.sub::<2>(&b, &d),
            ]
        }
    }
}

#[cfg(test)]
mod tests {
    use ff::Field;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;
    use crate::fast_fr::MODULUS;

    /// Every operation on elements at the ends of their ranges.
    struct Operations<'a> {
        a: &'a [FastFr],
        b: &'a [FastFr],
    }

    impl Kernel for Operations<'_> {
        type Out = Vec<BlsScalar>;

        #[inline(always)]
        fn run<F: FrVector>(self, f: F) -> Vec<BlsScalar> {
            let mut out = Vec::new();
            let mut start = 0;
            while start < self.a.len() {
                let a = f.load(&self.a[start..], 1);
                let b = f.load(&self.b[start..], 1);
                let one = f.splat(&F::SCALE);
                let i = f.splat(&self.a[1]);
                let sum = f.times::<33>(&a);
                let quarter = f.butterfly(
                    [&f.reduce(&sum), &f.add(&a, &b), &f.add(&b, &b), &a],
                    &i,
                );
                for v in [
                    f.add(&a, &b),
                    f.sub::<1>(&a, &b),
                    f.sub::<33>(&a, &sum),
                    f.sub::<16>(&f.times::<17>(&a), &f.times::<16>(&b)),
                    f.times::<13>(&b),
                    sum,
                    f.mul(&f.mul(&a, &b), &one),
                    f.mul(&sum, &sum),
                    f.dot([&a, &b, &sum], [&b, &b, &a]),
                    f.dot([&sum; 16], [&a; 16]),
                    quarter[0],
                    quarter[1],
                    quarter[2],
                    quarter[3],
                ] {
                    let mut lanes = [FastFr::ZERO; MAX_LANES];
                    f.store(&f.reduce(&v), &mut lanes, 1);
                    out.extend(lanes[..F::LANES].iter().map(|x| x.to_bls()));
                }
                // Unreduced elements up to the bound of `store`.
                let mut lanes = [FastFr::ZERO; MAX_LANES];
                f.store(&f.mul(&a, &sum), &mut lanes, 1);
                out.extend(lanes[..F::LANES].iter().map(|x| x.to_bls()));
                start += F::LANES;
            }
            out
        }
    }

    #[test]
    fn engines_match_bls_scalar_arithmetic() {
        let mut rng = StdRng::seed_from_u64(0x5ca1e);
        let edge = [
            BlsScalar::zero(),
            BlsScalar::one(),
            -BlsScalar::one(),
            FastFr([1, 0, 0, 0]).to_bls(),
            FastFr([MODULUS[0] - 1, MODULUS[1], MODULUS[2], MODULUS[3]])
                .to_bls(),
            FastFr([u64::MAX, u64::MAX, u64::MAX, MODULUS[3] - 1]).to_bls(),
        ];
        let mut a = Vec::new();
        let mut b = Vec::new();
        for x in edge {
            for y in edge {
                a.push(x);
                b.push(y);
            }
        }
        while a.len() < 128 {
            a.push(BlsScalar::random(&mut rng));
            b.push(BlsScalar::random(&mut rng));
        }

        for engine in Engine::all() {
            let actual = engine.run(Operations {
                a: FastFr::slice_from_bls(&a),
                b: FastFr::slice_from_bls(&b),
            });
            let lanes = engine.lanes();
            let scale = engine.scale(&BlsScalar::one()).to_bls();
            let scale_inv = scale.invert().unwrap();
            let n = BlsScalar::from;
            let mut expected = Vec::new();
            for start in (0..a.len()).step_by(lanes) {
                let mut results = vec![Vec::new(); 15];
                for lane in start..start + lanes {
                    let (x, y) = (a[lane], b[lane]);
                    let i = a[1] * scale_inv;
                    let q = [n(33) * x, x + y, n(2) * y, x];
                    let values = [
                        x + y,
                        x - y,
                        x - n(33) * x,
                        n(17) * x - n(16) * y,
                        n(13) * y,
                        n(33) * x,
                        x * y * scale_inv,
                        n(33 * 33) * x * x * scale_inv,
                        (x * y + y * y + n(33) * x * x) * scale_inv,
                        n(33 * 16) * x * x * scale_inv,
                        q[0] + q[1] + q[2] + q[3],
                        q[0] - q[2] + (q[1] - q[3]) * i,
                        q[0] - q[1] + q[2] - q[3],
                        q[0] - q[2] - (q[1] - q[3]) * i,
                        n(33) * x * x * scale_inv,
                    ];
                    for (result, value) in results.iter_mut().zip(values) {
                        result.push(value);
                    }
                }
                expected.extend(results.concat());
            }
            assert_eq!(actual, expected, "{engine:?}");
        }
    }

    /// Reads and writes with a stride.
    struct Transpose<'a>(&'a [FastFr], &'a mut [FastFr]);

    impl Kernel for Transpose<'_> {
        type Out = ();

        #[inline(always)]
        fn run<F: FrVector>(self, f: F) {
            for i in 0..F::LANES {
                let row = f.load(&self.0[i..], F::LANES);
                f.store(&row, &mut self.1[i * F::LANES..], 1);
                let column = f.load(&self.0[i * F::LANES..], 1);
                f.store(
                    &column,
                    &mut self.1[F::LANES * F::LANES + i..],
                    F::LANES,
                );
            }
        }
    }

    #[test]
    fn engines_load_and_store_with_strides() {
        let src: Vec<_> = (0..64).map(|i| FastFr([i, i + 64, 0, i])).collect();
        for engine in Engine::all() {
            let lanes = engine.lanes();
            let size = lanes * lanes;
            let mut dst = vec![FastFr::ZERO; 2 * size];
            engine.run(Transpose(&src[..size], &mut dst));
            for i in 0..size {
                let transposed = src[i % lanes * lanes + i / lanes];
                assert_eq!(dst[i], transposed, "{engine:?}");
                assert_eq!(dst[size + i], transposed, "{engine:?}");
            }
        }
    }
}
