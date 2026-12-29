// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! Vectors of 64-bit integers with 52-bit multiply-add (IFMA).

use core::arch::x86_64::*;

/// Code that is compiled once per [`Lanes`].
///
/// `run` and everything it calls with a [`Lanes`] argument must be
/// `#[inline(always)]` and must not use closures: only code inlined into
/// [`Lanes::run`] is compiled with the vector instructions enabled.
pub(crate) trait Task<S> {
    type Out;
    fn run(self, s: S) -> Self::Out;
}

/// Vectors of 64-bit integers with 52-bit multiply-add.
///
/// A value of an implementing type proves that the CPU supports it, which is
/// what makes the methods safe.
// Only the vectors of base-field elements use all of the methods.
#[cfg_attr(not(feature = "blst-backend"), allow(dead_code))]
pub(crate) trait Lanes: Copy + Send + Sync + 'static {
    const LANES: usize;
    type V: Copy + Send + Sync;

    /// Returns a value if the CPU supports this instruction set.
    fn detect() -> Option<Self>;
    /// Compile `task` with this instruction set enabled and run it.
    fn run<T: Task<Self>>(self, task: T) -> T::Out;

    fn splat(self, x: u64) -> Self::V;
    fn add(self, a: Self::V, b: Self::V) -> Self::V;
    fn sub(self, a: Self::V, b: Self::V) -> Self::V;
    fn and(self, a: Self::V, b: Self::V) -> Self::V;
    fn or(self, a: Self::V, b: Self::V) -> Self::V;
    fn xor(self, a: Self::V, b: Self::V) -> Self::V;
    fn shl(self, a: Self::V, bits: i64) -> Self::V;
    fn shr(self, a: Self::V, bits: i64) -> Self::V;
    /// All ones in each lane with `a > b`, for values below `2^63`.
    fn gt(self, a: Self::V, b: Self::V) -> Self::V;
    /// `a` where `mask` is all ones, `b` where it is zero.
    fn select(self, mask: Self::V, a: Self::V, b: Self::V) -> Self::V;
    /// `acc + low 52 bits of a * b`.
    fn madd_lo(self, acc: Self::V, a: Self::V, b: Self::V) -> Self::V;
    /// `acc + high 52 bits of a * b`.
    fn madd_hi(self, acc: Self::V, a: Self::V, b: Self::V) -> Self::V;

    /// Load the first `LANES` values of `src`.
    fn load(self, src: &[u64]) -> Self::V;
    /// Store to the first `LANES` values of `dst`.
    fn store(self, v: Self::V, dst: &mut [u64]);

    /// Load `src[0]`, `src[stride]`, ... into one vector per word.
    fn gather4(self, src: &[[u64; 4]], stride: usize) -> [Self::V; 4];
    /// Inverse of [`Lanes::gather4`].
    fn scatter4(self, v: &[Self::V; 4], dst: &mut [[u64; 4]], stride: usize);
}

/// AVX2 with VEX-encoded IFMA: Intel Arrow Lake, Lunar Lake and later.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AvxIfma(());

/// AVX-512 IFMA: Intel Ice Lake and later servers, AMD Zen 4 and later.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Avx512Ifma(());

/// Forward each method to intrinsics that the token proves are available.
macro_rules! intrinsics {
    ($($(#[$doc:meta])* fn $name:ident($($arg:ident: $ty:ty),*) -> $ret:ty = $body:expr;)*) => {
        $($(#[$doc])*
        #[inline(always)]
        fn $name(self, $($arg: $ty),*) -> $ret {
            // SAFETY: `self` is only constructed after detecting the
            // instruction set, and none of these touch memory.
            unsafe { $body }
        })*
    };
}

/// Panics unless `lanes` elements, `stride` apart, start in `len` elements.
#[inline(always)]
fn check_stride(len: usize, stride: usize, lanes: usize) {
    assert!(stride < 1 << 32 && (lanes - 1) * stride < len);
}

/// Transpose four rows of four words. This is its own inverse.
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline(always)]
unsafe fn transpose([a, b, c, d]: [__m256i; 4]) -> [__m256i; 4] {
    // SAFETY: the caller guarantees AVX2.
    unsafe {
        let ab_lo = _mm256_unpacklo_epi64(a, b);
        let ab_hi = _mm256_unpackhi_epi64(a, b);
        let cd_lo = _mm256_unpacklo_epi64(c, d);
        let cd_hi = _mm256_unpackhi_epi64(c, d);
        [
            _mm256_permute2x128_si256::<0x20>(ab_lo, cd_lo),
            _mm256_permute2x128_si256::<0x20>(ab_hi, cd_hi),
            _mm256_permute2x128_si256::<0x31>(ab_lo, cd_lo),
            _mm256_permute2x128_si256::<0x31>(ab_hi, cd_hi),
        ]
    }
}

/// [`transpose`] in both halves.
///
/// # Safety
///
/// The CPU must support AVX-512F.
#[inline(always)]
unsafe fn transpose_halves([a, b, c, d]: [__m512i; 4]) -> [__m512i; 4] {
    // SAFETY: the caller guarantees AVX-512F.
    unsafe {
        let ab_lo = _mm512_unpacklo_epi64(a, b);
        let ab_hi = _mm512_unpackhi_epi64(a, b);
        let cd_lo = _mm512_unpacklo_epi64(c, d);
        let cd_hi = _mm512_unpackhi_epi64(c, d);
        let first = _mm512_setr_epi64(0, 1, 8, 9, 4, 5, 12, 13);
        let second = _mm512_setr_epi64(2, 3, 10, 11, 6, 7, 14, 15);
        [
            _mm512_permutex2var_epi64(ab_lo, first, cd_lo),
            _mm512_permutex2var_epi64(ab_hi, first, cd_hi),
            _mm512_permutex2var_epi64(ab_lo, second, cd_lo),
            _mm512_permutex2var_epi64(ab_hi, second, cd_hi),
        ]
    }
}

impl Lanes for AvxIfma {
    const LANES: usize = 4;
    type V = __m256i;

    fn detect() -> Option<Self> {
        (std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("avxifma"))
        .then_some(Self(()))
    }

    #[inline(always)]
    fn run<T: Task<Self>>(self, task: T) -> T::Out {
        #[target_feature(enable = "avx2,avxifma")]
        fn enabled<T: Task<AvxIfma>>(s: AvxIfma, task: T) -> T::Out {
            task.run(s)
        }
        // SAFETY: `self` is only constructed after detecting both features.
        unsafe { enabled(self, task) }
    }

    intrinsics! {
        fn splat(x: u64) -> __m256i = _mm256_set1_epi64x(x as i64);
        fn add(a: __m256i, b: __m256i) -> __m256i = _mm256_add_epi64(a, b);
        fn sub(a: __m256i, b: __m256i) -> __m256i = _mm256_sub_epi64(a, b);
        fn and(a: __m256i, b: __m256i) -> __m256i = _mm256_and_si256(a, b);
        fn or(a: __m256i, b: __m256i) -> __m256i = _mm256_or_si256(a, b);
        fn xor(a: __m256i, b: __m256i) -> __m256i = _mm256_xor_si256(a, b);
        fn shl(a: __m256i, bits: i64) -> __m256i =
            _mm256_sll_epi64(a, _mm_cvtsi64_si128(bits));
        fn shr(a: __m256i, bits: i64) -> __m256i =
            _mm256_srl_epi64(a, _mm_cvtsi64_si128(bits));
        fn gt(a: __m256i, b: __m256i) -> __m256i = _mm256_cmpgt_epi64(a, b);
        fn select(mask: __m256i, a: __m256i, b: __m256i) -> __m256i =
            _mm256_blendv_epi8(b, a, mask);
        fn madd_lo(acc: __m256i, a: __m256i, b: __m256i) -> __m256i =
            _mm256_madd52lo_avx_epu64(acc, a, b);
        fn madd_hi(acc: __m256i, a: __m256i, b: __m256i) -> __m256i =
            _mm256_madd52hi_avx_epu64(acc, a, b);
    }

    #[inline(always)]
    fn load(self, src: &[u64]) -> __m256i {
        assert!(src.len() >= 4);
        // SAFETY: `src` has at least four values; `self` proves AVX2.
        unsafe { _mm256_loadu_si256(src.as_ptr().cast()) }
    }

    #[inline(always)]
    fn store(self, v: __m256i, dst: &mut [u64]) {
        assert!(dst.len() >= 4);
        // SAFETY: `dst` has at least four values; `self` proves AVX2.
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast(), v) }
    }

    #[inline(always)]
    fn gather4(self, src: &[[u64; 4]], stride: usize) -> [__m256i; 4] {
        check_stride(src.len(), stride, 4);
        let src = src.as_ptr();
        // SAFETY: the check keeps all rows in `src`; `self` proves AVX2.
        unsafe {
            transpose([
                _mm256_loadu_si256(src.cast()),
                _mm256_loadu_si256(src.add(stride).cast()),
                _mm256_loadu_si256(src.add(2 * stride).cast()),
                _mm256_loadu_si256(src.add(3 * stride).cast()),
            ])
        }
    }

    #[inline(always)]
    fn scatter4(self, v: &[__m256i; 4], dst: &mut [[u64; 4]], stride: usize) {
        check_stride(dst.len(), stride, 4);
        let dst = dst.as_mut_ptr();
        // SAFETY: the check keeps all rows in `dst`; `self` proves AVX2.
        unsafe {
            let [a, b, c, d] = transpose(*v);
            _mm256_storeu_si256(dst.cast(), a);
            _mm256_storeu_si256(dst.add(stride).cast(), b);
            _mm256_storeu_si256(dst.add(2 * stride).cast(), c);
            _mm256_storeu_si256(dst.add(3 * stride).cast(), d);
        }
    }
}

impl Lanes for Avx512Ifma {
    const LANES: usize = 8;
    type V = __m512i;

    fn detect() -> Option<Self> {
        (std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512ifma"))
        .then_some(Self(()))
    }

    #[inline(always)]
    fn run<T: Task<Self>>(self, task: T) -> T::Out {
        #[target_feature(enable = "avx2,avx512f,avx512ifma")]
        fn enabled<T: Task<Avx512Ifma>>(s: Avx512Ifma, task: T) -> T::Out {
            task.run(s)
        }
        // SAFETY: `self` is only constructed after detecting the features.
        unsafe { enabled(self, task) }
    }

    intrinsics! {
        fn splat(x: u64) -> __m512i = _mm512_set1_epi64(x as i64);
        fn add(a: __m512i, b: __m512i) -> __m512i = _mm512_add_epi64(a, b);
        fn sub(a: __m512i, b: __m512i) -> __m512i = _mm512_sub_epi64(a, b);
        fn and(a: __m512i, b: __m512i) -> __m512i = _mm512_and_si512(a, b);
        fn or(a: __m512i, b: __m512i) -> __m512i = _mm512_or_si512(a, b);
        fn xor(a: __m512i, b: __m512i) -> __m512i = _mm512_xor_si512(a, b);
        fn shl(a: __m512i, bits: i64) -> __m512i =
            _mm512_sll_epi64(a, _mm_cvtsi64_si128(bits));
        fn shr(a: __m512i, bits: i64) -> __m512i =
            _mm512_srl_epi64(a, _mm_cvtsi64_si128(bits));
        fn gt(a: __m512i, b: __m512i) -> __m512i =
            _mm512_maskz_set1_epi64(_mm512_cmpgt_epi64_mask(a, b), -1);
        fn select(mask: __m512i, a: __m512i, b: __m512i) -> __m512i =
            _mm512_ternarylogic_epi64::<0xCA>(mask, a, b);
        fn madd_lo(acc: __m512i, a: __m512i, b: __m512i) -> __m512i =
            _mm512_madd52lo_epu64(acc, a, b);
        fn madd_hi(acc: __m512i, a: __m512i, b: __m512i) -> __m512i =
            _mm512_madd52hi_epu64(acc, a, b);
    }

    #[inline(always)]
    fn load(self, src: &[u64]) -> __m512i {
        assert!(src.len() >= 8);
        // SAFETY: `src` has at least eight values; `self` proves AVX-512F.
        unsafe { _mm512_loadu_si512(src.as_ptr().cast()) }
    }

    #[inline(always)]
    fn store(self, v: __m512i, dst: &mut [u64]) {
        assert!(dst.len() >= 8);
        // SAFETY: `dst` has at least eight values; `self` proves AVX-512F.
        unsafe { _mm512_storeu_si512(dst.as_mut_ptr().cast(), v) }
    }

    #[inline(always)]
    fn gather4(self, src: &[[u64; 4]], stride: usize) -> [__m512i; 4] {
        check_stride(src.len(), stride, 8);
        let src = src.as_ptr();
        let mut rows = [self.splat(0); 4];
        let mut i = 0;
        while i < 4 {
            // SAFETY: the check keeps rows `i` and `i + 4` in `src`; `self`
            // proves AVX2 and AVX-512F.
            rows[i] = unsafe {
                _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_loadu_si256(
                        src.add(i * stride).cast(),
                    )),
                    _mm256_loadu_si256(src.add((i + 4) * stride).cast()),
                )
            };
            i += 1;
        }
        // SAFETY: `self` proves AVX-512F.
        unsafe { transpose_halves(rows) }
    }

    #[inline(always)]
    fn scatter4(self, v: &[__m512i; 4], dst: &mut [[u64; 4]], stride: usize) {
        check_stride(dst.len(), stride, 8);
        let dst = dst.as_mut_ptr();
        // SAFETY: `self` proves AVX-512F.
        let rows = unsafe { transpose_halves(*v) };
        let mut i = 0;
        while i < 4 {
            // SAFETY: the check keeps rows `i` and `i + 4` in `dst`; `self`
            // proves AVX2 and AVX-512F.
            unsafe {
                _mm256_storeu_si256(
                    dst.add(i * stride).cast(),
                    _mm512_castsi512_si256(rows[i]),
                );
                _mm256_storeu_si256(
                    dst.add((i + 4) * stride).cast(),
                    _mm512_extracti64x4_epi64::<1>(rows[i]),
                );
            }
            i += 1;
        }
    }
}
