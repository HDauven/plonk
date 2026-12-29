// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! BLS12-381 `Fp` arithmetic on 4 (AVX-IFMA) or 8 (AVX-512 IFMA) lanes.
//!
//! An element is eight 52-bit limbs in Montgomery form with `R = 2^416`. That
//! leaves 35 spare bits above the modulus, so values stay unreduced:
//!
//! - [`mul`] returns less than `p + 2^-20 * p` for any inputs whose product is
//!   below `2^15 * p^2`.
//! - A coordinate is below `2p + 2^365`.
//! - A limb vector is *clean* when every limb is below `2^52`. The multiplier
//!   reads only the low 52 bits of a limb, so its inputs must be clean.

use core::arch::x86_64::*;

use blst::{blst_fp, blst_p1};

use super::fp_vector::{FpVector, Kernel, Words, fp_invert, fp_mul, fp_sqr};
use super::{FP_ONE_MONT, fp_is_zero};

/// An `Fp` element per lane, as eight 52-bit limbs.
type Fe<S> = [<S as Lanes>::V; 8];

const LIMB_MASK: u64 = (1 << 52) - 1;

/// The base-field modulus `p` in 52-bit limbs.
const P: [u64; 8] = [
    0xe_ffff_ffff_aaab,
    0xf_eb15_3fff_fb9f,
    0x6_b0f6_241e_abff,
    0x1_2bf6_730d_2a0f,
    0x7_6477_4b84_f385,
    0x1_ba7b_6434_bacd,
    0x1_ea39_7fe6_9a4b,
    0x1a011,
];

/// `-p^-1 mod 2^52`.
const P_INV: u64 = 0x3_fffc_fffc_fffd;

/// `2^416 mod p`: one in Montgomery form.
const ONE: [u64; 8] = [
    0x6_480e_a8e9_b9af,
    0x6_5766_c8fe_444f,
    0x8_b540_fea9_6f7d,
    0x3_b2ee_82ef_d422,
    0xa_6723_e5f0_ade5,
    0xf_f6eb_6fdd_4230,
    0xe_06ef_23c2_4a25,
    0x14c8e,
];

/// `k * p` in clean limbs.
const fn multiple(k: u64) -> [u64; 8] {
    let mut out = [0u64; 8];
    let mut carry = 0u64;
    let mut i = 0;
    while i < 8 {
        let v = P[i] * k + carry;
        out[i] = if i < 7 { v & LIMB_MASK } else { v };
        carry = v >> 52;
        i += 1;
    }
    out
}

/// `k * p` with every limb but the top one at least `2^54 - 4`, so up to four
/// clean limbs can be subtracted from each without a borrow.
const fn bias(k: u64) -> [u64; 8] {
    let mut out = multiple(k);
    let mut i = 0;
    while i < 7 {
        out[i] += 4 << 52;
        out[i + 1] -= 4;
        i += 1;
    }
    out
}

const TWO_P: [u64; 8] = multiple(2);
const BIAS_3P: [u64; 8] = bias(3);
const BIAS_4P: [u64; 8] = bias(4);
const BIAS_5P: [u64; 8] = bias(5);
const BIAS_16P: [u64; 8] = bias(16);
const BIAS_32P: [u64; 8] = bias(32);

/// `floor(k * p / 2^364) + 1`: a value whose top limb reaches this is at least
/// `k * p`.
const REACHES_2P: u64 = multiple(2)[7] + 1;
const REACHES_4P: u64 = multiple(4)[7] + 1;

/// `2p` in packed words.
const TWO_P_WORDS: Words = [
    0x73fd_ffff_ffff_5556,
    0x3d57_fffd_62a7_ffff,
    0xce61_a541_ed61_ec48,
    0xc8ee_9709_e70a_257e,
    0x9637_4f6c_8697_59ae,
    0x3402_23d4_72ff_cd34,
];

// Factors that move an element between Montgomery forms when `blst` multiplies
// by them.

/// `2^416 mod p`: from `R = 2^384` to `R = 2^416`.
const FROM_BLST: blst_fp = blst_fp {
    l: [
        0x44f6_480e_a8e9_b9af,
        0xa96f_7d65_766c_8fe4,
        0xe82e_fd42_28b5_40fe,
        0x6723_e5f0_ade5_3b2e,
        0x25ff_6eb6_fdd4_230a,
        0x14c8_ee06_ef23_c24a,
    ],
};

/// `2^352`: from `R = 2^416` to `R = 2^384`.
const TO_BLST: blst_fp = blst_fp {
    l: [0, 0, 0, 0, 0, 1 << 32],
};

/// `2^448 mod p`: restores `R = 2^416` form after inverting such an element as
/// if it were in `R = 2^384` form.
const INVERTED: blst_fp = blst_fp {
    l: [
        0x42b7_fde3_7dba_9366,
        0x7784_894e_2752_5bc3,
        0xb2b9_1b9d_c1f5_b1e9,
        0x206f_497d_fcaf_b872,
        0x5941_37cc_89a9_b0bb,
        0x0411_cd9d_20d7_e399,
    ],
};

/// Vectors of 64-bit integers with 52-bit multiply-add.
///
/// A value of an implementing type proves that the CPU supports it, which is
/// what makes the methods safe.
pub(super) trait Lanes: Copy + Send + Sync + 'static {
    const LANES: usize;
    type V: Copy;

    /// Compile `kernel` for `f` with this instruction set enabled and run it.
    fn run<K: Kernel>(f: Simd<Self>, kernel: K) -> K::Out;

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
    fn load(self, src: &[u64; 8]) -> Self::V;
    /// Load `LANES * 8` values.
    fn load_fe(self, src: &[u64]) -> Fe<Self>;
    /// Store `LANES * 8` values.
    fn store_fe(self, v: &Fe<Self>, dst: &mut [u64]);

    /// Transpose the first `LANES` elements into one vector per word.
    fn gather(self, src: &[&Words; 8]) -> [Self::V; 6];
    /// Inverse of [`Lanes::gather`].
    fn scatter(self, v: &[Self::V; 6], dst: &mut [Words; 8]);
}

/// AVX2 with VEX-encoded IFMA: Intel Arrow Lake, Lunar Lake and later.
#[derive(Clone, Copy, Debug)]
pub(super) struct AvxIfma(());

/// AVX-512 IFMA: Intel Ice Lake and later servers, AMD Zen 4 and later.
#[derive(Clone, Copy, Debug)]
pub(super) struct Avx512Ifma(());

/// The [`FpVector`] of the vectors of `S`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Simd<S>(S);

impl Simd<AvxIfma> {
    pub(super) fn detect() -> Option<Self> {
        (std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("avxifma"))
        .then_some(Self(AvxIfma(())))
    }
}

impl Simd<Avx512Ifma> {
    pub(super) fn detect() -> Option<Self> {
        (std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512ifma"))
        .then_some(Self(Avx512Ifma(())))
    }
}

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

/// Transpose words `0..4` and `4..6` of four elements.
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline(always)]
unsafe fn gather4(src: [&Words; 4]) -> [__m256i; 6] {
    // SAFETY: each source has six words, so the 4-word load at 0 and the
    // 2-word load at 4 stay inside it. The caller guarantees AVX2.
    unsafe {
        let [a, b, c, d] = [
            _mm256_loadu_si256(src[0].as_ptr().cast()),
            _mm256_loadu_si256(src[1].as_ptr().cast()),
            _mm256_loadu_si256(src[2].as_ptr().cast()),
            _mm256_loadu_si256(src[3].as_ptr().cast()),
        ];
        let ab_lo = _mm256_unpacklo_epi64(a, b);
        let ab_hi = _mm256_unpackhi_epi64(a, b);
        let cd_lo = _mm256_unpacklo_epi64(c, d);
        let cd_hi = _mm256_unpackhi_epi64(c, d);
        let ac = _mm256_set_m128i(
            _mm_loadu_si128(src[2].as_ptr().add(4).cast()),
            _mm_loadu_si128(src[0].as_ptr().add(4).cast()),
        );
        let bd = _mm256_set_m128i(
            _mm_loadu_si128(src[3].as_ptr().add(4).cast()),
            _mm_loadu_si128(src[1].as_ptr().add(4).cast()),
        );
        [
            _mm256_permute2x128_si256::<0x20>(ab_lo, cd_lo),
            _mm256_permute2x128_si256::<0x20>(ab_hi, cd_hi),
            _mm256_permute2x128_si256::<0x31>(ab_lo, cd_lo),
            _mm256_permute2x128_si256::<0x31>(ab_hi, cd_hi),
            _mm256_unpacklo_epi64(ac, bd),
            _mm256_unpackhi_epi64(ac, bd),
        ]
    }
}

/// Inverse of [`gather4`].
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline(always)]
unsafe fn scatter4(v: [__m256i; 6], dst: &mut [Words; 4]) {
    // SAFETY: each destination has six words, so the 4-word store at 0 and the
    // 2-word store at 4 stay inside it. The caller guarantees AVX2.
    unsafe {
        let lo01 = _mm256_unpacklo_epi64(v[0], v[1]);
        let hi01 = _mm256_unpackhi_epi64(v[0], v[1]);
        let lo23 = _mm256_unpacklo_epi64(v[2], v[3]);
        let hi23 = _mm256_unpackhi_epi64(v[2], v[3]);
        let lo45 = _mm256_unpacklo_epi64(v[4], v[5]);
        let hi45 = _mm256_unpackhi_epi64(v[4], v[5]);
        let rows = [
            _mm256_permute2x128_si256::<0x20>(lo01, lo23),
            _mm256_permute2x128_si256::<0x20>(hi01, hi23),
            _mm256_permute2x128_si256::<0x31>(lo01, lo23),
            _mm256_permute2x128_si256::<0x31>(hi01, hi23),
        ];
        let tails = [
            _mm256_castsi256_si128(lo45),
            _mm256_castsi256_si128(hi45),
            _mm256_extracti128_si256::<1>(lo45),
            _mm256_extracti128_si256::<1>(hi45),
        ];
        let mut i = 0;
        while i < 4 {
            let out = dst[i].as_mut_ptr();
            _mm256_storeu_si256(out.cast(), rows[i]);
            _mm_storeu_si128(out.add(4).cast(), tails[i]);
            i += 1;
        }
    }
}

impl Lanes for AvxIfma {
    const LANES: usize = 4;
    type V = __m256i;

    #[inline(always)]
    fn run<K: Kernel>(f: Simd<Self>, kernel: K) -> K::Out {
        #[target_feature(enable = "avx2,avxifma")]
        fn enabled<K: Kernel>(f: Simd<AvxIfma>, kernel: K) -> K::Out {
            kernel.run(f)
        }
        // SAFETY: the token in `f` is only constructed after detecting both
        // features.
        unsafe { enabled(f, kernel) }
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
    fn load(self, src: &[u64; 8]) -> __m256i {
        // SAFETY: `src` has at least four values; `self` proves AVX2.
        unsafe { _mm256_loadu_si256(src.as_ptr().cast()) }
    }

    #[inline(always)]
    fn load_fe(self, src: &[u64]) -> Fe<Self> {
        assert!(src.len() >= 32);
        let mut out = [self.splat(0); 8];
        let mut i = 0;
        while i < 8 {
            // SAFETY: `4 * i + 4 <= 32 <= src.len()`; `self` proves AVX2.
            out[i] =
                unsafe { _mm256_loadu_si256(src.as_ptr().add(4 * i).cast()) };
            i += 1;
        }
        out
    }

    #[inline(always)]
    fn store_fe(self, v: &Fe<Self>, dst: &mut [u64]) {
        assert!(dst.len() >= 32);
        let mut i = 0;
        while i < 8 {
            // SAFETY: `4 * i + 4 <= 32 <= dst.len()`; `self` proves AVX2.
            unsafe {
                _mm256_storeu_si256(dst.as_mut_ptr().add(4 * i).cast(), v[i]);
            }
            i += 1;
        }
    }

    #[inline(always)]
    fn gather(self, src: &[&Words; 8]) -> [__m256i; 6] {
        // SAFETY: `self` proves AVX2.
        unsafe { gather4([src[0], src[1], src[2], src[3]]) }
    }

    #[inline(always)]
    fn scatter(self, v: &[__m256i; 6], dst: &mut [Words; 8]) {
        let (dst, _) = dst.split_first_chunk_mut::<4>().expect("eight slots");
        // SAFETY: `self` proves AVX2.
        unsafe { scatter4(*v, dst) }
    }
}

impl Lanes for Avx512Ifma {
    const LANES: usize = 8;
    type V = __m512i;

    #[inline(always)]
    fn run<K: Kernel>(f: Simd<Self>, kernel: K) -> K::Out {
        #[target_feature(enable = "avx2,avx512f,avx512ifma")]
        fn enabled<K: Kernel>(f: Simd<Avx512Ifma>, kernel: K) -> K::Out {
            kernel.run(f)
        }
        // SAFETY: the token in `f` is only constructed after detecting the
        // features.
        unsafe { enabled(f, kernel) }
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
    fn load(self, src: &[u64; 8]) -> __m512i {
        // SAFETY: `src` has eight values; `self` proves AVX-512F.
        unsafe { _mm512_loadu_si512(src.as_ptr().cast()) }
    }

    #[inline(always)]
    fn load_fe(self, src: &[u64]) -> Fe<Self> {
        assert!(src.len() >= 64);
        let mut out = [self.splat(0); 8];
        let mut i = 0;
        while i < 8 {
            // SAFETY: `8 * i + 8 <= 64 <= src.len()`; `self` proves AVX-512F.
            out[i] =
                unsafe { _mm512_loadu_si512(src.as_ptr().add(8 * i).cast()) };
            i += 1;
        }
        out
    }

    #[inline(always)]
    fn store_fe(self, v: &Fe<Self>, dst: &mut [u64]) {
        assert!(dst.len() >= 64);
        let mut i = 0;
        while i < 8 {
            // SAFETY: `8 * i + 8 <= 64 <= dst.len()`; `self` proves AVX-512F.
            unsafe {
                _mm512_storeu_si512(dst.as_mut_ptr().add(8 * i).cast(), v[i]);
            }
            i += 1;
        }
    }

    #[inline(always)]
    fn gather(self, src: &[&Words; 8]) -> [__m512i; 6] {
        // SAFETY: `self` proves AVX2 and AVX-512F.
        unsafe {
            let lo = gather4([src[0], src[1], src[2], src[3]]);
            let hi = gather4([src[4], src[5], src[6], src[7]]);
            let mut out = [_mm512_setzero_si512(); 6];
            let mut i = 0;
            while i < 6 {
                out[i] = _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(lo[i]),
                    hi[i],
                );
                i += 1;
            }
            out
        }
    }

    #[inline(always)]
    fn scatter(self, v: &[__m512i; 6], dst: &mut [Words; 8]) {
        let (halves, _) = dst.as_chunks_mut::<4>();
        // SAFETY: `self` proves AVX2 and AVX-512F.
        unsafe {
            let mut lo = [_mm256_setzero_si256(); 6];
            let mut hi = [_mm256_setzero_si256(); 6];
            let mut i = 0;
            while i < 6 {
                lo[i] = _mm512_castsi512_si256(v[i]);
                hi[i] = _mm512_extracti64x4_epi64::<1>(v[i]);
                i += 1;
            }
            scatter4(lo, &mut halves[0]);
            scatter4(hi, &mut halves[1]);
        }
    }
}

#[inline(always)]
fn splat_fe<S: Lanes>(s: S, x: &[u64; 8]) -> Fe<S> {
    let mut out = [s.splat(0); 8];
    let mut i = 0;
    while i < 8 {
        out[i] = s.splat(x[i]);
        i += 1;
    }
    out
}

/// Propagate carries so every limb is clean. The value must be non-negative.
#[inline(always)]
fn carry<S: Lanes>(s: S, mut t: Fe<S>) -> Fe<S> {
    let mask = s.splat(LIMB_MASK);
    let mut i = 0;
    while i < 7 {
        t[i + 1] = s.add(t[i + 1], s.shr(t[i], 52));
        t[i] = s.and(t[i], mask);
        i += 1;
    }
    t
}

/// One round of Montgomery multiplication: `t = (t + a * bi + q * p) / 2^52`.
#[inline(always)]
fn mul_round<S: Lanes>(
    s: S,
    t: &Fe<S>,
    a: &Fe<S>,
    bi: S::V,
    p: &Fe<S>,
) -> Fe<S> {
    let zero = s.splat(0);
    let t0 = s.madd_lo(t[0], a[0], bi);
    let q = s.madd_lo(zero, t0, s.splat(P_INV));
    let mut out = [zero; 8];
    // The low 52 bits of this limb cancel; the rest moves up.
    out[0] = s.add(t[1], s.shr(s.madd_lo(t0, q, p[0]), 52));
    let mut j = 1;
    while j < 7 {
        out[j] = t[j + 1];
        j += 1;
    }
    let mut j = 0;
    while j < 7 {
        out[j] = s.madd_lo(out[j], a[j + 1], bi);
        out[j] = s.madd_lo(out[j], q, p[j + 1]);
        out[j] = s.madd_hi(out[j], a[j], bi);
        out[j] = s.madd_hi(out[j], q, p[j]);
        j += 1;
    }
    out[7] = s.madd_hi(s.madd_hi(zero, a[7], bi), q, p[7]);
    out
}

/// Montgomery product with limbs below `2^58` instead of clean ones.
#[inline(always)]
fn mul_unclean<S: Lanes>(s: S, a: &Fe<S>, b: &Fe<S>) -> Fe<S> {
    let p = splat_fe(s, &P);
    let t = [s.splat(0); 8];
    let t = mul_round(s, &t, a, b[0], &p);
    let t = mul_round(s, &t, a, b[1], &p);
    let t = mul_round(s, &t, a, b[2], &p);
    let t = mul_round(s, &t, a, b[3], &p);
    let t = mul_round(s, &t, a, b[4], &p);
    let t = mul_round(s, &t, a, b[5], &p);
    let t = mul_round(s, &t, a, b[6], &p);
    mul_round(s, &t, a, b[7], &p)
}

/// Montgomery square with limbs below `2^58` instead of clean ones.
///
/// Adds the doubled cross products of row `i` just before reduction needs
/// them, which saves 56 of the 128 products of the operand scan.
#[inline(always)]
fn sqr_unclean<S: Lanes>(s: S, a: &Fe<S>) -> Fe<S> {
    let zero = s.splat(0);
    let mut wide = [zero; 16];
    let mut i = 0;
    while i < 8 {
        let mut j = i + 1;
        while j < 8 {
            wide[i + j] = s.madd_lo(wide[i + j], a[i], a[j]);
            wide[i + j + 1] = s.madd_hi(wide[i + j + 1], a[i], a[j]);
            j += 1;
        }
        i += 1;
    }
    let mut i = 0;
    while i < 8 {
        let (lo, hi) = (2 * i, 2 * i + 1);
        wide[lo] = s.madd_lo(s.add(wide[lo], wide[lo]), a[i], a[i]);
        wide[hi] = s.madd_hi(s.add(wide[hi], wide[hi]), a[i], a[i]);
        i += 1;
    }

    let mut i = 0;
    while i < 8 {
        let q = s.madd_lo(zero, wide[i], s.splat(P_INV));
        let low = s.madd_lo(wide[i], q, s.splat(P[0]));
        wide[i + 1] = s.add(wide[i + 1], s.shr(low, 52));
        let mut j = 0;
        while j < 7 {
            let acc = s.madd_hi(wide[i + j + 1], q, s.splat(P[j]));
            wide[i + j + 1] = s.madd_lo(acc, q, s.splat(P[j + 1]));
            j += 1;
        }
        wide[i + 8] = s.madd_hi(wide[i + 8], q, s.splat(P[7]));
        i += 1;
    }
    let mut out = [zero; 8];
    let mut i = 0;
    while i < 8 {
        out[i] = wide[i + 8];
        i += 1;
    }
    out
}

/// Montgomery product `a * b / 2^416 mod p`, below `p + 2^-20 * p`.
#[inline(always)]
fn mul<S: Lanes>(s: S, a: &Fe<S>, b: &Fe<S>) -> Fe<S> {
    carry(s, mul_unclean(s, a, b))
}

/// Montgomery square, below `p + 2^-20 * p`.
#[inline(always)]
fn sqr<S: Lanes>(s: S, a: &Fe<S>) -> Fe<S> {
    carry(s, sqr_unclean(s, a))
}

/// Subtract `0`, `2p` or `4p` from an unclean non-negative value below `6p` so
/// the result is below `2p + 2^365`.
#[inline(always)]
fn reduce_below_6p<S: Lanes>(s: S, t: Fe<S>) -> Fe<S> {
    // `top` underestimates `t / 2^364` by at most one, so `2p` is subtracted
    // only from values that reach it.
    let top = s.add(t[7], s.shr(t[6], 52));
    let over_2p = s.gt(top, s.splat(REACHES_2P - 1));
    let over_4p = s.gt(top, s.splat(REACHES_4P - 1));
    let mut out = t;
    let mut i = 0;
    while i < 8 {
        // Lend `2^53` from each limb to the one below so no limb underflows.
        // `lend` nets to zero over the whole value.
        let lend = match i {
            0 => 2 << 52,
            7 => 0,
            _ => (2 << 52) - 2,
        };
        let two_p = s.splat(TWO_P[i]);
        let excess = s.add(s.and(over_2p, two_p), s.and(over_4p, two_p));
        out[i] = s.sub(s.add(t[i], s.splat(lend)), excess);
        if i == 7 {
            out[i] = s.sub(out[i], s.splat(2));
        }
        i += 1;
    }
    carry(s, out)
}

/// `a - b` for clean inputs with `b` below the multiple of `p` in `bias`.
#[inline(always)]
fn sub_biased<S: Lanes>(s: S, a: &Fe<S>, b: &Fe<S>, bias: &[u64; 8]) -> Fe<S> {
    let mut out = *a;
    let mut i = 0;
    while i < 8 {
        out[i] = s.sub(s.add(a[i], s.splat(bias[i])), b[i]);
        i += 1;
    }
    carry(s, out)
}

/// `a - b` for clean inputs with `b` below `3p`.
#[inline(always)]
fn sub<S: Lanes>(s: S, a: &Fe<S>, b: &Fe<S>) -> Fe<S> {
    sub_biased(s, a, b, &BIAS_3P)
}

/// `a * 2^bits` in clean limbs, for a small `bits`.
#[inline(always)]
fn shl<S: Lanes>(s: S, a: &Fe<S>, bits: i64) -> Fe<S> {
    let mut out = *a;
    let mut i = 0;
    while i < 8 {
        out[i] = s.shl(a[i], bits);
        i += 1;
    }
    carry(s, out)
}

#[inline(always)]
fn add<S: Lanes>(s: S, a: &Fe<S>, b: &Fe<S>) -> Fe<S> {
    let mut out = *a;
    let mut i = 0;
    while i < 8 {
        out[i] = s.add(a[i], b[i]);
        i += 1;
    }
    carry(s, out)
}

/// `a * b - c - d` for clean `c` and `d` with `c + d` below `4p`.
#[inline(always)]
fn mul_sub_sub<S: Lanes>(
    s: S,
    a: &Fe<S>,
    b: &Fe<S>,
    c: &Fe<S>,
    d: &Fe<S>,
) -> Fe<S> {
    let mut t = mul_unclean(s, a, b);
    let mut i = 0;
    while i < 8 {
        t[i] = s.sub(s.add(t[i], s.splat(BIAS_4P[i])), s.add(c[i], d[i]));
        i += 1;
    }
    carry(s, t)
}

/// Limb-wise `y` or `-y`. Limbs of a negated value are negative.
#[inline(always)]
fn apply_sign<S: Lanes>(s: S, y: &Fe<S>, negate: S::V) -> Fe<S> {
    let mut out = *y;
    let mut i = 0;
    while i < 8 {
        out[i] = s.sub(s.xor(y[i], negate), negate);
        i += 1;
    }
    out
}

/// `(y2 - y1) * inv_dx`. Coordinates `y1` and `y2` may be negated limb-wise.
#[inline(always)]
fn slope<S: Lanes>(s: S, y1: &Fe<S>, y2: &Fe<S>, inv_dx: &Fe<S>) -> Fe<S> {
    let mut dy = *y1;
    let mut i = 0;
    while i < 8 {
        dy[i] = s.sub(s.add(y2[i], s.splat(BIAS_5P[i])), y1[i]);
        i += 1;
    }
    mul(s, &carry(s, dy), inv_dx)
}

/// The coordinates of the sum of two points on a line with slope `m`.
///
/// `y1` may be negated limb-wise if it is a product.
#[inline(always)]
fn chord<S: Lanes>(
    s: S,
    m: &Fe<S>,
    x1: &Fe<S>,
    y1: &Fe<S>,
    x2: &Fe<S>,
) -> (Fe<S>, Fe<S>) {
    let mut x3 = sqr_unclean(s, m);
    let mut i = 0;
    while i < 8 {
        let both = s.add(x1[i], x2[i]);
        x3[i] = s.sub(s.add(x3[i], s.splat(BIAS_5P[i])), both);
        i += 1;
    }
    let x3 = reduce_below_6p(s, x3);

    let mut y3 = mul_unclean(s, m, &sub(s, x1, &x3));
    let mut i = 0;
    while i < 8 {
        y3[i] = s.sub(s.add(y3[i], s.splat(BIAS_3P[i])), y1[i]);
        i += 1;
    }
    (x3, reduce_below_6p(s, y3))
}

/// Unpack the first `LANES` elements into clean limbs.
#[inline(always)]
fn unpack<S: Lanes>(s: S, src: &[&Words; 8]) -> Fe<S> {
    let w = s.gather(src);
    let mask = s.splat(LIMB_MASK);
    [
        s.and(w[0], mask),
        s.and(s.or(s.shr(w[0], 52), s.shl(w[1], 12)), mask),
        s.and(s.or(s.shr(w[1], 40), s.shl(w[2], 24)), mask),
        s.and(s.or(s.shr(w[2], 28), s.shl(w[3], 36)), mask),
        s.and(s.or(s.shr(w[3], 16), s.shl(w[4], 48)), mask),
        s.and(s.shr(w[4], 4), mask),
        s.and(s.or(s.shr(w[4], 56), s.shl(w[5], 8)), mask),
        s.shr(w[5], 44),
    ]
}

/// Pack clean limbs of values below `2^384`.
#[inline(always)]
fn pack<S: Lanes>(s: S, l: &Fe<S>, dst: &mut [Words; 8]) {
    let w = [
        s.or(l[0], s.shl(l[1], 52)),
        s.or(s.shr(l[1], 12), s.shl(l[2], 40)),
        s.or(s.shr(l[2], 24), s.shl(l[3], 28)),
        s.or(s.shr(l[3], 36), s.shl(l[4], 16)),
        s.or(s.or(s.shr(l[4], 48), s.shl(l[5], 4)), s.shl(l[6], 56)),
        s.or(s.shr(l[6], 8), s.shl(l[7], 44)),
    ];
    s.scatter(&w, dst);
}

/// Unpack `y`, negating the lanes set in `signs` limb-wise.
#[inline(always)]
fn unpack_signed<S: Lanes>(s: S, src: &[&Words; 8], signs: &[u64; 8]) -> Fe<S> {
    apply_sign(s, &unpack(s, src), s.load(signs))
}

/// A point per lane in homogeneous coordinates `(X : Y : Z)`.
#[derive(Clone, Copy)]
pub(super) struct Proj<S: Lanes> {
    x: Fe<S>,
    y: Fe<S>,
    z: Fe<S>,
}

#[inline(always)]
fn select_fe<S: Lanes>(s: S, mask: S::V, a: &Fe<S>, b: &Fe<S>) -> Fe<S> {
    let mut out = *a;
    let mut i = 0;
    while i < 8 {
        out[i] = s.select(mask, a[i], b[i]);
        i += 1;
    }
    out
}

/// `3a` in clean limbs.
#[inline(always)]
fn triple<S: Lanes>(s: S, a: &Fe<S>) -> Fe<S> {
    let mut out = *a;
    let mut i = 0;
    while i < 8 {
        out[i] = s.add(s.add(a[i], a[i]), a[i]);
        i += 1;
    }
    carry(s, out)
}

/// `12a` in clean limbs: `3b` for the curve constant `b = 4`.
#[inline(always)]
fn mul_3b<S: Lanes>(s: S, a: &Fe<S>) -> Fe<S> {
    let mut out = *a;
    let mut i = 0;
    while i < 8 {
        out[i] = s.add(s.shl(a[i], 3), s.shl(a[i], 2));
        i += 1;
    }
    carry(s, out)
}

impl<S: Lanes> Proj<S> {
    /// The point at infinity `(0 : 1 : 0)`.
    #[inline(always)]
    fn infinity(s: S) -> Self {
        let zero = [s.splat(0); 8];
        Self {
            x: zero,
            y: splat_fe(s, &ONE),
            z: zero,
        }
    }

    /// The shared tail of the complete formulas for `a = 0`: algorithms 7 and
    /// 8 of Renes, Costello and Batina, <https://eprint.iacr.org/2015/1060>.
    ///
    /// `xx`, `yy`, `zz` are the coordinate products and `xy`, `yz`, `xz` the
    /// sums of crossed products. Every output is below `5p`.
    #[inline(always)]
    fn finish_add(
        s: S,
        xx: &Fe<S>,
        yy: &Fe<S>,
        zz: &Fe<S>,
        xy: &Fe<S>,
        yz: &Fe<S>,
        xz: &Fe<S>,
    ) -> Self {
        let xx3 = triple(s, xx);
        let bzz = mul_3b(s, zz);
        let sum = add(s, yy, &bzz);
        let diff = sub_biased(s, yy, &bzz, &BIAS_32P);
        let bxz = mul_3b(s, xz);
        Self {
            x: sub(s, &mul(s, xy, &diff), &mul(s, yz, &bxz)),
            y: add(s, &mul(s, &diff, &sum), &mul(s, &bxz, &xx3)),
            z: add(s, &mul(s, &sum, yz), &mul(s, &xx3, xy)),
        }
    }

    /// Complete addition in 12 multiplications, for coordinates below `5p`.
    #[inline(always)]
    fn add(s: S, a: &Self, b: &Self) -> Self {
        let xx = mul(s, &a.x, &b.x);
        let yy = mul(s, &a.y, &b.y);
        let zz = mul(s, &a.z, &b.z);
        let xy =
            mul_sub_sub(s, &add(s, &a.x, &a.y), &add(s, &b.x, &b.y), &xx, &yy);
        let yz =
            mul_sub_sub(s, &add(s, &a.y, &a.z), &add(s, &b.y, &b.z), &yy, &zz);
        let xz =
            mul_sub_sub(s, &add(s, &a.x, &a.z), &add(s, &b.x, &b.z), &xx, &zz);
        Self::finish_add(s, &xx, &yy, &zz, &xy, &yz, &xz)
    }

    /// Complete mixed addition in 11 multiplications. `(x, y)` must not be the
    /// point at infinity.
    #[inline(always)]
    fn add_affine(s: S, a: &Self, x: &Fe<S>, y: &Fe<S>) -> Self {
        let xx = mul(s, &a.x, x);
        let yy = mul(s, &a.y, y);
        let xy = mul_sub_sub(s, &add(s, &a.x, &a.y), &add(s, x, y), &xx, &yy);
        let yz = add(s, &mul(s, y, &a.z), &a.y);
        let xz = add(s, &mul(s, x, &a.z), &a.x);
        Self::finish_add(s, &xx, &yy, &a.z, &xy, &yz, &xz)
    }

    #[inline(always)]
    fn select(s: S, mask: S::V, a: &Self, b: &Self) -> Self {
        Self {
            x: select_fe(s, mask, &a.x, &b.x),
            y: select_fe(s, mask, &a.y, &b.y),
            z: select_fe(s, mask, &a.z, &b.z),
        }
    }
}

/// Double a finite Jacobian point `(X / Z^2, Y / Z^3)` in seven
/// multiplications. Coordinates are below `18p` before and after.
#[inline(always)]
fn double_jacobian<S: Lanes>(s: S, p: &Proj<S>) -> Proj<S> {
    let xx = sqr(s, &p.x);
    let yy = sqr(s, &p.y);
    let y4_8 = shl(s, &sqr(s, &yy), 3);
    let d = shl(s, &mul(s, &p.x, &yy), 2);
    let e = triple(s, &xx);
    let x = sub_biased(s, &sqr(s, &e), &shl(s, &d, 1), &BIAS_16P);
    let slope_part = mul(s, &e, &sub_biased(s, &d, &x, &BIAS_32P));
    Proj {
        x,
        y: sub_biased(s, &slope_part, &y4_8, &BIAS_16P),
        z: mul(s, &shl(s, &p.y, 1), &p.z),
    }
}

/// Store each lane and view it as a `blst` element.
#[inline(always)]
fn to_lanes<S: Lanes>(s: S, v: &Fe<S>) -> [blst_fp; 8] {
    let mut words = [[0u64; 6]; 8];
    pack(s, v, &mut words);
    words.map(|l| blst_fp { l })
}

#[inline(always)]
fn from_lanes<S: Lanes>(s: S, v: &[blst_fp; 8]) -> Fe<S> {
    let refs: [&Words; 8] = [
        &v[0].l, &v[1].l, &v[2].l, &v[3].l, &v[4].l, &v[5].l, &v[6].l, &v[7].l,
    ];
    unpack(s, &refs)
}

/// Invert the first `lanes` elements of both arrays, or return `false` if one
/// is zero.
#[inline(never)]
fn invert_lanes(v: &mut [[blst_fp; 8]; 2], lanes: usize) -> bool {
    let mut prefix = [[FP_ONE_MONT; 8]; 2];
    let mut product = FP_ONE_MONT;
    for c in 0..2 {
        for l in 0..lanes {
            prefix[c][l] = product;
            product = fp_mul(&v[c][l], &product);
        }
    }
    if fp_is_zero(&product) {
        return false;
    }
    let mut inverse = fp_mul(&fp_invert(&product), &INVERTED);
    for c in (0..2).rev() {
        for l in (0..lanes).rev() {
            let out = fp_mul(&inverse, &prefix[c][l]);
            inverse = fp_mul(&v[c][l], &inverse);
            v[c][l] = out;
        }
    }
    true
}

impl<S: Lanes> FpVector for Simd<S> {
    const LANES: usize = S::LANES;
    const SAVED: usize = 8 * S::LANES;
    type El = Fe<S>;
    type Sum = Proj<S>;

    #[inline(always)]
    fn run<K: Kernel>(self, kernel: K) -> K::Out {
        S::run(self, kernel)
    }

    #[inline(always)]
    fn import(x: &blst_fp) -> Words {
        fp_mul(x, &FROM_BLST).l
    }

    #[inline(always)]
    fn export(x: &Words) -> blst_fp {
        fp_mul(&blst_fp { l: *x }, &TO_BLST)
    }

    #[inline(always)]
    fn negate(x: &mut Words) {
        let mut borrow = false;
        for (x, m) in x.iter_mut().zip(TWO_P_WORDS) {
            let (d, b1) = m.overflowing_sub(*x);
            let (d, b2) = d.overflowing_sub(u64::from(borrow));
            *x = d;
            borrow = b1 | b2;
        }
    }

    #[inline(always)]
    fn one(self) -> Fe<S> {
        splat_fe(self.0, &ONE)
    }

    #[inline(always)]
    fn mul(self, a: &Fe<S>, b: &Fe<S>) -> Fe<S> {
        mul(self.0, a, b)
    }

    #[inline(always)]
    fn sqr(self, a: &Fe<S>) -> Fe<S> {
        sqr(self.0, a)
    }

    #[inline(always)]
    fn add(self, a: &Fe<S>, b: &Fe<S>) -> Fe<S> {
        add(self.0, a, b)
    }

    #[inline(always)]
    fn sub(self, a: &Fe<S>, b: &Fe<S>) -> Fe<S> {
        sub(self.0, a, b)
    }

    #[inline(always)]
    fn neg(self, a: &Fe<S>) -> Fe<S> {
        sub(self.0, &[self.0.splat(0); 8], a)
    }

    #[inline(always)]
    fn triple(self, a: &Fe<S>) -> Fe<S> {
        triple(self.0, a)
    }

    #[inline(always)]
    fn slope(self, y1: &Fe<S>, y2: &Fe<S>, inv_dx: &Fe<S>) -> Fe<S> {
        slope(self.0, y1, y2, inv_dx)
    }

    #[inline(always)]
    fn chord(
        self,
        slope: &Fe<S>,
        x1: &Fe<S>,
        y1: &Fe<S>,
        x2: &Fe<S>,
    ) -> (Fe<S>, Fe<S>) {
        chord(self.0, slope, x1, y1, x2)
    }

    #[inline(always)]
    fn invert(self, v: &mut [Fe<S>; 2]) -> bool {
        let mut lanes = [to_lanes(self.0, &v[0]), to_lanes(self.0, &v[1])];
        let invertible = invert_lanes(&mut lanes, S::LANES);
        *v = [from_lanes(self.0, &lanes[0]), from_lanes(self.0, &lanes[1])];
        invertible
    }

    #[inline(always)]
    fn load(self, src: &[&Words; 8]) -> Fe<S> {
        unpack(self.0, src)
    }

    #[inline(always)]
    fn load_signed(self, src: &[&Words; 8], signs: &[u64; 8]) -> Fe<S> {
        unpack_signed(self.0, src, signs)
    }

    #[inline(always)]
    fn store(self, v: &Fe<S>, dst: &mut [Words; 8]) {
        pack(self.0, v, dst);
    }

    #[inline(always)]
    fn save(self, v: &Fe<S>, dst: &mut [u64]) {
        self.0.store_fe(v, dst);
    }

    #[inline(always)]
    fn restore(self, src: &[u64]) -> Fe<S> {
        self.0.load_fe(src)
    }

    #[inline(always)]
    fn double_n(self, x: &Fe<S>, y: &Fe<S>, n: usize) -> [Fe<S>; 3] {
        let mut p = Proj {
            x: *x,
            y: *y,
            z: self.one(),
        };
        let mut i = 0;
        while i < n {
            p = double_jacobian(self.0, &p);
            i += 1;
        }
        [p.x, p.y, p.z]
    }

    #[inline(always)]
    fn infinity(self) -> Proj<S> {
        Proj::infinity(self.0)
    }

    #[inline(always)]
    fn sum_add(self, a: &Proj<S>, b: &Proj<S>) -> Proj<S> {
        Proj::add(self.0, a, b)
    }

    #[inline(always)]
    fn sum_add_affine(
        self,
        a: &Proj<S>,
        x: &Fe<S>,
        y: &Fe<S>,
        present: &[u64; 8],
    ) -> Proj<S> {
        let sum = Proj::add_affine(self.0, a, x, y);
        Proj::select(self.0, self.0.load(present), &sum, a)
    }

    #[inline(always)]
    fn sum_export(self, a: &Proj<S>) -> [blst_p1; 8] {
        let coords = [
            to_lanes(self.0, &a.x),
            to_lanes(self.0, &a.y),
            to_lanes(self.0, &a.z),
        ];
        let mut out = [blst_p1::default(); 8];
        let mut l = 0;
        while l < S::LANES {
            out[l] = to_jacobian([coords[0][l], coords[1][l], coords[2][l]]);
            l += 1;
        }
        out
    }
}

/// `(X : Y : Z)` in `R = 2^416` form to the `blst` point `(XZ, YZ^2, Z)`.
#[inline(never)]
fn to_jacobian(coords: [blst_fp; 3]) -> blst_p1 {
    let [x, y, z] = coords.map(|c| fp_mul(&c, &TO_BLST));
    blst_p1 {
        x: fp_mul(&x, &z),
        y: fp_mul(&y, &fp_sqr(&z)),
        z,
    }
}
