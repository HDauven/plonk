// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! Fast BLS12-381 scalar field (`Fr`) arithmetic using inline `x86_64`
//! ADX/BMI2 (`mulx`/`adcx`/`adox`) CIOS Montgomery multiplication.
//!
//! Representation matches `dusk_bls12_381::BlsScalar` bit-for-bit: four
//! little-endian `u64` limbs in Montgomery form (`a * 2^256 mod r`), canonical
//! in `[0, r)`.

// Without `std`, only witnesses use this module.
#![cfg_attr(not(feature = "std"), allow(dead_code))]

use alloc::vec::Vec;

use dusk_bls12_381::BlsScalar;

/// BLS12-381 scalar field modulus `r`:
/// `0x73eda753299d7d483339d80809a1d80553bda402fffe5bfeffffffff00000001`.
pub(crate) const MODULUS: [u64; 4] = [
    0xffff_ffff_0000_0001,
    0x53bd_a402_fffe_5bfe,
    0x3339_d808_09a1_d805,
    0x73ed_a753_299d_7d48,
];

/// `-r^{-1} mod 2^64`.
const INV: u64 = 0xffff_fffe_ffff_ffff;

/// `1` in Montgomery form (`R = 2^256 mod r`).
pub(crate) const ONE_MONT: [u64; 4] = [
    0x0000_0001_ffff_fffe,
    0x5884_b7fa_0003_4802,
    0x998c_4fef_ecbc_4ff5,
    0x1824_b159_acc5_056f,
];

/// `2^512 mod r`, which converts to Montgomery form.
pub(crate) const R2: FastFr = FastFr([
    0xc999_e990_f3f2_9c6d,
    0x2b6c_edcb_8792_5c23,
    0x05d3_1496_7254_398f,
    0x0748_d9d9_9f59_ff11,
]);

/// BLS12-381 scalar field element in Montgomery form, bit-identical to
/// `dusk_bls12_381::BlsScalar`.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
#[repr(transparent)]
pub(crate) struct FastFr(pub(crate) [u64; 4]);

// `BlsScalar` holds the limbs that `BlsScalar::internal_repr` borrows from it.
// With no room for anything else, both types have the same layout.
const _: () = assert!(
    size_of::<BlsScalar>() == size_of::<FastFr>()
        && align_of::<BlsScalar>() == align_of::<FastFr>()
);

impl FastFr {
    pub(crate) const ZERO: Self = Self([0, 0, 0, 0]);
    pub(crate) const ONE: Self = Self(ONE_MONT);

    #[inline(always)]
    pub(crate) fn from_bls(s: &BlsScalar) -> Self {
        Self(*s.internal_repr())
    }

    #[inline(always)]
    pub(crate) fn is_zero(&self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3]) == 0
    }

    /// Returns the same reduced element as a `BlsScalar`.
    #[inline(always)]
    pub(crate) fn to_bls(self) -> BlsScalar {
        debug_assert!(self.is_reduced());
        // SAFETY: the assertion above this type checks that both types consist
        // of the same four limbs, and every value of them is initialized.
        unsafe { core::mem::transmute::<Self, BlsScalar>(self) }
    }

    /// Borrows `BlsScalar`s in place.
    pub(crate) fn slice_from_bls(x: &[BlsScalar]) -> &[Self] {
        // SAFETY: the assertion above this type checks that both types consist
        // of the same four limbs.
        unsafe { core::slice::from_raw_parts(x.as_ptr().cast(), x.len()) }
    }

    /// Returns the same reduced elements as `BlsScalar`s.
    pub(crate) fn vec_to_bls(x: Vec<Self>) -> Vec<BlsScalar> {
        debug_assert!(x.iter().all(Self::is_reduced));
        let mut x = core::mem::ManuallyDrop::new(x);
        // SAFETY: the assertion above this type checks that both types have
        // the same layout, so the allocation fits the new element type.
        unsafe {
            Vec::from_raw_parts(x.as_mut_ptr().cast(), x.len(), x.capacity())
        }
    }

    /// Returns `len` zeros in memory that is still untouched if it is new.
    pub(crate) fn zeros(len: usize) -> Vec<Self> {
        let mut x = core::mem::ManuallyDrop::new(vec![[0u64; 4]; len]);
        // SAFETY: `Self` is a transparent wrapper of the element type.
        unsafe {
            Vec::from_raw_parts(x.as_mut_ptr().cast(), x.len(), x.capacity())
        }
    }

    /// Borrows the limbs of all elements.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub(crate) fn as_limbs(x: &[Self]) -> &[[u64; 4]] {
        // SAFETY: `Self` is a transparent wrapper of the limbs.
        unsafe { core::slice::from_raw_parts(x.as_ptr().cast(), x.len()) }
    }

    /// Mutably borrows the limbs of all elements.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub(crate) fn as_limbs_mut(x: &mut [Self]) -> &mut [[u64; 4]] {
        // SAFETY: `Self` is a transparent wrapper of the limbs.
        unsafe {
            core::slice::from_raw_parts_mut(x.as_mut_ptr().cast(), x.len())
        }
    }

    fn is_reduced(&self) -> bool {
        self.0.iter().rev().lt(MODULUS.iter().rev())
    }

    /// Converts `limbs`, which must be below `r`, to Montgomery form.
    #[inline]
    pub(crate) fn from_canonical(limbs: [u64; 4]) -> Self {
        mul_fast(Self(limbs), R2)
    }

    /// Reduce `self = a*R mod r` to canonical integer `a mod r` (`[u64; 4]`).
    #[inline]
    pub(crate) fn mont_reduce_to_canonical(self) -> [u64; 4] {
        #[cfg(target_arch = "x86_64")]
        if has_adx_bmi2() {
            // SAFETY: runtime checked ADX + BMI2.
            return unsafe { mul_adx_inner(self, Self([1, 0, 0, 0])).0 };
        }
        mul_portable(self, Self([1, 0, 0, 0])).0
    }

    #[inline(always)]
    pub(crate) fn add_portable(self, rhs: Self) -> Self {
        let (d0, c) = adc(self.0[0], rhs.0[0], 0);
        let (d1, c) = adc(self.0[1], rhs.0[1], c);
        let (d2, c) = adc(self.0[2], rhs.0[2], c);
        let (d3, _) = adc(self.0[3], rhs.0[3], c);
        sub_modulus_if_ge([d0, d1, d2, d3])
    }

    #[inline(always)]
    pub(crate) fn sub_portable(self, rhs: Self) -> Self {
        let (d0, b) = sbb(self.0[0], rhs.0[0], 0);
        let (d1, b) = sbb(self.0[1], rhs.0[1], b);
        let (d2, b) = sbb(self.0[2], rhs.0[2], b);
        let (d3, b) = sbb(self.0[3], rhs.0[3], b);
        if b != 0 {
            let (d0, c) = adc(d0, MODULUS[0], 0);
            let (d1, c) = adc(d1, MODULUS[1], c);
            let (d2, c) = adc(d2, MODULUS[2], c);
            let (d3, _) = adc(d3, MODULUS[3], c);
            Self([d0, d1, d2, d3])
        } else {
            Self([d0, d1, d2, d3])
        }
    }
}

#[inline(always)]
fn adc(a: u64, b: u64, carry: u64) -> (u64, u64) {
    let sum = (a as u128) + (b as u128) + (carry as u128);
    (sum as u64, (sum >> 64) as u64)
}

#[inline(always)]
fn sbb(a: u64, b: u64, borrow: u64) -> (u64, u64) {
    let diff = (a as u128).wrapping_sub((b as u128) + (borrow as u128));
    (diff as u64, (diff >> 127) as u64)
}

#[inline(always)]
fn mac(a: u64, b: u64, c: u64, carry: u64) -> (u64, u64) {
    let prod = (a as u128) + (b as u128) * (c as u128) + (carry as u128);
    (prod as u64, (prod >> 64) as u64)
}

#[inline(always)]
fn sub_modulus_if_ge(d: [u64; 4]) -> FastFr {
    let (s0, b) = sbb(d[0], MODULUS[0], 0);
    let (s1, b) = sbb(d[1], MODULUS[1], b);
    let (s2, b) = sbb(d[2], MODULUS[2], b);
    let (s3, b) = sbb(d[3], MODULUS[3], b);
    if b == 0 {
        FastFr([s0, s1, s2, s3])
    } else {
        FastFr(d)
    }
}

/// Portable CIOS Montgomery multiplication (`a * b * R^{-1} mod r`).
#[inline]
pub(crate) fn mul_portable(a: FastFr, b: FastFr) -> FastFr {
    let mut t = [0u64; 4];
    for &bi in &b.0 {
        let (t0, c) = mac(t[0], a.0[0], bi, 0);
        let (t1, c) = mac(t[1], a.0[1], bi, c);
        let (t2, c) = mac(t[2], a.0[2], bi, c);
        let (t3, t4) = mac(t[3], a.0[3], bi, c);

        let m = t0.wrapping_mul(INV);
        let (_, c) = mac(t0, m, MODULUS[0], 0);
        let (t0, c) = mac(t1, m, MODULUS[1], c);
        let (t1, c) = mac(t2, m, MODULUS[2], c);
        let (t2, c) = mac(t3, m, MODULUS[3], c);
        let (t3, _) = adc(t4, 0, c);
        t = [t0, t1, t2, t3];
    }
    sub_modulus_if_ge(t)
}

/// Detect x86_64 ADX + BMI2 support once. Always `false` without `std`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn has_adx_bmi2() -> bool {
    #[cfg(feature = "std")]
    {
        std::arch::is_x86_feature_detected!("adx")
            && std::arch::is_x86_feature_detected!("bmi2")
    }
    #[cfg(not(feature = "std"))]
    {
        false
    }
}

/// Inline x86_64 ADX + BMI2 CIOS Montgomery multiplication by reference,
/// avoiding 32-byte stack copies when operands reside in slices.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "adx,bmi2")]
#[inline]
pub(crate) unsafe fn mul_adx_ref(a: &FastFr, b: &FastFr) -> FastFr {
    let mut r0: u64;
    let mut r1: u64;
    let mut r2: u64;
    let mut r3: u64;

    // SAFETY: Caller guarantees ADX + BMI2 CPU features. All pointers point to
    // live 4-`u64` arrays (`a.0`, `b.0`, `MODULUS`).
    unsafe {
        core::arch::asm!(
            // ---- Round 0: t = a * b[0] ----
            "mov rdx, [{b} + 0]",
            "mulx {t1}, {t0}, [{a} + 0]",
            "mulx {t2}, rax, [{a} + 8]",
            "add {t1}, rax",
            "mulx {t3}, rax, [{a} + 16]",
            "adc {t2}, rax",
            "mulx {t4}, rax, [{a} + 24]",
            "adc {t3}, rax",
            "adc {t4}, 0",

            // Reduce round 0: m = t0 * INV; t = (t + m * r) >> 64
            "mov rdx, {inv}",
            "imul rdx, {t0}",
            "xor eax, eax",
            "mulx rcx, rax, [{m} + 0]",
            "adcx {t0}, rax",
            "adox {t1}, rcx",
            "mulx rcx, rax, [{m} + 8]",
            "adcx {t1}, rax",
            "adox {t2}, rcx",
            "mulx rcx, rax, [{m} + 16]",
            "adcx {t2}, rax",
            "adox {t3}, rcx",
            "mulx rcx, rax, [{m} + 24]",
            "adcx {t3}, rax",
            "adox {t4}, rcx",
            "mov eax, 0",
            "adcx {t4}, rax",

            // ---- Round 1: t += a * b[1] ----
            "mov rdx, [{b} + 8]",
            "xor {t0:e}, {t0:e}",
            "mulx rcx, rax, [{a} + 0]",
            "adcx {t1}, rax",
            "adox {t2}, rcx",
            "mulx rcx, rax, [{a} + 8]",
            "adcx {t2}, rax",
            "adox {t3}, rcx",
            "mulx rcx, rax, [{a} + 16]",
            "adcx {t3}, rax",
            "adox {t4}, rcx",
            "mulx rcx, rax, [{a} + 24]",
            "adcx {t4}, rax",
            "adox {t0}, rcx",
            "mov eax, 0",
            "adcx {t0}, rax",

            // Reduce round 1
            "mov rdx, {inv}",
            "imul rdx, {t1}",
            "xor eax, eax",
            "mulx rcx, rax, [{m} + 0]",
            "adcx {t1}, rax",
            "adox {t2}, rcx",
            "mulx rcx, rax, [{m} + 8]",
            "adcx {t2}, rax",
            "adox {t3}, rcx",
            "mulx rcx, rax, [{m} + 16]",
            "adcx {t3}, rax",
            "adox {t4}, rcx",
            "mulx rcx, rax, [{m} + 24]",
            "adcx {t4}, rax",
            "adox {t0}, rcx",
            "mov eax, 0",
            "adcx {t0}, rax",

            // ---- Round 2: t += a * b[2] ----
            "mov rdx, [{b} + 16]",
            "xor {t1:e}, {t1:e}",
            "mulx rcx, rax, [{a} + 0]",
            "adcx {t2}, rax",
            "adox {t3}, rcx",
            "mulx rcx, rax, [{a} + 8]",
            "adcx {t3}, rax",
            "adox {t4}, rcx",
            "mulx rcx, rax, [{a} + 16]",
            "adcx {t4}, rax",
            "adox {t0}, rcx",
            "mulx rcx, rax, [{a} + 24]",
            "adcx {t0}, rax",
            "adox {t1}, rcx",
            "mov eax, 0",
            "adcx {t1}, rax",

            // Reduce round 2
            "mov rdx, {inv}",
            "imul rdx, {t2}",
            "xor eax, eax",
            "mulx rcx, rax, [{m} + 0]",
            "adcx {t2}, rax",
            "adox {t3}, rcx",
            "mulx rcx, rax, [{m} + 8]",
            "adcx {t3}, rax",
            "adox {t4}, rcx",
            "mulx rcx, rax, [{m} + 16]",
            "adcx {t4}, rax",
            "adox {t0}, rcx",
            "mulx rcx, rax, [{m} + 24]",
            "adcx {t0}, rax",
            "adox {t1}, rcx",
            "mov eax, 0",
            "adcx {t1}, rax",

            // ---- Round 3: t += a * b[3] ----
            "mov rdx, [{b} + 24]",
            "xor {t2:e}, {t2:e}",
            "mulx rcx, rax, [{a} + 0]",
            "adcx {t3}, rax",
            "adox {t4}, rcx",
            "mulx rcx, rax, [{a} + 8]",
            "adcx {t4}, rax",
            "adox {t0}, rcx",
            "mulx rcx, rax, [{a} + 16]",
            "adcx {t0}, rax",
            "adox {t1}, rcx",
            "mulx rcx, rax, [{a} + 24]",
            "adcx {t1}, rax",
            "adox {t2}, rcx",
            "mov eax, 0",
            "adcx {t2}, rax",

            // Reduce round 3
            "mov rdx, {inv}",
            "imul rdx, {t3}",
            "xor eax, eax",
            "mulx rcx, rax, [{m} + 0]",
            "adcx {t3}, rax",
            "adox {t4}, rcx",
            "mulx rcx, rax, [{m} + 8]",
            "adcx {t4}, rax",
            "adox {t0}, rcx",
            "mulx rcx, rax, [{m} + 16]",
            "adcx {t0}, rax",
            "adox {t1}, rcx",
            "mulx rcx, rax, [{m} + 24]",
            "adcx {t1}, rax",
            "adox {t2}, rcx",
            "mov eax, 0",
            "adcx {t2}, rax",

            // Result is now in (t4, t0, t1, t2) in [0, 2r).
            // Conditional subtract modulus r using rdx/rcx/rax/t3 as temps.
            "mov rax, {t4}",
            "mov rcx, {t0}",
            "mov rdx, {t1}",
            "mov {t3}, {t2}",
            "sub rax, [{m} + 0]",
            "sbb rcx, [{m} + 8]",
            "sbb rdx, [{m} + 16]",
            "sbb {t3}, [{m} + 24]",
            "cmovnc {t4}, rax",
            "cmovnc {t0}, rcx",
            "cmovnc {t1}, rdx",
            "cmovnc {t2}, {t3}",

            a = in(reg) a.0.as_ptr(),
            b = in(reg) b.0.as_ptr(),
            m = in(reg) MODULUS.as_ptr(),
            inv = in(reg) INV,
            t4 = out(reg) r0,
            t0 = out(reg) r1,
            t1 = out(reg) r2,
            t2 = out(reg) r3,
            t3 = out(reg) _,
            out("rax") _,
            out("rcx") _,
            out("rdx") _,
            options(pure, readonly, nostack),
        );
    }

    FastFr([r0, r1, r2, r3])
}

/// Inline x86_64 ADX + BMI2 CIOS Montgomery multiplication for BLS12-381 `Fr`.
///
/// Exploits `r < 2^255` (top bit of `r[3]` is 0), so no 5th-limb carry ever
/// overflows `u64`, and uses dual carry chains (`adcx` / `adox`) with `mulx`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "adx,bmi2")]
#[inline]
pub(crate) unsafe fn mul_adx_inner(a: FastFr, b: FastFr) -> FastFr {
    // SAFETY: Caller guarantees ADX + BMI2 CPU features.
    unsafe { mul_adx_ref(&a, &b) }
}

/// Register-only doubling `2 * a mod r` (zero stack spills).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "adx,bmi2")]
#[inline]
pub(crate) unsafe fn dbl_adx_inner(a: FastFr) -> FastFr {
    let mut r0 = a.0[0];
    let mut r1 = a.0[1];
    let mut r2 = a.0[2];
    let mut r3 = a.0[3];
    // SAFETY: pure register arithmetic reading `MODULUS`.
    unsafe {
        core::arch::asm!(
            "add {r0}, {r0}",
            "adc {r1}, {r1}",
            "adc {r2}, {r2}",
            "adc {r3}, {r3}",
            "mov {s0}, {r0}",
            "mov {s1}, {r1}",
            "mov {s2}, {r2}",
            "mov {s3}, {r3}",
            "sub {s0}, [{m} + 0]",
            "sbb {s1}, [{m} + 8]",
            "sbb {s2}, [{m} + 16]",
            "sbb {s3}, [{m} + 24]",
            "cmovnc {r0}, {s0}",
            "cmovnc {r1}, {s1}",
            "cmovnc {r2}, {s2}",
            "cmovnc {r3}, {s3}",
            r0 = inout(reg) r0,
            r1 = inout(reg) r1,
            r2 = inout(reg) r2,
            r3 = inout(reg) r3,
            s0 = out(reg) _,
            s1 = out(reg) _,
            s2 = out(reg) _,
            s3 = out(reg) _,
            m = in(reg) MODULUS.as_ptr(),
            options(pure, readonly, nostack),
        );
    }
    FastFr([r0, r1, r2, r3])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "adx,bmi2")]
#[inline]
pub(crate) unsafe fn add_adx_ref(a: FastFr, b: &FastFr) -> FastFr {
    let mut r0 = a.0[0];
    let mut r1 = a.0[1];
    let mut r2 = a.0[2];
    let mut r3 = a.0[3];
    // SAFETY: pure register arithmetic reading `b.0` and `MODULUS`.
    unsafe {
        core::arch::asm!(
            "add {r0}, [{b} + 0]",
            "adc {r1}, [{b} + 8]",
            "adc {r2}, [{b} + 16]",
            "adc {r3}, [{b} + 24]",
            "mov {s0}, {r0}",
            "mov {s1}, {r1}",
            "mov {s2}, {r2}",
            "mov {s3}, {r3}",
            "sub {s0}, [{m} + 0]",
            "sbb {s1}, [{m} + 8]",
            "sbb {s2}, [{m} + 16]",
            "sbb {s3}, [{m} + 24]",
            "cmovnc {r0}, {s0}",
            "cmovnc {r1}, {s1}",
            "cmovnc {r2}, {s2}",
            "cmovnc {r3}, {s3}",
            r0 = inout(reg) r0,
            r1 = inout(reg) r1,
            r2 = inout(reg) r2,
            r3 = inout(reg) r3,
            s0 = out(reg) _,
            s1 = out(reg) _,
            s2 = out(reg) _,
            s3 = out(reg) _,
            b = in(reg) b.0.as_ptr(),
            m = in(reg) MODULUS.as_ptr(),
            options(pure, readonly, nostack),
        );
    }
    FastFr([r0, r1, r2, r3])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "adx,bmi2")]
#[inline]
pub(crate) unsafe fn sub_adx_ref(a: FastFr, b: &FastFr) -> FastFr {
    let mut r0 = a.0[0];
    let mut r1 = a.0[1];
    let mut r2 = a.0[2];
    let mut r3 = a.0[3];
    // SAFETY: pure register arithmetic reading `b.0` and `MODULUS`.
    unsafe {
        core::arch::asm!(
            "sub {r0}, [{b} + 0]",
            "sbb {r1}, [{b} + 8]",
            "sbb {r2}, [{b} + 16]",
            "sbb {r3}, [{b} + 24]",
            "mov {s0}, 0",
            "mov {s1}, 0",
            "mov {s2}, 0",
            "mov {s3}, 0",
            "cmovc {s0}, [{m} + 0]",
            "cmovc {s1}, [{m} + 8]",
            "cmovc {s2}, [{m} + 16]",
            "cmovc {s3}, [{m} + 24]",
            "add {r0}, {s0}",
            "adc {r1}, {s1}",
            "adc {r2}, {s2}",
            "adc {r3}, {s3}",
            r0 = inout(reg) r0,
            r1 = inout(reg) r1,
            r2 = inout(reg) r2,
            r3 = inout(reg) r3,
            s0 = out(reg) _,
            s1 = out(reg) _,
            s2 = out(reg) _,
            s3 = out(reg) _,
            b = in(reg) b.0.as_ptr(),
            m = in(reg) MODULUS.as_ptr(),
            options(pure, readonly, nostack),
        );
    }
    FastFr([r0, r1, r2, r3])
}

#[inline]
pub(crate) fn mul_fast(a: FastFr, b: FastFr) -> FastFr {
    #[cfg(target_arch = "x86_64")]
    if has_adx_bmi2() {
        // SAFETY: runtime checked ADX + BMI2.
        return unsafe { mul_adx_inner(a, b) };
    }
    mul_portable(a, b)
}

#[inline]
pub(crate) fn invert_fast_fr_nonzero(v: FastFr) -> FastFr {
    #[cfg(feature = "blst-backend")]
    {
        let mut inverse = blst::blst_fr::default();
        // SAFETY: both pointers are to initialized elements in the Montgomery
        // form that `FastFr` shares with `blst_fr`.
        unsafe {
            blst::blst_fr_eucl_inverse(&mut inverse, &blst::blst_fr { l: v.0 });
        }
        FastFr(inverse.l)
    }
    #[cfg(not(feature = "blst-backend"))]
    {
        FastFr::from_bls(&v.to_bls().invert().expect("nonzero"))
    }
}

#[cfg(test)]
mod tests {
    use ff::Field;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;

    #[test]
    fn fast_fr_arithmetic_matches_bls_scalar() {
        let mut rng = StdRng::seed_from_u64(0xface_b00c);
        let edges = [
            BlsScalar::zero(),
            BlsScalar::one(),
            -BlsScalar::one(),
            BlsScalar::from(2u64),
            -BlsScalar::from(2u64),
            BlsScalar::from(u64::MAX),
            BlsScalar::from(2u64).pow(&[254, 0, 0, 0]),
            BlsScalar::from(2u64).pow(&[254, 0, 0, 0]) - BlsScalar::one(),
            dusk_bls12_381::GENERATOR,
            dusk_bls12_381::ROOT_OF_UNITY,
        ];
        let mut vals: Vec<BlsScalar> = edges.to_vec();
        for _ in 0..200 {
            vals.push(BlsScalar::random(&mut rng));
        }

        for &a in &vals {
            let fa = FastFr::from_bls(&a);
            assert_eq!(fa.to_bls(), a);
            for &b in &edges {
                let fb = FastFr::from_bls(&b);
                assert_eq!(mul_portable(fa, fb).to_bls(), a * b);
                assert_eq!(fa.add_portable(fb).to_bls(), a + b);
                assert_eq!(fa.sub_portable(fb).to_bls(), a - b);
                #[cfg(target_arch = "x86_64")]
                if has_adx_bmi2() {
                    unsafe {
                        assert_eq!(mul_adx_inner(fa, fb).to_bls(), a * b);
                        assert_eq!(add_adx_ref(fa, &fb).to_bls(), a + b);
                        assert_eq!(sub_adx_ref(fa, &fb).to_bls(), a - b);
                    }
                }
            }
        }
    }
}
