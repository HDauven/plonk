// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! `Fp` vectors for batched curve arithmetic: [`FpVector`] is implemented by
//! [`Scalar`] through `blst` and by the vector units in `simd`.

use blst::{
    blst_fp, blst_fp_add, blst_fp_eucl_inverse, blst_fp_mul, blst_fp_sqr,
    blst_fp_sub, blst_p1,
};

#[cfg(target_arch = "x86_64")]
use super::simd::Simd;
use super::{
    FP_ONE_MONT, blst_p1_affine, fp_is_zero, fp_neg, p1_add, p1_add_affine,
    p1_double,
};
#[cfg(target_arch = "x86_64")]
use crate::simd::{Avx512Ifma, AvxIfma};

/// The memory form of an `Fp` element: six little-endian 64-bit words whose
/// Montgomery radix and range depend on the [`FpVector`].
pub(super) type Words = [u64; 6];

/// A finite affine point in the memory form of a [`FpVector`], or `(0, 0)` for
/// infinity.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(32))]
pub(super) struct Point {
    pub(super) x: Words,
    pub(super) y: Words,
}

impl Point {
    pub(super) fn import<F: FpVector>(p: &blst_p1_affine) -> Self {
        Self {
            x: F::import(&p.x),
            y: F::import(&p.y),
        }
    }

    /// Whether this is infinity, for an imported point.
    pub(super) fn is_zero(&self) -> bool {
        self.x == [0; 6] && self.y == [0; 6]
    }

    pub(super) fn export<F: FpVector>(&self) -> blst_p1_affine {
        blst_p1_affine {
            x: F::export(&self.x),
            y: F::export(&self.y),
        }
    }
}

/// Code that is compiled once per [`FpVector`].
///
/// `run` and everything it calls with a [`FpVector`] argument must be
/// `#[inline(always)]` and must not use closures: only code inlined into
/// [`FpVector::run`] is compiled with the vector instructions enabled.
pub(super) trait Kernel {
    type Out;
    fn run<F: FpVector>(self, f: F) -> Self::Out;
}

/// Arithmetic on vectors of up to eight `Fp` elements.
///
/// Vector units leave values unreduced, so operands have to stay in range:
///
/// - *Products* are the results of `mul` and `sqr`, and at most `p` plus a
///   negligible excess.
/// - *Coordinates* are products, results of `chord`, and anything that was
///   stored and loaded again. They are at most `2p` plus a negligible excess.
/// - `add`, `sub`, `neg` and `triple` take coordinates. Their results may only
///   be multiplied, or be an ordinate argument of `slope`.
pub(super) trait FpVector: Copy + Send + Sync + 'static {
    /// Elements in a vector.
    const LANES: usize;
    /// 64-bit words that hold a vector in [`FpVector::save`] form.
    const SAVED: usize;
    /// A vector of elements.
    type El: Copy;
    /// A vector of points in the coordinates best suited to running sums.
    type Sum: Copy;

    /// Run `kernel` with this field's instruction set.
    fn run<K: Kernel>(self, kernel: K) -> K::Out;

    /// Convert from `blst` form. The result is a product.
    fn import(x: &blst_fp) -> Words;
    /// Convert a stored coordinate to `blst` form.
    fn export(x: &Words) -> blst_fp;
    /// Negate a stored product. The result is a coordinate.
    fn negate(x: &mut Words);

    fn one(self) -> Self::El;
    fn mul(self, a: &Self::El, b: &Self::El) -> Self::El;
    fn sqr(self, a: &Self::El) -> Self::El;
    fn add(self, a: &Self::El, b: &Self::El) -> Self::El;
    fn sub(self, a: &Self::El, b: &Self::El) -> Self::El;
    fn neg(self, a: &Self::El) -> Self::El;
    /// `3a`.
    fn triple(self, a: &Self::El) -> Self::El;
    /// `(y2 - y1) * inv_dx`.
    fn slope(self, y1: &Self::El, y2: &Self::El, inv_dx: &Self::El)
    -> Self::El;
    /// The coordinates of `P1 + P2`, given the slope of the line through them.
    fn chord(
        self,
        slope: &Self::El,
        x1: &Self::El,
        y1: &Self::El,
        x2: &Self::El,
    ) -> (Self::El, Self::El);
    /// Invert every element of two vectors of products, or return `false` if
    /// one is zero.
    fn invert(self, v: &mut [Self::El; 2]) -> bool;

    /// Load the first `LANES` coordinates.
    fn load(self, src: &[&Words; 8]) -> Self::El;
    /// Load the first `LANES` ordinates and negate those whose sign is all
    /// ones. The result may only be an ordinate argument of `slope`, or of
    /// `chord` if its ordinate was a product.
    fn load_signed(self, src: &[&Words; 8], signs: &[u64; 8]) -> Self::El;
    /// Store coordinates to the first `LANES` slots.
    fn store(self, v: &Self::El, dst: &mut [Words; 8]);
    /// Store any element to `SAVED` words.
    fn save(self, v: &Self::El, dst: &mut [u64]);
    fn restore(self, src: &[u64]) -> Self::El;

    /// `2^n` times finite affine points, as `(X / Z^2, Y / Z^3)` in
    /// multipliable form.
    fn double_n(self, x: &Self::El, y: &Self::El, n: usize) -> [Self::El; 3];

    fn infinity(self) -> Self::Sum;
    /// Complete addition.
    fn sum_add(self, a: &Self::Sum, b: &Self::Sum) -> Self::Sum;
    /// Add a finite affine point in each lane whose `present` is all ones.
    fn sum_add_affine(
        self,
        a: &Self::Sum,
        x: &Self::El,
        y: &Self::El,
        present: &[u64; 8],
    ) -> Self::Sum;
    fn sum_export(self, a: &Self::Sum) -> [blst_p1; 8];
}

#[inline(always)]
pub(super) fn fp_mul(a: &blst_fp, b: &blst_fp) -> blst_fp {
    let mut out = blst_fp::default();
    // SAFETY: valid pointers. The product is canonical if `b` is, for any `a`.
    unsafe { blst_fp_mul(&mut out, a, b) };
    out
}

#[inline(always)]
pub(super) fn fp_sqr(a: &blst_fp) -> blst_fp {
    let mut out = blst_fp::default();
    // SAFETY: valid pointers.
    unsafe { blst_fp_sqr(&mut out, a) };
    out
}

#[inline(always)]
pub(super) fn fp_add(a: &blst_fp, b: &blst_fp) -> blst_fp {
    let mut out = blst_fp::default();
    // SAFETY: valid pointers.
    unsafe { blst_fp_add(&mut out, a, b) };
    out
}

#[inline(always)]
pub(super) fn fp_sub(a: &blst_fp, b: &blst_fp) -> blst_fp {
    let mut out = blst_fp::default();
    // SAFETY: valid pointers.
    unsafe { blst_fp_sub(&mut out, a, b) };
    out
}

/// Inverse of a nonzero element.
pub(super) fn fp_invert(a: &blst_fp) -> blst_fp {
    let mut out = blst_fp::default();
    // SAFETY: valid pointers.
    unsafe { blst_fp_eucl_inverse(&mut out, a) };
    out
}

/// One canonical element at a time in `blst` form.
#[derive(Clone, Copy, Debug)]
pub(super) struct Scalar;

impl FpVector for Scalar {
    const LANES: usize = 1;
    const SAVED: usize = 6;
    type El = blst_fp;
    type Sum = blst_p1;

    fn run<K: Kernel>(self, kernel: K) -> K::Out {
        kernel.run(self)
    }

    #[inline(always)]
    fn import(x: &blst_fp) -> Words {
        x.l
    }

    #[inline(always)]
    fn export(x: &Words) -> blst_fp {
        blst_fp { l: *x }
    }

    #[inline(always)]
    fn negate(x: &mut Words) {
        let mut y = blst_fp { l: *x };
        fp_neg(&mut y);
        *x = y.l;
    }

    #[inline(always)]
    fn one(self) -> blst_fp {
        FP_ONE_MONT
    }

    #[inline(always)]
    fn mul(self, a: &blst_fp, b: &blst_fp) -> blst_fp {
        fp_mul(a, b)
    }

    #[inline(always)]
    fn sqr(self, a: &blst_fp) -> blst_fp {
        fp_sqr(a)
    }

    #[inline(always)]
    fn add(self, a: &blst_fp, b: &blst_fp) -> blst_fp {
        fp_add(a, b)
    }

    #[inline(always)]
    fn sub(self, a: &blst_fp, b: &blst_fp) -> blst_fp {
        fp_sub(a, b)
    }

    #[inline(always)]
    fn neg(self, a: &blst_fp) -> blst_fp {
        let mut out = *a;
        fp_neg(&mut out);
        out
    }

    #[inline(always)]
    fn triple(self, a: &blst_fp) -> blst_fp {
        fp_add(&fp_add(a, a), a)
    }

    #[inline(always)]
    fn slope(self, y1: &blst_fp, y2: &blst_fp, inv_dx: &blst_fp) -> blst_fp {
        fp_mul(&fp_sub(y2, y1), inv_dx)
    }

    #[inline(always)]
    fn chord(
        self,
        slope: &blst_fp,
        x1: &blst_fp,
        y1: &blst_fp,
        x2: &blst_fp,
    ) -> (blst_fp, blst_fp) {
        let x3 = fp_sub(&fp_sub(&fp_sqr(slope), x1), x2);
        let y3 = fp_sub(&fp_mul(slope, &fp_sub(x1, &x3)), y1);
        (x3, y3)
    }

    fn invert(self, v: &mut [blst_fp; 2]) -> bool {
        let product = fp_mul(&v[0], &v[1]);
        if fp_is_zero(&product) {
            return false;
        }
        let inverse = fp_invert(&product);
        *v = [fp_mul(&inverse, &v[1]), fp_mul(&inverse, &v[0])];
        true
    }

    #[inline(always)]
    fn load(self, src: &[&Words; 8]) -> blst_fp {
        blst_fp { l: *src[0] }
    }

    #[inline(always)]
    fn load_signed(self, src: &[&Words; 8], signs: &[u64; 8]) -> blst_fp {
        let mut y = blst_fp { l: *src[0] };
        if signs[0] != 0 {
            fp_neg(&mut y);
        }
        y
    }

    #[inline(always)]
    fn store(self, v: &blst_fp, dst: &mut [Words; 8]) {
        dst[0] = v.l;
    }

    #[inline(always)]
    fn save(self, v: &blst_fp, dst: &mut [u64]) {
        dst[..6].copy_from_slice(&v.l);
    }

    #[inline(always)]
    fn restore(self, src: &[u64]) -> blst_fp {
        let (l, _) = src.split_first_chunk::<6>().expect("a saved element");
        blst_fp { l: *l }
    }

    fn double_n(self, x: &blst_fp, y: &blst_fp, n: usize) -> [blst_fp; 3] {
        let mut p = blst_p1 {
            x: *x,
            y: *y,
            z: FP_ONE_MONT,
        };
        for _ in 0..n {
            p1_double(&mut p);
        }
        [p.x, p.y, p.z]
    }

    fn infinity(self) -> blst_p1 {
        blst_p1::default()
    }

    #[inline(always)]
    fn sum_add(self, a: &blst_p1, b: &blst_p1) -> blst_p1 {
        let mut out = *a;
        p1_add(&mut out, b);
        out
    }

    #[inline(always)]
    fn sum_add_affine(
        self,
        a: &blst_p1,
        x: &blst_fp,
        y: &blst_fp,
        present: &[u64; 8],
    ) -> blst_p1 {
        let mut out = *a;
        if present[0] != 0 {
            p1_add_affine(&mut out, &blst_p1_affine { x: *x, y: *y });
        }
        out
    }

    fn sum_export(self, a: &blst_p1) -> [blst_p1; 8] {
        let mut out = [blst_p1::default(); 8];
        out[0] = *a;
        out
    }
}

/// The [`FpVector`] a table was built for.
#[derive(Clone, Copy, Debug)]
pub(super) enum Engine {
    Scalar(Scalar),
    #[cfg(target_arch = "x86_64")]
    AvxIfma(Simd<AvxIfma>),
    #[cfg(target_arch = "x86_64")]
    Avx512Ifma(Simd<Avx512Ifma>),
}

impl Engine {
    /// The engines this CPU supports, from slowest to fastest.
    pub(super) fn available() -> impl DoubleEndedIterator<Item = Self> {
        let engines = [
            Some(Self::Scalar(Scalar)),
            #[cfg(target_arch = "x86_64")]
            Simd::<AvxIfma>::detect().map(Self::AvxIfma),
            #[cfg(target_arch = "x86_64")]
            Simd::<Avx512Ifma>::detect().map(Self::Avx512Ifma),
        ];
        engines.into_iter().flatten()
    }

    pub(super) fn fastest() -> Self {
        Self::available().last().unwrap_or(Self::Scalar(Scalar))
    }
}

/// Evaluate an expression with `$f` bound to the [`FpVector`] of an [`Engine`].
macro_rules! with_vector {
    ($engine:expr, $f:ident => $body:expr) => {
        match $engine {
            $crate::blst_backend::fp_vector::Engine::Scalar($f) => $body,
            #[cfg(target_arch = "x86_64")]
            $crate::blst_backend::fp_vector::Engine::AvxIfma($f) => $body,
            #[cfg(target_arch = "x86_64")]
            $crate::blst_backend::fp_vector::Engine::Avx512Ifma($f) => $body,
        }
    };
}
pub(super) use with_vector;
