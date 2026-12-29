// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! MSMs of a verifier: over the few points of a proof, the fixed points of a
//! circuit, and the points of a batch.
//!
//! A small MSM sums up the points that belong to each bit position first, with
//! batched-affine additions, and then doubles and adds these sums. It is
//! variable-time, and verifiers have no secrets.

use alloc::vec::Vec;

use blst::{
    blst_p1, blst_p1_add_or_double, blst_p1_affine, blst_p1_from_affine,
    blst_p1_mult,
};
use dusk_bls12_381::{BlsScalar, G1Affine};
use rayon::prelude::*;

use super::fp_vector::{Engine, FpVector, Point, with_vector};
use super::msm_table::{
    DoubleAll, MsmTable, NEGATE, NO_POINT, Tables, WORKSPACE, Workspace, X_SQ,
    split_scalar,
};
use super::{
    SCALAR_BYTES, SCALAR_NBITS, g1_affine_to_blst, normalize_into, p1_add,
    p1_add_affine, p1_double, scalar_to_blst_le_bytes,
};
use crate::proof_system::verifier_msm::STATIC_POINT_COUNT;

/// Bit positions of the halves of a scalar.
const POSITIONS: usize = 128;
/// Bits of a digit of a scalar.
const DIGIT_BITS: usize = 4;
/// Multiples of a point that its digits select from, up to sign.
const MULTIPLES: usize = 1 << (DIGIT_BITS - 1);
/// Most points of a small MSM. More of them are split between threads, each of
/// which repeats the doublings.
const SMALL_LEN: usize = 48;
/// Most points that are split into small MSMs. With more, the buckets of an
/// [`MsmTable`] need fewer additions.
const SPLIT_LEN: usize = 512;

/// Fixed points that share an entry of a [`Comb`].
const GROUP_LEN: usize = 8;
const GROUPS: usize = STATIC_POINT_COUNT / GROUP_LEN;
/// Bit positions that a [`Comb`] covers with one multiple of its points.
const TOOTH_BITS: usize = 32;
const TEETH: usize = POSITIONS / TOOTH_BITS;
const SUBSETS: usize = 1 << GROUP_LEN;

/// The fixed points of a verifier.
///
/// For each group of points `P_i` and each `t` below [`TEETH`], this has the
/// sums of `[2^(32 t)] P_i` over all subsets of the group: 192 KiB in total.
#[derive(Clone, Debug)]
pub(crate) struct Comb {
    /// In the form of [`Engine::fastest`].
    sums: Vec<Point>,
}

/// A [`Comb`] and the scalars of its points.
pub(crate) type CombTerms<'a> = (&'a Comb, &'a [BlsScalar; STATIC_POINT_COUNT]);

impl Comb {
    pub(crate) fn new(points: &[G1Affine; STATIC_POINT_COUNT]) -> Self {
        Self::with_engine(Engine::fastest(), points)
    }

    fn with_engine(
        engine: Engine,
        points: &[G1Affine; STATIC_POINT_COUNT],
    ) -> Self {
        let mut sums = Vec::with_capacity(GROUPS * TEETH * SUBSETS);
        for group in points.as_chunks::<GROUP_LEN>().0 {
            let mut multiples = group.map(|point| {
                let mut multiple = blst_p1::default();
                let point = g1_affine_to_blst(&point);
                // SAFETY: valid pointers.
                unsafe { blst_p1_from_affine(&mut multiple, &point) };
                multiple
            });
            for _ in 0..TEETH {
                let first = sums.len();
                sums.push(blst_p1::default());
                for multiple in &mut multiples {
                    for subset in first..sums.len() {
                        let mut sum = blst_p1::default();
                        // SAFETY: valid pointers to points of the curve.
                        unsafe {
                            blst_p1_add_or_double(
                                &mut sum,
                                &sums[subset],
                                multiple,
                            );
                        }
                        sums.push(sum);
                    }
                    for _ in 0..TOOTH_BITS {
                        p1_double(multiple);
                    }
                }
            }
        }
        let mut affine = vec![blst_p1_affine::default(); sums.len()];
        normalize_into(&sums, &mut affine);

        Self {
            sums: with_vector!(engine, f => import(f, &affine)),
        }
    }
}

fn import<F: FpVector>(_: F, points: &[blst_p1_affine]) -> Vec<Point> {
    points.iter().map(Point::import::<F>).collect()
}

/// Evaluate `sum_i scalars[i] * points[i]`, plus the same sum over a [`Comb`].
pub(super) fn msm(
    points: &[G1Affine],
    scalars: &[BlsScalar],
    comb: Option<CombTerms<'_>>,
) -> blst_p1 {
    assert_eq!(points.len(), scalars.len());
    let (points, scalars): (Vec<_>, Vec<_>) = points
        .iter()
        .zip(scalars)
        .filter(|(point, scalar)| {
            !bool::from(point.is_identity()) && **scalar != BlsScalar::zero()
        })
        .map(|(point, scalar)| (g1_affine_to_blst(point), *scalar))
        .unzip();
    let engine = Engine::fastest();
    if points.len() <= SMALL_LEN {
        return msm_small(engine, &points, &scalars, comb);
    }

    let variable = || {
        if points.len() > SPLIT_LEN {
            let window = window(points.len());
            let table = MsmTable::new(engine, &points, window, 1)
                .expect("no point is infinity");
            let [sum] = table.msm([&scalars]);
            return sum;
        }
        let len = points.len().div_ceil(points.len().div_ceil(SMALL_LEN));
        points
            .par_chunks(len)
            .zip(scalars.par_chunks(len))
            .map(|(points, scalars)| msm_small(engine, points, scalars, None))
            .reduce(blst_p1::default, |mut sum, small| {
                p1_add(&mut sum, &small);
                sum
            })
    };
    let fixed = || comb.map(|comb| msm_small(engine, &[], &[], Some(comb)));
    let (mut sum, fixed) = rayon::join(variable, fixed);
    if let Some(fixed) = fixed {
        p1_add(&mut sum, &fixed);
    }
    sum
}

/// [`msm`] with an affine result.
#[cfg(test)]
pub(crate) fn verifier_msm(
    points: &[G1Affine],
    scalars: &[BlsScalar],
    comb: Option<CombTerms<'_>>,
) -> G1Affine {
    super::blst_p1_to_g1_affine(&msm(points, scalars, comb))
}

/// The window width that needs the fewest additions for `n` points. A bucket
/// costs about as much as five of them.
fn window(n: usize) -> usize {
    (5..=16)
        .min_by_key(|w| 128usize.div_ceil(*w) * (2 * n + (5 << (w - 1))))
        .expect("the range is not empty")
}

/// [`msm`] on one thread, for finite points and nonzero scalars.
pub(super) fn msm_small(
    engine: Engine,
    points: &[blst_p1_affine],
    scalars: &[BlsScalar],
    comb: Option<CombTerms<'_>>,
) -> blst_p1 {
    WORKSPACE.with(|ws| {
        let ws = &mut *ws.borrow_mut();
        with_vector!(engine, f => sum_positions(f, ws, points, scalars, comb))
    })
}

fn sum_positions<F: FpVector>(
    f: F,
    ws: &mut Workspace,
    points: &[blst_p1_affine],
    scalars: &[BlsScalar],
    comb: Option<CombTerms<'_>>,
) -> blst_p1 {
    let Some(multiples) = multiples(f, ws, points) else {
        // Only points outside of the prime-order group get here.
        let mut sum = comb.map_or_else(blst_p1::default, |comb| {
            sum_positions(f, ws, &[], &[], Some(comb))
        });
        for (point, scalar) in points.iter().zip(scalars) {
            p1_add(&mut sum, &multiply(point, scalar));
        }
        return sum;
    };
    let digits: Vec<_> = scalars
        .iter()
        .map(|scalar| {
            let (r, q) = split_scalar(&scalar_to_blst_le_bytes(scalar));
            [signed_digits(r), signed_digits(q)]
        })
        .collect();
    let fixed: &[Point] = comb.map_or(&[], |(comb, _)| &comb.sums);
    let subsets = comb.map(|(_, scalars)| subsets(scalars));

    ws.refs.clear();
    ws.starts.clear();
    ws.starts.push(0);
    for position in 0..POSITIONS {
        for half in 0..2 {
            if let Some(subsets) = &subsets
                && position < TOOTH_BITS
            {
                for (i, positions) in subsets[half].iter().enumerate() {
                    let sum = i * SUBSETS + usize::from(positions[position]);
                    if !fixed[sum].is_zero() {
                        ws.refs.push(sum as u32);
                    }
                }
            }
            if position.is_multiple_of(DIGIT_BITS) {
                for (i, digits) in digits.iter().enumerate() {
                    let digit = digits[half][position / DIGIT_BITS];
                    if digit != 0 {
                        let multiple = usize::from(digit.unsigned_abs()) - 1;
                        let i = fixed.len() + multiple * points.len() + i;
                        let sign = if digit < 0 { NEGATE } else { 0 };
                        ws.refs.push(i as u32 | sign);
                    }
                }
            }
            ws.starts.push(ws.refs.len() as u32);
        }
    }
    let tables: Tables = [fixed, &multiples];
    ws.sum_buckets(f, tables, POSITIONS);

    let mut sum = blst_p1::default();
    for &slot in ws.slots.iter().rev() {
        p1_double(&mut sum);
        if slot != NO_POINT {
            p1_add_affine(&mut sum, &ws.arena[slot as usize].export::<F>());
        }
    }
    sum
}

fn multiply(point: &blst_p1_affine, scalar: &BlsScalar) -> blst_p1 {
    let scalar = scalar_to_blst_le_bytes(scalar);
    let mut jacobian = blst_p1::default();
    let mut out = blst_p1::default();
    // SAFETY: valid pointers, and a scalar of `SCALAR_NBITS` bits.
    unsafe {
        blst_p1_from_affine(&mut jacobian, point);
        blst_p1_mult(&mut out, &jacobian, scalar.as_ptr(), SCALAR_NBITS);
    }
    out
}

/// The first [`MULTIPLES`] multiples of finite points: all points, then their
/// doubles, and so on. Returns `None` if one of them is infinity.
fn multiples<F: FpVector>(
    f: F,
    ws: &mut Workspace,
    points: &[blst_p1_affine],
) -> Option<Vec<Point>> {
    let n = points.len();
    let mut multiples = vec![Point::default(); MULTIPLES * n];
    if n == 0 {
        return Some(multiples);
    }
    for (slot, point) in multiples.iter_mut().zip(points) {
        *slot = Point::import::<F>(point);
    }
    let start = |multiple: usize| (multiple - 1) * n;
    for multiple in [1, 2, 4] {
        let (src, dst) = multiples.split_at_mut(start(2 * multiple));
        let doubled = f.run(DoubleAll {
            src: &src[start(multiple)..][..n],
            dst: &mut dst[..n],
            doublings: 1,
        });
        if !doubled {
            return None;
        }
    }
    for sums in [&[(1, 2), (1, 4), (2, 4)][..], &[(3, 4)]] {
        ws.pairs.clear();
        for (a, b) in sums {
            let pairs = (0..n)
                .map(|i| ((start(*a) + i) as u32, (start(*b) + i) as u32));
            ws.pairs.extend(pairs);
        }
        if ws.sum_pairs(f, [&multiples, &[]]) {
            return None;
        }
        for ((a, b), sums) in sums.iter().zip(ws.arena.chunks(n)) {
            multiples[start(a + b)..][..n].copy_from_slice(sums);
        }
    }
    Some(multiples)
}

/// The digits of a half of a scalar, from `1 - MULTIPLES` to `MULTIPLES`. There
/// is no carry out of the last one, as halves are below `0.68 * 2^127`.
fn signed_digits(half: i128) -> [i8; POSITIONS / DIGIT_BITS] {
    let mut rest = half.unsigned_abs();
    let mut carry = 0;
    core::array::from_fn(|_| {
        let digit = (rest & ((1 << DIGIT_BITS) - 1)) as i8 + carry;
        rest >>= DIGIT_BITS;
        carry = i8::from(digit > MULTIPLES as i8);
        let digit = digit - (carry << DIGIT_BITS);
        if half < 0 { -digit } else { digit }
    })
}

/// For both halves of the scalars, and for each group and tooth of a [`Comb`],
/// the subset that belongs to each bit position.
fn subsets(
    scalars: &[BlsScalar; STATIC_POINT_COUNT],
) -> [[[u8; TOOTH_BITS]; GROUPS * TEETH]; 2] {
    let halves = scalars.map(|scalar| {
        let halves = unsigned_halves(&scalar_to_blst_le_bytes(&scalar));
        halves.map(u128::to_le_bytes)
    });
    let mut subsets = [[[0; TOOTH_BITS]; GROUPS * TEETH]; 2];
    for (half, subsets) in subsets.iter_mut().enumerate() {
        for (group, subsets) in subsets.chunks_mut(TEETH).enumerate() {
            let halves = &halves[group * GROUP_LEN..];
            let subsets = subsets.as_flattened_mut().as_chunks_mut::<8>().0;
            for (byte, subsets) in subsets.iter_mut().enumerate() {
                let bytes = core::array::from_fn(|i| halves[i][half][byte]);
                *subsets = transpose_bits(bytes);
            }
        }
    }
    subsets
}

/// Transpose a matrix of eight rows of eight bits.
fn transpose_bits(rows: [u8; 8]) -> [u8; 8] {
    let mut x = u64::from_le_bytes(rows);
    for (shift, mask) in [
        (7, 0x00aa_00aa_00aa_00aa),
        (14, 0x0000_cccc_0000_cccc),
        (28, 0x0000_0000_f0f0_f0f0),
    ] {
        let swap = (x ^ (x >> shift)) & mask;
        x ^= swap ^ (swap << shift);
    }
    x.to_le_bytes()
}

/// Split a canonical scalar into `[r, q]` with `s = r + q * x^2` modulo the
/// group order `x^4 - x^2 + 1`.
fn unsigned_halves(scalar: &[u8; SCALAR_BYTES]) -> [u128; 2] {
    let (r, mut q) = split_scalar(scalar);
    let mut unsigned = r as u128;
    if r < 0 {
        unsigned = unsigned.wrapping_add(X_SQ);
        q -= 1;
    }
    if q < 0 {
        [unsigned + 1, (X_SQ - 1).wrapping_add_signed(q)]
    } else {
        [unsigned, q as u128]
    }
}

#[cfg(test)]
mod tests {
    use dusk_bls12_381::multiscalar_mul::msm_variable_base;
    use ff::Field;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::super::blst_p1_to_g1_affine;
    use super::super::tests::random_points;
    use super::*;

    fn scalars(rng: &mut StdRng, n: usize) -> Vec<BlsScalar> {
        let x_sq = wide(X_SQ);
        let mut scalars = vec![
            BlsScalar::one(),
            -BlsScalar::one(),
            x_sq,
            x_sq - BlsScalar::one(),
            -x_sq,
            wide(1 << 127),
            wide(1 << 127) * wide(1 << 127),
            BlsScalar::from(8),
            BlsScalar::from(9),
        ];
        scalars.resize_with(n.max(9), || BlsScalar::random(&mut *rng));
        scalars.rotate_left(n % 9);
        scalars.truncate(n);
        scalars
    }

    fn wide(x: u128) -> BlsScalar {
        BlsScalar::from_raw([x as u64, (x >> 64) as u64, 0, 0])
    }

    fn reference(points: &[G1Affine], scalars: &[BlsScalar]) -> G1Affine {
        G1Affine::from(msm_variable_base(points, scalars))
    }

    #[test]
    fn halves_and_digits_add_up() {
        let mut rng = StdRng::seed_from_u64(0x5a11_0001);
        for scalar in scalars(&mut rng, 200) {
            let bytes = scalar_to_blst_le_bytes(&scalar);
            let [r, q] = unsigned_halves(&bytes);
            assert_eq!(wide(r) + wide(q) * wide(X_SQ), scalar);

            let (r, _) = split_scalar(&bytes);
            let digits = signed_digits(r);
            assert!(digits.iter().all(|d| (-8..=8).contains(d)));
            let sum = digits
                .iter()
                .rev()
                .fold(0, |sum, digit| sum * 16 + i128::from(*digit));
            assert_eq!(sum, r);
        }
    }

    #[test]
    fn bits_are_transposed() {
        let rows = [0x01, 0x82, 0x03, 0xff, 0x00, 0x10, 0x7e, 0xa5];
        let columns = transpose_bits(rows);
        for (i, row) in rows.iter().enumerate() {
            for (j, column) in columns.iter().enumerate() {
                assert_eq!((row >> j) & 1, (column >> i) & 1);
            }
        }
    }

    #[test]
    fn msm_matches_the_reference_for_every_size() {
        let mut rng = StdRng::seed_from_u64(0x5a11_0002);
        for n in [
            0,
            1,
            2,
            11,
            SMALL_LEN,
            SMALL_LEN + 1,
            SPLIT_LEN,
            SPLIT_LEN + 1,
        ] {
            let mut points = random_points(&mut rng, n);
            let mut scalars = scalars(&mut rng, n);
            for _ in 0..2 {
                assert_eq!(
                    verifier_msm(&points, &scalars, None),
                    reference(&points, &scalars),
                    "{n}"
                );
                if n > 3 {
                    // Points without a contribution, equal and opposite ones.
                    points[0] = G1Affine::identity();
                    scalars[1] = BlsScalar::zero();
                    points[2] = points[3];
                    scalars[2] = scalars[3];
                    points[n - 1] = -points[3];
                }
            }
        }
    }

    #[test]
    fn points_of_a_small_order_are_multiplied_too() {
        // The point (0, 2) has order 3, so its multiples meet infinity.
        let mut bytes = [0; 48];
        bytes[0] = 0x80;
        let outside = G1Affine::from_compressed_unchecked(&bytes).unwrap();
        assert!(!bool::from(outside.is_torsion_free()));

        let mut rng = StdRng::seed_from_u64(0x5a11_0004);
        let mut points = random_points(&mut rng, STATIC_POINT_COUNT + 11);
        points[STATIC_POINT_COUNT + 5] = outside;
        let scalars = scalars(&mut rng, points.len());
        let (fixed, others) = points.split_first_chunk().unwrap();
        let (fixed_scalars, other_scalars) =
            scalars.split_first_chunk().unwrap();
        let comb = Comb::new(fixed);
        assert_eq!(
            verifier_msm(others, other_scalars, Some((&comb, fixed_scalars))),
            reference(&points, &scalars),
        );
    }

    #[test]
    fn small_msm_with_a_comb_matches_the_reference_on_every_engine() {
        let mut rng = StdRng::seed_from_u64(0x5a11_0003);
        let points = random_points(&mut rng, STATIC_POINT_COUNT + 11);
        let (fixed, points) = points.split_first_chunk().unwrap();
        let mut degenerate = *fixed;
        // Subsets with the same sum, and with the sum infinity.
        degenerate[1] = degenerate[0];
        degenerate[2] = -degenerate[0];
        degenerate[9] = degenerate[0];
        degenerate[4] = G1Affine::identity();
        let identities = [G1Affine::identity(); STATIC_POINT_COUNT];
        let blst_points: Vec<_> =
            points.iter().map(g1_affine_to_blst).collect();
        for fixed in [fixed, &degenerate, &identities] {
            for engine in Engine::available() {
                let comb = Comb::with_engine(engine, fixed);
                for _ in 0..4 {
                    let scalars = scalars(&mut rng, STATIC_POINT_COUNT + 11);
                    let (fixed_scalars, scalars) =
                        scalars.split_first_chunk().unwrap();
                    let sum = msm_small(
                        engine,
                        &blst_points,
                        scalars,
                        Some((&comb, fixed_scalars)),
                    );
                    let expected = msm_variable_base(fixed, fixed_scalars)
                        + msm_variable_base(points, scalars);
                    assert_eq!(
                        blst_p1_to_g1_affine(&sum),
                        G1Affine::from(expected),
                        "{engine:?}"
                    );
                }
            }
        }
    }
}
