# `fast-plonk` benchmarks

These tables compare three versions, which make bit-for-bit identical PLONK V3
proofs of the same circuits:

- `master`: upstream [`dusk-network/plonk`](https://github.com/dusk-network/plonk) at `750d38d`
- `08c38d2`: the previous state of this branch, with batched-affine Pippenger MSMs on `blst`
- `fast-plonk`: this branch at `613650b`

## Setup

- **CPU**: Intel Core Ultra 9 275HX, with AVX-IFMA. All runs use 20 threads on 20 cores
  of an otherwise idle machine, under WSL2.
- **Build**: `--profile bench` for generic `x86_64`. The code selects vector instructions at
  run time.
- **Values**: medians. All versions were measured in one session with the same profiler.
- **Circuits**: [`examples/profile_plonk.rs`](examples/profile_plonk.rs) proves circuits
  that use every gadget, and verifies proofs with 32 public inputs.

```bash
# Everything, or only some sections
cargo run --profile bench --example profile_plonk
cargo run --profile bench --example profile_plonk -- 12 16 single batch

# With the stages of each proof
PLONK_STAGE_PROFILE=1 cargo run --profile bench --example profile_plonk -- 16
```

## Proving

| Gates | `master` | `08c38d2` | `fast-plonk` | Fastest | First proof | vs `08c38d2` | vs `master` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `2^12` | 175.8 ms | 44.8 ms | **18.4 ms** | 16.9 ms | 50.0 ms | 2.4× | **9.6×** |
| `2^13` | 312.7 ms | 72.8 ms | **25.9 ms** | 24.1 ms | 70.1 ms | 2.8× | **12.1×** |
| `2^14` | 526.8 ms | 130.0 ms | **40.2 ms** | 38.9 ms | 135.0 ms | 3.2× | **13.1×** |
| `2^15` | 958.1 ms | 224.5 ms | **75.8 ms** | 67.6 ms | 178.6 ms | 3.0× | **12.6×** |
| `2^16` | 1,714.7 ms | 401.6 ms | **118.9 ms** | 116.4 ms | 332.3 ms | 3.4× | **14.4×** |

A `Prover` builds its tables when it needs them. The first proof builds those of the
quotient and of the powers of tau, and the 17th proof builds those of the Lagrange basis.
The medians are over 15 to 31 proofs after the 20th. Those of the older versions, which
build everything in the first proof, are over 7 proofs after the second.

### Stages of a proof of `2^16` gates

Medians of 8 proofs with `PLONK_STAGE_PROFILE=1`:

| Stage | Time | Share | Work |
|---|---:|---:|---|
| `composer` | 4.8 ms | 4% | Compute witnesses and wires, without selectors |
| `wire_ifft` | 3.4 ms | 3% | Interpolate the four wires |
| `wire_msm` | 7.6 ms | 6% | Commit to the wires in the Lagrange basis |
| `perm+z_ifft` | 2.8 ms | 2% | Compute and interpolate the permutation polynomial |
| `z_msm` | 11.4 ms | 9% | Commit to it |
| `quot` | 28.1 ms | 23% | Compute the quotient from `4n` points and a short residue |
| `quot_msm` | 39.8 ms | 32% | Commit to the four parts of the quotient |
| `r4+r5` | 26.7 ms | 21% | Evaluate, linearize and commit to the two opening polynomials |

## Verification

The time does not depend on the size of the circuit. `master` has no batch verification, so
its batches are multiples of a single one.

| Operation | `master` | `08c38d2` | `fast-plonk` | Per proof | vs `08c38d2` | vs `master` |
|---|---:|---:|---:|---:|---:|---:|
| `Proof::from_bytes` | 795 µs | 236 µs | **220 µs** | | 1.1× | **3.6×** |
| `Verifier::verify` | 2,062 µs | 827 µs | **631 µs** | | 1.3× | **3.3×** |
| `verify_batch`, 16 proofs | 33.0 ms | 1.81 ms | **1.35 ms** | 84.4 µs | 1.3× | **24×** |
| `verify_batch`, 32 proofs | 66.0 ms | 2.42 ms | **1.91 ms** | 59.8 µs | 1.3× | **35×** |
| `verify_batch`, 64 proofs | 132 ms | 3.32 ms | **2.31 ms** | 36.1 µs | 1.4× | **57×** |
| `verify_batch`, 256 proofs | 528 ms | 8.79 ms | **4.18 ms** | 16.3 µs | 2.1× | **126×** |
| `verify_batch`, 1024 proofs | 2,112 ms | 26.42 ms | **9.99 ms** | 9.8 µs | 2.6× | **211×** |
| `verify_batch`, 4096 proofs | 8,446 ms | 98.75 ms | **28.23 ms** | 6.9 µs | 3.5× | **299×** |

Proofs with many equal commitments are slower to reject, because additions of equal points
do not vectorize. An MSM over copies of one point takes 2 to 6 times as long as one over
distinct points.

## AMD EPYC Genoa (AVX-512 IFMA)

A shared cloud host with 8 virtual CPUs, so these values vary more:

| Operation | `master` | `08c38d2` | `fast-plonk` | vs `08c38d2` | vs `master` |
|---|---:|---:|---:|---:|---:|
| Prove `2^12` gates | 322.6 ms | 70.7 ms | **22.1 ms** | 3.2× | **14.6×** |
| Prove `2^14` gates | 1,030.4 ms | 233.0 ms | **59.7 ms** | 3.9× | **17.3×** |
| Prove `2^16` gates | 3,428.8 ms | 772.6 ms | **199.1 ms** | 3.9× | **17.2×** |
| `Verifier::verify`, one thread | | 1,531 µs | **1,112 µs** | 1.4× | |

`verify_batch` takes 1.45 ms for 16 proofs, 5.95 ms for 256 and 42.89 ms for 4096. A single
verification uses one thread here, because waking up a second virtual CPU can take longer
than the verification.

## CUDA GPU (`--features gpu-cuda`, RTX 5070 Ti)

Measured in a separate exclusive session on an **NVIDIA GeForce RTX 5070 Ti Laptop GPU**
(12 GB GDDR7, SM 12.0, driver `591.86`) paired with the 275HX (20 threads). GPU proving
medians pool 3 processes (21 for batch verification).

```bash
cargo run --profile bench --features gpu-cuda --example profile_plonk -- 12 16 batch decode wire
PLONK_GPU_PROFILE=1 cargo run --profile bench --features gpu-cuda --example profile_plonk -- 16
```

### GPU Proving

| Gates | Upstream `master` (`750d38d`) | CUDA GPU (min) | vs `master` |
|---|---:|---:|---:|
| `2^12` | 161.53 ms | **5.91 ms** (5.19) | **27.3×** |
| `2^13` | 326.13 ms | **7.69 ms** (7.22) | **42.4×** |
| `2^14` | 647.60 ms | **11.16 ms** (9.53) | **58.0×** |
| `2^15` | 1,074.70 ms | **15.05 ms** (14.43) | **71.4×** |
| `2^16` | 2,073.60 ms | **25.87 ms** (24.93) | **80.2×** |

At `2^16` gates (`PLONK_STAGE_PROFILE=1`, separate run totaling 26.1 ms): `composer` 4.3 ms
(CPU), `gpu_wires` 5.9 ms, `gpu_perm` 2.5 ms, `gpu_quot` 9.2 ms, `gpu_evals` + `gpu_open`
4.0 ms. Pure CUDA-event kernel time (`PLONK_GPU_PROFILE=1`) totals **4.72 ms** at `2^12` and
**19.17 ms** at `2^16` (MSMs 12.82 ms, quotient eval 2.56 ms, NTTs 2.13 ms, openings/evals
0.88 ms, permutation 0.55 ms, wire/blinding/split 0.23 ms). Cold setup for the first proof of
a `Prover` adds 21 ms of GPU time plus uploads.

### GPU Batch Decoding and Verification (32 PI)

| Operation | Proofs | Upstream estimate* | CUDA GPU (µs/proof) | vs `master` |
|---|---:|---:|---:|---:|
| `Proof::from_bytes_batch` | 256 | 222.7 ms | **2.79 ms** (10.9) | **80×** |
| | 1,024 | 890.9 ms | **3.33 ms** (3.3) | **268×** |
| | 4,096 | 3,563.5 ms | **7.63 ms** (1.9) | **467×** |
| `Verifier::verify_batch` | 256 | 652.8 ms | **3.41 ms** (13.3) | **191×** |
| | 1,024 | 2,611.2 ms | **6.49 ms** (6.3) | **402×** |
| | 4,096 | 10,444.8 ms | **15.45 ms** (3.8) | **676×** |
| `Verifier::verify_batch_from_bytes` | 256 | 875.5 ms | **3.27 ms** (12.8) | **268×** |
| | 1,024 | 3,502 ms | **4.96 ms** (4.8) | **706×** |
| | 4,096 | 14,008 ms | **14.15 ms** (3.5) | **990×** |

\* Upstream estimates scale single-proof decoding (~870 µs) and verification (~2,550 µs)
linearly. Calling `from_bytes_batch` followed by `verify_batch` separately on the GPU takes
5.57 ms, 7.95 ms, and 23.44 ms, so the fused VRAM path saves 9.29 ms at 4,096 proofs.

## How it works

- **Vectors**: base-field and scalar-field arithmetic runs on 8 elements at once with
  AVX-512 IFMA, and on 4 with AVX-IFMA. Without these, it uses ADX and BMI2 assembly on
  `x86_64`, and `blst` or portable code elsewhere.
- **Commitments**: a GLV Pippenger MSM over tables of multiples of the commit key. It sums
  its buckets in affine coordinates, with one field inversion per 1024 additions. Wires
  are committed to in the Lagrange basis, where most witnesses are small.
- **Quotient**: computed from its values on four cosets, instead of on eight, and a residue
  for the few coefficients above `4n`.
- **Verification**: a table of subset sums (192 KiB per `Verifier`) covers the fixed points
  of a circuit. The other points are summed up per bit position with affine additions. Up
  to 512 points are split into groups of up to 48 for different threads, and more use
  Pippenger buckets.
- **Batches**: proofs are weighed with powers of one challenge, and share one MSM per side
  and one pairing check.

## Checks

```bash
make cq             # formatting and clippy
make test           # default and all features
make test-32        # 32-bit target
make no-std         # thumbv6m, with and without alloc
make doc doc-internal build-benches run-examples

# Without C and assembly, and without std
cargo test --release --no-default-features --features std --lib --test composer --test batch_verification
cargo test --release --no-default-features --features alloc --test composer --test batch_verification
```

The tests `deterministic_v3_proof_matches_master_digest` and
`deterministic_v3_proofs_of_large_mixed_circuits_match_master_digests` compare proofs with
digests from `master`, the latter for circuits of `2^12`, `2^14` and `2^16` gates.
