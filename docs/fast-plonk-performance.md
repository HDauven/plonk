# Accelerating Dusk PLONK V3 Proving and Verification on SIMD CPUs and CUDA GPUs

*December 29, 2026*

## Summary

This note documents the architecture, algebraic methods, and measured performance of two optimization layers of `dusk-plonk` over BLS12-381: a vectorized CPU implementation (`fast-plonk`, commit `8db983f`) and an opt-in zero-dependency CUDA/PTX backend (`gpu-cuda`, unified on top of `fast-plonk` at `6d6a825`). Both preserve the Dusk PLONK V3 wire format, Merlin transcript schedule, blinding degrees, and exact proof bytes of upstream `dusk-network/plonk` (`master`, `750d38d`), verified against pinned BLAKE2b-512 digests at $2^{12}$, $2^{14}$, and $2^{16}$ gates.

The gains come from five architectural changes applied without altering the proof system:

1. **Vectorized multi-limb arithmetic.** On CPUs, base-field ($\mathbb{F}_p$) and scalar-field ($\mathbb{F}_r$) operations run 4-wide on AVX-IFMA and 8-wide on AVX-512 IFMA with shortened Montgomery carry chains. On GPUs, Rust emits a single register-resident PTX module using two-column 32-bit carry-save Montgomery products with zero `.local` stack spills.
2. **Precomputed-table GLV affine MSMs and Lagrange wire commitments.** Scalars split into signed 128-bit GLV halves and accumulate into shared bucket sets through precomputed window tables. On CPUs, affine bucket sums amortize one `blst` field inversion across up to 1,024 additions, and wire commitments switch to the Lagrange basis after 16 proofs. On GPUs, fixed-base window tables, longest-first bucket scheduling, and halving-range reductions execute asynchronously in VRAM.
3. **Lower-cost quotient evaluation and polynomial residency.** The CPU `std` prover reconstructs the quotient from $4n$ coset evaluations plus a 16-point residue instead of $8n$ evaluations, shifting unsatisfied-circuit detection to a probabilistic check in round 5. The GPU prover retains all polynomial arrays in device memory across all five rounds, avoiding host-device polynomial transfers.
4. **Selector-free circuit synthesis.** During proving, gadgets defer twelve-selector `Constraint` construction behind closures that run only during compilation, replace per-digit field accumulations with integer shifts, and evaluate JubJub operations on ADX arithmetic with precomputed generator tables.
5. **Batched and fused verification.** Single-circuit and cross-circuit batch verification bind each proof through its own replayed `u_challenge`, weight proofs by powers of a single Fiat-Shamir challenge (batching error $< m / 2^{254}$), and share one MSM per pairing side and one pairing check. On the GPU, `Verifier::verify_batch_from_bytes` decodes compressed G1 points with exact prime-order subgroup checks directly into VRAM while the CPU replays transcripts, removing host-device point round-trips.

On an Intel Core Ultra 9 275HX (20 threads, `--profile bench`), steady-state proving of a $2^{16}$-gate mixed circuit drops from 1,714.7 ms on `master` to 118.9 ms on CPU (`14.4×`), and from 2,073.6 ms (earlier baseline) to 25.87 ms on an RTX 5070 Ti Laptop GPU (`80.2×`). On an 8-vCPU AMD EPYC Genoa host with AVX-512 IFMA, $2^{16}$-gate CPU proving drops from 3,428.8 ms to 199.1 ms (`17.2×`). Single verification drops from 2,062 µs to 631 µs on CPU (`3.3×`). Verifying 4,096 proofs drops to 28.23 ms on CPU (6.9 µs/proof, decoded) and to 14.15 ms end-to-end from encoded bytes on the RTX 5070 Ti (3.5 µs/proof, `990×` against 4,096 serial upstream decodes and verifications).

`gpu-cuda` (`6d6a825`) stacks directly on `fast-plonk` (`f8c1891`), so GPU builds fall back to the SIMD CPU engine when no GPU is present or below dispatch thresholds. The GPU benchmark session in Section 7.2 was recorded on the same PTX kernels prior to rebasing onto the SIMD CPU engine (over the pre-SIMD `08c38d2` CPU base), so Sections 7.1 and 7.2 keep their measurement sessions strictly separate.

---

## 1. Notation and Fixed Protocol Invariants

### 1.1 Notation

| Symbol | Meaning |
|---|---|
| $p, r$ | BLS12-381 base-field ($\lceil\log_2 p\rceil = 381$) and scalar-field ($\lceil\log_2 r\rceil = 255$) moduli |
| $x_0$ | BLS12-381 curve parameter $x_0 = -\mathtt{0xd201000000010000}$, with $r = x_0^4 - x_0^2 + 1$ |
| $\beta_\phi \in \mathbb{F}_p$ | Cube root of unity defining $\phi(x, y) = (\beta_\phi x, y)$, acting as $[-x_0^2]$ on $\mathbb{G}_1$ |
| $n = 2^k, H = \langle\omega\rangle$ | Proving domain of size $n$ (constraint count rounded up to a power of two) |
| $Z_H(X)$ | Vanishing polynomial $X^n - 1$ over $H$ |
| $g$ | Multiplicative generator `GENERATOR` of $\mathbb{F}_r^*$ |
| $\tau, [a]_1, [a]_2$ | SRS secret $\tau$ and scalar multiples of the $\mathbb{G}_1, \mathbb{G}_2$ generators |
| $Z(X)$ | Grand-product permutation polynomial |
| $\zeta$ | Evaluation challenge (`z_challenge` in code); $u$ is the opening batch challenge (`u_challenge`) |
| $\eta$ | Primitive 16-th root of unity used by the CPU four-coset residue |
| $M, S$ | One multiplication and one squaring in $\mathbb{F}_p$ |
| $L$ | CPU vector lane count ($L = 4$ on AVX-IFMA, $L = 8$ on AVX-512 IFMA) |

### 1.2 Wire Encoding, Transcript Schedule, and Blinding

Every optimization keeps the Dusk PLONK V3 proof format and transcript invariant. For a fixed circuit, setup, application label, witness, and RNG stream, the upstream reference, CPU SIMD, and CUDA backends produce byte-identical proofs. Blinding scalars are sampled once before backend dispatch; if a GPU round fails, the CPU restarts from those same blinders and the initial transcript.

A serialized proof occupies $11 \cdot 48 + 15 \cdot 32 = 1{,}008$ bytes: 528 bytes for eleven compressed $\mathbb{G}_1$ commitments (four wires, permutation $Z$, four quotient parts, and two opening witnesses) followed by 480 bytes for fifteen field evaluations. Public inputs travel separately. The scalar order on the wire differs from the order absorbed into Merlin. Defining five ordered lists:

| List | Polynomials | Evaluation point |
|---|---|---|
| $A$ | $a, b, c, d$ | $\zeta$ |
| $B$ | $a, b, d$ | $\zeta\omega$ |
| $C$ | $q_{\mathrm{arith}}, q_c, q_l, q_r$ | $\zeta$ |
| $D$ | $\sigma_1, \sigma_2, \sigma_3$ | $\zeta$ |
| $E$ | $Z$ | $\zeta\omega$ |

serialization writes $A, B, C, D, E$, while Merlin absorbs $A, D, E, B, C$. The V3 base transcript binds the application label, constraint count, eleven selector commitments, four permutation commitments (with $\sigma_4$ in the fourth slot; V1 and V2 retain legacy $\sigma_1$ seeding), and verifier-key circuit size. Both parties then follow the fixed challenge schedule:

| Absorbed in order | Drawn in order |
|---|---|
| Public inputs in circuit order, then wire commitments $a, b, c, d$ | $\beta$, re-append $\beta$ under `beta`, draw $\gamma$ |
| Permutation commitment $Z$ | $\alpha$, then range, logic, fixed-base, and variable-base separation challenges |
| Quotient commitments $T_0, T_1, T_2, T_3$ | $\zeta$ |
| All 15 evaluations in Merlin order | $v, v_w$ |
| Opening commitments $W_\zeta, W_{\zeta\omega}$ | $u$ (verifier) |

Each witness and permutation interpolant $f$ is masked by $b_f(X) Z_H(X)$ with mask degrees $(2, 2, 1, 2, 2)$ for $(a, b, c, d, Z)$, consuming eleven wire blinders and three permutation blinders. Three additional blinders $b_0, b_1, b_2$ mask the split quotient with $Y = X^n$:

$$
T_0 + b_0 Y, \qquad T_1 - b_0 + b_1 Y, \qquad T_2 - b_1 + b_2 Y, \qquad T_3 - b_2,
$$

cancelling in $\sum_{j=0}^3 Y^j T_j$. Because the permutation numerator multiplies five blinded polynomials of degrees at most $(n+2, n+2, n+1, n+2, n+2)$, its degree is at most $5n + 9$. Dividing by $Z_H(X)$ gives $\deg T \le 4n + 9$ for every satisfied assignment, so $T_3$ reaches degree at most $n + 9$.

### 1.3 Bit-Exact Compatibility Regressions

Two regression suites lock byte-exact parity against upstream `750d38d`:

- `deterministic_v3_proof_matches_master_digest` checks a small circuit on every build configuration.
- `deterministic_v3_proofs_of_large_mixed_circuits_match_master_digests` (`tests/composer.rs`) exercises mixed circuits containing all gate types using setup seed `0x9235_e702`, proof seed `0x9235_e703`, and label `proof-compatibility`:

| Domain | Circuit repetitions | BLAKE2b-512 digest of serialized V3 proof (from upstream `750d38d`) |
|---|---:|---|
| $2^{12}$ | 5 | `7bd438e229d9b30fb203a30a9c33da3e4994a128343a06fc3401ce0cb23014f43e92fb4397e8095ec0352d2a3f78d5473c753c74fc5797da76307f8e431af43f` |
| $2^{14}$ | 18 | `93e9b051888f262ee2046e0e71d5bdae9753b6740ebeb11da53c70d0754352223063d2d12a45cf4dec2d5e9c1ef752fa0750f406c2efd1ba0bb335b8aa530fd2` |
| $2^{16}$ | 60 | `3bf99a69bed87173c10e689de9a4ee4976f798475a70514abc751ac226beb425a4d674f8724ac58a7a0bb23da5e4176effc54f24703c6ac33395b0376534b613` |

On `gpu-cuda`, a separate test requires execution on the actual GPU (without permitting CPU fallback) and verifies byte equality against the CPU prover at $2^{12}$, $2^{13}$, and $2^{14}$. There is one intentional divergence from `750d38d` on both branches: on a four-row circuit where the linear and quadratic permutation blinders are zero and the constant blinder is nonzero, upstream inferred a 2-element domain from `z_poly.degree() - 2` and produced an invalid proof; both branches pass the true domain.

---

## 2. Selector-Free Circuit Synthesis

Before optimization, circuit synthesis (`composer`) took 12.3 ms at $2^{16}$ gates on a single CPU thread. Because synthesis stays on the CPU even when proving on a GPU, it became a primary bottleneck once GPU proving dropped below 35 ms.

### 2.1 Deferred Selector Construction

Each `Constraint` carries twelve field coefficients: six arithmetic selectors, a public input, and five gate-type selectors. Proving needs only witness values, four wire indices per row, and sparse public inputs; the selector polynomials already live in the `ProverKey`. Previously, every gadget built all twelve selectors per row (each integer selector requiring a Montgomery conversion), only for the proving path to drop them.

Gadgets now emit rows through a single helper:

```rust
fn append_row(
    &mut self,
    wires: [Witness; 4],
    complete: impl FnOnce(Constraint) -> Constraint,
)
```

In proving mode, `append_row` stores the four 32-bit witness indices (16 bytes per row) and skips `complete` and copy-permutation bookkeeping. In compilation mode (and under `feature = "debug"`, where the debugger records selectors), it invokes `complete` to populate the full gate. Sharing one gadget definition prevents compilation and proving layouts from drifting apart. Public row-insertion APIs (`append_gate`, `gate_add`, `gate_mul`) still take caller-built constraints and short-circuit multiplications when a selector equals $0$, $1$, or $-1$.

### 2.2 Witness Arithmetic and Synthesis Verification

Four targeted witness-generation changes eliminate the remaining synthesis overhead:

- **Integer-shifted bit accumulators.** Range and logic gates compute $\lfloor s / 2^{b - 2(i+1)} \rfloor$ by shifting the canonical 256-bit integer directly and converting once to Montgomery form, replacing per-digit field conversions and multiplications by four.
- **ADX JubJub operations and generator tables.** `src/composer/jubjub.rs` evaluates extended Edwards operations over inline x86-64 ADX/BMI2 multiplication (with a portable fallback), batch-normalizing all 504 points of a variable-base scalar multiplication or 257 points of a fixed-base multiplication with one field inversion. Precomputed tables of $[2^i]G$ ($0 \le i < 256$, roughly 48 KiB each, derived) are cached for `GENERATOR` and `GENERATOR_NUMS`. Fixed-base multiplication by a secret scalar retains branchless addend selection.
- **Public-scalar subgroup check.** `append_constant_point` checks prime-order ($\ell$) subgroup membership via $[\ell - 1]P = -P$ using a non-adjacent form ladder (allowed to branch because the constant point and $\ell - 1$ are public) paired with an explicit curve-equation check.
- **Sorted public-input vector.** Rows with public inputs arrive in ascending row order, replacing the `HashMap<usize, BlsScalar>` with a sorted `Vec<(usize, BlsScalar)>` queried by binary search.

Two tests pin synthesis equivalence across every gadget and six edge-case input sets (including $0$, $-1$, identity, order-2 points, and off-curve inputs): `proving_synthesizes_like_compiling` checks exact witness, wire, and public-input equality between both modes, and `synthesis_matches_golden` pins one BLAKE2b-256 digest (`b7dc3e51a1573415dbc9117df07a782c00ab62b8a1b92da10df4e1b174092774`) over all witnesses, wires, public inputs, and all eleven selectors against the pre-refactor implementation. At $2^{16}$ gates, synthesis drops to 4.3 ms on `gpu-cuda` and 4.8 ms on `fast-plonk`.

---

## 3. CPU Vectorized Field Arithmetic (`fast-plonk`)

### 3.1 IFMA Lanes and Radix-$2^{52}$ Representation

`src/simd.rs` abstracts 64-bit integer vectors exposing the two IFMA fused multiply-accumulate instructions:

$$
\mathrm{lo}(c, a, b) = c + (ab \bmod 2^{52}), \qquad
\mathrm{hi}(c, a, b) = c + \lfloor ab / 2^{52} \rfloor,
$$

reading the low 52 bits of $a$ and $b$ into a 64-bit accumulator $c$. Two implementations are compiled into a generic `x86_64` binary and selected at runtime via `is_x86_feature_detected!`: `AvxIfma` ($L = 4$, requiring `avx2` + `avxifma`, used on the Intel Core Ultra 9 275HX) and `Avx512Ifma` ($L = 8$, requiring `avx2` + `avx512f` + `avx512ifma`, used on AMD EPYC Genoa). Holding a token of either type proves ISA availability; generic kernels inline directly into `#[target_feature]` wrappers. Each vector holds one limb of $L$ independent elements, so arithmetic never shuffles across lanes.

| Property | $\mathbb{F}_p$ (`src/blst_backend/simd.rs`) | $\mathbb{F}_r$ (`src/fr_vector.rs`) |
|---|---|---|
| Vector limbs | $8 \times 52$ bits | $5 \times 52$ bits |
| Vector Montgomery radix | $R_p = 2^{416}$ | $R_r = 2^{260}$ |
| Slack $R / m$ | $R_p / p > 2^{35}$ | $R_r / r \approx 35.3$ |
| Packed storage | $6 \times 64$ bits, radix $2^{416}$, unreduced | $4 \times 64$ bits, radix $2^{256}$, canonical |
| Scalar-code radix | $2^{384}$ (`blst`) | $2^{256}$ (`BlsScalar`) |

**Base field.** For clean inputs (all limbs $< 2^{52}$), Montgomery reduction satisfies $(ab + mp) / 2^{416} < p + ab / 2^{416}$. Whenever $ab < 2^{15} p^2$, the excess stays below $2^{-20} p$, eliminating final conditional subtractions. Point coordinates stay below $2p + 2^{365}$, and subtractions add a $2^{54}$-biased multiple of $p$ to avoid borrow chains. Precomputed points remain in $2^{416}$ form; converting to or from `blst` ($2^{384}$) costs one `blst` multiplication ($2^{416} \bmod p$ on import, $2^{352}$ on export).

**Scalar field.** Polynomials stay in canonical `BlsScalar` layout ($\bar{a} = a \cdot 2^{256} \bmod r$) so vector and scalar stages share memory without conversion passes. Because vector multiplication divides by $2^{260}$ instead of $2^{256}$,

$$
\mathrm{mul}(\bar{a}, \bar{b}) = \bar{a}\bar{b}\,2^{-260} = \overline{ab}/16.
$$

Precomputed operands (twiddles, challenges, selector evaluations) store a factor of `SCALE` $= 16$ so outputs carry the exact $2^{256}$ scaling. Because $R_r / r \approx 35.3$ is tighter than in $\mathbb{F}_p$, every kernel documents operand bounds in multiples of $r$ below $35r$; a `Checked` test engine executes the exact same generic kernels while asserting every intermediate bound.

### 3.2 Shortened Carry-Chain Multiplication

Interleaved CIOS Montgomery multiplication creates a loop-carried dependency on the lowest limb across seven multiply-adds, a shift, and an addition per round, leaving multiply ports idle under out-of-order execution. Commit `8adcbb8` separates multiplication into two phases:

1. **Full product columns.** Accumulate all 16 columns $t_k = \sum_{i+j=k} \mathrm{lo}(a_j b_i) + \sum_{i+j=k-1} \mathrm{hi}(a_j b_i)$ ($0 \le k < 16$) with no interleaved reduction: 128 multiply-adds for a product, 72 for a squaring (derived).
2. **Column reduction (`reduce_wide`).** Clear columns $i = 0, \dots, 7$ in sequence with $q_i = t_i (-p^{-1}) \bmod 2^{52}$ and $t \leftarrow t + q_i p 2^{52 i}$. Because $t_i + (q_i p_0 \bmod 2^{52})$ is divisible by $2^{52}$, its carry into column $i + 1$ depends only on $t_i$:

$$
\frac{t_i + (q_i p_0 \bmod 2^{52})}{2^{52}} = \left\lceil \frac{t_i}{2^{52}} \right\rceil = \left\lfloor \frac{t_i + 2^{52} - 1}{2^{52}} \right\rfloor.
$$

Dropping the cancelled low multiply-add splits the update of column $i + 1$ into two independent sums:

$$
t_{i+1} \leftarrow \mathrm{lo}(t_{i+1}, q_i, p_1) + \mathrm{hi}\!\left(\lceil t_i / 2^{52} \rceil, q_i, p_0\right).
$$

This reduces the per-round critical path from seven multiply-adds to two multiply-adds and one addition. Total cost is 256 multiply-adds per $\mathbb{F}_p$ product and 200 per squaring (derived), with every column bounded below $2^{58}$ before a single final carry pass. On AVX-IFMA, this cut table-MSM time by roughly a quarter.

The five-limb $\mathbb{F}_r$ multiplier adds two further reductions: because $r \equiv 1 - 2^{32} \pmod{2^{52}}$ satisfies $(1 - 2^{32})(1 + 2^{32}) \equiv 1 \pmod{2^{52}}$, the quotient digit $q_i = -(t_i + 2^{32} t_i) \bmod 2^{52}$ needs no multiplication; and `dot` accumulates up to $K \le 16$ products before running one shared reduction.

### 3.3 Runtime Dispatch and Fallbacks

Each field dispatches independently:

- **$\mathbb{F}_p$**: `Avx512Ifma` $\to$ `AvxIfma` $\to$ `Scalar` (`blst` assembly on `x86_64` and `aarch64`). Without `blst-backend`, commitments use pure-Rust `dusk-bls12_381`.
- **$\mathbb{F}_r$**: `Avx512Ifma` $\to$ `AvxIfma` (both for $\ge 64$ elements) $\to$ `Adx` (inline 4-limb `mulx`/`adcx`/`adox` assembly in `src/fast_fr.rs`) $\to$ `Portable` (128-bit Rust). Crate-local ADX/BMI2 assembly covers $\mathbb{F}_r$ only. Inversions in both fields use `blst`'s binary Euclidean routine when `blst-backend` is enabled.

---

## 4. CPU Prover Architecture (`fast-plonk`)

### 4.1 Precomputed-Table GLV Affine MSM

On BLS12-381 $\mathbb{G}_1$, $\phi(X, Y) = (\beta_\phi X, Y) = [-x_0^2](X, Y)$. `split_scalar` decomposes each scalar into two signed 128-bit halves:

$$
s \equiv u + v x_0^2 \pmod r, \qquad |u|, |v| < 0.68 \cdot 2^{127}, \qquad [s]P = [u]P - [v]\phi(P).
$$

Both halves recode into $W = \lceil 128/w \rceil$ signed digits in $(-2^{w-1}, 2^{w-1}]$ with zero carry out of the top window. For fixed prover bases $P_0, \dots, P_{m-1}$, `MsmTable` precomputes $T_{k, i} = [2^{wk}] P_i$ ($0 \le k < W$), using $w = 13$ ($W = 10$, 4,096 buckets, 15.0 MiB at $2^{14}$) for $m < 2^{15}$ and $w = 16$ ($W = 8$, 32,768 buckets, 48.0 MiB at $2^{16}$, derived at 96 bytes/point) for $m \ge 2^{15}$. All windows share a single bucket set with zero inter-window doublings, and $\phi$ is applied once per bucket sum:

$$
\sum_i [s_i] P_i = \sum_{b=1}^{2^{w-1}} [b]\!\left(B^{(u)}_b - \phi\!\left(B^{(v)}_b\right)\right).
$$

Scalars recode in chunks of 1,024 and partition into bucket ranges (~12,288 digits per task). Each task reduces its buckets in rounds by pairing independent points inside each bucket half and adding up to 1,024 pairs in affine coordinates with one Montgomery batch inversion (`blst_fp_eucl_inverse`): $5M + 1S$ per addition ($3M$ for Montgomery's trick plus $2M + 1S$ for the chord formula), with two interleaved product chains per vector lane to hide multiply latency. Partitioning first ensures skewed digits still form full batches. The final running sum $\sum_b [b] B_b$ runs one bucket block per lane using complete homogeneous formulas (Renes, Costello, and Batina).

If any pair in a batch has $X_1 = X_2$ ($P_1 = \pm P_2$), the batch product vanishes before inversion and `AddBatch` leaves inputs untouched. `add_batch` bisects the batch recursively; sub-batches of $\le 32$ pairs that still collide fall back to scalar complete additions (`add_pairs_complete`). This isolates occasional collisions without losing vectorization on the remaining pairs and keeps worst-case hostile input cost linear (2 to 6 times slower on repeated copies of one point).

### 4.2 Lagrange Wire Commitments and Deadlock-Free Lazy Initialization

A blinded wire $w(X) + b(X)(X^n - 1)$ with $w(\omega^i) = w_i$ has full-width monomial coefficients even when most witnesses are zero or small integers. Evaluating in the Lagrange basis,

$$
\Big[w(\tau) + b(\tau)(\tau^n - 1)\Big]_1 = n^{-1}\!\left(\sum_{i<n} [w_i]\,[n L_i(\tau)]_1 + \sum_{j<3} [b_j]\, n\big([\tau^{n+j}]_1 - [\tau^j]_1\big)\right),
$$

skips zeros and emits only as many digits per witness as its bit length requires (cutting four $2^{16}$ wire commitments to 7.6 ms, versus 39.8 ms for the four full-scalar quotient parts). The scaled Lagrange bases $[n L_i(\tau)]_1$ are computed by an affine Stockham $\mathbb{G}_1$ FFT (`src/blst_backend/g1_fft.rs`) using GLV-split odd 4-bit twiddles and 512-butterfly batched inversions, applying $n^{-1}$ once per commitment.

`CommitTables` stores both tables in `OnceLock` cells shared via `Arc` across all clones of a `Prover`. The first proof builds the monomial table; the 17th proof builds the Lagrange table (a 16-proof threshold bounds total cost to roughly twice the offline optimum against a ~20-proof break-even at $2^{16}$). Table construction cannot run on the caller's Rayon pool: a worker waiting on a table build could work-steal another proof that blocks on the same `OnceLock`, deadlocking the thread. `get_or_build` (`src/util.rs`) spawns a dedicated OS thread that enters a fresh temporary Rayon pool of matching size, so waiting callers block without stealing dependent jobs.

### 4.3 Quotient on Four Cosets Plus a 16-Point Residue

For any satisfied circuit, the quotient $t(X) = N(X) / Z_H(X)$ has $\deg t \le 4n + 9$. Evaluating on $8n$ points only exists to capture the ten coefficients above $4n - 1$ (and, in the reference prover, to detect unsatisfied circuits by degree). Dividing $t$ by $X^{4n} - g^{4n}$ gives unique polynomials

$$
t(X) = u(X) + \left(X^{4n} - g^{4n}\right) h(X), \qquad \deg u < 4n, \quad \deg h \le 9. \tag{1}
$$

Let $\omega_{4n}$ satisfy $\omega_{4n}^4 = \omega$, $s_j = g \omega_{4n}^j$ ($0 \le j < 4$), and $\iota = \omega_{4n}^n$. The second term vanishes on the four cosets $s_j H$, so $u(X) = \sum_{k<4} X^{kn} u_k(X)$ is determined by four size-$n$ inverse transforms $v_{j, i}$ followed by one radix-4 butterfly per coefficient index $i$:

$$
u_{k, i} = \frac{g^{-nk}}{4} \sum_{j<4} \iota^{-jk} v_{j, i}, \qquad 0 \le k < 4,\quad 0 \le i < n. \tag{2}
$$

Precomputed tables fold $s_j^{-i}$, $\tfrac{1}{4}$, and $(s_j^n - 1)^{-1}$ together, producing the four chunks $u_0, \dots, u_3$ directly while reusing memory across cosets.

To recover $h$ ($\deg h \le 9$), the prover evaluates (1) at 16 points $y_l = g^2 \eta^l$ ($\eta^{16} = 1$, disjoint from the four cosets):

$$
h(y_l) = \frac{N(y_l)/Z_H(y_l) - u(y_l)}{y_l^{4n} - g^{4n}}.
$$

Because every $y_l$ satisfies $y_l^{16} = g^{32}$, reducing any polynomial modulo $X^{16} - g^{32}$ preserves its value at all 16 points at the cost of one vectorized multiply per input coefficient, followed by 16-term Horner evaluation (and similarly modulo $X^{16} - (\omega g^2)^{16}$ for shifted wire arguments). Ten rows of a 16-point inverse DFT yield $h_0, \dots, h_9$, and assembly sets $t_i = u_i - g^{4n} h_i$ ($0 \le i < 10$), $t_i = u_i$ ($10 \le i < 4n$), and $t_{4n+i} = h_i$ ($0 \le i < 10$). Total numerator evaluations drop from $8n$ to $4n + 16$. When $Z_H \mid N$, (1) is an exact polynomial identity, so `t` matches the reference coefficient by coefficient.

**Trade-off on unsatisfied-circuit detection.** On $8n$ points, an unsatisfied numerator $N = q Z_H + \rho$ ($\rho \ne 0, \deg \rho < n$) interpolates to $q + \rho \sum_{j=0}^7 X^{jn} / (g^{8n} - 1)$, pushing $\deg \ge 7n$ and yielding an exact round-3 rejection. On $4n$ points, the error term $\rho \sum_{j=0}^3 X^{jn} / (g^{4n} - 1)$ has degree below $4n$ and leaves no degree signature. Since commit `9701b59`, the `std` CPU prover detects unsatisfied circuits in round 5 instead: synthetic division of $F(X) = \Lambda(X) + \sum_{i=1}^{11} v^i f_i(X)$ by $X - \zeta$ yields the remainder $F(\zeta)$ for free, and the prover checks $F(\zeta) \stackrel{?}{=} -r_0 + \sum_i v^i f_i(\zeta)$ (equivalently $N(\zeta) = t'(\zeta) Z_H(\zeta)$), returning `Error::CircuitUnsatisfied` on mismatch. For an unsatisfied circuit, $D = N - t' Z_H$ is nonzero of degree $\le 5n + 9$, fixed before $\zeta$ is drawn, so the prover misses an unsatisfied input with probability at most

$$
\frac{5n + 9}{r} \approx 2^{-236.5} \quad (n = 2^{16}).
$$

This changes prover self-rejection from exact to probabilistic (and defers it past wire, permutation, and quotient commitments), without affecting verifier soundness. The exact $\deg \ge 7n$ test remains active in `no_std` builds and in `gpu-cuda`.

### 4.4 Vectorized FFTs, Permutation, Linearization, and Openings

- **Six-step matrix FFT (`src/fr_fft.rs`).** Views $n = R \cdot C$ ($C = 2^{\lceil k/2 \rceil}$) as a matrix and transforms $L$ adjacent columns or rows per vector operation using radix-4 butterflies with lazy additions (inputs up to $2r$, outputs up to $8r$) and no intra-butterfly shuffles.
- **Single-inversion permutation (`src/compiler/prover/permutation.rs`).** Computes $Z(\omega^i) = \left(\prod_{l<i} \nu_l\right)\!\left(\prod_{l\ge i} \mu_l\right)\!\left(\prod_{l<n} \mu_l\right)^{-1}$ over segments of up to 256 rows per lane with one global inversion instead of per-row batch inversion; factors of `SCALE` cancel identically between numerator and denominator.
- **Fused linearization and block Ruffini (`src/fr_poly.rs`).** Opening evaluations reduce modulo $X^{16} - y^{16}$ in vectors before 16-term Horner. `divide_combination` sums the 16 linearization terms plus 11 opening terms in blocks of 1,024 coefficients via 8-term `dot` reductions without materializing the full linearization polynomial, evaluates block remainders in vectors, and runs scalar Ruffini division in parallel across blocks.

---

## 5. CUDA Driver and Programmatic PTX Engine (`gpu-cuda`)

### 5.1 Zero-Dependency Driver Wrapper and Zero-Spill PTX

Enabling `--features gpu-cuda` pulls in only `libc` (besides `std` and `blst-backend`). `src/gpu_cuda/driver.rs` loads `libcuda.so.1` (checking standard Linux and WSL paths and `libcuda.so`) via `libc::dlopen` and resolves CUDA Driver API symbols dynamically, requiring no `nvcc`, CUDA Toolkit, or bindings crate. `PLONK_CUDA_DEVICE` selects the ordinal (default `0`).

Rust generates one PTX module (`.version 7.5`, `.target sm_70`, `.address_size 64`) and JIT-compiles it through `cuModuleLoadDataEx`. `gpu_cuda_kernels_use_no_stack` queries `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES` across all 26 compiled kernels (9 MSM, 5 NTT/quotient, 11 prover, 1 decoder) and asserts zero bytes of local-memory spill on the active device and driver.

### 5.2 Stream Synchronization, Async Staging, and Fallback

The GPU runtime maintains three arenas (proving, variable-base MSM, decoding), each owning a CUDA stream created with flags `0` and reusable buffers. Three host-safety invariants govern asynchronous execution:

- **Disjoint async staging (`Staging` / `CudaHostBuf::tail_mut`).** `Staging` allocates 4,096 64-bit words on both host (pinned with heap fallback, guarded by `checked_mul` and `<= isize::MAX`) and device before any upload. Each `push` borrows only the unused tail `[used..4096)` via `tail_mut`, so no push can resize backing storage or form a mutable slice over the `[0..used)` prefix being read by in-flight DMA.
- **Unwind-safe synchronization (`SyncOnDrop`).** `SyncOnDrop` synchronizes the stream before buffers or arena locks drop, including on CUDA errors or panics in overlapped CPU work, and destroys pending profile events on early exit. `GpuProof::drop` likewise synchronizes the prover stream.
- **Deadlock-free contention and retryable upload.** Rayon workers call `try_lock` on GPU arenas and fall back to CPU on contention so a worker never blocks waiting for an arena holder that needs Rayon to complete; non-Rayon threads block normally. Driver availability is cached process-wide, while each `Prover` holds an `Arc<OnceLock<GpuCircuit>>` that stays empty after a transient VRAM allocation failure so subsequent proofs can retry.

### 5.3 Two-Column 32-Bit Carry-Save Montgomery Arithmetic

On 64-bit GPUs, native integer multiply-add hardware is 32-bit (`mad.lo.cc.u32` / `madc.hi.u32`). `src/gpu_cuda/ptx.rs` represents $\mathbb{F}_p$ in $L = 12$ and $\mathbb{F}_r$ in $L = 8$ words of 32 bits ($B = 2^{32}$, $R = B^L$). For a dot product $S = \sum_j a_j b_j$ satisfying $S < R m$ and $\sum_j a_j < R - m$, round $i$ computes

$$
U_i = T_i + \sum_j a_j b_{j, i}, \qquad
q_i = -U_i m^{-1} \bmod B, \qquad
T_{i+1} = (U_i + q_i m) / B.
$$

With $T_i < R$, $U_i + q_i m < B R$ and the low word vanishes exactly; after $L$ rounds, $T_L < 2m$ requires one conditional subtraction. Even-offset and odd-offset partial products accumulate in two separate columns so adjacent low/high pairs stay contiguous for compiler fusion while deferring cross-column carries. Base-field differences of products accumulate $ab + (p - c)d$ with one reduction; squaring doubles off-diagonal terms once ($a < R/2$, $a^2 < Rm$).

### 5.4 GPU GLV Window-Table MSM and Full-VRAM Prover Pipeline

`msm_digits` exits Montgomery form, picks the least-absolute-value representative, divides by $x_0^2$ using $\lfloor 2^{256}/x_0^2 \rfloor$ with nearest rounding to obtain signed 128-bit halves $|s_0|, |s_1| < 2^{127}$, and extracts biased signed radix-$2^w$ digits. `best_window` picks $8 \le w \le 16$ minimizing $2DN + 2G \cdot 2^{w-1}$ ($D = \lceil 128/w \rceil$, $G = 1$ with full fixed-base window tables or $G = D$ for single-level/variable-base MSMs).

When the full table fits within one quarter of free VRAM, `msm_extend_bases` stores $(x, y, \beta_\phi x)$ (144 bytes/entry) for every level $[2^{kw}]P_i$, sharing one bucket set across all digits and both halves. At $2^{16}$ gates ($N = 65{,}546, w = 16, D = 8$), the window table takes 72.01 MiB out of roughly 420 MiB total per-prover VRAM (272 MiB for 17 coset selector tables, 72 MiB for NTT/permutation/coefficient tables, plus small constants). `msm_scan_blocks` / `msm_scan_totals` compute prefix offsets, `msm_build_tasks` splits long buckets and sorts tasks into 256 length classes longest-first to reduce warp divergence, `msm_accumulate` performs XYZZ mixed additions, `msm_merge` combines split buckets with 32-thread blocks, and $w - 1$ halving passes of `msm_fold` reduce buckets via

$$
\sum_i [i + 1] B_i = \sum_i B_i + \sum_{j=0}^{w-2} [2^j] \sum_{i:\,\operatorname{bit}_j(i)=1} B_i,
$$

leaving only $w$ points per group for host combination.

For $n \ge 4{,}096$, `prove_on_gpu` keeps all polynomials resident in VRAM across all five rounds:

1. **Round 1.** Host uploads witnesses, checked wire indices, and public inputs. `prover_gather_wires` and `prover_scatter` build the columns; batched NTTs (`ntt_bitrev_stage8` fusing bit-reversal with 8 shared-memory stages + `ntt_stages` doing up to 8 late stages in one pass) interpolate them; `prover_blind` applies masks; four GPU MSMs commit to the wires.
2. **Round 2.** `prover_permutation_factors` builds numerator and reversed denominator products; 64-element recursive `prover_fold_product` / `prover_scan_product` compute exclusive scans; the CPU performs one scalar inversion of $\prod_i D_i$ (falling back to CPU error handling if zero); `prover_permutation_products` fills $Z(\omega^i)$, followed by IFFT, blinding, and GPU MSM.
3. **Round 3.** Two waves of four cosets evaluate the 8-coset quotient (`ntt_coset_fold_stage8`, `quotient_eval_wave`, inverse NTTs, `quotient_radix8_combine`), storing the first $4n + 16$ coefficients and setting hardware flags if any coefficient in block 7 ($\deg \ge 7n$, exact unsatisfied check) or above $4n + 16$ / commit-key capacity is nonzero. `prover_split_quotient` applies the cancelling masks and launches four GPU MSMs.
4. **Round 4.** `prover_fold_horner` evaluates all 15 polynomials in 64-coefficient chunks (raising $x \to x^{64}$ per level) and downloads only 15 scalars (480 bytes) to Merlin.
5. **Round 5.** `prover_lincomb` builds the 24-term $\zeta$ polynomial and 4-term $\zeta\omega$ polynomial in VRAM; Horner fold/scan performs parallel Ruffini division by $X - \zeta$ and $X - \zeta\omega$; two GPU MSMs produce the opening witnesses.

---

## 6. Verification, Decoding, and Batch Verification

### 6.1 Single Verification and Small-MSM Crossover (CPU)

A V3 verification reduces to one 2-pair check with precomputed $\mathbb{G}_2$ lines:

$$
e\!\left(W_\zeta + [u] W_{\zeta\omega},\, [\tau]_2\right) = e\!\left(\sum_{j<11} [\delta_j] D_j + \sum_{j<16} [\sigma_j] S_j,\, [1]_2\right).
$$

`evaluate_vanishing_polynomial` computes $\zeta^n$ with $\log_2 n$ squarings instead of a 256-bit constant-time `pow` (saving roughly a quarter of per-proof scalar work in batches). On `fast-plonk`, `src/blst_backend/msm_small.rs` handles both sums uniformly using GLV-split bit-position accumulators $A_e$ summed via batched affine additions: proof points use 32 signed 4-bit digits per half (precomputing $[1..8]P$ in 3 batched doublings + 2 batched additions), while the 16 circuit-fixed points use a 192 KiB subset-sum table (2 groups of 8 points $\times$ 4 teeth at $2^{32t}$ $\times$ 256 subsets, reused for the $x_0^2$ half via $\phi$).

For batch MSMs on `fast-plonk`, switching directly to `MsmTable` below 512 points regressed small batches (e.g., at $N = 176$, $w = 5$ spawned 26 tiny tasks of $\le 352$ digits each, starving inversion batches and paying Rayon wake-up overhead). Splitting $48 < N \le 512$ into parallel small MSMs of at most 48 points and switching to `MsmTable` ($c = 1$) only for $N > 512$ cut 16-proof batches from 1.98 ms to 1.35 ms and improved every tested size from 16 to 4,096.

### 6.2 GPU Compressed G1 Decoding and Subgroup Check

`decode_g1` assigns one GPU thread per 48-byte compressed Zcash point. It enforces the compression flag, accepts only canonical infinity (`0xc0` followed by 47 zero bytes), requires $x < p$, computes $a = x^3 + 4$ and $y = a^{(p+1)/4}$ via a width-4 sliding window (376 squarings + 85 multiplications = 461 operations before checking $y^2 = a$, where a hypothetical 458-op chain would save under 0.7%), and matches the lexicographic sort bit against $(p-1)/2$.

Prime-order subgroup membership is tested via the BLS12 criterion $[x_0^2]P = -\phi(P)$: since $\phi^2 + \phi + 1 = 0$ on $E(\mathbb{F}_p)$, $[x_0^2]P = -\phi(P)$ implies $[x_0^4 - x_0^2 + 1]P = [r]P = \mathcal{O}$, so $\ker([x_0^2] + \phi)|_{E(\mathbb{F}_p)} = \mathbb{G}_1$ exactly. The kernel runs two $|x_0|$ double-and-add passes (63 doublings + 5 additions each) in Jacobian coordinates without exceptional-case branches: because every positive scalar prefix stays below $2^{64} < r$, no order-$r$ input can reach infinity or equal-$x$ addition, whereas any exceptional step sets $Z' = 0$, which persists and is rejected before checking $X = \beta_\phi x Z^2$ and $Y = -y Z^3$. Adversarial tests verify rejection across invalid flags, $x \ge p$, off-curve points, and every prime factor dividing the cofactor.

### 6.3 Batch Transcript Binding, Soundness Bound, and Fused VRAM Verification

Replaying per-proof transcripts in parallel absorbs all public inputs, all 11 commitments, and all 15 evaluations before drawing $u_i$. Absorbing only $u_i$ per proof into the batch transcript (after binding the opening key, version tag, circuit label, constraint count, public-input indices, full verifier key including $\sigma_4$, and batch length $m$) reduces serial transcript work from 58 appends per proof to one scalar while keeping all 26 proof fields and public inputs bound under V1, V2, and V3. Mixed-circuit batches (`BatchVerifier`) verify opening-key equality and bind each entry's version and circuit context before the ordered $u_i$.

Drawing one nonzero challenge $\rho \in \mathbb{F}_r^*$ (`batch-rho`) weights the $m$ pairing equations as

$$
e\!\left(\sum_{i=0}^{m-1} [\rho^i] L_i,\, x_h\right) = e\!\left(\sum_{i=0}^{m-1} [\rho^i] R_i,\, h\right).
$$

Writing each proof's pairing ratio as $g_T^{\delta_i}$, if any proof is invalid then $D(X) = \sum_{i=0}^{m-1} \delta_i X^i$ is nonzero with at most $m - 1$ roots in $\mathbb{F}_r^*$. Merlin reduces a 512-bit draw modulo $r$: with $M = 2^{512}$ and $c = \lceil M / r \rceil$, after rejecting zero each nonzero residue has probability at most $c / (M - c) < 2^{-254}$. For one fixed batch under the random-oracle model (excluding transcript collisions, repeated trials, base-system soundness error, and hardware faults),

$$
\Pr[\text{combined check accepts with an invalid proof}] \le (m - 1)\frac{c}{M - c} < \frac{m}{2^{254}}.
$$

On `gpu-cuda`, `Verifier::verify_batch_from_bytes` dispatches to the GPU at $m \ge 64$. Because Merlin only needs the canonical commitment bytes, Rayon decodes evaluations and replays all transcripts while `decode_g1` validates and places the $2m$ opening commitments followed by the $9m$ remaining commitments directly in VRAM. Both batch MSMs then run in one pass over the shared VRAM array while the CPU evaluates the 16 merged static commitments, eliminating both DtoH and HtoD point transfers. Any invalid point or scalar stops verification with a byte error before the pairing check.

---

## 7. Measured Performance

All benchmarks use `--profile bench` (`opt-level = 3`, `lto = true`, `codegen-units = 1`), `BenchCircuit` (all gate types) for proving, and `VerificationCircuit` (32 public inputs; batches cycle 64 distinct proofs) for verification. Because `fast-plonk` and `gpu-cuda` were benchmarked in separate sessions against different `master` runs, their tables are reported separately with exact commit SHAs.

### 7.1 CPU Proving and Verification (`fast-plonk` at `613650b` / `8db983f`)

Measured in a single exclusive session on an Intel Core Ultra 9 275HX (20 threads on 20 cores, WSL2, AVX-IFMA, generic `x86_64` binary). `fast-plonk` steady-state proving medians are over 15 to 31 proofs after the 20th (once all tables exist); `master` (`750d38d`) and `08c38d2` are over 7 proofs after the 2nd.

| Gates | `master` | `08c38d2` | `fast-plonk` | Fastest | First proof | vs `08c38d2` | vs `master` |
|---|---:|---:|---:|---:|---:|---:|---:|
| $2^{12}$ | 175.8 ms | 44.8 ms | **18.4 ms** | 16.9 ms | 50.0 ms | 2.4× | **9.6×** |
| $2^{13}$ | 312.7 ms | 72.8 ms | **25.9 ms** | 24.1 ms | 70.1 ms | 2.8× | **12.1×** |
| $2^{14}$ | 526.8 ms | 130.0 ms | **40.2 ms** | 38.9 ms | 135.0 ms | 3.2× | **13.1×** |
| $2^{15}$ | 958.1 ms | 224.5 ms | **75.8 ms** | 67.6 ms | 178.6 ms | 3.0× | **12.6×** |
| $2^{16}$ | 1,714.7 ms | 401.6 ms | **118.9 ms** | 116.4 ms | 332.3 ms | 3.4× | **14.4×** |

Stage medians at $2^{16}$ gates (8 proofs, `PLONK_STAGE_PROFILE=1`, summing to 124.6 ms in a separate run): `composer` 4.8 ms (4%), `wire_ifft` 3.4 ms (3%), `wire_msm` 7.6 ms (6%), `perm+z_ifft` 2.8 ms (2%), `z_msm` 11.4 ms (9%), `quot` 28.1 ms (23%), `quot_msm` 39.8 ms (32%), `r4+r5` 26.7 ms (21%).

| CPU Verification (32 PI, decoded) | `master` | `08c38d2` | `fast-plonk` | Per proof | vs `08c38d2` | vs `master` |
|---|---:|---:|---:|---:|---:|---:|
| `Proof::from_bytes` | 795 µs | 236 µs | **220 µs** | | 1.1× | **3.6×** |
| `Verifier::verify` | 2,062 µs | 827 µs | **631 µs** | | 1.3× | **3.3×** |
| `verify_batch`, 16 proofs | 33.0 ms* | 1.81 ms | **1.35 ms** | 84.4 µs | 1.3× | **24×** |
| `verify_batch`, 32 proofs | 66.0 ms* | 2.42 ms | **1.91 ms** | 59.8 µs | 1.3× | **35×** |
| `verify_batch`, 64 proofs | 132 ms* | 3.32 ms | **2.31 ms** | 36.1 µs | 1.4× | **57×** |
| `verify_batch`, 256 proofs | 528 ms* | 8.79 ms | **4.18 ms** | 16.3 µs | 2.1× | **126×** |
| `verify_batch`, 1,024 proofs | 2,112 ms* | 26.42 ms | **9.99 ms** | 9.8 µs | 2.6× | **211×** |
| `verify_batch`, 4,096 proofs | 8,446 ms* | 98.75 ms | **28.23 ms** | 6.9 µs | 3.5× | **299×** |

\* `master` has no batch verification; batch rows are multiples of single verification.

**AMD EPYC Genoa (8 vCPU shared cloud host, AVX-512 IFMA):**

| Operation | `master` | `08c38d2` | `fast-plonk` | vs `08c38d2` | vs `master` |
|---|---:|---:|---:|---:|---:|
| Prove $2^{12}$ gates | 322.6 ms | 70.7 ms | **22.1 ms** | 3.2× | **14.6×** |
| Prove $2^{14}$ gates | 1,030.4 ms | 233.0 ms | **59.7 ms** | 3.9× | **17.3×** |
| Prove $2^{16}$ gates | 3,428.8 ms | 772.6 ms | **199.1 ms** | 3.9× | **17.2×** |
| `Verifier::verify` (1 thread) | | 1,531 µs | **1,112 µs** | 1.4× | |

`verify_batch` on Genoa takes 1.45 ms (16 proofs), 5.95 ms (256), and 42.89 ms (4,096). Single verification is quoted on one thread because waking a second vCPU on a shared VM can exceed the verification itself.

### 7.2 GPU Proving and Verification (`gpu-cuda`, `6d6a825`)

Measured on an NVIDIA GeForce RTX 5070 Ti Laptop GPU (12 GB GDDR7, SM 12.0, driver `591.86`) paired with the 275HX (20 threads, exclusive) prior to rebasing onto the SIMD CPU engine (PTX kernels unchanged in `6d6a825`). GPU medians pool 3 processes (21 for batch verification). CPU fallback columns (`PLONK_CUDA_DEVICE=99`) in that session reflect the pre-SIMD `08c38d2`-based CPU code; on the unified `6d6a825` branch, fallback uses the SIMD CPU engine from Section 7.1.

| Gates | Upstream `750d38d` | CPU fallback (`gpu-cuda`) | CUDA (min) | vs upstream |
|---|---:|---:|---:|---:|
| $2^{12}$ | 161.53 ms | 44.84 ms | **5.91 ms** (5.19) | **27.3×** |
| $2^{13}$ | 326.13 ms | 72.71 ms | **7.69 ms** (7.22) | **42.4×** |
| $2^{14}$ | 647.60 ms | 131.75 ms | **11.16 ms** (9.53) | **58.0×** |
| $2^{15}$ | 1,074.70 ms | 224.28 ms | **15.05 ms** (14.43) | **71.4×** |
| $2^{16}$ | 2,073.60 ms | 389.35 ms | **25.87 ms** (24.93) | **80.2×** |

At $2^{16}$ gates (`PLONK_STAGE_PROFILE=1`, separate run totaling 26.1 ms): `composer` 4.3 ms (CPU), `gpu_wires` 5.9 ms, `gpu_perm` 2.5 ms, `gpu_quot` 9.2 ms, `gpu_evals` + `gpu_open` 4.0 ms. Pure CUDA-event kernel time (`PLONK_GPU_PROFILE=1`; PTX unchanged in `6d6a825`) totals **4.72 ms** at $2^{12}$ and **19.17 ms** at $2^{16}$, dominated by MSMs (bucket additions 8.78 ms, bucket sums 2.65 ms, digits/sort/tasks 1.39 ms; quotient eval 2.56 ms; NTTs 2.13 ms; openings/evals 0.88 ms; permutation 0.55 ms; wire/blinding/split 0.23 ms). Cold setup for the first proof of a `Prover` adds 21 ms of GPU time at $2^{16}$ plus uploads.

| Batch Operation (32 PI) | Proofs | Upstream estimate* | CPU fallback (`gpu-cuda`) | CUDA (µs/proof) | vs upstream |
|---|---:|---:|---:|---:|---:|
| `Proof::from_bytes_batch` | 256 | 222.7 ms | 11.06 ms | **2.79 ms** (10.9) | **80×** |
| | 1,024 | 890.9 ms | 40.80 ms | **3.33 ms** (3.3) | **268×** |
| | 4,096 | 3,563.5 ms | 158.16 ms | **7.63 ms** (1.9) | **467×** |
| `Verifier::verify_batch` | 256 | 652.8 ms | 6.17 ms | **3.41 ms** (13.3) | **191×** |
| | 1,024 | 2,611.2 ms | 18.19 ms | **6.49 ms** (6.3) | **402×** |
| | 4,096 | 10,444.8 ms | 57.20 ms | **15.45 ms** (3.8) | **676×** |
| `Verifier::verify_batch_from_bytes` | 256 | 875.5 ms | 18.06 ms | **3.27 ms** (12.8) | **268×** |
| | 1,024 | 3,502 ms | 58.95 ms | **4.96 ms** (4.8) | **706×** |
| | 4,096 | 14,008 ms | 216.8 ms | **14.15 ms** (3.5) | **990×** |

\* Upstream estimates scale single-proof decoding (~870 µs) and verification (~2,550 µs) linearly; ratios reflect both batching and backend speedups. Calling `from_bytes_batch` followed by `verify_batch` separately on the GPU takes 5.57 ms, 7.95 ms, and 23.44 ms, so the fused VRAM call saves 9.29 ms at 4,096 proofs.

---

## 8. Trade-Offs, Limits, and Operating Boundaries

1. **Memory footprint and cold-start amortization.** At $2^{16}$ gates, `fast-plonk` allocates up to ~252 MiB of derived tables on demand (48 MiB monomial MSM table, 48 MiB Lagrange table on the 17th proof, up to 152 MiB four-coset quotient tables, 4 MiB FFT tables) in addition to the prover key's $8n$ evaluations; the first proof takes 332.3 ms versus 118.9 ms steady state. On `gpu-cuda`, each `Prover` holds up to ~420 MiB in VRAM (including 72 MiB of window tables) and spends 21 ms of GPU time plus transfers on the first proof. Long-lived services should keep `Prover` instances warm (and clones share tables via `Arc`).
2. **Non-ECC GPUs in consensus paths.** A reported CUDA error falls back to the CPU, but a silent memory or compute fault on a consumer GPU without ECC passes unchecked and is outside the algebraic batching error bound. Consensus-critical validators should either run on ECC hardware with fault detection or keep an authoritative CPU verification path.
3. **Hostile inputs to batched verification.** Repeated commitments force scalar complete-addition fallbacks on the CPU affine MSM. An MSM over identical points runs 2 to 6 times slower than the medians above; capacity budgets for untrusted proofs must account for this worst-case factor.
4. **Probabilistic unsatisfied-circuit rejection on `fast-plonk` `std`.** The four-coset prover detects unsatisfied circuits in round 5 with failure probability $\le (5n+9)/r$ ($\approx 2^{-236.5}$ at $2^{16}$), after performing rounds 1–3 commitments. `no_std` and `gpu-cuda` retain the exact $\deg \ge 7n$ check.
5. **Side channels.** Proving is not constant-time. In particular, Lagrange wire commitments skip zero witnesses and vary work with witness bit length. Proving must run on hardware isolated from timing observers.
6. **Platform and audit scope.** Default builds enable `blst-backend` (requiring a C compiler; pure-Rust `std`, `alloc`, and `no_std` remain supported via `--no-default-features`). `gpu-cuda` loads `libcuda.so.1` on Unix only. Vector intrinsics, inline assembly, `blst` FFI, and generated PTX expand the `unsafe` surface beyond prior upstream audits and have been validated against reference engines, differential/adversarial tests, 32-bit and `thumbv6m` builds, and pinned upstream V3 digests.
