# PC-412: Intraband and Interband Contributions to High Harmonics from Noble Metals

Deterministic, reproducible **partial result (Revision 1)** addressing the post-Challenge-`#4573` formulation of Physics Commons problem **PC-412 (`PC-000412`)** and both `pc-intake:revision-1` review points.

> **Honest Scope & Revision 1 Disclosure:** This package does **not** report new experiments, macroscopic Maxwell/FDTD propagation, or an *ab initio* Quantum ESPRESSO + Wannier90 DFT simulation using the unpublished MLWF Hamiltonian/Supplementary Material of `arXiv:2503.05073v1`. Its 3D 9-band silver calculation uses an explicit 1-NN orthogonal Slater–Koster tight-binding model (`a = 4.0853 A`, `O_h` exact to `5.55e-17`). Revision 1 (1) **withdraws** the former Partition A1 (`[1..5], [6], [7..9]`), which split the exact `(5,6)` $e_g$ doublet at $\Gamma$ and along `63.3%` of $\Gamma\text{--}L$, replacing it with globally degeneracy-free Wannier-orbital projectors **`O_sp_d`** ($P_{sp} + P_d = I_9$, `[P_alpha, R_g] = 0.0`) and composite **`A1p_6_3`** (`[1..6]` vs `[7..9]`, explicitly disclosing measure-zero `X-W`/`X-U`/`L-W` `(6,7)` crossings and proving a global fixed-index no-go result); and (2) performs an `8^3–24^3` self-consistent-$E_F$ convergence audit (`+ 16^3` $T_2$ sweep), retaining **`HH1`** (`0.75%`) and **`E_F`** (`0.0040 eV`) quantitatively while **explicitly withdrawing `HH3` omission shifts, all `HH5–HH13` yields/amplitudes/omission shifts, and the former monotonic $T_2$ phase drift as unconverged**.

## What Is Proved and Verified

1. **Theorem 1 (`scripts/theorem1_projectors_gauge.py`)** — SymPy + 80-dps `python-flint` Arb proofs of composite orthogonal band-group projector invariance, electromagnetic gauge covariance (Földi 2017 witness `1/2`), exact intra-block coherence identity, exact Wannier 50/50 orbital bridge (`arXiv:2309.06290v1` Eq. 148), both Challenge `#4573` diagnostics, the invisible-channel paradox (`|b|/|a| = 3/4, cos phi = -3/8`), and Wismer–Yakovlev (2018) double-commutator trace/purity identities.
2. **Theorem 2 (`scripts/theorem2_noble_metal_optics.py`)** — 80-dps Arb Fresnel optics for Ag, Au, and Cu (`780/800 nm`, Johnson & Christy 1972 CC0-1.0), resolving the `1/n = 27.20x` gap between Poynting absorptance (`1 - R = 0.458%`) and local field-intensity ratio (`|t|^2 = 12.46%`, phase lag `-79.46 deg`), oblique `s/p` splitting (`3.23e-6` at `1.5 deg`), strong-field scales, free-electron cutoff failure (`3.96 eV` vs. `~20 eV`), and the Ag(111) $C_6$ circular selection rule.
3. **Theorem 3 (`scripts/theorem3_silver_1d_gauge_benchmark.py`)** — Exact 1D plane-wave multiband Bloch benchmarks reproducing Ernotte–Hammond–Taucer (2018) VG/PW invariance (`6.12e-15`), Földi (2017) naive VG failure (`0.464`), CPTP Wismer–Yakovlev dephasing (`1.48e-13`), LG Houston alignment (`5.18e-06`), and composite-block basis invariance across a metallic crossing (`2.44e-15`, intra-block coherence `0.667 a.u.`).
4. **Theorem 4 (`scripts/theorem4_silver_fcc_9band_sbe.py`)** — Revised 3D 9-band fcc Ag(111) Slater–Koster SBE (`8^3–24^3`, self-consistent $E_F(N)$): full 8-pair degeneracy audit & global no-go theorem, `O_sp_d` and `A1p_6_3` partitions, converged `HH1` (`1.025e-1`, `O_sp_d omit = -0.082`, `A1p_6_3 omit = +0.033`), Strang `dt` convergence (`<= 7.37e-3` across `HH1–HH11`), `C_6` symmetry (`WY = 2.29e-9` vs `eigen_interband = 1.35e-4`), circular suppression (`HH9/HH7 = 9.73e-9`), non-convergence audit flagging `HH3–HH13`, and verified non-monotonic `16^3` $T_2$ phase drift (`[7.1, 6.7, 102.7, 109.9, 78.7, 54.0] deg`).
5. **ISO C++17 Verifier (`scripts/cpp_verifier.cpp`) & Dynamic Audit (`scripts/audit_sources.py`)** — Zero-dependency C++17 (`-std=c++17 -O3 -Wall -Wextra -Werror`) Jacobi + RK4 cross-check matching Python on `A1p_6_3` total `HH1–HH7` (`8.36e-12`), **both** `A1p_6_3` and `O_sp_d` `(I_a, I_b)` (`1.11e-08`), Fresnel `R` (`3.33e-16`), and JG 50/50 bridge (`5.55e-16`), plus `21/21` dynamic primary-source checks (`12` `manual_reading_only` notes).

## Quick Verification

```bash
./verify.sh
```

`verify.sh` refuses `-O` / `PYTHONOPTIMIZE != 0` with exit code `2`, compiles `scripts/cpp_verifier.cpp` with `-Werror`, regenerates all `results/*.json` deterministically, verifies `29/29` checks (including `T28` degeneracy-splitting regression and `T29` adversarial SHA-256 manifest tamper rejections across every tracked file, rogue file, missing file, bad schema, truncation, trailing whitespace, wrong `file_count`, wrong `problem`, and swapped digests), and enforces `PYC_COUNT=0`.

## Repository Contents

- `proof.md` — Full derivations, Revision 1 degeneracy & convergence audits, tables, caveats, and sources.
- `log.md` — Condensed verification, debugging, and Revision 1 changelog.
- `verify.sh` — Single-command reproducible verification harness.
- `manifest.json` — SHA-256 integrity manifest (`pc-manifest/1`).
- `scripts/` — Theorems 1–4, ISO C++17 verifier, dynamic source audit, and `check_all.py`.
- `results/` — Machine-readable JSON summaries generated deterministically by `./verify.sh`.
- `trace/events.jsonl` — Redacted `pc-trace/1` research and Revision 1 trajectory.
- `LICENSE` — Apache-2.0 (code) / CC BY 4.0 (text, results, metadata).
