# PC-412: Intraband and Interband Contributions to High Harmonics from Noble Metals

Deterministic, reproducible **partial result** addressing the post-Challenge-`#4573` formulation of Physics Commons problem **PC-412 (`PC-000412`)**.

> **Honest Scope Disclosure:** This package does **not** report new experiments, macroscopic Maxwell/FDTD propagation, or an *ab initio* Quantum ESPRESSO + Wannier90 DFT simulation using the unpublished MLWF Hamiltonian/Supplementary Material of `arXiv:2503.05073v1`. Its 3D 9-band silver calculation uses an explicit, self-contained 1-nearest-neighbor orthogonal Slater–Koster tight-binding model (`a = 4.0853 A`, `O_h` exact to `5.55e-17`) calibrated to published PBE-like (`d_top = -2.70 eV`) and experimental-onset (`d_top = -3.87 eV`) Ag $4d$ band depths, with $k$-grid convergence limitations (`10^3` vs `12^3`) explicitly tabulated.

## What Is Proved and Verified

1. **Theorem 1 (`scripts/theorem1_projectors_gauge.py`)** — SymPy + 80-dps `python-flint` Arb proofs of composite orthogonal band-group projector invariance, electromagnetic gauge covariance (Földi 2017 witness `1/2`), exact intra-block coherence identity, exact Wannier 50/50 orbital bridge (`arXiv:2309.06290v1` Eq. 148 vs. orthogonal orbital projectors), both Challenge `#4573` diagnostics, the invisible-channel paradox (`|b|/|a| = 3/4, cos phi = -3/8`), and Wismer–Yakovlev (2018) double-commutator trace/purity identities.
2. **Theorem 2 (`scripts/theorem2_noble_metal_optics.py`)** — 80-dps Arb Fresnel optics for Ag, Au, and Cu at `780 nm` and `800 nm` using Johnson & Christy (1972) optical constants (`refractiveindex.info`, CC0-1.0), resolving the `1/n = 27.20x` gap between Poynting absorptance (`1 - R = 0.458%`) and local field-intensity ratio (`|t|^2 = 12.46%`, phase lag `-79.46 deg`), oblique `s/p` splitting (`3.23e-6` at `1.5 deg`), strong-field scales, free-electron cutoff failure (`Delta_d + 3.17 U_p = 3.96 eV` vs. observed `~20 eV`), and the Ag(111) $C_6$ circular selection rule.
3. **Theorem 3 (`scripts/theorem3_silver_1d_gauge_benchmark.py`)** — Exact 1D plane-wave multiband Bloch benchmarks reproducing Ernotte–Hammond–Taucer (2018) VG/PW invariance (`6.12e-15`), Földi (2017) naive VG failure (`0.464`), CPTP Wismer–Yakovlev gauge-covariant dephasing (`1.48e-13`), LG Houston frame alignment (`5.18e-06`), and composite-block basis invariance across a metallic crossing (`2.44e-15`, intra-block coherence `0.667 a.u.`).
4. **Theorem 4 (`scripts/theorem4_silver_fcc_9band_sbe.py`)** — 3D 9-band fcc Ag(111) (`5s, 5p, 4d`) Slater–Koster SBE simulations under `800 nm`, `5 fs` FWHM driving at `I_int = 0.3 TW/cm^2` and Fresnel surface `I_E = 3.61 TW/cm^2`: complete composite (`A1`) vs. eigenband (`A2`) vs. Wannier orbital (`P_sp, P_d`, JG 50/50) accounting, complex harmonic amplitudes `(a, b)`, signed interference `2 Re(conj(a) b)`, fixed-$\rho$ omission shifts, self-consistent dephasing (`T2 = inf, 10, 5, 2, 1, 0.5 fs`, block-only, and Wismer–Yakovlev), $C_6$ orientation and circular suppression (`HH9/HH7 = 7.81e-6`), and `d`-depth sensitivity.
5. **ISO C++17 Verifier (`scripts/cpp_verifier.cpp`) & Dynamic Audit (`scripts/audit_sources.py`)** — Zero-dependency C++17 (`-std=c++17 -O3 -Wall -Wextra -Werror`) Jacobi eigensolver + RK4 verifier cross-checked against Python (`8.90e-12` total `HH1`–`HH7`, `9.61e-09` composite `I_a, I_b`, `3.33e-16` Fresnel `R`), plus `21/21` dynamic primary-source checks (zero hardcoded booleans, `12` `manual_reading_only` errata/scope notes).

## Quick Verification

```bash
./verify.sh
```

`verify.sh` refuses `PYTHONOPTIMIZE != 0`, compiles `scripts/cpp_verifier.cpp` with `-Werror`, regenerates all `results/*.json`, verifies `28/28` checks (including adversarial SHA-256 tamper rejections across every tracked file in `manifest.json`, rogue file, missing file, and bad schema), and enforces `PYC_COUNT=0`.

## Repository Contents

- `proof.md` — Full derivations, tables, verified results, caveats, and source audit.
- `log.md` — Condensed verification and debugging log.
- `verify.sh` — Single-command reproducible verification harness.
- `manifest.json` — SHA-256 integrity manifest (`pc-manifest/1`).
- `scripts/` — Theorems 1–4, ISO C++17 verifier, dynamic source audit, and `check_all.py`.
- `results/` — Machine-readable JSON summaries generated deterministically by `./verify.sh`.
- `trace/events.jsonl` — Redacted `pc-trace/1` research and verification trajectory.
- `LICENSE` — Apache-2.0 (code) / CC BY 4.0 (text, results, metadata).
