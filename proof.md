# PC-412: Intraband and Interband Contributions to High Harmonics from Noble Metals

**Scope statement (`partial result`, Revision 1):** This study establishes exact algebraic, gauge-theoretic, interferometric, optical-boundary, 1D plane-wave gauge-benchmark, and 3D 9-band fcc Ag degeneracy/convergence diagnostic results answering the post-Challenge-`#4573` formulation of Physics Commons problem **PC-412 (`PC-000412`)**. It does **not** report new experimental measurements, macroscopic Maxwell/FDTD propagation, or a Quantum ESPRESSO + Wannier90 DFT simulation using the unpublished MLWF Hamiltonian and Supplementary Material of Gholam-Mirzaei *et al.* (`arXiv:2503.05073v1`). All 3D silver dynamics use an explicitly disclosed 1-nearest-neighbor orthogonal 9-band Slater–Koster tight-binding model (`a = 4.0853 A`) calibrated to PBE-like (`d_top = -2.167 eV` on `24^3`, `E_F = 2.521 eV`) and experimental-onset (`d_top = -3.816 eV`, `E_F = 2.370 eV`) Ag $4d$ band depths.

> **Revision 1 Corrections (addressing `pc-intake:revision-1`):**
> 1. **Silver band groups redefined (Sec. 4.2):** The original Partition A1 (`[1..5], [6], [7..9]`) split the exact $e_g$ doublet ($\Gamma_{12} \to \Lambda_3$) between bands 5 and 6 at $\Gamma$ and along `63.3%` of $\Gamma\text{--}L$ (PBE; `49.6%` EXP). It is **withdrawn** and replaced by: (i) **Partition `O_sp_d` (primary, globally degeneracy-free everywhere in $\mathbb{R}^3$)** using $\mathbf{k}$-independent, $O_h$-invariant Wannier-orbital projectors $P_{sp} = P_s + P_p$ and $P_d$ ($P_{sp} + P_d = I_9$, `[P_alpha, R_g] = 0.0`); and (ii) **Partition `A1p_6_3` (secondary, `[1..6]` vs `[7..9]`)** merging the exact `(5,6)` doublet, verified gap-separated at $\Gamma$, $\Gamma\text{--}L$, $X$, $W$, $K$, $L$ (`>= 0.604 eV` PBE / `0.506 eV` EXP) and across every point of our shifted MP meshes (`>= 0.456 eV`) and trajectories (`>= 0.0126 eV`), while proving a **global fixed-index no-go result** (all 8 adjacent band pairs touch or fall below `1 meV` somewhere in the continuous 3D BZ, including exact `(6,7)` $s\text{--}p$ crossings on `X-W`, `X-U`, and `L-W`).
> 2. **$k$-mesh convergence audit & withdrawal of unconverged claims (Secs. 4.3–4.4, 4.6):** Recomputing with self-consistent $E_F(N)$ across `8^3, 10^3, 12^3, 16^3, 20^3, 24^3` (plus `dt = 1.5` vs `0.75 a.u.` at `12^3` and a `16^3` $T_2$ sweep) proves that only `E_F` (`2.5246 -> 2.5206 eV`), **`HH1`** (`rel_I = 7.52e-3`, `omit_b` spread `<= 0.0064`), and Strang `dt` convergence (`<= 7.37e-3` across `HH1–HH11`) are quantitatively converged. **`HH3` total/omission ratios, all `HH5–HH13` yields, complex `(a, b)` amplitudes, omission shifts (including the previously claimed `+84.5%` at `HH7` and `27x–6243x` at `HH9–HH13`), and the previously claimed monotonic $T_2$ phase drift (`2.8 -> 136 deg`) are NOT converged and are explicitly withdrawn as quantitative results**, retained below solely as an unconverged finite-mesh pilot documenting why coarse metallic $k$-grids fail.

---

## 1. Problem Formulation and Upheld Challenge `#4573`

Following upheld challenge `OpenRSI-Foundation/physics-commons#4573` (applied 22 December 2026), PC-412 requires:

1. Specified noble-metal samples, crystal orientation, internal field waveform, and detection geometry near the damage threshold.
2. A complete set of orthogonal field-free band-group projectors $\{P_\alpha(\mathbf{k})\}$ using composite blocks across crossing or degenerate bands (explicitly permitting alternative orbital-based or operational partitions if accounting is explicit), defining in the length gauge:
   $$j_{\mathrm{within}}(t) = \int_{\mathrm{BZ}} \operatorname{Tr}\!\left[\rho(\mathbf{k},t)\sum_\alpha P_\alpha(\mathbf{k})\, J(\mathbf{k})\, P_\alpha(\mathbf{k})\right] d\mathbf{k}, \qquad j_{\mathrm{between}}(t) = j_{\mathrm{total}}(t) - j_{\mathrm{within}}(t).$$
3. Consistent unitary transformation of state $\rho$, physical current $J$, and projectors $P_\alpha$ under electromagnetic gauge changes, plus physical justification of the chosen groups (explicitly accounting for intra-block coherence).
4. Complex harmonic currents and radiated-field amplitudes $a_q, b_q$ in the same detection mode under a common current-to-field map $\mathcal{M}(\omega)$, reporting $|a_q|^2$, $|b_q|^2$, the signed cross term $2\operatorname{Re}(a_q^* b_q)$, and total $|a_q + b_q|^2 = |a_q|^2 + |b_q|^2 + 2\operatorname{Re}(a_q^* b_q)$.
5. For silver, explicit comparison between the full spectrum/phases and fixed-$\rho$ channel-current omission or self-consistent dephasing tests, identifying spectral and phase-resolved signatures sensitive to persistent interband electron-hole coherence.

---

## 2. Theorem 1 — Projector Algebra, Gauge Covariance, Challenge `#4573`, and Orbital Bridge

Implemented and verified symbolically in SymPy and numerically in 80-dps `python-flint` Arb (`scripts/theorem1_projectors_gauge.py`, `results/theorem1_summary.json`; unchanged in Revision 1).

### 2.1 Composite-Block Invariance and Intra-Block Coherence

Let $\{P_\alpha(\mathbf{k})\}$ satisfy $P_\alpha = P_\alpha^\dagger$, $P_\alpha P_\beta = \delta_{\alpha\beta} P_\alpha$, and $\sum_\alpha P_\alpha = I_N$. Define $J_{\mathrm{within}} = \sum_\alpha P_\alpha J P_\alpha$ and $J_{\mathrm{between}} = J - J_{\mathrm{within}} = \sum_{\alpha\neq\beta} P_\alpha J P_\beta$.

- Both operators are Hermitian and satisfy $J_{\mathrm{within}} + J_{\mathrm{between}} = J$ identically.
- For any block-diagonal unitary rotation $U = \bigoplus_\alpha U_\alpha$, $[U, P_\alpha] = 0$, so $U P_\alpha J P_\alpha U^\dagger = P_\alpha (U J U^\dagger) P_\alpha$. SymPy verifies the exact symbolic residual for a general 3-level system with a 2D composite block under arbitrary $\mathrm{SU}(2)$ rotation is `0`.
- Expanding $j_{\mathrm{within}}$ in any eigenbasis $\{|\phi_{n\mathbf{k}}\rangle\}$ adapted to $\{P_\alpha\}$ gives:
  $$j_{\mathrm{within}} = \sum_n \rho_{nn} J_{nn} + \sum_\alpha \sum_{\substack{m,n \in \alpha \\ m \neq n}} \rho_{nm} J_{mn},$$
  verified symbolically with residual `0`.

### 2.2 Electromagnetic Gauge Covariance and Földi (2017) Error

Under $\hat{U}_{(l)\to(g)} = e^{i A^{(g)}(t)\hat{x}}$ (`arXiv:1808.09288v1` Eqs. 9–18; `arXiv:1703.01655v1`), $\rho^{(g)} = \hat{U}\rho^{(l)}\hat{U}^\dagger$, $J^{(g)} = \hat{U} J^{(l)} \hat{U}^\dagger = -(\hat{p} + A^{(g)})$, and $P_\alpha^{(g)} = \hat{U} P_\alpha^{(l)} \hat{U}^\dagger$. By cyclicity of the trace, $j_{\mathrm{within}}^{(g)}(t) = j_{\mathrm{within}}^{(l)}(t)$ and $j_{\mathrm{between}}^{(g)}(t) = j_{\mathrm{between}}^{(l)}(t)$ identically (SymPy residual `0`). Omitting the projector transform yields Földi witness `1/2` at $\rho = \operatorname{diag}(0,1,0)$, $J = \operatorname{diag}(0,0,1)$, $\beta = \pi/4$.

### 2.3 Resolution of Both Challenge `#4573` Diagnostics and Interference Bounds

- **Twofold degeneracy diagnostic ($J = \sigma_x$, $\rho = (I + \sigma_x)/2$):** Naive diagonal/off-diagonal splitting switches `(0, 1) <-> (1, 0)` under the Hadamard rotation; composite $P_{\mathrm{deg}} = I_2$ yields invariant $(j_{\mathrm{within}}, j_{\mathrm{between}}) = (1, 0)$ in both bases.
- **Coherent cross-term diagnostic ($a = 1$, $b = -3/4$):** $|a|^2 = 1$, $|b|^2 = 9/16$, $2\operatorname{Re}(a^* b) = -3/2$, $|a + b|^2 = 1/16$, omit-`b` gain `+15/16`. Under any common linear map $\mathcal{M}(\omega) \neq 0$, $2\operatorname{Re}(a^* b)/|a+b|^2 = -24$ is invariant (80-dps Arb error `1.35e-79`).
- **Destructive-omission criterion & invisible-channel paradox:** Writing $|b| = r|a|$ and $\phi = \arg(b a^*)$, omitting $b$ increases total intensity iff $\cos\phi < -r/2$. At $r = 3/4$, $\cos\phi = -3/8$ ($\phi = 112.024^\circ$), $|a+b|^2 = |a|^2 = 1$ (Arb error `0.0`).

### 2.4 Exact Bridge to the Wannier 50/50 Orbital Partition (`arXiv:2309.06290v1`)

For $J_n^{(\mathrm{JG})} = -\frac{|e|}{N_k}\operatorname{Re}\sum_{\mathbf{k},m} v_{nm}^{(W)}\rho_{mn}^{(W)}$ (`arXiv:2309.06290v1` Eq. 148, used in `arXiv:2503.05073v1` Fig. 4f–g) and any orthogonal orbital partition $P_{sp} + P_d = I$, SymPy proves identically (residual `0`):
$$J_{sp}^{(\mathrm{JG})} = j_{sp}^{\mathrm{proj}} + \tfrac{1}{2} j_{d\text{-}sp}^{\mathrm{cross}}, \qquad J_d^{(\mathrm{JG})} = j_d^{\mathrm{proj}} + \tfrac{1}{2} j_{d\text{-}sp}^{\mathrm{cross}}.$$

### 2.5 Wismer–Yakovlev (2018) Gauge-Covariant Dephasing Identities

For $-\frac{1}{T_2 E_{\mathrm{ref}}^2}[H_{\mathrm{inst}}, [H_{\mathrm{inst}}, \rho]]$ (`arXiv:2012.00994v1` Eqs. 9–10) on $(0, 3.9, 6.5)\text{ eV}$: $\operatorname{Tr}[H,[H,\rho]] = 0$ (err `0.0`), purity dissipation identity err `1.69e-80`, quadratic gap-scaling ratio $\Gamma_{02}/\Gamma_{01} = 25/9$ (err `4.22e-81`), vanishing identically inside every degenerate subspace.

---

## 3. Theorem 2 — Noble-Metal Fresnel Internal Field, Skin Depth, and Strong-Field Scales

Computed in 80-dps `python-flint` Arb (`scripts/theorem2_noble_metal_optics.py`, `results/theorem2_summary.json`; unchanged in Revision 1) from Johnson & Christy (1972) optical constants (`CC0-1.0`, `refractiveindex.info`), cross-checked by ISO C++17 (`dR = 3.33e-16`).

### 3.1 Normal-Incidence Fresnel Optics at `800 nm`

| Metal | $n$ | $\kappa$ | $R$ | $A = 1 - R$ | $\|t\|^2 = \|E_{\mathrm{int}}(0^+)/E_0\|^2$ | $1/n$ | $\arg(t)$ (deg) | $\delta_E$ (nm) | $\delta_I$ (nm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ag** | 0.03676 | 5.5698 | **0.995419** | 0.004581 | **0.12462** | **27.20** | **−79.46** | **22.86** | 11.43 |
| **Au** | 0.15352 | 4.9077 | 0.975839 | 0.024161 | 0.15738 | 6.51 | −76.77 | 25.94 | 12.97 |
| **Cu** | 0.25352 | 5.0131 | 0.962023 | 0.037977 | 0.14980 | 3.94 | −75.96 | 25.40 | 12.70 |

*Oblique check (`Ag, 800 nm`, `1.5 deg`):* $|R_p - R_s| = 3.23\times 10^{-6}$ (`1.29e-5` at `3.0 deg`).

### 3.2 Poynting Absorptance vs. Local Internal Electric Field

By exact Fresnel identity, $S_{\mathrm{int}}/S_0 = n|t|^2 = 1 - R = 0.458\%$, whereas $|E_{\mathrm{int}}(0^+)/E_0|^2 = |t|^2 = 12.46\%$ — larger by $1/n = 27.20\times$. At $I_0 = 29\text{ TW/cm}^2$ (`arXiv:2503.05073v1` Fig. 1b): $S_{\mathrm{int}} = 0.133\text{ TW/cm}^2$ while linear-Fresnel vacuum-equivalent $I_E = |t|^2 I_0 = 3.614\text{ TW/cm}^2$ (`E_peak = 5.218 V/nm`, `12.05x` above `0.3 TW/cm^2`, phase lag `-79.46 deg`).

### 3.3 Strong-Field Scales, Cutoff Proxy Failure, and $C_6$ Selection Rule

Using `n_e = 5.86e28 m^-3`: $\hbar\omega_p^{\mathrm{free}} = 8.989\text{ eV}$, $c/\omega_p = 21.95\text{ nm}$, $E_F^{\mathrm{free}} = 5.501\text{ eV}$, $v_F^{\mathrm{free}} = 1.391\times 10^6\text{ m/s}$, $v_F T_0 = 3.71\text{ nm/cycle}$ (`800 nm`). Gas-like cutoff proxy $\Delta_d + 3.17 U_p$ gives `3.96 eV` (`0.3 TW/cm^2`), `4.58 eV` (`3.614 TW/cm^2`), and `9.39 eV` (`29 TW/cm^2`) — far below `~20 eV` (`11th–13th` harmonics at `780 nm`). Under circular polarization on Ag(111) ($C_6$), allowed orders satisfy $q = 6m \pm 1$; `HH3` and `HH9` are strictly forbidden.

---

## 4. Theorems 3 & 4 — 1D Exact Gauge Benchmark and Revised 3D 9-Band fcc Ag(111) Audit

### 4.1 Exact 1D Plane-Wave Multiband Verification (`scripts/theorem3_silver_1d_gauge_benchmark.py`)

| Benchmark | VG-inv vs PW ($j_{\mathrm{within}}$) | Naive VG (Földi) err | LG Houston vs PW ($j_{\mathrm{within}}$) | Group rot. err | Max intra-block coh. (a.u.) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Mathieu (coherent) | **6.12e-15** | **0.4640** | 5.18e-06 | 6.66e-16 | 5.10e-04 |
| Mathieu (Wismer–Yakovlev, $T_2 = 206.7\text{ a.u.}$) | **1.48e-13** | **0.4551** | 4.97e-06 | 5.00e-16 | 2.36e-04 |
| Metallic crossing (composite `[1,2]`) | **4.33e-15** | **0.1094** | 2.06e-06 | **2.44e-15** | **0.6669** |

Explicit RK4 is unstable for Wismer–Yakovlev at `M_pw = 8` (`gamma_wy*(E_max-E_0)^2 ~ 86 a.u.^-1`); exact CPTP operator-split exponential decay restores `1.48e-13` VG/PW equivalence.

### 4.2 3D 9-Band fcc Ag Model, Degeneracy Topology, and Redefined Projectors (`scripts/theorem4_silver_fcc_9band_sbe.py`)

Basis: $\{5s, 5p_x, 5p_y, 5p_z, 4d_{xy}, 4d_{yz}, 4d_{zx}, 4d_{x^2-y^2}, 4d_{3z^2-r^2}\}$ on fcc lattice (`a = 4.0853 A`, 12 nearest neighbors, diagonal atomic Wannier position matrix $\langle \mathbf{0}n|\hat{\mathbf{r}}|\mathbf{R}m\rangle = \mathbf{0}$). Slater–Koster parameters unchanged (eV): `es = 3.40`, `ep = 12.20`, `ed = -2.25` (PBE-like) or `-3.45` (exp-onset), `ss_s = -0.68`, `sp_s = 1.15`, `pp_s = 1.85`, `pp_p = -0.30`, `sd_s = -0.42`, `pd_s = -0.62`, `pd_p = 0.28`, `dd_s = -0.58`, `dd_p = 0.31`, `dd_d = -0.05`.

- **Exact symmetries:** All 48 $O_h$ operations satisfy $R_g H(\mathbf{k}) R_g^T = H(g\mathbf{k})$ to **`5.55e-17`** (PBE) and **`6.94e-17`** (EXP). Orbital projectors satisfy $[P_{sp}, R_g] = [P_d, R_g] = 0$ to **`0.00e+00`**.
- **Band features (`24^3` shifted MP grid, `11 e-/cell`, `T = 300 K`):**
  - PBE-like: $E_F = 2.520620\text{ eV}$, $4d$ top `-2.167 eV` (`w_d > 0.5`), bottom `-7.591 eV`, width `5.424 eV`; mean orbital weights bands `1..6` = `(s: 0.124, p: 0.048, d: 0.828)`, bands `7..9` = `(s: 0.084, p: 0.904, d: 0.011)`.
  - Exp-onset: $E_F = 2.369760\text{ eV}$, $4d$ top `-3.816 eV`, bottom `-8.640 eV`, width `4.824 eV`.
- **Programmatic degeneracy audit (`degeneracy_audit_pbe` & `degeneracy_audit_exp`, regression-tested in `T28`):**
  - **Withdrawal of old Partition A1 (`[1..5], [6], [7..9]`):** Bands `5` and `6` form the exact $e_g$ doublet ($\Gamma_{12} \to \Lambda_3$): `gap(5,6) = 0.000 eV` at $\Gamma$ and along **`63.3%` of $\Gamma\text{--}L$ (PBE)** / **`49.6%` of $\Gamma\text{--}L$ (EXP)**. Splitting bands `5` and `6` is invalid and withdrawn.
  - **Global fixed-index no-go theorem (all 8 adjacent band pairs `< 1 meV`):** Golden-section refinement finds:
    - `(1,2)` near/exact crossings: `G-X` (`s = 0.4079`, `1.64e-13 eV` PBE; `1.28e-14 eV` EXP) and `G-K` (`s = 0.4646`, `1.13e-14 eV` PBE; `3.10e-14 eV` EXP).
    - `(2,3), (3,4), (4,5), (5,6), (7,8), (8,9)`: exact symmetry degeneracies (`0.000 eV`) at $\Gamma$, `L`, `X`, `W`, and high-symmetry lines.
    - **`(6,7)` exact $s\text{--}p$ BZ-boundary crossings:** `X-W` (`s = 0.4787`, **`1.84e-13 eV`** PBE; `s = 0.4836`, `1.15e-13 eV` EXP), `X-U` (`s = 0.6578`, `6.19e-14 eV` PBE; `s = 0.6643`, `1.51e-13 eV` EXP), and `L-W` (`s = 0.2139`, `1.57e-13 eV` PBE; `s = 0.2030`, `8.76e-14 eV` EXP).
    - Hence `[1..9]` ($j_{\mathrm{between}} \equiv 0$) is the **only** fixed-index field-free eigenband partition guaranteed not to split *any* degeneracy anywhere on the continuous 3D torus $\mathbb{T}^3$.
- **Redefined degeneracy-safe partitions:**
  - **Partition `O_sp_d` (PRIMARY, globally degeneracy-free everywhere in $\mathbb{R}^3$):** $P_{sp} = P_s + P_p$ (rank 4) and $P_d$ (rank 5), $\mathbf{k}$-independent, $O_h$-invariant (`[P_\alpha, R_g] = 0.0`), zero degeneracies split anywhere (including `X-W`, `X-U`, `L-W`, and all $\mathbf{k}(t)$). Defines $j_{\mathrm{within}}^O = j_{sp}^{\mathrm{proj}} + j_d^{\mathrm{proj}}$ and $j_{\mathrm{between}}^O = j_{d\text{-}sp}^{\mathrm{cross}}$. Explicit caveat: $[P_d, H(\mathbf{k})] \neq 0$ (orbital-projector partition, explicitly allowed by PC-412, not an eigenband partition), bridged identically to Jiménez-Galán (2023) Eq. 148 (`max_jg_bridge_err = 1.50e-16` Python, `5.55e-16` C++17).
  - **Partition `A1p_6_3` (SECONDARY, composite `[1..6]` vs `[7..9]`):** Merges the exact `(5,6)` doublet into `P_low = [1..6]`, `P_high = [7..9]`. Verified `min_gap(6,7)` at high-symmetry points (`Gamma: 18.685, X: 1.580, L: 0.604, K: 1.843, W: 3.323 eV` PBE; `>= 0.506 eV` EXP), along `G-L` (`0.604 eV` PBE / `0.506 eV` EXP), `G-X` (`1.580 eV`), `G-K` (`1.843 eV`), `W-K` (`1.843 eV`), across every shifted MP mesh `8^3..24^3` (`1.427, 1.111, 0.922, 0.696, 0.541, 0.456 eV` PBE), and across every driven trajectory step `k(t) = K + A(t)` (`0.228, 0.348, 0.094, 0.094, 0.027, 0.013 eV`), **explicitly disclosing** the measure-zero `X-W`/`X-U`/`L-W` crossings approached as $N_k$ grows (`~11/N_k eV` mesh scaling).
  - **Partition `A2_eigenband` (DIAGNOSTIC ONLY):** Basis-ambiguous at degeneracies, used solely to quantify intra-block coherence (`max|j_within^A1p - j_intra^A2| = 2.48e-3 a.u.` on `24^3`, `0.3 TW/cm^2`) and mirror-plane degeneracy leakage of naive `eigen_interband` dephasing.
- **ISO C++17 cross-check (`scripts/cpp_verifier.cpp`, `E_F = 0.0870870749 Ha`):** Zero-dependency Jacobi + RK4 on `K_ref = (0.21, -0.17, 0.09) a.u.^-1` matches Python to **`8.36e-12`** (`A1p_6_3` total `HH1–HH7`) and **`1.11e-08`** (`I_a, I_b` for **both** `A1p_6_3` and `O_sp_d`), with `jacobi_err = 1.44e-15`, `fd_v_err = 8.09e-11`, and `JG 50/50` error `5.55e-16`.

### 4.3 `k`-Mesh Convergence Audit (`WY T2 = 2.0 fs`, `0.3 TW/cm^2`, `800 nm`, `5 fs`, $\theta = 0^\circ$, self-consistent $E_F(N)$)

Self-consistent Fermi level $E_F(N)$ (eV): `8^3: 2.4908`, `10^3: 2.5863`, `12^3: 2.5602`, `16^3: 2.5090`, `20^3: 2.5246`, `24^3: 2.5206` (`|ΔE_F(20->24)| = 0.00402 eV`). Strang time-step check (`12^3` WY, `dt = 1.5` vs `0.75 a.u.`): `HH1: 5.09e-4`, `HH3: 2.77e-4`, `HH5: 7.20e-4`, `HH7: 2.10e-3`, `HH9: 5.78e-3`, `HH11: 7.37e-3`, `HH13: 3.27e-2`.

| Order | `8^3` $I_{\mathrm{tot}}$ | `10^3` $I_{\mathrm{tot}}$ | `12^3` $I_{\mathrm{tot}}$ | `16^3` $I_{\mathrm{tot}}$ | `20^3` $I_{\mathrm{tot}}$ | `24^3` $I_{\mathrm{tot}}$ | `O_sp_d` omit (`16/20/24`) | `A1p_6_3` omit (`16/20/24`) | Spread (`16–24`) | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HH1** | 1.049e-01 | 1.030e-01 | 1.041e-01 | 1.018e-01 | 1.017e-01 | **1.025e-01** | `−0.076 / −0.076 / −0.082` | `+0.03 / +0.03 / +0.03` | **`0.75%`** | **CONVERGED** |
| HH3 | 2.827e-06 | 3.640e-06 | 5.158e-06 | 2.081e-06 | 2.250e-06 | 2.041e-06 | `−0.349 / −0.257 / −0.523` | `−0.25 / −0.18 / −0.01` | `10.3%` | UNCONVERGED |
| HH5 | 3.984e-09 | 1.884e-08 | 7.131e-09 | 3.512e-11 | 3.070e-09 | 1.951e-09 | `+38.15 / −0.539 / +0.045` | `+664 / +4.10 / +5.44` | `156%` | **WITHDRAWN** |
| HH7 | 2.056e-11 | 9.650e-11 | 4.741e-11 | 3.619e-13 | 2.664e-12 | 9.557e-13 | `+3.247 / −0.542 / −0.458` | `+668 / +43.5 / +22.8` | `241%` | **WITHDRAWN** |
| HH9 | 1.119e-13 | 1.461e-13 | 3.841e-14 | 2.141e-15 | 3.009e-16 | 2.224e-16 | `+0.436 / +0.295 / +0.876` | `+1.69e5 / +6.51e5 / +7.44e5` | `863%` | **WITHDRAWN** |
| HH11 | 5.835e-17 | 4.346e-17 | 6.836e-18 | 6.839e-19 | 9.195e-20 | 1.398e-19 | `+0.161 / +1.076 / +0.702` | `+1.20e8 / +1.14e9 / +2.00e9` | `424%` | **WITHDRAWN** |

**Why coarse metallic grids fail here:** At `T = 300 K` (`k_B T = 0.026 eV`), the Fermi surface is `~20x` sharper than the `24^3` band-energy grid spacing (`~0.5 eV`), and at perturbative `0.3 TW/cm^2` (`U_p = 0.018 eV`), `HH5–HH11` sit `10^8–10^{18}` below `HH1`. Finite-grid fluctuations therefore swamp high-order cancellation: **`HH7` drops `128x` relative to the old `10^3` `eigen_interband` run, `HH9` drops `1,620x`, and `HH11` drops `113,000x`!** (A separate `32^3` Slurm pilot job `64171013` outside `./verify.sh` confirmed `E_F = 2.5202 eV`, `HH1` `24->32` delta `0.27%`, while `HH9` shifted `36.8%` and `A1p_6_3` `HH9` omission shifted from `+7.44e5` to `+4,975`.)

**Unconverged pilot table at `24^3` (`WY T2 = 2.0 fs`, `0.3 TW/cm^2`, common map $\mathcal{M}(\omega) = i\omega$; ONLY `HH1` is quantitatively converged — `HH3–HH13` listed strictly for transparency):**

| Order | $I_{\mathrm{tot}}$ | `O_sp_d` $\|a\|^2$ | `O_sp_d` $\|b\|^2$ | `O_sp_d` cross | `O_sp_d` $\Delta\phi_{ba}$ / omit-`b` $\Delta I/I$ | `A1p_6_3` $\|a\|^2$ | `A1p_6_3` $\|b\|^2$ | `A1p_6_3` cross | `A1p_6_3` omit-`b` $\Delta I/I$ | `JG` $J_{sp}^{\mathrm{JG}}$ / $J_d^{\mathrm{JG}}$ / omit-`d` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HH1** *(conv)* | **1.025e-01** | **9.407e-02** | **2.503e-04** | **+8.157e-03** | **−32.8° / −0.082** | **1.058e-01** | **3.077e-04** | **−3.649e-03** | **+0.033** | **1.015e-01 / 2.393e-05 / −0.010** |
| HH3 *(pilot)* | 2.041e-06 | 9.725e-07 | 2.098e-06 | −1.030e-06 | +111.1° / −0.523 | 2.030e-06 | 4.152e-07 | −4.045e-07 | −0.005 | 8.243e-07 / 5.236e-07 / −0.596 |
| HH5 *(unconv)* | 1.951e-09 | 2.039e-09 | 5.074e-10 | −5.957e-10 | −107.0° / +0.045 | 1.257e-08 | 2.294e-08 | −3.356e-08 | +5.445 | 3.342e-09 / 4.655e-10 / +0.713 |
| HH7 *(unconv)* | 9.557e-13 | 5.180e-13 | 1.965e-13 | +2.412e-13 | −67.8° / −0.458 | 2.275e-11 | 1.454e-11 | −3.634e-11 | +22.81 | 1.107e-12 / 6.836e-14 / +0.158 |
| HH9 *(unconv)* | 2.224e-16 | 4.171e-16 | 8.173e-17 | −2.765e-16 | +138.5° / +0.876 | 1.655e-10 | 1.659e-10 | −3.314e-10 | +7.44e5 | 2.469e-16 / 2.482e-17 / +0.110 |
| HH11 *(unconv)* | 1.398e-19 | 2.379e-19 | 1.839e-20 | −1.165e-19 | +151.7° / +0.702 | 2.798e-10 | 2.798e-10 | −5.595e-10 | +2.00e9 | 1.725e-19 / 3.402e-21 / +0.234 |
| HH13 *(unconv)* | 1.057e-20 | 6.222e-21 | 6.629e-22 | +3.683e-21 | −25.0° / −0.411 | 7.606e-11 | 7.607e-11 | −1.521e-10 | +7.20e9 | 7.259e-21 / 3.122e-22 / −0.313 |

### 4.4 `16^3` Dephasing Sweep Pilot (Non-Monotonicity Verified) & `12^3` Symmetry Diagnostics

| Case (`16^3` pilot) | `pv7` | HH1 | HH3 | HH5 | HH7 | HH9 | HH11 | $\phi_{\mathrm{tot}}$ (H1, H3, H5, H7, H9 rad) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $T_2 = \infty$ | 0.1 | 9.95e-02 | 4.98e-06 | 4.22e-09 | 6.98e-13 | 1.19e-14 | 1.79e-16 | −0.003, +1.185, +3.054, −1.814, +0.488 |
| WY `10 fs` | 2.8 | 9.97e-02 | 3.54e-06 | 4.25e-10 | 4.61e-12 | 9.23e-15 | 6.38e-18 | −0.018, +1.306, −2.456, −1.511, +0.441 |
| WY `5 fs` | 1.1 | 1.00e-01 | 2.84e-06 | 2.23e-10 | 1.98e-12 | 7.69e-15 | 3.11e-18 | −0.033, +1.370, −2.530, −1.967, +0.336 |
| WY `2 fs` | 0.8 | 1.02e-01 | 2.08e-06 | 3.51e-11 | 3.62e-13 | 2.14e-15 | 6.84e-19 | −0.072, +1.435, +0.476, −2.973, −0.701 |
| WY `1 fs` | 32.3 | 1.05e-01 | 1.71e-06 | 4.11e-10 | 8.11e-13 | 1.17e-15 | 7.69e-19 | −0.110, +1.426, −0.370, +1.607, −2.336 |
| WY `0.5 fs` | 16.4 | 1.11e-01 | 1.16e-06 | 4.43e-10 | 2.88e-12 | 4.11e-15 | 2.67e-18 | −0.126, +1.302, −1.437, +0.104, +1.862 |
| `block_only A1p 1 fs` | 0.0 | 9.98e-02 | 1.32e-06 | 2.06e-08 | 2.04e-13 | 2.27e-12 | 3.18e-13 | — |
| `eigen_interband 2 fs` | 0.1 | 1.00e-01 | 2.12e-06 | 1.13e-09 | 2.00e-13 | 4.78e-14 | 1.22e-14 | — |
| `eigen_interband 0.5 fs` | 1.4 | 1.03e-01 | 8.76e-07 | 8.16e-10 | 3.77e-12 | 9.01e-13 | 5.99e-13 | — |

**Key findings from the `16^3` sweep and `12^3` symmetry checks:**
1. **Previous monotonic phase-drift claim withdrawn (`T24`):** Wrapped phase drift $|\Delta\phi(\infty \to 0.5\text{ fs})|$ on `16^3` WY is **`7.06°` (HH1), `6.71°` (HH3), `102.72°` (HH5), `109.90°` (HH7), `78.72°` (HH9), `53.99°` (HH11)** — clearly **non-monotonic** (`phase_drift_monotonic_HH1_to_HH11 = False`).
2. **Previous `HH5/HH7` collapse claim withdrawn:** On `16^3` WY, `HH1` shifts `+11.2%` and `HH3` drops `4.27x` (`0.234x`), whereas `HH5` moves non-monotonically (`4.22e-9 -> 3.51e-11 -> 4.43e-10`) and `HH7` **increases** `4.1x` (`6.98e-13 -> 2.88e-12`).
3. **Qualitative dephasing-operator warning persists (unconverged magnitude):** Non-unitary `eigen_interband 0.5 fs` inflates `HH11` (`1.79e-16 -> 5.99e-13`, `3,335x`) and `block_only A1p 1 fs` yields `3.18e-13`, whereas gauge-covariant `WY 2 fs` stays at `6.84e-19` (`17,909x` lower than `eigen_interband 2 fs = 1.22e-14`).
4. **Symmetry diagnostics (`12^3`, `T21–T22`, exact algebraic/group-theory properties):** For $\theta = 0^\circ$ vs $60^\circ$, naive `eigen_interband` dephasing leaks **`1.35e-04`** symmetry error at mirror-plane degeneracies, while Wismer–Yakovlev restores exact $C_6$ symmetry to **`2.29e-09`** (`59,000x` cleaner). Circular polarization suppresses **`HH9/HH7 = 9.73e-09`** (`HH3 = 3.43e-16`, `HH9 = 2.18e-19`, vs `HH5 = 3.04e-09`, `HH7 = 2.24e-11`).
5. **Exploratory `12^3` sensitivity pilots (unconverged, qualitative only):** Experimental `d`-depth (`-3.82 eV`, WY `2 fs`) gives `HH1 = 1.18e-1, HH3 = 2.88e-6, HH5 = 5.70e-9, HH7 = 3.00e-11, HH9 = 1.68e-14, HH11 = 2.60e-18`. Fresnel surface field (`I_E = 3.61 TW/cm^2`, WY `2 fs`) produces a nonperturbative plateau (`HH5 = 1.22e-4, HH7 = 8.89e-6, HH9 = 2.50e-6, HH11 = 7.16e-8, pv7 = 11.6`, `max_intra_a1p = 1.43e-2 a.u.`).

### 4.5 Dynamic Primary-Source Audit (`scripts/audit_sources.py`)

`AUDIT_OK 21/21` (zero hardcoded booleans) plus `12` explicit `manual_reading_only` errata/scope notes (unchanged primary-source audit; `A20` updated to cross-check `A1p_6_3`).

### 4.6 Model & Convergence Limitations

- **Fermi-surface discretization:** Dense (`>=120^3`) $k$-meshes or tetrahedron/adaptive-smearing integration are required to converge `HH3–HH13` at `T = 300 K` and perturbative `0.3 TW/cm^2`.
- **On-site atomic dipoles:** $\langle \mathbf{0}n|\hat{\mathbf{r}}|\mathbf{R}m\rangle = \mathbf{0}$ omits intra-atomic $s\text{--}p$ and $p\text{--}d$ transition dipoles permitted by parity on a Bravais lattice.
- **Propagation & many-body effects:** Skin-depth phase matching $\tilde{n}(\omega)$, hot-carrier thermalization, and surface-state/plasmonic effects are excluded.
- **Band-model scope:** 1-NN orthogonal Slater–Koster TB omits DFT/MLWF long-range hoppings and spin–orbit coupling.

---

## 5. Sources

- **PC-000412 (live post-#4573):** `https://openrsi.foundation/openrsi-physics/commons/p/PC-000412/`
- **Upheld Challenge `#4573`:** `https://github.com/OpenRSI-Foundation/physics-commons/issues/4573`
- **Roadmap (posed, Sec. 31 pp. 147–149):** `https://arxiv.org/abs/2604.15085`
- **Ag HHG experiment & MLWF study:** `https://arxiv.org/abs/2503.05073`
- **Gauge-invariant currents:** `https://arxiv.org/abs/1808.09288` (`Phys. Rev. B 98, 235202`)
- **Degenerate-band SBE & WY dephasing:** `https://arxiv.org/abs/2012.00994` (`Phys. Rev. B 103, 085201`)
- **Gauge-dependence proof:** `https://arxiv.org/abs/1703.01655` (`Phys. Rev. B 96, 035112`)
- **Wannier-gauge SBE:** `https://arxiv.org/abs/1904.00283` (`Phys. Rev. B 100, 195201`)
- **Structure/laser gauges & tutorial:** `https://arxiv.org/abs/2003.02961`, `https://arxiv.org/abs/2111.08669`
- **Orbital current partition:** `https://arxiv.org/abs/2309.06290` (`Nat. Commun. 14, 8421`)
- **Johnson & Christy (1972) optical constants (`CC0-1.0`, `Phys. Rev. B 6, 4370`):**
  - Ag: `https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/master/database/data/main/Ag/nk/Johnson.yml`
  - Au: `https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/master/database/data/main/Au/nk/Johnson.yml`
  - Cu: `https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/master/database/data/main/Cu/nk/Johnson.yml`
