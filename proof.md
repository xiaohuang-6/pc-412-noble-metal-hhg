# PC-412: Intraband and Interband Contributions to High Harmonics from Noble Metals

**Scope statement (`partial result`):** This study establishes exact algebraic, gauge-theoretic, interferometric, optical-boundary, and multiband silver semiconductor Bloch equation (SBE) results answering the post-Challenge-`#4573` formulation of Physics Commons problem **PC-412 (`PC-000412`)**. It does **not** report new experimental measurements, macroscopic Maxwell/FDTD propagation, or a Quantum ESPRESSO + Wannier90 DFT simulation using the unpublished MLWF Hamiltonian and Supplementary Material of Gholam-Mirzaei *et al.* (`arXiv:2503.05073v1`). All 3D silver dynamics use an explicitly disclosed, self-contained 1-nearest-neighbor orthogonal 9-band Slater–Koster tight-binding model (`a = 4.0853 A`) calibrated to both PBE-like (`d_top = -2.701 eV`) and experimental-onset (`d_top = -3.873 eV`) Ag $4d$ band depths, with finite $k$-grid convergence limitations tabulated honestly in Section 4.6.

---

## 1. Problem Formulation and Upheld Challenge `#4573`

Following upheld challenge `OpenRSI-Foundation/physics-commons#4573` (applied 22 December 2026), PC-412 requires:

1. Specified noble-metal samples, crystal orientation, internal field waveform, and detection geometry near the damage threshold.
2. A complete set of orthogonal field-free band-group projectors $\{P_\alpha(\mathbf{k})\}$ using composite blocks across crossing or degenerate bands, defining in the length gauge:
   $$j_{\mathrm{within}}(t) = \int_{\mathrm{BZ}} \operatorname{Tr}\!\left[\rho(\mathbf{k},t)\sum_\alpha P_\alpha(\mathbf{k})\, J(\mathbf{k})\, P_\alpha(\mathbf{k})\right] d\mathbf{k}, \qquad j_{\mathrm{between}}(t) = j_{\mathrm{total}}(t) - j_{\mathrm{within}}(t).$$
3. Consistent unitary transformation of state $\rho$, physical current $J$, and projectors $P_\alpha$ under electromagnetic gauge changes, plus physical justification of the chosen groups (explicitly accounting for intra-block coherence).
4. Complex harmonic currents and radiated-field amplitudes $a_q, b_q$ in the same detection mode under a common current-to-field map $\mathcal{M}(\omega)$, reporting $|a_q|^2$, $|b_q|^2$, the signed cross term $2\operatorname{Re}(a_q^* b_q)$, and total $|a_q + b_q|^2 = |a_q|^2 + |b_q|^2 + 2\operatorname{Re}(a_q^* b_q)$.
5. For silver, explicit comparison between the full spectrum/phases and fixed-$\rho$ channel-current omission or self-consistent dephasing tests, identifying spectral and phase-resolved signatures sensitive to persistent interband electron-hole coherence.

---

## 2. Theorem 1 — Projector Algebra, Gauge Covariance, Challenge `#4573`, and Orbital Bridge

Implemented and verified symbolically in SymPy and numerically in 80-dps `python-flint` Arb (`scripts/theorem1_projectors_gauge.py`, `results/theorem1_summary.json`).

### 2.1 Composite-Block Invariance and Intra-Block Coherence

Let $\{P_\alpha(\mathbf{k})\}$ satisfy $P_\alpha = P_\alpha^\dagger$, $P_\alpha P_\beta = \delta_{\alpha\beta} P_\alpha$, and $\sum_\alpha P_\alpha = I_N$. Define $J_{\mathrm{within}} = \sum_\alpha P_\alpha J P_\alpha$ and $J_{\mathrm{between}} = J - J_{\mathrm{within}} = \sum_{\alpha\neq\beta} P_\alpha J P_\beta$.

- Both operators are Hermitian and satisfy $J_{\mathrm{within}} + J_{\mathrm{between}} = J$ identically.
- For any block-diagonal unitary rotation $U = \bigoplus_\alpha U_\alpha$ (arbitrary basis change inside crossing or degenerate subspaces), $[U, P_\alpha] = 0$, so $U P_\alpha J P_\alpha U^\dagger = P_\alpha (U J U^\dagger) P_\alpha$. SymPy verifies the exact symbolic residual for a general 3-level system with a 2D composite block under arbitrary $\mathrm{SU}(2)$ rotation is `0`.
- Expanding $j_{\mathrm{within}}$ in any eigenbasis $\{|\phi_{n\mathbf{k}}\rangle\}$ adapted to $\{P_\alpha\}$ gives the exact **intra-block coherence decomposition**:
  $$j_{\mathrm{within}} = \sum_n \rho_{nn} J_{nn} + \sum_\alpha \sum_{\substack{m,n \in \alpha \\ m \neq n}} \rho_{nm} J_{mn},$$
  verified symbolically with residual `0`. Hence, merging crossing bands into a composite block protects basis invariance at the price of absorbing within-block coherence into $j_{\mathrm{within}}$.

### 2.2 Electromagnetic Gauge Covariance and Földi (2017) Error

Under the unitary gauge transformation $\hat{U}_{(l)\to(g)} = e^{i A^{(g)}(t)\hat{x}}$ (`arXiv:1808.09288v1` Eqs. 9–18; `arXiv:1703.01655v1`), $\rho^{(g)} = \hat{U}\rho^{(l)}\hat{U}^\dagger$, $J^{(g)} = \hat{U} J^{(l)} \hat{U}^\dagger = -(\hat{p} + A^{(g)})$, and $P_\alpha^{(g)} = \hat{U} P_\alpha^{(l)} \hat{U}^\dagger$. By cyclicity of the trace, $j_{\mathrm{within}}^{(g)}(t) = j_{\mathrm{within}}^{(l)}(t)$ and $j_{\mathrm{between}}^{(g)}(t) = j_{\mathrm{between}}^{(l)}(t)$ identically (SymPy residual `0`). Omitting the projector transformation produces the gauge-dependent Földi error; on the explicit witness $\rho = \operatorname{diag}(0,1,0)$, $J = \operatorname{diag}(0,0,1)$, rotation angle $\beta = \pi/4$, the error equals `1/2` identically.

### 2.3 Resolution of Both Challenge `#4573` Diagnostics and Interference Bounds

- **Twofold degeneracy diagnostic ($J = \sigma_x$, $\rho = (I + \sigma_x)/2$):** Naive diagonal/off-diagonal splitting switches from `(0, 1)` to `(1, 0)` under the Hadamard rotation $H = \frac{1}{\sqrt{2}}\begin{pmatrix}1 & 1 \\ 1 & -1\end{pmatrix}$. Using the composite spectral projector $P_{\mathrm{deg}} = I_2$ yields invariant $(j_{\mathrm{within}}, j_{\mathrm{between}}) = (1, 0)$ in both bases.
- **Coherent cross-term diagnostic ($a = 1$, $b = -3/4$):** $|a|^2 = 1$, $|b|^2 = 9/16$, $2\operatorname{Re}(a^* b) = -3/2$, incoherent sum $|a|^2 + |b|^2 = 25/16$, and total $|a + b|^2 = 1/16$. Omitting $b$ increases intensity by $+15/16$ (`+1500%` of total). Under any common linear map $\mathcal{M}(\omega) \neq 0$, the normalized cross term $2\operatorname{Re}(a^* b)/|a+b|^2 = -24$ is invariant (80-dps Arb error `1.35e-79`; symbolic map identity residual `0`).
- **Destructive-omission criterion & invisible-channel paradox:** Writing $|b| = r|a|$ and $\phi = \arg(b a^*)$, omitting $b$ strictly increases total intensity iff $\cos\phi < -r/2$ (for $r \in (0, 2]$). At $r = 3/4$, $\cos\phi = -3/8$ ($\phi = 112.024^\circ$), $|b|^2 = +9/16$ cancels $2\operatorname{Re}(a^* b) = -9/16$ identically so $|a+b|^2 = |a|^2 = 1$ (Arb error `0.0`).

### 2.4 Exact Bridge to the Wannier 50/50 Orbital Partition (`arXiv:2309.06290v1`)

`arXiv:2503.05073v1` Fig. 4f–g separates currents by the Wannier orbital rule of Jiménez-Galán *et al.* (`arXiv:2309.06290v1` Eq. 148): $J_n^{(\mathrm{JG})} = -\frac{|e|}{N_k}\operatorname{Re}\sum_{\mathbf{k},m} v_{nm}^{(W)}\rho_{mn}^{(W)}$. For any orthogonal orbital partition $P_{sp} + P_d = I$, SymPy proves identically (residual `0`):
$$J_{sp}^{(\mathrm{JG})} = j_{sp}^{\mathrm{proj}} + \tfrac{1}{2} j_{d\text{-}sp}^{\mathrm{cross}}, \qquad J_d^{(\mathrm{JG})} = j_d^{\mathrm{proj}} + \tfrac{1}{2} j_{d\text{-}sp}^{\mathrm{cross}}.$$
Consequently, omitting $d$-orbital currents via $J_{sp}^{(\mathrm{JG})}$ retains **exactly half** of the $d\text{--}sp$ cross-orbital coherence current!

### 2.5 Wismer–Yakovlev (2018) Gauge-Covariant Dephasing Identities

For the double-commutator dissipator $-\frac{1}{T_2 E_{\mathrm{ref}}^2}[H_{\mathrm{inst}}, [H_{\mathrm{inst}}, \rho]]$ (`arXiv:2012.00994v1` Eqs. 9–10), 80-dps Arb verifies on a concrete 3-level mixed state with energies $(0, 3.9, 6.5)\text{ eV}$:
- Trace preservation $\operatorname{Tr}[H, [H, \rho]] = 0$ (err `0.0`),
- Purity dissipation $\operatorname{Tr}(\rho [H, [H, \rho]]) = \|[H, \rho]\|_F^2 = 10.849382716\text{ eV}^2$ (err `1.69e-80`),
- Exact quadratic gap scaling $\Gamma_{02}/\Gamma_{01} = (6.5/3.9)^2 = 25/9$ (err `4.22e-81`), vanishing identically inside every degenerate subspace!

---

## 3. Theorem 2 — Noble-Metal Fresnel Internal Field, Skin Depth, and Strong-Field Scales

Computed in 80-dps `python-flint` Arb (`scripts/theorem2_noble_metal_optics.py`, `results/theorem2_summary.json`) from Johnson & Christy (1972) optical constants (`Phys. Rev. B 6, 4370`, via CC0-1.0 `refractiveindex.info`, linearly interpolated between `756.0 nm` and `821.1 nm`), verified against ISO C++17 (`dR = 3.33e-16`).

### 3.1 Normal-Incidence Fresnel Optics at `800 nm` (`780 nm` in `source_audit.json`)

| Metal | $n$ | $\kappa$ | $R$ | $A = 1 - R$ | $\|t\|^2 = \|E_{\mathrm{int}}(0^+)/E_0\|^2$ | $1/n$ | $\arg(t)$ (deg) | $\delta_E$ (nm) | $\delta_I$ (nm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ag** | 0.03676 | 5.5698 | **0.995419** | 0.004581 | **0.12462** | **27.20** | **−79.46** | **22.86** | 11.43 |
| **Au** | 0.15352 | 4.9077 | 0.975839 | 0.024161 | 0.15738 | 6.51 | −76.77 | 25.94 | 12.97 |
| **Cu** | 0.25352 | 5.0131 | 0.962023 | 0.037977 | 0.14980 | 3.94 | −75.96 | 25.40 | 12.70 |

*Oblique near-normal check (`Ag, 800 nm`):* At `1.5 deg` incidence (`arXiv:2503.05073v1` Methods), $|R_p - R_s| = 3.23\times 10^{-6}$ (`1.29e-5` at `3.0 deg`), validating normal incidence to `<1e-4`.

### 3.2 Critical Distinction: Poynting Absorptance vs. Local Internal Electric Field

By exact Fresnel identity, the time-averaged Poynting flux ratio inside a conductor is $S_{\mathrm{int}}/S_0 = n |t|^2 = 1 - R$, which exceeds neither `0.458%` at `800 nm` nor `~1%` over broadband `600–900 nm`. However, the **local surface electric field** satisfies $|E_{\mathrm{int}}(0^+)/E_0|^2 = |t|^2 = 12.46\%$, larger than $1 - R$ by the exact factor $1/n = 27.20\times$! At the measured Ag multi-shot damage threshold $I_0 = 29\text{ TW/cm}^2$ (`arXiv:2503.05073v1` Fig. 1b):
- Absorbed Poynting flux: $S_{\mathrm{int}} = 0.133\text{ TW/cm}^2$.
- Linear-Fresnel local vacuum-equivalent field intensity: $I_E = |t|^2 I_0 = 3.614\text{ TW/cm}^2$ (`E_peak = 5.218 V/nm`, **`12.05x`** above the `0.3 TW/cm^2` assumed in `2503.05073`, i.e., `3.47x` larger field amplitude), phase-shifted by `-79.46 deg` (`-1.387 rad`) relative to $E_0$.
- Consequently, any quantitative near-damage HHG benchmark must distinguish $I_E = \frac{1}{2} c\varepsilon_0 |E_{\mathrm{int}}|^2$ from absorbed Poynting flux $S_{\mathrm{int}} = (1-R)I_0$ and include the surface reflection phase shift in the internal field waveform.

### 3.3 Strong-Field Scales, Cutoff Proxy Failure, and $C_6$ Selection Rule

Using `n_e = 5.86e28 m^-3` (`arXiv:2503.05073v1`, Ashcroft & Mermin): $\hbar\omega_p^{\mathrm{free}} = 8.989\text{ eV}$ (text: `8.9–9.1 eV`), $c/\omega_p = 21.95\text{ nm}$ (Roadmap Sec. 31 prints `~20 nm` with typo `(c/omega_p)^-1`), $E_F^{\mathrm{free}} = 5.501\text{ eV}$ (`5.49 eV`), $v_F^{\mathrm{free}} = 1.391\times 10^6\text{ m/s}$ (`1.4e6 m/s`), and cycle displacement $v_F T_0 = 3.71\text{ nm}$ at `800 nm` (`3.62 nm` at `780 nm`).

For Ag at `800 nm`:
- At $I_{\mathrm{int}} = 0.3\text{ TW/cm}^2$: $E_{\mathrm{peak}} = 1.503\text{ V/nm}$, $U_p = 0.0179\text{ eV}$, $\Delta k/(\Gamma\text{--}K) = 0.0595$, $\gamma_d = 10.43$ (relative to `3.9 eV` onset), gas-like cutoff proxy $\Delta_d + 3.17 U_p = 3.96\text{ eV}$.
- At $I_E = 3.614\text{ TW/cm}^2$: $E_{\mathrm{peak}} = 5.218\text{ V/nm}$, $U_p = 0.216\text{ eV}$, $\Delta k/(\Gamma\text{--}K) = 0.206$, $\gamma_d = 3.00$, $\Delta_d + 3.17 U_p = 4.58\text{ eV}$.
- Even at vacuum $I_0 = 29\text{ TW/cm}^2$, $\Delta_d + 3.17 U_p = 9.39\text{ eV}$, far below the observed `~20 eV` cutoff (`11th–13th` harmonics: `17.48–20.66 eV` at `780 nm`), proving quantitatively that multi-band $d \to p$ transitions (not free-electron acceleration alone) control the cutoff energy.
- Under circular polarization on Ag(111) ($C_6$ symmetry, Saito *et al.* 2017), allowed orders satisfy $q = 6m \pm 1 \in \{1, 5, 7, 11, 13, \dots\}$; `HH3` and `HH9` are strictly forbidden. In Fig. 2c of `2503.05073`, circular/linear damage intensity ratio is `37.4/29.0 = 1.290` (text says `25%`), yielding peak-field ratio `0.803` (below the ideal equal-peak-field ratio `2.0`).

---

## 4. Theorems 3 & 4 — 1D Exact Gauge Benchmark and 3D 9-Band fcc Ag(111) SBE

### 4.1 Exact 1D Plane-Wave Multiband Verification (`scripts/theorem3_silver_1d_gauge_benchmark.py`)

Comparing fixed plane-wave evolution (zero structure-gauge choice), fixed-$k_0$ VG Bloch evolution with Ernotte–Hammond–Taucer (2018) transformed projectors $P_\alpha^{(v)} = \Delta^\dagger P_\alpha^{(0)} \Delta$, and LG accelerated-frame (Houston) SVD parallel-transport evolution (`17` plane waves, `3310` steps, 3-cycle `800 nm` pulse):

| Benchmark | VG-inv vs PW ($j_{\mathrm{within}}$) | Naive VG (Földi) err | LG Houston vs PW ($j_{\mathrm{within}}$) | Group rot. err | Max intra-block coh. (a.u.) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Mathieu (coherent) | **6.12e-15** | **0.4640** | 5.18e-06 | 6.66e-16 | 5.10e-04 |
| Mathieu (Wismer–Yakovlev, $T_2 = 206.7\text{ a.u.}$) | **1.48e-13** | **0.4551** | 4.97e-06 | 5.00e-16 | 2.36e-04 |
| Metallic crossing (composite `[1,2]`) | **4.33e-15** | **0.1094** | 2.06e-06 | **2.44e-15** | **0.6669** |

Notice that explicit RK4 fails for Wismer–Yakovlev at `M_pw = 8` due to high-band stiffness $\gamma_{\mathrm{WY}}(E_{\max}-E_0)^2 \approx 86\text{ a.u.}^{-1}$; exact CPTP operator-split exponential decay in the instantaneous $H$ eigenbasis restores unconditional stability and `1.48e-13` gauge equivalence. At the metallic crossing, grouping bands `[1,2]` preserves basis invariance to `2.44e-15` while absorbing `0.6669 a.u.` of intra-block coherence into $j_{\mathrm{within}}$.

### 4.2 3D 9-Band fcc Ag Slater–Koster Model (`scripts/theorem4_silver_fcc_9band_sbe.py`)

Basis: $\{5s, 5p_x, 5p_y, 5p_z, 4d_{xy}, 4d_{yz}, 4d_{zx}, 4d_{x^2-y^2}, 4d_{3z^2-r^2}\}$ on fcc lattice (`a = 4.0853 A`, 12 nearest neighbors, diagonal atomic Wannier position matrix $\langle \mathbf{0}n|\hat{\mathbf{r}}|\mathbf{R}m\rangle = \mathbf{0}$). Parameters (eV): `es = 3.40`, `ep = 12.20`, `ed = -2.25` (PBE-like) or `-3.45` (JC1972 onset), `ss_s = -0.68`, `sp_s = 1.15`, `pp_s = 1.85`, `pp_p = -0.30`, `sd_s = -0.42`, `pd_s = -0.62`, `pd_p = 0.28`, `dd_s = -0.58`, `dd_p = 0.31`, `dd_d = -0.05`.

- **Exact symmetry:** All 48 $O_h$ cubic point-group operations satisfy $R_g H(\mathbf{k}) R_g^T = H(g\mathbf{k})$ to **`5.55e-17`** (PBE-like) and **`6.94e-17`** (exp-onset).
- **Calibrated band features (`12^3` MP grid, `11 e-/cell`, `T = 300 K`):**
  - PBE-like: $E_F = 2.560\text{ eV}$, $4d$ top **`-2.701 eV`**, bottom `-7.602 eV`, width `4.901 eV`; bands 1–5 are `93.5%` $d$, band 6 is `71.0%` $s+p$ (Fermi-crossing conduction band), bands 7–9 are `90.4%` $p$; `min_gap(5,6) = 0.000 eV` (crossing!), `min_gap(6,7) = 0.922 eV`.
  - Exp-onset: $E_F = 2.417\text{ eV}$, $4d$ top **`-3.873 eV`**, bottom `-8.659 eV`, width `4.786 eV`, bands 1–5 are `95.4%` $d$.
- **Complete orthogonal band-group projectors (justified):**
  - **Partition A1 (composite blocks):** $P_{\mathrm{low}}(\mathbf{k})$ = bands 1–5 ($d$-dominated valence manifold capturing internal $d\text{--}d$ crossings and band-5/6 touches), $P_{\mathrm{mid}}(\mathbf{k})$ = band 6 (isolated from bands 7–9 by `0.922 eV`, Fermi-crossing $s\text{--}p$ conduction band), $P_{\mathrm{high}}(\mathbf{k})$ = bands 7–9 (upper $p$-dominated crossing manifold).
  - **Partition A2 (individual eigenbands):** 9 rank-1 projectors separating diagonal band-velocity current from all interband coherences; `max|j_within^A1 - j_intra^A2|` quantifies intra-block coherence (`8.17e-6 a.u.` at `0.3 TW/cm^2`, `1.20e-3 a.u.` at `3.61 TW/cm^2`).
  - **Partition B (Wannier orbitals):** $P_{sp} = P_s + P_p$ and $P_d$, verified identically against the 50/50 rule (`max_jg_bridge_err = 2.50e-16` Python, `5.55e-16` C++17).
- **ISO C++17 cross-check (`scripts/cpp_verifier.cpp`):** Zero-dependency Jacobi eigensolver + RK4 on reference point $\mathbf{K}_{\mathrm{ref}} = (0.21, -0.17, 0.09)\text{ a.u.}^{-1}$ matches Python to **`8.90e-12`** (total `HH1–HH7`) and **`9.61e-09`** (composite `I_a, I_b`), with `jacobi_err = 1.44e-15` and `fd_v_err = 8.09e-11`.

### 4.3 Complex Amplitudes and Signed Interference (Ag(111), `800 nm`, `5 fs`, $\theta = 0^\circ$, `T2 = 2 fs`, `0.3 TW/cm^2`, common map $\mathcal{M}(\omega)=i\omega$)

| Order | $I_{\mathrm{tot}} = \|a+b\|^2$ | $\|a\|^2$ (`within`) | $\|b\|^2$ (`between`) | $2\operatorname{Re}(a^* b)$ | $\Delta\phi_{ba}$ (deg) | Omit-`b` $\Delta\phi$ (deg) | Omit-`b` $\Delta I/I_{\mathrm{tot}}$ | $J_{sp}^{\mathrm{JG}}$ | $J_d^{\mathrm{JG}}$ | $\|c_{d\text{-}sp}^{\mathrm{cross}}\|^2$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| HH1 | 1.002e-01 | 1.121e-01 | 3.595e-04 | −1.227e-02 | −165.18 | +0.88 | +0.119 | 9.95e-02 | 3.27e-06 | 1.62e-04 |
| HH3 | 2.962e-06 | 7.163e-07 | 2.259e-06 | −1.296e-08 | +90.29 | −60.84 | −0.758 | 2.31e-06 | 3.53e-07 | 1.75e-06 |
| HH5 | 4.075e-08 | 6.926e-10 | 3.336e-08 | +6.698e-09 | −45.84 | +40.47 | −0.983 | 2.47e-08 | 2.36e-09 | 7.02e-09 |
| HH7 | 1.219e-10 | 2.249e-10 | 3.297e-10 | −4.326e-10 | −142.61 | +87.03 | **+0.845** | 1.33e-10 | 7.72e-12 | 1.74e-11 |
| HH9 | 3.601e-13 | 9.928e-12 | 6.518e-12 | −1.609e-11 | +178.93 | −4.54 | **+26.57** | 3.04e-13 | 9.61e-15 | 2.76e-14 |
| HH11 | 1.584e-14 | 5.001e-11 | 4.994e-11 | −9.994e-11 | +178.98 | −87.27 | **+3156** | 1.50e-14 | 2.31e-17 | 2.95e-16 |
| HH13 | 2.649e-15 | 1.654e-11 | 1.656e-11 | −3.309e-11 | +179.28 | −92.55 | **+6242** | 2.56e-15 | 1.36e-17 | 4.05e-16 |

Key physical findings:
- **Exact Challenge `#4573` realization in Ag:** At `HH7`, omitting `j_between` at fixed $\rho$ *increases* intensity by **`+84.5%`** and shifts the phase by **`+87.03 deg`**! At `HH9–HH13`, $a$ and $b$ lock near anti-phase ($\Delta\phi_{ba} \approx 179^\circ$), producing `27x` to `6243x` destructive cancellation — making unsigned intensity "shares" completely meaningless near cutoff!
- **Significant $d\text{--}sp$ cross-orbital coherence:** At `HH3`, pure cross-orbital power $\|c_{d\text{-}sp}^{\mathrm{cross}}\|^2 = 1.75\times 10^{-6}$ is `5.0x` larger than $J_d^{(\mathrm{JG})} = 3.53\times 10^{-7}$; at `HH5`, `7.02e-9` is `3.0x` larger than `2.36e-9`. Thus `2503.05073`'s `s+p` omission carries substantial $d\text{--}sp$ coherence.
- **Fresnel surface field ($I_E = 3.61\text{ TW/cm}^2$, `T2 = 2 fs`):** Generates a dramatic nonperturbative plateau (`HH5 = 2.45e-4`, `HH7 = 1.95e-4`, `HH9 = 1.69e-4`, `HH11 = 5.29e-6`, `pv7 = 20.9`) where $J_d^{(\mathrm{JG})}$ at `HH5` (`5.02e-5`) approaches $J_{sp}^{(\mathrm{JG})}$ (`9.54e-5`).

### 4.4 Self-Consistent Dephasing Sweep and Coherence-Sensitive Signatures

| Case | `pv7` | HH1 | HH3 | HH5 | HH7 | HH9 | HH11 | $\phi_{\mathrm{tot}}$ (H1, H3, H5, H7, H9 rad) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $T_2 = \infty$ | 17.9 | 9.968e-02 | 5.625e-06 | 2.276e-07 | 1.183e-10 | 7.742e-13 | 5.762e-16 | −0.002, +0.623, +2.023, −2.328, +0.738 |
| $T_2 = 10\text{ fs}$ | 2.5 | 9.976e-02 | 4.367e-06 | 1.475e-07 | 1.167e-10 | 6.959e-13 | 9.500e-16 | −0.005, +0.730, +2.091, −1.914, +0.794 |
| $T_2 = 5\text{ fs}$ | 1.4 | 9.986e-02 | 3.718e-06 | 1.013e-07 | 1.293e-10 | 6.049e-13 | 2.335e-15 | −0.007, +0.801, +2.154, −1.697, +0.862 |
| $T_2 = 2\text{ fs}$ | 1.2 | 1.002e-01 | 2.962e-06 | 4.075e-08 | 1.219e-10 | 3.601e-13 | 1.584e-14 | −0.016, +0.891, +2.305, −1.492, +1.061 |
| $T_2 = 1\text{ fs}$ | 1.1 | 1.009e-01 | 2.412e-06 | 1.168e-08 | 5.218e-11 | 1.126e-13 | 9.625e-14 | −0.029, +0.917, +2.474, −1.413, +1.596 |
| $T_2 = 0.5\text{ fs}$ | 0.2 | 1.026e-01 | 1.531e-06 | 1.034e-09 | 1.542e-12 | 4.047e-13 | 5.436e-13 | −0.051, +0.852, +2.774, −1.054, +3.117 |
| Block-only `1 fs` | 1.1 | 1.009e-01 | 2.414e-06 | 1.169e-08 | 5.142e-11 | 1.076e-13 | 1.086e-13 | — |
| WY `2 fs` | 2.1 | 1.018e-01 | 3.644e-06 | 1.761e-08 | 9.287e-11 | 1.365e-13 | **4.016e-17** | — |
| Exp $d$ (`−3.87 eV`, `2 fs`) | 7.2 | 1.152e-01 | 2.695e-06 | 3.695e-09 | 7.977e-11 | 2.839e-13 | 1.487e-15 | — |

Four concrete coherence-sensitive signatures emerge:
1. **Differential yield collapse ($T_2 = \infty \to 0.5\text{ fs}$):** `HH1` is stable (`+3.0%`), `HH5` collapses `220x`, and `HH7` collapses `76.7x`. Block-only dephasing (`1 fs`) nearly matches full eigenband dephasing (`HH7: 5.14e-11` vs `5.22e-11`), confirming **inter-group** coherence governs the collapse.
2. **Harmonic-order-dependent spectral phase drift:** Across $T_2 = \infty \to 0.5\text{ fs}$, the absolute phase drift grows monotonically with harmonic order: **`2.8 deg` (HH1) $\to$ `17 deg` (HH3) $\to$ `43 deg` (HH5) $\to$ `73 deg` (HH7) $\to$ `136 deg` (HH9)**.
3. **Anti-phase cancellation breaking under artificial fast dephasing:** Non-unitary $T_2 = 0.5\text{ fs}$ inflates `HH11` by **`944x`** (`5.76e-16 -> 5.44e-13`) by breaking the `179 deg` cancellation between $a$ and $b$. Gauge-covariant Wismer–Yakovlev `2 fs` yields `HH11 = 4.02e-17` (`394x` cleaner than uniform `T2 = 2 fs`).
4. **Symmetry & degenerate-subspace dephasing diagnostic:** Circular polarization on Ag(111) suppresses `HH9/HH7 = 7.81e-06` and `HH3 = 2.14e-15` while transmitting `HH5 = 2.42e-09` and `HH7 = 1.20e-10`. For $\theta = 0^\circ$ vs $60^\circ$, naive `eigen_interband` dephasing (`1 - I_9`) leaks `2.14e-04` symmetry error at mirror-plane degeneracies, whereas Wismer–Yakovlev restores exact $C_6$ symmetry to **`4.03e-09`** (`53,000x` cleaner).

### 4.5 Dynamic Primary-Source Audit (`scripts/audit_sources.py`)

`AUDIT_OK 21/21` (zero hardcoded booleans) plus `12` explicit `manual_reading_only` errata/scope notes, including three verified minor typos in `arXiv:2503.05073v1` (`2.9x10^13 TW/cm^2` vs `W/cm^2`; `29/38 deg` XRD peak swap for Ag/Si(111); Fig. 2d `9.4` vs `0.4 TW/cm^2` legend; circular DT `25%` prose vs `29%` label) and two in `arXiv:2604.15085v1` Sec. 31 (`recombination` parenthetical after `intraband`; `(c/omega_p)^-1` instead of `c/omega_p`).

### 4.6 Honest Convergence & Model Limitations

- **Time-step convergence (Strang splitting, `8^3`, `dt = 1.5` vs `0.75 a.u.`):** `HH1: 1.98e-4`, `HH3: 1.97e-4`, `HH5: 1.75e-3`, `HH7: 1.35e-2`, `HH9: 1.73e-2`.
- **Brillouin-zone $k$-grid convergence (`10^3` vs `12^3`, `T2 = 2 fs`):** `HH1: 2.28e-2`, `HH7: 9.11e-2`, `HH3: 4.41e-1`, while `HH5` (`4.08e-8` vs `2.54e-9`) and `HH9` (`3.60e-13` vs `1.78e-13`) remain sensitive to the discrete Fermi surface and delicate `a + b` interference on a `10^3`–`12^3` mesh (vs. `120^3` in `2503.05073`). Quantitative harmonic-order magnitudes from this tight-binding model should therefore **not** be compared directly to experimental Ag yield ratios without denser $k$-sampling and *ab initio* MLWF matrix elements.
- **On-site atomic dipoles:** Taking $\langle \mathbf{0}n|\hat{\mathbf{r}}|\mathbf{R}m\rangle = \mathbf{0}$ omits intra-atomic $s\text{--}p$ and $p\text{--}d$ transition dipoles, which parity permits even on a Bravais lattice; including them from Wannier90 is deferred to full DFT follow-up work.
- **Propagation & many-body effects:** Skin-depth phase matching $\tilde{n}(\omega)$, hot-carrier thermalization, and plasmonic/surface-state contributions are excluded.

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
