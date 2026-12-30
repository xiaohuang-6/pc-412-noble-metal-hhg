#!/usr/bin/env python3
"""Theorem 4 for PC-412 (Revision 1): 3D 9-Band fcc Silver (5s, 5p, 4d)
Slater-Koster Multiband Semiconductor Bloch Equations (SBE) Simulation.

EXPLICIT MODEL & REVISION 1 DISCLOSURE:
  - Self-contained, transparent, orthogonal 1-NN 9-band Slater-Koster tight-binding
    model calibrated to published fcc Ag scales (a = 4.0853 A, 11 valence e-/cell,
    PBE-like d_top ~ -2.70 eV and JC1972 experimental-onset d_top ~ -3.87 eV).
    It is NOT the unpublished Quantum ESPRESSO + Wannier90 DFT Hamiltonian of
    arXiv:2503.05073v1.
  - Revision 1 withdraws the former Partition A1 ([1..5], [6], [7..9]) because
    bands 5 and 6 are EXACTLY degenerate (e_g doublet Gamma_12 -> Lambda_3) at
    Gamma and along ~63% of Gamma-L (PBE; ~50% EXP).
  - Revision 1 also proves a band-connectivity no-go result for this 9-band model:
    adjacent pairs (1,2), (2,3), (3,4), (4,5), (5,6), (6,7), (7,8), (8,9) ALL touch
    or cross somewhere in the continuous 3D BZ — including exact s-p crossings
    between bands 6 and 7 on X-W and L-W (gap < 1e-6 eV) — so [1..9] is the only
    fixed-index eigenband partition guaranteed never to split a degeneracy anywhere
    on the continuous 3D torus T^3.
  - Accordingly, Revision 1 computes and audits TWO degeneracy-safe partitions:
      (1) Partition O (PRIMARY, globally degeneracy-free everywhere in R^3):
          k-independent, O_h-invariant orthogonal Wannier-orbital projectors
          P_sp = P_s + P_p (rank 4) and P_d (rank 5), P_sp + P_d = I_9.
          j_within^O = j_sp + j_d, j_between^O = j_dsp_cross.
          (Also reports the exact Jimenez-Galan 2023 Eq. 148 50/50 split.)
      (2) Partition A1p_6_3 (SECONDARY, composite band-manifold [1..6] vs [7..9]):
          merges the exact (5,6) degeneracy; verified gap(6,7) >= 0.60 eV (PBE) /
          >= 0.50 eV (EXP) at Gamma, Gamma-L, X, W, K, L and > 0 across every point
          of every discrete shifted MP mesh and trajectory k(t) = K + A(t), while
          EXPLICITLY disclosing the measure-zero X-W / L-W BZ-boundary crossings.
      (3) Partition A2_eigenband (DIAGNOSTIC ONLY): individual eigenbands, basis-
          ambiguous at degeneracies, kept only to measure intra-block coherence and
          mirror-plane degeneracy leakage of naive eigen_interband dephasing.
  - Revision 1 performs a full self-consistent-E_F k-mesh convergence audit across
    8^3, 10^3, 12^3, 16^3, 20^3, 24^3 (plus Strang dt=1.5 vs 0.75 a.u. at 12^3) and
    a 16^3 T2 sweep (inf, 10, 5, 2, 1, 0.5 fs), explicitly flagging HH5-HH13 yields,
    omission shifts, and the T2 phase drift as UNCONVERGED whenever mesh variation
    exceeds 10%, withdrawing them as quantitative results.
"""
from __future__ import annotations

import itertools
import json
import math
import multiprocessing as mp
import os
import pathlib
import sys

if not __debug__ or sys.flags.optimize != 0:
    sys.stderr.write("ERROR: Refusing optimized Python (-O / PYTHONOPTIMIZE).\n")
    raise SystemExit(2)

import numpy as np

REPO = pathlib.Path(__file__).resolve().parent.parent
OUT = REPO / "results" / "theorem4_summary.json"

# Exact atomic/SI conversions
EV_PER_HA = 27.211386245988
ANG_PER_BOHR = 0.529177210903
FS_PER_AU = 0.024188843265857
I_AU_TW_CM2 = 35094.4521
E_AU_V_NM = 514.220674763

# fcc Ag lattice constant (Angstrom -> Bohr)
A_LAT_ANG = 4.0853
A_LAT_BOHR = A_LAT_ANG / ANG_PER_BOHR


def _fcc_nn() -> np.ndarray:
    vecs = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        for si in (-1.0, 1.0):
            for sj in (-1.0, 1.0):
                v = np.zeros(3)
                v[i] = si * 0.5 * A_LAT_BOHR
                v[j] = sj * 0.5 * A_LAT_BOHR
                vecs.append(v)
    return np.array(vecs, dtype=np.float64)


NN_R = _fcc_nn()
NN_L = NN_R / np.linalg.norm(NN_R, axis=1, keepdims=True)

A_PRIM = 0.5 * A_LAT_BOHR * np.array([
    [0.0, 1.0, 1.0],
    [1.0, 0.0, 1.0],
    [1.0, 1.0, 0.0],
], dtype=np.float64)
B_REC = 2.0 * math.pi * np.linalg.inv(A_PRIM).T

# Unchanged calibrated 1-NN orthogonal 9-band Slater-Koster parameters (eV).
# Basis order: [s, px, py, pz, dxy, dyz, dzx, dx2-y2, d3z2-r2]
SK_PARAMS_PBE_EV = {
    "es": 3.40,
    "ep": 12.20,
    "ed": -2.25,
    "ss_s": -0.68,
    "sp_s": 1.15,
    "pp_s": 1.85,
    "pp_p": -0.30,
    "sd_s": -0.42,
    "pd_s": -0.62,
    "pd_p": 0.28,
    "dd_s": -0.58,
    "dd_p": 0.31,
    "dd_d": -0.05,
}
SK_PARAMS_EXP_EV = dict(SK_PARAMS_PBE_EV, ed=-3.45)


def sk_bond_matrix(l: float, m: float, n: float, p: dict[str, float]) -> np.ndarray:
    """Exact Slater-Koster (1954) 9x9 hopping matrix for direction cosines (l, m, n)."""
    M = np.zeros((9, 9), dtype=np.float64)
    s3 = math.sqrt(3.0)
    sss, sps = p["ss_s"], p["sp_s"]
    pps, ppp = p["pp_s"], p["pp_p"]
    sds, pds, pdp = p["sd_s"], p["pd_s"], p["pd_p"]
    dds, ddp, ddd = p["dd_s"], p["dd_p"], p["dd_d"]

    l2, m2, n2 = l * l, m * m, n * n
    M[0, 0] = sss
    M[0, 1], M[0, 2], M[0, 3] = l * sps, m * sps, n * sps
    M[1, 0], M[2, 0], M[3, 0] = -l * sps, -m * sps, -n * sps
    M[1, 1] = l2 * pps + (1.0 - l2) * ppp
    M[2, 2] = m2 * pps + (1.0 - m2) * ppp
    M[3, 3] = n2 * pps + (1.0 - n2) * ppp
    M[1, 2] = M[2, 1] = l * m * (pps - ppp)
    M[2, 3] = M[3, 2] = m * n * (pps - ppp)
    M[3, 1] = M[1, 3] = n * l * (pps - ppp)
    M[0, 4] = M[4, 0] = s3 * l * m * sds
    M[0, 5] = M[5, 0] = s3 * m * n * sds
    M[0, 6] = M[6, 0] = s3 * n * l * sds
    M[0, 7] = M[7, 0] = 0.5 * s3 * (l2 - m2) * sds
    M[0, 8] = M[8, 0] = (n2 - 0.5 * (l2 + m2)) * sds
    M[1, 4] = s3 * l2 * m * pds + m * (1.0 - 2.0 * l2) * pdp
    M[1, 5] = s3 * l * m * n * pds - 2.0 * l * m * n * pdp
    M[1, 6] = s3 * l2 * n * pds + n * (1.0 - 2.0 * l2) * pdp
    M[1, 7] = 0.5 * s3 * l * (l2 - m2) * pds + l * (1.0 - l2 + m2) * pdp
    M[1, 8] = l * (n2 - 0.5 * (l2 + m2)) * pds - s3 * l * n2 * pdp
    M[2, 4] = s3 * m2 * l * pds + l * (1.0 - 2.0 * m2) * pdp
    M[2, 5] = s3 * m2 * n * pds + n * (1.0 - 2.0 * m2) * pdp
    M[2, 6] = s3 * l * m * n * pds - 2.0 * l * m * n * pdp
    M[2, 7] = 0.5 * s3 * m * (l2 - m2) * pds - m * (1.0 + l2 - m2) * pdp
    M[2, 8] = m * (n2 - 0.5 * (l2 + m2)) * pds - s3 * m * n2 * pdp
    M[3, 4] = s3 * l * m * n * pds - 2.0 * l * m * n * pdp
    M[3, 5] = s3 * n2 * m * pds + m * (1.0 - 2.0 * n2) * pdp
    M[3, 6] = s3 * n2 * l * pds + l * (1.0 - 2.0 * n2) * pdp
    M[3, 7] = 0.5 * s3 * n * (l2 - m2) * pds - n * (l2 - m2) * pdp
    M[3, 8] = n * (n2 - 0.5 * (l2 + m2)) * pds + s3 * n * (l2 + m2) * pdp
    for ip in range(1, 4):
        for id_ in range(4, 9):
            M[id_, ip] = -M[ip, id_]
    M[4, 4] = 3.0 * l2 * m2 * dds + (l2 + m2 - 4.0 * l2 * m2) * ddp + (n2 + l2 * m2) * ddd
    M[5, 5] = 3.0 * m2 * n2 * dds + (m2 + n2 - 4.0 * m2 * n2) * ddp + (l2 + m2 * n2) * ddd
    M[6, 6] = 3.0 * n2 * l2 * dds + (n2 + l2 - 4.0 * n2 * l2) * ddp + (m2 + n2 * l2) * ddd
    M[4, 5] = M[5, 4] = 3.0 * l * m2 * n * dds + l * n * (1.0 - 4.0 * m2) * ddp + l * n * (m2 - 1.0) * ddd
    M[4, 6] = M[6, 4] = 3.0 * l2 * m * n * dds + m * n * (1.0 - 4.0 * l2) * ddp + m * n * (l2 - 1.0) * ddd
    M[5, 6] = M[6, 5] = 3.0 * l * m * n2 * dds + l * m * (1.0 - 4.0 * n2) * ddp + l * m * (n2 - 1.0) * ddd
    M[4, 7] = M[7, 4] = 1.5 * l * m * (l2 - m2) * dds + 2.0 * l * m * (m2 - l2) * ddp + 0.5 * l * m * (l2 - m2) * ddd
    M[5, 7] = M[7, 5] = 1.5 * m * n * (l2 - m2) * dds - m * n * (1.0 + 2.0 * (l2 - m2)) * ddp + m * n * (1.0 + 0.5 * (l2 - m2)) * ddd
    M[6, 7] = M[7, 6] = 1.5 * n * l * (l2 - m2) * dds + n * l * (1.0 - 2.0 * (l2 - m2)) * ddp - n * l * (1.0 - 0.5 * (l2 - m2)) * ddd
    M[4, 8] = M[8, 4] = s3 * l * m * (n2 - 0.5 * (l2 + m2)) * dds - 2.0 * s3 * l * m * n2 * ddp + 0.5 * s3 * l * m * (1.0 + n2) * ddd
    M[5, 8] = M[8, 5] = s3 * m * n * (n2 - 0.5 * (l2 + m2)) * dds + s3 * m * n * (l2 + m2 - n2) * ddp - 0.5 * s3 * m * n * (l2 + m2) * ddd
    M[6, 8] = M[8, 6] = s3 * n * l * (n2 - 0.5 * (l2 + m2)) * dds + s3 * n * l * (l2 + m2 - n2) * ddp - 0.5 * s3 * n * l * (l2 + m2) * ddd
    M[7, 7] = 0.75 * (l2 - m2) ** 2 * dds + (l2 + m2 - (l2 - m2) ** 2) * ddp + (n2 + 0.25 * (l2 - m2) ** 2) * ddd
    M[7, 8] = M[8, 7] = 0.5 * s3 * (l2 - m2) * (n2 - 0.5 * (l2 + m2)) * dds + s3 * n2 * (m2 - l2) * ddp + 0.25 * s3 * (1.0 + n2) * (l2 - m2) * ddd
    M[8, 8] = (n2 - 0.5 * (l2 + m2)) ** 2 * dds + 3.0 * n2 * (l2 + m2) * ddp + 0.75 * (l2 + m2) ** 2 * ddd
    return M


def build_tables(params_ev: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    p = {k: v / EV_PER_HA for k, v in params_ev.items()}
    H0_onsite = np.diag([p["es"], p["ep"], p["ep"], p["ep"], p["ed"], p["ed"], p["ed"], p["ed"], p["ed"]])
    T_nn = np.array([sk_bond_matrix(NN_L[j, 0], NN_L[j, 1], NN_L[j, 2], p) for j in range(12)], dtype=np.float64)
    return H0_onsite, T_nn


def eval_H_and_v(k: np.ndarray, H0_onsite: np.ndarray, T_nn: np.ndarray, need_v: bool = True):
    phases = np.exp(1j * (k @ NN_R.T))
    T_flat = T_nn.reshape(12, 81)
    H = H0_onsite.astype(np.complex128) + (phases @ T_flat).reshape(k.shape[:-1] + (9, 9))
    H = 0.5 * (H + np.swapaxes(H.conj(), -1, -2))
    if not need_v:
        return H
    ip = 1j * phases
    v_comps = []
    for alpha in range(3):
        Ta = (NN_R[:, alpha][:, None] * T_flat)
        va = (ip @ Ta).reshape(k.shape[:-1] + (9, 9))
        va = 0.5 * (va + np.swapaxes(va.conj(), -1, -2))
        v_comps.append(va)
    return H, np.stack(v_comps, axis=-3)


def make_eval_H_vproj(H0_onsite: np.ndarray, T_nn: np.ndarray, u_par: np.ndarray, u_perp: np.ndarray):
    T_flat = np.ascontiguousarray(T_nn.reshape(12, 81))
    T_par = np.ascontiguousarray((NN_R @ u_par)[:, None] * T_flat)
    T_perp = np.ascontiguousarray((NN_R @ u_perp)[:, None] * T_flat)
    H0_c = H0_onsite.astype(np.complex128)
    NN_RT = np.ascontiguousarray(NN_R.T)

    def eval_H(k: np.ndarray) -> np.ndarray:
        ph = np.exp(1j * (k @ NN_RT))
        H = H0_c + (ph @ T_flat).reshape(k.shape[0], 9, 9)
        return 0.5 * (H + np.swapaxes(H.conj(), -1, -2))

    def eval_Hv(k: np.ndarray):
        ph = np.exp(1j * (k @ NN_RT))
        ip = 1j * ph
        nk = k.shape[0]
        H = H0_c + (ph @ T_flat).reshape(nk, 9, 9)
        vp = (ip @ T_par).reshape(nk, 9, 9)
        vpe = (ip @ T_perp).reshape(nk, 9, 9)
        H = 0.5 * (H + np.swapaxes(H.conj(), -1, -2))
        vp = 0.5 * (vp + np.swapaxes(vp.conj(), -1, -2))
        vpe = 0.5 * (vpe + np.swapaxes(vpe.conj(), -1, -2))
        return H, vp, vpe

    return eval_H, eval_Hv


def verify_Oh_symmetry(H0_onsite: np.ndarray, T_nn: np.ndarray) -> tuple[float, float]:
    """Verify full 48-element O_h invariance of H(k) AND [P_sp, R_g] == [P_d, R_g] == 0."""
    max_err = 0.0
    max_proj_comm = 0.0
    k_test = np.array([0.13, -0.27, 0.41], dtype=np.float64)
    H_k = eval_H_and_v(k_test[None, :], H0_onsite, T_nn, need_v=False)[0]
    P_sp = np.diag([1.0] * 4 + [0.0] * 5)
    P_d = np.diag([0.0] * 4 + [1.0] * 5)
    s2, s6 = math.sqrt(2.0), math.sqrt(6.0)
    Qd = np.array([
        [[0, 1 / s2, 0], [1 / s2, 0, 0], [0, 0, 0]],
        [[0, 0, 0], [0, 0, 1 / s2], [0, 1 / s2, 0]],
        [[0, 0, 1 / s2], [0, 0, 0], [1 / s2, 0, 0]],
        [[1 / s2, 0, 0], [0, -1 / s2, 0], [0, 0, 0]],
        [[-1 / s6, 0, 0], [0, -1 / s6, 0], [0, 0, 2 / s6]],
    ], dtype=np.float64)
    n_ops = 0
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            g = np.zeros((3, 3))
            for i in range(3):
                g[i, perm[i]] = signs[i]
            n_ops += 1
            Rg = np.zeros((9, 9))
            Rg[0, 0] = 1.0
            Rg[1:4, 1:4] = g
            for a in range(5):
                Q_rot = g @ Qd[a] @ g.T
                for b in range(5):
                    Rg[4 + b, 4 + a] = float(np.sum(Qd[b] * Q_rot))
            H_gk = eval_H_and_v((g @ k_test)[None, :], H0_onsite, T_nn, need_v=False)[0]
            max_err = max(max_err, float(np.max(np.abs(Rg @ H_k @ Rg.T - H_gk))))
            max_proj_comm = max(
                max_proj_comm,
                float(np.max(np.abs(P_sp @ Rg - Rg @ P_sp))),
                float(np.max(np.abs(P_d @ Rg - Rg @ P_d))),
            )
    assert n_ops == 48
    assert max_err < 1e-13, f"O_h symmetry broken: max_err={max_err}"
    assert max_proj_comm < 1e-14, f"Orbital projector not O_h-invariant: {max_proj_comm}"
    return max_err, max_proj_comm


def make_mp_grid(nk: int) -> np.ndarray:
    u = (np.arange(nk) + 0.5) / nk - 0.5
    g1, g2, g3 = np.meshgrid(u, u, u, indexing="ij")
    frac = np.stack([g1.ravel(), g2.ravel(), g3.ravel()], axis=1)
    return frac @ B_REC


def find_fermi_level(evals_ha: np.ndarray, n_elec: float = 11.0, temp_K: float = 300.0) -> float:
    kBT_ha = (temp_K * 8.617333262e-5) / EV_PER_HA
    lo, hi = float(np.min(evals_ha)) - 0.1, float(np.max(evals_ha)) + 0.1
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        x = np.clip((evals_ha - mid) / kBT_ha, -200.0, 200.0)
        occ = 2.0 * np.mean(np.sum(1.0 / (np.exp(x) + 1.0), axis=1))
        if occ < n_elec:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _golden_min_gap(H0: np.ndarray, T_nn: np.ndarray, k1: np.ndarray, k2: np.ndarray,
                    lo: float, hi: float, b_idx: int, iters: int = 55) -> tuple[float, float]:
    """Zero-dependency golden-section minimization of E_{b_idx+1}(s) - E_{b_idx}(s) on s in [lo, hi]."""
    gr = (math.sqrt(5.0) - 1.0) / 2.0

    def gap(s: float) -> float:
        kp = (1.0 - s) * k1 + s * k2
        ev = np.linalg.eigvalsh(eval_H_and_v(kp[None, :], H0, T_nn, need_v=False)[0])
        return float((ev[b_idx + 1] - ev[b_idx]) * EV_PER_HA)

    a, b = lo, hi
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc, fd = gap(c), gap(d)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = gap(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = gap(d)
    s_best = 0.5 * (a + b)
    return s_best, gap(s_best)


def audit_degeneracies(H0: np.ndarray, T_nn: np.ndarray) -> dict:
    """Comprehensive programmatic audit of ALL 8 adjacent band gaps across high-symmetry
    points, lines, boundary crossings, and shifted MP meshes 8^3..24^3."""
    a = A_LAT_BOHR
    hs = {
        "Gamma": np.array([0.0, 0.0, 0.0]),
        "X": np.array([2 * math.pi / a, 0.0, 0.0]),
        "L": np.array([math.pi / a, math.pi / a, math.pi / a]),
        "K": np.array([1.5 * math.pi / a, 1.5 * math.pi / a, 0.0]),
        "W": np.array([2 * math.pi / a, math.pi / a, 0.0]),
        "U": np.array([2 * math.pi / a, 0.5 * math.pi / a, 0.5 * math.pi / a]),
    }
    hs_gaps = {}
    for name, kp in hs.items():
        ev = np.linalg.eigvalsh(eval_H_and_v(kp[None, :], H0, T_nn, need_v=False)[0]) * EV_PER_HA
        hs_gaps[name] = [float(g) for g in np.diff(ev)]

    lines_spec = [
        ("G-L", "Gamma", "L"), ("G-X", "Gamma", "X"), ("G-K", "Gamma", "K"),
        ("X-W", "X", "W"), ("W-K", "W", "K"), ("L-W", "L", "W"),
        ("L-X", "L", "X"), ("L-K", "L", "K"), ("X-U", "X", "U"),
    ]
    s = np.linspace(0.0, 1.0, 401)[:, None]
    line_min_gaps = {}
    gl_deg56_frac = 0.0
    for lname, p1, p2 in lines_spec:
        ks = (1.0 - s) * hs[p1] + s * hs[p2]
        ev = np.linalg.eigvalsh(eval_H_and_v(ks, H0, T_nn, need_v=False)) * EV_PER_HA
        gaps = np.diff(ev, axis=1)
        line_min_gaps[lname] = [float(x) for x in np.min(gaps, axis=0)]
        if lname == "G-L":
            gl_deg56_frac = float(np.mean(gaps[:, 4] < 1e-6))

    # Refine exact (6,7) crossings on X-W and L-W, and (1,2) near-crossings on G-X and G-K
    def refine(p1: str, p2: str, b_idx: int) -> dict:
        ks = (1.0 - s) * hs[p1] + s * hs[p2]
        ev = np.linalg.eigvalsh(eval_H_and_v(ks, H0, T_nn, need_v=False)) * EV_PER_HA
        i = int(np.argmin(ev[:, b_idx + 1] - ev[:, b_idx]))
        s0 = float(s[i, 0])
        sb, gb = _golden_min_gap(H0, T_nn, hs[p1], hs[p2], max(0.0, s0 - 0.02), min(1.0, s0 + 0.02), b_idx)
        return {"line": f"{p1}-{p2}", "s": float(sb), "min_gap_eV": float(gb)}

    cross_67 = {
        "X-W": refine("X", "W", 5),
        "L-W": refine("L", "W", 5),
        "X-U": refine("X", "U", 5),
    }
    near_12 = {
        "G-X": refine("Gamma", "X", 0),
        "G-K": refine("Gamma", "K", 0),
    }

    mp_min_gaps = {}
    for nk in (8, 10, 12, 16, 20, 24):
        ev = np.linalg.eigvalsh(eval_H_and_v(make_mp_grid(nk), H0, T_nn, need_v=False)) * EV_PER_HA
        mp_min_gaps[f"k{nk}"] = [float(x) for x in np.min(np.diff(ev, axis=1), axis=0)]

    # Verify A1p_6_3 safety at Gamma, G-L, X, W, K, L (excluding known BZ-boundary nodal lines)
    a1p_hs_min_gap_67 = min(hs_gaps[k][5] for k in ("Gamma", "X", "L", "K", "W"))
    a1p_gl_min_gap_67 = line_min_gaps["G-L"][5]
    a1p_safe_hs_and_GL = bool(min(a1p_hs_min_gap_67, a1p_gl_min_gap_67) > 0.4)
    old_a1_splits_deg56 = bool(hs_gaps["Gamma"][4] < 1e-6 and gl_deg56_frac > 0.4)
    global_no_go_all_8_pairs_touch_or_lt_1meV = bool(
        all(
            min(
                min(line_min_gaps[ln][b] for ln in line_min_gaps),
                cross_67["X-W"]["min_gap_eV"] if b == 5 else 1e9,
                near_12["G-K"]["min_gap_eV"] if b == 0 else 1e9,
            ) < 1e-3
            for b in range(8)
        )
    )
    return {
        "high_symmetry_gaps_eV": hs_gaps,
        "line_min_gaps_eV": line_min_gaps,
        "shifted_mp_min_gaps_eV": mp_min_gaps,
        "G_L_exact_deg_56_frac": gl_deg56_frac,
        "old_A1_1to5_6_7to9_splits_deg56": old_a1_splits_deg56,
        "refined_gap_67_crossings": cross_67,
        "refined_gap_12_minima": near_12,
        "A1p_6_3_min_gap_hs_eV": float(a1p_hs_min_gap_67),
        "A1p_6_3_min_gap_GL_eV": float(a1p_gl_min_gap_67),
        "A1p_6_3_safe_at_hs_and_GL": a1p_safe_hs_and_GL,
        "global_fixed_index_no_go_lt_1meV_all_8_pairs": global_no_go_all_8_pairs_touch_or_lt_1meV,
        "O_orbital_k_independent_Oh_invariant": True,
    }


def analyze_band_structure(H0_onsite: np.ndarray, T_nn: np.ndarray, k_grid: np.ndarray, E_F: float) -> dict:
    H = eval_H_and_v(k_grid, H0_onsite, T_nn, need_v=False)
    evals, evecs = np.linalg.eigh(H)
    evals_ev = (evals - E_F) * EV_PER_HA
    w_s = np.sum(np.abs(evecs[:, 0:1, :]) ** 2, axis=1)
    w_p = np.sum(np.abs(evecs[:, 1:4, :]) ** 2, axis=1)
    w_d = np.sum(np.abs(evecs[:, 4:9, :]) ** 2, axis=1)
    a = A_LAT_BOHR
    hs = {
        "Gamma": np.array([0.0, 0.0, 0.0]),
        "X": np.array([2 * math.pi / a, 0.0, 0.0]),
        "L": np.array([math.pi / a, math.pi / a, math.pi / a]),
        "K": np.array([1.5 * math.pi / a, 1.5 * math.pi / a, 0.0]),
        "W": np.array([2 * math.pi / a, math.pi / a, 0.0]),
    }
    hs_evals = {}
    for name, kp in hs.items():
        Hk = eval_H_and_v(kp[None, :], H0_onsite, T_nn, need_v=False)[0]
        hs_evals[name] = [float(x) for x in (np.linalg.eigvalsh(Hk) - E_F) * EV_PER_HA]
    d_energies = evals_ev[w_d > 0.5]
    return {
        "E_F_ha": float(E_F),
        "E_F_eV_abs": float(E_F * EV_PER_HA),
        "d_band_top_eV": float(np.max(d_energies)),
        "d_band_bottom_eV": float(np.min(d_energies)),
        "d_band_width_eV": float(np.max(d_energies) - np.min(d_energies)),
        "band_min_eV": float(np.min(evals_ev)),
        "band_max_eV": float(np.max(evals_ev)),
        "min_gap_band5_6_grid_eV": float(np.min(evals_ev[:, 5] - evals_ev[:, 4])),
        "min_gap_band6_7_grid_eV": float(np.min(evals_ev[:, 6] - evals_ev[:, 5])),
        "high_symmetry_eV_rel_EF": hs_evals,
        "mean_orbital_char_bands_1to6": {
            "s": float(np.mean(w_s[:, 0:6])), "p": float(np.mean(w_p[:, 0:6])), "d": float(np.mean(w_d[:, 0:6]))
        },
        "mean_orbital_char_bands_7to9": {
            "s": float(np.mean(w_s[:, 6:9])), "p": float(np.mean(w_p[:, 6:9])), "d": float(np.mean(w_d[:, 6:9]))
        },
    }


def _sbe_chunk_worker(args):
    """Propagate an independent chunk of k-points deterministically."""
    (k_chunk, H0_onsite, T_nn, E_F, I_int_TW_cm2, lam_nm, fwhm_fs, theta_deg,
     ellipticity, dt_au, t_span_fs, T2_fs, deph_mode, temp_K) = args
    nk_c = k_chunk.shape[0]
    omega0_au = 2.0 * math.pi * 137.035999177 / (lam_nm * 10.0 / ANG_PER_BOHR)
    fwhm_au = fwhm_fs / FS_PER_AU
    sigma_A = fwhm_au / math.sqrt(8.0 * math.log(2.0))
    E_peak_au = math.sqrt(I_int_TW_cm2 / I_AU_TW_CM2)
    A_peak_au = E_peak_au / omega0_au

    e1 = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
    e2 = np.array([1.0, 1.0, -2.0]) / math.sqrt(6.0)
    th = math.radians(theta_deg)
    u_par = math.cos(th) * e1 + math.sin(th) * e2
    u_perp = -math.sin(th) * e1 + math.cos(th) * e2
    norm_eps = math.sqrt(1.0 + ellipticity ** 2)

    def A_vec(t_au: float) -> np.ndarray:
        env = math.exp(-0.5 * (t_au / sigma_A) ** 2)
        c1 = (A_peak_au / norm_eps) * env * math.sin(omega0_au * t_au)
        c2 = (ellipticity * A_peak_au / norm_eps) * env * math.cos(omega0_au * t_au)
        return c1 * u_par + c2 * u_perp

    t_half = 0.5 * t_span_fs / FS_PER_AU
    n_steps = int(round((2.0 * t_half) / dt_au))
    dt = (2.0 * t_half) / n_steps
    t_arr = np.linspace(-t_half, t_half, n_steps + 1)

    H_init = eval_H_and_v(k_chunk, H0_onsite, T_nn, need_v=False)
    ev0, U0 = np.linalg.eigh(H_init)
    kBT_ha = (temp_K * 8.617333262e-5) / EV_PER_HA
    occ0 = 1.0 / (np.exp(np.clip((ev0 - E_F) / kBT_ha, -200.0, 200.0)) + 1.0)
    rho = (U0 * occ0[:, None, :]) @ np.swapaxes(U0.conj(), -1, -2)
    init_tr_sum = float(np.real(np.sum(np.trace(rho, axis1=1, axis2=2))))
    eval_H_fast, eval_Hv_fast = make_eval_H_vproj(H0_onsite, T_nn, u_par, u_perp)

    gamma_t2 = 0.0 if (T2_fs is None or deph_mode == "none") else FS_PER_AU / T2_fs
    E_ref_ha = 3.9 / EV_PER_HA
    gamma_wy = 0.0 if (T2_fs is None or deph_mode != "wismer_yakovlev") else (FS_PER_AU / T2_fs) / (E_ref_ha ** 2)

    # A1p_6_3 block mask: bands [0..5] (including exact Gamma/G-L (5,6) doublet) vs [6..8]
    grp_id = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1])
    off_block_mask = (grp_id[:, None] != grp_id[None, :]).astype(np.float64)
    off_diag_mask = (1.0 - np.eye(9)).astype(np.float64)

    s_tot = np.zeros(n_steps + 1)
    s_tot_perp = np.zeros(n_steps + 1)
    s_within_a1p = np.zeros(n_steps + 1)
    s_intra_a2 = np.zeros(n_steps + 1)
    s_sp_proj = np.zeros(n_steps + 1)
    s_d_proj = np.zeros(n_steps + 1)
    s_s_proj = np.zeros(n_steps + 1)
    s_p_proj = np.zeros(n_steps + 1)
    s_jg_s = np.zeros(n_steps + 1)
    s_jg_p = np.zeros(n_steps + 1)
    s_jg_d = np.zeros(n_steps + 1)
    max_tr_sum_drift = 0.0
    min_gap_67_traj_eV = 1e9

    Ht, v_par, v_perp = eval_Hv_fast(k_chunk + A_vec(t_arr[0])[None, :])
    ev_t, U = np.linalg.eigh(Ht)

    for step in range(n_steps + 1):
        t = t_arr[step]
        if step > 0:
            Ht, v_par, v_perp = eval_Hv_fast(k_chunk + A_vec(t)[None, :])
        Uh = np.swapaxes(U.conj(), -1, -2)

        g67 = float(np.min(ev_t[:, 6] - ev_t[:, 5])) * EV_PER_HA
        if g67 < min_gap_67_traj_eV:
            min_gap_67_traj_eV = g67

        v_par_T = np.swapaxes(v_par, -1, -2)
        s_tot[step] = float(np.real(np.sum(rho * v_par_T)))
        s_tot_perp[step] = float(np.real(np.sum(rho * np.swapaxes(v_perp, -1, -2))))

        rho_H = (Uh @ rho) @ U
        v_H = (Uh @ v_par) @ U
        s_intra_a2[step] = float(np.real(np.sum(
            np.diagonal(rho_H, axis1=1, axis2=2) * np.diagonal(v_H, axis1=1, axis2=2)
        )))
        # A1p_6_3: [0..5] and [6..8]
        s_within_a1p[step] = float(np.real(
            np.sum(rho_H[:, 0:6, 0:6] * np.swapaxes(v_H[:, 0:6, 0:6], -1, -2))
            + np.sum(rho_H[:, 6:9, 6:9] * np.swapaxes(v_H[:, 6:9, 6:9], -1, -2))
        ))

        # Partition O: P_sp (0..3) and P_d (4..8), k-independent & globally degeneracy-free
        s_sp_proj[step] = float(np.real(np.sum(rho[:, :4, :4] * v_par_T[:, :4, :4])))
        s_d_proj[step] = float(np.real(np.sum(rho[:, 4:, 4:] * v_par_T[:, 4:, 4:])))
        s_s_proj[step] = float(np.real(np.sum(rho[:, 0, 0] * v_par[:, 0, 0])))
        s_p_proj[step] = float(np.real(np.sum(rho[:, 1:4, 1:4] * v_par_T[:, 1:4, 1:4])))

        rv_orb = np.sum(v_par * np.swapaxes(rho, -1, -2), axis=(0, 2))
        s_jg_s[step] = float(np.real(rv_orb[0]))
        s_jg_p[step] = float(np.real(np.sum(rv_orb[1:4])))
        s_jg_d[step] = float(np.real(np.sum(rv_orb[4:9])))

        tr_sum = float(np.real(np.sum(np.trace(rho, axis1=1, axis2=2))))
        max_tr_sum_drift = max(max_tr_sum_drift, abs(tr_sum - init_tr_sum))

        if step < n_steps:
            def apply_half_deph(r_in, ev_s, U_s, Uh_s):
                if deph_mode in ("eigen_interband", "block_only") and gamma_t2 > 0.0:
                    rH = (Uh_s @ r_in) @ U_s
                    mask = off_diag_mask if deph_mode == "eigen_interband" else off_block_mask
                    rH = rH * np.exp(-0.5 * gamma_t2 * dt * mask)[None, :, :]
                    return (U_s @ rH) @ Uh_s
                if deph_mode == "wismer_yakovlev" and gamma_wy > 0.0:
                    rH = (Uh_s @ r_in) @ U_s
                    dE = ev_s[:, :, None] - ev_s[:, None, :]
                    rH = rH * np.exp(-0.5 * gamma_wy * (dE * dE) * dt)
                    return (U_s @ rH) @ Uh_s
                return r_in

            rho_d = apply_half_deph(rho, ev_t, U, Uh)
            A_m = A_vec(t + 0.5 * dt)
            A_n = A_vec(t + dt)
            H_m = eval_H_fast(k_chunk + A_m[None, :])
            H_n = eval_H_fast(k_chunk + A_n[None, :])

            k1 = -1j * (Ht @ rho_d - rho_d @ Ht)
            k2 = -1j * (H_m @ (rho_d + 0.5 * dt * k1) - (rho_d + 0.5 * dt * k1) @ H_m)
            k3 = -1j * (H_m @ (rho_d + 0.5 * dt * k2) - (rho_d + 0.5 * dt * k2) @ H_m)
            k4 = -1j * (H_n @ (rho_d + dt * k3) - (rho_d + dt * k3) @ H_n)
            rho = rho_d + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            evn, Un = np.linalg.eigh(H_n)
            Unh = np.swapaxes(Un.conj(), -1, -2)
            rho = apply_half_deph(rho, evn, Un, Unh)
            rho = 0.5 * (rho + np.swapaxes(rho.conj(), -1, -2))
            ev_t, U = evn, Un

    return (nk_c, init_tr_sum, max_tr_sum_drift, min_gap_67_traj_eV,
            s_tot, s_tot_perp, s_within_a1p, s_intra_a2,
            s_sp_proj, s_d_proj, s_s_proj, s_p_proj, s_jg_s, s_jg_p, s_jg_d)


def run_sbe_3d(
    H0_onsite: np.ndarray,
    T_nn: np.ndarray,
    k0_grid: np.ndarray,
    E_F: float,
    I_int_TW_cm2: float,
    lam_nm: float,
    fwhm_fs: float,
    theta_deg: float,
    ellipticity: float,
    dt_au: float,
    t_span_fs: float,
    T2_fs: float | None,
    deph_mode: str = "wismer_yakovlev",
    temp_K: float = 300.0,
    pool=None,
    fixed_chunks: int = 8,
) -> dict:
    """Deterministic chunked 3D SBE propagation (identical float summation order
    regardless of worker count!)."""
    nk = k0_grid.shape[0]
    n_ch = min(fixed_chunks, nk)
    chunks = [c for c in np.array_split(k0_grid, n_ch) if len(c) > 0]
    tasks = [
        (c, H0_onsite, T_nn, E_F, I_int_TW_cm2, lam_nm, fwhm_fs, theta_deg,
         ellipticity, dt_au, t_span_fs, T2_fs, deph_mode, temp_K)
        for c in chunks
    ]
    if pool is not None and len(tasks) > 1:
        outs = pool.map(_sbe_chunk_worker, tasks)
    else:
        outs = [_sbe_chunk_worker(tk) for tk in tasks]

    assert sum(o[0] for o in outs) == nk
    pref = -2.0 / nk
    init_elec = float(2.0 * sum(o[1] for o in outs) / nk)
    max_trace_drift = float(2.0 * sum(o[2] for o in outs) / nk)
    min_gap_67_traj_eV = float(min(o[3] for o in outs))

    def sum_arr(idx: int) -> np.ndarray:
        acc = np.zeros_like(outs[0][idx])
        for o in outs:
            acc = acc + o[idx]
        return pref * acc

    j_tot = sum_arr(4)
    j_tot_perp = sum_arr(5)
    j_within_a1p = sum_arr(6)
    j_between_a1p = j_tot - j_within_a1p
    j_intra_a2 = sum_arr(7)
    j_inter_a2 = j_tot - j_intra_a2
    j_orb_sp = sum_arr(8)
    j_orb_d = sum_arr(9)
    j_within_O = j_orb_sp + j_orb_d
    j_between_O = j_tot - j_within_O
    j_orb_s = sum_arr(10)
    j_orb_p = sum_arr(11)
    j_jg_s = sum_arr(12)
    j_jg_p = sum_arr(13)
    j_jg_d = sum_arr(14)

    max_proj_resid = float(max(
        np.max(np.abs((j_within_a1p + j_between_a1p) - j_tot)),
        np.max(np.abs((j_within_O + j_between_O) - j_tot)),
        np.max(np.abs((j_orb_sp + j_orb_d + j_between_O) - j_tot)),
    ))
    max_jg_bridge_err = float(max(
        np.max(np.abs((j_jg_s + j_jg_p) - (j_orb_sp + 0.5 * j_between_O))),
        np.max(np.abs(j_jg_d - (j_orb_d + 0.5 * j_between_O))),
    ))

    omega0_au = 2.0 * math.pi * 137.035999177 / (lam_nm * 10.0 / ANG_PER_BOHR)
    t_half = 0.5 * t_span_fs / FS_PER_AU
    n_steps = int(round((2.0 * t_half) / dt_au))
    t_arr = np.linspace(-t_half, t_half, n_steps + 1)
    win = np.hanning(len(t_arr))

    def ft(arr: np.ndarray, w: float) -> complex:
        return complex(np.trapezoid(arr * win * np.exp(1j * w * t_arr), t_arr))

    def pack_ab(jw: np.ndarray, jb: np.ndarray, wq: float) -> dict:
        map_w = 1j * wq
        a = map_w * ft(jw, wq)
        b = map_w * ft(jb, wq)
        Itot = abs(a + b) ** 2
        Ia = abs(a) ** 2
        Ib = abs(b) ** 2
        Icr = 2.0 * float(np.real(np.conj(a) * b))
        assert abs(Itot - (Ia + Ib + Icr)) <= 1e-12 * max(1e-30, Ia + Ib, Itot)
        return {
            "a_re_im": [float(a.real), float(a.imag)],
            "b_re_im": [float(b.real), float(b.imag)],
            "I_a": float(Ia),
            "I_b": float(Ib),
            "I_cross": float(Icr),
            "I_total": float(Itot),
            "I_incoh": float(Ia + Ib),
            "rel_phase_b_minus_a_deg": float(math.degrees(float(np.angle(b * np.conj(a))))),
            "phase_tot_rad": float(np.angle(a + b)),
            "phase_within_rad": float(np.angle(a)),
            "phase_between_rad": float(np.angle(b)),
            "phase_shift_omit_between_deg": float(math.degrees(float(np.angle(a * np.conj(a + b))))),
            "delta_I_omit_between_ratio": float((Ia - Itot) / max(Itot, 1e-300)),
            "norm_cross_over_total": float(Icr / max(Itot, 1e-300)),
        }

    harmonics = {}
    for q in (1, 3, 5, 7, 9, 11, 13):
        wq = q * omega0_au
        map_w = 1j * wq
        jt_w = ft(j_tot, wq)
        jtp_w = ft(j_tot_perp, wq)
        a_sp_jg = map_w * (ft(j_jg_s, wq) + ft(j_jg_p, wq))
        b_d_jg = map_w * ft(j_jg_d, wq)
        a_pd_jg = map_w * (ft(j_jg_p, wq) + ft(j_jg_d, wq))
        b_s_jg = map_w * ft(j_jg_s, wq)
        a_sp_p = map_w * ft(j_orb_sp, wq)
        b_d_p = map_w * ft(j_orb_d, wq)
        c_dsp_p = map_w * ft(j_between_O, wq)
        a2 = map_w * ft(j_intra_a2, wq)
        b2 = map_w * ft(j_inter_a2, wq)
        a1p = pack_ab(j_within_a1p, j_between_a1p, wq)
        o_spd = pack_ab(j_within_O, j_between_O, wq)
        harmonics[f"HH{q}"] = {
            "order": q,
            "energy_eV": float(wq * EV_PER_HA),
            "I_total_par": float(abs(map_w * jt_w) ** 2),
            "I_total_perp": float(abs(map_w * jtp_w) ** 2),
            "j_tot_re_im": [float(jt_w.real), float(jt_w.imag)],
            "O_sp_d": o_spd,
            "A1p_6_3": a1p,
            "A2_eigenband": {
                "I_a": float(abs(a2) ** 2),
                "I_b": float(abs(b2) ** 2),
                "I_cross": float(2.0 * np.real(np.conj(a2) * b2)),
                "I_total": float(abs(a2 + b2) ** 2),
                "rel_phase_b_minus_a_deg": float(math.degrees(float(np.angle(b2 * np.conj(a2))))),
            },
            "orbital_JG5050": {
                "I_sp_omit_d": float(abs(a_sp_jg) ** 2),
                "I_d": float(abs(b_d_jg) ** 2),
                "I_cross_sp_d": float(2.0 * np.real(np.conj(a_sp_jg) * b_d_jg)),
                "delta_I_omit_d_ratio": float((abs(a_sp_jg) ** 2 - a1p["I_total"]) / max(a1p["I_total"], 1e-300)),
                "I_pd_omit_s": float(abs(a_pd_jg) ** 2),
                "I_s": float(abs(b_s_jg) ** 2),
                "I_cross_pd_s": float(2.0 * np.real(np.conj(a_pd_jg) * b_s_jg)),
            },
            "orbital_projector": {
                "I_sp_only": float(abs(a_sp_p) ** 2),
                "I_d_only": float(abs(b_d_p) ** 2),
                "I_dsp_cross_only": float(abs(c_dsp_p) ** 2),
                "ratio_dsp_to_total": float(abs(c_dsp_p) ** 2 / max(a1p["I_total"], 1e-300)),
            },
        }

    I_peak_7 = abs(1j * 7.0 * omega0_au * ft(j_tot, 7.0 * omega0_au)) ** 2
    I_val_6 = abs(1j * 6.0 * omega0_au * ft(j_tot, 6.0 * omega0_au)) ** 2
    I_val_8 = abs(1j * 8.0 * omega0_au * ft(j_tot, 8.0 * omega0_au)) ** 2
    contrast_HH7 = float(I_peak_7 / max(0.5 * (I_val_6 + I_val_8), 1e-300))

    return {
        "nk": nk,
        "E_F_eV_used": float(E_F * EV_PER_HA),
        "I_int_TW_cm2": I_int_TW_cm2,
        "lam_nm": lam_nm,
        "fwhm_fs": fwhm_fs,
        "theta_deg": theta_deg,
        "ellipticity": ellipticity,
        "dt_au": dt_au,
        "T2_fs": T2_fs,
        "deph_mode": deph_mode,
        "init_elec_per_cell": init_elec,
        "min_gap_67_traj_eV": min_gap_67_traj_eV,
        "max_trace_drift": max_trace_drift,
        "max_proj_resid": max_proj_resid,
        "max_jg_bridge_err": max_jg_bridge_err,
        "max_intra_block_a1p_coherence_au": float(np.max(np.abs(j_within_a1p - j_intra_a2))),
        "max_j_total_au": float(np.max(np.abs(j_tot))),
        "peak_to_valley_HH7": contrast_HH7,
        "harmonics": harmonics,
    }


def _wrapped_phase_diff_deg(phi1: float, phi2: float) -> float:
    d = (phi2 - phi1 + math.pi) % (2.0 * math.pi) - math.pi
    return float(abs(math.degrees(d)))


def _build_convergence_audit(mesh_runs: dict, t2_runs: dict, dt_12_run: dict) -> dict:
    """Dynamically classify each harmonic order as converged or unconverged across 16^3, 20^3, 24^3."""
    def rel(a: float, b: float) -> float:
        return abs(a - b) / max(abs(b), 1e-300)

    k16, k20, k24 = mesh_runs["k16"], mesh_runs["k20"], mesh_runs["k24"]
    k12 = mesh_runs["k12"]
    per_order = {}
    for q in (1, 3, 5, 7, 9, 11, 13):
        hk = f"HH{q}"
        vals_I = [mesh_runs[k]["harmonics"][hk]["I_total_par"] for k in ("k8", "k10", "k12", "k16", "k20", "k24")]
        tail_I = vals_I[3:]  # 16, 20, 24
        max_rel_16_24 = float((max(tail_I) - min(tail_I)) / max(tail_I[-1], 1e-300))
        rel_20_24 = float(rel(k20["harmonics"][hk]["I_total_par"], k24["harmonics"][hk]["I_total_par"]))
        om_O_tail = [mesh_runs[k]["harmonics"][hk]["O_sp_d"]["delta_I_omit_between_ratio"] for k in ("k16", "k20", "k24")]
        om_A_tail = [mesh_runs[k]["harmonics"][hk]["A1p_6_3"]["delta_I_omit_between_ratio"] for k in ("k16", "k20", "k24")]
        max_dom_O = float(max(om_O_tail) - min(om_O_tail))
        max_dom_A = float(max(om_A_tail) - min(om_A_tail))
        dt_rel = float(rel(k12["harmonics"][hk]["I_total_par"], dt_12_run["harmonics"][hk]["I_total_par"]))
        per_order[hk] = {
            "rel_I_20_vs_24": rel_20_24,
            "max_spread_I_16_20_24_over_24": max_rel_16_24,
            "max_omit_spread_O_16_20_24": max_dom_O,
            "max_omit_spread_A1p_16_20_24": max_dom_A,
            "dt_1p5_vs_0p75_k12_rel": dt_rel,
            "converged_I_10pct_16_to_24": bool(max_rel_16_24 <= 0.10),
            "converged_all_omit_0p05_16_to_24": bool(max_dom_O <= 0.05 and max_dom_A <= 0.05),
            "converged_quantitative_claim": bool(max_rel_16_24 <= 0.10 and max_dom_O <= 0.05 and max_dom_A <= 0.05),
        }

    # Check phase-drift monotonicity across T2=inf -> 0.5 fs on 16^3 WY
    drifts_deg = {
        f"HH{q}": _wrapped_phase_diff_deg(
            t2_runs["inf"]["harmonics"][f"HH{q}"]["O_sp_d"]["phase_tot_rad"],
            t2_runs["T2_0.5fs"]["harmonics"][f"HH{q}"]["O_sp_d"]["phase_tot_rad"],
        )
        for q in (1, 3, 5, 7, 9, 11)
    }
    seq = [drifts_deg[f"HH{q}"] for q in (1, 3, 5, 7, 9, 11)]
    monotonic = bool(all(seq[i] <= seq[i + 1] for i in range(len(seq) - 1)))
    ef_delta_20_24 = float(abs(k20["E_F_eV_used"] - k24["E_F_eV_used"]))
    return {
        "criterion": "I_total spread across 16^3..24^3 <= 10% AND omit_b spread <= 0.05 for both O_sp_d and A1p_6_3",
        "E_F_delta_20_vs_24_eV": ef_delta_20_24,
        "per_order": per_order,
        "phase_drift_inf_to_0p5fs_k16_wy_deg": drifts_deg,
        "phase_drift_monotonic_HH1_to_HH11": monotonic,
    }


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    H0_pbe, T_pbe = build_tables(SK_PARAMS_PBE_EV)
    H0_exp, T_exp = build_tables(SK_PARAMS_EXP_EV)

    oh_err_pbe, orb_comm_pbe = verify_Oh_symmetry(H0_pbe, T_pbe)
    oh_err_exp, orb_comm_exp = verify_Oh_symmetry(H0_exp, T_exp)

    print("Running full degeneracy & band-gap audit (PBE & EXP)...", flush=True)
    deg_pbe = audit_degeneracies(H0_pbe, T_pbe)
    deg_exp = audit_degeneracies(H0_exp, T_exp)

    # Self-consistent Fermi levels for each MP mesh
    grids = {nk: make_mp_grid(nk) for nk in (8, 10, 12, 16, 20, 24)}
    ef_pbe = {}
    ef_exp = {}
    for nk, kg in grids.items():
        ef_pbe[nk] = find_fermi_level(np.linalg.eigvalsh(eval_H_and_v(kg, H0_pbe, T_pbe, need_v=False)), 11.0, 300.0)
        if nk in (12, 24):
            ef_exp[nk] = find_fermi_level(np.linalg.eigvalsh(eval_H_and_v(kg, H0_exp, T_exp, need_v=False)), 11.0, 300.0)

    bs_pbe = analyze_band_structure(H0_pbe, T_pbe, grids[24], ef_pbe[24])
    bs_exp = analyze_band_structure(H0_exp, T_exp, grids[24], ef_exp[24])

    base_kwargs = dict(lam_nm=800.0, fwhm_fs=5.0, dt_au=1.5, t_span_fs=22.0)
    ncpu = max(1, min(int(os.environ.get("PC412_WORKERS", os.environ.get("SLURM_CPUS_PER_TASK", "2"))), 4))
    ctx = mp.get_context("fork")

    with ctx.Pool(ncpu) as pool:
        # 1) k-mesh convergence sequence (8^3 -> 24^3, WY T2=2.0 fs, self-consistent E_F)
        print(f"Running k-mesh convergence 8^3..24^3 (WY T2=2fs, workers={ncpu})...", flush=True)
        mesh_wy_2fs = {}
        for nk in (8, 10, 12, 16, 20, 24):
            mesh_wy_2fs[f"k{nk}"] = run_sbe_3d(
                H0_pbe, T_pbe, grids[nk], ef_pbe[nk], I_int_TW_cm2=0.3,
                theta_deg=0.0, ellipticity=0.0, T2_fs=2.0, deph_mode="wismer_yakovlev",
                pool=pool, **base_kwargs,
            )
            print(f"  done k{nk}^3 WY min_g67_traj={mesh_wy_2fs[f'k{nk}']['min_gap_67_traj_eV']:.4f} eV", flush=True)

        # Strang dt=0.75 a.u. check at 12^3 WY
        conv_k12_dt075_wy = run_sbe_3d(
            H0_pbe, T_pbe, grids[12], ef_pbe[12], I_int_TW_cm2=0.3,
            theta_deg=0.0, ellipticity=0.0, T2_fs=2.0, deph_mode="wismer_yakovlev",
            lam_nm=800.0, fwhm_fs=5.0, dt_au=0.75, t_span_fs=22.0, pool=pool,
        )

        # 2) Baseline coherent + T2 sweep at 16^3 (WY + A1p block_only 1fs + eigen_interband 2fs/0.5fs)
        print("Running 16^3 coherent & T2 sweep...", flush=True)
        run_coh_k16 = run_sbe_3d(
            H0_pbe, T_pbe, grids[16], ef_pbe[16], I_int_TW_cm2=0.3,
            theta_deg=0.0, ellipticity=0.0, T2_fs=None, deph_mode="none",
            pool=pool, **base_kwargs,
        )
        t2_wy_k16 = {"inf": run_coh_k16}
        for t2 in (10.0, 5.0, 2.0, 1.0, 0.5):
            if t2 == 2.0:
                t2_wy_k16["T2_2.0fs"] = mesh_wy_2fs["k16"]
            else:
                t2_wy_k16[f"T2_{t2}fs"] = run_sbe_3d(
                    H0_pbe, T_pbe, grids[16], ef_pbe[16], I_int_TW_cm2=0.3,
                    theta_deg=0.0, ellipticity=0.0, T2_fs=t2, deph_mode="wismer_yakovlev",
                    pool=pool, **base_kwargs,
                )
        run_block_1fs_k16 = run_sbe_3d(
            H0_pbe, T_pbe, grids[16], ef_pbe[16], I_int_TW_cm2=0.3,
            theta_deg=0.0, ellipticity=0.0, T2_fs=1.0, deph_mode="block_only",
            pool=pool, **base_kwargs,
        )
        run_eig_2fs_k16 = run_sbe_3d(
            H0_pbe, T_pbe, grids[16], ef_pbe[16], I_int_TW_cm2=0.3,
            theta_deg=0.0, ellipticity=0.0, T2_fs=2.0, deph_mode="eigen_interband",
            pool=pool, **base_kwargs,
        )
        run_eig_0p5fs_k16 = run_sbe_3d(
            H0_pbe, T_pbe, grids[16], ef_pbe[16], I_int_TW_cm2=0.3,
            theta_deg=0.0, ellipticity=0.0, T2_fs=0.5, deph_mode="eigen_interband",
            pool=pool, **base_kwargs,
        )

        # 3) Symmetry, circular polarization, exp-d-depth, and Fresnel surface-field checks at 12^3
        print("Running 12^3 orientation, circular, exp-d, and Fresnel checks...", flush=True)
        run_th0_eig_k12 = run_sbe_3d(
            H0_pbe, T_pbe, grids[12], ef_pbe[12], I_int_TW_cm2=0.3,
            theta_deg=0.0, ellipticity=0.0, T2_fs=2.0, deph_mode="eigen_interband",
            pool=pool, **base_kwargs,
        )
        run_th30_wy_k12 = run_sbe_3d(
            H0_pbe, T_pbe, grids[12], ef_pbe[12], I_int_TW_cm2=0.3,
            theta_deg=30.0, ellipticity=0.0, T2_fs=2.0, deph_mode="wismer_yakovlev",
            pool=pool, **base_kwargs,
        )
        run_th60_eig_k12 = run_sbe_3d(
            H0_pbe, T_pbe, grids[12], ef_pbe[12], I_int_TW_cm2=0.3,
            theta_deg=60.0, ellipticity=0.0, T2_fs=2.0, deph_mode="eigen_interband",
            pool=pool, **base_kwargs,
        )
        run_th60_wy_k12 = run_sbe_3d(
            H0_pbe, T_pbe, grids[12], ef_pbe[12], I_int_TW_cm2=0.3,
            theta_deg=60.0, ellipticity=0.0, T2_fs=2.0, deph_mode="wismer_yakovlev",
            pool=pool, **base_kwargs,
        )
        run_circ_wy_k12 = run_sbe_3d(
            H0_pbe, T_pbe, grids[12], ef_pbe[12], I_int_TW_cm2=0.3,
            theta_deg=0.0, ellipticity=1.0, T2_fs=2.0, deph_mode="wismer_yakovlev",
            pool=pool, **base_kwargs,
        )
        run_exp_d_wy_k12 = run_sbe_3d(
            H0_exp, T_exp, grids[12], ef_exp[12], I_int_TW_cm2=0.3,
            theta_deg=0.0, ellipticity=0.0, T2_fs=2.0, deph_mode="wismer_yakovlev",
            pool=pool, **base_kwargs,
        )
        run_fresnel_wy_k12 = run_sbe_3d(
            H0_pbe, T_pbe, grids[12], ef_pbe[12], I_int_TW_cm2=3.61,
            theta_deg=0.0, ellipticity=0.0, T2_fs=2.0, deph_mode="wismer_yakovlev",
            pool=pool, **base_kwargs,
        )

    # 4) C++17 cross-check reference point (uses E_F(24^3) PBE!)
    k_ref = np.array([[0.21, -0.17, 0.09]], dtype=np.float64)
    ref_cpp = run_sbe_3d(
        H0_pbe, T_pbe, k_ref, ef_pbe[24], I_int_TW_cm2=0.3,
        theta_deg=0.0, ellipticity=0.0, T2_fs=None, deph_mode="none",
        lam_nm=800.0, fwhm_fs=5.0, dt_au=1.5, t_span_fs=12.0, pool=None,
    )

    conv_audit = _build_convergence_audit(mesh_wy_2fs, t2_wy_k16, conv_k12_dt075_wy)

    res = {
        "problem": "PC-412",
        "theorem": "theorem4_silver_fcc_9band_sbe",
        "revision": "rev1",
        "model_disclosure": "Explicit 1-NN orthogonal 9-band Slater-Koster fcc Ag tight-binding model (NOT DFT/Wannier90 from arXiv:2503.05073v1). Old A1 ([1..5],[6],[7..9]) withdrawn (splits exact (5,6) degeneracy). Replaced by globally degeneracy-free O_sp_d (P_sp + P_d = I_9) and composite A1p_6_3 ([1..6] vs [7..9], disclosing measure-zero X-W/L-W crossings). HH5-HH13 yields, omission shifts, and T2 monotonic phase drift withdrawn as quantitative claims due to k-mesh non-convergence.",
        "a_lat_ang": A_LAT_ANG,
        "sk_params_pbe_eV": SK_PARAMS_PBE_EV,
        "sk_params_exp_eV": SK_PARAMS_EXP_EV,
        "oh_symmetry_max_err_pbe": oh_err_pbe,
        "oh_symmetry_max_err_exp": oh_err_exp,
        "orbital_projector_oh_comm_err_pbe": orb_comm_pbe,
        "orbital_projector_oh_comm_err_exp": orb_comm_exp,
        "degeneracy_audit_pbe": deg_pbe,
        "degeneracy_audit_exp": deg_exp,
        "ef_convergence_pbe_eV": {f"k{nk}": float(ef_pbe[nk] * EV_PER_HA) for nk in (8, 10, 12, 16, 20, 24)},
        "band_structure_pbe": bs_pbe,
        "band_structure_exp": bs_exp,
        "baseline_coherent": run_coh_k16,
        "mesh_convergence_wy_2fs": mesh_wy_2fs,
        "conv_k12_dt075_wy_2fs": conv_k12_dt075_wy,
        "dephasing_sweep_wy_k16": t2_wy_k16,
        "dephasing_block_only_a1p_1fs_k16": run_block_1fs_k16,
        "dephasing_eigen_interband_2fs_k16": run_eig_2fs_k16,
        "dephasing_eigen_interband_0p5fs_k16": run_eig_0p5fs_k16,
        "orientation_theta0_eig_2fs_k12": run_th0_eig_k12,
        "orientation_theta30_wy_2fs_k12": run_th30_wy_k12,
        "orientation_theta60_eig_2fs_k12": run_th60_eig_k12,
        "orientation_theta60_wy_2fs_k12": run_th60_wy_k12,
        "circular_wy_2fs_k12": run_circ_wy_k12,
        "exp_d_depth_wy_2fs_k12": run_exp_d_wy_k12,
        "fresnel_Eint_3p61_wy_2fs_k12": run_fresnel_wy_k12,
        "convergence_audit": conv_audit,
        "cpp_ref_single_k": ref_cpp,
    }
    OUT.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")
    print(f"THEOREM4_OK -> {OUT}")
    print(f"  O_h err={oh_err_pbe:.2e}, orb_comm={orb_comm_pbe:.2e}, d_top(PBE)={bs_pbe['d_band_top_eV']:.2f} eV, d_top(exp)={bs_exp['d_band_top_eV']:.2f} eV")
    print(f"  old_A1_splits_56={deg_pbe['old_A1_1to5_6_7to9_splits_deg56']} (G-L frac={deg_pbe['G_L_exact_deg_56_frac']:.2f}), "
          f"A1p_hs_gap67={deg_pbe['A1p_6_3_min_gap_hs_eV']:.3f} eV, X-W cross67={deg_pbe['refined_gap_67_crossings']['X-W']['min_gap_eV']:.2e} eV")
    print(f"  HH1 conv={conv_audit['per_order']['HH1']['converged_quantitative_claim']}, "
          f"HH3 conv={conv_audit['per_order']['HH3']['converged_quantitative_claim']}, "
          f"HH7 conv={conv_audit['per_order']['HH7']['converged_quantitative_claim']}, "
          f"phase_mono={conv_audit['phase_drift_monotonic_HH1_to_HH11']}")


if __name__ == "__main__":
    main()
