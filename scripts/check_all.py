#!/usr/bin/env python3
"""Master verification suite for PC-412:
  - Runs Theorems 1-4, ISO C++17 verifier, and dynamic source audit (unless --verify-only)
  - Runs 29 mathematical, symbolic, gauge-invariance, optical, 3D fcc Ag SBE,
    degeneracy-splitting & k-mesh convergence regression, cross-language C++17,
    dynamic source-audit, and adversarial manifest-tamper tests
    (rejecting byte flips on every tracked file, rogue file, missing file, bad schema).
  - Builds or verifies SHA-256 manifest (pc-manifest/1).
"""
from __future__ import annotations

if not __debug__ or __import__("sys").flags.optimize != 0:
    __import__("sys").stderr.write("ERROR: Refusing optimized Python (-O / PYTHONOPTIMIZE); assertions required.\n")
    raise SystemExit(2)

import argparse
import hashlib
import json
import math
import pathlib
import shutil
import subprocess
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
MANIFEST_PATH = REPO / "manifest.json"
EXCLUDE_FROM_MANIFEST = {"manifest.json"}


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_repo_files(root: pathlib.Path) -> list[pathlib.Path]:
    out = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if rel.startswith(".git/") or "/__pycache__/" in f"/{rel}" or rel.endswith(".pyc"):
            continue
        if rel in EXCLUDE_FROM_MANIFEST or rel.startswith("build/"):
            continue
        out.append(p)
    return out


def build_manifest(root: pathlib.Path) -> dict:
    files = {p.relative_to(root).as_posix(): sha256_file(p) for p in collect_repo_files(root)}
    return {
        "schema": "pc-manifest/1",
        "problem": "PC-412",
        "file_count": len(files),
        "files": files,
    }


def verify_manifest(root: pathlib.Path, mpath: pathlib.Path) -> tuple[bool, str]:
    if not mpath.exists():
        return False, "manifest missing"
    data = json.loads(mpath.read_text())
    if data.get("schema") != "pc-manifest/1":
        return False, "bad schema"
    if data.get("problem") != "PC-412":
        return False, "bad problem id"
    listed = data.get("files", {})
    if data.get("file_count") != len(listed):
        return False, "file_count mismatch"
    actual = {p.relative_to(root).as_posix() for p in collect_repo_files(root)}
    if set(listed.keys()) != actual:
        return False, f"file set mismatch extra={sorted(actual - set(listed))} miss={sorted(set(listed) - actual)}"
    for rel, digest in listed.items():
        if sha256_file(root / rel) != digest:
            return False, f"sha256 mismatch on {rel}"
    return True, f"ok ({len(listed)} files)"


def _rrel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-300)


def run_all_tests(t1: dict, t2: dict, t3: dict, t4: dict, cpp: dict, audit: dict, skip_manifest: bool) -> list[dict]:
    tests = []

    def check(tid: str, desc: str, fn) -> None:
        ok, detail = fn()
        tests.append({"id": tid, "desc": desc, "ok": bool(ok), "detail": str(detail)})

    sc = t1["symbolic_and_challenge"]
    check("T01", "SymPy composite-block SU(2) rotation invariance residual == 0",
          lambda: (sc["block_rotation_invariance_residual"] == "0", sc["block_rotation_invariance_residual"]))
    check("T02", "SymPy gauge-covariant projector invariance residual == 0; Foldi witness == 1/2",
          lambda: (sc["gauge_covariance_residual"] == "0" and sc["naive_foldi_diff_witness_beta_pi4"] == "1/2",
                   f"cov={sc['gauge_covariance_residual']} wit={sc['naive_foldi_diff_witness_beta_pi4']}"))
    ch_d = sc["challenge_4573_degeneracy"]
    check("T03", "Challenge #4573 sigma_x degeneracy: naive (0,1)<->(1,0), composite invariant (1,1)",
          lambda: (ch_d["basis_0_naive_diag_offdiag"] == [0, 1]
                   and ch_d["basis_hadamard_naive_diag_offdiag"] == [1, 0]
                   and ch_d["composite_projector_both_bases"] == [1, 1], str(ch_d)))
    ch_i = sc["challenge_4573_interference"]
    check("T04", "Challenge #4573 interference (a=1,b=-3/4): I=1/16, cross=-3/2, omit_b=+15/16",
          lambda: (abs(ch_i["I_total"] - 1/16) < 1e-14 and abs(ch_i["I_signed_cross"] + 1.5) < 1e-14
                   and abs(ch_i["delta_I_omit_b"] - 15/16) < 1e-14 and ch_i["arb_map_invariance_err"] < 1e-74,
                   f"I={ch_i['I_total']} map_err={ch_i['arb_map_invariance_err']:.2e}"))
    check("T05", "SymPy Wannier 50/50 orbital bridge (JG2023 Eq. 148) residuals == 0",
          lambda: (sc["jg_5050_sp_residual"] == "0" and sc["jg_5050_d_residual"] == "0"
                   and sc["intra_block_coherence_identity_residual"] == "0",
                   f"w={sc['jg_5050_cross_coherence_weight']}"))
    wy = t1["wismer_yakovlev_dephasing_arb"]
    check("T06", "80-dps Arb Wismer-Yakovlev trace=0, purity dissipation identity, rate ratio 25/9",
          lambda: (wy["wy_trace_err_arb"] < 1e-74 and wy["wy_purity_dissipation_identity_err_arb"] < 1e-74
                   and wy["wy_exact_ratio_err_arb"] < 1e-74,
                   f"tr={wy['wy_trace_err_arb']:.2e} rat_err={wy['wy_exact_ratio_err_arb']:.2e}"))
    ib = t1["interference_bounds_arb"]
    check("T07", "Invisible-channel paradox (|b|/|a|=3/4, cos phi=-3/8 => |a+b|^2=|a|^2=1)",
          lambda: (abs(ib["invisible_channel_cos_phi"] + 0.375) < 1e-14 and ib["invisible_channel_I_tot_err"] < 1e-74,
                   f"phi={ib['invisible_channel_phase_deg']:.3f} deg"))

    f_ag = t2["fresnel"]["Ag"]["800nm"]
    f_au = t2["fresnel"]["Au"]["800nm"]
    f_cu = t2["fresnel"]["Cu"]["800nm"]
    check("T08", "Fresnel Ag 800nm matches JC1972 (R=99.54%) and exact n|t|^2 = 1-R",
          lambda: (0.994 < f_ag["R"] < 0.997 and abs(f_ag["n"] * f_ag["t_abs2_Eint_ratio"] - f_ag["A_poynting"]) < 1e-14,
                   f"R={f_ag['R']:.6f} |t|^2={f_ag['t_abs2_Eint_ratio']:.5f} inv_n={f_ag['ratio_Eint_over_Poynting_inv_n']:.2f}"))
    check("T09", "Ag vs Au vs Cu optical ranking (R_Ag > R_Au > R_Cu; |t|^2_Ag < |t|^2_Au)",
          lambda: (f_ag["R"] > f_au["R"] > f_cu["R"] and f_ag["t_abs2_Eint_ratio"] < f_au["t_abs2_Eint_ratio"],
                   f"R=({f_ag['R']:.4f},{f_au['R']:.4f},{f_cu['R']:.4f})"))
    check("T10", "Near-normal oblique s/p splitting at 1.5 deg < 1e-4; Ag(111) C6 forbids HH9",
          lambda: (f_ag["oblique_deg"]["1.5"]["abs_Rp_minus_Rs"] < 1e-4
                   and t2["ag_111_c6_circular_selection_rule"]["HH9_forbidden"] is True,
                   f"dR_1p5={f_ag['oblique_deg']['1.5']['abs_Rp_minus_Rs']:.2e}"))
    check("T11", "Fresnel Ag Python-Arb vs ISO C++17 agreement (<1e-12 across R, |t|^2, phase, delta_E)",
          lambda: (max(abs(cpp["fresnel_800nm"]["Ag"]["R"] - f_ag["R"]),
                       abs(cpp["fresnel_800nm"]["Ag"]["t_abs2"] - f_ag["t_abs2_Eint_ratio"]),
                       abs(cpp["fresnel_800nm"]["Ag"]["delta_E_nm"] - f_ag["delta_E_nm"])) < 1e-12,
                   f"dR={abs(cpp['fresnel_800nm']['Ag']['R'] - f_ag['R']):.2e}"))

    m3 = t3["mathieu_coherent"]
    m3w = t3["mathieu_wismer_yakovlev"]
    m3c = t3["metal_crossing_composite"]
    check("T12", "1D Mathieu: EHT2018 VG invariant projector matches exact PW (<1e-10)",
          lambda: (m3["max_err_vg_inv_within"] < 1e-10 and m3["max_err_vg_inv_between"] < 1e-10
                   and m3["max_err_vg_inv_tot"] < 1e-10,
                   f"w_err={m3['max_err_vg_inv_within']:.2e} b_err={m3['max_err_vg_inv_between']:.2e}"))
    check("T13", "1D Mathieu: Foldi naive VG split (untransformed P) fails by > 1e-2",
          lambda: (m3["max_err_vg_naive_within_foldi"] > 1e-2,
                   f"naive_err={m3['max_err_vg_naive_within_foldi']:.4e}"))
    check("T14", "1D Mathieu: LG Houston frame agrees with exact PW (<1e-3, finite-dt alignment)",
          lambda: (m3["max_err_lg_houst_tot"] < 1e-3 and m3["max_err_lg_houst_within"] < 1e-3,
                   f"lg_tot={m3['max_err_lg_houst_tot']:.3e} lg_w={m3['max_err_lg_houst_within']:.3e}"))
    check("T15", "1D Mathieu + Wismer-Yakovlev dephasing: VG invariant == PW (<1e-10), trace <1e-11",
          lambda: (m3w["max_err_vg_inv_within"] < 1e-10 and m3w["max_trace_err"] < 1e-11,
                   f"wy_w_err={m3w['max_err_vg_inv_within']:.2e} tr={m3w['max_trace_err']:.2e}"))
    check("T16", "1D metallic crossing: composite block basis-rotation invariance <1e-12 & nonzero intra-block coh",
          lambda: (m3c["max_basis_rot_invariance_err"] < 1e-12 and m3c["max_intra_block_coherence"] > 1e-5,
                   f"rot={m3c['max_basis_rot_invariance_err']:.2e} intra_blk={m3c['max_intra_block_coherence']:.3e}"))

    check("T17", "3D 9-band fcc Ag Slater-Koster preserves full 48-element O_h symmetry (<1e-13)",
          lambda: (t4["oh_symmetry_max_err_pbe"] < 1e-13 and t4["oh_symmetry_max_err_exp"] < 1e-13,
                   f"pbe={t4['oh_symmetry_max_err_pbe']:.2e} exp={t4['oh_symmetry_max_err_exp']:.2e}"))
    bs4 = t4["band_structure_pbe"]
    bse = t4["band_structure_exp"]
    check("T18", "3D Ag band structure: 11 e-/cell (k16 finite-grid <0.015), d-top PBE in [-3.5,-2.0] eV, exp in [-4.5,-3.3] eV",
          lambda: (abs(t4["baseline_coherent"]["init_elec_per_cell"] - 11.0) < 0.015
                   and -3.5 <= bs4["d_band_top_eV"] <= -2.0
                   and -4.5 <= bse["d_band_top_eV"] <= -3.3,
                   f"ne={t4['baseline_coherent']['init_elec_per_cell']:.5f} d_pbe={bs4['d_band_top_eV']:.2f} d_exp={bse['d_band_top_eV']:.2f}"))
    bc = t4["baseline_coherent"]
    check("T19", "3D Ag SBE trace conservation (<1e-10), projector residual (<1e-12), JG5050 bridge (<1e-12)",
          lambda: (bc["max_trace_drift"] < 1e-10 and bc["max_proj_resid"] < 1e-12 and bc["max_jg_bridge_err"] < 1e-12,
                   f"tr={bc['max_trace_drift']:.2e} pr={bc['max_proj_resid']:.2e} jg={bc['max_jg_bridge_err']:.2e}"))
    # Check exact |a+b|^2 = |a|^2 + |b|^2 + 2 Re(conj(a) b) across ALL 7 orders for BOTH O_sp_d and A1p_6_3
    def check_interf_all(run: dict) -> float:
        merr = 0.0
        for h in run["harmonics"].values():
            for pkey in ("O_sp_d", "A1p_6_3"):
                a1 = h[pkey]
                scale = max(1e-30, a1["I_a"] + a1["I_b"], a1["I_total"])
                merr = max(merr, abs(a1["I_total"] - (a1["I_a"] + a1["I_b"] + a1["I_cross"])) / scale)
        return merr
    k24 = t4["mesh_convergence_wy_2fs"]["k24"]
    k20 = t4["mesh_convergence_wy_2fs"]["k20"]
    k16 = t4["mesh_convergence_wy_2fs"]["k16"]
    k12 = t4["mesh_convergence_wy_2fs"]["k12"]
    check("T20", "Complex interference identity exact (<1e-12) across HH1..HH13 (O_sp_d & A1p_6_3; coh, 16^3, 24^3)",
          lambda: (max(check_interf_all(bc), check_interf_all(k16), check_interf_all(k24)) < 1e-12,
                   f"max_rel={max(check_interf_all(bc), check_interf_all(k16), check_interf_all(k24)):.2e}"))
    # 6-fold orientation invariance theta=0 vs 60 deg on 12^3 MP grid: WY exact vs naive eigen_T2 leakage
    t0_e12 = t4["orientation_theta0_eig_2fs_k12"]
    t60_e12 = t4["orientation_theta60_eig_2fs_k12"]
    t0_w12 = k12
    t60_w12 = t4["orientation_theta60_wy_2fs_k12"]
    r_0_60_wy = max(_rrel(t0_w12["harmonics"][f"HH{q}"]["I_total_par"], t60_w12["harmonics"][f"HH{q}"]["I_total_par"])
                    for q in (1, 3, 5, 7, 9))
    r_0_60_eig = max(_rrel(t0_e12["harmonics"][f"HH{q}"]["I_total_par"], t60_e12["harmonics"][f"HH{q}"]["I_total_par"])
                     for q in (1, 3, 5, 7, 9))
    check("T21", "Ag(111) 6-fold symmetry (12^3, 0 vs 60 deg): WY exact (<1e-7); eigen_T2 degeneracy leakage reported",
          lambda: (r_0_60_wy < 1e-7 and r_0_60_eig > 1e-5, f"wy={r_0_60_wy:.2e} eig={r_0_60_eig:.2e}"))
    circ = t4["circular_wy_2fs_k12"]
    supp9 = circ["harmonics"]["HH9"]["I_total_par"] / max(circ["harmonics"]["HH7"]["I_total_par"], 1e-300)
    check("T22", "Ag(111) circular driver (12^3 WY) suppresses HH9 relative to HH7 (ratio < 0.05)",
          lambda: (supp9 < 0.05, f"HH9/HH7_circ={supp9:.3e}"))
    # Strang dt convergence (12^3 WY), E_F & HH1 convergence (20^3 vs 24^3), and HONEST non-convergence flag regression!
    dt075 = t4["conv_k12_dt075_wy_2fs"]
    r_dt = max(_rrel(k12["harmonics"][f"HH{q}"]["I_total_par"], dt075["harmonics"][f"HH{q}"]["I_total_par"])
               for q in (1, 3, 5, 7, 9, 11))
    r_k_hh1 = _rrel(k20["harmonics"]["HH1"]["I_total_par"], k24["harmonics"]["HH1"]["I_total_par"])
    ca = t4["convergence_audit"]
    dom_hh1_O = abs(k20["harmonics"]["HH1"]["O_sp_d"]["delta_I_omit_between_ratio"]
                    - k24["harmonics"]["HH1"]["O_sp_d"]["delta_I_omit_between_ratio"])
    dom_hh1_A = abs(k20["harmonics"]["HH1"]["A1p_6_3"]["delta_I_omit_between_ratio"]
                    - k24["harmonics"]["HH1"]["A1p_6_3"]["delta_I_omit_between_ratio"])
    unconv_flagged = (
        ca["per_order"]["HH1"]["converged_quantitative_claim"] is True
        and all(ca["per_order"][f"HH{q}"]["converged_quantitative_claim"] is False for q in (5, 7, 9, 11))
    )
    check("T23", "Strang dt (<2e-2 HH1..HH11), E_F & HH1 k20-k24 conv (<2e-2), and HH5..HH11 flagged unconverged",
          lambda: (r_dt < 2e-2 and ca["E_F_delta_20_vs_24_eV"] < 1e-2 and r_k_hh1 < 2e-2
                   and dom_hh1_O < 0.01 and dom_hh1_A < 0.01 and unconv_flagged,
                   f"r_dt={r_dt:.2e} dEF={ca['E_F_delta_20_vs_24_eV']:.2e} r_HH1={r_k_hh1:.2e} unconv_ok={unconv_flagged}"))
    # Dephasing sensitivity & explicit non-monotonicity check on 16^3 WY (inf -> 0.5 fs)
    t_05 = t4["dephasing_sweep_wy_k16"]["T2_0.5fs"]
    ratio_HH1 = t_05["harmonics"]["HH1"]["I_total_par"] / max(bc["harmonics"]["HH1"]["I_total_par"], 1e-300)
    ratio_HH3 = t_05["harmonics"]["HH3"]["I_total_par"] / max(bc["harmonics"]["HH3"]["I_total_par"], 1e-300)
    check("T24", "16^3 WY dephasing (inf->0.5fs): HH1 stable, HH3 drops, phase drift non-monotonicity verified",
          lambda: (0.85 < ratio_HH1 < 1.25 and ratio_HH3 < 0.5
                   and ca["phase_drift_monotonic_HH1_to_HH11"] is False,
                   f"HH1_rat={ratio_HH1:.3f} HH3_rat={ratio_HH3:.3f} mono={ca['phase_drift_monotonic_HH1_to_HH11']}"))
    # Cross-language ISO C++17 vs Python 3D 9-band single-k RK4 SBE (A1p_6_3 & O_sp_d)
    ck_py = t4["cpp_ref_single_k"]["harmonics"]
    ck_cp = cpp["single_k_ref"]["harmonics"]
    max_cpp_rel = max(_rrel(ck_cp[f"HH{q}"]["I_total"], ck_py[f"HH{q}"]["A1p_6_3"]["I_total"])
                      for q in (1, 3, 5, 7))
    check("T25", "ISO C++17 Jacobi+RK4 9-band Ag matches Python (<1e-7 rel HH1..HH7; jacobi<1e-12; fd_v<1e-8)",
          lambda: (max_cpp_rel < 1e-7 and cpp["jacobi_recon_err"] < 1e-12 and cpp["fd_velocity_err"] < 1e-8,
                   f"max_rel={max_cpp_rel:.2e} jac={cpp['jacobi_recon_err']:.2e} fd={cpp['fd_velocity_err']:.2e}"))
    max_cpp_ab = max(
        max(_rrel(ck_cp[f"HH{q}"]["I_a"], ck_py[f"HH{q}"]["A1p_6_3"]["I_a"]),
            _rrel(ck_cp[f"HH{q}"]["I_b"], ck_py[f"HH{q}"]["A1p_6_3"]["I_b"]),
            _rrel(ck_cp[f"HH{q}"]["O_sp_d"]["I_a"], ck_py[f"HH{q}"]["O_sp_d"]["I_a"]),
            _rrel(ck_cp[f"HH{q}"]["O_sp_d"]["I_b"], ck_py[f"HH{q}"]["O_sp_d"]["I_b"]))
        for q in (1, 3, 5, 7)
    )
    check("T26", "ISO C++17 A1p_6_3 and O_sp_d (I_a, I_b) match Python (<1e-7 rel HH1..HH7)",
          lambda: (max_cpp_ab < 1e-7 and cpp["single_k_ref"]["max_jg_bridge_err"] < 1e-12,
                   f"max_ab_rel={max_cpp_ab:.2e} jg={cpp['single_k_ref']['max_jg_bridge_err']:.2e}"))
    # Dynamic primary-source audit check
    check("T27", "Dynamic primary-source audit: 100% passed, bad_keys_present=False",
          lambda: (audit["all_passed"] is True and audit["passed_checks"] == audit["total_checks"]
                   and audit["bad_keys_present"] is False and audit["total_checks"] >= 18,
                   f"{audit['passed_checks']}/{audit['total_checks']} manual={audit['manual_reading_only_count']}"))
    # T28: Degeneracy-splitting regression test (PBE & EXP)
    dp, de = t4["degeneracy_audit_pbe"], t4["degeneracy_audit_exp"]
    all_traj_gap67 = min(r["min_gap_67_traj_eV"] for r in t4["mesh_convergence_wy_2fs"].values())
    all_mesh_gap67 = min(dp["shifted_mp_min_gaps_eV"][k][5] for k in dp["shifted_mp_min_gaps_eV"])
    check("T28", "Degeneracy audit: old A1 splits (5,6) rejected; O_sp_d exact O_h-inv; A1p_6_3 safe on HS/G-L/meshes (X-W/L-W disclosed)",
          lambda: (dp["old_A1_1to5_6_7to9_splits_deg56"] is True and de["old_A1_1to5_6_7to9_splits_deg56"] is True
                   and dp["A1p_6_3_safe_at_hs_and_GL"] is True and de["A1p_6_3_safe_at_hs_and_GL"] is True
                   and dp["refined_gap_67_crossings"]["X-W"]["min_gap_eV"] < 1e-5
                   and dp["global_fixed_index_no_go_lt_1meV_all_8_pairs"] is True
                   and all_mesh_gap67 > 0.4 and all_traj_gap67 > 0.005
                   and t4["orbital_projector_oh_comm_err_pbe"] < 1e-14
                   and t4["orbital_projector_oh_comm_err_exp"] < 1e-14,
                   f"gl56={dp['G_L_exact_deg_56_frac']:.2f} hs67={dp['A1p_6_3_min_gap_hs_eV']:.3f} "
                   f"mesh67={all_mesh_gap67:.3f} traj67={all_traj_gap67:.4f} XW={dp['refined_gap_67_crossings']['X-W']['min_gap_eV']:.2e}"))

    # T29: Adversarial manifest tamper suite (every tracked file byte-flip + rogue + missing + bad schema)
    if skip_manifest:
        check("T29", "Manifest tamper suite skipped (--no-manifest)", lambda: (True, "skipped"))
    else:
        def tamper_suite() -> tuple[bool, str]:
            ok_orig, msg = verify_manifest(REPO, MANIFEST_PATH)
            if not ok_orig:
                return False, f"baseline failed: {msg}"
            mdata = json.loads(MANIFEST_PATH.read_text())
            tracked = sorted(mdata["files"].keys())
            rejected = 0
            total_cases = 0
            with tempfile.TemporaryDirectory(prefix="pc412_tamper_") as td:
                troot = pathlib.Path(td) / "repo"
                shutil.copytree(REPO, troot, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"))
                tm = troot / "manifest.json"
                # 1) Byte flip on every tracked file
                for rel in tracked:
                    total_cases += 1
                    fp = troot / rel
                    orig = fp.read_bytes()
                    mutated = bytes([orig[0] ^ 0xFF]) + orig[1:] if orig else b"\x01"
                    fp.write_bytes(mutated)
                    ok_t, _ = verify_manifest(troot, tm)
                    fp.write_bytes(orig)
                    if not ok_t:
                        rejected += 1
                # 2) Extra rogue file
                total_cases += 1
                rogue = troot / "rogue_untracked.tmp"
                rogue.write_text("tamper\n")
                ok_t, _ = verify_manifest(troot, tm)
                rogue.unlink()
                if not ok_t:
                    rejected += 1
                # 3) Missing tracked file
                total_cases += 1
                victim = troot / tracked[0]
                v_orig = victim.read_bytes()
                victim.unlink()
                ok_t, _ = verify_manifest(troot, tm)
                victim.write_bytes(v_orig)
                if not ok_t:
                    rejected += 1
                # 4) Bad schema
                total_cases += 1
                bad_m = dict(mdata, schema="bad-schema/0")
                tm.write_text(json.dumps(bad_m))
                ok_t, _ = verify_manifest(troot, tm)
                tm.write_text(json.dumps(mdata, indent=2, sort_keys=True) + "\n")
                if not ok_t:
                    rejected += 1
                # 5) Truncated tracked file (0 bytes)
                total_cases += 1
                victim2 = troot / tracked[1]
                v2_orig = victim2.read_bytes()
                victim2.write_bytes(b"")
                ok_t, _ = verify_manifest(troot, tm)
                victim2.write_bytes(v2_orig)
                if not ok_t:
                    rejected += 1
                # 6) Trailing whitespace byte appended
                total_cases += 1
                victim2.write_bytes(v2_orig + b" ")
                ok_t, _ = verify_manifest(troot, tm)
                victim2.write_bytes(v2_orig)
                if not ok_t:
                    rejected += 1
                # 7) Tampered file_count metadata
                total_cases += 1
                tm.write_text(json.dumps(dict(mdata, file_count=mdata["file_count"] + 1)))
                ok_t, _ = verify_manifest(troot, tm)
                tm.write_text(json.dumps(mdata, indent=2, sort_keys=True) + "\n")
                if not ok_t:
                    rejected += 1
                # 8) Tampered problem id metadata
                total_cases += 1
                tm.write_text(json.dumps(dict(mdata, problem="PC-999")))
                ok_t, _ = verify_manifest(troot, tm)
                tm.write_text(json.dumps(mdata, indent=2, sort_keys=True) + "\n")
                if not ok_t:
                    rejected += 1
                # 9) Swapped digests between two tracked files
                total_cases += 1
                sw = dict(mdata["files"])
                k_a, k_b = tracked[0], tracked[1]
                sw[k_a], sw[k_b] = sw[k_b], sw[k_a]
                tm.write_text(json.dumps(dict(mdata, files=sw)))
                ok_t, _ = verify_manifest(troot, tm)
                tm.write_text(json.dumps(mdata, indent=2, sort_keys=True) + "\n")
                if not ok_t:
                    rejected += 1
            return (rejected == total_cases and total_cases >= 26, f"rejected={rejected}/{total_cases}")

        check("T29", "Adversarial manifest tamper rejections (all byte-flips + rogue + missing + schema)", tamper_suite)

    return tests


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--write-manifest", action="store_true")
    ap.add_argument("--no-manifest", action="store_true")
    args = ap.parse_args()

    if not args.verify_only:
        with tempfile.TemporaryDirectory(prefix="pc412_run_") as td:
            cpp_bin = pathlib.Path(td) / "cpp_verifier"
            subprocess.run(["g++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror",
                            str(REPO / "scripts" / "cpp_verifier.cpp"), "-o", str(cpp_bin)], check=True)
            for s in ("theorem1_projectors_gauge.py", "theorem2_noble_metal_optics.py",
                      "theorem3_silver_1d_gauge_benchmark.py", "theorem4_silver_fcc_9band_sbe.py"):
                subprocess.run([sys.executable, "-B", str(REPO / "scripts" / s)], check=True)
            subprocess.run([str(cpp_bin), str(RESULTS / "cpp_summary.json")], check=True, cwd=REPO)
            subprocess.run([sys.executable, "-B", str(REPO / "scripts" / "audit_sources.py")], check=True)

    if args.write_manifest:
        m = build_manifest(REPO)
        MANIFEST_PATH.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n")
        print(f"MANIFEST_WRITTEN {m['file_count']} files -> {MANIFEST_PATH}")

    t1 = json.loads((RESULTS / "theorem1_summary.json").read_text())
    t2 = json.loads((RESULTS / "theorem2_summary.json").read_text())
    t3 = json.loads((RESULTS / "theorem3_summary.json").read_text())
    t4 = json.loads((RESULTS / "theorem4_summary.json").read_text())
    cpp = json.loads((RESULTS / "cpp_summary.json").read_text())
    audit = json.loads((RESULTS / "source_audit.json").read_text())

    tests = run_all_tests(t1, t2, t3, t4, cpp, audit, skip_manifest=args.no_manifest)
    passed = sum(1 for t in tests if t["ok"])
    for t in tests:
        mark = "PASS" if t["ok"] else "FAIL"
        print(f"  [{mark}] {t['id']}: {t['desc']} ({t['detail']})")
    print(f"CHECK_ALL_{'PASS' if passed == len(tests) else 'FAIL'} {passed}/{len(tests)}")
    if passed != len(tests):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
