#!/usr/bin/env python3
"""Master deterministic verifier and 20-case adversarial tamper suite for PC-125."""
from __future__ import annotations

if not __debug__:
    raise RuntimeError("Refusing to run under Python -O / optimized mode (asserts must stay active).")

import copy
import hashlib
import json
import math
import re
from pathlib import Path

import flint
import mpmath as mp
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]

LEAK_PATTERNS = [
    "/" + "pscratch",
    "/" + "global/homes",
    "/" + "global/cfs",
    "m54" + "46",
    "xhu" + "ang6",
    r"login0\d",
    r"nid\d{5,6}",
    "perl" + "mutter",
    r"slurm-\d",
    r"\.sba" + "tch",
    r"pack-\d+",
    r"\.co" + "dex",
    r"\.gem" + "ini",
    "physics-commons/" + "jobs",
    "physics-commons/" + "repairs",
    "physics-commons/" + "gradeA",
]
LEAK_RE = re.compile("|".join(LEAK_PATTERNS), re.IGNORECASE)


def load_bundle(root: Path) -> dict:
    return {
        "t1": json.loads((root / "data" / "theorem_1_multipole_vectors.json").read_text()),
        "t2": json.loads((root / "data" / "theorem_2_look_elsewhere_gkf.json").read_text()),
        "t3": json.loads((root / "data" / "theorem_3_isw_rees_sciama_lensing.json").read_text()),
        "t4": json.loads((root / "data" / "theorem_4_polarization_fluke_snr.json").read_text()),
        "t5": json.loads((root / "data" / "theorem_5_literature_audit.json").read_text()),
    }


def verify_t1(t1: dict) -> dict:
    flint.ctx.dps = 90
    mp.mp.dps = 85
    q = t1["quadrupole_exact_law"]
    assert q["pdf_formula"] == "27*(1 - x^2)/(3 + x^2)^(5/2)"
    assert q["cdf_formula"] == "x*(9 - x^2)/(3 + x^2)^(3/2)"
    assert q["L2_bijection"] == "12/(3 + x^2)"
    assert q["L2_range"] == [3, 4]
    assert q["E_x_sympy"] == "9 - 5*sqrt(3)"
    assert q["E_x2_sympy"] == "15 - 27*log(3)/2"
    assert q["E_L2_sympy"] == "19/5"
    assert float(q["arb90_pdf_match_ub"]) < 1e-85
    assert float(q["arb90_quadrature_ub"]) < 1e-75

    # Re-verify exact PDF/CDF & moments via trig substitution x = sqrt(3)*tan(th)
    xs = sp.Symbol("x", positive=True)
    pdf = 27 * (1 - xs**2) / (3 + xs**2) ** sp.Rational(5, 2)
    cdf = xs * (9 - xs**2) / (3 + xs**2) ** sp.Rational(3, 2)
    assert sp.simplify(sp.diff(cdf, xs) - pdf) == 0
    th = sp.Symbol("th", real=True)
    p_th = 3 * sp.cos(3 * th)
    assert sp.simplify(sp.integrate(sp.sqrt(3) * sp.tan(th) * p_th, (th, 0, sp.pi / 6)) - (9 - 5 * sp.sqrt(3))) == 0
    assert sp.simplify(sp.integrate(4 * sp.cos(th) ** 2 * p_th, (th, 0, sp.pi / 6)) - sp.Rational(19, 5)) == 0
    assert abs(mp.mpf(q["E_x_val"]) - (9 - 5 * mp.sqrt(3))) < mp.mpf("1e-18")
    assert abs(mp.mpf(q["Var_L2_val"]) - mp.mpf(8) / 175) < mp.mpf("1e-18")

    # Verify octopole extremal Power Tensor spectra & kinetic DQ exact coeffs
    pt = t1["power_tensor_and_octopole_extrema"]
    assert pt["l3_planar_m3_evals"] == ["3/2", "3/2", "9"]
    assert pt["l3_zonal_m0_evals"] == ["0", "6", "6"]
    assert pt["l3_tetrahedral_xyz_evals"] == ["4", "4", "4"]
    dq = t1["kinetic_doppler_quadrupole"]
    assert dq["C2_DQ_coeff_exact"] == "16*pi/225"
    assert dq["D2_DQ_coeff_exact"] == "16/75"
    assert dq["Q_nu_formula"] == "(x/2)*coth(x/2)"
    # Check 217 GHz Q(nu) ~ 1.996125
    by_nu = {r["nu_GHz"]: r for r in dq["planck_frequencies"]}
    assert abs(float(by_nu[217]["Q_nu"]) - 1.996125) < 1e-4
    # Check PR4 Commander 14.8 deg uniform p-value
    by_ref = {r["reference"]: r for r in t1["uniform_alignment_benchmarks"]}
    p148 = 1.0 - math.cos(math.radians(14.8))
    assert abs(float(by_ref["Planck_PR4_Commander_PT_Aluri25"]["exact_uniform_p_value"]) - p148) < 1e-5
    # Verify MC cross-check if present
    if t1.get("mc_cross_check_present"):
        mc = t1["mc_cross_check"]
        assert int(mc["n_quad_goe"]) >= 1_000_000
        assert float(mc["quad_max_cdf_err"]) < 5e-3
        assert float(mc["bijection_max_L2_err"]) < 1e-12
        assert float(mc["bijection_max_e2_err"]) < 1e-12
        assert abs(float(mc["quad_L2_mean_mc"]) - 3.8) < 5e-4
    return {"t1_E_L2": q["E_L2_sympy"], "t1_pdf_ub": q["arb90_pdf_match_ub"], "t1_quad_ub": q["arb90_quadrature_ub"]}


def verify_t2(t2: dict) -> dict:
    sm = t2["smhw_exact_certificates"]
    assert sm["admissibility_integral_exact"] == "0"
    assert sm["normalization_formula"] == "R*sqrt(1 + R^2/2 + R^4/4)"
    assert float(sm["max_arb90_err_ub"]) < 1e-45

    fm = t2["filter_mismatch_exact_compensated_void"]
    assert fm["tophat_optimal_u"] == "1/2"
    assert fm["tophat_max_rho_exact"] == "sqrt(2)*exp(-1/2)"
    assert fm["tophat_at_R2R_exact"] == "2*sqrt(2)*exp(-2)"
    assert fm["gauss_optimal_alpha"] == 3
    assert fm["gauss_max_rho_exact"] == "3*sqrt(6)/8"
    assert fm["gauss_at_equal_scale_exact"] == "sqrt(2)/2"
    assert abs(float(fm["tophat_max_rho_val"]) - math.sqrt(2.0 / math.e)) < 1e-5
    assert abs(float(fm["tophat_at_R2R_val"]) - 2.0 * math.sqrt(2.0) * math.exp(-2.0)) < 1e-5
    assert abs(float(fm["gauss_max_rho_val"]) - 3.0 * math.sqrt(6.0) / 8.0) < 1e-5

    gkf = t2["gkf_spherical_formula"]
    assert gkf["L2_over_2pi_32_exact"] == "sqrt(2/pi)"
    r4_rows = {r["nu"]: r for r in gkf["filters_lmax40"]["smhw_R4deg"]["rows"]}
    assert 0.005 < float(r4_rows[4.7]["E_chi_fsky_0p78"]) < 0.02

    lee = {r["benchmark"]: r for r in t2["look_elsewhere_sidak"]}
    p_jcs = 3e-8
    m_jcs = math.log(0.95) / math.log(1.0 - p_jcs)
    assert abs(float(lee["Four_anomaly_joint_JCS23_uncorr"]["M_eff_for_p_global_0p05"]) - m_jcs) < 1.0
    m_cs = math.log(0.95) / math.log(1.0 - 0.01)
    assert abs(float(lee["Cold_Spot_SMHW_Planck15"]["M_eff_for_p_global_0p05"]) - m_cs) < 0.05

    fb = t2["fisher_and_brown_combination"]
    assert float(fb["dOC04_three_tests_p"]) < 0.005
    assert float(fb["brown_kost_mcdermott_k4"][-1]["p_combined_brown"]) > float(fb["brown_kost_mcdermott_k4"][0]["p_combined_brown"])
    return {
        "t2_th_max": fm["tophat_max_rho_val"],
        "t2_th_2R": fm["tophat_at_R2R_val"],
        "t2_jcs23_Mcrit": lee["Four_anomaly_joint_JCS23_uncorr"]["M_eff_for_p_global_0p05"],
    }


def verify_t3(t3: dict) -> dict:
    bg = t3["background_arb80"]
    assert float(bg["max_tau_hyp_rel_err"]) < 1e-70
    assert float(bg["max_growth_ode_res"]) < 1e-35
    cv = t3["compensated_void_theorem"]
    assert cv["mass_enclosed_exact"] == "0"
    assert cv["line_of_sight_gaussian_integral"] == "sqrt(2*pi)*r_V"
    assert cv["owusu23_eq33_upsilon0_verified"] is True
    assert float(cv["kappa_over_ISW_delta0_indep_rel"]) < 1e-3

    # Check exact Finelli14/Nadathur14 r0=195 benchmark: ISW ~ -20 uK, RS/ISW << 1
    by_m = {r["model"]: r for r in t3["supervoid_isw_rs_lensing_table"]}
    f14 = by_m["Finelli14_Nadathur14_r0_195"]
    assert -25.0 < float(f14["dT_ISW_uK"]) < -15.0
    assert 0.01 < float(f14["RS_over_ISW"]) < 0.10
    assert 0.10 < float(f14["frac_of_ColdSpot_150uK"]) < 0.20
    # Check ColdSpot-saturating void is >15 sigma in BBKS+Sugiyama
    rar = {r["r0_Mpch"]: r for r in t3["bbks_void_rarity_table"]}
    assert float(rar[335.0]["nu_sigma"]) > 15.0
    assert float(rar[350.0]["nu_sigma"]) > 20.0
    # Check cosmic texture C^1 certs
    tex = t3["cosmic_texture_certificates"]
    assert tex["C0_and_C1_match_at_theta_star"] is True
    assert tex["alpha_C0_and_C1_match_at_theta_star"] is True
    assert tex["theta_star_over_theta_T"] == "sqrt(3)/2"
    return {
        "t3_nad14_ISW_uK": f14["dT_ISW_uK"],
        "t3_nad14_RS_over_ISW": f14["RS_over_ISW"],
        "t3_sat_nu_sig": rar[335.0]["nu_sigma"],
    }


def verify_t4(t4: dict) -> dict:
    np_f = t4["exact_neyman_pearson_formulas"]
    assert np_f["KL_divergence"] == "SNR^2 / 2"
    assert abs(float(np_f["z_99_one_sided"]) - 2.3263478740408411) < 1e-12
    # Check low-q2 alignment collapse
    rows_q2 = {(r["r2_lcdm"], r["q2_obs_over_lcdm"]): r for r in t4["quadrupole_low_q2_collapse"]["rows"]}
    r_base = rows_q2[(0.65, 1.0)]
    r_low = rows_q2[(0.65, 0.25)]
    assert float(r_low["aligned_E_variance_frac"]) < 0.20
    assert float(r_base["aligned_E_variance_frac"]) > 0.40
    # Check Peak 5 LiteBIRD SNR=4.76 fluke rejection
    by_c = {r["case"]: r for r in t4["cold_spot_fluke_rejection_table"]}
    p5 = by_c["LiteBIRD_Peak5_CS_SNR4p76"]
    z99 = float(np_f["z_99_one_sided"])
    p_ex = 0.5 * math.erfc(-(4.76 - z99) / math.sqrt(2.0))
    assert abs(float(p5["P_reject_fluke_99CL_given_H1"]) - p_ex) < 1e-5
    assert abs(float(p5["D_KL_nats"]) - 0.5 * 4.76**2) < 1e-3
    # Check I_l^2 antiderivative cert
    cert = t4["lb26_I_l_2_antiderivative_cert"]
    assert cert["sympy_exact_zero_all"] is True
    assert cert["verified_multipoles"] == list(range(2, 11))
    assert float(cert["max_mp85_quad_vs_ftc_err"]) < 1e-75
    if t4.get("mc_cross_check_present"):
        mc_p = t4["mc_cross_check"]["cold_spot_fluke_np"]["snr_4.76"]
        assert abs(float(mc_p["P_reject_fluke_99CL_given_H1_mc"]) - float(mc_p["P_reject_fluke_99CL_given_H1_exact"])) < 5e-3
    return {
        "t4_p5_rej99": p5["P_reject_fluke_99CL_given_H1"],
        "t4_I2_err": cert["max_mp85_quad_vs_ftc_err"],
        "t4_q2_0p25_var": r_low["aligned_E_variance_frac"],
    }


def verify_t5(t5: dict) -> dict:
    assert t5["source_count"] == 24
    assert len(t5["sources"]) == 24
    assert t5["catch_count"] == 7
    assert len(t5["catches"]) == 7
    assert {c["id"] for c in t5["catches"]} == {f"C{i}" for i in range(1, 8)}
    assert all(s["opened_tex"] is True for s in t5["sources"])
    by_c = {c["id"]: c for c in t5["catches"]}
    assert by_c["C1"]["verified_ratio"] == "1/T0"
    assert by_c["C2"]["verified_ratio_K2"] == "sqrt(2)"
    assert by_c["C3"]["verified_eq33_upsilon0"] is True
    return {"t5_sources": t5["source_count"], "t5_catches": t5["catch_count"]}


def check_hygiene(root: Path) -> tuple[int, int]:
    pyc_count = sum(1 for p in root.rglob("*") if p.suffix in {".pyc", ".pyo"} or p.name == "__pycache__")
    leak_hits = 0
    for p in root.rglob("*"):
        if ".git" in p.parts or "clean-clone" in p.parts or not p.is_file():
            continue
        if p.name == "check_all.py":
            continue
        if p.suffix in {".md", ".py", ".sh", ".json", ".jsonl", ".txt", ""}:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if LEAK_RE.search(txt):
                leak_hits += 1
    assert pyc_count == 0, f"PYC_COUNT={pyc_count}"
    assert leak_hits == 0, f"LEAK_HITS={leak_hits}"
    return pyc_count, leak_hits


def check_markdown_math(root: Path) -> None:
    for md in [root / "proof.md", root / "README.md", root / "log.md"]:
        if not md.exists():
            continue
        txt = md.read_text(encoding="utf-8")
        stripped = re.sub(r"```.*?```", "", txt, flags=re.S)
        stripped = re.sub(r"`[^`]*`", "", stripped)
        n_dd = len(re.findall(r"\$\$", stripped))
        assert n_dd % 2 == 0, f"Unbalanced $$ in {md.name}: {n_dd}"
        no_dd = stripped.replace("$$", "")
        n_d = len(re.findall(r"(?<!\\)\$", no_dd))
        assert n_d % 2 == 0, f"Unbalanced $ in {md.name}: {n_d}"


def check_manifest(root: Path) -> None:
    mp_path = root / "manifest.json"
    if not mp_path.exists():
        return
    man = json.loads(mp_path.read_text())
    assert man["problem"] == "PC-000125"
    for rel, meta in man["files"].items():
        fp = root / rel
        assert fp.is_file(), f"Missing manifest file: {rel}"
        raw = fp.read_bytes()
        assert len(raw) == meta["bytes"], f"Size mismatch: {rel}"
        assert hashlib.sha256(raw).hexdigest() == meta["sha256"], f"SHA mismatch: {rel}"


def run_tamper_suite(bundle: dict) -> str:
    cases = [
        ("T01_quad_pdf_corrupt", lambda b: b["t1"]["quadrupole_exact_law"].__setitem__("pdf_formula", "27*(1-x^2)/(3+x^2)^2")),
        ("T02_quad_E_x_corrupt", lambda b: b["t1"]["quadrupole_exact_law"].__setitem__("E_x_sympy", "8 - 5*sqrt(3)")),
        ("T03_quad_E_L2_corrupt", lambda b: b["t1"]["quadrupole_exact_law"].__setitem__("E_L2_sympy", "18/5")),
        ("T04_quad_Var_L2_corrupt", lambda b: b["t1"]["quadrupole_exact_law"].__setitem__("Var_L2_val", "0.0999")),
        ("T05_l3_tetra_corrupt", lambda b: b["t1"]["power_tensor_and_octopole_extrema"].__setitem__("l3_tetrahedral_xyz_evals", ["3", "4", "5"])),
        ("T06_dq_coeff_corrupt", lambda b: b["t1"]["kinetic_doppler_quadrupole"].__setitem__("D2_DQ_coeff_exact", "16/74")),
        ("T07_smhw_norm_corrupt", lambda b: b["t2"]["smhw_exact_certificates"].__setitem__("normalization_formula", "R*sqrt(1+R^2)")),
        ("T08_th_max_corrupt", lambda b: b["t2"]["filter_mismatch_exact_compensated_void"].__setitem__("tophat_max_rho_val", "0.950000")),
        ("T09_th_2R_corrupt", lambda b: b["t2"]["filter_mismatch_exact_compensated_void"].__setitem__("tophat_at_R2R_val", "0.800000")),
        ("T10_gauss_max_corrupt", lambda b: b["t2"]["filter_mismatch_exact_compensated_void"].__setitem__("gauss_max_rho_exact", "sqrt(3)/2")),
        ("T11_gkf_L2_corrupt", lambda b: b["t2"]["gkf_spherical_formula"].__setitem__("L2_over_2pi_32_exact", "2/pi")),
        ("T12_jcs23_Mcrit_corrupt", lambda b: b["t2"]["look_elsewhere_sidak"][-1].__setitem__("M_eff_for_p_global_0p05", "100.0")),
        ("T13_tau_err_corrupt", lambda b: b["t3"]["background_arb80"].__setitem__("max_tau_hyp_rel_err", "1e-10")),
        ("T14_nad14_ISW_corrupt", lambda b: b["t3"]["supervoid_isw_rs_lensing_table"][0].__setitem__("dT_ISW_uK", "-150.0")),
        ("T15_nad14_RS_ratio_corrupt", lambda b: b["t3"]["supervoid_isw_rs_lensing_table"][0].__setitem__("RS_over_ISW", "10.0")),
        ("T16_texture_C1_corrupt", lambda b: b["t3"]["cosmic_texture_certificates"].__setitem__("alpha_C0_and_C1_match_at_theta_star", False)),
        ("T17_kl_formula_corrupt", lambda b: b["t4"]["exact_neyman_pearson_formulas"].__setitem__("KL_divergence", "SNR^2")),
        ("T18_p5_rej99_corrupt", lambda b: b["t4"]["cold_spot_fluke_rejection_table"][4].__setitem__("P_reject_fluke_99CL_given_H1", "0.500000")),
        ("T19_I2_ls_corrupt", lambda b: b["t4"]["lb26_I_l_2_antiderivative_cert"].__setitem__("verified_multipoles", [2, 3, 4])),
        ("T20_source_count_corrupt", lambda b: b["t5"].__setitem__("source_count", 23)),
    ]
    rejected = 0
    for name, mutate in cases:
        mut = copy.deepcopy(bundle)
        mutate(mut)
        caught = False
        try:
            verify_t1(mut["t1"])
            verify_t2(mut["t2"])
            verify_t3(mut["t3"])
            verify_t4(mut["t4"])
            verify_t5(mut["t5"])
        except Exception:
            caught = True
        if not caught:
            raise AssertionError(f"Tamper test NOT rejected: {name}")
        rejected += 1
    return f"{rejected}/{len(cases)}"


def main() -> None:
    bundle = load_bundle(ROOT)
    r1 = verify_t1(bundle["t1"])
    r2 = verify_t2(bundle["t2"])
    r3 = verify_t3(bundle["t3"])
    r4 = verify_t4(bundle["t4"])
    r5 = verify_t5(bundle["t5"])
    pyc_count, leak_hits = check_hygiene(ROOT)
    check_markdown_math(ROOT)
    check_manifest(ROOT)
    tamper = run_tamper_suite(bundle)

    summary = {
        "problem": "PC-000125",
        "claim_type": "partial_result",
        "tamper_tests_rejected": tamper,
        "pyc_count": pyc_count,
        "leak_hits": leak_hits,
        **r1,
        **r2,
        **r3,
        **r4,
        **r5,
    }
    print("PC-125 VERIFICATION PASSED")
    print(f"TAMPER_TESTS_REJECTED={tamper}")
    print(f"PYC_COUNT={pyc_count}")
    print(f"LEAK_HITS={leak_hits}")
    print("SUMMARY_JSON=" + json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
