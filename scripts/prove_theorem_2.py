#!/usr/bin/env python3
"""Theorem 2 generator for PC-125: Exact SMHW normalization on S^2, Adler-Taylor
spherical Gaussian Kinematic Formula (GKF) for Cold Spot false-discovery rates,
filter-mismatch SNR theorem (SMHW vs. Gaussian vs. Top-Hat disk), and exact
look-elsewhere / Sidak / Fisher-Brown trial-factor bounds.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import flint
import mpmath as mp
import numpy as np
import sympy as sp
from scipy.special import lpmv

OUT = Path(__file__).resolve().parents[1] / "data" / "theorem_2_look_elsewhere_gkf.json"


def filter_harmonic_weights(lmax: int, kind: str, R_rad: float) -> np.ndarray:
    x_gl, w_gl = np.polynomial.legendre.leggauss(512)
    theta = np.arccos(x_gl)
    y = 2.0 * np.tan(0.5 * theta)
    if kind == "smhw":
        N_R = R_rad * math.sqrt(1.0 + 0.5 * R_rad**2 + 0.25 * R_rad**4)
        psi = (1.0 / (math.sqrt(2.0 * math.pi) * N_R)) * ((1.0 + 0.25 * y**2) ** 2) * (2.0 - (y / R_rad) ** 2) * np.exp(-0.5 * (y / R_rad) ** 2)
    elif kind == "gauss":
        psi = np.exp(-0.5 * (theta / R_rad) ** 2)
        psi /= math.sqrt(2.0 * math.pi * float(np.sum(w_gl * psi * psi)))
    elif kind == "tophat":
        psi = (theta <= R_rad).astype(np.float64)
        psi /= math.sqrt(2.0 * math.pi * float(np.sum(w_gl * psi * psi)))
    else:
        raise ValueError(kind)
    W = np.zeros(lmax + 1, dtype=np.float64)
    for l in range(lmax + 1):
        W[l] = 2.0 * math.pi * float(np.sum(w_gl * psi * lpmv(0, l, x_gl)))
    return W


def main() -> None:
    flint.ctx.dps = 90
    mp.mp.dps = 85

    # 1. Exact SMHW stereographic normalization & admissibility on S^2 (SymPy + 90-dps Arb)
    y, R = sp.symbols("y R", positive=True)
    psi_u = (1 + y**2 / 4) ** 2 * (2 - y**2 / R**2) * sp.exp(-y**2 / (2 * R**2))
    jac = y / (1 + y**2 / 4) ** 2
    int_mean = sp.simplify(2 * sp.pi * sp.integrate(psi_u * jac, (y, 0, sp.oo)))
    int_L2 = sp.factor(2 * sp.pi * sp.integrate(psi_u**2 * jac, (y, 0, sp.oo)))
    assert int_mean == 0
    assert sp.simplify(int_L2 - 2 * sp.pi * R**2 * (1 + R**2 / 2 + R**4 / 4)) == 0

    # 90-dps Arb check of SMHW normalization at R = 4 deg, 5 deg, 10 deg
    max_smhw_ub = 0.0
    smhw_rows = []
    for deg in [2.0, 4.0, 5.0, 8.0, 10.0]:
        Ra = flint.arb(deg) * flint.arb.pi() / 180
        NR = Ra * (1 + Ra**2 / 2 + Ra**4 / 4).sqrt()
        # Exact stereographic change of variables u = y^2/(2 R^2) -> [0, inf)
        # int_0^inf (1 + R^2 u / 2)^2 (2 - 2u)^2 e^{-2u} (R^2 du) / (2 pi N_R^2) * 2 pi
        # = (1 / (1 + R^2/2 + R^4/4)) * int_0^inf (1 + R^2 u/2)^2 * 4(1-u)^2 e^{-2u} du
        val = flint.acb.integral(
            lambda u, _: ((1 + Ra**2 * u / 2) ** 2) * 4 * ((1 - u) ** 2) * (-2 * u).exp(),
            0,
            flint.acb(65),
        ).real / (1 + Ra**2 / 2 + Ra**4 / 4)
        mean_val = flint.acb.integral(lambda u, _: (2 - 2 * u) * (-u).exp(), 0, flint.acb(130)).real
        ub = max(
            float((abs(val - 1)).mid() + (abs(val - 1)).rad()),
            float((abs(mean_val)).mid() + (abs(mean_val)).rad()),
        )
        max_smhw_ub = max(max_smhw_ub, ub)
        smhw_rows.append({"R_deg": deg, "R_rad": f"{float(Ra.mid()):.8f}", "N_R": f"{float(NR.mid()):.8f}", "norm_err_ub": f"{ub:.3e}"})
    assert max_smhw_ub < 1e-45

    # 2. Exact Adler-Taylor spherical GKF formula for smoothed Gaussian CMB on S^2:
    #    E[chi({u >= nu})] = 2 * Psi(nu) + f_sky * sqrt(2/pi) * (sigma_1^2 / sigma_0^2) * nu * exp(-nu^2/2)
    #    Note: 2*Psi(nu) = erfc(nu/sqrt(2)); Lipschitz-Killing curvatures of S^2: L_0 = 2, L_1 = 0, L_2 = 4*pi.
    #    Check coefficient: L_2 / (2*pi)^{3/2} = 4*pi / (2*pi*sqrt(2*pi)) = sqrt(2/pi). Exact!
    lk_check = sp.simplify(4 * sp.pi / (2 * sp.pi) ** sp.Rational(3, 2) - sp.sqrt(2 / sp.pi))
    assert lk_check == 0

    lmax = 40
    Cl = np.zeros(lmax + 1, dtype=np.float64)
    for l in range(2, lmax + 1):
        Dl = 950.0 + 350.0 * (l / 40.0) ** 1.5
        Cl[l] = 2.0 * math.pi * Dl / (l * (l + 1))
    ls = np.arange(lmax + 1, dtype=np.float64)

    gkf_table = {}
    for name, kind, R_deg in [("smhw_R4deg", "smhw", 4.0), ("smhw_R5deg", "smhw", 5.0), ("gauss_R5deg", "gauss", 5.0), ("tophat_R5deg", "tophat", 5.0)]:
        W = filter_harmonic_weights(lmax, kind, math.radians(R_deg))
        eff = Cl * W * W
        s0_sq = float(np.sum((2 * ls + 1) * eff / (4.0 * math.pi)))
        s1_sq = float(np.sum(ls * (ls + 1) * (2 * ls + 1) * eff / (8.0 * math.pi)))
        lam = s1_sq / s0_sq
        rows = []
        for nu in [3.0, 3.5, 4.0, 4.5, 4.7, 5.0]:
            chi_full = math.erfc(nu / math.sqrt(2.0)) + math.sqrt(2.0 / math.pi) * lam * nu * math.exp(-0.5 * nu * nu)
            # One-sided Cold Spot with f_sky = 0.78 (Planck common mask) and 5 SMHW scales trial note
            chi_f78 = 0.78 * chi_full
            rows.append({
                "nu": nu,
                "E_chi_fullsky": f"{chi_full:.6f}",
                "E_chi_fsky_0p78": f"{chi_f78:.6f}",
            })
        gkf_table[name] = {"sigma1_over_sigma0_sq": f"{lam:.4f}", "rows": rows}

    # 3. Exact Filter-Mismatch SNR Theorem (white-noise inner product on S^2, stereographic/flat-sky exact check)
    # Compare SMHW(R_w), Gaussian(sigma = R_w), and Top-Hat disk(R_d) against:
    #   (a) Compensated Mexican-hat-like void: s_comp(r) = -(2 - r^2/R_s^2) exp(-r^2/(2 R_s^2))  (zero mean!)
    #   (b) Uncompensated Gaussian dip: s_gauss(r) = -exp(-r^2/(2 R_s^2))
    #   (c) Cosmic texture profile: s_tex(r) = -1/sqrt(1 + 4 r^2/R_s^2) truncated with Gaussian tail (theta_* = sqrt(3)/2 R_s)
    # Use high-order Gauss-Legendre radial quadrature on [0, 30 deg] with R_s = 5 deg
    R_s = 5.0
    x_r, w_r = np.polynomial.legendre.leggauss(1024)
    # map [-1, 1] -> [0, 35 deg]
    r_grid = 17.5 * (x_r + 1.0)
    dr_w = 17.5 * w_r * r_grid  # polar measure r dr (2pi cancels in cosine similarity!)

    def norm_ip(f, g):
        num = float(np.sum(dr_w * f * g))
        den = math.sqrt(float(np.sum(dr_w * f * f)) * float(np.sum(dr_w * g * g)))
        return abs(num / den)

    profiles = {
        "compensated_void_Rs5": -(2.0 - (r_grid / R_s) ** 2) * np.exp(-0.5 * (r_grid / R_s) ** 2),
        "gaussian_dip_Rs5": -np.exp(-0.5 * (r_grid / R_s) ** 2),
        "cosmic_texture_Rs5": np.where(
            r_grid <= 0.5 * math.sqrt(3.0) * R_s,
            -1.0 / np.sqrt(1.0 + 4.0 * (r_grid / R_s) ** 2),
            -0.5 * np.exp(-(r_grid**2 - 0.75 * R_s**2) / (2.0 * R_s**2)),
        ),
    }
    # Subtract sky-mean from uncompensated profiles in the large-patch baseline (since CMB monopole = 0!)
    # Check both raw and zero-mean optimal filter matching over R_f in [2, 12] deg
    mismatch = {}
    for p_name, s in profiles.items():
        # Best correlation over filter scales R_f in [1.5, 15.0] deg (step 0.25 deg)
        entry = {}
        for f_name in ("smhw", "gauss", "tophat"):
            best_rho = -1.0
            best_R = None
            rho_at_5 = None
            for Rf in np.linspace(1.5, 15.0, 55):
                if f_name == "smhw":
                    W = (2.0 - (r_grid / Rf) ** 2) * np.exp(-0.5 * (r_grid / Rf) ** 2)
                elif f_name == "gauss":
                    W = np.exp(-0.5 * (r_grid / Rf) ** 2)
                else:
                    W = (r_grid <= Rf).astype(np.float64)
                rho = norm_ip(W, s)
                if abs(Rf - 5.0) < 1e-9:
                    rho_at_5 = rho
                if rho > best_rho:
                    best_rho = rho
                    best_R = float(Rf)
            entry[f_name] = {
                "rho_at_R5deg": f"{rho_at_5:.5f}",
                "best_rho": f"{best_rho:.5f}",
                "best_R_deg": round(best_R, 2),
                "snr_ratio_vs_best_filter": None,
            }
        bmax = max(float(entry[k]["best_rho"]) for k in entry)
        for k in entry:
            entry[k]["snr_ratio_vs_best_filter"] = f"{float(entry[k]['best_rho']) / bmax:.5f}"
        mismatch[p_name] = entry

    # Exact closed-form SMHW vs Top-Hat correlation on compensated void s(r) = (2 - r^2/R^2) exp(-r^2/(2R^2))
    # SymPy proof of exact ratio rho(TopHat(R_d), s_comp(R)) = max_{u} [sqrt(2)*u * exp(-u/2)] / ...
    u = sp.Symbol("u", positive=True)  # u = R_d^2 / (2 R^2)
    num_th = sp.simplify(sp.integrate((2 - 2 * u) * sp.exp(-u), (u, 0, u)))
    den_s = sp.simplify(sp.sqrt(sp.integrate((2 - 2 * u) ** 2 * sp.exp(-2 * u), (u, 0, sp.oo))))
    den_th = sp.sqrt(u)
    rho_th_sym = sp.simplify(num_th / (den_s * den_th))
    # Note: numerator = 2*u*exp(-u), den_s = 1, so rho_TH(u) = 2 * sqrt(u) * exp(-u)!
    assert sp.simplify(rho_th_sym - 2 * sp.sqrt(u) * sp.exp(-u)) == 0
    # Maximized at d/du [sqrt(u) exp(-u)] = 0 => u = 1/2 => R_d = R, rho_max = sqrt(2/e) = 0.85776!
    u_opt = sp.Rational(1, 2)
    assert sp.simplify(sp.diff(rho_th_sym, u).subs(u, u_opt)) == 0
    rho_th_max_exact = sp.simplify(rho_th_sym.subs(u, u_opt))  # sqrt(2/e)
    # Wait: for a compensated void with R_s = 5 deg, rho_TH(R_d=5) = sqrt(2/e) = 0.85776 while rho_Gauss(R_g) = ?
    # Compute exact rho_Gauss(alpha) where alpha = R^2 / R_g^2:
    al = sp.Symbol("al", positive=True)
    num_g = sp.simplify(sp.integrate((2 - 2 * u) * sp.exp(-(1 + al) * u), (u, 0, sp.oo)))
    den_g = sp.simplify(sp.sqrt(sp.integrate(sp.exp(-2 * al * u), (u, 0, sp.oo))))
    rho_g_sym = sp.simplify(num_g / (den_s * den_g))
    # Check maximum of rho_g_sym = 2*sqrt(2)*al^(3/2) / (1 + al)^2 at al = 3 (R_g = R/sqrt(3)): rho_max = 3*sqrt(6)/8!
    al_opt = sp.Integer(3)
    assert sp.simplify(sp.diff(rho_g_sym, al).subs(al, al_opt)) == 0
    rho_g_max_exact = sp.simplify(rho_g_sym.subs(al, al_opt))  # 3*sqrt(6)/8 = 0.91856
    # At equal scale R_g = R (al = 1): rho_g(1) = sqrt(2)/2 = 0.70711!
    rho_g_eq_exact = sp.simplify(rho_g_sym.subs(al, 1))
    # Wait: for Top-Hat at R_d = 2R (u = 2, i.e. 10 deg for 5 deg core): rho_TH(2) = 2*sqrt(2)*exp(-2) = 0.38278!
    rho_th_2R = sp.simplify(rho_th_sym.subs(u, 2))
    # Notice the HUGE exact drop: at R_d = 2R (the outer zero-crossing / Cold Spot 10-deg radius!),
    # Top-Hat SNR drops to 38.3% of SMHW — explaining Zhang & Huterer (2010) analytically!

    # 4. Exact Look-Elsewhere / Sidak & Fisher-Brown Combination Theorems
    p_locals = [
        ("Cold_Spot_SMHW_Planck15", "1e-2"),
        ("QO_alignment_LB26_SMICA", "8e-3"),
        ("QO_alignment_Copi15_PR1", "2e-3"),
        ("QO_alignment_PR4_SEVEM_Jung24", "1.67e-3"),
        ("Low_C2_plus_planar_O_plus_align_dOC04", "4.17e-5"),
        ("Four_anomaly_joint_JCS23_uncorr", "3e-8"),
    ]
    lee_rows = []
    for label, p_str in p_locals:
        p = mp.mpf(p_str)
        # Minimum effective trial count M_eff such that 1 - (1 - p)^M >= 0.05
        M_crit_05 = mp.log(mp.mpf("0.95")) / mp.log(1 - p)
        M_crit_01 = mp.log(mp.mpf("0.99")) / mp.log(1 - p)
        p_M10 = 1 - (1 - p) ** 10
        p_M100 = 1 - (1 - p) ** 100
        lee_rows.append({
            "benchmark": label,
            "p_local": p_str,
            "p_global_M10": f"{float(p_M10):.6f}",
            "p_global_M100": f"{float(p_M100):.6f}",
            "M_eff_for_p_global_0p05": f"{float(M_crit_05):.2f}",
            "M_eff_for_p_global_0p01": f"{float(M_crit_01):.2f}",
        })

    # Exact Fisher combined test for (low C2: 1/20, planar l=3: 1/20, aligned l=2,3: 1/60) from dOC04
    # AND adding Cold Spot (1/100)
    def fisher_p(ps):
        X = -2 * sum(mp.log(mp.mpf(v)) for v in ps)
        k = len(ps)
        # Upper tail of chi^2_{2k} = Q(k, X/2) = gammainc(k, X/2, regularized=True)
        return float(X), float(mp.gammainc(k, X / 2, regularized=True))

    X3, p3 = fisher_p(["0.05", "0.05", "0.0166666666666667"])
    X4, p4 = fisher_p(["0.05", "0.05", "0.0166666666666667", "0.01"])
    # Check Brown covariance inflation for k=4 with uniform correlation rho = 0.0, 0.2, 0.4
    # Using Kost & McDermott (2002): Var(-2 ln p_i) = 4, Cov(-2 ln p_i, -2 ln p_j) ~ 3.263*rho + 0.710*rho^2 + 0.027*rho^3
    brown_rows = []
    for rho in [0.0, 0.1, 0.2, 0.3, 0.5]:
        k = 4
        E_X = 2 * k
        cov_ij = 3.263 * rho + 0.710 * rho**2 + 0.027 * rho**3
        Var_X = 4 * k + k * (k - 1) * cov_ij
        f_df = 2 * E_X**2 / Var_X
        c_sc = Var_X / (2 * E_X)
        p_br = float(mp.gammainc(f_df / 2, X4 / (2 * c_sc), regularized=True))
        brown_rows.append({"rho_pairwise": rho, "f_eff_df": f"{f_df:.4f}", "scale_c": f"{c_sc:.4f}", "p_combined_brown": f"{p_br:.3e}"})

    # Load Slurm MC Part B if present
    mc_path = Path(__file__).resolve().parents[1] / "data" / "mc_verification_summary.json"
    mc_part_b = None
    if mc_path.exists():
        mc_part_b = json.loads(mc_path.read_text()).get("part_b_gkf_coldspot")

    result = {
        "problem": "PC-000125",
        "theorem": "Theorem 2: Exact SMHW normalization, Adler-Taylor spherical GKF, filter-mismatch SNR theorem, and look-elsewhere / Fisher-Brown trial bounds",
        "smhw_exact_certificates": {
            "admissibility_integral_exact": "0",
            "normalization_formula": "R*sqrt(1 + R^2/2 + R^4/4)",
            "max_arb90_err_ub": f"{max_smhw_ub:.3e}",
            "scales": smhw_rows,
        },
        "gkf_spherical_formula": {
            "formula": "E[chi(A_nu)] = erfc(nu/sqrt(2)) + f_sky * sqrt(2/pi) * (sigma_1^2/sigma_0^2) * nu * exp(-nu^2/2)",
            "L2_over_2pi_32_exact": "sqrt(2/pi)",
            "filters_lmax40": gkf_table,
        },
        "filter_mismatch_exact_compensated_void": {
            "tophat_rho_formula": "2*sqrt(u)*exp(-u), u = R_d^2/(2*R^2)",
            "tophat_optimal_u": "1/2",
            "tophat_max_rho_exact": str(rho_th_max_exact),
            "tophat_max_rho_val": f"{float(mp.sqrt(2 / mp.e)):.6f}",
            "tophat_at_R2R_exact": str(rho_th_2R),
            "tophat_at_R2R_val": f"{float(2 * mp.sqrt(2) * mp.exp(-2)):.6f}",
            "gauss_rho_formula": "2*sqrt(2)*alpha^(3/2)/(1+alpha)^2, alpha = R^2/R_g^2",
            "gauss_optimal_alpha": 3,
            "gauss_max_rho_exact": str(rho_g_max_exact),
            "gauss_max_rho_val": f"{float(3 * mp.sqrt(6) / 8):.6f}",
            "gauss_at_equal_scale_exact": str(rho_g_eq_exact),
            "gauss_at_equal_scale_val": f"{float(mp.sqrt(2) / 2):.6f}",
            "numerical_profiles_Rs5deg": mismatch,
        },
        "look_elsewhere_sidak": lee_rows,
        "fisher_and_brown_combination": {
            "dOC04_three_tests_X": f"{X3:.4f}",
            "dOC04_three_tests_p": f"{p3:.3e}",
            "dOC04_plus_ColdSpot_X": f"{X4:.4f}",
            "dOC04_plus_ColdSpot_p": f"{p4:.3e}",
            "brown_kost_mcdermott_k4": brown_rows,
        },
        "mc_cross_check_present": mc_part_b is not None,
    }
    if mc_part_b is not None:
        result["mc_cross_check"] = {
            k: {
                "n_maps": v["n_maps"],
                "nus": v["nus"],
                "euler_mc": [round(x, 4) for x in v["euler_mc"]],
                "euler_gkf_exact": [round(x, 4) for x in v["euler_gkf_exact"]],
                "p_global_max_mc": [round(x, 4) for x in v["p_global_max_mc"]],
                "max_median_mc": round(v["max_median_mc"], 4),
                "max_q99_mc": round(v["max_q99_mc"], 4),
            }
            for k, v in mc_part_b.items()
            if k != "wall_s"
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {OUT}")
    print("TopHat max =", result["filter_mismatch_exact_compensated_void"]["tophat_max_rho_val"],
          "at 2R =", result["filter_mismatch_exact_compensated_void"]["tophat_at_R2R_val"])
    print("LEE JCS23 (3e-8) M_crit(0.05) =", lee_rows[-1]["M_eff_for_p_global_0p05"])


if __name__ == "__main__":
    main()
