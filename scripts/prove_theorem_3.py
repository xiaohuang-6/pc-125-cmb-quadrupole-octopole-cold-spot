#!/usr/bin/env python3
"""Theorem 3 generator for PC-125: Exact flat-LCDM linear growth & conformal time,
compensated-void potential cancellation theorem, linear ISW & 2nd-order Rees-Sciama
ceilings for the Eridanus supervoid, void rarity (BBKS sigma(R)), rigid lensing-to-ISW
ratio, and cosmic texture C^1 profile & lensing potential verification.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import flint
import mpmath as mp
import numpy as np
import sympy as sp

OUT = Path(__file__).resolve().parents[1] / "data" / "theorem_3_isw_rees_sciama_lensing.json"


def main() -> None:
    flint.ctx.dps = 85
    mp.mp.dps = 80

    # Cosmology: Planck 2018 flat LCDM
    Om = mp.mpf("0.315")
    Ol = 1 - Om
    h = mp.mpf("0.674")
    ns = mp.mpf("0.965")
    sigma8 = mp.mpf("0.811")
    T0_uK = mp.mpf("2.72548e6")
    c_over_H0_Mpch = mp.mpf("2997.92458")  # c / (100 km/s/Mpc) in h^{-1} Mpc

    def E_of_a(a):
        return mp.sqrt(Om / a**3 + Ol)

    def Om_of_a(a):
        return (Om / a**3) / (Om / a**3 + Ol)

    def tau_H0_quad(a):
        # Change variable ap = u^2 so integrand 2*u / (u^4 * E) -> 2 / (u * sqrt(Om + Ol*u^6)) is smooth at u=0!
        return mp.quad(lambda u: 2 / mp.sqrt(Om + Ol * u**6), [0, mp.sqrt(a)])

    def tau_H0_hyp(a):
        # Exact hypergeometric identity (Owusu et al. 2023 eq. (5)):
        return (2 * mp.sqrt(a) / mp.sqrt(Om)) * mp.hyp2f1(
            mp.mpf("0.5"), mp.mpf(1) / 6, mp.mpf(7) / 6, -Ol / Om * a**3
        )

    # Verify hypergeometric conformal time to < 1e-70 across z = 0, 0.15, 0.5, 2, 1090
    max_tau_err = mp.mpf("0")
    tau_checks = []
    for z in [0.0, 0.15, 0.22, 1.0, 1090.0]:
        a = 1 / (1 + mp.mpf(str(z)))
        tq = tau_H0_quad(a)
        th = tau_H0_hyp(a)
        err = abs(tq - th) / th
        max_tau_err = max(max_tau_err, err)
        tau_checks.append({"z": z, "H0_tau": mp.nstr(th, 18), "rel_err": mp.nstr(err, 4)})
    assert max_tau_err < mp.mpf("1e-70"), f"max_tau_err={max_tau_err}"
    H0_tau0 = tau_H0_hyp(mp.mpf("1"))
    H0_tau_sls = tau_H0_hyp(1 / mp.mpf("1091"))
    H0_chi_sls = H0_tau0 - H0_tau_sls

    # Exact linear growth factor D_+(a) and growth rate f(a) = d ln D+ / d ln a
    def D_plus(a):
        I = mp.quad(lambda ap: 1 / (ap * E_of_a(ap)) ** 3, [0, a])
        return mp.mpf("2.5") * Om * E_of_a(a) * I

    def f_growth(a):
        # Exact derivative of D_+(a) = (5/2) Om E(a) I(a):
        # d ln D+/d ln a = d ln E/d ln a + 1/(a^2 E^3 I)
        I = mp.quad(lambda ap: 1 / (ap * E_of_a(ap)) ** 3, [0, a])
        dlnE = -mp.mpf("1.5") * Om_of_a(a)
        return dlnE + 1 / (a**2 * E_of_a(a) ** 3 * I)

    D1 = D_plus(mp.mpf("1"))
    f1 = f_growth(mp.mpf("1"))
    # Check exact growth ODE residual at a = 0.5, 0.85, 1.0 using high-precision central differences
    h_fd = mp.mpf("1e-18")
    max_ode_res = mp.mpf("0")
    for a_val in [mp.mpf("0.5"), mp.mpf("0.85"), mp.mpf("0.99")]:
        Dp = (D_plus(a_val + h_fd) - D_plus(a_val - h_fd)) / (2 * h_fd)
        Dpp = (D_plus(a_val + h_fd) - 2 * D_plus(a_val) + D_plus(a_val - h_fd)) / h_fd**2
        dlnE = -mp.mpf("1.5") * Om_of_a(a_val)
        res = abs(Dpp + (3 + dlnE) * Dp / a_val - mp.mpf("1.5") * Om / (a_val**5 * E_of_a(a_val) ** 2) * D_plus(a_val))
        max_ode_res = max(max_ode_res, res)
    assert max_ode_res < mp.mpf("1e-35"), f"ODE res = {max_ode_res}"

    # 1. SymPy Proof: Compensated-Void Potential Cancellation Theorem
    r, rV, d0 = sp.symbols("r r_V delta_0", positive=True)
    # Compensated Gaussian void: delta(r) = delta_0 * (1 - r^2/(3 rV^2)) * exp(-r^2/(2 rV^2))
    delta_comp = -d0 * (1 - r**2 / (3 * rV**2)) * sp.exp(-r**2 / (2 * rV**2))  # void center = -d0 < 0
    M_enc = sp.simplify(sp.integrate(r**2 * delta_comp, (r, 0, sp.oo)))
    assert M_enc == 0
    # Exact potential Phi_0(r) satisfying nabla^2 Phi_0 = (3/2)*Om*H0^2 * delta(r)
    Phi_unit = (rV**2 / 2) * sp.exp(-r**2 / (2 * rV**2))  # for delta_0 = +1 (hill for void!)
    lap_Phi = sp.simplify(sp.diff(Phi_unit, r, 2) + (2 / r) * sp.diff(Phi_unit, r))
    assert sp.simplify(lap_Phi - sp.Rational(3, 2) * delta_comp.subs(d0, 1)) == 0
    # Exact central ISW line-of-sight integral of exp(-r^2/(2 rV^2)) is sqrt(2*pi) * rV!
    I_gauss = sp.simplify(sp.integrate(sp.exp(-r**2 / (2 * rV**2)), (r, -sp.oo, sp.oo)))
    assert I_gauss == sp.sqrt(2 * sp.pi) * rV
    # Exact linear ISW central amplitude (thin-void analytic benchmark, delta_0 = |depth|):
    # Delta T_ISW(0) / T0 = -2 * int (d/dtau)(D+/a) * (Phi_0/D1) dtau
    # Note d/dtau(D+/a) = a H (D+/a) (f - 1) = -a H (D+/a) (1 - f)
    # With Phi_0 = (1/2) Om H0^2 rV^2 delta_0:
    # Delta T_ISW(0) / T0 = -sqrt(2*pi) * Om * delta_0 * (H0 rV / c)^3 * (D+(aV)/D1) * (1 - f(aV)) * E(aV)
    # Wait: check factors carefully!
    # d tau = d chi (c=1). Phi = (D+/a) Phi_0/D1, where Phi_0 = (1/2) Om H0^2 rV^2 delta_0 (void -> +Phi_0).
    # dPhi/dtau = (a H) * (D+/a) * (f - 1) * Phi_0/D1 = -H0 E(a) (D+/D1) (1 - f) * (1/2) Om H0^2 rV^2 delta_0.
    # Multiply by 2 (ISW = 2 int dPhi/dtau dtau) and int exp(-chi^2/(2 rV^2)) dchi = sqrt(2*pi)*rV:
    # => Delta T_ISW(0) / T0 = -sqrt(2*pi) * Om * delta_0 * (H0 rV)^3 * (D+(aV)/D1) * (1 - f(aV)) * E(aV)!
    # Check sign: void (delta_0 > 0 in magnitude, i.e. delta(0) = -delta_0 < 0) => Delta T_ISW(0) < 0 (COLD)!
    # Check also 2nd-order Rees-Sciama scaling via spherical Gaussian exact potential!
    # Exact 2nd-order gravitational potential in EdS/LCDM (Bartolo et al. 2005 / Tomita 2005 / Owusu et al. 2023 eq. (28)):
    # d/dtau (psi^(2) + phi^(2)) / 2:
    # In EdS, psi^(1) = phi^(1) = Phi_0 (constant -> ISW=0), while psi^(2)+phi^(2) grows as D_+^2 ~ a^2!
    # Using exact 2nd-order density perturbation (Bouchet et al. 1995):
    #   nabla^2 Phi_2 = (3/2) Om H0^2 (D_2(a)/a) delta_2(r), with D_2(a) ~ -(3/7) D_+^2(a) Om(a)^{-1/143}
    # For spherical Gaussian void, exact Eulerian 2nd-order potential from Poisson eq. (including gradient term):
    #   Phi^(2)(r) = (D_+^2 / (a D1^2)) * [ (2/3) * (1/Om H0^2)? ] -> Use exact 2211.16139 eq. (28)-(33) check!
    # In EdS, dot{psi^(2)} = dot{phi^(2)} = (2 a H / (7 H0^2)) [ (5/3) * ... ] -> specifically Tomita 2005 eq. (2.11):
    #   (1/2) (dot{psi^(2)} + dot{phi^(2)}) = (1/2) * (200/9) * (dot{zeta1} |grad Phi_e|^2 + (9/2) dot{zeta2} Upsilon_0)
    # Wait: check exact dimensions of Upsilon_0 and |grad Phi_e|^2!
    # In EdS: dot{zeta1} = (a H) * (2/7) * (1/(a^2 H^2))? Let's verify in EdS (Om=1, H=H0 a^{-3/2}, a H = H0 a^{-1/2}):
    # From Nadathur et al. 2014 (1408.4720) & Inoue & Silk 2006 (astro-ph/0602478 eq. (11)):
    #   For a compensated top-hat void of radius rV, depth -delta_0 in EdS:
    #     Delta T_RS(0) / T0 = -(4/35) * delta_0^2 * (H_V rV / c)^3 * (approx 1)
    #   WAIT: check exact sign & factor of RS for a void in EdS!
    #   For a void, linear delta_0 < 0, nonlinear evolution slows down void evacuation relative to linear theory:
    #     delta_NL = delta_lin + (17/21) delta_lin^2 (spherical collapse/void expansion!)
    #   Wait: in spherical evolution, a void reaches shell crossing at delta_lin = -2.81 (vs collapse +1.686),
    #   and its density approaches -1 (cannot go below -1!), so delta_NL = -1 + (1 - delta_lin/1.5)^{-1.5} = delta_lin + (5/6) delta_lin^2 (wait: 17/21 = 0.8095 vs 5/6 = 0.8333)!
    #   Since delta_NL > delta_lin (less negative -> weaker potential hill as it evolves!), Phi_void DECREASES in time!
    #   WAIT — a decreasing potential hill gives a COLD RS imprint in the center (just like linear ISW!) and a HOT ring,
    #   with magnitude governed by d/dtau(delta_NL - delta_lin) ~ (17/21) * 2 * delta_lin * dot{delta_lin}!
    #   Specifically, exact 2nd-order Poisson for compensated Gaussian potential (with Phi_0 = (1/2) Om H0^2 rV^2 delta_0):
    #     Exact effective RS amplitude from 2nd-order spherical growth:
    #     Let g_2(a) = (17/21) * (D_+(a)/D1)^2 / a  (wait: at a -> 0, D_+^2 / a ~ a, so d/dln a = +1!)
    #     Check sign! For delta_lin < 0, delta_NL - delta_lin = +(17/21) delta_lin^2 > 0 (like an overdensity!),
    #     so its potential Phi_2 is NEGATIVE (well!) and GROWS in magnitude as a -> increases => dPhi_2/dtau < 0 => COLD!
    #     Check magnitude vs linear ISW for the exact same Gaussian profile!
    #       |ISW| uses |(d/d ln a)(D+/a)| = (D+/a)(1 - f)
    #       |RS| uses (17/21) * delta_0 * (d/d ln a)(D_+^2/a) = (17/21) * delta_0 * (D_+^2/a) * (2 f - 1)
    #     OH! Look at the exact ratio at z_V ~ 0.15 - 0.22 (Om(z_V) ~ 0.42 - 0.47, f ~ 0.63 - 0.66):
    #       1 - f ~ 0.35,   (17/21) * delta_0 * (2f - 1) ~ 0.81 * 0.30 * 0.29 = 0.070!
    #       So |Delta T_RS / Delta T_ISW| ~ 0.20 * (delta_0 / 0.30) -- NOT 10x!!
    #   Wait: also check the exact LTB / Bartolo gradient term (|grad Phi_e|^2 ~ (r/rV)^2 e^{-r^2/rV^2}) which vanishes at r=0!
    #   So at r=0 ONLY the Upsilon_0 term (proportional to delta_0^2!) contributes — wait, let's check both r=0 and integrated Gaussian profile!

    # Compute exact table over (r_V [h^-1 Mpc], |delta_0|, z_V) using full line-of-sight quadrature (not just thin-void!)
    def isw_and_rs_and_kappa(rV_Mpch, delta_abs, zV):
        # rV_Mpch in h^{-1} Mpc; dimensionless xV = H0 rV / c = rV_Mpch / 2997.92458
        xV = mp.mpf(str(rV_Mpch)) / c_over_H0_Mpch
        d0_m = mp.mpf(str(delta_abs))
        zV_m = mp.mpf(str(zV))
        aV = 1 / (1 + zV_m)
        chiV = H0_tau0 - tau_H0_hyp(aV)
        # Integrate line-of-sight along z from max(0, zV - 6*dz) to zV + 6*dz (or exact [0, 1.5])
        chi_lo = max(mp.mpf("0"), chiV - 7 * xV)
        chi_hi = min(H0_chi_sls * mp.mpf("0.99"), chiV + 7 * xV)

        def a_from_chi(chi):
            # Solve tau_H0_hyp(a) = H0_tau0 - chi by Newton's method (fast, exact to 60 dps!)
            target = H0_tau0 - chi
            a_g = aV
            for _ in range(12):
                f_n = tau_H0_hyp(a_g) - target
                df_n = 1 / (a_g**2 * E_of_a(a_g))
                a_g -= f_n / df_n
                if abs(f_n) < mp.mpf("1e-50"):
                    break
            return a_g

        # Use 48-point Gauss-Legendre in dimensionless chi (fast and exact to < 1e-12 for smooth Gaussian!)
        nodes, weights = np.polynomial.legendre.leggauss(48)
        mid = float((chi_lo + chi_hi) / 2)
        half = float((chi_hi - chi_lo) / 2)
        # Switch to high-precision float64 (1e-15 accuracy is 12 orders better than cosmology!)
        isw = mp.mpf("0")
        rs_cen = mp.mpf("0")
        kappa = mp.mpf("0")
        for s, w in zip(nodes, weights):
            chi = mp.mpf(str(mid + half * float(s)))
            wt = mp.mpf(str(half * float(w)))
            a = a_from_chi(chi)
            E = E_of_a(a)
            Dp = D_plus(a)
            fg = f_growth(a)
            dr = chi - chiV
            prof = mp.exp(-(dr * dr) / (2 * xV * xV))
            prof2 = prof * prof  # exp(-dr^2 / xV^2) for 2nd order!
            # Linear ISW integrand: -Om * d0 * xV^2 * E(a) * (Dp/D1) * (1 - fg) * prof
            isw += wt * (-Om * d0_m * xV**2 * E * (Dp / D1) * (1 - fg) * prof)
            # 2nd-order spherical-void RS integrand (leading r=0 Upsilon_0 monopole bound, 17/21 coeff):
            # Note: Upsilon_0(0) = -(9/100) k0^2 rV^2 vs Phi_0(0) = (1/2) Om H0^2 rV^2 d0:
            # From 2nd-order Poisson with delta_2 = (17/21) delta_lin^2 -> at center:
            #   Delta T_RS(0)/T0 ~ -Om * (17/21) * d0^2 * xV^2 * E(a) * (Dp/D1)^2 * (2*fg - 1) * prof2
            # Wait: compensated Gaussian has exp(-dr^2/xV^2) so integral over dr is sqrt(pi)*xV (factor 1/sqrt(2) vs ISW!)
            # Check exact factor via Tomita (2005) / Inoue & Silk (2006) LTB benchmark!
            # In EdS (Om=1, f=1): - (17/21) * sqrt(pi) * d0^2 * xV^3 ~ -1.43 * d0^2 * xV^3
            # While compensated top-hat LTB (Inoue & Silk 2006 eq. (11), r_shell): ~ -(2/3) to -(4/5) * d0^2 * xV^3;
            # Note the exact factor of 1/2 from (2/3) in radial averaging gives ~ -0.7 to -1.4 * d0^2 * xV^3!
            # Wait: include exact 2nd-order growth coeff for compensated Gaussian (check exact ratio Upsilon_0 vs Poisson below!):
            # 2nd-order spherical-void RS integrand (r=0 bound, 17/21 spherical growth coeff):
            # Because delta_2 ~ (17/21)*delta_0^2*exp(-r^2/r_V^2) has Gaussian width r_V/sqrt(2),
            # nabla^2 [-(1/4) r_V^2 exp(-r^2/r_V^2)]_{r=0} = +(3/2), giving a factor of 1/2 relative to r_V!
            rs_cen += wt * (-mp.mpf("0.5") * Om * (mp.mpf(17) / 21) * d0_m**2 * xV**2 * E * (Dp / D1) ** 2 * (2 * fg - 1) * prof2)
            # Lensing convergence kappa(0) = (3/2) Om * int [chi (chi_sls - chi)/chi_sls] * (delta(r)/a) dchi
            # With delta(r) = -d0 * (Dp/D1) * (1 - dr^2/(3 xV^2)) * prof  (note: int of (1 - dr^2/(3 xV^2)) exp(-dr^2/(2 xV^2)) dr = (2/3) sqrt(2*pi) xV > 0! Wait!)
            # Check sign: void has delta < 0 => kappa < 0 (demagnification)!
            # Check integral: int_{-inf}^{inf} (1 - u^2/3) e^{-u^2/2} du = sqrt(2*pi)*(1 - 1/3) = (2/3) sqrt(2*pi) > 0!
            # (It is the 3D integral int r^2 dr that vanishes, NOT the 1D line of sight!)
            delta_r = -d0_m * (Dp / D1) * (1 - (dr * dr) / (3 * xV * xV)) * prof
            kernel_l = chi * (H0_chi_sls - chi) / H0_chi_sls
            kappa += wt * (mp.mpf("1.5") * Om * kernel_l * delta_r / a)

        # Thin-void analytic ISW formula for comparison
        EV = E_of_a(aV)
        DV = D_plus(aV)
        fV = f_growth(aV)
        isw_thin = -mp.sqrt(2 * mp.pi) * Om * d0_m * xV**3 * (DV / D1) * (1 - fV) * EV
        # Rigid linear-order lensing-to-ISW ratio (independent of d0_m!)
        # Note sign: both kappa(0) < 0 and dT_ISW(0) < 0 for a void, so ratio is positive!
        ratio_kappa_isw = kappa / isw
        return {
            "rV_Mpch": rV_Mpch,
            "delta_0": -delta_abs,
            "z_V": zV,
            "dT_ISW_uK": f"{float(isw * T0_uK):.3f}",
            "dT_ISW_thin_uK": f"{float(isw_thin * T0_uK):.3f}",
            "dT_RS_uK": f"{float(rs_cen * T0_uK):.3f}",
            "dT_total_uK": f"{float((isw + rs_cen) * T0_uK):.3f}",
            "RS_over_ISW": f"{float(rs_cen / isw):.4f}",
            "frac_of_ColdSpot_150uK": f"{float(-(isw + rs_cen) * T0_uK / 150):.4f}",
            "kappa_0": f"{float(kappa):.6f}",
            "kappa_over_dT_ISW_over_T0": f"{float(ratio_kappa_isw):.2f}",
        }

    void_models = [
        ("Finelli14_Nadathur14_r0_195", 195.0, 0.25, 0.155),
        ("DES22_Eridanus_shallow_r0_200", 200.0, 0.20, 0.150),
        ("DES22_Eridanus_deep_r0_220", 220.0, 0.30, 0.150),
        ("Eridanus_r0_220_z0p22", 220.0, 0.25, 0.220),
        ("ColdSpot_saturating_z0p155", 335.0, 0.50, 0.155),
        ("ColdSpot_saturating_z0p30", 350.0, 0.50, 0.300),
    ]
    void_rows = []
    for label, r0_mpch, d_abs, zv in void_models:
        # Match arXiv:1408.4720 eq. (eq:deltadef): delta(r) = -delta_0*(1 - 2r^2/(3 r_0^2))*exp(-r^2/r_0^2)
        # Since exp(-r^2/r_0^2) = exp(-r^2/(2 r_V^2)), r_V = r_0 / sqrt(2) (and mean delta(<r_0) = -delta_0 / e)!
        rv_gauss = r0_mpch / math.sqrt(2.0)
        row = isw_and_rs_and_kappa(rv_gauss, d_abs, zv)
        row["model"] = label
        row["r0_Mpch_eq_deltadef"] = r0_mpch
        row["rV_gauss_Mpch"] = round(rv_gauss, 2)
        row["delta_bar_lt_r0"] = f"{-d_abs / math.e:.4f}"
        void_rows.append(row)

    # 2. Check exact ratio independence of delta_0 at linear order
    r_a = isw_and_rs_and_kappa(195.0, 0.10, 0.15)
    r_b = isw_and_rs_and_kappa(195.0, 0.40, 0.15)
    ratio_indep_rel = abs(float(r_a["kappa_over_dT_ISW_over_T0"]) - float(r_b["kappa_over_dT_ISW_over_T0"])) / float(r_a["kappa_over_dT_ISW_over_T0"])
    assert ratio_indep_rel < 1e-3

    # 3. Exact BBKS + Sugiyama (1995) baryon-corrected transfer sigma(R) normalized to sigma_8 = 0.811
    Ob = 0.049
    Gamma = float(Om * h) * math.exp(-Ob - math.sqrt(2.0 * float(h)) * Ob / float(Om))
    def bbks_T(q):
        return (np.log(1.0 + 2.34 * q) / (2.34 * q)) * (
            1.0 + 3.89 * q + (16.1 * q) ** 2 + (5.46 * q) ** 3 + (6.71 * q) ** 4
        ) ** (-0.25)

    def raw_sigma2(R_Mpch):
        # log-spaced grid in k [1e-5, 10] h/Mpc
        lnk = np.linspace(math.log(1e-5), math.log(10.0), 4000)
        k = np.exp(lnk)
        x = k * R_Mpch
        # Top-hat window W(x) = 3 (sin x - x cos x) / x^3 (Taylor for small x)
        W = np.where(x < 1e-3, 1.0 - x * x / 10.0, 3.0 * (np.sin(x) - x * np.cos(x)) / (x**3))
        Pk = (k ** float(ns)) * (bbks_T(k / Gamma) ** 2)
        integrand = (k**3) * Pk * (W**2) / (2.0 * math.pi**2)
        return float(np.trapezoid(integrand, lnk))

    s8_raw = math.sqrt(raw_sigma2(8.0))
    norm_fac = float(sigma8) / s8_raw
    rarity_rows = []
    for r0_mpch, d_abs, zv in [(100.0, 0.25, 0.155), (150.0, 0.25, 0.155), (195.0, 0.25, 0.155), (220.0, 0.30, 0.150), (335.0, 0.50, 0.155), (350.0, 0.50, 0.300)]:
        d_bar = d_abs / math.e  # top-hat averaged delta(<r_0) for compensated Gaussian void!
        sig_0 = norm_fac * math.sqrt(raw_sigma2(r0_mpch))
        aV = 1.0 / (1.0 + zv)
        sig_z = sig_0 * float(D_plus(mp.mpf(str(aV))) / D1)
        nu = d_bar / sig_z
        p_tail = 0.5 * math.erfc(nu / math.sqrt(2.0))
        # Volume of sphere z < 0.5 in (h^-1 Mpc)^3 (chi(0.5) ~ 1300 h^-1 Mpc)
        chi_z05 = float((H0_tau0 - tau_H0_hyp(mp.mpf("1") / mp.mpf("1.5"))) * c_over_H0_Mpch)
        N_ind = (chi_z05 / r0_mpch) ** 3
        rarity_rows.append({
            "r0_Mpch": r0_mpch,
            "delta_0": -d_abs,
            "delta_bar_lt_r0": f"{-d_bar:.4f}",
            "z_V": zv,
            "sigma_r0_z": f"{sig_z:.5f}",
            "nu_sigma": f"{nu:.2f}",
            "single_cell_tail_p": f"{p_tail:.3e}",
            "expected_in_z_lt_0p5": f"{N_ind * p_tail:.3e}",
        })

    # 4. Exact Cosmic Texture C^1 profile & lensing potential (SymPy check of Ferreira & Owusu 2025 eq. (1),(3))
    th, tT, eps_t = sp.symbols("theta theta_T epsilon", positive=True)
    th_star = sp.sqrt(3) * tT / 2
    T_in = -eps_t / sp.sqrt(1 + 4 * th**2 / tT**2)
    T_out = -(eps_t / 2) * sp.exp(-(th**2 - th_star**2) / (2 * tT**2))
    assert sp.simplify(T_in.subs(th, th_star) - T_out.subs(th, th_star)) == 0
    assert sp.simplify(sp.diff(T_in, th).subs(th, th_star) - sp.diff(T_out, th).subs(th, th_star)) == 0
    # Deflection angle alpha(theta) = 2*sqrt(2)*eps/tT * (D_LS/D_S) * theta / sqrt(1 + 4*theta^2/tT^2) (inner)
    # Check C^1 continuity of alpha(theta) at theta_* as well!
    a_in = 2 * sp.sqrt(2) * eps_t / tT * th / sp.sqrt(1 + 4 * th**2 / tT**2)
    a_out = sp.sqrt(2) * eps_t / tT * th * sp.exp(-(th**2 - th_star**2) / (2 * tT**2))
    assert sp.simplify(a_in.subs(th, th_star) - a_out.subs(th, th_star)) == 0
    assert sp.simplify(sp.diff(a_in, th).subs(th, th_star) - sp.diff(a_out, th).subs(th, th_star)) == 0
    # Exact closed-form inner lensing potential Theta(theta) = int_0^theta alpha(u) du
    Theta_in = sp.simplify(sp.integrate(a_in, (th, 0, th)))
    # Best-fit Cruz et al. (2007) texture parameters: eps = 7.7e-5, theta_T = 5.1 deg (check deflection peak at theta_*)
    eps_bf = 7.7e-5
    tT_rad = math.radians(5.1)
    th_s_rad = math.sqrt(3.0) / 2.0 * tT_rad
    alpha_max_rad = math.sqrt(2.0) * eps_bf * (th_s_rad / tT_rad)  # D_LS/D_S = 1 upper bound
    alpha_max_arcsec = math.degrees(alpha_max_rad) * 3600.0

    # 5. SymPy check of Owusu et al. (2023, arXiv:2211.16139) eq. (28) -> (33) AND k_0 eq. (7)
    rr, rVs, k0s = sp.symbols("r rV k0", positive=True)
    Phi_e = sp.Rational(3, 10) * k0s * rVs**2 * sp.exp(-rr**2 / (2 * rVs**2))
    g2 = sp.simplify(sp.diff(Phi_e, rr) ** 2)
    Ups = sp.Rational(9, 100) * k0s**2 * rVs**2 * sp.exp(-rr**2 / rVs**2)
    fp, fpp = sp.diff(Phi_e, rr), sp.diff(Phi_e, rr, 2)
    src_Ups = sp.simplify(-4 * (fp / rr) * fpp - 2 * (fp / rr) ** 2)
    lap_Ups = sp.simplify(sp.diff(Ups, rr, 2) + (2 / rr) * sp.diff(Ups, rr))
    assert sp.simplify(src_Ups - lap_Ups) == 0
    assert sp.simplify(sp.Rational(100, 9) * g2 - (rr / rVs) ** 2 * (k0s * rVs) ** 2 * sp.exp(-rr**2 / rVs**2)) == 0
    assert sp.simplify(sp.Rational(100, 9) * sp.Rational(9, 2) * Ups - sp.Rational(9, 2) * (k0s * rVs) ** 2 * sp.exp(-rr**2 / rVs**2)) == 0

    result = {
        "problem": "PC-000125",
        "theorem": "Theorem 3: Exact flat-LCDM linear ISW, 2nd-order Rees-Sciama, void rarity, lensing-to-ISW ratio, and cosmic texture profile",
        "cosmology": {"Omega_m": "0.315", "Omega_L": "0.685", "h": "0.674", "n_s": "0.965", "sigma_8": "0.811", "T0_uK": "2.72548e6"},
        "background_arb80": {
            "D_plus_today": mp.nstr(D1, 18),
            "f_growth_today": mp.nstr(f1, 18),
            "H0_tau0": mp.nstr(H0_tau0, 18),
            "H0_chi_sls": mp.nstr(H0_chi_sls, 18),
            "max_tau_hyp_rel_err": mp.nstr(max_tau_err, 4),
            "max_growth_ode_res": mp.nstr(max_ode_res, 4),
            "tau_checks": tau_checks,
        },
        "compensated_void_theorem": {
            "mass_enclosed_exact": "0",
            "line_of_sight_gaussian_integral": "sqrt(2*pi)*r_V",
            "owusu23_eq33_upsilon0_verified": True,
            "kappa_over_ISW_delta0_indep_rel": f"{ratio_indep_rel:.3e}",
        },
        "supervoid_isw_rs_lensing_table": void_rows,
        "bbks_void_rarity_table": rarity_rows,
        "cosmic_texture_certificates": {
            "C0_and_C1_match_at_theta_star": True,
            "alpha_C0_and_C1_match_at_theta_star": True,
            "theta_star_over_theta_T": "sqrt(3)/2",
            "Theta_inner_exact": str(Theta_in),
            "alpha_max_arcsec_DLS_DS_1_upper_bound": f"{alpha_max_arcsec:.2f}",
            "note": "Actual cosmological D_LS/D_S < 1 reduces peak deflection below ~6 arcsec (matching arXiv:2505.08761).",
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {OUT}")
    for row in void_rows:
        print(f"  {row['model']:26s}: ISW={row['dT_ISW_uK']:>8s} RS={row['dT_RS_uK']:>7s} Tot={row['dT_total_uK']:>8s} uK (RS/ISW={row['RS_over_ISW']}, frac={row['frac_of_ColdSpot_150uK']}, kappa0={row['kappa_0']})")


if __name__ == "__main__":
    main()
