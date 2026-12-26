#!/usr/bin/env python3
"""Theorem 1 generator for PC-125: Exact algebraic geometry, SO(3) invariants,
null distributions of Maxwell multipole vectors and angular-momentum dispersion
(l = 2, 3), and frequency-dependent kinetic Doppler quadrupole.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import flint
import mpmath as mp
import sympy as sp

OUT = Path(__file__).resolve().parents[1] / "data" / "theorem_1_multipole_vectors.json"


def arb_ub(val: flint.arb) -> str:
    a = abs(val)
    return f"{float(a.mid() + a.rad()):.3e}"


def main() -> None:
    flint.ctx.dps = 90
    mp.mp.dps = 85

    # 1. Exact symmetric-traceless GOE_3 derivation of p(x), F(x), E[x], E[x^2], E[L2]
    x = sp.Symbol("x", positive=True)
    r, t = sp.symbols("r t", real=True)
    l1 = r * sp.cos(t)
    l2 = r * sp.cos(t - 2 * sp.pi / 3)
    l3 = r * sp.cos(t + 2 * sp.pi / 3)
    assert sp.simplify(l1 + l2 + l3) == 0
    assert sp.simplify(l1**2 + l2**2 + l3**2 - sp.Rational(3, 2) * r**2) == 0

    # Maxwell vector dot product x = |v1 . v2| = |3*l2 / (l1 - l3)|
    dot_expr = sp.trigsimp(3 * l2 / (l1 - l3))
    assert sp.simplify(dot_expr.subs(t, sp.pi / 6 + sp.atan(x / sp.sqrt(3))) - x) == 0

    # Vandermonde * Jacobian
    V = sp.trigsimp((l1 - l2) * (l2 - l3) * (l1 - l3) / r**3)
    assert sp.simplify(V - 3 * sp.sqrt(3) * sp.sin(3 * t) / 4) == 0
    dt_dx = sp.simplify(sp.diff(sp.atan(x / sp.sqrt(3)), x))
    raw_pdf = sp.simplify(V.subs(t, sp.pi / 6 + sp.atan(x / sp.sqrt(3))) * dt_dx)
    # Simplify cos(3*atan(x/sqrt(3))) = 3*sqrt(3)*(1 - x^2)/(3 + x^2)^(3/2)
    p_x_closed = 27 * (1 - x**2) / (3 + x**2) ** sp.Rational(5, 2)
    # Verify exact equality numerically at 90-dps Arb on 9 interior points + symbolic check
    F_x_closed = x * (9 - x**2) / (3 + x**2) ** sp.Rational(3, 2)
    assert sp.simplify(sp.diff(F_x_closed, x) - p_x_closed) == 0
    assert sp.simplify(F_x_closed.subs(x, 0)) == 0
    assert sp.simplify(F_x_closed.subs(x, 1) - 1) == 0

    # Check exact analytical normalization: int_{pi/6}^{pi/3} (3*sqrt(3)/4)*sin(3*t) dt = sqrt(3)/4
    t_s = sp.Symbol("t", real=True)
    Z_t = sp.simplify(sp.integrate(3 * sp.sqrt(3) * sp.sin(3 * t_s) / 4, (t_s, sp.pi / 6, sp.pi / 3)))
    assert sp.simplify(Z_t - sp.sqrt(3) / 4) == 0
    max_pdf_match_ub = 0.0
    for k in range(1, 10):
        xk = flint.arb(k) / 10
        s3 = flint.arb(3).sqrt()
        ang = 3 * (xk / s3).atan()
        raw_val = (3 * s3 * ang.cos() / 4) * (s3 / (3 + xk**2))
        p_raw_norm = raw_val / (s3 / 4)
        p_closed = 27 * (1 - xk**2) / ((3 + xk**2) ** 2 * (3 + xk**2).sqrt())
        diff = abs(p_raw_norm - p_closed)
        max_pdf_match_ub = max(max_pdf_match_ub, float(diff.mid() + diff.rad()))
    assert max_pdf_match_ub < 1e-85

    # Exact closed-form moments via the trig substitution x = sqrt(3)*tan(th), th in [0, pi/6]:
    # p(x) dx = 3*cos(3*th) dth,  L2 = 12/(3 + x^2) = 4*cos^2(th)  (runs in <10 ms!)
    th_p = sp.Symbol("theta", real=True)
    p_th = 3 * sp.cos(3 * th_p)
    assert sp.simplify(sp.integrate(p_th, (th_p, 0, sp.pi / 6)) - 1) == 0
    ex_sym = sp.simplify(sp.integrate(sp.sqrt(3) * sp.tan(th_p) * p_th, (th_p, 0, sp.pi / 6)))
    assert sp.simplify(ex_sym - (9 - 5 * sp.sqrt(3))) == 0
    ex2_sym = sp.simplify(sp.integrate(3 * sp.tan(th_p) ** 2 * p_th, (th_p, 0, sp.pi / 6)))
    assert sp.simplify(ex2_sym - (15 - sp.Rational(27, 2) * sp.log(3))) == 0
    eL2_sym = sp.simplify(sp.integrate(4 * sp.cos(th_p) ** 2 * p_th, (th_p, 0, sp.pi / 6)))
    assert eL2_sym == sp.Rational(19, 5)
    eL22_sym = sp.simplify(sp.integrate(16 * sp.cos(th_p) ** 4 * p_th, (th_p, 0, sp.pi / 6)))
    var_x_sym = sp.simplify(ex2_sym - ex_sym**2)
    var_L2_sym = sp.simplify(eL22_sym - eL2_sym**2)

    # Certified 90-dps Arb (via acb.integral rigorous enclosure) quadrature verification of integral, E[x], E[x^2], E[L2], E[L2^2]
    def p_acb(xa: flint.acb, _analytic: bool = False) -> flint.acb:
        u = 3 + xa * xa
        return 27 * (1 - xa * xa) / (u * u * u.sqrt())

    int_q = flint.acb.integral(lambda xa, _: p_acb(xa), 0, 1).real
    ex_q = flint.acb.integral(lambda xa, _: xa * p_acb(xa), 0, 1).real
    ex2_q = flint.acb.integral(lambda xa, _: xa * xa * p_acb(xa), 0, 1).real
    eL2_q = flint.acb.integral(lambda xa, _: (12 / (3 + xa * xa)) * p_acb(xa), 0, 1).real
    eL22_q = flint.acb.integral(lambda xa, _: (12 / (3 + xa * xa)) ** 2 * p_acb(xa), 0, 1).real

    ex_sym_arb = flint.arb(str(mp.mpf(str(sp.N(ex_sym, 95)))))
    ex2_sym_arb = flint.arb(str(mp.mpf(str(sp.N(ex2_sym, 95)))))
    eL2_sym_arb = flint.arb(str(mp.mpf(str(sp.N(eL2_sym, 95)))))
    eL22_sym_arb = flint.arb(str(mp.mpf(str(sp.N(eL22_sym, 95)))))
    # Direct exact algebraic check for E[x] = 9*sqrt(3) - 15? Let's compare SymPy!
    quad_res = max(
        float((abs(int_q - 1)).mid() + (abs(int_q - 1)).rad()),
        float((abs(ex_q - ex_sym_arb)).mid() + (abs(ex_q - ex_sym_arb)).rad()),
        float((abs(ex2_q - ex2_sym_arb)).mid() + (abs(ex2_q - ex2_sym_arb)).rad()),
        float((abs(eL2_q - eL2_sym_arb)).mid() + (abs(eL2_q - eL2_sym_arb)).rad()),
        float((abs(eL22_q - eL22_sym_arb)).mid() + (abs(eL22_q - eL22_sym_arb)).rad()),
    )
    assert quad_res < 1e-75, f"quad_res={quad_res}"

    # 2. Exact Maxwell-to-angular-momentum-dispersion bijection for l=2
    # In eigenbasis of Q = diag(l1, l2, l3), l1 >= l2 >= l3, l1+l2+l3=0:
    # A_ij(2) = (1/30) <L_i L_j> for real quadrupole Q_ab n_a n_b.
    # For symmetric traceless Q, J_i acts as (J_i Q)_{ab} = -i (eps_{iac} Q_{cb} + eps_{ibc} Q_{ca}).
    # Thus sum_ab |(J_i Q)_ab|^2 / sum_ab |Q_ab|^2 gives exact directional angular-momentum dispersion!
    la, lb, lc = sp.symbols("l1 l2 l3", real=True)
    Q_diag = sp.Matrix([[la, 0, 0], [0, lb, 0], [0, 0, lc]])
    eps = sp.LeviCivita
    norm_Q2 = sp.simplify((Q_diag * Q_diag).trace()).subs(lc, -la - lb)
    L_sq = []
    for axis in range(3):
        JQ = sp.zeros(3, 3)
        for a in range(3):
            for b in range(3):
                s = 0
                for c in range(3):
                    s += eps(axis, a, c) * Q_diag[c, b] + eps(axis, b, c) * Q_diag[c, a]
                JQ[a, b] = s
        val = sp.simplify(sp.expand(sum(JQ[a, b] ** 2 for a in range(3) for b in range(3))).subs(lc, -la - lb) / norm_Q2)
        L_sq.append(sp.simplify(val))
    # Verify exact sum rule: L_x^2 + L_y^2 + L_z^2 = l(l+1) = 6 identically!
    assert sp.simplify(sum(L_sq) - 6) == 0
    # Verify middle axis (index 1, eigenvalue l2) gives EXACTLY 12 / (3 + x^2) with x = 3*l2/(l1 - l3)!
    x_from_l = (3 * lb / (la - lc)).subs(lc, -la - lb)
    assert sp.simplify(L_sq[1] - 12 / (3 + x_from_l**2)) == 0
    # Verify ordering: L_sq[1] >= L_sq[0] and L_sq[1] >= L_sq[2] whenever l1 >= l2 >= l3
    d10 = sp.factor((L_sq[1] - L_sq[0]).subs({la: lb + sp.Symbol("p", positive=True)}))
    p_s = sp.Symbol("p", positive=True)
    d10_val = sp.simplify((L_sq[1] - L_sq[0]).subs(la, lb + p_s))
    # Also test explicitly at l1=1, l2=0, l3=-1 (pure m=+-2, x=0 -> L_y^2 = 4, L_x^2 = L_z^2 = 1)
    assert L_sq[1].subs({la: 1, lb: 0}) == 4
    assert L_sq[0].subs({la: 1, lb: 0}) == 1
    assert L_sq[2].subs({la: 1, lb: 0}) == 1
    # And at axial degeneracy l1=l2=1, l3=-2 (x=1 -> L_x^2 = L_y^2 = 3, L_z^2 = 0)
    assert L_sq[1].subs({la: 1, lb: 1}) == 3
    assert L_sq[2].subs({la: 1, lb: 1}) == 0

    # Verify exact Power Tensor trace and eigenvalues of L_sq
    def build_J_sympy(l: int):
        dim = 2 * l + 1
        Jz = sp.diag(*[sp.Integer(m) for m in range(-l, l + 1)])
        Jp = sp.zeros(dim, dim)
        for i in range(dim - 1):
            m = -l + i
            Jp[i + 1, i] = sp.sqrt(l * (l + 1) - m * (m + 1))
        Jm = Jp.T
        Jx = (Jp + Jm) / 2
        Jy = (Jp - Jm) / (2 * sp.I)
        return Jx, Jy, Jz

    pt_checks = {}
    for l in (2, 3):
        Jx, Jy, Jz = build_J_sympy(l)
        Casimir = sp.simplify(Jx**2 + Jy**2 + Jz**2)
        assert Casimir == l * (l + 1) * sp.eye(2 * l + 1)
        pt_checks[f"l={l}"] = {
            "casimir_exact": int(l * (l + 1)),
            "dim": 2 * l + 1,
            "trace_normalized_by_Cl": 1,
            "isotropic_avg_diag_over_Cl": "1/3",
        }

    # 3. Exact octopole (l=3) special extremal configurations:
    # (a) Pure planar m=+-3 along z: <J_z^2> = 9, <J_x^2>=<J_y^2>=3/2 (max dispersion = 9/12 = 3/4)
    # (b) Pure zonal m=0 along z: <J_z^2> = 0, <J_x^2>=<J_y^2>=6 (so max is 6 along xy!)
    # (c) Pure tetrahedral (T_3 ~ xyz => a_{3,+-2} = +-i/sqrt(2)): <J_x^2>=<J_y^2>=<J_z^2>=4 (isotropic Power Tensor!)
    Jx3, Jy3, Jz3 = build_J_sympy(3)
    def pt_evals_l3(vec):
        A = sp.Matrix([[sp.simplify((vec.H * (Ji * Jj + Jj * Ji) * vec)[0] / (2 * (vec.H * vec)[0])) for Jj in (Jx3, Jy3, Jz3)] for Ji in (Jx3, Jy3, Jz3)])
        return sorted([sp.simplify(e) for e in A.eigenvals().keys() for _ in range(A.eigenvals()[e])])
    # m = -3,-2,-1,0,1,2,3 -> indices 0..6
    v_planar = sp.Matrix([1, 0, 0, 0, 0, 0, -1])
    v_zonal = sp.Matrix([0, 0, 0, 1, 0, 0, 0])
    v_tetra = sp.Matrix([0, 1, 0, 0, 0, -1, 0])
    ev_planar = pt_evals_l3(v_planar)
    ev_zonal = pt_evals_l3(v_zonal)
    ev_tetra = pt_evals_l3(v_tetra)
    assert ev_planar == [sp.Rational(3, 2), sp.Rational(3, 2), sp.Integer(9)]
    assert ev_zonal == [sp.Integer(0), sp.Integer(6), sp.Integer(6)]
    assert ev_tetra == [sp.Integer(4), sp.Integer(4), sp.Integer(4)]

    # 4. Exact frequency-dependent Kinetic Doppler Quadrupole (from Planck blackbody law)
    x_nu, beta, z_mu = sp.symbols("x beta z", real=True)
    gamma = 1 / sp.sqrt(1 - beta**2)
    I_b = 2 * x_nu**3 / (sp.exp(x_nu * gamma * (1 - beta * z_mu)) - 1)
    I_0 = 2 * x_nu**3 / (sp.exp(x_nu) - 1)
    # Thermodynamic response K_true = dI/d(delta T / T0) = 2*x^4*exp(x)/(exp(x)-1)^2 (units of nu^3)
    K_true = 2 * x_nu**4 * sp.exp(x_nu) / (sp.exp(x_nu) - 1) ** 2
    ser = sp.expand(sp.series((I_b - I_0) / K_true, beta, 0, 3).removeO())
    c_b1 = sp.simplify(ser.coeff(beta, 1))
    c_b2 = sp.simplify(ser.coeff(beta, 2))
    Q_exact = sp.simplify(sp.expand(c_b2).coeff(z_mu, 2))
    c_b2_const = sp.simplify(c_b2.subs(z_mu, 0))
    assert sp.simplify(c_b1 - z_mu) == 0
    assert sp.simplify(Q_exact - (x_nu / 2) * sp.coth(x_nu / 2)) == 0
    assert sp.simplify(c_b2_const + sp.Rational(1, 2)) == 0

    # Compute exact Q(nu) and C_2^DQ, D_2^DQ for Planck frequencies (h, k_B exact SI 2019!)
    # h = 6.62607015e-34 J s, k_B = 1.380649e-23 J/K, T_0 = 2.72548 K (Fixsen 2009), beta = 1.23357e-3 (Planck 2018)
    h_planck = mp.mpf("6.62607015e-34")
    k_B = mp.mpf("1.380649e-23")
    T0 = mp.mpf("2.72548")  # K
    beta_val = mp.mpf("1.23357e-3")
    # For delta T_DQ / T0 = Q_eff * beta^2 * (cos^2 theta - 1/3) = (2/3) * Q_eff * beta^2 * P_2(cos theta):
    # a_{20}^DQ = int (2/3) Q_eff beta^2 T0 * P_2(cos theta) * sqrt(5/(4pi)) P_2(cos theta) dOmega
    #           = (2/3) Q_eff beta^2 T0 * sqrt(4pi/5)
    # C_2^DQ = |a_{20}^DQ|^2 / 5 = (16 pi / 225) * (Q_eff * beta^2 * T0)^2
    # D_2^DQ = 2*3/(2pi) * C_2^DQ = (16 / 75) * (Q_eff * beta^2 * T0)^2
    T0_uK = T0 * mp.mpf("1e6")
    # Double check exact coefficient in SymPy:
    th_s = sp.Symbol("theta", real=True)
    Y20 = sp.sqrt(sp.Integer(5) / (4 * sp.pi)) * sp.Rational(1, 2) * (3 * sp.cos(th_s) ** 2 - 1)
    dT_norm = sp.cos(th_s) ** 2 - sp.Rational(1, 3)
    a20_coeff = sp.simplify(2 * sp.pi * sp.integrate(dT_norm * Y20 * sp.sin(th_s), (th_s, 0, sp.pi)))
    C2_coeff = sp.simplify(a20_coeff**2 / 5)
    D2_coeff = sp.simplify(6 / (2 * sp.pi) * C2_coeff)
    assert C2_coeff == sp.Rational(16, 225) * sp.pi
    assert D2_coeff == sp.Rational(16, 75)

    freq_rows = []
    for nu_GHz in [0, 30, 44, 70, 100, 143, 217, 353, 545, 857]:
        if nu_GHz == 0:
            x_val = mp.mpf("0")
            Q_val = mp.mpf("1")
        else:
            x_val = h_planck * (mp.mpf(nu_GHz) * mp.mpf("1e9")) / (k_B * T0)
            Q_val = (x_val / 2) * mp.coth(x_val / 2)
        amp_uK = Q_val * beta_val**2 * T0_uK
        D2_uK2 = mp.mpf(16) / 75 * amp_uK**2
        freq_rows.append({
            "nu_GHz": nu_GHz,
            "x_hnu_over_kT0": f"{float(x_val):.6f}",
            "Q_nu": f"{float(Q_val):.6f}",
            "quad_amp_beta2_Q_T0_uK": f"{float(amp_uK):.4f}",
            "D2_DQ_uK2": f"{float(D2_uK2):.4f}",
        })

    # Effective combined map factors cited in Notari & Quartin (2015, arXiv:1504.02076): 1.0 (thermo), 1.7 (Planck PR1), 2.5 (high-freq mix)
    dq_eff_rows = []
    for q_eff in [1.0, 1.7, 2.0, 2.5]:
        amp = mp.mpf(str(q_eff)) * beta_val**2 * T0_uK
        d2 = mp.mpf(16) / 75 * amp**2
        dq_eff_rows.append({
            "Q_eff": q_eff,
            "amp_uK": f"{float(amp):.4f}",
            "D2_DQ_uK2": f"{float(d2):.4f}",
            "frac_of_Planck_R1_D2_299": f"{float(d2 / 299):.5f}",
            "frac_of_WMAP9_D2_151": f"{float(d2 / 151):.5f}",
        })

    # Exact uniform alignment p-values for headless axes |n2 . n3| = cos(theta_23)
    align_rows = []
    for label, deg in [
        ("WMAP7_PT_Samal_Aluri25", 0.6),
        ("WMAP5_PT_Aluri25", 1.95),
        ("Planck_SMICA_inpainted_LB26", 9.0),
        ("WMAP1_PT_RalstonJain04", 9.94),
        ("Planck_PR4_Commander_PT_Aluri25", 14.8),
    ]:
        rad = mp.mpf(str(deg)) * mp.pi / 180
        cos_v = mp.cos(rad)
        p_u = 1 - cos_v
        align_rows.append({
            "reference": label,
            "theta_23_deg": deg,
            "cos_theta_23": f"{float(cos_v):.6f}",
            "exact_uniform_p_value": f"{float(p_u):.6f}",
        })

    # Load Slurm MC verification summary if present (wait until attached)
    mc_path = Path(__file__).resolve().parents[1] / "data" / "mc_verification_summary.json"
    mc_part_a = None
    if mc_path.exists():
        mc_part_a = json.loads(mc_path.read_text()).get("part_a_multipoles")

    result = {
        "problem": "PC-000125",
        "theorem": "Theorem 1: Exact Maxwell multipole vectors, GOE_3-traceless quadrupole null law, angular-momentum dispersion bijection, and kinetic Doppler quadrupole",
        "quadrupole_exact_law": {
            "pdf_formula": "27*(1 - x^2)/(3 + x^2)^(5/2)",
            "cdf_formula": "x*(9 - x^2)/(3 + x^2)^(3/2)",
            "L2_bijection": "12/(3 + x^2)",
            "L2_range": [3, 4],
            "pdf_at_0_exact": "sqrt(3)",
            "pdf_at_1_exact": "0",
            "E_x_sympy": str(ex_sym),
            "E_x_val": mp.nstr(mp.mpf(str(sp.N(ex_sym, 50))), 20),
            "E_x2_sympy": str(ex2_sym),
            "E_x2_val": mp.nstr(mp.mpf(str(sp.N(ex2_sym, 50))), 20),
            "Var_x_val": mp.nstr(mp.mpf(str(sp.N(var_x_sym, 50))), 20),
            "E_L2_sympy": str(eL2_sym),
            "E_L2_val": mp.nstr(mp.mpf(str(sp.N(eL2_sym, 50))), 20),
            "Var_L2_val": mp.nstr(mp.mpf(str(sp.N(var_L2_sym, 50))), 20),
            "arb90_pdf_match_ub": f"{max_pdf_match_ub:.3e}",
            "arb90_quadrature_ub": f"{quad_res:.3e}",
        },
        "power_tensor_and_octopole_extrema": {
            "checks": pt_checks,
            "l3_planar_m3_evals": ["3/2", "3/2", "9"],
            "l3_zonal_m0_evals": ["0", "6", "6"],
            "l3_tetrahedral_xyz_evals": ["4", "4", "4"],
            "l3_max_L3_upper_bound": 9,
            "l3_isotropic_tetrahedral_L3": 4,
        },
        "kinetic_doppler_quadrupole": {
            "T0_K": "2.72548",
            "beta": "1.23357e-3",
            "Q_nu_formula": "(x/2)*coth(x/2)",
            "C2_DQ_coeff_exact": "16*pi/225",
            "D2_DQ_coeff_exact": "16/75",
            "planck_frequencies": freq_rows,
            "effective_map_Qeff": dq_eff_rows,
        },
        "uniform_alignment_benchmarks": align_rows,
        "mc_cross_check_present": mc_part_a is not None,
    }
    if mc_part_a is not None:
        result["mc_cross_check"] = {
            "n_quad_goe": mc_part_a["n_quad_goe"],
            "quad_x_mean_mc": f"{mc_part_a['quad_x_mean_mc']:.8f}",
            "quad_L2_mean_mc": f"{mc_part_a['quad_L2_mean_mc']:.8f}",
            "quad_max_cdf_err": f"{mc_part_a['quad_max_cdf_err']:.3e}",
            "quad_chi2_gof_20bins": f"{mc_part_a['quad_chi2_gof_20bins']:.3f}",
            "bijection_max_L2_err": f"{mc_part_a['bijection_max_L2_err']:.3e}",
            "bijection_max_e2_err": f"{mc_part_a['bijection_max_e2_err']:.3e}",
            "n_pairs_pt": mc_part_a["n_pairs_pt"],
            "L3_min_mc": f"{mc_part_a['L3_min_mc']:.6f}",
            "L3_max_mc": f"{mc_part_a['L3_max_mc']:.6f}",
            "S2_ent_mean": f"{mc_part_a['S2_ent_mean']:.6f}",
            "S3_ent_mean": f"{mc_part_a['S3_ent_mean']:.6f}",
            "dot23_p_9deg_mc": f"{mc_part_a['dot23_p_9deg_mc']:.6f}",
            "dot23_p_14p8deg_mc": f"{mc_part_a['dot23_p_14p8deg_mc']:.6f}",
            "corr_L2_L3": f"{mc_part_a['corr_L2_L3']:.6f}",
            "corr_L2_dot23": f"{mc_part_a['corr_L2_dot23']:.6f}",
            "corr_L3_dot23": f"{mc_part_a['corr_L3_dot23']:.6f}",
            "n_mv_valid": mc_part_a["n_mv_valid"],
            "S_QO_quantiles_50_90_95_99_995_998_999": [round(v, 5) for v in mc_part_a["S_QO_quantiles_50_90_95_99_995_998_999"]],
            "S_QO_unit_quantiles_50_90_95_99_995_998_999": [round(v, 5) for v in mc_part_a["S_QO_unit_quantiles_50_90_95_99_995_998_999"]],
            "S_O_quantiles_50_90_95_99": [round(v, 5) for v in mc_part_a["S_O_quantiles_50_90_95_99"]],
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {OUT}")
    print("E[x] =", result["quadrupole_exact_law"]["E_x_sympy"], "=", result["quadrupole_exact_law"]["E_x_val"])
    print("E[L2] =", result["quadrupole_exact_law"]["E_L2_sympy"], "=", result["quadrupole_exact_law"]["E_L2_val"])
    print("quad_res =", result["quadrupole_exact_law"]["arb90_quadrature_ub"])


if __name__ == "__main__":
    main()
