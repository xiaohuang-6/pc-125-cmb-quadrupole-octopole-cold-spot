# PC-125 — Origin of the CMB Quadrupole–Octopole Alignment and Cold Spot

**Claim type:** `partial result` for [PC-000125 · Origin of the CMB quadrupole–octopole alignment and Cold Spot](https://openrsi.foundation/openrsi-physics/#commons/p/PC-000125).

The open question asks whether either the cosmic microwave background (CMB) Cold Spot or the quadrupole–octopole ($\ell = 2, 3$) alignment requires physics beyond rare fluctuations in standard isotropic $\Lambda$CDM cosmology. Neither anomaly currently establishes a confirmed requirement for new physics, yet neither can be definitively closed prior to cosmic-variance-limited full-sky polarization cross-statistics (e.g., LiteBIRD) and complete resolution of foreground-bias/masking residuals. Accordingly, this submission is strictly labeled **partial result**.

This repository delivers **five certified analytic theorems, exact high-precision proofs (SymPy + 90-dps Arb / 85-dps `mpmath`), and a verbatim direct-LaTeX audit of 24 open-access arXiv papers (2003–2026)**, cross-checked against dedicated multi-core Monte Carlo simulations:

1. **Theorem 1 (`scripts/prove_theorem_1.py`, `data/theorem_1_multipole_vectors.json`).** Exact $\mathrm{GOE}_3$-traceless derivation of the isotropic Gaussian quadrupole Maxwell multipole-vector law $p(x) = 27(1-x^2)/(3+x^2)^{5/2}$, CDF $F(x) = x(9-x^2)/(3+x^2)^{3/2}$, $\mathbb{E}[x] = 9 - 5\sqrt{3}$, $\mathbb{E}[x^2] = 15 - \frac{27}{2}\ln 3$ (Arb90 PDF residual `<= 6.411e-90`, quadrature residual `<= 4.286e-84`), exact bijection $\mathcal{L}_2 = 12/(3+x^2) \in [3, 4]$ with exact rational expectation $\mathbb{E}[\mathcal{L}_2] = 19/5$ and $\mathrm{Var}[\mathcal{L}_2] = 8/175$, octopole ($\ell = 3$) extremal Power-Tensor spectra (`[3/2, 3/2, 9]`, `[0, 6, 6]`, `[4, 4, 4]`), and exact frequency-dependent kinetic Doppler quadrupole $Q(\nu) = (x/2)\coth(x/2)$ with $D_2^{\mathrm{DQ}} = (16/75)(Q_{\mathrm{eff}}\beta^2 T_0)^2$.
2. **Theorem 2 (`scripts/prove_theorem_2.py`, `data/theorem_2_look_elsewhere_gkf.json`).** Exact stereographic SMHW admissibility ($\int_{S^2}\Psi_S\,d\Omega = 0$) and normalization $N(R) = R\sqrt{1+R^2/2+R^4/4}$ (Arb90), exact spherical Adler–Taylor Gaussian Kinematic Formula $\mathbb{E}[\chi(A_\nu)] = \mathrm{erfc}(\nu/\sqrt{2}) + f_{\mathrm{sky}}\sqrt{2/\pi}(\sigma_1^2/\sigma_0^2)\nu e^{-\nu^2/2}$ (yielding $\mathbb{E}[\chi] \approx 0.0099$ for SMHW $R = 4^\circ$, $\nu = 4.7$, $f_{\mathrm{sky}} = 0.78$), exact filter-mismatch SNR theorems ($\rho_{\mathrm{TH}}(R_d) = 2\sqrt{u}e^{-u}$ peaking at $\sqrt{2/e} \approx 0.858$ and falling to $2\sqrt{2}e^{-2} \approx 0.383$ at $R_d = 2R$; $\rho_{\mathrm{G}}(\alpha) = 2\sqrt{2}\alpha^{3/2}/(1+\alpha)^2$ peaking at $3\sqrt{6}/8 \approx 0.919$), and exact Šidák / Fisher–Brown–Kost–McDermott look-elsewhere bounds.
3. **Theorem 3 (`scripts/prove_theorem_3.py`, `data/theorem_3_isw_rees_sciama_lensing.json`).** Exact flat-$\Lambda$CDM conformal time (hypergeometric vs. quadrature error `< 1e-70`) and linear growth factor ODE (residual `< 1e-35`), exact compensated-void potential cancellation theorem, linear ISW and second-order Rees–Sciama line-of-sight integrals matching `arXiv:1408.4720` (`r_0 = 195 h^{-1}` Mpc, $\delta_0 = -0.25$, $z_c = 0.155$: $\Delta T_{\mathrm{ISW}} = -20.089\,\mu$K, $\Delta T_{\mathrm{RS}} = -0.788\,\mu$K, $\mathrm{RS}/\mathrm{ISW} = 0.0392$, $13.9\%$ of $-150\,\mu$K), BBKS+Sugiyama void rarity ($20.8\sigma$–$24.2\sigma$ required to saturate $-150\,\mu$K), linear-order $\delta_0$-independent lensing-to-ISW ratio, and $C^1$ cosmic texture profile/deflection verification.
4. **Theorem 4 (`scripts/prove_theorem_4.py`, `data/theorem_4_polarization_fluke_snr.json`).** Exact conditional $E \mid T$ Neyman–Pearson SNR and KL divergence ($D_{\mathrm{KL}} = \mathrm{SNR}^2/2$), exact low-$q_2$ quadrupole alignment collapse law explaining why LiteBIRD $E$-mode alignments cannot reject the fluke hypothesis ($q_2 = 0.25, r_2 = 0.65 \implies r_{2,\mathrm{eff}}^2 = 0.1546$), exact Cold Spot fluke-rejection power (`Peak 5`, $\langle A\rangle/\sigma = 4.76$: `99.25%` at 99% CL for $f_{\mathrm{sec}} = 1$), and exact SymPy + 85-dps `mpmath` verification of the LiteBIRD 2026 (`arXiv:2508.16451`) $I_\ell^2(\mu)$ antiderivative for $\ell = 2,\dots,10$ (max error `8.249e-83`).
5. **Theorem 5 (`scripts/audit_literature.py`, `data/theorem_5_literature_audit.json`).** Direct LaTeX audit of `24` opened open-access arXiv papers (2003–2026) recording `7` verified catches (`C1`–`C7`), including `C1` (`1504.02076` eq. (6) $1/T_0$ dimensional factor erratum), `C2` (`2505.08761` multi-frequency $N_\ell$ exponent erratum, $\sqrt{K}$ overestimation), `C3` (`2211.16139` eq. (27) $[I_1]^2$ nesting/dimensional erratum), `C4` (`2508.16451` stray $\ell'$ index in $C_{ij}^{\mathrm{intr}}$), `C5` (`1408.4720` internal factor-of-$G$ LTB inconsistency), `C6` (`astro-ph/0307282` summation-limit swap in $C_\ell$), and `C7` (PR4 / LiteBIRD Q–O alignment reconciliation).

## Repository Layout

- `proof.md` — Full proofs, certified tables, MC cross-checks, primary-source audit, and honest scope.
- `scripts/prove_theorem_1.py` .. `prove_theorem_4.py`, `audit_literature.py` — Generators for `data/*.json`.
- `scripts/check_all.py` & `verify.sh` — Deterministic verifier with `-O` refusal, `20/20` adversarial tamper suite, `PYC_COUNT=0`, `LEAK_HITS=0`, balanced math checks, and manifest SHA-256 verification.
- `data/` — Certified JSON outputs (`theorem_1` .. `theorem_5`, plus `mc_verification_summary.json`).
- `log.md`, `check_output.txt`, `manifest.json`, `trace/events.jsonl`, `LICENSE`.

## Reproduction

Requires Python 3.11+ with `numpy`, `scipy`, `sympy`, `mpmath`, and `python-flint`.

```bash
PYTHONDONTWRITEBYTECODE=1 bash verify.sh
```
