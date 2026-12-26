# Origin of the CMB Quadrupole–Octopole Alignment and Cold Spot — Certified Analytic Theorems, Monte Carlo Verification, and Primary-Source Audit

**Problem:** [PC-000125 · Origin of the CMB quadrupole–octopole alignment and Cold Spot](https://openrsi.foundation/openrsi-physics/#commons/p/PC-000125)
**Claim type:** `partial result`
**Author:** Xiao Huang (Duke University, ORCID `https://orcid.org/0000-0002-8680-7029`, GitHub `xiaohuang-6`)

---

## Executive Summary and Honest Scope

PC-125 asks whether either the cosmic microwave background (CMB) Cold Spot or the quadrupole–octopole ($\ell = 2, 3$) alignment requires physics beyond rare fluctuations in standard statistically isotropic $\Lambda$CDM cosmology.

Based on five certified analytic analyses, high-precision SymPy/Arb90/85-dps proofs, multi-core Monte Carlo simulations, and direct LaTeX inspection of **24 open-access arXiv primary sources (2003–2026)** spanning WMAP, Planck PR1/PR3/PR4, DES Year-3 lensing, and LiteBIRD (JCAP 2026, `arXiv:2508.16451`), the current answer separates sharply into established exclusions and genuinely open questions:

1. **Neither anomaly currently forces beyond-$\Lambda$CDM physics.** Individual local $p$-values sit at the $\sim 0.1\%$–$3\%$ level depending on estimator, mask, foreground-bias removal, and frequency-dependent kinetic Doppler quadrupole (DQ) subtraction (e.g., Planck PR4 `Commander` Power Tensor $\theta_{23} = 14.8^\circ$, $p = 0.035$ ideal / $0.08$ FFP2020 without foreground-bias correction; Planck 2018 inpainted `SMICA` $\theta_{23} = 9^\circ$, $p = 0.008$; Planck PR4 `SEVEM` area-vector $S_{\mathrm{QO}}$ $1/600 \approx 0.17\%$; Cold Spot SMHW $p \lesssim 1\%$ vs. null under uncompensated top-hat/Gaussian disk filters).
2. **The single-supervoid ISW/Rees–Sciama explanation of the Cold Spot is rigorously ruled out in $\Lambda$CDM.** For the observed Eridanus supervoid ($r_0 \approx 195$–$220\,h^{-1}\mathrm{Mpc}$, $\delta_0 \approx -0.20$ to $-0.30$, $z \approx 0.15$–$0.22$), exact line-of-sight integration yields $\Delta T_{\mathrm{ISW}} \approx -17$ to $-35\,\mu\mathrm{K}$ and second-order Rees–Sciama $\Delta T_{\mathrm{RS}} \approx -0.5$ to $-1.6\,\mu\mathrm{K}$ ($\mathrm{RS}/\mathrm{ISW} \approx 0.03$–$0.05$, never exceeding ISW by an order of magnitude), capping the total void imprint at $12\%$–$24\%$ of the $\approx -150\,\mu\mathrm{K}$ central Cold Spot decrement. Reaching $-150\,\mu\mathrm{K}$ requires a $> 20\sigma$ impossible fluctuation (BBKS+Sugiyama) and a strong CMB lensing convergence peak ($\kappa_0 \lesssim -0.0047$) ruled out/disfavored by Planck lensing (`arXiv:2211.16139`).
3. **What remains open (why this submission is strictly labeled `partial result`).**
   - Full-sky cosmic-variance-limited $E$-mode polarization tests (LiteBIRD) have not yet flown. As proved in Theorem 4, low-$\ell$ $E$-mode alignments cannot reject the fluke hypothesis for the quadrupole–octopole alignment because the suppressed quadrupole amplitude ($q_2 = D_2^{\mathrm{obs}}/D_2^{\Lambda\mathrm{CDM}} \approx 0.25$) collapses the $T$–$E$-correlated variance fraction in $E_2$ from $42.3\%$ to $15.5\%$ (at $r_2 = 0.65$). By contrast, the Cold Spot radial-Stokes $Q_r$ test (`Peak 5`, $\langle A\rangle/\sigma = 4.76$) achieves $99.25\%$ fluke-rejection power at $99\%$ CL if the Cold Spot is unpolarized ($f_{\mathrm{sec}} = 1$).
   - Whether a joint multi-anomaly statistic (e.g., `arXiv:2310.12859` claiming $p \le 3\times 10^{-8}$ across four low-$\ell$ anomalies) survives uncorrupted by subtle foregrounds (e.g., nearby-galaxy foreground hypotheses `arXiv:2305.00268`, local SZ `arXiv:2406.11543` found negligible) and *a posteriori* selection remains unresolved until independent polarization and lensing data constrain primordial vs. late-time hypotheses.

---

## Theorem 1 — Exact Multipole-Vector Null Law, Angular-Momentum Dispersion Bijection, and Kinetic Doppler Quadrupole

**Generator:** `scripts/prove_theorem_1.py` $\to$ `data/theorem_1_multipole_vectors.json`.

### 1.1 Exact $\mathrm{GOE}_3$-Traceless Derivation of the Quadrupole Maxwell Vector Distribution

Any real CMB quadrupole $T_2(\hat{\mathbf{n}}) = \hat{\mathbf{n}}^{\mathsf{T}} Q \hat{\mathbf{n}}$ is uniquely parameterized by a real symmetric traceless $3\times 3$ matrix $Q \in \mathcal{S}^2_0(\mathbb{R}^3)$ with eigenvalues $\lambda_1 \ge \lambda_2 \ge \lambda_3$ ($\lambda_1 + \lambda_2 + \lambda_3 = 0$). Under statistically isotropic Gaussian $\Lambda$CDM, $p(Q) \propto \exp\bigl(-\tfrac{1}{2\sigma^2}\mathrm{Tr}\,Q^2\bigr)$, whose eigenvalue–eigenvector factorization carries the $\mathrm{GOE}_3$ Vandermonde Jacobian $(\lambda_1-\lambda_2)(\lambda_2-\lambda_3)(\lambda_1-\lambda_3)$ and independent Haar-distributed eigenframe.

Parameterize the traceless eigenvalues in polar form:

$$\lambda_1 = r\cos t, \qquad \lambda_2 = r\cos\!\left(t - \frac{2\pi}{3}\right), \qquad \lambda_3 = r\cos\!\left(t + \frac{2\pi}{3}\right), \qquad t \in \left[0, \frac{\pi}{3}\right].$$

Then $\sum_{i=1}^3 \lambda_i = 0$, $\sum_{i=1}^3 \lambda_i^2 = \tfrac{3}{2} r^2$, and the Vandermonde factor satisfies

$$\frac{(\lambda_1-\lambda_2)(\lambda_2-\lambda_3)(\lambda_1-\lambda_3)}{r^3} = \frac{3\sqrt{3}}{4}\sin(3t).$$

By Sylvester's theorem (Maxwell multipoles; `arXiv:math-ph/0408046`, `arXiv:astro-ph/0405631`), $T_2(\hat{\mathbf{n}}) = A^{(2)}\bigl[(\hat{\mathbf{v}}_1\cdot\hat{\mathbf{n}})(\hat{\mathbf{v}}_2\cdot\hat{\mathbf{n}}) - \tfrac{1}{3}(\hat{\mathbf{v}}_1\cdot\hat{\mathbf{v}}_2)\bigr]$. In the eigenframe of $Q$, the two unit Maxwell vectors lie symmetrically in the $(\hat{\mathbf{e}}_1, \hat{\mathbf{e}}_3)$ plane with opening cosine

$$x \equiv |\hat{\mathbf{v}}_1 \cdot \hat{\mathbf{v}}_2| = \left|\frac{3\lambda_2}{\lambda_1 - \lambda_3}\right| \in [0, 1].$$

By reflection symmetry about $t = \pi/6$ ($\lambda_2 = 0$), restrict to $t \in [\pi/6, \pi/3]$ and set $t = \tfrac{\pi}{6} + \theta$ with $\theta \in [0, \pi/6]$. SymPy verifies identically that $x = \sqrt{3}\tan\theta$, $\sin(3t) = \cos(3\theta)$, and $\int_{\pi/6}^{\pi/3}\tfrac{3\sqrt{3}}{4}\sin(3t)\,dt = \tfrac{\sqrt{3}}{4}$. Hence the exact density in $\theta$ is remarkably simple:

$$p(\theta)\,d\theta = 3\cos(3\theta)\,d\theta, \qquad \theta \in \left[0, \frac{\pi}{6}\right],$$

and transforming to $x = \sqrt{3}\tan\theta$ yields the exact closed-form PDF and CDF:

$$p(x) = \frac{27(1 - x^2)}{(3 + x^2)^{5/2}}, \qquad F(x) = \frac{x(9 - x^2)}{(3 + x^2)^{3/2}}, \qquad x \in [0, 1].$$

Notice $p(0) = \sqrt{3}$ (orthogonal vectors / planar $m = \pm 2$ mode favored) and $p(1) = 0$ (linear repulsion against axial degeneracy $m = 0$). Using the $\theta$-substitution, SymPy yields exact closed-form moments:

| Quantity | Exact formula | Numerical value | Certificate |
| --- | --- | --- | --- |
| $\int_0^1 p(x)\,dx$ | $1$ | `1.0` | Arb90 PDF `<= 6.411e-90` |
| $\mathbb{E}[x]$ | $9 - 5\sqrt{3}$ | `0.33974596215561353236` | Arb90 quad `<= 4.286e-84` |
| $\mathbb{E}[x^2]$ | $15 - \frac{27}{2}\ln 3$ | `0.16873410298051916616` | Arb90 quad `<= 4.286e-84` |
| $\mathrm{Var}[x]$ | $\mathbb{E}[x^2] - \mathbb{E}[x]^2$ | `0.053306784179475583634` | Exact SymPy |
| $\mathbb{E}[\mathcal{L}_2]$ | $\frac{19}{5}$ | `3.8` | Arb90 quad `<= 4.286e-84` |
| $\mathrm{Var}[\mathcal{L}_2]$ | $\frac{8}{175}$ | `0.045714285714285714286` | Exact SymPy |

### 1.2 Exact Bijection Between Maxwell Opening Angle and Angular-Momentum Dispersion

Acting with the $SO(3)$ generators on $Q = \mathrm{diag}(\lambda_1, \lambda_2, \lambda_3)$ gives exact directional dispersion $\mathcal{L}_2(\hat{\mathbf{e}}_i) = \sum_{a,b}|(J_i Q)_{ab}|^2 / \sum_{a,b} Q_{ab}^2$ satisfying the Casimir sum rule $\sum_{i=1}^3 \mathcal{L}_2(\hat{\mathbf{e}}_i) = \ell(\ell+1) = 6$. For $\lambda_1 \ge \lambda_2 \ge \lambda_3$, the maximum strictly occurs along the middle eigenvector $\hat{\mathbf{e}}_2 \parallel \hat{\mathbf{w}}_{12} = \hat{\mathbf{v}}_1 \times \hat{\mathbf{v}}_2$, with exact bijection:

$$\mathcal{L}_2 \equiv \max_{\hat{\mathbf{n}}} \frac{\sum_m m^2 |a_{2m}(\hat{\mathbf{n}})|^2}{\sum_m |a_{2m}|^2} = \frac{12}{3 + x^2} = 4\cos^2\theta \in [3, 4].$$

Thus, for $\ell = 2$, the de Oliveira-Costa et al. (2004, `arXiv:astro-ph/0307282`) angular-momentum dispersion axis, the Maxwell area vector $\hat{\mathbf{w}}_{12}$ (`arXiv:astro-ph/0403353`), and the leading eigenvector of the Power Tensor $A_{ij}(2)$ (`arXiv:2506.22795` eq. (2)) are **mathematically identical**, with exact isotropic mean $\mathbb{E}[\mathcal{L}_2] = 12\int_0^{\pi/6}\cos^2\theta\cdot 3\cos(3\theta)\,d\theta = \tfrac{19}{5}$.

### 1.3 Octopole ($\ell = 3$) Power Tensor Extremal Spectra and Headless Alignment Law

The Power Tensor $A_{ij}(\ell) = [\ell(\ell+1)(2\ell+1)]^{-1}\sum a_{\ell m}^* J^i_{mm'} J^j_{m'm''} a_{\ell m''}$ satisfies $\sum_i A_{ii}(\ell) = C_\ell$ and $\langle A_{ij}(\ell)\rangle = (C_\ell/3)\delta_{ij}$ under statistical isotropy (verified symbolically via the exact Casimir matrices $\ell(\ell+1) = 6, 12$). For $\ell = 3$ (normalized by $C_3$, so trace $= 12$), exact extremal eigenvalue triples are:

- **Planar octopole** ($m = \pm 3$): $\bigl[\tfrac{3}{2}, \tfrac{3}{2}, 9\bigr]$ ($\mathcal{L}_3 = 9$, upper bound).
- **Zonal octopole** ($m = 0$): $[0, 6, 6]$ ($\mathcal{L}_3 = 6$).
- **Tetrahedral octopole** ($T_3 \propto xyz$, $a_{3,\pm 2} = \pm i/\sqrt{2}$): $[4, 4, 4]$ (isotropic Power Tensor, $\mathcal{L}_3 = 4$).

For any two independent isotropic multipoles ($\ell = 2, 3$), the headless preferred-axis alignment cosine $|\hat{\mathbf{n}}_2 \cdot \hat{\mathbf{n}}_3|$ is strictly uniform on $[0, 1]$, giving exact $p$-value $p_{\mathrm{uni}}(\theta_{23}) = 1 - \cos\theta_{23}$:

| Reference / map | $\theta_{23}$ (deg) | $\cos\theta_{23}$ | Exact uniform $p = 1 - \cos\theta_{23}$ |
| --- | ---: | ---: | ---: |
| WMAP7 ILC PT (`arXiv:2506.22795` ref.) | 0.60 | 0.999945 | 0.000055 |
| WMAP5 ILC PT (`arXiv:2506.22795` ref.) | 1.95 | 0.999421 | 0.000579 |
| Planck PR3 SMICA inpainted (`arXiv:2508.16451`) | 9.00 | 0.987688 | 0.012312 |
| WMAP1 ILC PT (`arXiv:2506.22795` ref.) | 9.94 | 0.984989 | 0.015011 |
| Planck PR4 Commander PT (`arXiv:2506.22795`) | 14.80 | 0.966823 | 0.033177 |

Notice `arXiv:2506.22795` quotes $p = 0.035$ against 5000 ideal CMB realizations for $\theta_{23} = 14.8^\circ$, matching the exact analytic uniform law `0.033177` within binomial sampling scatter.

### 1.4 Exact Frequency-Dependent Kinetic Doppler Quadrupole

Expanding the boosted Planck intensity $I'(\nu') = 2\nu'^3 / [\exp(x\gamma(1-\beta z)) - 1]$ (with $x = h\nu/(k_B T_0)$, $z = \hat{\boldsymbol{\beta}}\cdot\hat{\mathbf{n}}'$) to $\mathcal{O}(\beta^2)$ and dividing by the exact thermodynamic response $K_{\mathrm{true}}(\nu) = 2x^4 e^x/(e^x - 1)^2$ yields identically

$$\frac{\delta I'(\nu')}{K_{\mathrm{true}}(\nu')} = \beta z + \beta^2 z^2 Q(\nu') - \frac{1}{2}\beta^2 + \mathcal{O}(\beta^3), \qquad Q(\nu') = \frac{x}{2}\coth\!\left(\frac{x}{2}\right).$$

Projecting $\Delta T_{\mathrm{DQ}}/T_0 = Q_{\mathrm{eff}}\beta^2(\cos^2\theta - \tfrac{1}{3})$ onto $Y_{20}$ yields the exact coefficients $C_2^{\mathrm{DQ}} = \tfrac{16\pi}{225}(Q_{\mathrm{eff}}\beta^2 T_0)^2$ and $D_2^{\mathrm{DQ}} = \tfrac{16}{75}(Q_{\mathrm{eff}}\beta^2 T_0)^2$. With $T_0 = 2.72548\,\mathrm{K}$ and $\beta = 1.23357\times 10^{-3}$:

| $Q_{\mathrm{eff}}$ | Quadrupole amp. $Q_{\mathrm{eff}}\beta^2 T_0$ ($\mu$K) | $D_2^{\mathrm{DQ}}$ ($\mu\mathrm{K}^2$) | Fraction of Planck R1 $D_2 = 299$ | Fraction of WMAP9 $D_2 = 151$ |
| ---: | ---: | ---: | ---: | ---: |
| 1.0 (thermodynamic) | 4.1473 | 3.6694 | 0.01227 | 0.02430 |
| 1.7 (Planck PR1 est.) | 7.0505 | 10.6047 | 0.03547 | 0.07023 |
| 2.0 | 8.2947 | 14.6778 | 0.04909 | 0.09720 |
| 2.5 (high-freq. mix) | 10.3684 | 22.9340 | 0.07670 | 0.15188 |

Single-frequency Planck bands rise from $Q(30\,\mathrm{GHz}) = 1.023148$ ($D_2^{\mathrm{DQ}} = 3.8413\,\mu\mathrm{K}^2$) through $Q(143\,\mathrm{GHz}) = 1.479825$ ($8.0356\,\mu\mathrm{K}^2$), $Q(217\,\mathrm{GHz}) = 1.996125$ ($14.6209\,\mu\mathrm{K}^2$), and $Q(353\,\mathrm{GHz}) = 3.120394$ ($35.7288\,\mu\mathrm{K}^2$) up to $Q(857\,\mathrm{GHz}) = 7.545375$ ($208.9111\,\mu\mathrm{K}^2$). Because the observed cosmic quadrupole is unusually low, omitting the frequency-dependent factor shifts $a_{2m}$ by several percent and noticeably alters alignment $p$-values (`arXiv:1504.02076`).

---

## Theorem 2 — Spherical Gaussian Kinematic Formula, Filter-Mismatch SNR, and Look-Elsewhere Bounds

**Generator:** `scripts/prove_theorem_2.py` $\to$ `data/theorem_2_look_elsewhere_gkf.json`.

### 2.1 Exact SMHW Admissibility and Normalization on $S^2$

In stereographic coordinates $y = 2\tan(\theta/2)$ with exact spherical measure $d\Omega = y\,dy\,d\phi/(1 + y^2/4)^2$, the Spherical Mexican Hat Wavelet

$$\Psi_S(y, R) = \frac{1}{\sqrt{2\pi}\,N(R)}\left(1 + \frac{y^2}{4}\right)^2\left(2 - \frac{y^2}{R^2}\right)e^{-y^2/(2R^2)}$$

satisfies exact zero-mean admissibility $\int_{S^2}\Psi_S(y, R)\,d\Omega = 0$ identically and unit $L^2(S^2)$ norm iff $N(R) = R\sqrt{1 + R^2/2 + R^4/4}$. Certified 90-dps Arb quadrature (`acb.integral`) over $R \in \{2^\circ, 4^\circ, 5^\circ, 8^\circ, 10^\circ\}$ gives maximum norm/mean error `<= 1.138e-52`.

### 2.2 Adler–Taylor Spherical GKF for Cold Spot False-Discovery Rates

For a smooth isotropic unit-variance Gaussian field $u$ on $S^2$ with spectral moments $\sigma_0^2 = \sum_\ell \tfrac{2\ell+1}{4\pi}C_\ell W_\ell^2$ and $\sigma_1^2 = \sum_\ell \tfrac{\ell(\ell+1)(2\ell+1)}{8\pi}C_\ell W_\ell^2$, the Lipschitz–Killing curvatures of $S^2$ are $\mathcal{L}_0 = 2$, $\mathcal{L}_1 = 0$, $\mathcal{L}_2 = 4\pi$ ($\mathcal{L}_2/(2\pi)^{3/2} = \sqrt{2/\pi}$). The expected Euler characteristic of the excursion set $A_\nu = \{u \ge \nu\}$ (equivalently $\{u \le -\nu\}$ for cold spots) on a sky fraction $f_{\mathrm{sky}}$ is

$$\mathbb{E}\bigl[\chi(A_\nu)\bigr] = \mathrm{erfc}\!\left(\frac{\nu}{\sqrt{2}}\right) + f_{\mathrm{sky}}\sqrt{\frac{2}{\pi}}\frac{\sigma_1^2}{\sigma_0^2}\,\nu\,e^{-\nu^2/2}.$$

On a band-limited ($\ell_{\max} = 40$) $\Lambda$CDM-like temperature spectrum ($D_\ell = 950 + 350(\ell/40)^{1.5}\,\mu\mathrm{K}^2$) at $f_{\mathrm{sky}} = 0.78$ (Planck common mask):

| Filter | $\sigma_1^2 / \sigma_0^2$ | $\mathbb{E}[\chi]$ ($\nu = 4.0$) | $\mathbb{E}[\chi]$ ($\nu = 4.5$) | $\mathbb{E}[\chi]$ ($\nu = 4.7$) | $\mathbb{E}[\chi]$ ($\nu = 5.0$) |
| --- | ---: | ---: | ---: | ---: | ---: |
| SMHW ($R = 4^\circ$) | 211.95 | 0.1771 | 0.0238 | **0.0099** | 0.0025 |
| SMHW ($R = 5^\circ$) | 135.87 | 0.1135 | 0.0153 | 0.0063 | 0.0016 |
| Top-Hat ($R = 5^\circ$) | 54.89 | 0.0459 | 0.0062 | 0.0026 | 0.0006 |
| Gaussian ($R = 5^\circ$) | 22.07 | 0.0185 | 0.0025 | 0.0010 | 0.0003 |

At the classic Cold Spot depth $\nu \approx 4.7$ and SMHW scale $R = 4^\circ$, $\mathbb{E}[\chi] = 0.0099$ reproduces Planck's $\approx 1\%$ $p$-value directly from spherical differential geometry. Moreover, SMHW carries a $9.6\times$ larger effective resolution-element density ($\sigma_1^2/\sigma_0^2$) than a Gaussian filter at the same nominal $R$.

### 2.3 Exact Filter-Mismatch SNR Theorem (Resolving Zhang & Huterer 2010)

For a compensated Mexican-hat-shaped spot $s(r) = -(2 - r^2/R^2)e^{-r^2/(2R^2)}$ under a white-noise inner product, exact closed-form correlation coefficients are:

- **Top-Hat disk** of radius $R_d$ ($u = R_d^2/(2R^2)$): $\rho_{\mathrm{TH}}(u) = 2\sqrt{u}\,e^{-u}$, uniquely maximized at $u = 1/2$ ($R_d = R$) with $\rho_{\mathrm{TH},\max} = \sqrt{2/e} = 0.857764$, and collapsing to $\rho_{\mathrm{TH}}(2) = 2\sqrt{2}\,e^{-2} = 0.382786$ at $R_d = 2R$ (the outer Cold Spot angular scale!).
- **Gaussian filter** of width $R_g$ ($\alpha = R^2/R_g^2$): $\rho_{\mathrm{G}}(\alpha) = 2\sqrt{2}\,\alpha^{3/2}/(1+\alpha)^2$, uniquely maximized at $\alpha = 3$ ($R_g = R/\sqrt{3}$) with $\rho_{\mathrm{G},\max} = 3\sqrt{6}/8 = 0.918559$, and dropping to $\rho_{\mathrm{G}}(1) = \sqrt{2}/2 = 0.707107$ at equal scale $R_g = R$.

Thus a pure top-hat or Gaussian filter tuned to the Cold Spot's outer scale loses up to $62\%$ (top-hat at $2R$) or $29\%$ (Gaussian at $R$) of SNR against a ring-compensated cold region, quantitatively explaining why Zhang & Huterer (2010, `arXiv:0908.3988`) found null significance under top-hat/Gaussian disks while SMHW reported $\sim 0.2\%$–$1\%$.

### 2.4 Look-Elsewhere Šidák and Fisher–Brown–Kost–McDermott Bounds

Under $M_{\mathrm{eff}}$ independent trials, the exact Šidák global $p$-value is $p_{\mathrm{global}} = 1 - (1 - p_{\mathrm{local}})^{M_{\mathrm{eff}}}$, crossing $0.05$ at $M_{\mathrm{crit}} = \ln(0.95)/\ln(1 - p_{\mathrm{local}})$:

| Benchmark | $p_{\mathrm{local}}$ | $p_{\mathrm{global}}$ ($M=10$) | $p_{\mathrm{global}}$ ($M=100$) | $M_{\mathrm{crit}}$ ($p_{\mathrm{global}} = 0.05$) |
| --- | ---: | ---: | ---: | ---: |
| Cold Spot SMHW (Planck 2015) | $1.0\times 10^{-2}$ | 0.0956 | 0.6340 | 5.10 |
| Q–O alignment (LB26 SMICA) | $8.0\times 10^{-3}$ | 0.0772 | 0.5521 | 6.39 |
| Q–O alignment (Copi15 PR1) | $2.0\times 10^{-3}$ | 0.0198 | 0.1814 | 25.62 |
| Q–O alignment (Jung24 PR4 SEVEM) | $1.67\times 10^{-3}$ | 0.0166 | 0.1539 | 30.69 |
| dOC04 triple $(C_2, \mathcal{L}_3, \theta_{23})$ | $4.17\times 10^{-5}$ | $4.17\times 10^{-4}$ | 0.0042 | 1230.03 |
| JCS23 4-anomaly claim (`arXiv:2310.12859`) | $3.0\times 10^{-8}$ | $<10^{-6}$ | $3\times 10^{-6}$ | $1.71\times 10^6$ |

For Fisher's combination $X = -2\sum_{i=1}^k \ln p_i$: the dOC04 triple gives $X = 20.1716$ ($p = 2.581\times 10^{-3}$); adding Cold Spot ($p=0.01$) gives $X = 29.3820$ ($p = 2.717\times 10^{-4}$ at $\rho = 0$), which inflates via Brown–Kost–McDermott covariance correction to $8.857\times 10^{-4}$ ($\rho = 0.1$), $2.021\times 10^{-3}$ ($\rho = 0.2$), $3.717\times 10^{-3}$ ($\rho = 0.3$), and $8.595\times 10^{-3}$ ($\rho = 0.5$). This cleanly separates single-anomaly *a posteriori* fragility ($M_{\mathrm{crit}} \sim 5$–$31$) from genuine multi-anomaly tension *if* pairwise correlations are truly negligible (`arXiv:2310.12859`).

---

## Theorem 3 — Exact Linear ISW, Second-Order Rees–Sciama, Void Rarity, Lensing Ratio, and Cosmic Texture Certificates

**Generator:** `scripts/prove_theorem_3.py` $\to$ `data/theorem_3_isw_rees_sciama_lensing.json`.

Using Planck 2018 flat $\Lambda$CDM ($\Omega_m = 0.315$, $\Omega_\Lambda = 0.685$, $h = 0.674$, $\Omega_b = 0.049$, $n_s = 0.965$, $\sigma_8 = 0.811$, $T_0 = 2.72548\,\mathrm{K}$), 80-dps `mpmath` certifies:
- Conformal time $H_0\tau(a) = \tfrac{2\sqrt{a}}{\sqrt{\Omega_m}}\,{}_2F_1(\tfrac{1}{2}, \tfrac{1}{6}; \tfrac{7}{6}; -\tfrac{\Omega_\Lambda}{\Omega_m}a^3)$ matches direct quadrature across $z \in \{0, 0.15, 0.22, 1, 1090\}$ with max relative error `1.703e-81` ($H_0\tau_0 = 3.24018274125296267$, $H_0\chi_{\mathrm{SLS}} = 3.13229742389875261$).
- Linear growth factor $D_+(1) = 0.787812602185596777$, $f(1) = 0.527103202354558003$, satisfying the growth ODE with max residual `6.235e-37`.

### 3.1 Compensated-Void Cancellation Theorem and ISW/Rees–Sciama/Lensing Table

Matching `arXiv:1408.4720` eq. (`eq:deltadef`), consider a compensated Gaussian void $\delta(r) = -\delta_0\bigl(1 - \tfrac{2r^2}{3r_0^2}\bigr)e^{-r^2/r_0^2}$ (Gaussian potential width $r_V = r_0/\sqrt{2}$, enclosed mass $\int_0^\infty r^2\delta(r)\,dr = 0$ identically, top-hat average $\bar{\delta}(<r_0) = -\delta_0/e$). SymPy verifies the exact Poisson potential $\Phi_0(r) = \tfrac{1}{2}\Omega_m H_0^2 r_V^2 \delta_0 e^{-r^2/(2r_V^2)}$ (zero $1/r$ tail!), the line-of-sight integral $\sqrt{2\pi}\,r_V$, and the exact `arXiv:2211.16139` eq. (33) $\Upsilon_0$ source Laplacian. At second order, spherical void evolution gives $\delta_2 = +\tfrac{17}{21}\delta_{\mathrm{lin}}^2$ (Gaussian width $r_V/\sqrt{2}$, carrying an exact factor $1/2$ in central potential). Full 48-point Gauss–Legendre line-of-sight integration yields:

| Void model | $r_0$ ($h^{-1}$Mpc) | $\delta_0$ | $z_V$ | $\Delta T_{\mathrm{ISW}}$ ($\mu$K) | $\Delta T_{\mathrm{RS}}$ ($\mu$K) | $\Delta T_{\mathrm{tot}}$ ($\mu$K) | RS/ISW | Frac. of $-150\,\mu$K | $\kappa_0$ | $\kappa_0/(\Delta T_{\mathrm{ISW}}/T_0)$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Finelli14/Nadathur14 | 195 | $-0.25$ | 0.155 | $-20.089$ | $-0.788$ | $-20.877$ | 0.0392 | 0.1392 | $-0.001372$ | 186.11 |
| DES22 shallow | 200 | $-0.20$ | 0.150 | $-17.447$ | $-0.533$ | $-17.980$ | 0.0305 | 0.1199 | $-0.001090$ | 170.31 |
| DES22 deep | 220 | $-0.30$ | 0.150 | $-34.776$ | $-1.594$ | $-36.369$ | 0.0458 | 0.2425 | $-0.001798$ | 140.91 |
| Eridanus ($z=0.22$) | 220 | $-0.25$ | 0.220 | $-26.460$ | $-1.405$ | $-27.865$ | 0.0531 | 0.1858 | $-0.002161$ | 222.58 |
| Cold-Spot-sat. ($z=0.155$) | 335 | $-0.50$ | 0.155 | $-196.714$ | $-15.826$ | $-212.539$ | 0.0805 | 1.4169 | $-0.004660$ | 64.56 |
| Cold-Spot-sat. ($z=0.30$) | 350 | $-0.50$ | 0.300 | $-192.017$ | $-27.067$ | $-219.084$ | 0.1410 | 1.4606 | $-0.009151$ | 129.89 |

Note the exact thin-void analytic formula reproduces `Finelli14/Nadathur14` to `0.07%` (`-20.075` vs. `-20.089` $\mu$K), and the linear-order lensing-to-ISW ratio $\kappa_0/(\Delta T_{\mathrm{ISW}}/T_0)$ is strictly $\delta_0$-independent (relative shift `0.000e+00` between $\delta_0 = -0.10$ and $-0.40$).

### 3.2 BBKS+Sugiyama Void Rarity and Cosmic Texture Certificates

Using the Sugiyama (1995) baryon-corrected BBKS transfer ($\Gamma = \Omega_m h\exp(-\Omega_b - \sqrt{2h}\,\Omega_b/\Omega_m) = 0.1688$) normalized to $\sigma_8 = 0.811$, the top-hat rarity $\nu = |\bar{\delta}(<r_0)|/\sigma(r_0, z)$ shows:
- $r_0 = 100\,h^{-1}$Mpc, $\delta_0 = -0.25$, $z=0.155$: $\nu = 1.61\sigma$ ($\sim 121$ expected in $z<0.5$).
- $r_0 = 150\,h^{-1}$Mpc, $\delta_0 = -0.25$, $z=0.155$: $\nu = 2.90\sigma$ ($\sim 1.27$ expected in $z<0.5$).
- $r_0 = 195\,h^{-1}$Mpc, $\delta_0 = -0.25$, $z=0.155$: $\nu = 4.33\sigma$ ($p = 7.45\times 10^{-6}$, `2.29e-3` expected in $z<0.5$).
- $r_0 = 220\,h^{-1}$Mpc, $\delta_0 = -0.30$, $z=0.150$: $\nu = 6.27\sigma$.
- Cold-Spot-saturating voids ($r_0 = 335$–$350\,h^{-1}$Mpc, $\delta_0 = -0.50$): $\nu = 20.84\sigma$ to $24.22\sigma$ ($p < 10^{-96}$), decisively excluded in $\Lambda$CDM.

For the collapsing cosmic texture template (`arXiv:0710.5737`, `arXiv:2505.08761` eqs. (1)–(3)), SymPy verifies exact $C^0$ and $C^1$ continuity at $\theta_* = \tfrac{\sqrt{3}}{2}\theta_T$ for both $\Delta T/T(\theta)$ and lensing deflection $\alpha(\theta)$, with exact inner potential $\Theta_{\mathrm{in}}(\theta) = \tfrac{\sqrt{2}}{2}\epsilon\bigl(\sqrt{4\theta^2+\theta_T^2}-\theta_T\bigr)$ and $D_{LS}/D_S = 1$ upper bound $\alpha_{\max} \le 19.45''$ (reduced below $\sim 6''$ by cosmological distance ratio $D_{LS}/D_S < 1$, matching `arXiv:2505.08761`).

---

## Theorem 4 — Conditional $E \mid T$ Polarization Discriminant and LiteBIRD Fluke-Hypothesis Theorem

**Generator:** `scripts/prove_theorem_4.py` $\to$ `data/theorem_4_polarization_fluke_snr.json`.

### 4.1 Exact Neyman–Pearson SNR and KL Divergence

Under statistically isotropic $\Lambda$CDM ($H_0$, primordial fluke), $a_{\ell m}^E \mid a_{\ell m}^T \sim \mathcal{N}\bigl(\tfrac{C_\ell^{TE}}{C_\ell^{TT}}a_{\ell m}^T,\, C_\ell^{EE}(1-r_\ell^2) + N_\ell^{EE}\bigr)$ with $r_\ell = C_\ell^{TE}/\sqrt{C_\ell^{TT}C_\ell^{EE}}$. Against a late-time secondary or unpolarized foreground source contaminating $T$ with fraction $f_{\mathrm{sec}}$ ($H_1$: mean reduced by $1 - f_{\mathrm{sec}}$), SymPy proves exact per-mode expected SNR and KL divergence:

$$\mathbb{E}[\mathrm{SNR}^2] = \frac{f_{\mathrm{sec}}^2 r_\ell^2}{1 - r_\ell^2 + N_\ell^{EE}/C_\ell^{EE}}, \qquad D_{\mathrm{KL}}(H_0 \| H_1) = \frac{1}{2}\mathrm{SNR}^2.$$

### 4.2 Low-$q_2$ Quadrupole Alignment Collapse Theorem

If the observed temperature quadrupole power is suppressed to $q_2 = D_2^{\mathrm{obs}}/D_2^{\Lambda\mathrm{CDM}}$, the effective temperature-correlated fraction of $E_2$ variance collapses strictly as

$$r_{2,\mathrm{eff}}^2 = \frac{q_2 r_2^2}{q_2 r_2^2 + (1 - r_2^2) + N_2^{EE}/C_2^{EE}}.$$

In the cosmic-variance limit ($N_2^{EE} = 0$) at representative reionization $r_2 = 0.65$:
- $q_2 = 1.00 \implies r_{2,\mathrm{eff}} = 0.6500$, aligned $E_2$ variance $= 42.25\%$.
- $q_2 = 0.35 \implies r_{2,\mathrm{eff}} = 0.4515$, aligned $E_2$ variance $= 20.39\%$.
- $q_2 = 0.25 \implies r_{2,\mathrm{eff}} = 0.3932$, aligned $E_2$ variance $= 15.46\%$ ($84.54\%$ uncorrelated!).
- $q_2 = 0.17 \implies r_{2,\mathrm{eff}} = 0.3326$, aligned $E_2$ variance $= 11.06\%$ ($88.94\%$ uncorrelated!).

This proves quantitatively from first principles why `arXiv:2508.16451` (Banday et al., LiteBIRD JCAP 2026) finds that neither $E$-mode-only nor $T$–$E$ alignment statistics can reject the fluke hypothesis for the $\ell = 2, 3$ alignment.

### 4.3 Cold Spot Radial-Stokes $Q_r$ Fluke-Rejection Power & Antiderivative Certificate

Using exact one-sided $z_{0.99} = 2.3263478740408411$ (certified to $<10^{-75}$) and the LiteBIRD 2026 radial-Stokes benchmarks (`arXiv:2508.16451`, Table `tab:peak_amplitude`):

| Case | $\mathrm{SNR}_{\mathrm{eff}}$ | $D_{\mathrm{KL}}$ (nats) | $P(\text{rej. fluke at } 99\%\text{ CL}\mid H_1)$ | $P(\text{det. } >3\sigma\mid H_0)$ | Chernoff UB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Planck-degraded ($\mathrm{SNR}=1.5$) | 1.50 | 1.125 | 0.2043 | 0.0668 | 0.7548 |
| Partial sky ($\mathrm{SNR}=2.0$) | 2.00 | 2.000 | 0.3721 | 0.1587 | 0.6065 |
| Threshold ($\mathrm{SNR}=3.0$) | 3.00 | 4.500 | 0.7497 | 0.5000 | 0.3247 |
| LiteBIRD Peak 4 ($\mathrm{SNR}=4.10$) | 4.10 | 8.405 | 0.9619 | 0.8643 | 0.1223 |
| LiteBIRD Peak 5 / Cold Spot ($f_{\mathrm{sec}}=1.0$) | 4.76 | 11.329 | **0.9925** | **0.9608** | 0.0589 |
| LiteBIRD Peak 5 ($f_{\mathrm{sec}}=0.8$) | 3.81 | 7.250 | 0.9308 | 0.7905 | 0.1632 |
| LiteBIRD Peak 5 ($f_{\mathrm{sec}}=0.5$) | 2.38 | 2.832 | 0.5214 | 0.2676 | 0.4926 |

Separately, SymPy + 85-dps `mpmath` verify the LiteBIRD 2026 (`arXiv:2508.16451`, `appendix_LSP_equations.tex`) associated-Legendre antiderivative $I_\ell^2(\mu)$ identically ($\frac{d}{d\mu}[\dots] - P_\ell^2(\mu) = 0$) for all $\ell = 2,\dots,10$, with max FTC-vs-quadrature discrepancy `8.249e-83` on $[\cos 12^\circ, \cos 4^\circ]$.

---

## Theorem 5 — Verbatim Primary-Source Direct LaTeX Audit (24 Opened arXiv Papers, 2003–2026)

**Generator:** `scripts/audit_literature.py` $\to$ `data/theorem_5_literature_audit.json`.

All 24 open-access arXiv `.tex` sources (`astro-ph/0307282`, `astro-ph/0310273`, `astro-ph/0403353`, `astro-ph/0405341`, `astro-ph/0405631`, `math-ph/0408046`, `astro-ph/0508047`, `0710.5737`, `0908.3988`, `1002.4029`, `1305.5527`, `1311.4562`, `1408.4720`, `1504.02076`, `1510.07929`, `1906.02552`, `2112.07699`, `2211.16139`, `2305.00268`, `2310.12859`, `2406.11543`, `2505.08761`, `2506.22795`, `2508.16451`) were opened directly in scratch (deleted prior to commit; zero `.tex` redistributed). Seven SymPy-verified catches (`C1`–`C7`) were recorded:

| ID | arXiv ID | Location | Severity | Verified finding |
| --- | --- | --- | --- | --- |
| `C1` | `1504.02076` | eq. (6) | Dimensional factor erratum | $K$ written with $T_0^2$ in denominator multiplying dimensionless $\delta T/T_0$, giving $K_{\mathrm{paper}}/K_{\mathrm{true}} = 1/T_0$. Eqs. (7)–(8) with $Q(\nu') = (x/2)\coth(x/2)$ are exact. |
| `C2` | `2505.08761` | unnumbered $N_\ell$ eq. | Formula exponent erratum | Combined noise $N_\ell = [\sum_i N_{\ell,i}^{-2}]^{-1/2}$ uses $(-2, -1/2)$ instead of inverse-variance $(-1, -1)$, overestimating noise by $\sqrt{K}$ for $K$ identical channels ($\sqrt{2}$ at $K=2$), and mixes $\sigma_{\theta,i}$ vs. $\theta_i$. |
| `C3` | `2211.16139` | eq. (27) (`deltaT_RS`) | Dimensional nesting erratum | Dimensionless integrated square $[I_1]^2$ is nested inside $\int d\tau\,(\dots)$ (belongs outside as $\tfrac{1}{2}I_1^2$; dropped as negligible). Eqs. (28) and (33) for $\Upsilon_0$ and $\Delta T^{\mathrm{RS}}$ passed SymPy identically. |
| `C4` | `2508.16451` | `appendix_LSP_equations.tex` ($C_{ij}^{\mathrm{intr}}$) | Index typo | Stray prime $\ell'$ in single-sum covariance $\sum_{\ell=2} b_\ell^2 C_\ell^{EE}\widehat{\Delta I_\ell^2}(\hat{\mu}_i)\widehat{\Delta I_{\ell'}^2}(\hat{\mu}_j)$ (should be $\ell$). Both $I_\ell^2(\mu)$ and $B_{\ell\ell'}$ passed exact verification. |
| `C5` | `1408.4720` | `eq:LTB_eom` & cLTB $M(r)$ vs. `eq:rhoandM` | Internal $G$ inconsistency | `eq:LTB_eom` and cLTB $M(r) = \tfrac{4\pi G r^3}{3}\bar{\rho}(t_0)$ use geometric mass $GM$, whereas `eq:rhoandM` divides by $4\pi G R^2 R_{,r}$ (requiring physical mass $M$). |
| `C6` | `astro-ph/0307282` | $C_\ell$ definition | Summation-limit swap | Written $C_\ell = (2\ell+1)^{-1}\sum_{\ell=-m}^m |a_{\ell m}|^2$ instead of $\sum_{m=-\ell}^\ell |a_{\ell m}|^2$. |
| `C7` | `2506.22795` vs. `2406.11543` vs. `2508.16451` | Cross-release Q–O audit | Methodological reconciliation | PR4 `Commander` PT without foreground-bias correction gives $\theta_{23} = 14.8^\circ$ ($p = 0.035$ ideal, $0.08$ FFP2020; exact uniform $1 - \cos 14.8^\circ = 0.0332$), whereas PR4 `SEVEM` $S_{\mathrm{QO}}$ gives $1/600$ ($0.17\%$) and PR3 inpainted `SMICA` gives $9^\circ$ ($p = 0.008$). |

---

## Monte Carlo Cross-Check

A deterministic 16-core CPU Monte Carlo suite (`scripts/run_pc125_mc.py`, fixed `SeedSequence` seeds `125001`–`125200`, wall time `15.47 s`, exit `0:0`, output `data/mc_verification_summary.json`) independently cross-checks Theorems 1, 2, and 4:

### Part A — Exact Multipoles, Bijection, and Copi–Huterer–Schwarz–Starkman Quantiles

- **`4,000,000` isotropic $\mathrm{GOE}_3$-traceless quadrupoles:** $\hat{\mathbb{E}}[x] = 0.339830$ (exact $9-5\sqrt{3} = 0.339746$), $\widehat{\mathrm{Var}}[x] = 0.053282$ (exact `0.053307`), $\hat{\mathbb{E}}[\mathcal{L}_2] = 3.799956$ (exact $19/5 = 3.800000$), $\widehat{\mathrm{Var}}[\mathcal{L}_2] = 0.045697$ (exact $8/175 = 0.045714$), max CDF error `5.491e-4`, 20-bin $\chi^2 = 19.666$ ($19$ dof).
- **Exact Maxwell–Power-Tensor bijection (`5,000` realizations):** $\max|\mathcal{L}_2^{\mathrm{PT}} - 12/(3+x^2)| = 3.997\times 10^{-15}$, $\max(1 - |\hat{\mathbf{e}}_2\cdot\hat{\mathbf{w}}_{12}|) = 7.772\times 10^{-16}$.
- **`250,000` $(\ell = 2, \ell = 3)$ Power Tensor pairs:** $\mathcal{L}_2 \in [3.0040, 4.0000]$, $\mathcal{L}_3 \in [4.0436, 8.9999]$ (quantiles `[5%, 50%, 95%, 99%] = [5.459, 7.331, 8.697, 8.898]`), Power Entropies $\bar{S}(2) = 0.8205$, $\bar{S}(3) = 0.8799$; $\hat{\mathbb{E}}[|\hat{\mathbf{e}}_2\cdot\hat{\mathbf{e}}_3|] = 0.499897$, $\hat{P}(\theta_{23} \le 9^\circ) = 0.012216$ (exact `0.012312`), $\hat{P}(\theta_{23} \le 14.8^\circ) = 0.032904$ (exact `0.033177`), $\hat{P}(\theta_{23} \le 5^\circ) = 0.003832$ (exact `0.003805`); empirical correlations $\rho(\mathcal{L}_2, \mathcal{L}_3) = 0.00055$, $\rho(\mathcal{L}_2, |\hat{\mathbf{e}}_2\cdot\hat{\mathbf{e}}_3|) = -0.00389$, $\rho(\mathcal{L}_3, |\hat{\mathbf{e}}_2\cdot\hat{\mathbf{e}}_3|) = 0.00070$.
- **`20,000` exact Maxwell multipole-vector triples:** unnormalized $S_{\mathrm{QO}}$ quantiles `[50%, 90%, 95%, 99%, 99.5%, 99.8%, 99.9%] = [0.45269, 0.63349, 0.68618, 0.76792, 0.79167, 0.81569, 0.82647]`, versus unit-vector $S_{\mathrm{QO}}^{\mathrm{unit}}$ `[0.48881, 0.69787, 0.77383, 0.90862, 0.94104, 0.96236, 0.97604]` and $S_{\mathrm{O}}$ `[50%, 90%, 95%, 99%] = [0.69645, 0.80483, 0.82878, 0.85379]`.

### Part B — Full-Sky Spherical GKF Verification (`16,000` Maps, $\ell_{\max} = 40$, $96\times 192$ Grid)

| Filter ($4{,}000$ maps each) | $\sigma_1^2/\sigma_0^2$ | $\mathbb{E}[\chi_{\mathrm{MC}}]$ ($\nu = 4.0$) | $\mathbb{E}[\chi_{\mathrm{GKF}}]$ ($\nu = 4.0$) | $\mathbb{E}[\chi_{\mathrm{MC}}]$ ($\nu = 4.5$) | $\mathbb{E}[\chi_{\mathrm{GKF}}]$ ($\nu = 4.5$) | $P_{\max}^{\mathrm{MC}}(\ge 4.5)$ | Global max med / 99% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| SMHW ($R = 4^\circ$) | 211.95 | 0.1468 | 0.2270 | 0.0135 | 0.0305 | 0.0133 | `3.57` / `4.55` |
| SMHW ($R = 5^\circ$) | 135.87 | 0.0953 | 0.1455 | 0.0108 | 0.0196 | 0.0108 | `3.46` / `4.51` |
| Top-Hat ($R = 5^\circ$) | 54.89 | 0.0315 | 0.0588 | 0.0053 | 0.0079 | 0.0050 | `3.09` / `4.29` |
| Gaussian ($R = 5^\circ$) | 22.07 | 0.0103 | 0.0237 | 0.0015 | 0.0032 | 0.0015 | `2.79` / `4.01` |

Discrete Gauss–Legendre pixelization modestly attenuates the narrowest high-$\nu$ peak tips relative to the continuous smooth-field GKF upper bound, while preserving the exact strict filter ordering SMHW($4^\circ$) $>$ SMHW($5^\circ$) $>$ Top-Hat($5^\circ$) $>$ Gaussian($5^\circ$) and reproducing the $\sim 1\%$ global $p$-value of a $4.5\sigma$ SMHW Cold Spot directly from Gaussian isotropic skies.

### Part C — Polarization Alignment Collapse and Neyman–Pearson Power (`100k` / `200k` Draws)

- **Quadrupole $T_2$–$E_2$ alignment ($r_2 = 0.65$, $100{,}000$ draws):** dropping $q_2$ from $1.00$ to $0.25$ reduces $\hat{\mathbb{E}}[|\hat{\mathbf{n}}_2^T\cdot\hat{\mathbf{n}}_2^E|]$ from `0.6656` (median `0.7517`, $P(>0.988) = 0.0416$) to `0.5566` (median `0.5867`, $P(>0.988) = 0.0184$, close to the uniform null `0.0123`).
- **Peak 5 / Cold Spot (`SNR = 4.76`, $200{,}000$ draws):** $P(\text{rej. fluke } 99\%\text{ CL}\mid H_1) = 0.99246$ (exact `0.992526`); $P(\text{det. } >3\sigma\mid H_0) = 0.96101$ (exact `0.960796`).

---

## Reproduction and Verification

```bash
PYTHONDONTWRITEBYTECODE=1 bash verify.sh
```

`scripts/check_all.py` refuses optimized mode (`-O`), independently re-verifies Theorems 1–5 with SymPy, `mpmath`, and `python-flint` Arb, enforces `PYC_COUNT=0`, `LEAK_HITS=0`, balanced `$` / `$$` across all Markdown files, exact byte/SHA-256 `manifest.json` integrity, and passes a `20/20` adversarial tamper suite.
