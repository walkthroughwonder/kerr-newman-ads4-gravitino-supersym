# Full-Spacetime 2D $(r,\theta)$ Spin-3/2 Rarita–Schwinger Gravitino Zero Modes, Exact $S_T/S_C$ Symmetries, and the $\mathcal{N}=2$ Super-Schwarzian ($\mathrm{SU}(1,1|1)$) on 1/4-BPS 4D Kerr–Newman–AdS₄

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24760109.svg)](https://doi.org/10.5281/zenodo.24760109)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Standalone, zero-finite-difference 2D $(r,\theta)$ 16-component coupled Rarita–Schwinger gravitino spectral solver, exact symmetry proofs, converged datasets, publication manuscript, and 14-gate non-circular verification harness on rotating charged 4D Kerr–Newman–$\mathrm{AdS}_4$ black holes in $\mathcal{N}=2$ gauged supergravity — completing the full $\mathrm{SU}(1,1|1)$ Super-Schwarzian supermultiplet alongside Paper I ([`10.5281/zenodo.24717016`](https://doi.org/10.5281/zenodo.24717016)) and Paper II ([`10.5281/zenodo.24738198`](https://doi.org/10.5281/zenodo.24738198)).

## Headline Discoveries (`14/14` Non-Circular Audit Gates Passing)

1. **Zero-FD 4D $\mathcal{N}=2$ Integrability & 16-Component Operator $\mathcal{D}_{3/2}$ (`P3-01` & `P3-02`):**
   - Exact Carter-tetrad supercovariant derivative $\hat{D}_a = \nabla_a + \mathrm{i} q_R A_a + \frac{1}{2L}\gamma_a - \frac{\mathrm{i}}{4}(q_R L) F_{cd}\gamma^{cd}\gamma_a$ ($q_R = \mp 1/L$, $\sigma_q \equiv -q_R L = \pm 1$) verified via $[\hat{D}_a, \hat{D}_b]\epsilon = 0$: exact 1/2-BPS flat RN (`nullity = 2`, `3.7×10⁻¹⁷`) and exact 1/4-BPS KN–$\mathrm{AdS}_4$ (`nullity = 1` complex per supercharge, `2.7×10⁻¹⁶`, $m_\phi = +1/2$ for $q_R = -1/L$).
   - Gauge-fixed 16-component operator $(\mathcal{D}_{3/2}\tilde\psi)_a = (\not{\!\mathcal{D}} + 1/L)\tilde\psi_a - \mathrm{i}(q_R L)(F_{ac} + \tilde{F}_{ac}\gamma_5)\tilde\psi^c$ passes 5-geometry local-SUSY intertwining (`1.56×10⁻¹²`) and adjoint $\gamma$-trace intertwining (`6.52×10⁻¹³`).
2. **Exact $S_T/S_C$ Operator Symmetries & Strict Thermal Pair-Determinant Positivity (`P3-08`):**
   - Proved two exact pointwise symmetries on generic rotating charged 4D KN–$\mathrm{AdS}_4$ (`0.00e+00` operator error, `≤ 4.3×10⁻¹⁰` 2D spectral error): anti-linear $\mathcal{PT}$ time-reversal $S_T = \operatorname{diag}(+,+,+,-)\otimes\gamma_1\gamma_5$ forcing $\lambda_{-n_\tau} = \overline{\lambda_{+n_\tau}}$, and linear $\mathcal{CP}$ charge conjugation $S_C = \operatorname{diag}(-,+,+,-)\otimes\gamma_0\gamma_3$ forcing $\lambda_{-n_\tau,-m_\phi,-q_R} = \lambda_{+n_\tau,+m_\phi,+q_R}$.
   - Guarantees strictly real and positive thermal one-loop gravitino pair determinants $\lambda_{+|n_\tau|}\lambda_{-|n_\tau|} = |\lambda_{+|n_\tau|}|^2 > 0$ at every Matsubara level (both at 1/4-BPS and off-BPS).
3. **First 2D $(r,\theta)$ Spin-3/2 Super-Schwarzian Zero Modes & Exact Wavefunction Anatomy (`P3-03`, `P3-04`, `P3-09`):**
   - Tightened `(38×12)` 3-grid convergence `1.64×10⁻⁴`, $\sigma_r$-invariance `1.18×10⁻⁴`, $\gamma$-trace squared norm fraction `5.45×10⁻⁹`, direct 2D covariant/supercovariant transversality `1.33×10⁻⁴` / `1.47×10⁻⁴`, and $L = 2$ scale invariance `1.89×10⁻¹⁰`.
   - Exact 2D $\mathrm{AdS}_2$ discrete-series radial profile $(1+z/2)^{-3}$ (`1.90×10⁻⁴`) and rotating 1/4-BPS polar chirality profile (`1.38×10⁻³`).
4. **Universal Conjugated CCMM Dispersion Theorem, 3-Path Independence, 7-Radius Curve & Off-BPS V-Cone (`P3-05`–`P3-07`, `P3-12`):**
   - Exact conjugated dispersion law $\lambda_{n_\tau,\sigma_q} = \mathcal{C}_{\operatorname{sgn}(n_\tau)\sigma_q}\!\big(\frac{\Delta z(x)}{2\pi}[2\pi|n_\tau| T_H + \mathrm{i}((\Phi_e - 1) - \frac{1}{2}(\Omega_H L - 1))]\big)$ across $n_\tau = \pm\frac{3}{2}\dots\pm\frac{9}{2}$, three thermodynamic paths (`Δz` spread `3.22×10⁻⁴`), and all 7 converged radii `x = r_+/L ∈ [0.20, 0.85]` matching the exact Path-A analytic identity $z_0/\Delta z = -\mathrm{i} x/(1+x^2)$ to `max|Re| = 1.68×10⁻³`, `max|Im − CCMM| = 1.03×10⁻³`.
   - Symmetric off-BPS V-cone mass gap along $a/L \in [0, 0.70]$ closing exclusively at exact 1/4-BPS (`1.0×10⁻⁴ → 0`, `0.08%` CCMM match).
5. **Exact 1/4-BPS Chiral Selection Rule, Converged Ghost Exclusion & Full $\mathrm{SU}(1,1|1)$ $\ln T_H$ Cancellation (`P3-10`, `P3-11`, `P3-13`):**
   - Exclusively locked chiralities $q_R m_\phi = -\frac{1}{2L}$ carry $O(T_H)$ zero modes at $|n_\tau| \ge \frac{3}{2}$ ($n_\tau = \pm\frac{1}{2}$ gapped at `0.966/L`, wrong chirality `≥ 0.705/L`), converged `(26×10)` spin-1/2 FP (`+2/L`) and NK (`-2/L`) ghosts across all 8 sectors are strictly gapped (`≥ 1.8295/L`, exact $\gamma_5$ pairing `≤ 7.2×10⁻¹²`), neutral Kerr–$\mathrm{AdS}_4$ gravitini remain strictly physical (`max g_tr = 1.65×10⁻²`) and gapped (`≥ 0.6716/L`), directly confirming $\mathrm{SL}(2,\mathbb{R})[+3/2] + U(1)_R[+1/2] - 4\text{ Chiral SUSY}[-2] \equiv 0$.

## Quick Verification

```bash
bash reproduce_all.sh --verify-fast
```

Runs both live zero-FD operator self-audits (`p3_00` Killing spinor integrability and `p3_01` 5-geometry 16-component Rarita–Schwinger intertwining), all **14 non-circular verification gates** (`src/verify_all_paper3.py`), and full SHA-256 verification of `MANIFEST_SHA256.txt` in under 10 seconds (requires Python 3.10+, `numpy`, `scipy`, `matplotlib`). Pass `--full` to recompute every dataset and re-render both figures from scratch.

## Repository Structure & Provenance

- `paper/` — 12-page publication manuscript (`paper.tex`, `references.bib`, compiled `kerr_gravitino_paper3_2026.pdf`, 300-DPI print figure).
- `src/` — Self-contained zero-FD Carter-tetrad Rarita–Schwinger solvers, 100% JSON-driven figure renderer, `verify_all_paper3.py`, and vendored shared Carter-tetrad/Chebyshev helpers (`cheb_utils.py`, `f2_kn_ads4_tetrad_operator.py`) from Companion Paper II (`10.5281/zenodo.24738198`).
- `data/` — Archived Paper III JSON datasets (`p3_05`–`p3_09`) plus `data/ref_paper2/` (two vendored Paper II JSONs used exclusively for the spin-1 $U(1)_R$ and spin-2 Schwarzian comparison bars in Fig. 1(d)).
- `figures/` — 100% JSON-driven Dark OLED and White Print 4-panel discovery figures.
- `MANIFEST_SHA256.txt` — Cryptographic SHA-256 hashes of all tracked artifacts.
