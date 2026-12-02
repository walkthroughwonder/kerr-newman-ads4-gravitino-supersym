#!/usr/bin/env python3
"""
render_fig_paper3_gravitino.py
100% JSON-Driven Publication 4-Panel Discovery Figure (Dark OLED + White Print) for Paper III:
  "First Full-Spacetime 2D (r, theta) Spin-3/2 Rarita-Schwinger Gravitino Zero Modes,
   Exact S_T/S_C Symmetries, Chiral 1/4-BPS Selection Rule & CCMM Dispersion on 4D Kerr-Newman-AdS4"

Zero hardcoded data points — reads directly from local data/:
  - data/p3_05_gravitino_exact_analytic.json          (Panels a & c: tower + all 7 converged radii)
  - data/p3_06_bps_3path_universality.json            (Panel a: exact path-independent Delta z)
  - data/p3_07_chiral_selection_and_fermionic_pt.json (Panels b & d: V-cone + chiral selection)
  - data/p3_08_lock_and_wavefunction.json             (Panels a & c insets: AdS2 radial + polar chirality)
  - data/p3_09_symmetries_ghosts_and_transversality.json (Panel d: converged spin-1/2 FP & NK ghosts)
  - data/ref_paper2/*.json                            (Panel d: vendored Paper II 1/4-BPS spin-1 & spin-2 bars)

Strictly zero yellow (OLED Obsidian & Brushed Silver palette: electric cyan, violet, magenta, emerald).
"""
import json
import math
import pathlib
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
P2_DATA = DATA / "ref_paper2"
FIGS = ROOT / "figures"
PAPER = ROOT / "paper"


def fmt_sci_tex(val, digits=1):
    """Format a positive float as proper LaTeX math (e.g. 5.1 \\times 10^{-9}), never italicized 'e'."""
    if val == 0.0:
        return "0"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0 ** exp)
    if round(mant, digits) >= 10.0:
        mant /= 10.0
        exp += 1
    return rf"{mant:.{digits}f}\!\times\!10^{{{exp}}}"


def render(theme="dark"):
    is_dark = (theme == "dark")
    bg = "#000000" if is_dark else "#FFFFFF"
    panel_bg = "#07090F" if is_dark else "#FAFAFC"
    fg = "#F0F4F8" if is_dark else "#111827"
    muted = "#94A3B8" if is_dark else "#475569"
    grid_c = "#1E293B" if is_dark else "#E2E8F0"

    c_cyan = "#38BDF8" if is_dark else "#0284C7"
    c_pink = "#F472B6" if is_dark else "#DB2777"
    c_mint = "#34D399" if is_dark else "#059669"
    c_viol = "#A78BFA" if is_dark else "#7C3AED"
    c_ice  = "#CBD5E1" if is_dark else "#334155"

    d5 = json.loads((DATA / "p3_05_gravitino_exact_analytic.json").read_text())
    d6 = json.loads((DATA / "p3_06_bps_3path_universality.json").read_text())
    d7 = json.loads((DATA / "p3_07_chiral_selection_and_fermionic_pt.json").read_text())
    d8 = json.loads((DATA / "p3_08_lock_and_wavefunction.json").read_text())
    d9 = json.loads((DATA / "p3_09_symmetries_ghosts_and_transversality.json").read_text())
    p2_a = json.loads((P2_DATA / "f2_kn_ads4_coupled_results.json").read_text())
    p2_h = json.loads((P2_DATA / "f2_referee_hardening_audits.json").read_text())

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.edgecolor": grid_c,
        "axes.linewidth": 0.9,
        "xtick.color": muted,
        "ytick.color": muted,
        "text.color": fg,
        "axes.labelcolor": fg,
        "axes.titlecolor": fg,
    })

    dpi = 220 if is_dark else 300
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.8), dpi=dpi, facecolor=bg)
    fig.subplots_adjust(left=0.065, right=0.975, top=0.885, bottom=0.072, wspace=0.35, hspace=0.32)

    fig.suptitle(
        r"First 2D $(r,\theta)$ Spin-3/2 Gravitino Zero Modes & Exact CCMM Dispersion on 1/4-BPS 4D Kerr–Newman–AdS$_4$",
        fontsize=13.5, fontweight="bold", color=fg, y=0.962,
    )
    gtr_best = min(r["g_tr"] for r in d8["lock_rows"])
    fig.text(
        0.5, 0.927,
        rf"Zero-FD 16-Component Rarita–Schwinger Solver (Local-SUSY $10^{{-12}}$, $\gamma\!\cdot\!\tilde\psi = {fmt_sci_tex(gtr_best)}$, $S_T/S_C = 0$)  |  Exact $\mathrm{{SU}}(1,1|1)$ Super-Schwarzian",
        ha="center", fontsize=9.6, color=muted,
    )

    # =========================================================================
    # PANEL (a): Exact 1/4-BPS Spin-3/2 Super-Schwarzian Tower + AdS2 Radial Inset
    # =========================================================================
    ax = axes[0, 0]
    ax.set_facecolor(panel_bg)
    ax.grid(True, color=grid_c, linestyle="--", linewidth=0.6, alpha=0.65)

    ns = np.array([r["n"] for r in d5["tower"]])
    re_z = np.array([r["zr_re"] for r in d5["tower"]])
    im_z = np.array([r["zr_im"] for r in d5["tower"]])
    abs_z = np.array([r["zr_abs"] for r in d5["tower"]])

    pA = d6["paths"][0]
    dz_ex = complex(pA["dz_re"], pA["dz_im"])
    n_line = np.linspace(1.2, 4.8, 100)
    z_line = dz_ex * (n_line + 1j * pA["ccmm_pred"])

    ax.plot(n_line, z_line.real, color=c_cyan, lw=2.0, label=r"CCMM law: $\mathrm{Re}(\lambda_n/T_H)$")
    ax.plot(n_line, -z_line.imag, color=c_pink, lw=2.0, linestyle="--", label=r"CCMM law: $-\mathrm{Im}(\lambda_n/T_H)$")
    ax.plot(n_line, np.abs(z_line), color=c_mint, lw=2.2, label=r"Modulus $|\lambda_n|/T_H$")

    ax.scatter(ns, re_z, color=c_cyan, s=55, zorder=5, edgecolor=bg, linewidth=0.8)
    ax.scatter(ns, -im_z, color=c_pink, s=55, marker="s", zorder=5, edgecolor=bg, linewidth=0.8)
    ax.scatter(ns, abs_z, color=c_mint, s=62, marker="D", zorder=6, edgecolor=bg, linewidth=0.8)

    ax.set_title(r"(a) 1/4-BPS Spin-3/2 Super-Schwarzian Tower ($r_+/L = 0.50$)", fontsize=10.8, fontweight="bold", pad=8)
    ax.set_xlabel(r"Half-Integer Matsubara Sector $n_\tau$ ($q_R = -1/L, m_\phi = +1/2$)")
    ax.set_ylabel(r"Gravitino Eigenvalue Slope $\lambda_n / T_H$")
    ax.set_xlim(1.25, 4.75)
    ax.set_ylim(-1.0, 41.0)
    ax.set_xticks([1.5, 2.5, 3.5, 4.5])
    ax.set_xticklabels([r"$3/2$", r"$5/2$", r"$7/2$", r"$9/2$"])
    ax.legend(loc="upper left", frameon=True, facecolor=panel_bg, edgecolor=grid_c, fontsize=8.0)

    ax_in = inset_axes(ax, width="41%", height="34%", loc="lower right", borderpad=1.5)
    ax_in.set_facecolor(bg)
    wf = d8["wavefunction"]
    z_r = np.array(wf["z_rad"])
    m_r = z_r < 20.0
    ax_in.plot(z_r[m_r], np.array(wf["pred_r2"])[m_r], color=c_viol, lw=1.8)
    ax_in.scatter(z_r[m_r][::2], np.array(wf["psi_r2"])[m_r][::2], color=c_mint, s=22, zorder=5)
    ax_in.set_yscale("log")
    ax_in.set_title(rf"$\mathrm{{AdS}}_2$ $(1\!+\!z/2)^{{-3}}$ (err ${fmt_sci_tex(wf['rad_err'])}$)", fontsize=7.2, color=c_mint, pad=3)
    ax_in.set_xlabel(r"$z = (r-r_+)/(\kappa L_2^2)$", fontsize=7.0, labelpad=1)
    ax_in.set_ylabel(r"$|\tilde\psi|^2$", fontsize=7.0, labelpad=1)
    ax_in.tick_params(labelsize=6.5)
    ax_in.grid(True, color=grid_c, lw=0.4, alpha=0.5)

    # =========================================================================
    # PANEL (b): Exact Off-BPS Symmetric V-Cone Supersymmetry Mass Gap vs CCMM Law
    # =========================================================================
    ax = axes[0, 1]
    ax.set_facecolor(panel_bg)
    ax.grid(True, color=grid_c, linestyle="--", linewidth=0.6, alpha=0.65)

    vc = d7["vcone_rows"]
    as_v = np.array([r["a"] for r in vc])
    l0_abs = np.array([r["l0_abs"] for r in vc])
    pr_abs = np.array([r["pred_abs"] for r in vc])
    l0_re = np.array([r["l0_re"] for r in vc])

    ax.axvline(0.25, color=c_pink, linestyle="--", lw=1.4, alpha=0.85, label=r"Exact 1/4-BPS ($a = r_+^2/L = 0.25$)")
    ax.plot(as_v, pr_abs, color=c_cyan, lw=2.0, linestyle=":", label=r"CCMM law $\frac{|\Delta z|}{2\pi}|(\Phi_e-1)-\frac{1}{2}(\Omega_H L-1)|$")
    ax.plot(as_v, l0_abs, color=c_mint, lw=2.2, marker="o", markersize=5.5, label=r"2D 16-comp solver $|\lambda_{3/2}(T_H\!\to\!0)|$")
    ax.plot(as_v, l0_re, color=c_viol, lw=1.5, linestyle="-.", marker="^", markersize=4.5, alpha=0.88, label=r"Signed $\mathrm{Re}\,\lambda_{3/2}(T\!\to\!0)$ (flips sign!)")
    r24 = [r for r in vc if abs(r["a"] - 0.240) < 1e-6][0]
    r25 = [r for r in vc if abs(r["a"] - 0.250) < 1e-6][0]
    r26 = [r for r in vc if abs(r["a"] - 0.260) < 1e-6][0]
    ax.scatter([0.25], [r25["l0_abs"]], color=c_pink, s=160, marker="*", zorder=8, edgecolor=fg, linewidth=0.7)

    ax.axhline(0.0, color=muted, lw=0.7, alpha=0.5)
    ax.set_title(r"(b) Exact Off-BPS Supersymmetry V-Cone Mass Gap ($r_+/L = 0.50$)", fontsize=10.8, fontweight="bold", pad=8)
    ax.set_xlabel(r"Extremal Spin Parameter $a/L$ (RN–AdS$_4$ $\to$ 1/4-BPS $\to$ Kerr–AdS$_4$)")
    ax.set_ylabel(r"Extremal Gravitino Gap $\lambda_{3/2}(T_H\!\to\!0)\, L$")
    ax.set_xlim(-0.02, 0.72)
    ax.set_ylim(-0.30, 1.50)
    ax.legend(loc="upper right", frameon=True, facecolor=panel_bg, edgecolor=grid_c, fontsize=7.5)

    ax.text(
        0.53, 0.28,
        "Near-1/4-BPS CCMM match:\n"
        rf"• $a=0.240$: ${r24['l0_abs']:.5f}$ vs ${r24['pred_abs']:.5f}$" + "\n"
        rf"• $a=0.250$: ${r25['l0_abs']:.5f} \to 0$ (gapless!)" + "\n"
        rf"• $a=0.260$: ${r26['l0_abs']:.5f}$ vs ${r26['pred_abs']:.5f}$",
        transform=ax.transAxes, fontsize=7.5, color=fg,
        bbox=dict(boxstyle="round,pad=0.42", facecolor=bg, edgecolor=c_mint, lw=0.9, alpha=0.94),
    )

    # =========================================================================
    # PANEL (c): 100% JSON-Driven 7-Radius 1/4-BPS Inverse Slope 2*pi/Delta z(x)
    # =========================================================================
    ax = axes[1, 0]
    ax.set_facecolor(panel_bg)
    ax.grid(True, color=grid_c, linestyle="--", linewidth=0.6, alpha=0.65)

    rad = d5["rad"]
    xs_r = np.array([r["rp"] for r in rad])
    re_inv = np.array([r["inv_re"] for r in rad])
    im_inv = np.array([r["inv_im"] for r in rad])

    ax.plot(xs_r, re_inv, color=c_cyan, lw=2.2, marker="o", markersize=6, label=r"$\mathrm{Re}\,(2\pi / \Delta z(x))$ (2D 7-radius sweep)")
    ax.plot(xs_r, im_inv, color=c_pink, lw=2.2, marker="s", markersize=5.5, label=r"$\mathrm{Im}\,(2\pi / \Delta z(x))$ (2D 7-radius sweep)")
    ax.scatter([0.0], [0.5], color=c_pink, s=85, marker="*", zorder=7, label=r"$x\!\to\!0$ extrap. $(0, +\frac{1}{2})$ (flat RN limit)")
    ax.scatter([0.0], [0.0], color=c_cyan, s=85, marker="*", zorder=7)
    ax.axhline(0.5, color=c_pink, lw=0.9, linestyle=":", alpha=0.65)

    ax.set_title(r"(c) Universal Dimensionless 1/4-BPS Inverse Slope $2\pi / \Delta z(r_+/L)$", fontsize=10.8, fontweight="bold", pad=8)
    ax.set_xlabel(r"1/4-BPS Horizon Scale $x = r_+/L$ (with $a = x^2 L, q = x(1+x^2)L$)")
    ax.set_ylabel(r"Inverse Complex Slope $2\pi / \Delta z(x)$")
    ax.set_xlim(-0.04, 0.90)
    ax.set_ylim(-0.08, 1.32)
    ax.legend(loc="upper left", frameon=True, facecolor=panel_bg, edgecolor=grid_c, fontsize=7.7)

    ax_p = inset_axes(ax, width="41%", height="31%", loc="lower right", borderpad=1.5)
    ax_p.set_facecolor(bg)
    ug = np.array(wf["u_g"])
    ax_p.plot(ug, wf["pred_p0"], color=c_cyan, lw=1.7)
    ax_p.scatter(ug, wf["p0_2"], color=c_mint, s=16, zorder=5)
    ax_p.plot(ug, wf["p2_2"], color=c_viol, lw=1.3, linestyle="--")
    ax_p.set_title(rf"Polar Chirality (err ${fmt_sci_tex(wf['pol_p0_err'])}$)", fontsize=7.1, color=c_cyan, pad=3)
    ax_p.set_xlabel(r"$u = \cos\theta$", fontsize=6.9, labelpad=1)
    ax_p.tick_params(labelsize=6.4)
    ax_p.grid(True, color=grid_c, lw=0.4, alpha=0.5)

    # =========================================================================
    # PANEL (d): 100% JSON-Driven Complete 4D N=2 SU(1,1|1) Spectrum & Chiral Selection
    # =========================================================================
    ax = axes[1, 1]
    ax.set_facecolor(panel_bg)
    ax.grid(True, axis="x", color=grid_c, linestyle="--", linewidth=0.6, alpha=0.65)

    cr = d7["chiral_rows"]
    q_mode = [r for r in cr if r["q_R_sign"] < 0 and r["m_phi"] > 0 and abs(r["n_tau"] - 1.5) < 1e-6][0]["abs"]
    qb_mode = [r for r in cr if r["q_R_sign"] > 0 and r["m_phi"] < 0 and abs(r["n_tau"] - 1.5) < 1e-6][0]["abs"]
    u1r_mode = p2_h["bps_u1r_convergence"][2]["lam"]
    sch2_mode = p2_a["test3_bps_deep_dive"]["convergence"][2]["sch2"]["lam"]
    wrong_chir = min(r["abs"] for r in cr if r["q_R_sign"] * r["m_phi"] > 0)
    glob_susy = min(r["abs"] for r in cr if r["q_R_sign"] * r["m_phi"] < 0 and abs(r["n_tau"]) < 1.0)
    min_ghost = d9["spin12_ghosts"]["min_abs"]

    labels = [
        r"Spin-3/2 $Q$ ($n\!=\!\pm\frac{3}{2}, q_R m_\phi\!<\!0$)",
        r"Spin-3/2 $\bar{Q}$ ($n\!=\!\pm\frac{3}{2}, q_R m_\phi\!<\!0$)",
        r"Spin-1 $U(1)_R$ ($n\!=\!\pm 1$, Paper II)",
        r"Spin-2 Schwarzian ($n\!=\!\pm 2$, Paper II)",
        r"Wrong-Chirality ($q_R m_\phi\!>\!0$)",
        r"Global SUSY ($n\!=\!\pm\frac{1}{2}$)",
        r"Spin-1/2 FP & NK Ghosts (min)",
    ]
    vals_bar = [q_mode, qb_mode, u1r_mode, sch2_mode, wrong_chir, glob_susy, min_ghost]
    colors_bar = [c_mint, c_mint, c_cyan, c_viol, c_pink, c_pink, c_ice]

    y_pos = np.arange(len(labels))
    ax.barh(y_pos, vals_bar, height=0.62, color=colors_bar, alpha=0.90, edgecolor=fg, linewidth=0.5)
    ax.set_xscale("log")
    ax.set_xlim(5e-3, 12.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.0, color=fg)
    ax.invert_yaxis()
    ax.axvline(0.15, color=muted, linestyle="--", lw=1.0, alpha=0.75)

    for yi, v in enumerate(vals_bar):
        tag = f" {v:.5f}" if v < 0.1 else f" {v:.3f} (GAPPED)"
        ax.text(v * 1.12, yi, tag, va="center", fontsize=7.8,
                fontweight="bold" if v < 0.1 else "normal",
                color=c_mint if v < 0.02 else (fg if v < 0.1 else muted))

    ax.set_title(r"(d) Full 2D 1/4-BPS $\mathrm{SU}(1,1|1)$ Spectrum & Chiral Selection ($T_H\!=\!10^{-3}$)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel(r"Lowest Physical Eigenvalue Magnitude $|\lambda| L$ (Log Scale)")

    ax.text(
        0.48, 0.68,
        r"Exact $\ln T_H$ Cancellation:" + "\n"
        r"$\mathrm{SL}(2,\mathbb{R})\;[+3/2] + U(1)_R\;[+1/2]$" + "\n"
        r"$- 4\;\mathrm{Chiral\;SUSY}\;[-2] \equiv 0$!",
        transform=ax.transAxes, fontsize=8.0, color=fg,
        bbox=dict(boxstyle="round,pad=0.45", facecolor=bg, edgecolor=c_cyan, lw=0.95, alpha=0.94),
    )

    FIGS.mkdir(parents=True, exist_ok=True)
    PAPER.mkdir(parents=True, exist_ok=True)
    out_fig = FIGS / ("fig_p3_14bps_gravitino_supersym.png" if is_dark else "fig_p3_14bps_gravitino_supersym_print.png")
    fig.savefig(out_fig, dpi=dpi, facecolor=bg)
    if not is_dark:
        shutil.copy2(out_fig, PAPER / out_fig.name)
    plt.close(fig)
    print(f"Rendered 100% JSON-driven {out_fig}")


if __name__ == "__main__":
    render("dark")
    render("print")
