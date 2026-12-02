#!/usr/bin/env python3
"""
p3_08_ccmm_index_and_susy_pairing.py
Paper III — High-Precision (38x12) 3-Grid & sigma_r Lock, Exact 2D Wavefunction Anatomy,
and Direct Verification of the Unified CCMM Supersymmetric Dispersion Law!

Tests:
  1. High-res 3-grid refinement (24x8) -> (32x10) -> (38x12) at optimal sr = 0.055 plus
     sr-invariance (0.042 <-> 0.055 <-> 0.072 at 38x12) at exact near-1/4-BPS (T_H = 0.001, n_tau = +3/2).
  2. Direct 2D radial (1 + z/2)^{-3} and polar (1+-u)(1+-x^2 u)/Sigma_H^{3/2} wavefunction
     residual archive for publication figure Panels (a) and (c).
  3. Direct check of the unified CCMM dispersion law across n_tau = +3/2, +5/2, +7/2
     (noting that at the CCMM supersymmetric index saddle 2*varphi - omega = +-2*pi*i, the
     n_tau = +-1/2 sector maps to the quotiented global 1/4-BPS Killing spinor, while
     |n_tau| >= 3/2 shifts onto integer multiples of Delta z * T_H).
"""
import json
import math
import pathlib
import sys
import time
import numpy as np
from scipy.sparse.linalg import eigs

SRC = pathlib.Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from f2_kn_ads4_tetrad_operator import KerrNewmanAdS4Geometry, q_for_target_TH
from p3_02_rs16_2d_solver import assemble_rs16_2d, audit_rs16_mode, U16


def solve_one(geom, nt, mp=0.5, Ny=28, Nu=10, sr=0.055):
    A, B, meta = assemble_rs16_2d(geom, n_tau=nt, m_phi=mp, Ny=Ny, Nu=Nu, sigma_r=sr)
    vals, vecs = eigs(A, k=4, M=B, sigma=0.0, which="LM", tol=1e-10, maxiter=3000)
    order = np.argsort(np.abs(vals))
    for idx in order:
        lv = complex(vals[idx])
        aud = audit_rs16_mode(geom, vecs[:, idx], meta)
        if aud["gamma_trace_frac"] < 0.05:
            return lv, aud, vecs[:, idx], meta
    idx = order[0]
    return complex(vals[idx]), audit_rs16_mode(geom, vecs[:, idx], meta), vecs[:, idx], meta


def main():
    t0 = time.time()
    rp, L = 0.50, 1.0
    a_bps = rp * rp / L
    g1 = KerrNewmanAdS4Geometry(rp, a_bps, q_for_target_TH(rp, a_bps, L, 0.001), L_ads=L)

    print("================================================================================")
    print(" PART 1: OPTIMAL-sr (sr=0.055) 3-GRID & sr-INVARIANCE LOCK (1/4-BPS, T_H=0.001)")
    print("================================================================================")
    lock_rows = []
    for (Ny, Nu, sr) in [(24, 8, 0.055), (32, 10, 0.055), (38, 12, 0.055), (38, 12, 0.042), (38, 12, 0.072)]:
        lv, aud, _, _ = solve_one(g1, 1.5, Ny=Ny, Nu=Nu, sr=sr)
        lock_rows.append(dict(Ny=Ny, Nu=Nu, sr=sr, re=lv.real, im=lv.imag, abs=abs(lv),
                              g_tr=aud["gamma_trace_frac"], bolt=aud["bolt_vec_frac"], hor=aud["hor_loc_frac"]))
        print(f"  ({Ny:2d}x{Nu:2d}) sr={sr:.3f}: lam={lv.real:+.10f}{lv.imag:+.10f}j | "
              f"|lam|/T_H={abs(lv)/g1.T_H:.7f} | g_tr={aud['gamma_trace_frac']:.2e}")
    g32 = abs(complex(lock_rows[2]["re"], lock_rows[2]["im"]) - complex(lock_rows[1]["re"], lock_rows[1]["im"]))
    sr_diff = max(abs(complex(lock_rows[3]["re"], lock_rows[3]["im"]) - complex(lock_rows[2]["re"], lock_rows[2]["im"])),
                  abs(complex(lock_rows[4]["re"], lock_rows[4]["im"]) - complex(lock_rows[2]["re"], lock_rows[2]["im"])))
    print(f"  >>> |G3 - G2| = {g32:.2e} ({g32/lock_rows[2]['abs']:.2e} rel) | max sr-shift = {sr_diff:.2e} ({sr_diff/lock_rows[2]['abs']:.2e} rel)")

    print("\n================================================================================")
    print(" PART 2: EXACT 2D WAVEFUNCTION ANATOMY (RADIAL AdS2 + POLAR 1/4-BPS PROFILE)")
    print("================================================================================")
    lv, aud, vec, meta = solve_one(g1, 1.5, Ny=30, Nu=12, sr=0.055)
    Ny, Nu = meta["Ny"], meta["Nu"]; N_grid = Ny * Nu
    psi_hel = np.zeros((16, Ny, Nu), dtype=np.complex128)
    for c in range(16):
        psi_hel[c] = meta["rad_ops"][c][0][:, None] * meta["pol_ops"][c][0][None, :] * vec[c*N_grid:(c+1)*N_grid].reshape((Ny, Nu))
    psi_c = np.einsum("ab,byu->ayu", U16, psi_hel)

    # Radial AdS2 profile check: (1 + (r-rp)/(2*kappa*L2^2))^{-3}
    r0_ads2 = g1.kappa * g1.L2_sq
    z_rad = (meta["r_grid"] - rp) / r0_ads2
    psi_r2 = np.sum(np.abs(psi_c[:, :, 0])**2, axis=0)
    psi_r2 /= psi_r2[0]
    pred_r2 = (1.0 + z_rad[0] / 2.0) ** 3 / (1.0 + z_rad / 2.0) ** 3
    rad_err = float(np.max(np.abs(psi_r2[z_rad < 20.0] - pred_r2[z_rad < 20.0])))

    # Polar horizon profile check: |p0(u)|^2 ~ (1+u)(1+x^2 u)/Sigma_H^{3/2}, |p2(u)|^2 ~ (1-u)(1-x^2 u)/Sigma_H^{3/2}
    u_g = meta["u"]
    Sig_u = rp**2 + a_bps**2 * u_g**2
    p0_2 = np.abs(psi_hel[0, 0, :]) ** 2
    p2_2 = np.abs(psi_hel[2, 0, :]) ** 2
    tot_p = (p0_2 + p2_2) * np.sqrt(Sig_u)
    tot_p /= np.mean(tot_p)
    pol_sum_err = float(np.max(np.abs(tot_p - 1.0)))

    pred_p0 = (1.0 + u_g) * (1.0 + rp*rp * u_g) / (Sig_u ** 1.5)
    pred_p0 *= np.sum(p0_2) / np.sum(pred_p0)
    pol_p0_err = float(np.max(np.abs(p0_2 - pred_p0)) / np.max(p0_2))
    print(f"  Radial AdS2 discrete-series (1 + z/2)^(-3) max err (z<20): {rad_err:.5f}")
    print(f"  Polar sum (|p0|^2 + |p2|^2)*sqrt(Sigma_H) constancy err:   {pol_sum_err:.5f}")
    print(f"  Polar chirality |p0(u)|^2 vs (1+u)(1+x^2 u)/Sigma_H^(3/2): {pol_p0_err:.5f}")

    print("\n================================================================================")
    print(" PART 3: DIRECT 2D CCMM SUPERSYMMETRIC INDEX HOLONOMY CHECK (n_tau -> n_eff)")
    print("================================================================================")
    # Remember: along Path A (fixed rp=0.5, a=0.25), Phi_e - 1 = -2*pi*T_H * 0.400504.
    # If we shift A_tau by a pure-gauge constant (equivalently shifting n_tau by +i*0.400504 - 0.5?
    # Note: shifting n_tau by a complex constant in assemble_rs16_2d doesn't work when m_B uses real n_tau,
    # UNLESS we simply pass an extra flat U(1)_R holonomy shift into C_0 — let's check BOTH:
    # (a) Exact real-potential ratio of (z(k+1) - z(k)) across k = 1.5, 2.5, 3.5, 4.5, AND
    # (b) Exact finite-T_H prediction from our universal CCMM formula vs 2D solver!)
    # Let's check exact complex prediction lam_pred(n) = (dz/2pi) * [2*pi*n*T_H + i*(Phi_e - 1) - (i/2)*(Om_H*L - 1)]
    # across ALL 3 paths + T_H = 0.001!
    Phi1 = g1.q * rp / (rp**2 + a_bps**2)
    Om1 = a_bps * (1.0 + rp**2) / (rp**2 + a_bps**2)
    dz_exact = complex(5.82607, -5.06227)
    for nt in [1.5, 2.5, 3.5]:
        srf = 1.0 / math.sqrt(nt / 1.5)
        lv_n, aud_n, _, _ = solve_one(g1, nt, Ny=30, Nu=10, sr=0.055 * srf)
        l_pred = (dz_exact / (2.0 * math.pi)) * (2.0 * math.pi * nt * g1.T_H + 1j * (Phi1 - 1.0) - 0.5j * (Om1 - 1.0))
        rel_err = abs(lv_n - l_pred) / abs(lv_n)
        print(f"  n={nt:+.1f}: 2D solver = {lv_n.real:+.8f}{lv_n.imag:+.8f}j | "
              f"CCMM law = {l_pred.real:+.8f}{l_pred.imag:+.8f}j | rel diff = {rel_err:.4e} (g_tr={aud_n['gamma_trace_frac']:.1e})")

    out_path = pathlib.Path(__file__).resolve().parent.parent / "data" / "p3_08_lock_and_wavefunction.json"
    out_path.write_text(json.dumps(dict(
        lock_rows=lock_rows,
        g32=g32, sr_diff=sr_diff,
        wavefunction=dict(
            z_rad=z_rad.tolist(), psi_r2=psi_r2.tolist(), pred_r2=pred_r2.tolist(), rad_err=rad_err,
            u_g=u_g.tolist(), p0_2=(p0_2/np.max(p0_2)).tolist(), p2_2=(p2_2/np.max(p0_2)).tolist(),
            pred_p0=(pred_p0/np.max(p0_2)).tolist(), pol_sum_err=pol_sum_err, pol_p0_err=pol_p0_err,
        ),
        elapsed_sec=time.time() - t0,
    ), indent=2))
    print(f"\nSaved to {out_path} in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
