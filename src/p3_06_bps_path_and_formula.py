#!/usr/bin/env python3
"""
p3_06_bps_path_and_formula.py
Decisive 3-path test of the 1/4-BPS spin-3/2 Super-Schwarzian complex eigenvalue law
(for locked chirality q_R = -1/L, m_phi = +1/2, n_tau > 0; conjugated for n_tau < 0 via S_T):
    lambda_n^{gravitino} / T_H = dz(r_+/L) * (n_tau + i * [(Phi_e - 1) - (Omega_H L - 1)/2] / (2*pi*T_H))

Tests THREE distinct T_H -> 0 thermodynamic paths converging to the SAME 1/4-BPS point
(r_+ = 0.50, a = 0.25, q = 0.625, L = 1):
  Path A: fixed (r_+, a), vary q               -> dPhi/dT != 0, dOm/dT = 0
  Path B: fixed Phi_e = 1 and r_+ = 0.50       -> dPhi/dT = 0,  dOm/dT != 0
  Path C: fixed (r_+, q = 0.625), vary a       -> dPhi/dT != 0, dOm/dT != 0

Produces p3_06_bps_3path_universality.json via 32x10 Richardson extrapolation (T_H = 0.002, 0.001).
"""
import json
import math
import pathlib
import sys
import time
import numpy as np
from scipy.optimize import brentq
from scipy.sparse.linalg import eigs

SRC = pathlib.Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from f2_kn_ads4_tetrad_operator import KerrNewmanAdS4Geometry, q_for_target_TH
from p3_02_rs16_2d_solver import assemble_rs16_2d, audit_rs16_mode


def solve_mode(geom, nt, Ny=30, Nu=10, sr=0.055):
    A, B, meta = assemble_rs16_2d(geom, n_tau=nt, m_phi=0.5, Ny=Ny, Nu=Nu, sigma_r=sr)
    vals, vecs = eigs(A, k=4, M=B, sigma=0.0, which="LM", tol=1e-10, maxiter=3000)
    order = np.argsort(np.abs(vals))
    for idx in order:
        lv = complex(vals[idx])
        aud = audit_rs16_mode(geom, vecs[:, idx], meta)
        if aud["gamma_trace_frac"] < 0.05:
            return lv, aud, vecs[:, idx], meta
    raise RuntimeError("No physical mode")


def make_geom_pathA(rp, L, TH):
    """Fixed r_+, fixed a = r_+^2/L, vary q."""
    a = rp * rp / L
    q = q_for_target_TH(rp, a, L, TH)
    return KerrNewmanAdS4Geometry(rp, a, q, L_ads=L)


def make_geom_pathB(rp, L, TH):
    """Fixed r_+, fixed Phi_e = q*r_+/(r_+^2 + a^2) == 1, vary a!"""
    # q(a) = (rp^2 + a^2)/rp -> solve T_H(rp, a, q(a)) = TH for a < rp^2/L!
    def f(a):
        q = (rp * rp + a * a) / rp
        return KerrNewmanAdS4Geometry(rp, a, q, L_ads=L).T_H - TH
    a_sol = brentq(f, 0.01, rp * rp / L - 1e-9, xtol=1e-14)
    q_sol = (rp * rp + a_sol * a_sol) / rp
    return KerrNewmanAdS4Geometry(rp, a_sol, q_sol, L_ads=L)


def make_geom_pathC(rp, L, TH):
    """Fixed r_+, fixed q = q_BPS, vary a < rp^2/L!"""
    q_bps = rp * (1.0 + rp * rp / (L * L))
    def f(a):
        return KerrNewmanAdS4Geometry(rp, a, q_bps, L_ads=L).T_H - TH
    a_sol = brentq(f, 0.01, rp * rp / L - 1e-9, xtol=1e-14)
    return KerrNewmanAdS4Geometry(rp, a_sol, q_bps, L_ads=L)


def main():
    t0 = time.time()
    rp, L = 0.50, 1.0
    print("================================================================================")
    print(" DECISIVE 3-PATH TEST TO EXACT 1/4-BPS (r_+/L=0.50, a=0.25, q=0.625)")
    print("================================================================================")
    paths_out = []
    for pid, pname, builder in [
        ("PathA", "Path A (fixed rp, a; vary q)", make_geom_pathA),
        ("PathB", "Path B (fixed rp, Phi_e=1; vary a)", make_geom_pathB),
        ("PathC", "Path C (fixed rp, q=q_BPS; vary a)", make_geom_pathC),
    ]:
        z_rich = {}
        gtrs = {}
        for nt in [1.5, 2.5]:
            srf = 1.0 / math.sqrt(nt / 1.5)
            g2 = builder(rp, L, 0.002)
            g1 = builder(rp, L, 0.001)
            l2, a2, _, _ = solve_mode(g2, nt, Ny=32, Nu=10, sr=0.075 * srf)
            l1, a1, _, _ = solve_mode(g1, nt, Ny=32, Nu=10, sr=0.050 * srf)
            z_rich[nt] = 2.0 * (l1 / 0.001) - (l2 / 0.002)
            gtrs[nt] = a1["gamma_trace_frac"]
        # Exact T_H -> 0 Richardson limit of dPhi/(2*pi*T) and d(Om*L)/(2*pi*T)!
        g2 = builder(rp, L, 0.002)
        g1 = builder(rp, L, 0.001)
        def mu_over_2piT(gm):
            Phi = gm.q * gm.rp / (gm.rp**2 + gm.a_sq)
            OmL = gm.a * (1.0 + gm.rp**2 / L**2) / (gm.rp**2 + gm.a_sq) * L
            return (Phi - 1.0) / (2.0 * math.pi * gm.T_H), (OmL - 1.0) / (2.0 * math.pi * gm.T_H)
        p2, o2 = mu_over_2piT(g2)
        p1, o1 = mu_over_2piT(g1)
        dPhi_rich = 2.0 * p1 - p2
        dOm_rich  = 2.0 * o1 - o2
        ccmm_rich = dPhi_rich - 0.5 * dOm_rich

        dz = z_rich[2.5] - z_rich[1.5]
        z0 = z_rich[1.5] - 1.5 * dz
        ratio = z0 / dz
        print(f"\n[{pname}]")
        print(f"  Rich dPhi/(2pi T) = {dPhi_rich:+.6f} | Rich d(Om*L)/(2pi T) = {dOm_rich:+.6f}")
        print(f"  dz = z(5/2)-z(3/2) = {dz.real:+.6f}{dz.imag:+.6f}j  (|dz| = {abs(dz):.6f}, g_tr={gtrs[1.5]:.1e})")
        print(f"  z0/dz              = {ratio.real:+.6f}{ratio.imag:+.6f}j | CCMM pred = {ccmm_rich:+.6f} (diff={abs(ratio.imag - ccmm_rich):.4e})")
        paths_out.append(dict(
            id=pid, name=pname,
            dz_re=dz.real, dz_im=dz.imag, dz_abs=abs(dz),
            z0_over_dz_re=ratio.real, z0_over_dz_im=ratio.imag,
            dPhi_2piT_rich=dPhi_rich, dOmL_2piT_rich=dOm_rich,
            ccmm_pred=ccmm_rich, ccmm_abs_diff=abs(ratio.imag - ccmm_rich),
            gtr_n15=gtrs[1.5], gtr_n25=gtrs[2.5],
        ))
    dzs = [complex(r["dz_re"], r["dz_im"]) for r in paths_out]
    dz_spread = max(abs(z - dzs[0]) for z in dzs) / abs(dzs[0])
    print(f"\n>>> Path-independence spread of dz across Paths A, B, C = {dz_spread:.2e}")
    out_path = pathlib.Path(__file__).resolve().parent.parent / "data" / "p3_06_bps_3path_universality.json"
    out_path.write_text(json.dumps(dict(paths=paths_out, dz_spread_rel=dz_spread, elapsed_sec=time.time() - t0), indent=2))
    print(f"Saved to {out_path} in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
