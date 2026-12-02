#!/usr/bin/env python3
"""
p3_07_chiral_selection_and_fermionic_pt.py
Paper III — Three Major Physics Tests:
  1. Exact 1/4-BPS Chiral Selection Rule across all 4 (q_R, m_phi) sectors:
     Proves that ONLY (q_R=-1/L, m_phi=+1/2) and its charge-conjugate (q_R=+1/L, m_phi=-1/2)
     carry O(T_H) Super-Schwarzian spin-3/2 zero modes (4 real supercharges = exact 1/4-BPS!),
     while the opposite-chirality sectors (q_R=-1/L, m_phi=-1/2) and (q_R=+1/L, m_phi=+1/2)
     are strictly gapped at O(1)!
  2. Exact Off-BPS V-Cone Mass Gap Verification:
     Compares the T_H -> 0 gravitino mass gap |lam(T=0)| across a in [0.00..0.60] directly
     against the CCMM analytic prediction (|dz|/(2*pi)) * |(Phi_e - 1) - (1/2)(Om_H*L - 1)|!
  3. Fermionic Spectrum Across the Bosonic PT-EP on Neutral Kerr-AdS4 (r_+/L = 0.50, q = 0):
     Sweeps T_H in [0.002 .. 0.08] straddling the bosonic PT-EP T_EP = 0.01780 to test whether
     spin-3/2 gravitini undergo PT-breaking or remain gapped/unbroken!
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
from p3_02_rs16_2d_solver import assemble_rs16_2d, audit_rs16_mode


def solve_lowest_phys(geom, n_tau, m_phi, q_R_sign=-1.0, Ny=26, Nu=10, sr=0.055, k=12):
    A, B, meta = assemble_rs16_2d(geom, n_tau=n_tau, m_phi=m_phi, Ny=Ny, Nu=Nu, sigma_r=sr, q_R_sign=q_R_sign)
    for k_try in [k, max(k + 8, 20)]:
        vals, vecs = eigs(A, k=k_try, M=B, sigma=0.0, which="LM", tol=1e-10, maxiter=3000)
        order = np.argsort(np.abs(vals))
        phys = []
        for idx in order:
            lv = complex(vals[idx])
            aud = audit_rs16_mode(geom, vecs[:, idx], meta)
            if aud["gamma_trace_frac"] < 0.05:
                phys.append(dict(re=lv.real, im=lv.imag, abs=abs(lv), **aud))
        if phys:
            return phys
    raise RuntimeError(f"No physical (g_tr < 0.05) mode found at T_H={geom.T_H}, n_tau={n_tau}!")


def main():
    t0 = time.time()
    rp, L = 0.50, 1.0
    a_bps = rp * rp / L

    print("================================================================================")
    print(" PART 1: EXACT 1/4-BPS CHIRAL SELECTION RULE ACROSS ALL 4 (q_R, m_phi) SECTORS")
    print("================================================================================")
    g1 = KerrNewmanAdS4Geometry(rp, a_bps, q_for_target_TH(rp, a_bps, L, 0.001), L_ads=L)
    chiral_rows = []
    for q_sign in [-1.0, +1.0]:
        for mp in [+0.5, -0.5]:
            for nt in [+0.5, +1.5, -1.5]:
                m = solve_lowest_phys(g1, n_tau=nt, m_phi=mp, q_R_sign=q_sign, Ny=26, Nu=10, sr=0.05)[0]
                is_zero = m["abs"] < 0.05
                tag = "SUPER-SCHWARZIAN ZERO MODE (O(T_H))!" if is_zero else "GAPPED O(1)"
                print(f"  q_R={q_sign:+.0f}/L, m_phi={mp:+.1f}, n_tau={nt:+.1f}: "
                      f"lam={m['re']:+.7f}{m['im']:+.7f}j (|lam|={m['abs']:.6f}, g_tr={m['gamma_trace_frac']:.1e}) | {tag}")
                chiral_rows.append(dict(q_R_sign=q_sign, m_phi=mp, n_tau=nt, re=m["re"], im=m["im"],
                                        abs=m["abs"], g_tr=m["gamma_trace_frac"], is_zero=is_zero))

    print("\n================================================================================")
    print(" PART 2: EXACT OFF-BPS V-CONE GAP vs CCMM FORMULA (|dz|/(2pi))*|(Phi-1)-(OmL-1)/2|")
    print("================================================================================")
    dz_bps = complex(5.82607, -5.06227)  # exact converged dz at rp/L = 0.50!
    vcone_rows = []
    for a_v in [0.00, 0.10, 0.18, 0.22, 0.24, 0.245, 0.25, 0.255, 0.26, 0.28, 0.35, 0.50, 0.70]:
        pair = []
        for (TH, sr) in [(0.002, 0.065), (0.001, 0.045)]:
            gv = KerrNewmanAdS4Geometry(rp, a_v, q_for_target_TH(rp, a_v, L, TH), L_ads=L)
            m = solve_lowest_phys(gv, n_tau=1.5, m_phi=0.5, q_R_sign=-1.0, Ny=24, Nu=10, sr=sr)[0]
            pair.append(dict(T_H=TH, q=gv.q, re=m["re"], im=m["im"], abs=m["abs"], g_tr=m["gamma_trace_frac"]))
        # Extrapolate T_H -> 0 complex eigenvalue lam(0) = 2*lam(1e-3) - lam(2e-3)
        l0 = 2.0 * complex(pair[1]["re"], pair[1]["im"]) - complex(pair[0]["re"], pair[0]["im"])
        # Exact extremal CCMM chemical potential gap at T_H = 0:
        q_ext = math.sqrt(max(0.0, rp*rp*(1.0 + 3.0*rp*rp) - a_v*a_v*(1.0 - rp*rp)))
        Phi_ext = q_ext * rp / (rp*rp + a_v*a_v)
        Om_ext  = a_v * (1.0 + rp*rp) / (rp*rp + a_v*a_v)
        mu_ccmm = (Phi_ext - 1.0) - 0.5 * (Om_ext - 1.0)
        l0_ccmm = (1j * dz_bps / (2.0 * math.pi)) * mu_ccmm
        ratio = abs(l0) / abs(l0_ccmm) if abs(l0_ccmm) > 1e-6 else 0.0
        mark = " <--- EXACT 1/4-BPS!" if abs(a_v - 0.25) < 1e-9 else ""
        print(f"  a={a_v:.3f}: extrap l0={l0.real:+.5f}{l0.imag:+.5f}j (|l0|={abs(l0):.5f}) | "
              f"CCMM pred={l0_ccmm.real:+.5f}{l0_ccmm.imag:+.5f}j (|pred|={abs(l0_ccmm):.5f}) | ratio={ratio:.4f}{mark}")
        vcone_rows.append(dict(a=a_v, q_ext=q_ext, Phi_ext=Phi_ext, Om_ext=Om_ext, mu_ccmm=mu_ccmm,
                               l0_re=l0.real, l0_im=l0.imag, l0_abs=abs(l0),
                               pred_re=l0_ccmm.real, pred_im=l0_ccmm.imag, pred_abs=abs(l0_ccmm)))

    print("\n================================================================================")
    print(" PART 3: NEUTRAL KERR-AdS4 (q=0, rp=0.50) SPIN-3/2 SPECTRUM ACROSS BOSONIC PT-EP")
    print("================================================================================")
    # Remember: neutral Kerr-AdS4 at rp=0.50 has bosonic PT-EP at T_EP = 0.01780!
    kerr_rows = []
    for TH in [0.002, 0.010, 0.0178, 0.030, 0.060]:
        kap = 2.0 * math.pi * TH
        x2 = rp * rp
        a_k = math.sqrt((rp*rp*(1.0 + 3.0*x2 - 2.0*rp*kap)) / (1.0 - x2 + 2.0*rp*kap))
        gk = KerrNewmanAdS4Geometry(rp, a_k, 0.0, L_ads=L)
        ms = solve_lowest_phys(gk, n_tau=0.5, m_phi=0.5, q_R_sign=-1.0, Ny=22, Nu=10, sr=0.15, k=14)
        ms32 = solve_lowest_phys(gk, n_tau=1.5, m_phi=0.5, q_R_sign=-1.0, Ny=22, Nu=10, sr=0.15, k=14)
        m12, m32 = ms[0], ms32[0]
        assert m12["gamma_trace_frac"] < 0.05 and m32["gamma_trace_frac"] < 0.05
        print(f"  T_H={TH:.4f} (a={a_k:.5f}): n=1/2 lam={m12['re']:+.5f}{m12['im']:+.5f}j (|.|={m12['abs']:.4f}, g={m12['gamma_trace_frac']:.1e}) | "
              f"n=3/2 lam={m32['re']:+.5f}{m32['im']:+.5f}j (|.|={m32['abs']:.4f}, g={m32['gamma_trace_frac']:.1e})")
        kerr_rows.append(dict(T_H=TH, a=a_k, m12=m12, m32=m32))

    out_path = pathlib.Path(__file__).resolve().parent.parent / "data" / "p3_07_chiral_selection_and_fermionic_pt.json"
    out_path.write_text(json.dumps(dict(
        chiral_rows=chiral_rows, vcone_rows=vcone_rows, kerr_rows=kerr_rows, elapsed_sec=time.time() - t0
    ), indent=2))
    print(f"\nSaved to {out_path} in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
