#!/usr/bin/env python3
"""
p3_09_symmetries_ghosts_and_transversality.py
Paper III — Dedicated Referee-Hardening Verification Suite:
  1. Exact Operator Symmetries S_T and S_C of D_{3/2} on generic rotating charged 4D KN-AdS4:
       - Anti-linear PT time-reversal: S_T = diag(+,+,+,-) (x) (gamma_1 gamma_5)
           => S_T D_{3/2}(n_tau, m_phi, q_R) S_T^{-1} = conj(D_{3/2}(-n_tau, m_phi, q_R))
           => lambda_{-n_tau} = conj(lambda_{+n_tau})
           => Thermal pair determinant lambda_{+|n|} * lambda_{-|n|} = |lambda_{+|n|}|^2 > 0!
       - Linear CP / charge conjugation: S_C = diag(-,+,+,-) (x) (gamma_0 gamma_3)
           => S_C D_{3/2}(n_tau, m_phi, q_R) S_C^{-1} = D_{3/2}(-n_tau, -m_phi, -q_R)
           => lambda_{-n_tau, -m_phi, -q_R} = lambda_{+n_tau, +m_phi, +q_R}!
     Verified BOTH pointwise at operator coefficient level (< 1e-14) AND on full 2D eigensolves
     at n_tau = +-3/2, +-5/2 (1/4-BPS and off-BPS a = 0.24, 0.26).
  2. Converged (26x10) Spin-1/2 FP (+2/L) & NK (-2/L) Ghost Exclusion across both chiralities
     (q_R = +-1/L, m_phi = +-1/2) and n_tau = +1/2, +3/2 (plus exact gamma_5 pairing lam_NK = -lam_FP).
  3. Direct 2D Covariant Transversality ||D^a psi_tilde_a|| / ||D psi_tilde|| and Supercovariant
     Transversality ||D_hat^a psi_a|| / ||D_hat psi|| on the converged 1/4-BPS n_tau = +3/2 mode.
  4. Exact AdS4 Length Scale Invariance Check: (r_+=1.0, a=0.5, L=2.0) vs (r_+=0.5, a=0.25, L=1.0).
"""
import json
import math
import pathlib
import sys
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigs

SRC = pathlib.Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cheb_utils import cheb_folded_radial
from f2_kn_ads4_tetrad_operator import KerrNewmanAdS4Geometry, q_for_target_TH
from p3_01_rs16_tetrad_operator import (
    rs16_coeffs_at_point, dirac4_coeffs_at_point, eval_background_A_tetrad,
    GAM, GAM2, G5, G_RS, I4
)
from p3_02_rs16_2d_solver import (
    assemble_rs16_2d, audit_rs16_mode, cheb_gauss_polar_full, U_SPIN, U16
)


def verify_pointwise_symmetries():
    """Verify exact pointwise S_T (anti-linear) and S_C (linear) symmetries of D_{3/2} on KN-AdS4."""
    # S_T = diag(+1,+1,+1,-1) (x) (gamma_1 gamma_5)
    # S_C = diag(-1,+1,+1,-1) (x) (gamma_0 gamma_3)
    S_T = np.kron(np.diag([1.0, 1.0, 1.0, -1.0]), GAM[1] @ G5)
    S_T_inv = np.linalg.inv(S_T)
    S_C = np.kron(np.diag([-1.0, 1.0, 1.0, -1.0]), GAM[0] @ GAM[3])
    S_C_inv = np.linalg.inv(S_C)

    g = KerrNewmanAdS4Geometry(0.50, 0.37, 0.51, L_ads=1.0)  # generic rotating charged non-BPS!
    r0, u0 = 1.37, 0.41
    nt, mp, qr = 1.5, 0.5, -1.0

    Cr_p, Cu_p, C0_p = rs16_coeffs_at_point(g, r0, u0, n_tau=+nt, m_phi=+mp, q_R_sign=+qr)
    Cr_m, Cu_m, C0_m = rs16_coeffs_at_point(g, r0, u0, n_tau=-nt, m_phi=+mp, q_R_sign=+qr)
    Cr_c, Cu_c, C0_c = rs16_coeffs_at_point(g, r0, u0, n_tau=-nt, m_phi=-mp, q_R_sign=-qr)

    # Anti-linear S_T: S_T conj(D(n)) S_T^{-1} == D(-n)  (equivalently S_T D(n) S_T^{-1} == conj(D(-n)))
    err_ST = max(
        float(np.max(np.abs(S_T @ Cr_p @ S_T_inv - Cr_m.conj()))),
        float(np.max(np.abs(S_T @ Cu_p @ S_T_inv - Cu_m.conj()))),
        float(np.max(np.abs(S_T @ C0_p @ S_T_inv - C0_m.conj()))),
    )
    # Linear S_C: S_C D(n, m, q) S_C^{-1} == D(-n, -m, -q)
    err_SC = max(
        float(np.max(np.abs(S_C @ Cr_p @ S_C_inv - Cr_c))),
        float(np.max(np.abs(S_C @ Cu_p @ S_C_inv - Cu_c))),
        float(np.max(np.abs(S_C @ C0_p @ S_C_inv - C0_c))),
    )
    print(f"  [Pointwise Symmetries on Generic KN-AdS4] S_T err = {err_ST:.2e} | S_C err = {err_SC:.2e}")
    assert err_ST < 1e-13 and err_SC < 1e-13
    return dict(err_ST=err_ST, err_SC=err_SC)


def solve_lowest_phys(geom, n_tau, m_phi, q_R_sign=-1.0, Ny=26, Nu=10, sr=0.055):
    A, B, meta = assemble_rs16_2d(geom, n_tau=n_tau, m_phi=m_phi, Ny=Ny, Nu=Nu, sigma_r=sr, q_R_sign=q_R_sign)
    vals, vecs = eigs(A, k=4, M=B, sigma=0.0, which="LM", tol=1e-10, maxiter=3000)
    order = np.argsort(np.abs(vals))
    for idx in order:
        lv = complex(vals[idx])
        aud = audit_rs16_mode(geom, vecs[:, idx], meta)
        if aud["gamma_trace_frac"] < 0.05:
            return lv, aud, vecs[:, idx], meta
    raise RuntimeError("No physical mode")


def solve_spin12_ghost(geom, mass, n_tau=1.5, m_phi=0.5, q_R_sign=-1.0, Ny=26, Nu=10, sigma_r=0.10):
    """Converged 2D 4-component Dirac ghost solver (D_slash + mass) for FP (+2/L) and NK (-2/L) ghosts."""
    y, Dy1_ev, _, Dy1_od, _ = cheb_folded_radial(Ny)
    u, D1u, _ = cheb_gauss_polar_full(Nu)
    om2 = 1.0 - y * y
    scale = sigma_r * geom.rp
    r_grid = geom.rp + scale * (y * y) / om2
    dr_dy = 2.0 * scale * y / (om2 * om2)
    dy_dr = 1.0 / dr_dy
    U4, U4H = U_SPIN, U_SPIN.conj().T

    dr = 1e-8; du = 1e-8
    Cr, _, C0 = dirac4_coeffs_at_point(geom, geom.rp + dr, 0.37, n_tau=n_tau, m_phi=m_phi, mass=mass, q_R_sign=q_R_sign)
    Mb = U4H @ (-np.linalg.solve(Cr, (2.0 * dr) * C0)) @ U4
    m_B = [int(round(abs(Mb[c, c].real))) for c in range(4)]

    _, CuN, C0N = dirac4_coeffs_at_point(geom, 1.47 * geom.rp, 1.0 - du, n_tau=n_tau, m_phi=m_phi, mass=mass, q_R_sign=q_R_sign)
    MN = U4H @ (np.linalg.solve(CuN, (2.0 * du) * C0N)) @ U4
    p_N = [int(round(abs(MN[c, c].real))) for c in range(4)]

    _, CuS, C0S = dirac4_coeffs_at_point(geom, 1.47 * geom.rp, -1.0 + du, n_tau=n_tau, m_phi=m_phi, mass=mass, q_R_sign=q_R_sign)
    MS = U4H @ (-np.linalg.solve(CuS, (2.0 * du) * C0S)) @ U4
    p_S = [int(round(abs(MS[c, c].real))) for c in range(4)]

    def rad_op(m_val):
        is_odd = (m_val % 2 == 1)
        D1y = Dy1_od if is_odd else Dy1_ev
        k_ex = m_val - 1 if is_odd else m_val
        yk = np.ones(Ny) if k_ex == 0 else (y ** k_ex)
        dyk = np.zeros(Ny) if k_ex == 0 else (k_ex * (y ** (k_ex - 1)))
        inf_f = om2 ** 1.5
        dinf_f = -3.0 * y * np.sqrt(om2)
        f = yk * inf_f
        df = dyk * inf_f + yk * dinf_f
        return f, dy_dr[:, None] * (f[:, None] * D1y + np.diag(df))

    def pol_op(pn, ps):
        om = 1.0 - u; op = 1.0 + u
        g = (om ** (0.5 * pn)) * (op ** (0.5 * ps))
        dg = g * (-0.5 * pn / om + 0.5 * ps / op)
        return g, g[:, None] * D1u + np.diag(dg)

    r_ops = [rad_op(m) for m in m_B]
    p_ops = [pol_op(p_N[c], p_S[c]) for c in range(4)]
    N_grid = Ny * Nu
    y_idx = np.arange(Ny, dtype=np.int32); u_idx = np.arange(Nu, dtype=np.int32)
    rows_l, cols_l, vals_l = [], [], []
    B_diag = np.zeros(4 * N_grid, dtype=np.complex128)
    for iy in range(Ny):
        rv = r_grid[iy]
        for iu in range(Nu):
            Cr_c, Cu_c, C0_c = dirac4_coeffs_at_point(geom, rv, u[iu], n_tau=n_tau, m_phi=m_phi, mass=mass, q_R_sign=q_R_sign)
            Kr = U4H @ Cr_c @ U4; Ku = U4H @ Cu_c @ U4; K0 = U4H @ C0_c @ U4
            p_idx = iy * Nu + iu
            for a in range(4):
                row = a * N_grid + p_idx
                B_diag[row] = r_ops[a][0][iy] * p_ops[a][0][iu]
                for b in range(4):
                    cb = b * N_grid; fb = r_ops[b][0][iy]; gb = p_ops[b][0][iu]
                    cr_ab = Kr[a, b] * gb
                    if abs(cr_ab) > 1e-15:
                        rows_l.append(np.full(Ny, row, dtype=np.int32))
                        cols_l.append((cb + y_idx * Nu + iu).astype(np.int32))
                        vals_l.append(cr_ab * r_ops[b][1][iy, :])
                    cu_ab = Ku[a, b] * fb
                    if abs(cu_ab) > 1e-15:
                        rows_l.append(np.full(Nu, row, dtype=np.int32))
                        cols_l.append((cb + iy * Nu + u_idx).astype(np.int32))
                        vals_l.append(cu_ab * p_ops[b][1][iu, :])
                    c0_ab = K0[a, b] * fb * gb
                    if abs(c0_ab) > 1e-15:
                        rows_l.append(np.array([row], dtype=np.int32))
                        cols_l.append(np.array([cb + p_idx], dtype=np.int32))
                        vals_l.append(np.array([c0_ab], dtype=np.complex128))
    A = sparse.coo_matrix((np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
                          shape=(4 * N_grid, 4 * N_grid)).tocsc()
    B = sparse.diags(B_diag, format="csc")
    vals, _ = eigs(A, k=6, M=B, sigma=0.0, which="LM", tol=1e-10, maxiter=3000)
    vals = sorted(vals, key=lambda z: abs(z))
    return complex(vals[0])


def measure_transversality(geom, vec, meta, n_tau=1.5, m_phi=0.5, q_R_sign=-1.0):
    """Compute exact 2D covariant transversality ||D^a psi_tilde_a|| / ||D psi_tilde||
    AND supercovariant transversality ||D_hat^a psi_a|| / ||D_hat psi|| (where psi = G_RS psi_tilde)."""
    Ny, Nu = meta["Ny"], meta["Nu"]; N_grid = Ny * Nu
    psi_hel = np.zeros((16, Ny, Nu), dtype=np.complex128)
    dpr_hel = np.zeros((16, Ny, Nu), dtype=np.complex128)
    dpu_hel = np.zeros((16, Ny, Nu), dtype=np.complex128)
    for c in range(16):
        vc = vec[c * N_grid:(c + 1) * N_grid].reshape((Ny, Nu))
        f_c, Dr_c = meta["rad_ops"][c]
        g_c, Du_c = meta["pol_ops"][c]
        psi_hel[c] = f_c[:, None] * g_c[None, :] * vc
        dpr_hel[c] = (Dr_c @ vc) * g_c[None, :]
        dpu_hel[c] = f_c[:, None] * (vc @ Du_c.T)

    pt = np.einsum("ab,byu->ayu", U16, psi_hel)     # psi_tilde_a
    ptr = np.einsum("ab,byu->ayu", U16, dpr_hel)
    ptu = np.einsum("ab,byu->ayu", U16, dpu_hel)

    # Physical psi_a = G_RS psi_tilde_a
    p = np.einsum("ab,byu->ayu", G_RS, pt)
    pr = np.einsum("ab,byu->ayu", G_RS, ptr)
    pu = np.einsum("ab,byu->ayu", G_RS, ptu)

    Sig = meta["r_grid"][:, None] ** 2 + geom.a_sq * (meta["u"][None, :] ** 2)
    dV = (Sig / geom.Xi) * (meta["dr_dy"] * meta["wy"])[:, None] * meta["wu"][None, :]
    invL = 0.0 if geom.L_ads is None else 1.0 / geom.L_ads
    c_F = -0.25j * q_R_sign

    cov_div_sq = 0.0; cov_grad_sq = 0.0
    sup_div_sq = 0.0; sup_grad_sq = 0.0

    for iy in range(Ny):
        rv = meta["r_grid"][iy]
        for iu in range(Nu):
            uv = meta["u"][iu]
            A_a, full = eval_background_A_tetrad(geom, rv, uv, horizon_regular=True)
            _, einv, _, om, _, _, _, _, _, F, _, _ = full
            s = np.zeros(4, dtype=np.complex128)
            s[0] = einv[0, 0] * (1j * n_tau * geom.kappa) + einv[3, 0] * (1j * m_phi)
            s[3] = einv[0, 3] * (1j * n_tau * geom.kappa) + einv[3, 3] * (1j * m_phi)
            s_cov = s + (1j * q_R_sign * invL) * A_a
            Om = [0.25 * np.einsum("pq,pqij->ij", om[b], GAM2) for b in range(4)]
            F_sl = np.einsum("cd,cdij->ij", F, GAM2)
            w = dV[iy, iu]

            # Evaluate D_a psi_tilde_b and D_hat_a psi_b for all (a, b):
            div_cov = np.zeros(4, dtype=np.complex128)
            div_sup = np.zeros(4, dtype=np.complex128)
            grad_cov_n = 0.0
            grad_sup_n = 0.0
            for a in range(4):
                # e_a(pt_b) and e_a(p_b):
                for b in range(4):
                    if a == 1:
                        ea_pt = einv[1, 1] * ptr[4*b:4*b+4, iy, iu]
                        ea_p  = einv[1, 1] * pr[4*b:4*b+4, iy, iu]
                    elif a == 2:
                        ea_pt = einv[2, 2] * ptu[4*b:4*b+4, iy, iu]
                        ea_p  = einv[2, 2] * pu[4*b:4*b+4, iy, iu]
                    else:
                        ea_pt = np.zeros(4, dtype=np.complex128)
                        ea_p  = np.zeros(4, dtype=np.complex128)
                    # Covariant derivative D_a V_b = e_a(V_b) + (s_cov[a] + Om[a]) V_b + sum_c om[a, b, c] V_c
                    # Wait: check sign of divergence D^a V_a = sum_a (e_a(V_a) + (s_cov[a] + Om[a]) V_a + sum_c om[a, a, c] V_c)!
                    # Check om[a, a, c]: antisymmetric in last two indices -> om[a, b, c] with b=a is om[a, a, c] = -om[a, c, a]!
                    # Recall div_vec = sum_a om[a, a, c] in f2_kn_ads4_tetrad_operator.py line 317!
                    Da_pt_b = ea_pt + (s_cov[a] * I4 + Om[a]) @ pt[4*b:4*b+4, iy, iu] + sum(om[a, b, c] * pt[4*c:4*c+4, iy, iu] for c in range(4))
                    Da_p_b  = ea_p  + (s_cov[a] * I4 + Om[a]) @ p[4*b:4*b+4, iy, iu]  + sum(om[a, b, c] * p[4*c:4*c+4, iy, iu] for c in range(4))
                    # Supercovariant derivative D_hat_a psi_b = D_a psi_b + (1/(2L) gamma_a + c_F F_sl gamma_a) psi_b
                    W_a = 0.5 * invL * GAM[a] + c_F * (F_sl @ GAM[a])
                    Dhat_p_b = Da_p_b + W_a @ p[4*b:4*b+4, iy, iu]
                    grad_cov_n += float(np.sum(np.abs(Da_pt_b) ** 2))
                    grad_sup_n += float(np.sum(np.abs(Dhat_p_b) ** 2))
                    if a == b:
                        div_cov += Da_pt_b
                        div_sup += Dhat_p_b
            cov_div_sq += w * float(np.sum(np.abs(div_cov) ** 2))
            cov_grad_sq += w * grad_cov_n
            sup_div_sq += w * float(np.sum(np.abs(div_sup) ** 2))
            sup_grad_sq += w * grad_sup_n

    return dict(
        cov_div_rel=math.sqrt(cov_div_sq / max(cov_grad_sq, 1e-30)),
        sup_div_rel=math.sqrt(sup_div_sq / max(sup_grad_sq, 1e-30)),
    )


def main():
    t0 = time.time()
    print("================================================================================")
    print(" PAPER III — SYMMETRIES (S_T, S_C), SPIN-1/2 GHOSTS, TRANSVERSALITY & L=2 SCALE")
    print("================================================================================")

    # 1. Pointwise S_T and S_C
    pw_sym = verify_pointwise_symmetries()

    # 2. Spectral verification of S_T (lambda_{-n} = conj(lambda_{+n})) & S_C (lambda_{-n,-m,-q} = lambda_{+n,+m,+q})
    print("\n--- [Part 1] 2D Spectral Verification of S_T & S_C Conjugation (1/4-BPS & Off-BPS) ---")
    rp, L = 0.50, 1.0
    a_bps = rp * rp / L
    g_bps = KerrNewmanAdS4Geometry(rp, a_bps, q_for_target_TH(rp, a_bps, L, 0.001), L_ads=L)
    spec_sym = []
    for nt in [1.5, 2.5]:
        srf = 1.0 / math.sqrt(nt / 1.5)
        l_pp, a_pp, v_pp, m_pp = solve_lowest_phys(g_bps, +nt, +0.5, -1.0, Ny=26, Nu=10, sr=0.055 * srf)
        l_mp, a_mp, _, _       = solve_lowest_phys(g_bps, -nt, +0.5, -1.0, Ny=26, Nu=10, sr=0.055 * srf)
        l_mm, a_mm, _, _       = solve_lowest_phys(g_bps, -nt, -0.5, +1.0, Ny=26, Nu=10, sr=0.055 * srf)
        l_pm, a_pm, _, _       = solve_lowest_phys(g_bps, +nt, -0.5, +1.0, Ny=26, Nu=10, sr=0.055 * srf)
        err_st = abs(l_mp - l_pp.conjugate()) / abs(l_pp)
        err_sc = abs(l_mm - l_pp) / abs(l_pp)
        err_pm = abs(l_pm - l_pp.conjugate()) / abs(l_pp)
        pair_prod = l_pp * l_mp
        print(f"  1/4-BPS n=+-{nt:.1f}: lam(+n)={l_pp.real:+.8f}{l_pp.imag:+.8f}j | "
              f"|l(-n)-conj(l(+n))|rel={err_st:.2e} | |S_C|rel={err_sc:.2e} | pair Im/Re={abs(pair_prod.imag)/pair_prod.real:.2e}")
        assert err_st < 1e-8 and err_sc < 1e-8 and err_pm < 1e-8 and pair_prod.real > 0
        spec_sym.append(dict(regime="1/4-BPS", n=nt, lam_re=l_pp.real, lam_im=l_pp.imag,
                             err_ST_rel=err_st, err_SC_rel=err_sc, pair_det=pair_prod.real))
        if nt == 1.5:
            # Measure exact 2D covariant & supercovariant transversality right here!
            transv = measure_transversality(g_bps, v_pp, m_pp, n_tau=1.5, m_phi=0.5, q_R_sign=-1.0)
            print(f"  [Transversality at 1/4-BPS n=+3/2, T_H=1e-3]: cov_div_rel={transv['cov_div_rel']:.3e} | sup_div_rel={transv['sup_div_rel']:.3e}")

    # Off-BPS a=0.24 & a=0.26 negative-n_tau S_T and S_C conjugation checks!
    for a_off in [0.24, 0.26]:
        go = KerrNewmanAdS4Geometry(rp, a_off, q_for_target_TH(rp, a_off, L, 0.001), L_ads=L)
        lp, _, _, _  = solve_lowest_phys(go, +1.5, +0.5, -1.0, Ny=24, Nu=10, sr=0.05)
        lm, _, _, _  = solve_lowest_phys(go, -1.5, +0.5, -1.0, Ny=24, Nu=10, sr=0.05)
        lmm, _, _, _ = solve_lowest_phys(go, -1.5, -0.5, +1.0, Ny=24, Nu=10, sr=0.05)
        err_st = abs(lm - lp.conjugate()) / abs(lp)
        err_sc = abs(lmm - lp) / abs(lp)
        print(f"  Off-BPS a={a_off:.2f} n=+-1.5: lam(+3/2)={lp.real:+.6f}{lp.imag:+.6f}j | |S_T|rel={err_st:.2e} | |S_C|rel={err_sc:.2e}")
        assert err_st < 1e-8 and err_sc < 1e-8
        spec_sym.append(dict(regime=f"off-BPS a={a_off:.2f}", n=1.5, lam_re=lp.real, lam_im=lp.imag,
                             err_ST_rel=err_st, err_SC_rel=err_sc, pair_det=(lp * lm).real))

    # 3. Dedicated Converged (26x10) Spin-1/2 FP (+2/L) & NK (-2/L) Ghost Audit
    print("\n--- [Part 2] Converged (26x10) Spin-1/2 FP (+2/L) & NK (-2/L) Ghost Exclusion ---")
    ghost_rows = []
    for (qr, mp) in [(-1.0, +0.5), (-1.0, -0.5), (+1.0, +0.5), (+1.0, -0.5)]:
        for nt in [0.5, 1.5]:
            v_fp = solve_spin12_ghost(g_bps, mass=+2.0 / L, n_tau=nt, m_phi=mp, q_R_sign=qr, Ny=26, Nu=10, sigma_r=0.10)
            v_nk = solve_spin12_ghost(g_bps, mass=-2.0 / L, n_tau=nt, m_phi=mp, q_R_sign=qr, Ny=26, Nu=10, sigma_r=0.10)
            g5_err = abs(v_fp + v_nk) / abs(v_fp)
            print(f"  q_R={qr:+.0f}/L m={mp:+.1f} n={nt:+.1f}: |FP|={abs(v_fp):.6f} ({v_fp.real:+.5f}{v_fp.imag:+.5f}j) | "
                  f"|NK|={abs(v_nk):.6f} | |FP+NK|rel={g5_err:.2e}")
            assert abs(v_fp) > 1.8 and g5_err < 1e-8
            ghost_rows.append(dict(q_R_sign=qr, m_phi=mp, n_tau=nt,
                                   fp_re=v_fp.real, fp_im=v_fp.imag, fp_abs=abs(v_fp),
                                   nk_re=v_nk.real, nk_im=v_nk.imag, nk_abs=abs(v_nk), g5_pair_err=g5_err))
    min_ghost = min(r["fp_abs"] for r in ghost_rows)
    print(f"  >>> Minimum Spin-1/2 FP/NK Ghost Magnitude across all 8 sectors = {min_ghost:.6f}/L")

    # 4. Exact L = 2.0 Scale-Invariance Audit (r_+/L = 0.50 fixed)
    print("\n--- [Part 3] Exact AdS4 Scale-Invariance Check (L = 2.0, rp = 1.0 vs L = 1.0, rp = 0.5) ---")
    # Matching dimensionless T_H * L = 0.001 => T_H(L=2) = 0.0005!
    g_L2 = KerrNewmanAdS4Geometry(1.0, 0.5, q_for_target_TH(1.0, 0.5, 2.0, 0.0005), L_ads=2.0)
    l_L1, a_L1, _, _ = solve_lowest_phys(g_bps, 1.5, 0.5, -1.0, Ny=26, Nu=10, sr=0.055)
    l_L2, a_L2, _, _ = solve_lowest_phys(g_L2,  1.5, 0.5, -1.0, Ny=26, Nu=10, sr=0.055)
    z_L1 = l_L1 / g_bps.T_H
    z_L2 = l_L2 / g_L2.T_H
    scale_err = abs(z_L2 - z_L1) / abs(z_L1)
    print(f"  L=1 (rp=0.5, T=1e-3): lam/T_H = {z_L1.real:+.9f}{z_L1.imag:+.9f}j (g_tr={a_L1['gamma_trace_frac']:.1e})")
    print(f"  L=2 (rp=1.0, T=5e-4): lam/T_H = {z_L2.real:+.9f}{z_L2.imag:+.9f}j (g_tr={a_L2['gamma_trace_frac']:.1e})")
    print(f"  >>> Exact Dimensionless Scale Invariance |z(L=2) - z(L=1)|rel = {scale_err:.2e}")
    assert scale_err < 1e-8

    out_path = pathlib.Path(__file__).resolve().parent.parent / "data" / "p3_09_symmetries_ghosts_and_transversality.json"
    out_path.write_text(json.dumps(dict(
        pointwise_symmetries=pw_sym,
        spectral_symmetries=spec_sym,
        transversality=transv,
        spin12_ghosts=dict(rows=ghost_rows, min_abs=min_ghost),
        scale_invariance=dict(z_L1_re=z_L1.real, z_L1_im=z_L1.imag,
                              z_L2_re=z_L2.real, z_L2_im=z_L2.imag, rel_err=scale_err),
        elapsed_sec=time.time() - t0,
    ), indent=2))
    print(f"\nSaved to {out_path} in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
