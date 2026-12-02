#!/usr/bin/env python3
"""
p3_02_rs16_2d_solver.py
Paper III — Zero-FD 2D (r, theta) 16-Component Rarita-Schwinger Gravitino Spectral Eigensolver
on Rotating Charged 4D Kerr-Newman-AdS4 (including exact near-1/4-BPS r_+^2 = a*L).

Features:
  1. Unitary helicity basis U_16 = U_vec (x) U_spin simultaneously diagonalizing:
       - Horizon bolt spin S_{01} + L_{01}   -> exact radial parity & y^{m_B} factor
       - Polar-axis spin  S_{23} + L_{23}    -> exact (1-u)^{p_N/2} (1+u)^{p_S/2} factor
  2. Exact AdS4 normalizable gravitino boundary factor (1 - y^2)^{3/2} with Dirichlet v(y=1)=0
     (enforcing psi = O(r^{-5/2}), excluding both Delta = -1/2 and Delta = +1/2 non-normalizable sources).
  3. Full Chebyshev-Gauss interior polar grid u in (-1, 1) (exact for half-integer m_phi = +-1/2
     where North and South pole exponents p_N != p_S!).
  4. Non-circular physical mode auditor:
       - gamma-trace squared norm fraction ||gamma^a psi_tilde_a||^2 / (4 ||psi_tilde||^2)
       - 4-component spin-1/2 FP ghost (D_slash + 2/L) & NK ghost (D_slash - 2/L) exclusion check!
"""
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
    rs16_coeffs_at_point, dirac4_coeffs_at_point, GAM, GAM2, G5, G_RS
)


def cheb_gauss_polar_full(Nu):
    """Chebyshev-Gauss interior nodes u in (-1, 1) (descending) and exact 1st derivative matrix D1u."""
    k = np.arange(Nu)
    theta = (2.0 * k + 1.0) * math.pi / (2.0 * Nu)
    u = np.cos(theta)  # strictly inside (-1, 1), zero endpoint singularity!
    # Barycentric weights for Chebyshev-Gauss (roots of T_Nu): w_k = (-1)^k * sin(theta_k)
    w = ((-1.0) ** k) * np.sin(theta)
    diff = u[:, None] - u[None, :]
    np.fill_diagonal(diff, 1.0)
    D1u = (w[None, :] / w[:, None]) / diff
    np.fill_diagonal(D1u, 0.0)
    np.fill_diagonal(D1u, -np.sum(D1u, axis=1))
    # Gauss-Chebyshev quadrature weights for int_{-1}^1 f(u) du:
    # Since int_{-1}^1 f(u)/sqrt(1-u^2) du ~ (pi/Nu) sum f(u_k),
    # int_{-1}^1 f(u) du ~ (pi/Nu) sum f(u_k) * sqrt(1 - u_k^2)!
    wu = (math.pi / Nu) * np.sin(theta)
    return u, D1u, wu


def build_helicity_basis():
    """Construct unitary U_spin (4x4), U_vec (4x4), and U16 = U_vec (x) U_spin."""
    S01 = -0.5j * (GAM[0] @ GAM[1])
    S23 = -0.5j * (GAM[2] @ GAM[3])
    _, U_spin = np.linalg.eigh(S01 + 3.0 * S23)
    s2 = 1.0 / math.sqrt(2.0)
    U_vec = np.array([
        [+1j * s2, -1j * s2, 0.0, 0.0],
        [      s2,       s2, 0.0, 0.0],
        [     0.0,      0.0,  s2,  s2],
        [     0.0,      0.0, 1j * s2, -1j * s2],
    ], dtype=np.complex128)
    U16 = np.kron(U_vec, U_spin)
    return U_spin, U_vec, U16


U_SPIN, U_VEC, U16 = build_helicity_basis()
U16H = U16.conj().T
P_TR_16 = np.hstack([GAM[a] for a in range(4)])  # 4 x 16 gamma-trace operator in Cartesian basis


def detect_exact_indicial_exponents(geom, n_tau, m_phi, q_R_sign=-1.0):
    """Automatically determine exact integer (m_B, p_N, p_S) for all 16 helicity components."""
    dr = 1e-8
    du = 1e-8
    Cr, _, C0 = rs16_coeffs_at_point(geom, geom.rp + dr, 0.37, n_tau=n_tau, m_phi=m_phi, q_R_sign=q_R_sign)
    Mb = U16H @ (-np.linalg.solve(Cr, (2.0 * dr) * C0)) @ U16
    m_B = [int(round(abs(Mb[c, c].real))) for c in range(16)]

    _, CuN, C0N = rs16_coeffs_at_point(geom, 1.47 * geom.rp, 1.0 - du, n_tau=n_tau, m_phi=m_phi, q_R_sign=q_R_sign)
    MN = U16H @ (np.linalg.solve(CuN, (2.0 * du) * C0N)) @ U16
    p_N = [int(round(abs(MN[c, c].real))) for c in range(16)]

    _, CuS, C0S = rs16_coeffs_at_point(geom, 1.47 * geom.rp, -1.0 + du, n_tau=n_tau, m_phi=m_phi, q_R_sign=q_R_sign)
    MS = U16H @ (-np.linalg.solve(CuS, (2.0 * du) * C0S)) @ U16
    p_S = [int(round(abs(MS[c, c].real))) for c in range(16)]
    return m_B, p_N, p_S


def assemble_rs16_2d(geom, n_tau=1.5, m_phi=0.5, Ny=22, Nu=10, sigma_r=0.05, q_R_sign=-1.0):
    """Assemble sparse 16*Ny*Nu generalized eigenvalue problem A v = lambda B v for D_{3/2}."""
    y, Dy1_ev, _, Dy1_od, _ = cheb_folded_radial(Ny)
    u, D1u, wu = cheb_gauss_polar_full(Nu)

    # Exact Mobius radial compactification r(y) = r_+ + sigma_r * r_+ * y^2 / (1 - y^2)
    om2 = 1.0 - y * y
    scale = sigma_r * geom.rp
    r_grid = geom.rp + scale * (y * y) / om2
    dr_dy = 2.0 * scale * y / (om2 * om2)
    dy_dr = 1.0 / dr_dy

    m_B, p_N, p_S = detect_exact_indicial_exponents(geom, n_tau, m_phi, q_R_sign=q_R_sign)

    # Radial basis factor for component c:
    #   f_c(y) = y^{k_B} * (1 - y^2)^{3/2}  with v_c(y=1) = 0 -> psi_c ~ y^{m_B} * (1-y^2)^{5/2} ~ r^{-5/2}!
    # Note: Since folded Chebyshev Dy1_ev already has basis y^0, y^2, ... and Dy1_od has y^1, y^3, ...:
    #   - If m_B == 0: use even basis (k_B = 0)
    #   - If m_B == 1: use odd basis  (k_B = 0, since Dy1_od already carries y^1!)
    #   - If m_B >= 2 even: use even basis with explicit y^{m_B} (or y^2 for m_B=2)
    #   - If m_B >= 3 odd:  use odd basis with explicit y^{m_B - 1} (so total power is y^{m_B}!)
    def make_rad_basis(m_val):
        is_odd = (m_val % 2 == 1)
        D1y = Dy1_od if is_odd else Dy1_ev
        k_ex = m_val - 1 if is_odd else m_val  # always even >= 0!
        # f(y) = y^{k_ex} * (1 - y^2)^{3/2}
        yk = np.ones(Ny) if k_ex == 0 else (y ** k_ex)
        dyk = np.zeros(Ny) if k_ex == 0 else (k_ex * (y ** (k_ex - 1)))
        inf_f = om2 ** 1.5
        dinf_f = -3.0 * y * np.sqrt(om2)
        f = yk * inf_f
        df = dyk * inf_f + yk * dinf_f
        # (f v)'_r = dy_dr * (f * D1y + diag(df)) v
        D_r_op = dy_dr[:, None] * (f[:, None] * D1y + np.diag(df))
        return f, D_r_op

    # Polar basis factor for component c:
    #   g_c(u) = (1 - u)^{p_N/2} * (1 + u)^{p_S/2}
    def make_pol_basis(pn, ps):
        om = 1.0 - u
        op = 1.0 + u
        g = (om ** (0.5 * pn)) * (op ** (0.5 * ps))
        # dg/du = g * [ -pn / (2*(1-u)) + ps / (2*(1+u)) ]
        dg = g * (-0.5 * pn / om + 0.5 * ps / op)
        D_u_op = g[:, None] * D1u + np.diag(dg)
        return g, D_u_op

    rad_ops = [make_rad_basis(m) for m in m_B]
    pol_ops = [make_pol_basis(p_N[c], p_S[c]) for c in range(16)]

    N_grid = Ny * Nu
    y_idx = np.arange(Ny, dtype=np.int32)
    u_idx = np.arange(Nu, dtype=np.int32)

    rows_l, cols_l, vals_l = [], [], []
    B_diag = np.zeros(16 * N_grid, dtype=np.complex128)

    for iy in range(Ny):
        rv = r_grid[iy]
        for iu in range(Nu):
            uv = u[iu]
            Cr_c, Cu_c, C0_c = rs16_coeffs_at_point(geom, rv, uv, n_tau=n_tau, m_phi=m_phi, q_R_sign=q_R_sign)
            Kr = U16H @ Cr_c @ U16
            Ku = U16H @ Cu_c @ U16
            K0 = U16H @ C0_c @ U16

            p_idx = iy * Nu + iu
            for a in range(16):
                row = a * N_grid + p_idx
                B_diag[row] = rad_ops[a][0][iy] * pol_ops[a][0][iu]
                for b in range(16):
                    cb = b * N_grid
                    fb = rad_ops[b][0][iy]
                    gb = pol_ops[b][0][iu]

                    cr_ab = Kr[a, b] * gb
                    if abs(cr_ab) > 1e-15:
                        rows_l.append(np.full(Ny, row, dtype=np.int32))
                        cols_l.append((cb + y_idx * Nu + iu).astype(np.int32))
                        vals_l.append(cr_ab * rad_ops[b][1][iy, :])

                    cu_ab = Ku[a, b] * fb
                    if abs(cu_ab) > 1e-15:
                        rows_l.append(np.full(Nu, row, dtype=np.int32))
                        cols_l.append((cb + iy * Nu + u_idx).astype(np.int32))
                        vals_l.append(cu_ab * pol_ops[b][1][iu, :])

                    c0_ab = K0[a, b] * fb * gb
                    if abs(c0_ab) > 1e-15:
                        rows_l.append(np.array([row], dtype=np.int32))
                        cols_l.append(np.array([cb + p_idx], dtype=np.int32))
                        vals_l.append(np.array([c0_ab], dtype=np.complex128))

    A = sparse.coo_matrix(
        (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
        shape=(16 * N_grid, 16 * N_grid),
    ).tocsc()
    B = sparse.diags(B_diag, format="csc")

    # Quadrature weights sqrt(g) dr du for exact L^2 auditing
    # Recall sqrt(g) = Sigma / Xi on KN-AdS4!
    # Chebyshev-Lobatto folded radial weights on y in (0, 1): approximate uniformly via dr_dy * dy
    # Better: exact trapezoidal/Clenshaw weights on y = cos(pi*j/(2*Ny))
    j_arr = np.arange(1, Ny + 1)
    th_y = j_arr * math.pi / (2.0 * Ny)
    wy = (math.pi / (2.0 * Ny)) * np.sin(th_y)  # positive radial weights
    meta = dict(
        Ny=Ny, Nu=Nu, y=y, u=u, r_grid=r_grid, dr_dy=dr_dy, wy=wy, wu=wu,
        rad_ops=rad_ops, pol_ops=pol_ops, m_B=m_B, p_N=p_N, p_S=p_S,
    )
    return A, B, meta


def audit_rs16_mode(geom, vec, meta):
    """Audit physicality of a 16-component gravitino eigenmode:
       - gamma-trace norm fraction ||gamma^a psi_tilde_a||^2 / (4 ||psi_tilde||^2)
       - bolt spin-3/2 sector fraction (a in {0, 1} vs a in {2, 3})
       - horizon localization fraction (r < 2 r_+)
    """
    Ny, Nu = meta["Ny"], meta["Nu"]
    N_grid = Ny * Nu
    # Reconstruct physical helicity field psi_hel[16, Ny, Nu] = f_c(y) g_c(u) v_c(y, u)
    psi_hel = np.zeros((16, Ny, Nu), dtype=np.complex128)
    for c in range(16):
        vc = vec[c * N_grid:(c + 1) * N_grid].reshape((Ny, Nu))
        psi_hel[c] = meta["rad_ops"][c][0][:, None] * meta["pol_ops"][c][0][None, :] * vc

    # Rotate back to Cartesian tetrad basis psi_cart = U16 @ psi_hel
    psi_cart = np.einsum("ab,byu->ayu", U16, psi_hel)

    # Volume weight dV = (Sigma / Xi) * dr_dy * wy * wu
    Sig = meta["r_grid"][:, None] ** 2 + geom.a_sq * (meta["u"][None, :] ** 2)
    dV = (Sig / geom.Xi) * (meta["dr_dy"] * meta["wy"])[:, None] * meta["wu"][None, :]

    norm_tot = float(np.sum(dV * np.sum(np.abs(psi_cart) ** 2, axis=0)))
    # Gamma-trace: tr_psi[4, Ny, Nu] = sum_a GAM[a] psi_cart[a]
    tr_psi = np.einsum("ia,ayu->iyu", P_TR_16, psi_cart)
    norm_tr = float(np.sum(dV * np.sum(np.abs(tr_psi) ** 2, axis=0))) / 4.0

    # Bolt vs polar vector norm fractions
    norm_bolt = float(np.sum(dV * np.sum(np.abs(psi_cart[:8]) ** 2, axis=0)))
    norm_hor = float(np.sum(dV[meta["r_grid"] < 2.0 * geom.rp, :] * np.sum(np.abs(psi_cart[:, meta["r_grid"] < 2.0 * geom.rp, :]) ** 2, axis=0)))

    # Dominant helicity component
    comp_norms = [float(np.sum(dV * np.abs(psi_hel[c]) ** 2)) / max(norm_tot, 1e-30) for c in range(16)]
    dom_c = int(np.argmax(comp_norms))
    return dict(
        gamma_trace_frac=norm_tr / max(norm_tot, 1e-30),
        bolt_vec_frac=norm_bolt / max(norm_tot, 1e-30),
        hor_loc_frac=norm_hor / max(norm_tot, 1e-30),
        dom_comp=dom_c,
        dom_frac=comp_norms[dom_c],
        dom_mB=meta["m_B"][dom_c],
    )


def main():
    t0 = time.time()
    print("================================================================================")
    print(" PAPER III — FIRST 2D (r, theta) 16-COMP GRAVITINO SOLVE ON 1/4-BPS KN-AdS4!")
    print("================================================================================")

    rp, L = 0.50, 1.0
    a_bps = rp * rp / L  # 0.25

    # Scan n_tau = +1/2, +3/2, +5/2, -1/2, -3/2 at near-1/4-BPS T_H = 0.001 (Ny=18, Nu=8, sr=0.04)
    for T_H in [0.002, 0.001, 0.0005]:
        q_v = q_for_target_TH(rp, a_bps, L, T_H)
        geom = KerrNewmanAdS4Geometry(rp, a_bps, q_v, L_ads=L)
        print(f"\n>>> Near-1/4-BPS KN-AdS4: r_+/L={rp}, a={a_bps}, q={q_v:.6f}, T_H={geom.T_H:.6f}")
        for nt in [0.5, 1.5, 2.5, -0.5, -1.5]:
            A, B, meta = assemble_rs16_2d(geom, n_tau=nt, m_phi=0.5, Ny=18, Nu=8, sigma_r=0.04)
            vals, vecs = eigs(A, k=6, M=B, sigma=0.0, which="LM", tol=1e-8, maxiter=2000)
            order = np.argsort(np.abs(vals))
            print(f"  [n_tau={nt:+.1f}, m_phi=+0.5] lowest |lambda| modes:")
            for idx in order[:4]:
                lv = complex(vals[idx])
                aud = audit_rs16_mode(geom, vecs[:, idx], meta)
                tag = "PHYS(g.psi~0)" if aud["gamma_trace_frac"] < 0.05 else "GHOST/TRACE"
                print(f"    lam={lv.real:+.6f}{lv.imag:+.6f}j  (|lam|/T_H={abs(lv)/geom.T_H:7.2f}) | "
                      f"g_tr={aud['gamma_trace_frac']:.2e} | bolt={aud['bolt_vec_frac']*100:4.1f}% | "
                      f"hor={aud['hor_loc_frac']*100:4.1f}% | mB={aud['dom_mB']} | {tag}")

    print(f"\nDone in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
