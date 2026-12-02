#!/usr/bin/env python3
"""
Zero-FD ComplexDual 14-Component Coupled Einstein-Maxwell-Lambda Fluctuation Operator
on Exact Euclidean 4D Kerr-Newman-AdS4 in Carter's Orthonormal Tetrad.

Action (16*pi*G = 1):
    I_E  = int sqrt(g) [ -(R - 2*Lambda) + F_{mu nu} F^{mu nu} ]
    I_gf = (1/2) int sqrt(g) (nabla^rho hbar_{rho mu})^2 + 2 int sqrt(g) (nabla^mu a_mu)^2

With canonically normalized photon perturbation a_tilde_c = 2*sqrt(2) * a_c:
    I^(2) = (1/4) int sqrt(g) [ hbar^{ab} (O_hh h + O_ha a_tilde)_{ab}
                                + a_tilde^c (O_ah h + O_aa a_tilde)_c ]

Exact 4 blocks of O_14 acting on Psi = (H_{ab} [10], a_tilde_c [4]):
    (O_hh H)_{ab} = -nabla^2 H_{ab} - 2 R_{acbd} H^{cd}
                    + T_{ac} H^c_b + T_{bc} H^c_a + F^2 H_{ab} + 4 F_{ac} F_{bd} H^{cd}
                    - delta_{ab} (T_{cd} H^{cd} + (1/2) H F^2)
    (O_ha a~)_{ab} = (1/sqrt(2)) [ -2 (F_{ac} f~_{bc} + F_{bc} f~_{ac}) + delta_{ab} F_{cd} f~_{cd} ]
    (O_ah H)_b     = (1/sqrt(2)) [ 4 (nabla_c hbar_{dc}) F_{db} + 4 H_{dc} (nabla_c F_{db})
                                   - 4 (nabla_c H_{db}) F_{dc} ]
    (O_aa a~)_b    = -nabla^2 a~_b + R_{bc} a~_c

where f~_{ab} = nabla_a a~_b - nabla_b a~_a, T_{ab} = 2 F_{ac} F_{bc} - (1/2) delta_{ab} F^2,
and F^2 = F_{cd} F_{cd}.

Verified non-circularly by:
  1. Pointwise Einstein-Maxwell (R_{ab} - Lambda delta_{ab} - T_{ab} = 0), Maxwell (div F = 0),
     and Bianchi (dF = 0) identities to < 1e-13.
  2. Exact U(1) Maxwell gauge intertwining: O_14(0, nabla chi) = (0, nabla(-nabla^2 chi)).
  3. Exact diffeomorphism intertwining:
     O_14(L_xi g, 2*sqrt(2) xi^c F_{c .}) = (L_V g, -nabla(nabla.(2*sqrt(2) xi^c F_{c .})))
     with V_b = -nabla^2 xi_b - R_{bc} xi_c.
  4. Exact reality of the 14-component spin-weighted PT-symmetric basis P_mix_14 for m_phi = 0.
"""
import math
import numpy as np

# 10 symmetric metric components (identical ordering to kerr_tetrad_lichnerowicz.py)
SYM_PAIRS = [
    (0, 0), (1, 1), (2, 2), (3, 3),
    (1, 2), (0, 3), (0, 1),
    (0, 2), (1, 3), (2, 3),
]
PAIR_TO_SYM = {}
for _idx, (_a, _b) in enumerate(SYM_PAIRS):
    PAIR_TO_SYM[(_a, _b)] = _idx
    PAIR_TO_SYM[(_b, _a)] = _idx

SQRT2 = math.sqrt(2.0)
INV_SQRT2 = 1.0 / SQRT2


class ComplexDual:
    """First-order forward-mode dual number over C (zero-FD exact derivatives)."""
    __slots__ = ("v", "d")

    def __init__(self, v, d=0.0):
        self.v = complex(v)
        self.d = complex(d)

    def __add__(self, o):
        if isinstance(o, ComplexDual):
            return ComplexDual(self.v + o.v, self.d + o.d)
        return ComplexDual(self.v + o, self.d)

    def __radd__(self, o):
        return ComplexDual(o + self.v, self.d)

    def __sub__(self, o):
        if isinstance(o, ComplexDual):
            return ComplexDual(self.v - o.v, self.d - o.d)
        return ComplexDual(self.v - o, self.d)

    def __rsub__(self, o):
        return ComplexDual(o - self.v, -self.d)

    def __neg__(self):
        return ComplexDual(-self.v, -self.d)

    def __mul__(self, o):
        if isinstance(o, ComplexDual):
            return ComplexDual(self.v * o.v, self.d * o.v + self.v * o.d)
        return ComplexDual(self.v * o, self.d * o)

    def __rmul__(self, o):
        return ComplexDual(o * self.v, o * self.d)

    def __truediv__(self, o):
        if isinstance(o, ComplexDual):
            return ComplexDual(self.v / o.v, (self.d * o.v - self.v * o.d) / (o.v * o.v))
        return ComplexDual(self.v / o, self.d / o)

    def __rtruediv__(self, o):
        return ComplexDual(o / self.v, -o * self.d / (self.v * self.v))

    def sqrt(self):
        sv = np.sqrt(self.v)
        return ComplexDual(sv, self.d / (2.0 * sv))


def q_ext_kn_ads4(rp, a, L=1.0):
    """Exact extremal electric charge parameter q_ext(r_+, a, L) where kappa = 0."""
    invL2 = 0.0 if (L is None or np.isinf(L)) else 1.0 / (L * L)
    q2 = rp * rp * (1.0 + 3.0 * rp * rp * invL2) - a * a * (1.0 - rp * rp * invL2)
    assert q2 >= -1e-14, f"Super-extremal spin: q_ext^2 = {q2} < 0 for rp={rp}, a={a}, L={L}"
    return math.sqrt(max(0.0, q2))


def q_for_target_TH(rp, a, L, T_target):
    """Exact closed-form charge parameter q(r_+, a, L, T_H) yielding target T_H = kappa/(2*pi)."""
    kap = 2.0 * math.pi * T_target
    invL2 = 0.0 if (L is None or np.isinf(L)) else 1.0 / (L * L)
    # kappa = [rp^2(1 + 3*rp^2/L^2) - a^2(1 - rp^2/L^2) - q^2] / [2*rp*(rp^2 + a^2)]
    q2 = (rp * rp * (1.0 + 3.0 * rp * rp * invL2)
          - a * a * (1.0 - rp * rp * invL2)
          - 2.0 * rp * (rp * rp + a * a) * kap)
    assert q2 >= -1e-14, f"Unreachable T_target={T_target} for rp={rp}, a={a}, L={L}: q2={q2}"
    return math.sqrt(max(0.0, q2))


class KerrNewmanAdS4Geometry:
    """Exact Euclidean 4D Kerr-Newman-AdS4 geometry + Maxwell field in Carter's orthonormal tetrad.

    Metric in co-rotating horizon coordinates (tau, r, u=cos(theta), phit = phi - i*Omega_H*tau):
        Delta_r(r) = (r^2 + a^2)(1 + r^2/L^2) - 2*M*r + q^2,   Delta_r(r_+) = 0
        Delta_u(u) = (1 - u^2)(1 - a^2 u^2 / L^2),             Xi = 1 - a^2/L^2
        Sigma(r,u) = r^2 + a^2 u^2
    Maxwell field in orthonormal Carter tetrad:
        F_{01} = +i * q * (r^2 - a^2 u^2) / Sigma^2
        F_{23} =  2 * a * q * r * u / Sigma^2
        (all other independent components vanish identically!).
    """

    def __init__(self, rp, a, q, L_ads=1.0):
        self.rp = float(rp)
        self.a = float(a)
        self.q = float(q)
        self.L_ads = None if (L_ads is None or np.isinf(L_ads)) else float(L_ads)
        self.invL2 = 0.0 if self.L_ads is None else 1.0 / (self.L_ads * self.L_ads)
        self.Lambda = -3.0 * self.invL2

        self.a_sq = self.a * self.a
        self.q_sq = self.q * self.q
        self.ia = 1j * self.a
        self.Xi = 1.0 - self.a_sq * self.invL2
        assert self.Xi > 0.0, f"Need a < L: got a={self.a}, L={self.L_ads}"

        self.M = ((self.rp * self.rp + self.a_sq) * (1.0 + self.rp * self.rp * self.invL2)
                  + self.q_sq) / (2.0 * self.rp)
        dDr_rp = (2.0 * self.rp * (1.0 + self.rp * self.rp * self.invL2)
                  + (self.rp * self.rp + self.a_sq) * (2.0 * self.rp * self.invL2)
                  - 2.0 * self.M)
        self.kappa = dDr_rp / (2.0 * (self.rp * self.rp + self.a_sq))
        self.T_H = self.kappa / (2.0 * math.pi)
        # Physical horizon angular velocity in Boyer-Lindquist coordinates:
        # Omega_H_BL = a*Xi / (r_+^2 + a^2) so that e^3 = f3*( (r^2+a^2)/Xi dphit + ((r^2+a^2)/Xi*i*Om - i*a) dtau )
        # vanishes along d/dtau at r = r_+.
        self.Omega_H = self.a * self.Xi / (self.rp * self.rp + self.a_sq)
        self.iOm = 1j * self.Omega_H

        # Exact extremal near-horizon AdS2 radius L_2^2 and bolt integral I_bolt:
        self.L2_sq = (self.rp * self.rp + self.a_sq) / (1.0 + (self.a_sq + 6.0 * self.rp * self.rp) * self.invL2)
        self.Q_phys = self.q / self.Xi
        self.Area = 4.0 * math.pi * (self.rp * self.rp + self.a_sq) / self.Xi

    def _geom_and_F_dual(self, r, u):
        """Forward-mode dual evaluation of (e, einv, gam, om, F) and their exact derivatives."""
        a_sq = self.a_sq
        q = self.q
        q_sq = self.q_sq
        ia = self.ia
        Xi = self.Xi
        invL2 = self.invL2
        M = self.M
        iOm = self.iOm

        Dr = (r * r + a_sq) * (1.0 + r * r * invL2) - 2.0 * M * r + q_sq
        Du = (1.0 - u * u) * (1.0 - a_sq * invL2 * u * u)
        Sig = r * r + a_sq * u * u

        dDr_dr = 2.0 * r * (1.0 + r * r * invL2) + (r * r + a_sq) * (2.0 * r * invL2) - 2.0 * M
        dDu_du = -2.0 * u * (1.0 - a_sq * invL2 * u * u) + (1.0 - u * u) * (-2.0 * a_sq * invL2 * u)
        dSig_dr = 2.0 * r
        dSig_du = 2.0 * a_sq * u

        sqDr = Dr.sqrt()
        sqDu = Du.sqrt()
        sqSig = Sig.sqrt()

        B = ia * (1.0 - u * u) / Xi
        A = 1.0 + B * iOm
        D = (r * r + a_sq) / Xi
        C = D * iOm - ia

        dB_du = -2.0 * ia * u / Xi
        dA_du = dB_du * iOm
        dD_dr = 2.0 * r / Xi
        dC_dr = dD_dr * iOm

        f0 = sqDr / sqSig
        df0_dr = f0 * (0.5 * dDr_dr / Dr - 0.5 * dSig_dr / Sig)
        df0_du = f0 * (-0.5 * dSig_du / Sig)

        f1 = sqSig / sqDr
        df1_dr = f1 * (0.5 * dSig_dr / Sig - 0.5 * dDr_dr / Dr)
        df1_du = f1 * (0.5 * dSig_du / Sig)

        f2 = sqSig / sqDu
        df2_dr = f2 * (0.5 * dSig_dr / Sig)
        df2_du = f2 * (0.5 * dSig_du / Sig - 0.5 * dDu_du / Du)

        f3 = sqDu / sqSig
        df3_dr = f3 * (-0.5 * dSig_dr / Sig)
        df3_du = f3 * (0.5 * dDu_du / Du - 0.5 * dSig_du / Sig)

        e_v = np.zeros((4, 4), dtype=np.complex128);   e_d = np.zeros((4, 4), dtype=np.complex128)
        der_v = np.zeros((4, 4), dtype=np.complex128); der_d = np.zeros((4, 4), dtype=np.complex128)
        deu_v = np.zeros((4, 4), dtype=np.complex128); deu_d = np.zeros((4, 4), dtype=np.complex128)

        def set_d(av, ad, i, j, x):
            av[i, j] = x.v; ad[i, j] = x.d

        e00 = f0 * A; e03 = f0 * B; e30 = f3 * C; e33 = f3 * D
        set_d(e_v, e_d, 0, 0, e00); set_d(e_v, e_d, 0, 3, e03)
        set_d(e_v, e_d, 1, 1, f1);  set_d(e_v, e_d, 2, 2, f2)
        set_d(e_v, e_d, 3, 0, e30); set_d(e_v, e_d, 3, 3, e33)

        set_d(der_v, der_d, 0, 0, df0_dr * A);              set_d(der_v, der_d, 0, 3, df0_dr * B)
        set_d(der_v, der_d, 1, 1, df1_dr);                  set_d(der_v, der_d, 2, 2, df2_dr)
        set_d(der_v, der_d, 3, 0, df3_dr * C + f3 * dC_dr); set_d(der_v, der_d, 3, 3, df3_dr * D + f3 * dD_dr)

        set_d(deu_v, deu_d, 0, 0, df0_du * A + f0 * dA_du); set_d(deu_v, deu_d, 0, 3, df0_du * B + f0 * dB_du)
        set_d(deu_v, deu_d, 1, 1, df1_du);                  set_d(deu_v, deu_d, 2, 2, df2_du)
        set_d(deu_v, deu_d, 3, 0, df3_du * C);              set_d(deu_v, deu_d, 3, 3, df3_du * D)

        det03 = e00 * e33 - e03 * e30
        ei_v = np.zeros((4, 4), dtype=np.complex128); ei_d = np.zeros((4, 4), dtype=np.complex128)
        set_d(ei_v, ei_d, 0, 0,  e33 / det03); set_d(ei_v, ei_d, 0, 3, -e03 / det03)
        set_d(ei_v, ei_d, 1, 1,  1.0 / f1);    set_d(ei_v, ei_d, 2, 2,  1.0 / f2)
        set_d(ei_v, ei_d, 3, 0, -e30 / det03); set_d(ei_v, ei_d, 3, 3,  e00 / det03)

        de_v = np.zeros((4, 4, 4), dtype=np.complex128); de_d = np.zeros((4, 4, 4), dtype=np.complex128)
        de_v[1] = der_v; de_d[1] = der_d
        de_v[2] = deu_v; de_d[2] = deu_d

        curl_v = de_v - np.transpose(de_v, (2, 1, 0))
        curl_d = de_d - np.transpose(de_d, (2, 1, 0))

        gam_v = -np.einsum("man,mb,nc->bca", curl_v, ei_v, ei_v)
        gam_d = -(np.einsum("man,mb,nc->bca", curl_d, ei_v, ei_v)
                  + np.einsum("man,mb,nc->bca", curl_v, ei_d, ei_v)
                  + np.einsum("man,mb,nc->bca", curl_v, ei_v, ei_d))

        om_v = 0.5 * (np.transpose(gam_v, (0, 2, 1)) + np.transpose(gam_v, (1, 0, 2)) - np.transpose(gam_v, (2, 1, 0)))
        om_d = 0.5 * (np.transpose(gam_d, (0, 2, 1)) + np.transpose(gam_d, (1, 0, 2)) - np.transpose(gam_d, (2, 1, 0)))

        # Exact Maxwell 2-form F_{ab} in orthonormal Carter tetrad:
        Sig2 = Sig * Sig
        F01 = (1j * q) * (r * r - a_sq * u * u) / Sig2
        F23 = (2.0 * self.a * q) * r * u / Sig2
        F_v = np.zeros((4, 4), dtype=np.complex128); F_d = np.zeros((4, 4), dtype=np.complex128)
        set_d(F_v, F_d, 0, 1, F01);  set_d(F_v, F_d, 1, 0, -F01)
        set_d(F_v, F_d, 2, 3, F23);  set_d(F_v, F_d, 3, 2, -F23)

        return e_v, ei_v, ei_d, gam_v, om_v, om_d, F_v, F_d

    def full_geom_at_point(self, r, u):
        """Return exact e, einv, gam, om, deinv_dr, deinv_du, dom_dr, dom_du, R, F, nabla_F, T_em."""
        e, einv, deinv_dr, gam, om, dom_dr, F, dF_dr = self._geom_and_F_dual(ComplexDual(r, 1.0), ComplexDual(u, 0.0))
        _, _,    deinv_du, _,   _,  dom_du, _, dF_du = self._geom_and_F_dual(ComplexDual(r, 0.0), ComplexDual(u, 1.0))

        ec_om = np.zeros((4, 4, 4, 4), dtype=np.complex128)
        ec_om[1] = einv[1, 1] * dom_dr
        ec_om[2] = einv[2, 2] * dom_du

        # Exact Riemann tensor R_{abcd} (verified to 1e-15!)
        R = (np.transpose(ec_om, (2, 3, 0, 1))
             - np.transpose(ec_om, (2, 3, 1, 0))
             + np.einsum("cae,deb->abcd", om, om)
             - np.einsum("dae,ceb->abcd", om, om)
             - np.einsum("cde,eab->abcd", gam, om))

        # Exact covariant derivative nabla_c F_{ab} = e_c(F_{ab}) + om_{c,ad} F_{db} + om_{c,bd} F_{ad}:
        ec_F = np.zeros((4, 4, 4), dtype=np.complex128)
        ec_F[1] = einv[1, 1] * dF_dr
        ec_F[2] = einv[2, 2] * dF_du
        nabla_F = (ec_F
                   + np.einsum("cad,db->cab", om, F)
                   + np.einsum("cbd,ad->cab", om, F))

        # Exact stress-energy tensor T_{ab} = 2 F_{ac} F_{bc} - (1/2) delta_{ab} F_{cd} F_{cd}:
        F2 = np.einsum("cd,cd->", F, F)
        T_em = 2.0 * np.einsum("ac,bc->ab", F, F) - 0.5 * F2 * np.eye(4, dtype=np.complex128)

        return e, einv, gam, om, deinv_dr, deinv_du, dom_dr, dom_du, R, F, nabla_F, T_em

    def coupled_14x14_coeffs(self, r, u, n_tau=0, m_phi=0):
        """Return exact 14x14 PDE coefficient matrices (C_rr, C_uu, C_r, C_u, C_0) for O_14
        acting on Psi(r, u) * exp(i*n_tau*kappa*tau + i*m_phi*phit), where
            Psi[0..9]  = H_{ab} in SYM_PAIRS ordering
            Psi[10..13] = a_tilde_c = 2*sqrt(2) * a_c  (c = 0, 1, 2, 3).
        """
        (e, einv, gam, om, deinv_dr, deinv_du, dom_dr, dom_du,
         R, F, nabla_F, T_em) = self.full_geom_at_point(r, u)

        ik_tau = 1j * n_tau * self.kappa
        ik_phi = 1j * m_phi

        s = np.zeros(4, dtype=np.complex128)
        s[0] = einv[0, 0] * ik_tau + einv[3, 0] * ik_phi
        s[3] = einv[0, 3] * ik_tau + einv[3, 3] * ik_phi
        e1r = einv[1, 1]
        e2u = einv[2, 2]
        de1r_dr = deinv_dr[1, 1]
        de2u_du = deinv_du[2, 2]

        div_vec = np.einsum("cce->e", om)
        Ric = np.einsum("abad->bd", R)
        F2 = np.einsum("cd,cd->", F, F)

        # ---- Build 10x10 spin-2 connection matrices W2[c] and 4x4 spin-1 matrices W1[c] ----
        def build_W2(om_c):
            W = np.zeros((10, 10), dtype=np.complex128)
            for row, (a, b) in enumerate(SYM_PAIRS):
                for d in range(4):
                    if om_c[a, d] != 0.0:
                        W[row, PAIR_TO_SYM[(d, b)]] += om_c[a, d]
                    if om_c[b, d] != 0.0:
                        W[row, PAIR_TO_SYM[(a, d)]] += om_c[b, d]
            return W

        W2 = [build_W2(om[c]) for c in range(4)]
        dW2_1_dr = build_W2(dom_dr[1])
        dW2_2_du = build_W2(dom_du[2])

        # For a 1-form a~_b: (nabla_c a~)_b = e_c(a~_b) + om_{c, b d} a~_d => (W1[c])_{b,d} = om[c, b, d]!
        W1 = [om[c].copy() for c in range(4)]
        dW1_1_dr = dom_dr[1].copy()
        dW1_2_du = dom_du[2].copy()

        # Allocate 14x14 operator coefficient blocks:
        C_rr = np.zeros((14, 14), dtype=np.complex128)
        C_uu = np.zeros((14, 14), dtype=np.complex128)
        C_r  = np.zeros((14, 14), dtype=np.complex128)
        C_u  = np.zeros((14, 14), dtype=np.complex128)
        C_0  = np.zeros((14, 14), dtype=np.complex128)

        # ================= BLOCK (0:10, 0:10): O_hh =================
        I10 = np.eye(10, dtype=np.complex128)
        C_rr[:10, :10] = -(e1r * e1r) * I10
        C_uu[:10, :10] = -(e2u * e2u) * I10
        C_r[:10, :10]  = -((e1r * de1r_dr + div_vec[1] * e1r) * I10 + 2.0 * e1r * W2[1])
        C_u[:10, :10]  = -((e2u * de2u_du + div_vec[2] * e2u) * I10 + 2.0 * e2u * W2[2])

        D2_0 = s[0] * I10 + W2[0]
        D2_3 = s[3] * I10 + W2[3]
        C0_hh = -(D2_0 @ D2_0 + D2_3 @ D2_3 + e1r * dW2_1_dr + W2[1] @ W2[1]
                  + e2u * dW2_2_du + W2[2] @ W2[2])
        for c_i in range(4):
            C0_hh -= div_vec[c_i] * (s[c_i] * I10 + W2[c_i])

        # Algebraic curvature + background Maxwell endomorphisms on H_{ab}:
        #   -2 R_{acbd} H^{cd} + T_{ac} H^c_b + T_{bc} H^c_a + F^2 H_{ab} + 4 F_{ac} F_{bd} H^{cd}
        #   - delta_{ab} (T_{cd} H^{cd} + (1/2) H F^2)
        E_hh = np.zeros((10, 10), dtype=np.complex128)
        for row, (a, b) in enumerate(SYM_PAIRS):
            E_hh[row, row] += F2
            for c_i in range(4):
                E_hh[row, PAIR_TO_SYM[(c_i, b)]] += T_em[a, c_i]
                E_hh[row, PAIR_TO_SYM[(a, c_i)]] += T_em[b, c_i]
                for d_i in range(4):
                    col = PAIR_TO_SYM[(c_i, d_i)]
                    E_hh[row, col] += -2.0 * R[a, c_i, b, d_i] + 4.0 * F[a, c_i] * F[b, d_i]
            if a == b:
                for c_i in range(4):
                    E_hh[row, PAIR_TO_SYM[(c_i, c_i)]] -= 0.5 * F2
                    for d_i in range(4):
                        E_hh[row, PAIR_TO_SYM[(c_i, d_i)]] -= T_em[c_i, d_i]
        C_0[:10, :10] = C0_hh + E_hh

        # ================= BLOCK (10:14, 10:14): O_aa =================
        I4 = np.eye(4, dtype=np.complex128)
        C_rr[10:, 10:] = -(e1r * e1r) * I4
        C_uu[10:, 10:] = -(e2u * e2u) * I4
        C_r[10:, 10:]  = -((e1r * de1r_dr + div_vec[1] * e1r) * I4 + 2.0 * e1r * W1[1])
        C_u[10:, 10:]  = -((e2u * de2u_du + div_vec[2] * e2u) * I4 + 2.0 * e2u * W1[2])

        D1_0 = s[0] * I4 + W1[0]
        D1_3 = s[3] * I4 + W1[3]
        C0_aa = -(D1_0 @ D1_0 + D1_3 @ D1_3 + e1r * dW1_1_dr + W1[1] @ W1[1]
                  + e2u * dW1_2_du + W1[2] @ W1[2])
        for c_i in range(4):
            C0_aa -= div_vec[c_i] * (s[c_i] * I4 + W1[c_i])
        # + R_{bc} a~_c:
        C_0[10:, 10:] = C0_aa + Ric

        # ================= BLOCK (0:10, 10:14): O_ha =================
        # (O_ha a~)_{ab} = (1/sqrt(2)) [ -2 (F_{ac} f~_{bc} + F_{bc} f~_{ac}) + delta_{ab} F_{cd} f~_{cd} ]
        # where f~_{pq} = nabla_p a~_q - nabla_q a~_p
        #       = (e_p a~_q + om_{p,qd} a~_d) - (e_q a~_p + om_{q,pd} a~_d).
        # Express nabla_p a~_q = (A_r[p,q,k] d_r + A_u[p,q,k] d_u + A_0[p,q,k]) a~_k:
        Ar = np.zeros((4, 4, 4), dtype=np.complex128)
        Au = np.zeros((4, 4, 4), dtype=np.complex128)
        A0 = np.zeros((4, 4, 4), dtype=np.complex128)
        for p in range(4):
            for q_i in range(4):
                if p == 1:
                    Ar[p, q_i, q_i] += e1r
                elif p == 2:
                    Au[p, q_i, q_i] += e2u
                else:
                    A0[p, q_i, q_i] += s[p]
                A0[p, q_i, :] += om[p, q_i, :]
        # Antisymmetrize in (p, q) -> f~_{pq}:
        Fr = Ar - np.transpose(Ar, (1, 0, 2))
        Fu = Au - np.transpose(Au, (1, 0, 2))
        F0 = A0 - np.transpose(A0, (1, 0, 2))

        Cr_ha = np.zeros((10, 4), dtype=np.complex128)
        Cu_ha = np.zeros((10, 4), dtype=np.complex128)
        C0_ha = np.zeros((10, 4), dtype=np.complex128)
        # Precompute F_{cd} f~_{cd} (vector of length 4 in k):
        F_tr_r = np.einsum("cd,cdk->k", F, Fr)
        F_tr_u = np.einsum("cd,cdk->k", F, Fu)
        F_tr_0 = np.einsum("cd,cdk->k", F, F0)
        for row, (a, b) in enumerate(SYM_PAIRS):
            # -2 (F_{ac} f~_{bc} + F_{bc} f~_{ac})
            vr = -2.0 * (np.einsum("c,ck->k", F[a], Fr[b]) + np.einsum("c,ck->k", F[b], Fr[a]))
            vu = -2.0 * (np.einsum("c,ck->k", F[a], Fu[b]) + np.einsum("c,ck->k", F[b], Fu[a]))
            v0 = -2.0 * (np.einsum("c,ck->k", F[a], F0[b]) + np.einsum("c,ck->k", F[b], F0[a]))
            if a == b:
                vr = vr + F_tr_r
                vu = vu + F_tr_u
                v0 = v0 + F_tr_0
            Cr_ha[row] = INV_SQRT2 * vr
            Cu_ha[row] = INV_SQRT2 * vu
            C0_ha[row] = INV_SQRT2 * v0
        C_r[:10, 10:] = Cr_ha
        C_u[:10, 10:] = Cu_ha
        C_0[:10, 10:] = C0_ha

        # ================= BLOCK (10:14, 0:10): O_ah =================
        # (O_ah H)_b = (1/sqrt(2)) [ 4 (nabla_c hbar_{dc}) F_{db}
        #                            + 4 H_{dc} (nabla_c F_{db})
        #                            - 4 (nabla_c H_{db}) F_{dc} ]
        # First express nabla_c H_{pq} = (Hr[c,p,q,col] d_r + Hu[c,p,q,col] d_u + H0[c,p,q,col]) H[col]:
        Hr = np.zeros((4, 4, 4, 10), dtype=np.complex128)
        Hu = np.zeros((4, 4, 4, 10), dtype=np.complex128)
        H0 = np.zeros((4, 4, 4, 10), dtype=np.complex128)
        for p in range(4):
            for q_i in range(4):
                col_pq = PAIR_TO_SYM[(p, q_i)]
                Hr[1, p, q_i, col_pq] += e1r
                Hu[2, p, q_i, col_pq] += e2u
                H0[0, p, q_i, col_pq] += s[0]
                H0[3, p, q_i, col_pq] += s[3]
                for c_i in range(4):
                    for e_i in range(4):
                        if om[c_i, p, e_i] != 0.0:
                            H0[c_i, p, q_i, PAIR_TO_SYM[(e_i, q_i)]] += om[c_i, p, e_i]
                        if om[c_i, q_i, e_i] != 0.0:
                            H0[c_i, p, q_i, PAIR_TO_SYM[(p, e_i)]] += om[c_i, q_i, e_i]

        # div_hbar[d, col] = nabla_c H_{dc} - (1/2) nabla_d H_{cc}
        div_hr = np.einsum("cdck->dk", Hr) - 0.5 * np.einsum("dcck->dk", Hr)
        div_hu = np.einsum("cdck->dk", Hu) - 0.5 * np.einsum("dcck->dk", Hu)
        div_h0 = np.einsum("cdck->dk", H0) - 0.5 * np.einsum("dcck->dk", H0)

        Cr_ah = (4.0 * INV_SQRT2) * (np.einsum("dk,db->bk", div_hr, F)
                                     - np.einsum("cdbk,dc->bk", Hr, F))
        Cu_ah = (4.0 * INV_SQRT2) * (np.einsum("dk,db->bk", div_hu, F)
                                     - np.einsum("cdbk,dc->bk", Hu, F))
        C0_ah = (4.0 * INV_SQRT2) * (np.einsum("dk,db->bk", div_h0, F)
                                     - np.einsum("cdbk,dc->bk", H0, F))
        # Add + (4/sqrt(2)) H_{dc} (nabla_c F_{db}):
        for d_i in range(4):
            for c_i in range(4):
                col = PAIR_TO_SYM[(d_i, c_i)]
                C0_ah[:, col] += (4.0 * INV_SQRT2) * nabla_F[c_i, d_i, :]

        C_r[10:, :10] = Cr_ah
        C_u[10:, :10] = Cu_ah
        C_0[10:, :10] = C0_ah

        return C_rr, C_uu, C_r, C_u, C_0, R, F, T_em


def build_P_mix_14():
    """Spin-weighted 14x14 PT-symmetric basis making O_14 strictly REAL for m_phi = 0!
    In SYM_PAIRS = [(0,0),(1,1),(2,2),(3,3),(1,2),(0,3),(0,1),(0,2),(1,3),(2,3)],
    index 0 is purely imaginary while indices 1,2,3 are purely real (matching F_01 = i*real, F_23 = real).
    Graviton components 0..9 (identical to k3_kerr_ads4_schwarzian_modes.py):
       0: H_00 - H_11 - i H_01   (bolt m = |n_tau - 2|, u-EVEN, pole 1)
       1: H_00 - H_11 + i H_01   (bolt m =  n_tau + 2,  u-EVEN, pole 1)
       2: H_00 + H_11            (bolt m =  n_tau,      u-EVEN, pole 1)
       3: H_22 + H_33            (bolt m =  n_tau,      u-EVEN, pole 1)
       4: H_22 - H_33            (bolt m =  n_tau,      u-EVEN, pole 1 - u^2)
       5: H_23                   (bolt m =  n_tau,      u-ODD,  pole 1 - u^2)
       6: H_12 - i H_02          (bolt m =  n_tau + 1,  u-ODD,  pole sqrt(1 - u^2))
       7: H_12 + i H_02          (bolt m = |n_tau - 1|, u-ODD,  pole sqrt(1 - u^2))
       8: H_13 - i H_03          (bolt m =  n_tau + 1,  u-EVEN, pole sqrt(1 - u^2))
       9: H_13 + i H_03          (bolt m = |n_tau - 1|, u-EVEN, pole sqrt(1 - u^2))
    Photon components 10..13 (a~_c = 2*sqrt(2)*a_c):
      10: a~_1 - i a~_0          (bolt m =  n_tau + 1,  u-EVEN, pole 1)
      11: a~_1 + i a~_0          (bolt m = |n_tau - 1|, u-EVEN, pole 1)
      12: a~_2                   (bolt m =  n_tau,      u-ODD,  pole sqrt(1 - u^2))
      13: a~_3                   (bolt m =  n_tau,      u-EVEN, pole sqrt(1 - u^2))
    """
    P = np.zeros((14, 14), dtype=np.complex128)
    P[0, 0] = 1; P[1, 0] = -1; P[6, 0] = -1j
    P[0, 1] = 1; P[1, 1] = -1; P[6, 1] = +1j
    P[0, 2] = 1; P[1, 2] =  1
    P[2, 3] = 1; P[3, 3] =  1
    P[2, 4] = 1; P[3, 4] = -1
    P[9, 5] = 1
    P[4, 6] = 1; P[7, 6] = -1j
    P[4, 7] = 1; P[7, 7] = +1j
    P[8, 8] = 1; P[5, 8] = -1j
    P[8, 9] = 1; P[5, 9] = +1j
    P[11, 10] = 1; P[10, 10] = -1j
    P[11, 11] = 1; P[10, 11] = +1j
    P[12, 12] = 1
    P[13, 13] = 1
    return P


def self_audit_14comp_kn_ads4():
    print("================================================================================")
    print(" ZERO-FD 14-COMPONENT COUPLED KERR-NEWMAN-AdS4 SELF-AUDIT")
    print("================================================================================")
    cases = [
        ("Schwarzschild (a=0, q=0)",              1.0, 0.00, 0.00, None, 0, 0),
        ("RN-AdS4 (rp=0.5, a=0, q=0.6, L=1)",     0.5, 0.00, 0.60, 1.0,  2, 0),
        ("Kerr-Newman-AdS4 (generic m=1)",        0.5, 0.35, 0.42, 1.0,  2, 1),
        ("Kerr-Newman-AdS4 (generic m=0)",        0.5, 0.35, 0.42, 1.0,  2, 0),
        ("1/4-BPS KN-AdS4 (rp=0.5,a=0.25,q=0.62)",0.5, 0.25, 0.62, 1.0,  2, 0),
    ]

    for label, rp, a, q, L, nt, mp in cases:
        g = KerrNewmanAdS4Geometry(rp, a, q, L_ads=L)
        r0, u0 = rp * 1.47, 0.38
        (_, einv, _, om, _, _, _, _, R, F, nabla_F, T_em) = g.full_geom_at_point(r0, u0)

        # 1. Background field equations
        Ric = np.einsum("abad->bd", R)
        ein_err = float(np.max(np.abs(Ric - g.Lambda * np.eye(4) - T_em)))
        max_err = float(np.max(np.abs(np.einsum("aab->b", nabla_F))))
        bianchi_err = float(np.max(np.abs(
            nabla_F + np.transpose(nabla_F, (1, 2, 0)) + np.transpose(nabla_F, (2, 0, 1))
        )))

        C_rr, C_uu, C_r, C_u, C_0, _, _, _ = g.coupled_14x14_coeffs(r0, u0, n_tau=nt, m_phi=mp)

        # Helper: apply O_14 at (r0, u0) to any smooth 14-vector function Psi(r, u) via 4th-order FD
        def apply_O14(psi_fn, h=3e-3):
            P0 = psi_fn(r0, u0)
            Pr  = (-psi_fn(r0+2*h, u0) + 8*psi_fn(r0+h, u0) - 8*psi_fn(r0-h, u0) + psi_fn(r0-2*h, u0)) / (12*h)
            Pu  = (-psi_fn(r0, u0+2*h) + 8*psi_fn(r0, u0+h) - 8*psi_fn(r0, u0-h) + psi_fn(r0, u0-2*h)) / (12*h)
            Prr = (-psi_fn(r0+2*h, u0) + 16*psi_fn(r0+h, u0) - 30*P0 + 16*psi_fn(r0-h, u0) - psi_fn(r0-2*h, u0)) / (12*h*h)
            Puu = (-psi_fn(r0, u0+2*h) + 16*psi_fn(r0, u0+h) - 30*P0 + 16*psi_fn(r0, u0-h) - psi_fn(r0, u0-2*h)) / (12*h*h)
            return C_rr @ Prr + C_uu @ Puu + C_r @ Pr + C_u @ Pu + C_0 @ P0

        # Helper: covariant derivatives at arbitrary (rv, uv)
        def grad_scalar(chi_fn, rv, uv, h=1e-5):
            _, ei, _, _, _, _, _, _, _, _, _, _ = g.full_geom_at_point(rv, uv)
            c0 = chi_fn(rv, uv)
            cr = (-chi_fn(rv+2*h, uv) + 8*chi_fn(rv+h, uv) - 8*chi_fn(rv-h, uv) + chi_fn(rv-2*h, uv)) / (12*h)
            cu = (-chi_fn(rv, uv+2*h) + 8*chi_fn(rv, uv+h) - 8*chi_fn(rv, uv-h) + chi_fn(rv, uv-2*h)) / (12*h)
            s0p = ei[0, 0] * (1j * nt * g.kappa) + ei[3, 0] * (1j * mp)
            s3p = ei[0, 3] * (1j * nt * g.kappa) + ei[3, 3] * (1j * mp)
            return np.array([s0p * c0, ei[1, 1] * cr, ei[2, 2] * cu, s3p * c0], dtype=np.complex128)

        def cov_grad_vec(v_fn, rv, uv, h=2e-4):
            _, ei, _, omp, _, _, _, _, _, _, _, _ = g.full_geom_at_point(rv, uv)
            v0 = v_fn(rv, uv)
            vr = (-v_fn(rv+2*h, uv) + 8*v_fn(rv+h, uv) - 8*v_fn(rv-h, uv) + v_fn(rv-2*h, uv)) / (12*h)
            vu = (-v_fn(rv, uv+2*h) + 8*v_fn(rv, uv+h) - 8*v_fn(rv, uv-h) + v_fn(rv, uv-2*h)) / (12*h)
            s0p = ei[0, 0] * (1j * nt * g.kappa) + ei[3, 0] * (1j * mp)
            s3p = ei[0, 3] * (1j * nt * g.kappa) + ei[3, 3] * (1j * mp)
            ev = np.array([s0p * v0, ei[1, 1] * vr, ei[2, 2] * vu, s3p * v0], dtype=np.complex128)
            return ev + np.einsum("abd,d->ab", omp, v0)

        # 2. Pure U(1) Maxwell Gauge Intertwining: Psi = (0, nabla chi)
        def chi_fn(rv, uv):
            return np.exp(0.45 * (rv - r0) - 0.35 * (uv - u0)) * (1.0 + 0.3j) + 0.4 * np.sin(0.8 * rv + 0.7 * uv)

        def psi_u1(rv, uv):
            out = np.zeros(14, dtype=np.complex128)
            out[10:] = grad_scalar(chi_fn, rv, uv)
            return out

        def neg_lap_chi(rv, uv):
            dv = cov_grad_vec(lambda r1, u1: grad_scalar(chi_fn, r1, u1, h=5e-4), rv, uv, h=2e-3)
            return -np.trace(dv)

        LHS_u1 = apply_O14(psi_u1, h=4e-3)
        RHS_u1 = np.zeros(14, dtype=np.complex128)
        RHS_u1[10:] = grad_scalar(neg_lap_chi, r0, u0, h=4e-3)
        u1_grav_err = float(np.linalg.norm(LHS_u1[:10]) / max(1.0, np.linalg.norm(RHS_u1[10:])))
        u1_phot_err = float(np.linalg.norm(LHS_u1[10:] - RHS_u1[10:]) / max(1.0, np.linalg.norm(RHS_u1[10:])))

        # 3. Full Diffeomorphism Intertwining: Psi = (L_xi g, 2*sqrt(2) * xi^c F_{c .})
        def xi_fn(rv, uv):
            return np.array([
                np.exp(0.35 * (rv - r0) - 0.25 * (uv - u0)) * (1.0 + 0.2j),
                np.sin(0.65 * rv + 0.45 * uv),
                np.cos(0.55 * rv - 0.75 * uv),
                np.exp(-0.20 * (rv - r0) + 0.50 * (uv - u0)) * (0.6 - 0.3j),
            ], dtype=np.complex128)

        def atilde_diff(rv, uv):
            _, _, _, _, _, _, _, _, _, Fp, _, _ = g.full_geom_at_point(rv, uv)
            return (2.0 * SQRT2) * (xi_fn(rv, uv) @ Fp)

        def psi_diff(rv, uv):
            dv = cov_grad_vec(xi_fn, rv, uv, h=2e-4)
            H4 = dv + dv.T
            out = np.zeros(14, dtype=np.complex128)
            for idx, (aa, bb) in enumerate(SYM_PAIRS):
                out[idx] = H4[aa, bb]
            out[10:] = atilde_diff(rv, uv)
            return out

        def V_ghost(rv, uv, h=2e-3):
            _, ei, _, omp, _, _, _, _, Rp, _, _, _ = g.full_geom_at_point(rv, uv)
            Ricp = np.einsum("abad->bd", Rp)
            dxi0 = cov_grad_vec(xi_fn, rv, uv, h=5e-4)
            dxi_r = (-cov_grad_vec(xi_fn, rv+2*h, uv, h=5e-4) + 8*cov_grad_vec(xi_fn, rv+h, uv, h=5e-4)
                     - 8*cov_grad_vec(xi_fn, rv-h, uv, h=5e-4) + cov_grad_vec(xi_fn, rv-2*h, uv, h=5e-4)) / (12*h)
            dxi_u = (-cov_grad_vec(xi_fn, rv, uv+2*h, h=5e-4) + 8*cov_grad_vec(xi_fn, rv, uv+h, h=5e-4)
                     - 8*cov_grad_vec(xi_fn, rv, uv-h, h=5e-4) + cov_grad_vec(xi_fn, rv, uv-2*h, h=5e-4)) / (12*h)
            s0p = ei[0, 0] * (1j * nt * g.kappa) + ei[3, 0] * (1j * mp)
            s3p = ei[0, 3] * (1j * nt * g.kappa) + ei[3, 3] * (1j * mp)
            lap = (s0p * dxi0[0] + ei[1, 1] * dxi_r[1] + ei[2, 2] * dxi_u[2] + s3p * dxi0[3]
                   + np.einsum("cce,eb->b", omp, dxi0)
                   + np.einsum("cbe,ce->b", omp, dxi0))
            return -lap - Ricp @ xi_fn(rv, uv)

        def neg_div_atilde(rv, uv):
            return -np.trace(cov_grad_vec(atilde_diff, rv, uv, h=1e-3))

        LHS_diff = apply_O14(psi_diff, h=3e-3)
        dV = cov_grad_vec(V_ghost, r0, u0, h=3e-3)
        RHS4 = dV + dV.T
        RHS_diff = np.zeros(14, dtype=np.complex128)
        for idx, (aa, bb) in enumerate(SYM_PAIRS):
            RHS_diff[idx] = RHS4[aa, bb]
        RHS_diff[10:] = grad_scalar(neg_div_atilde, r0, u0, h=2e-3)

        diff_grav_err = float(np.linalg.norm(LHS_diff[:10] - RHS_diff[:10]) / max(1.0, np.linalg.norm(RHS_diff[:10])))
        diff_phot_err = float(np.linalg.norm(LHS_diff[10:] - RHS_diff[10:]) / max(1.0, np.linalg.norm(RHS_diff[10:])))

        print(f"  [{label:38s}] EM={ein_err:.1e} Max={max_err:.1e} Bia={bianchi_err:.1e} | "
              f"U1(h/a)={u1_grav_err:.1e}/{u1_phot_err:.1e} | Diff(h/a)={diff_grav_err:.1e}/{diff_phot_err:.1e}")
        assert ein_err < 1e-12 and max_err < 1e-12 and bianchi_err < 1e-12
        assert u1_grav_err < 2e-5 and u1_phot_err < 2e-5
        assert diff_grav_err < 2e-5 and diff_phot_err < 2e-5

    # 4. Verify exact 14x14 real spin-weighted basis P_mix_14 for m_phi = 0
    #    AND verify exact horizon bolt indicial exponents (m_10, m_11) at r = r_+ + 1e-6!
    print("\n--- Testing 14x14 Spin-Weighted Real PT-Symmetric Basis (m_phi = 0) ---")
    g_test = KerrNewmanAdS4Geometry(0.5, 0.35, 0.42, L_ads=1.0)
    P = build_P_mix_14()
    Pinv = np.linalg.inv(P)
    C_rr, C_uu, C_r, C_u, C_0, _, _, _ = g_test.coupled_14x14_coeffs(0.73, 0.38, n_tau=2, m_phi=0)
    im_max = max(float(np.max(np.abs((Pinv @ M @ P).imag))) for M in (C_rr, C_uu, C_r, C_u, C_0))
    print(f"  P_mix_14 max|Im(O_14)| at generic (r,u) = {im_max:.2e}")
    assert im_max < 1e-13, f"O_14 not strictly real in P_mix_14: max|Im| = {im_max}"

    # Verify exact horizon bolt indicial exponents m_c^2 for ALL 14 components at r = r_+ + eps!
    # Near r = r_+ + eps, proper distance rho^2 ~ 4*Sigma_+ * eps / Delta_r'(r_+), so
    # O_14 ~ -(d_rho^2 + (1/rho) d_rho - m_c^2 / rho^2) => C_0[c,c] / (C_rr[c,c] / (4*eps^2)) -> -m_c^2!
    # More cleanly: for rho = c0 * sqrt(eps), d_rho^2 + (1/rho) d_rho = (4*eps/c0^2)*(eps d_r^2 + d_r),
    # so -C_0[c,c] / (-C_rr[c,c] / (4*eps^2)) = +m_c^2! (Check: C_rr = -e1r^2, C_0 ~ +(m_c^2 / rho^2) = m_c^2 * e1r^2 / (4*eps^2))
    eps = 1e-6
    for nt_chk in [1, 2]:
        C_rr_h, _, _, _, C_0_h, _, _, _ = g_test.coupled_14x14_coeffs(g_test.rp + eps, 0.38, n_tau=nt_chk, m_phi=0)
        K_rr_h = (Pinv @ C_rr_h @ P).real
        K_0_h  = (Pinv @ C_0_h  @ P).real
        m_est = [math.sqrt(max(0.0, K_0_h[c, c] / (-K_rr_h[c, c] / (4.0 * eps * eps)))) for c in range(14)]
        expected = [abs(nt_chk - 2), nt_chk + 2, nt_chk, nt_chk, nt_chk, nt_chk,
                    nt_chk + 1, abs(nt_chk - 1), nt_chk + 1, abs(nt_chk - 1),
                    nt_chk + 1, abs(nt_chk - 1), nt_chk, nt_chk]
        err_m = max(abs(m_est[c] - expected[c]) for c in range(14))
        print(f"  Horizon bolt m_c (n_tau={nt_chk}): est={[round(x,3) for x in m_est]} | max_err={err_m:.2e}")
        assert err_m < 1e-2, f"Bolt indicial exponent mismatch for n_tau={nt_chk}: {m_est} vs {expected}"
    print("ALL 14-COMPONENT COUPLED EINSTEIN-MAXWELL-LAMBDA IDENTITIES VERIFIED (PASS)!")


if __name__ == "__main__":
    self_audit_14comp_kn_ads4()
