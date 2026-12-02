#!/usr/bin/env python3
"""Parity-folded Chebyshev-Lobatto (radial) and Chebyshev-Gauss (polar) spectral collocation grids."""
import numpy as np


def cheb_folded_radial(Ny):
    """Folded radial Chebyshev-Lobatto grid on y in (0, 1) with exact parity at y=0 and Dirichlet at y=1."""
    M_full = 2 * Ny + 1
    k = np.arange(M_full + 1)
    x = np.cos(np.pi * k / M_full)
    c = np.ones(M_full + 1)
    c[0] = c[-1] = 2.0
    c *= (-1.0) ** k
    X = np.tile(x, (M_full + 1, 1)).T
    dX = X - X.T
    D1 = np.outer(c, 1.0 / c) / (dX + np.eye(M_full + 1))
    D1 -= np.diag(np.sum(D1, axis=1))
    D2 = D1 @ D1

    pos = np.arange(Ny, 0, -1)
    neg = M_full - pos
    y = x[pos]
    assert np.max(np.abs(x[neg] + y)) < 1e-14

    D1_ev = D1[np.ix_(pos, pos)] + D1[np.ix_(pos, neg)]
    D2_ev = D2[np.ix_(pos, pos)] + D2[np.ix_(pos, neg)]
    D1_od = D1[np.ix_(pos, pos)] - D1[np.ix_(pos, neg)]
    D2_od = D2[np.ix_(pos, pos)] - D2[np.ix_(pos, neg)]
    return y, D1_ev, D2_ev, D1_od, D2_od


def cheb_folded_polar(Nu):
    """Folded polar Chebyshev-Gauss grid on u = cos(theta) in (0, 1) avoiding u = +-1 and u = 0."""
    M = 2 * Nu
    k = np.arange(M)
    u_full = np.cos(np.pi * (2 * k + 1) / (2 * M))
    w = ((-1.0) ** k) * np.sin(np.pi * (2 * k + 1) / (2 * M))
    U = np.tile(u_full, (M, 1)).T
    dU = U - U.T
    D1 = (w[None, :] / w[:, None]) / (dU + np.eye(M))
    np.fill_diagonal(D1, 0.0)
    D1 -= np.diag(np.sum(D1, axis=1))
    D2 = D1 @ D1

    pos = np.arange(Nu - 1, -1, -1)
    neg = M - 1 - pos
    u = u_full[pos]
    assert np.max(np.abs(u_full[neg] + u)) < 1e-14

    D1_ev = D1[np.ix_(pos, pos)] + D1[np.ix_(pos, neg)]
    D2_ev = D2[np.ix_(pos, pos)] + D2[np.ix_(pos, neg)]
    D1_od = D1[np.ix_(pos, pos)] - D1[np.ix_(pos, neg)]
    D2_od = D2[np.ix_(pos, pos)] - D2[np.ix_(pos, neg)]
    return u, D1_ev, D2_ev, D1_od, D2_od
