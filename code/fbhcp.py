"""Backward heat conduction with interactive fuzzy data: core routines.

Model:  u_t = kappa u_xx on R,  data y ~ u(.,T),  target u(.,t), 0 <= t < T.
Regularised reconstruction: Fourier multiplier q(xi/lam) exp(kappa (T-t) xi^2).
theta = 0 gives the hard spectral cut-off; theta > 0 gives a
raised-cosine taper whose kernel is integrable.
All quantities are real; the Fourier convention is fhat(xi) = int f e^{-i xi x} dx.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import linprog

_GL = {}
_SM = {}


def _gl(n):
    if n not in _GL:
        _GL[n] = leggauss(n)
    return _GL[n]


def taper(s, theta):
    a = np.abs(np.asarray(s, float))
    if theta <= 0:
        return (a <= 1).astype(float)
    q = np.zeros_like(a)
    q[a <= 1 - theta] = 1.0
    m = (a > 1 - theta) & (a < 1)
    q[m] = 0.5 * (1 + np.cos(np.pi * (a[m] - (1 - theta)) / theta))
    return q


def nodes(lam, theta, zmax):
    """Composite Gauss-Legendre nodes on [0, lam], fine enough for cos(xi z), |z| <= zmax."""
    n = int(lam * zmax / 2) + 64
    pieces = [(0.0, lam)] if theta <= 0 else [(0.0, (1 - theta) * lam), ((1 - theta) * lam, lam)]
    xi, w = [], []
    for a, b in pieces:
        m = max(32, int(np.ceil(n * (b - a) / lam)) + 16)
        t, c = _gl(m)
        xi.append(0.5 * (b - a) * t + 0.5 * (b + a))
        w.append(0.5 * (b - a) * c)
    return np.concatenate(xi), np.concatenate(w)


def kernel(z, lam, theta, gamma):
    """R(z) = (1/pi) int_0^lam q(xi/lam) exp(gamma xi^2) cos(xi z) dxi."""
    z = np.asarray(z, float)
    xi, w = nodes(lam, theta, float(np.max(np.abs(z))) if z.size else 1.0)
    a = w * taper(xi / lam, theta) * np.exp(gamma * xi ** 2) / np.pi
    out = np.empty(z.size)
    zf = z.ravel()
    step = max(1, int(4e6 // xi.size))
    for i in range(0, zf.size, step):
        out[i:i + step] = np.cos(np.outer(zf[i:i + step], xi)) @ a
    return out.reshape(z.shape)


def kernel_l1(lam, theta, gamma, zfac=1600.0, per=80):
    """L1(R) norm of the kernel with multiplier q(xi/lam) exp(gamma xi^2), theta > 0."""
    Z = max(zfac / lam, 12.0 * np.sqrt(2.0 * max(-gamma, 0.0)))
    n = int(Z * lam / (2 * np.pi) * per)
    z = np.linspace(0, Z, n + 1)
    k = np.abs(kernel(z, lam, theta, gamma))
    return 2 * np.trapezoid(k, z)


def trap_weights(x):
    w = np.empty_like(x)
    w[1:-1] = 0.5 * (x[2:] - x[:-2])
    w[0] = 0.5 * (x[1] - x[0])
    w[-1] = 0.5 * (x[-1] - x[-2])
    return w


def recon_matrix(xe, x, lam, theta, gamma):
    """M with (M y)_i ~ (R * y)(xe_i), y sampled on the grid x."""
    return kernel(xe[:, None] - x[None, :], lam, theta, gamma) * trap_weights(x)[None, :]


def smoother(x, ell):
    """Row-stochastic Gaussian moving average with interaction length ell on the grid x."""
    key = (x.size, float(x[0]), float(x[-1]), float(ell))
    if key in _SM:
        return _SM[key]
    if ell == 0:
        return np.eye(x.size)
    G = np.exp(-0.5 * ((x[:, None] - x[None, :]) / ell) ** 2)
    _SM[key] = G / G.sum(axis=1, keepdims=True)
    return _SM[key]


def influence(M, s, x, ell):
    """B such that the error contribution to the reconstruction is B @ eta, |eta|_inf <= w."""
    if np.isinf(ell):
        return (M @ s)[:, None]
    if ell == 0:
        return M * s[None, :]
    return (M * s[None, :]) @ smoother(x, ell)


def halfwidth(B):
    return np.abs(B).sum(axis=1)


def bias_factor(lam, theta, kappa, t, weight, n=4000):
    """Upper bound for sup over xi of (1 - q(xi/lam)) exp(-kappa t xi^2) / weight(xi).

    The weight is nondecreasing, so d(xi) = exp(-kappa t xi^2) / weight(xi) is nonincreasing and the
    supremum is attained in [(1 - theta) lam, lam].  The maximum over n + 1 nodes is corrected by the
    largest possible increase between two nodes, (pi / (2 n)) d((1 - theta) lam), since |q'| <= pi / (2 theta).
    """
    def dec(xi):
        return np.exp(-kappa * t * xi ** 2) / weight(xi)
    if theta <= 0:
        return float(dec(lam))
    lo = (1 - theta) * lam
    xi = np.linspace(lo, lam, n + 1)
    return float(np.max((1 - taper(xi / lam, theta)) * dec(xi)) + np.pi / (2 * n) * dec(lo))


def tv_m2(lam, theta, gamma, n=4000):
    """Total variation over the real line of m'', m(xi) = q(xi/lam) exp(gamma xi^2), 0 < theta < 1.

    It gives the decay bound |R(z)| <= tv_m2 / (2 pi |z|^3) for the kernel with multiplier m.
    """
    a = (1 - theta) * lam

    def m2(xi, inside):
        g = np.exp(gamma * xi ** 2)
        if inside:      # q = 1
            return (2 * gamma + 4 * gamma ** 2 * xi ** 2) * g
        ph = np.pi * (xi / lam - 1 + theta) / theta
        q = 0.5 * (1 + np.cos(ph))
        q1 = -0.5 * np.pi / (theta * lam) * np.sin(ph)
        q2 = -0.5 * (np.pi / (theta * lam)) ** 2 * np.cos(ph)
        return (q2 + 4 * gamma * xi * q1 + (2 * gamma + 4 * gamma ** 2 * xi ** 2) * q) * g

    x1, x2 = np.linspace(0.0, a, n), np.linspace(a, lam, n)
    v1, v2 = m2(x1, True), m2(x2, False)
    half = np.abs(np.diff(v1)).sum() + abs(v2[0] - v1[-1]) + np.abs(np.diff(v2)).sum() + abs(v2[-1])
    return float(2.002 * half)   # both half lines; 0.1 percent allowance for the sampling of the variation


def window_terms(lam, theta, kappa, tau, T, xe, L, dz, weight):
    """Factors of the two extra terms in the bound for a record sampled with step dz on [-L, L].

    alias: bound for the aliasing part of the bias factor of the sampled convolution;
    tail[i]: bound for dz * sum over |z_k| >= L of |R(xe[i] - z_k)|.
    """
    far = 2 * np.pi / dz - lam
    alias = float(np.exp(kappa * tau * lam ** 2 - kappa * T * far ** 2) / weight(far)) if far > lam else np.inf
    d1, d2 = L - xe - dz, L + xe - dz
    tail = tv_m2(lam, theta, kappa * tau) / (4 * np.pi) * (d1 ** -2.0 + d2 ** -2.0)
    return alias, tail


def poly_weight(p):
    return lambda xi: (1 + xi ** 2) ** (p / 2)


def gauss_weight(beta):
    return lambda xi: np.exp(beta * xi ** 2)


def peak_bounds(c, B):
    """Exact range of max_i (c - B eta)_i over |eta|_inf <= 1, and the pointwise shortcut."""
    n, k = B.shape
    rad = np.abs(B).sum(axis=1)
    hi = float(np.max(c + rad))
    shortcut = float(np.max(c - rad))
    A = np.c_[-B, -np.ones(n)]
    res = linprog(np.r_[np.zeros(k), 1.0], A_ub=A, b_ub=-c,
                  bounds=[(-1, 1)] * k + [(None, None)], method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    wts = -res.ineqlin.marginals
    dual = float(wts @ c - np.abs(wts @ B).sum())
    return dict(lo=float(res.x[-1]), hi=hi, shortcut=shortcut, dual=dual,
                support=int(np.count_nonzero(wts > 1e-7)))
