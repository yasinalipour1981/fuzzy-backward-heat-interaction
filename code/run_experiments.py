"""All numerical experiments. Each experiment is checkpointed in results/<name>.json
(arrays in results/<name>.npz); finished experiments are skipped on restart.
Usage:  python run_experiments.py [--force] [name ...]
"""
import json
import os
import sys
import time

import numpy as np

import fbhcp as fb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
KAPPA, THETA = 0.25, 0.5
THETA_REC = 0.25  # filter shape used for the reconstructions from noisy data
# a priori classes for f = v exp(-x^2): (1/2pi) int (1+xi^2)^(p/2) |fhat| = 3|v| (p = 2), 17|v| (p = 4);
# the constant E is taken twice as large as this value
PREC, EFAC = 4, 2 * 17.0
G_OUT = 1e-20     # bound for the final temperature outside the window in Example 1 (exact: below 7e-22)
LAMS = np.round(np.arange(0.4, 14.01, 0.1), 2)
GMAX = 20.0  # parameters with kappa (T-t) lam^2 > GMAX are skipped (round-off control)
REG = {}


def experiment(fn):
    def run(force=False):
        name = fn.__name__
        path = os.path.join(RES, name + ".json")
        if os.path.exists(path) and not force:
            print("skip  ", name, flush=True)
            return
        t0 = time.time()
        out, arrays = fn()
        out["seconds"] = round(time.time() - t0, 3)
        if arrays:
            np.savez_compressed(os.path.join(RES, name + ".npz"), **arrays)
        with open(path + ".tmp", "w") as h:
            json.dump(out, h, indent=1)
        os.replace(path + ".tmp", path)
        with open(os.path.join(RES, "STATUS.txt"), "a") as h:
            h.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} done {name} {out['seconds']} s\n")
        print("done  ", name, out["seconds"], "s", flush=True)
    REG[fn.__name__] = run
    return run


# ---------------------------------------------------------------- helpers
def matrix(xe, x, lam, theta, gamma):
    """Reconstruction matrix; kernel evaluated once per distinct lag (uniform aligned grids)."""
    dx = x[1] - x[0]
    lag = np.abs(xe[:, None] - x[None, :]) / dx
    idx = np.rint(lag).astype(int)
    if np.max(np.abs(lag - idx)) < 1e-8:
        k = fb.kernel(np.arange(idx.max() + 1) * dx, lam, theta, gamma)
        return k[idx] * fb.trap_weights(x)[None, :]
    return fb.recon_matrix(xe, x, lam, theta, gamma)


def enclosure(Y, xe, x, t, T, noise_half, E, weight, lams=LAMS, theta=THETA_REC, rho_fn=None, levels=(0.0,), shift=0.0, g_out=None):
    """Intersection enclosure over lams for the rows of Y (already centred data).
    noise_half: half-width of a non-interactive component with unit profile (all levels).
    rho_fn(M): unit half-width of a further component, scaled by each entry of levels.
    Returns lo, hi with shape (len(levels), rows, points) and the width-minimising lam at levels[0]."""
    levels = np.asarray(levels, float)
    lo = np.full((levels.size, Y.shape[0], xe.size), -np.inf)
    hi = np.full((levels.size, Y.shape[0], xe.size), np.inf)
    best = (np.inf, None)
    for lam in lams:
        if KAPPA * (T - t) * lam ** 2 > GMAX:
            break
        M = matrix(xe, x, lam, theta, KAPPA * (T - t))
        h = noise_half * np.abs(M).sum(axis=1) + E * fb.bias_factor(lam, theta, KAPPA, t, weight)
        if g_out is not None:   # sampled record on a finite window: aliasing and truncation terms
            alias, tail = fb.window_terms(lam, theta, KAPPA, T - t, T, xe, x[-1], x[1] - x[0], weight)
            h = h + E * alias + g_out * tail
        h = h[None, :] + (levels[:, None] * rho_fn(M)[None, :] if rho_fn is not None else 0.0)
        c = Y @ M.T + shift
        lo = np.maximum(lo, c[None] - h[:, None, :])
        hi = np.minimum(hi, c[None] + h[:, None, :])
        if h[0].max() < best[0]:
            best = (h[0].max(), lam)
    if levels.size == 1 and rho_fn is None:
        return lo[0], hi[0], best[1]
    return lo, hi, best[1]


def gauss_exact(x, t, v=5.0):
    return v / np.sqrt(1 + t) * np.exp(-x ** 2 / (1 + t))


# ---------------------------------------------------------------- Gaussian test profile
def _gauss(T, eps, lam_ref, L, nrep=200):
    rng = np.random.default_rng(20261218)
    x = np.round(np.arange(-L, L + 1e-9, 0.05), 10)
    xe = np.round(np.arange(-4, 4 + 1e-9, 0.05), 10)
    ts = [0.0, 0.25, 0.5, 0.75] if T == 1.0 else [0.0, 9.0, 9.5]
    g = gauss_exact(x, T)
    Y = g[None, :] + eps * rng.random((nrep, x.size))
    out = {"T": T, "eps": eps, "lam_ref": lam_ref, "t": ts, "rows": []}
    E = EFAC * 5.0
    for t in ts:
        ex = gauss_exact(xe, t)
        sc = ex.max()
        gam = KAPPA * (T - t)
        Mref = matrix(xe, x, lam_ref, 0.0, gam)
        err_ref = np.abs((Y - eps / 2) @ Mref.T - ex).max(axis=1) / sc
        errs = []
        for lam in LAMS[:57]:
            errs.append(np.abs((Y - eps / 2) @ matrix(xe, x, lam, 0.0, gam).T - ex).max(axis=1) / sc)
        errs = np.array(errs)
        j = int(np.argmin(errs.mean(axis=1)))
        row = dict(t=t, ref_mean=err_ref.mean(), ref_max=err_ref.max(),
                   oracle_lam=float(LAMS[j]), oracle_mean=errs[j].mean(), oracle_max=errs[j].max())
        for tag, wt, EE in [("poly", fb.poly_weight(PREC), E), ("p2", fb.poly_weight(2), 30.0),
                            ("big", fb.poly_weight(PREC), 5 * E)]:
            lo, hi, lam_w = enclosure(Y - eps / 2, xe, x, t, T, eps / 2, EE, wt, g_out=G_OUT)
            mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
            e = np.abs(mid - ex).max(axis=1) / sc
            cover = np.mean(np.all((lo <= ex + 1e-12) & (ex <= hi + 1e-12), axis=1))
            row.update({tag + "_mean": e.mean(), tag + "_max": e.max(), tag + "_cover": float(cover),
                        tag + "_half0": float(half[:, xe.size // 2].mean() / sc),
                        tag + "_halfsup": float(half.max(axis=1).mean() / sc), tag + "_lam": float(lam_w),
                        tag + "_empty": float(np.mean(np.any(hi < lo, axis=1)))})
        out["rows"].append({k: (float(v) if not isinstance(v, (int, float)) else v) for k, v in row.items()})
    return out, None


@experiment
def gauss_T1_eps6e2():
    return _gauss(1.0, 6e-2, 0.9124, 10.0)


@experiment
def gauss_T1_eps6e4():
    return _gauss(1.0, 6e-4, 0.9124, 10.0)


@experiment
def gauss_T10_eps6e2():
    return _gauss(10.0, 6e-2, 0.9583, 25.0)


@experiment
def gauss_fig():
    """One noise realisation: curves and surfaces for the Gaussian profile."""
    rng = np.random.default_rng(7)
    T, eps = 1.0, 6e-2
    x = np.round(np.arange(-10, 10 + 1e-9, 0.05), 10)
    xe = np.round(np.arange(-4, 4 + 1e-9, 0.1), 10)
    mus = [0.0, 0.25, 0.5, 0.75, 1.0]
    noise = eps * rng.random((2 * len(mus), x.size))
    A = {"xe": xe, "mus": np.array(mus)}
    t_list = [0.0, 0.5]
    for it, t in enumerate(t_list):
        gam = KAPPA * (T - t)
        Mref = {lam: matrix(xe, x, lam, 0.0, gam) for lam in (0.9124, 0.5697, 1.17136)}
        up, dn, ours_up, ours_dn, lo_b, hi_b = [], [], [], [], [], []
        for i, mu in enumerate(mus):
            v = 5 * (1 - mu)
            yu = gauss_exact(x, T, v) + noise[2 * i]
            yd = gauss_exact(x, T, -v) + noise[2 * i + 1]
            up.append([Mref[l] @ (yu - eps / 2) for l in Mref])
            dn.append([Mref[l] @ (yd - eps / 2) for l in Mref])
            lo, hi, _ = enclosure(np.vstack([yu, yd]) - eps / 2, xe, x, t, T, eps / 2,
                                  EFAC * v, fb.poly_weight(PREC), g_out=G_OUT)
            ours_up.append(0.5 * (lo[0] + hi[0]))
            ours_dn.append(0.5 * (lo[1] + hi[1]))
            lo_b.append(lo)
            hi_b.append(hi)
        A[f"ref_up_{it}"], A[f"ref_dn_{it}"] = np.array(up), np.array(dn)
        A[f"our_up_{it}"], A[f"our_dn_{it}"] = np.array(ours_up), np.array(ours_dn)
        A[f"lo_{it}"], A[f"hi_{it}"] = np.array(lo_b), np.array(hi_b)
    # time traces at x = 1 and surfaces for the upper end point of the support (mu = 0)
    tt = np.linspace(0, 1, 41)
    xs = np.round(np.arange(-3, 3 + 1e-9, 0.1), 10)
    Y2 = np.vstack([gauss_exact(x, T, 5.0) + noise[0], gauss_exact(x, T, -5.0) + noise[1]])
    i_s = np.searchsorted(xe, xs[0] - 1e-9)
    S_ref, S_our, S_lo, S_hi = [], [], [], []
    for t in tt:
        S_ref.append((Y2 - eps / 2) @ matrix(xe, x, 0.9124, 0.0, KAPPA * (T - t)).T)
        lo, hi, _ = enclosure(Y2 - eps / 2, xe, x, t, T, eps / 2, EFAC * 5.0, fb.poly_weight(PREC), g_out=G_OUT)
        S_our.append(0.5 * (lo + hi))
        S_lo.append(lo)
        S_hi.append(hi)
    A.update(tt=tt, S_ref=np.array(S_ref), S_our=np.array(S_our), S_lo=np.array(S_lo), S_hi=np.array(S_hi))
    return {"t_list": t_list, "lams_ref": [0.9124, 0.5697, 1.17136]}, A


# ---------------------------------------------------------------- long final times
def _surf(T, L, lam_ref, tt, xe, seed):
    """Upper and lower end point of the support for one noisy record each, on a range of times."""
    rng = np.random.default_rng(seed)
    eps = 6e-2
    x = np.round(np.arange(-L, L + 1e-9, 0.05), 10)
    g_out = 2 * float(gauss_exact(np.array([L]), T)[0])      # twice the largest value outside the window
    Y2 = np.vstack([gauss_exact(x, T, 5.0), gauss_exact(x, T, -5.0)]) + eps * rng.random((2, x.size))
    S_ref, S_our, S_lo, S_hi, e_ref, e_our, hw = [], [], [], [], [], [], []
    for t in tt:
        ex = gauss_exact(xe, t)
        Mref = matrix(xe, x, lam_ref, 0.0, KAPPA * (T - t))
        S_ref.append((Y2 - eps / 2) @ Mref.T)
        lo, hi, _ = enclosure(Y2 - eps / 2, xe, x, t, T, eps / 2, EFAC * 5.0, fb.poly_weight(PREC), g_out=g_out)
        S_our.append(0.5 * (lo + hi))
        S_lo.append(lo)
        S_hi.append(hi)
        e_ref.append(float(np.abs(S_ref[-1][0] - ex).max() / ex.max()))
        e_our.append(float(np.abs(S_our[-1][0] - ex).max() / ex.max()))
        hw.append(float((0.5 * (hi - lo))[0].max() / ex.max()))
    cover = bool(np.all([(lo[0] <= gauss_exact(xe, t) + 1e-12) & (gauss_exact(xe, t) <= hi[0] + 1e-12)
                         for t, lo, hi in zip(tt, S_lo, S_hi)]))
    out = dict(T=T, L=L, lam_ref=lam_ref, eps=eps, g_out=g_out, t=[float(t) for t in tt], err_ref=e_ref, err_our=e_our,
               rel_half=hw, cover=cover)
    A = dict(xe=xe, tt=np.asarray(tt), S_ref=np.array(S_ref), S_our=np.array(S_our), S_lo=np.array(S_lo), S_hi=np.array(S_hi))
    return out, A


@experiment
def surf_T10():
    return _surf(10.0, 25.0, 0.9583, np.linspace(2.0, 10.0, 33), np.round(np.arange(-3, 3 + 1e-9, 0.1), 10), 10)


@experiment
def surf_T100():
    return _surf(100.0, 60.0, 0.9583, np.linspace(92.0, 100.0, 33), np.round(np.arange(-20, 20 + 1e-9, 0.5), 10), 100)


@experiment
def T100_early():
    """T = 100, t = 10: an early time for the long final time."""
    rng = np.random.default_rng(1000)
    T, L, t, eps = 100.0, 60.0, 10.0, 6e-2
    x = np.round(np.arange(-L, L + 1e-9, 0.05), 10)
    xe = np.round(np.arange(-3, 3 + 1e-9, 0.1), 10)
    Y = gauss_exact(x, T)[None, :] + eps * rng.random((20, x.size))
    ex = gauss_exact(xe, t)
    ref = np.abs((Y - eps / 2) @ matrix(xe, x, 0.9583, 0.0, KAPPA * (T - t)).T - ex).max(axis=1) / ex.max()
    lo, hi, _ = enclosure(Y - eps / 2, xe, x, t, T, eps / 2, EFAC * 5.0, fb.poly_weight(PREC),
                          g_out=2 * float(gauss_exact(np.array([L]), T)[0]))
    return dict(err_ref_mean=float(ref.mean()), err_our_mean=float((np.abs(0.5 * (lo + hi) - ex).max(axis=1) / ex.max()).mean()),
                rel_half=float((0.5 * (hi - lo)).max(axis=1).mean() / ex.max()),
                amplification_exponent=float(KAPPA * (T - t) * 0.9583 ** 2)), None


# ---------------------------------------------------------------- cut-off dependent taper (Theorem on matching orders)
@experiment
def vartaper():
    from scipy.optimize import brentq
    E, p, T = 30.0, 2, 1.0
    w = fb.poly_weight(p)
    out = {"E": E, "p": p, "rows": []}
    for ell, t in ((0.0, 0.0), (0.0, 0.5), (0.3, 0.25)):
        gam = KAPPA * (T - t) - ell ** 2 / 2
        a0 = gam + KAPPA * t
        nu0 = KAPPA * t / a0
        const = float(np.sqrt(2 + np.pi * a0 / (2 * gam)) + 2 ** p * np.exp(2 * nu0))
        for d in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8):
            b = brentq(lambda b: a0 * b * b + np.log(w(b)) - np.log(E / d), 1e-9, 100.0)
            R = d * np.exp(gam * b * b)
            best, fixed = np.inf, np.inf
            for lam in np.arange(0.3, 3 * b, 0.05):
                th = min(0.5, 1 / (a0 * lam ** 2))
                # coarser quadrature (relative accuracy 5e-4) is enough for these ratios
                best = min(best, d * fb.kernel_l1(lam, th, gam, 400.0, 40) + E * fb.bias_factor(lam, th, KAPPA, t, w))
                fixed = min(fixed, d * fb.kernel_l1(lam, 0.5, gam, 400.0, 40) + E * fb.bias_factor(lam, 0.5, KAPPA, t, w))
            out["rows"].append(dict(ell=ell, t=t, delta=d, a0b2=float(a0 * b * b), R=float(R), ratio=float(best / R),
                                    ratio_fixed=float(fixed / R), bound=const))
    # growth of the factor for the fixed taper: Lambda * z^2 * exp(-z) with z = gamma * lambda^2
    out["growth"] = [dict(theta=th, z=z, scaled=float(fb.kernel_l1(np.sqrt(z / 0.25), th, 0.25, 400.0, 40) * z * z * np.exp(-z)))
                     for th in (0.5, 0.25) for z in (2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0)]
    return out, None


# ---------------------------------------------------------------- sinusoidal test profile
@experiment
def sine():
    rng = np.random.default_rng(52)
    T, eps, nrep = 1.0, 6e-2, 200
    dx = np.pi / 64
    n = 64 * 40      # window [-40 pi, 40 pi]: twenty periods on each side
    x = dx * np.arange(-n, n + 1)
    xe = dx * np.arange(-64, 65)
    g = np.exp(-KAPPA * T) * np.sin(x)
    Y = g[None, :] + eps * rng.random((nrep, x.size))
    out = {"T": T, "eps": eps, "rows": []}
    A = {"xe": xe}
    for t in [0.0, 0.5]:
        ex = np.exp(-KAPPA * t) * np.sin(xe)
        sc = np.exp(-KAPPA * t)
        gam = KAPPA * (T - t)
        Mref = matrix(xe, x, 0.9124, 0.0, gam)
        y_ref = (Y - eps / 2) @ Mref.T
        errs = np.array([np.abs((Y - eps / 2) @ matrix(xe, x, lam, 0.0, gam).T - ex).max(axis=1) / sc for lam in LAMS[:57]])
        j = int(np.argmin(errs.mean(axis=1)))
        lo, hi, lam_w = enclosure(Y - eps / 2, xe, x, t, T, eps / 2, 8.0, fb.poly_weight(PREC),
                                  g_out=2 * np.exp(-KAPPA * T))
        mid = 0.5 * (lo + hi)
        e = np.abs(mid - ex).max(axis=1) / sc
        # window truncation check with exact data and the taper at lam = 2
        trunc = np.abs(matrix(xe, x, 2.0, THETA_REC, gam) @ g - ex).max()
        trunc_hard = np.abs(matrix(xe, x, 2.0, 0.0, gam) @ g - ex).max()
        out["rows"].append(dict(
            t=t, ref_mean=float((np.abs(y_ref - ex).max(axis=1) / sc).mean()),
            oracle_lam=float(LAMS[j]), oracle_mean=float(errs[j].mean()), oracle_max=float(errs[j].max()),
            our_mean=float(e.mean()), our_max=float(e.max()),
            cover=float(np.mean(np.all((lo <= ex + 1e-12) & (ex <= hi + 1e-12), axis=1))),
            half=float((0.5 * (hi - lo)).max(axis=1).mean() / sc), lam=float(lam_w),
            trunc_taper=float(trunc), trunc_hard=float(trunc_hard)))
        A[f"ref_{t}"], A[f"mid_{t}"], A[f"lo_{t}"], A[f"hi_{t}"] = y_ref[0], mid[0], lo[0], hi[0]
        A[f"orc_{t}"] = (Y[0] - eps / 2) @ matrix(xe, x, float(LAMS[j]), 0.0, gam).T
    return out, A


# ---------------------------------------------------------------- amplification and threshold
@experiment
def amplification():
    lams = np.round(np.arange(0.5, 6.01, 0.25), 2)
    ells = [0.0, 0.3, 0.5, 0.65, float(np.sqrt(0.5)), 1.0]
    tau = 1.0
    cq = np.pi / (2 * THETA)
    out = {"lams": lams.tolist(), "ells": ells, "theta": THETA, "kappa_tau": KAPPA * tau, "curves": []}
    for ell in ells:
        gam = KAPPA * tau - ell ** 2 / 2
        val = [fb.kernel_l1(l, THETA, gam) for l in lams]
        lower = [np.exp(max(gam, 0) * ((1 - THETA) * l) ** 2) for l in lams]
        sig = [max(gam, 0) * l ** 2 for l in lams]
        upper = [min(np.sqrt(2 * cq + 4 * s), np.sqrt(2 + cq / s) if s > 0 else np.inf) * np.exp(s) for s in sig]
        out["curves"].append(dict(ell=ell, gamma=gam, value=val, lower=lower, upper=upper))
    out["Q_l1"] = fb.kernel_l1(1.0, THETA, 0.0)
    # hard cut-off on finite windows: half-width factor grows with the window
    hard = []
    for L in (10.0, 100.0, 1000.0):
        z = np.arange(0, L + 1e-9, 0.02)
        hard.append(dict(L=L, value=float(2 * np.trapezoid(np.abs(fb.kernel(z, 2.0, 0.0, 0.25)), z)),
                         taper=float(2 * np.trapezoid(np.abs(fb.kernel(z, 2.0, THETA, 0.25)), z))))
    out["hard_window"] = hard
    return out, None


# ---------------------------------------------------------------- same marginals, three interactions
@experiment
def interaction():
    """Same marginal membership functions, three interaction lengths; errors live on the whole line
    (unit profile), so the half-width factors are the L1 norms of Theorem 2."""
    T, d0 = 1.0, 6e-2
    x = np.round(np.arange(-10, 10 + 1e-9, 0.05), 10)
    xe = np.round(np.arange(-4, 4 + 1e-9, 0.1), 10)
    i0 = xe.size // 2
    g = gauss_exact(x, T)
    alphas = np.linspace(0, 1, 21)
    ells = [np.inf, 1.0, 0.5, 0.0]
    out = {"d0": d0, "ells": ["inf", 1.0, 0.5, 0.0], "alphas": alphas.tolist(), "cases": []}
    A = {"xe": xe, "alphas": alphas}
    for t in (0.0, 0.5):
        ex = gauss_exact(xe, t)
        tau = T - t
        for k, ell in enumerate(ells):
            def rho(M, ell=ell, tau=tau, cache={}):
                lam = rho.lam
                return np.full(xe.size, 1.0 if np.isinf(ell) else fb.kernel_l1(lam, THETA, KAPPA * tau - ell ** 2 / 2))
            lo = np.full((alphas.size, xe.size), -np.inf)
            hi = np.full((alphas.size, xe.size), np.inf)
            best = (np.inf, None)
            for lam in LAMS:
                if KAPPA * tau * lam ** 2 > GMAX:
                    break
                rho.lam = lam
                M = matrix(xe, x, lam, THETA, KAPPA * tau)
                h = (d0 * (1 - alphas))[:, None] * rho(M)[None, :] + 30.0 * fb.bias_factor(lam, THETA, KAPPA, t, fb.poly_weight(2))
                alias, tail = fb.window_terms(lam, THETA, KAPPA, tau, T, xe, x[-1], x[1] - x[0], fb.poly_weight(2))
                h = h + 30.0 * alias + G_OUT * tail[None, :]
                c = M @ g + 0.5 * d0
                lo = np.maximum(lo, c[None, :] - h)
                hi = np.minimum(hi, c[None, :] + h)
                if h[0].max() < best[0]:
                    best = (h[0].max(), lam)
            A[f"lo_{t}_{k}"], A[f"hi_{t}_{k}"] = lo, hi
            out["cases"].append(dict(
                t=t, ell=out["ells"][k], width0_x0=float(hi[0, i0] - lo[0, i0]),
                width05_x0=float(hi[10, i0] - lo[10, i0]), lam0=float(best[1]),
                covers05=bool(np.all((lo[10] <= ex) & (ex <= hi[10]))),
                covers0=bool(np.all((lo[0] <= ex) & (ex <= hi[0]))),
                factor_lam2=1.0 if np.isinf(ell) else float(fb.kernel_l1(2.0, THETA, KAPPA * tau - ell ** 2 / 2))))
    # attainment on the sampling window: extremal non-interactive error field at x = 0, t = 0, lam = 2
    M = matrix(xe, x, 2.0, THETA, KAPPA * T)
    s = np.ones(x.size)
    eta = np.sign(M[i0])
    out["attain"] = dict(noninteractive=float(M[i0] @ eta), offset=float(M[i0] @ s),
                         ell05=float(np.abs(fb.influence(M, s, x, 0.5)[i0]).sum()))
    A["eta_star"], A["x"] = eta, x
    return out, A


# ---------------------------------------------------------------- rates
@experiment
def rates():
    deltas = np.logspace(-8, -1, 22)
    lams_all = np.concatenate([np.arange(0.3, 14.0, 0.05), np.geomspace(14.0, 3000.0, 80)])
    E = 30.0
    cfgs = [("l0_t0", 0.0, 0.0), ("l0_t05", 0.0, 0.5), ("l05_t0", 0.5, 0.0),
            ("l05_t05", 0.5, 0.5), ("l1_t0", 1.0, 0.0)]
    out = {"deltas": deltas.tolist(), "E": E, "cfg": []}
    for name, ell, t in cfgs:
        gam = KAPPA * (1.0 - t) - ell ** 2 / 2
        lams = lams_all[max(gam, 0) * lams_all ** 2 <= 600]
        if gam < 0:
            lams = lams[lams <= 60]
        Lam = np.array([fb.kernel_l1(l, THETA, gam) for l in lams])
        res = {}
        for tag, wt, EE in [("poly", fb.poly_weight(2), E), ("gauss", fb.gauss_weight(0.125), 10 * np.sqrt(2.0))]:
            Bf = np.array([fb.bias_factor(l, THETA, KAPPA, t, wt) for l in lams])
            H = deltas[:, None] * Lam[None, :] + EE * Bf[None, :]
            j = H.argmin(axis=1)
            hmin = H[np.arange(deltas.size), j]
            if gam <= 0:  # limit lam -> infinity: no bias, factor = L1 norm of the limiting kernel
                hmin = np.minimum(hmin, deltas * (1.0 if gam < 0 else Lam[-1]))
            res[tag] = dict(h=hmin.tolist(), lam=lams[j].tolist())
        out["cfg"].append(dict(name=name, ell=ell, t=t, gamma=gam, **res))
    return out, None


# ---------------------------------------------------------------- peak functional
@experiment
def peak():
    T, lam = 1.0, 2.0
    out = {"lam": lam, "rows": []}
    # Gaussian profile
    x = np.round(np.arange(-10, 10 + 1e-9, 0.05), 10)
    xe = np.round(np.arange(-2, 2 + 1e-9, 0.05), 10)
    M = matrix(xe, x, lam, THETA, KAPPA * T)
    c = M @ gauss_exact(x, T)
    s = np.ones(x.size)
    for d0 in (0.06, 0.3):
        for name, ell in (("inf", np.inf), ("0.5", 0.5), ("0", 0.0)):
            r = fb.peak_bounds(c, d0 * fb.influence(M, s, x, ell))
            out["rows"].append(dict(example="5.1", d0=d0, ell=name, nominal=float(c.max()), **r))
    # periodic profile: two equal maxima inside the window
    dx = np.pi / 64
    x = dx * np.arange(-64 * 12, 64 * 12 + 1)
    xe = dx * np.arange(-128, 129)
    M = matrix(xe, x, lam, THETA, KAPPA * T)
    c = M @ (np.exp(-KAPPA * T) * np.sin(x))
    s = np.ones(x.size)
    for d0 in (0.06, 0.3):
        for name, ell in (("inf", np.inf), ("0.5", 0.5), ("0", 0.0)):
            r = fb.peak_bounds(c, d0 * fb.influence(M, s, x, ell))
            out["rows"].append(dict(example="5.2", d0=d0, ell=name, nominal=float(c.max()), **r))
    # twin-peak profile: f = 5 exp(-2 (x-b)^2) + 5 exp(-2 (x+b)^2)
    x = np.round(np.arange(-10, 10 + 1e-9, 0.05), 10)
    xe = np.round(np.arange(-3, 3 + 1e-9, 0.05), 10)
    s = np.ones(x.size)
    M = matrix(xe, x, lam, THETA, KAPPA * T)
    for b in (0.6, 0.8, 1.0, 1.2, 1.6):
        g = sum(5 / np.sqrt(1 + 2 * T) * np.exp(-2 * (x - bb) ** 2 / (1 + 2 * T)) for bb in (b, -b))
        c = M @ g
        for d0 in (0.06, 0.3):
            for name, ell in (("inf", np.inf), ("0.5", 0.5), ("0", 0.0)):
                r = fb.peak_bounds(c, d0 * fb.influence(M, s, x, ell))
                out["rows"].append(dict(example="twin b=%.1f" % b, d0=d0, ell=name, nominal=float(c.max()), **r))
    return out, None


# ---------------------------------------------------------------- timing
@experiment
def timing():
    T, eps = 1.0, 6e-2
    rng = np.random.default_rng(1)
    x = np.round(np.arange(-10, 10 + 1e-9, 0.05), 10)
    xe = np.round(np.arange(-4, 4 + 1e-9, 0.1), 10)
    Y = np.array([gauss_exact(x, T, sg * 5 * (1 - mu)) for mu in (0, .25, .5, .75, 1) for sg in (1, -1)])
    Y = Y + eps * rng.random(Y.shape)
    t0 = time.perf_counter()
    for t in (0.0, 0.25, 0.5, 0.75):
        Y @ matrix(xe, x, 2.0, THETA, KAPPA * (T - t)).T
    t1 = time.perf_counter()
    for t in (0.0, 0.25, 0.5, 0.75):
        enclosure(Y - eps / 2, xe, x, t, T, eps / 2, EFAC * 5.0, fb.poly_weight(PREC), g_out=G_OUT)
    t2 = time.perf_counter()
    return {"single_parameter_s": t1 - t0, "intersection_47_parameters_s": t2 - t1}, None


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    force = "--force" in sys.argv
    for name in (args or list(REG)):
        REG[name](force=force)
