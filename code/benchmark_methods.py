"""Benchmark of the proposed reconstruction against classical regularization methods.

Gaussian test profile, T = 1, same data as in run_experiments._gauss.
Competitors are Fourier multipliers applied by FFT on the data window:
  cut     hard spectral cut-off
  taper   tapered filter with one parameter
  tikh    Tikhonov regularization
  qbv     quasi-boundary value method
Each competitor is run with (a) the oracle parameter (minimal mean true error, not available
in practice) and (b) the discrepancy principle with factor 1.1, on raw data and on data
centred by eps/2. The proposed method uses centred data and no parameter choice.

Usage: python benchmark_methods.py [--force]     result: results/benchmark.json
"""
import json
import os
import sys
import time

import numpy as np

import fbhcp as fb
from run_experiments import KAPPA, THETA_REC, LAMS, RES, enclosure, gauss_exact

OUT = os.path.join(RES, "benchmark.json")
T = 1.0
ALPHAS = np.logspace(0, -9, 91)          # from strong to weak regularization
CUTS = LAMS[:57]                         # 0.4 ... 6.0, from strong to weak


def multipliers(xi, t):
    """name -> (parameters, function p -> (m_t, m_T)); m_t reconstructs u(.,t), m_T maps back to the data."""
    tau = T - t
    a_tau = np.exp(-KAPPA * tau * xi ** 2)
    a_T = np.exp(-KAPPA * T * xi ** 2)
    a_t = np.exp(-KAPPA * t * xi ** 2)

    def cut(lam, theta):
        q = fb.taper(np.abs(xi) / lam, theta) if theta > 0 else (np.abs(xi) <= lam).astype(float)
        m = q * np.exp(KAPPA * tau * np.where(q > 0, xi, 0.0) ** 2)
        return m, q

    def tikh(al):
        m = a_tau / (a_tau ** 2 + al ** 2)
        return m, m * a_tau

    def qbv(al):
        return a_t / (al + a_T), a_T / (al + a_T)

    return {"cut": (CUTS, lambda p: cut(p, 0.0)), "taper": (LAMS[:77], lambda p: cut(p, THETA_REC)),
            "tikh": (ALPHAS, tikh), "qbv": (ALPHAS, qbv)}


def run(eps, nrep=200):
    rng = np.random.default_rng(20261218)
    x = np.round(np.arange(-10, 10 + 1e-9, 0.05), 10)
    xe = np.round(np.arange(-4, 4 + 1e-9, 0.05), 10)
    ie = np.rint((xe - x[0]) / 0.05).astype(int)
    xi = 2 * np.pi * np.fft.fftfreq(x.size, 0.05)
    Y = gauss_exact(x, T)[None, :] + eps * rng.random((nrep, x.size))
    delta = eps / np.sqrt(12.0)          # rms of the centred noise
    rows = []
    for t in (0.0, 0.25, 0.5, 0.75):
        ex = gauss_exact(xe, t)
        sc = ex.max()
        row = {"eps": eps, "t": t}
        for centred in (True,):
            D = Y - (eps / 2 if centred else 0.0)
            F = np.fft.fft(D, axis=1)
            dnoise = delta if centred else eps / np.sqrt(3.0)   # rms of raw noise in [0, eps]
            for name, (pars, fn) in multipliers(xi, t).items():
                errs, res = [], []
                for p in pars:
                    m, mT = fn(p)
                    U = np.fft.ifft(F * m[None, :], axis=1).real
                    errs.append(np.abs(U[:, ie] - ex).max(axis=1) / sc)
                    R = np.fft.ifft(F * (1 - mT)[None, :], axis=1).real
                    res.append(np.sqrt((R ** 2).mean(axis=1)))
                errs, res = np.array(errs), np.array(res)
                j = int(np.argmin(errs.mean(axis=1)))
                dps = {}
                for fac in (1.02, 1.1, 1.5):                            # discrepancy principle
                    ok = res <= fac * dnoise
                    k = np.where(ok.any(axis=0), ok.argmax(axis=0), len(pars) - 1)
                    dps[fac] = errs[k, np.arange(nrep)]
                edp = dps[1.1]
                fb_ = min(dps, key=lambda f: dps[f].mean())
                key = name + ("_c" if centred else "_raw")
                row[key] = dict(oracle_par=float(pars[j]), oracle_mean=float(errs[j].mean()),
                                oracle_max=float(errs[j].max()), dp_mean=float(edp.mean()), dp_max=float(edp.max()),
                                dpbest_fac=fb_, dpbest_mean=float(dps[fb_].mean()), dpbest_max=float(dps[fb_].max()))
        t0 = time.perf_counter()
        lo, hi, _ = enclosure(Y - eps / 2, xe, x, t, T, eps / 2, 170.0, fb.poly_weight(4), g_out=1e-20)
        t1 = time.perf_counter()
        e = np.abs(0.5 * (lo + hi) - ex).max(axis=1) / sc
        row["proposed"] = dict(mean=float(e.mean()), max=float(e.max()), seconds_200_records=t1 - t0,
                               cover=float(np.mean(np.all((lo <= ex + 1e-12) & (ex <= hi + 1e-12), axis=1))))
        # timing of the classical filters on the same 200 records
        F = np.fft.fft(Y - eps / 2, axis=1)
        m, _ = multipliers(xi, t)["tikh"][1](1e-3)
        t0 = time.perf_counter()
        for _ in range(20):
            np.fft.ifft(np.fft.fft(Y - eps / 2, axis=1) * m[None, :], axis=1).real
        row["fft_filter_seconds_200_records"] = (time.perf_counter() - t0) / 20
        rows.append(row)
    return rows


if __name__ == "__main__":
    if os.path.exists(OUT) and "--force" not in sys.argv:
        out = json.load(open(OUT))
    else:
        out = run(6e-2) + run(6e-4)
        json.dump(out, open(OUT, "w"), indent=1)
    for r in out:
        print("eps=%g t=%g | proposed %.5f (%.5f) cover %.0f%% %.3fs | fft filter %.5fs" % (
            r["eps"], r["t"], r["proposed"]["mean"], r["proposed"]["max"], 100 * r["proposed"]["cover"],
            r["proposed"]["seconds_200_records"], r["fft_filter_seconds_200_records"]))
        for k in sorted(k for k in r if k.endswith(("_raw", "_c"))):
            v = r[k]
            print("   %-8s oracle %.5f (%.5f) par %-8.3g | DP1.1 %.5f (%.5f) | DPbest[%.2f] %.5f (%.5f)" % (
                k, v["oracle_mean"], v["oracle_max"], v["oracle_par"], v["dp_mean"], v["dp_max"],
                v["dpbest_fac"], v["dpbest_mean"], v["dpbest_max"]))
