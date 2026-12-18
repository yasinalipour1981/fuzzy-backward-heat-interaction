"""Figures for the paper, built from the checkpointed results."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "paper", "figs") if os.path.isdir(os.path.join(ROOT, "paper")) else os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "lines.linewidth": 1.0,
                     "font.family": "serif", "mathtext.fontset": "cm", "axes.grid": True, "grid.alpha": 0.25,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
C = dict(ex="#000000", ref="#D55E00", our="#0072B2", orc="#009E73", band="#56B4E9", alt="#CC79A7", alt2="#E69F00")


def J(name):
    return json.load(open(os.path.join(RES, name + ".json")))


def Z(name):
    return np.load(os.path.join(RES, name + ".npz"))


def gauss(x, t, v=5.0):
    return v / np.sqrt(1 + t) * np.exp(-x ** 2 / (1 + t))


def fig_gauss():
    A = Z("gauss_fig")
    xe, mus = A["xe"], A["mus"]
    fig, ax = plt.subplots(2, 2, figsize=(5.0, 4.1))
    for i, mu in enumerate(mus):
        v = 5 * (1 - mu)
        for sg, key in ((1, "up"), (-1, "dn")):
            ax[0, 0].plot(xe, gauss(xe, 0, sg * v), color=C["ex"], lw=0.8)
            ax[0, 0].plot(xe, A[f"ref_{key}_0"][i, 0], color=C["ref"], ls="--")
            ax[0, 1].plot(xe, gauss(xe, 0, sg * v), color=C["ex"], lw=0.8)
            ax[0, 1].plot(xe, A[f"our_{key}_0"][i], color=C["our"], ls="--")
    ax[0, 1].fill_between(xe, A["lo_0"][0, 0], A["hi_0"][0, 0], color=C["band"], alpha=0.3, lw=0)
    ax[0, 0].set_title("(a) $t=0$: exact (solid), cut-off 0.9124 (dashed)", fontsize=7)
    ax[0, 1].set_title("(b) $t=0$: exact (solid), proposed (dashed), enclosure", fontsize=7)
    ax[1, 0].plot(xe, gauss(xe, 0), color=C["ex"], label="exact")
    for j, (lam, col) in enumerate(zip((0.9124, 0.5697, 1.17136), (C["ref"], C["alt"], C["alt2"]))):
        ax[1, 0].plot(xe, A["ref_up_0"][0, j], color=col, ls="--", label=f"hard cut-off, {lam}")
    ax[1, 0].plot(xe, A["our_up_0"][0], color=C["our"], ls="-.", label="proposed")
    ax[1, 0].set_ylim(-0.9, 6.2)
    ax[1, 0].legend(loc="upper right", ncol=1, fontsize=5.5)
    ax[1, 0].set_title("(c) $t=0$, upper end point of the support", fontsize=7)
    tt = A["tt"]
    i1 = int(np.argmin(np.abs(xe - 1.0)))
    ax[1, 1].plot(tt, gauss(1.0, tt), color=C["ex"], label="exact")
    ax[1, 1].plot(tt, A["S_ref"][:, 0, i1], color=C["ref"], ls="--", label="hard cut-off, 0.9124")
    ax[1, 1].plot(tt, A["S_our"][:, 0, i1], color=C["our"], ls="-.", label="proposed")
    ax[1, 1].fill_between(tt, A["S_lo"][:, 0, i1], A["S_hi"][:, 0, i1], color=C["band"], alpha=0.3, lw=0, label="enclosure")
    ax[1, 1].legend(loc="lower right")
    ax[1, 1].set_title("(d) $x=1$, upper end point of the support", fontsize=7)
    for a in ax.ravel()[:3]:
        a.set_xlabel("$x$")
    ax[1, 1].set_xlabel("$t$")
    for a in ax.ravel():
        a.set_ylabel("$u$")
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(FIG, "gauss_curves.pdf"))
    plt.close(fig)

    # surface plots: upper and lower end points
    m = np.abs(xe) <= 3.0 + 1e-9
    X, Tm = np.meshgrid(xe[m], tt)
    fig = plt.figure(figsize=(7.2, 4.0))
    cols = (("Exact solution", None), ("Regular solution", "S_ref"), ("Proposed solution", "S_our"))
    for r, (sg, nm) in enumerate(((1, "upper end point"), (-1, "lower end point"))):
        for k, (ttl, key) in enumerate(cols):
            S = gauss(X, Tm, 5.0 * sg) if key is None else A[key][:, r, :][:, m]
            a = fig.add_subplot(2, 3, 3 * r + k + 1, projection="3d")
            a.plot_surface(X, Tm, S, cmap="jet", vmin=min(0, 5 * sg), vmax=max(0, 5 * sg), rstride=1, cstride=2,
                           edgecolor="k", linewidth=0.2, antialiased=True, shade=False)
            a.set_zlim(min(0, 5.2 * sg), max(0, 5.2 * sg))
            a.set_title("(%s) %s, %s" % ("abcdef"[3 * r + k], ttl, nm), fontsize=7.5, pad=0)
            a.set_xlabel("$x$", labelpad=-8)
            a.set_ylabel("$t$", labelpad=-8)
            a.tick_params(labelsize=6, pad=-2); a.locator_params(axis="x", nbins=5); a.locator_params(axis="y", nbins=5)
            a.view_init(30, -127.5)
            a.xaxis.pane.set_facecolor("w"); a.yaxis.pane.set_facecolor("w"); a.zaxis.pane.set_facecolor("w")
    fig.subplots_adjust(left=0.0, right=0.99, bottom=0.03, top=0.95, wspace=0.03, hspace=0.24)
    fig.savefig(os.path.join(FIG, "gauss_surfaces.pdf"))
    fig.savefig(os.path.join(FIG, "gauss_surfaces.png"), dpi=600)
    plt.close(fig)


def fig_sine():
    A = Z("sine")
    xe = A["xe"]
    fig, ax = plt.subplots(1, 2, figsize=(5.0, 2.0), sharey=True)
    for a, t in zip(ax, ("0.0", "0.5")):
        a.fill_between(xe, A[f"lo_{t}"], A[f"hi_{t}"], color=C["band"], alpha=0.3, lw=0, label="enclosure")
        a.plot(xe, np.exp(-0.25 * float(t)) * np.sin(xe), color=C["ex"], label="exact")
        a.plot(xe, A[f"ref_{t}"], color=C["ref"], ls="--", label="hard cut-off, 0.9124")
        a.plot(xe, A[f"orc_{t}"], color=C["orc"], ls=":", label="hard cut-off, best $\\lambda$")
        a.plot(xe, A[f"mid_{t}"], color=C["our"], ls="-.", label="proposed")
        a.set_xlabel("$x$")
        a.set_title(f"$t={t}$", fontsize=7)
    ax[0].set_ylabel("$u$")
    ax[0].legend(loc="upper left", ncol=1)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(FIG, "sine.pdf"))
    plt.close(fig)


def fig_amp():
    d = J("amplification")
    lam = np.array(d["lams"])
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.15))
    cols = ["#000000", "#D55E00", "#0072B2", "#009E73", "#CC79A7", "#E69F00"]
    for c, col in zip(d["curves"], cols):
        lab = "$\\ell=%.2f$" % c["ell"]
        ax[0].semilogy(lam, c["value"], color=col, label=lab)
    c0 = d["curves"][0]
    ax[0].semilogy(lam, c0["lower"], color="k", ls=":", lw=0.7)
    ax[0].semilogy(lam, c0["upper"], color="k", ls=":", lw=0.7)
    ax[0].set_ylim(0.8, 3e3)
    ax[0].set_xlabel("$\\lambda$")
    ax[0].set_ylabel("$\\Lambda_\\ell(\\lambda)$")
    ax[0].legend(ncol=2, loc="upper left")
    ax[0].set_title("(a) width factor, $\\kappa\\tau=0.25$", fontsize=7)
    r = J("rates")
    dl = np.array(r["deltas"])
    names = {"l0_t0": "$\\ell=0,\\ t=0$", "l05_t0": "$\\ell=0.5,\\ t=0$", "l0_t05": "$\\ell=0,\\ t=0.5$",
             "l05_t05": "$\\ell=0.5,\\ t=0.5$", "l1_t0": "$\\ell=1,\\ t=0$"}
    for c, col in zip(r["cfg"], ["#000000", "#0072B2", "#D55E00", "#009E73", "#CC79A7"]):
        ax[1].loglog(dl, c["poly"]["h"], color=col, label=names[c["name"]])
    ax[1].set_xlabel("$\\delta$")
    ax[1].set_ylabel("$H(\\delta)$")
    ax[1].legend(loc="lower right")
    ax[1].set_title("(b) infimum over all $\\lambda>0$, $E=30$, $p=2$", fontsize=7)
    v = J("vartaper")["rows"]
    for (ell, t), col in zip(((0.0, 0.0), (0.0, 0.5), (0.3, 0.25)), ["#000000", "#D55E00", "#0072B2"]):
        rows = [r for r in v if r["ell"] == ell and r["t"] == t]
        dd = [r["delta"] for r in rows]
        ax[2].loglog(dd, [r["ratio"] for r in rows], color=col, marker="o", ms=2.2, label="$\\ell=%g,\\ t=%g$" % (ell, t))
        ax[2].loglog(dd, [r["ratio_fixed"] for r in rows], color=col, ls="--", marker="s", ms=2.2)
    ax[2].axhline(1.0, color="k", lw=0.6, ls=":")
    ax[2].set_ylim(0.9, 12)
    ax[2].set_yticks([1, 2, 5, 10])
    ax[2].set_yticklabels(["1", "2", "5", "10"])
    ax[2].set_xlabel("$\\delta$")
    ax[2].set_ylabel("half-width / $R_\\delta$")
    ax[2].legend(loc="upper right")
    ax[2].set_title("(c) variable (solid) and fixed taper (dashed)", fontsize=7)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(FIG, "amplification.pdf"))
    plt.close(fig)


def fig_inter():
    A = Z("interaction")
    d = J("interaction")
    xe, al = A["xe"], A["alphas"]
    i0 = xe.size // 2
    fig, ax = plt.subplots(1, 2, figsize=(5.0, 2.0), sharey=True)
    labs = ["$\\ell=\\infty$", "$\\ell=1$", "$\\ell=0.5$", "$\\ell=0$"]
    cols = ["#D55E00", "#E69F00", "#0072B2", "#000000"]
    sty = ["-", ":", "--", "-."]
    for a, t in zip(ax, ("0.0", "0.5")):
        for k in range(4):
            lo, hi = A[f"lo_{t}_{k}"][:, i0], A[f"hi_{t}_{k}"][:, i0]
            ok = hi >= lo
            a.plot(np.r_[lo[ok], hi[ok][::-1]], np.r_[al[ok], al[ok][::-1]], color=cols[k], ls=sty[k], label=labs[k])
        a.axvline(gauss(0.0, float(t)), color="gray", lw=0.6)
        a.set_xlabel("$u(0,%s)$" % t.rstrip("0").rstrip("."))
        a.set_title(f"$t={t}$", fontsize=7)
    ax[0].set_ylabel("membership")
    ax[0].legend(loc="upper left")
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(FIG, "interaction.pdf"))
    plt.close(fig)


def fig_surf_long(name, v_exact, zmax, fname, xlabel_pad=-8):
    """Surfaces for a long final time."""
    A = Z(name)
    xe, tt = A["xe"], A["tt"]
    X, Tm = np.meshgrid(xe, tt)
    fig = plt.figure(figsize=(7.2, 4.0))
    cols = (("Exact solution", None), ("Regular solution", "S_ref"), ("Proposed solution", "S_our"))
    for r, (sg, nm) in enumerate(((1, "upper end point"), (-1, "lower end point"))):
        for k, (ttl, key) in enumerate(cols):
            S = gauss(X, Tm, v_exact * sg) if key is None else A[key][:, r, :]
            a = fig.add_subplot(2, 3, 3 * r + k + 1, projection="3d")
            a.plot_surface(X, Tm, S, cmap="jet", vmin=min(0, zmax * sg), vmax=max(0, zmax * sg), rstride=1, cstride=2,
                           edgecolor="k", linewidth=0.2, antialiased=True, shade=False)
            a.set_zlim(min(0, 1.04 * zmax * sg), max(0, 1.04 * zmax * sg))
            a.set_title("(%s) %s, %s" % ("abcdef"[3 * r + k], ttl, nm), fontsize=7.5, pad=0)
            a.set_xlabel("$x$", labelpad=xlabel_pad)
            a.set_ylabel("$t$", labelpad=-8)
            a.tick_params(labelsize=6, pad=-2); a.locator_params(axis="x", nbins=5); a.locator_params(axis="y", nbins=5)
            a.view_init(30, -127.5)
            a.xaxis.pane.set_facecolor("w"); a.yaxis.pane.set_facecolor("w"); a.zaxis.pane.set_facecolor("w")
    fig.subplots_adjust(left=0.0, right=0.99, bottom=0.03, top=0.95, wspace=0.03, hspace=0.24)
    fig.savefig(os.path.join(FIG, fname + ".pdf"))
    fig.savefig(os.path.join(FIG, fname + ".png"), dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    fig_surf_long("surf_T10", 5.0, 3.0, "surf_T10")
    fig_surf_long("surf_T100", 5.0, 0.55, "surf_T100")
    fig_gauss()
    fig_sine()
    fig_amp()
    fig_inter()
    print("figures written to", FIG)
