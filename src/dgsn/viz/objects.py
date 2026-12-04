"""Figures C and D, and the per-object part of A: supernova by supernova.

Data are drawn in native flux, as the archive gives them and as the likelihood
sees them; they are never converted to magnitudes.  Model curves are the
variant's forward map at stored draws, in the observed frame (each draw's own
delta_t), so the data never move under the curves.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from dgsn.stan import diag
from .forward import evaluate, thin_rows
from .run import Run
from .style import save, BAND, BAND_NAME, INK, MUTED, MODE_LO, MODE_HI, chain_colour

P_GRID = np.linspace(-20, 45, 131)

# Typeset names of per-object quantities and of the catalogue's SALT2 ones.
TEX = {"x_s_tot": r"$x_s$", "x_p_rel": r"$x_p$", "x_psi_rel": r"$x_\psi$",
       "colr": r"$c$ (this model)", "delta_t": r"$\Delta t$ [d]", "m_peak": r"$m_{\rm peak}$",
       "x1": r"$x_1$", "c": r"$c$"}


def model_flux(run: Run, v, i: int, rows) -> dict:
    """Model flux of object i at each draw on an observed-frame grid."""
    inp = v.object_inputs(run, rows, i)
    o = evaluate(v.program, run.data, inp, P_GRID)
    z = run.data["z"][i - 1]
    dt = P_GRID[None, :] * (1 + z) + inp["delta_t_e"][:, None]
    zp = run.data["zp"]
    return dict(dt=dt, f_g=10 ** (-0.4 * (o["mag_g"] - zp)),
                f_r=10 ** (-0.4 * (o["mag_r"] - zp)), mag_g=o["mag_g"], mag_r=o["mag_r"])


def _flux_panel(ax, run: Run, i: int, mf: dict, colour_by=None, label=True):
    ep = run.epochs(i)
    grid = np.linspace(np.nanmin(mf["dt"]), np.nanmax(mf["dt"]), 200)
    for b, key in ((1, "f_g"), (2, "f_r")):
        Y = np.array([np.interp(grid, mf["dt"][k], mf[key][k]) for k in range(len(mf["dt"]))])
        if colour_by is None:
            lo, med, hi = np.percentile(Y, [16, 50, 84], axis=0)
            ax.fill_between(grid, lo, hi, color=BAND[b], alpha=0.25, lw=0)
            ax.plot(grid, med, color=BAND[b], lw=1.2)
        else:
            for grp, col in colour_by:
                if grp.sum() == 0:
                    continue
                lo, med, hi = np.percentile(Y[grp], [16, 50, 84], axis=0)
                ax.fill_between(grid, lo, hi, color=col, alpha=0.18, lw=0)
                ax.plot(grid, med, color=col, lw=1.1, ls="-" if b == 1 else "--")
        m = ep["band"] == b
        ax.errorbar(ep["dt"][m], ep["f"][m], ep["sig_f"][m], fmt="o", ms=3, lw=0.8,
                    color=BAND[b], mec="white", mew=0.4,
                    label=BAND_NAME[b] if label else None)
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xlim(grid[0], grid[-1])


def _track_panel(ax, mf: dict, n: int = 40):
    for k in range(min(n, len(mf["mag_g"]))):
        ax.plot(mf["mag_g"][k], mf["mag_r"][k], color=MUTED, lw=0.4, alpha=0.4)
    ax.plot(np.median(mf["mag_g"], 0), np.median(mf["mag_r"], 0), color=INK, lw=1.4)
    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.set_xlabel("model $g$ [mag]", fontsize=7)
    ax.set_ylabel("model $r$ [mag]", fontsize=7)
    ax.tick_params(labelsize=6)


def gallery(run: Run, v, out, n_draws: int = 48, per_page: int = 6, objects=None):
    """C10: every object, flux and model track, as a multi-page PDF."""
    rows = thin_rows(run, n_draws, seed=2)
    objects = objects or list(range(1, run.n_sn + 1))
    out.mkdir(parents=True, exist_ok=True)
    path = out / "C10_gallery.pdf"
    with PdfPages(path) as pdf:
        for start in range(0, len(objects), per_page):
            chunk = objects[start:start + per_page]
            fig, ax = plt.subplots(per_page, 2, figsize=(8.5, 1.9 * per_page),
                                   gridspec_kw=dict(width_ratios=(3, 1)))
            for r, i in enumerate(chunk):
                mf = model_flux(run, v, i, rows)
                _flux_panel(ax[r, 0], run, i, mf, label=(r == 0))
                ax[r, 0].set_title(run.label(i) + f"   z = {run.data['z'][i-1]:.4f}",
                                   fontsize=8, loc="left")
                ax[r, 0].set_ylabel("flux (ZP 30)", fontsize=7)
                _track_panel(ax[r, 1], mf)
            for r in range(len(chunk), per_page):
                ax[r, 0].axis("off")
                ax[r, 1].axis("off")
            ax[min(len(chunk), per_page) - 1, 0].set_xlabel("observed days from catalogue $t_0$")
            ax[0, 0].legend(loc="upper right", ncol=2)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    print(f"wrote {path}")


def showcase(run: Run, v, out, objects, n_draws: int = 120):
    """C10 paper version: a few objects, flux only, larger."""
    rows = thin_rows(run, n_draws, seed=3)
    n = len(objects)
    fig, ax = plt.subplots(n, 1, figsize=(6.4, 2.2 * n), squeeze=False)
    for r, i in enumerate(objects):
        mf = model_flux(run, v, i, rows)
        _flux_panel(ax[r, 0], run, i, mf, label=(r == 0))
        ax[r, 0].set_title(run.label(i), fontsize=8, loc="left")
        ax[r, 0].set_ylabel("flux (ZP 30)")
    ax[-1, 0].set_xlabel("observed days from catalogue $t_0$")
    ax[0, 0].legend(loc="upper right")
    fig.tight_layout()
    save(fig, out, "C10_showcase", paper=True)


def _split_modes(x: np.ndarray):
    """Two groups at the widest gap of the sorted draws, if one is clear."""
    s = np.sort(x)
    lo, hi = int(0.03 * len(s)), int(0.97 * len(s))
    gaps = np.diff(s[lo:hi])
    j = np.argmax(gaps)
    cut = 0.5 * (s[lo + j] + s[lo + j + 1])
    return cut


def focus(run: Run, v, out, i: int, n_draws: int = 200, param: str = "x_psi_rel"):
    """A4: one object's possibly multimodal posterior, and what each solution does."""
    x = run.draws[f"{param}.{i}"].to_numpy()
    cut = _split_modes(x)
    rows = thin_rows(run, n_draws, seed=4)
    grp_hi = x[rows] > cut
    mf = model_flux(run, v, i, rows)
    fig = plt.figure(figsize=(11, 7))
    gs = fig.add_gridspec(2, 3, height_ratios=(1, 1.3))
    a0 = fig.add_subplot(gs[0, :2])
    for c in run.chains:
        m = run.draws.chain == c
        a0.plot(run.draws.draw[m], x[m], color=chain_colour(c), lw=0.5, label=f"chain {c}")
    a0.axhline(cut, color=MUTED, ls=":", lw=0.8)
    a0.set_ylabel(f"{param}[{i}]")
    a0.set_xlabel("post-warmup draw")
    a0.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    a1 = fig.add_subplot(gs[0, 2])
    dtm = run.draws[f"delta_t.{i}"].to_numpy()
    for c in run.chains:
        m = (run.draws.chain == c).to_numpy()
        a1.plot(x[m], dtm[m], ".", ms=1.5, alpha=0.5, color=chain_colour(c))
    a1.set_xlabel(f"{param}[{i}]")
    a1.set_ylabel(r"$\Delta t$ [d]")
    frac = [(x[(run.draws.chain == c).to_numpy()] > cut).mean() for c in run.chains]
    a1.set_title("weight above cut by chain: " + ", ".join(f"{f:.2f}" for f in frac),
                 fontsize=8)
    a2 = fig.add_subplot(gs[1, :])
    _flux_panel(a2, run, i, mf, colour_by=((~grp_hi, MODE_LO), (grp_hi, MODE_HI)))
    ep = run.epochs(i)
    g = np.sort(ep["dt"][ep["band"] == 1])
    if g.size > 1:
        k = np.argmax(np.diff(g))
        a2.axvspan(g[k], g[k + 1], color=MUTED, alpha=0.12, lw=0)
        a2.text(0.5 * (g[k] + g[k + 1]), a2.get_ylim()[1] * 0.92, "largest g gap",
                ha="center", fontsize=7, color=MUTED)
    ll = run.draws[f"ll_sn.{i}"].to_numpy() if f"ll_sn.{i}" in run.draws else None
    t = f"{run.label(i)}: blue {param} < {cut:.2f}, orange above (g solid, r dashed)"
    if ll is not None:
        t += f";  mean ll {ll[x <= cut].mean():.1f} vs {ll[x > cut].mean():.1f}"
    a2.set_title(t, fontsize=9, loc="left")
    a2.set_xlabel("observed days from catalogue $t_0$")
    a2.set_ylabel("flux (ZP 30)")
    fig.tight_layout()
    save(fig, out, f"A4_object{i:03d}")


def residuals(run: Run, v, out, nbins: int = 13):
    """C11: standardised residuals against phase and arclength, per band."""
    N = int(run.data["N"])
    rz = np.median(run.vec("resid_z", N), axis=0)
    se = np.median(run.vec("s_epoch", N), axis=0)
    band = np.asarray(run.data["band"])
    ph = np.empty(N)
    for i in range(1, run.n_sn + 1):
        ep = run.epochs(i)
        ph[ep["sl"]] = (ep["dt"] - np.median(run.draws[f"delta_t.{i}"])) / (1 + ep["z"])
    fig, ax = plt.subplots(2, 2, figsize=(10, 6.4), sharey=True)
    for c, (x, lab) in enumerate(((ph, "rest-frame phase $p$ [d]"), (se, "arclength $s$ [mag]"))):
        for r, b in enumerate((1, 2)):
            a = ax[r, c]
            m = band == b
            a.plot(x[m], rz[m], ".", ms=2, alpha=0.35, color=BAND[b], rasterized=True)
            edges = np.quantile(x[m], np.linspace(0, 1, nbins + 1))
            mid, mu, rms = [], [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                k = m & (x >= lo) & (x <= hi)
                if k.sum() > 5:
                    mid.append(np.median(x[k]))
                    mu.append(rz[k].mean())
                    rms.append(np.sqrt(np.mean(rz[k] ** 2)))
            a.plot(mid, mu, "-o", color=INK, ms=3, lw=1.2, label="binned mean")
            a.plot(mid, rms, "-s", color=MODE_HI, ms=3, lw=1.0, label="binned rms")
            a.axhline(0, color=MUTED, lw=0.7)
            a.axhline(1, color=MUTED, lw=0.7, ls=":")
            a.set_ylim(-5, 5)
            if c == 0:
                a.set_ylabel(f"{BAND_NAME[b]}: (f - model)/sqrt(V)")
            if r == 1:
                a.set_xlabel(lab)
    ax[0, 0].legend(loc="lower right")
    fig.suptitle("Standardised residuals, posterior median per epoch "
                 "(V includes the fitted per-band floor)", fontsize=9)
    fig.tight_layout()
    save(fig, out, "C11_residuals", paper=True)
    return pd.DataFrame(dict(phase=ph, s=se, resid=rz, band=band))


def chi2(run: Run, out):
    """C12: per-object chi2 per epoch, and the floors sigma_g, sigma_r."""
    n = run.n_sn
    nep = np.array(run.data["stop"]) - np.array(run.data["start"]) + 1
    c2 = np.median(run.vec("chi2_sn", n), axis=0) / nep
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw=dict(width_ratios=(2, 1)))
    order = np.argsort(c2)[::-1]
    ax[0].bar(np.arange(n), c2[order], color=INK, width=0.8)
    ax[0].axhline(1, color=MUTED, ls=":")
    ax[0].set_xticks(np.arange(n))
    ax[0].set_xticklabels([str(k + 1) for k in order], fontsize=5, rotation=90)
    ax[0].set_xlabel("object (sorted)")
    ax[0].set_ylabel(r"$\chi^2$ / epoch (with floor)")
    for b in (1, 2):
        ax[1].hist(run.draws[f"sigma_b.{b}"], bins=40, histtype="step", color=BAND[b],
                   lw=1.4, label=fr"$\sigma_{BAND_NAME[b]}$", density=True)
    ax[1].set_xlabel("model floor [mag]")
    ax[1].legend()
    fig.tight_layout()
    save(fig, out, "C12_chi2_floor")


def summaries(run: Run, stems) -> pd.DataFrame:
    rows = []
    for i in range(1, run.n_sn + 1):
        r = dict(obj=i, name=run.names[i - 1] if run.names else "")
        for s in stems:
            x = run.draws[f"{s}.{i}"].to_numpy()
            r[s] = np.median(x)
            r[s + "_lo"], r[s + "_hi"] = np.percentile(x, [16, 84])
            r[s + "_rhat"] = diag.rhat(run.by_chain(f"{s}.{i}"))
        ep = run.epochs(i)
        p = (ep["dt"] - r.get("delta_t", 0)) / (1 + ep["z"])
        r["n_g"], r["n_r"] = int((ep["band"] == 1).sum()), int((ep["band"] == 2).sum())
        r["n_peak"] = int(((p > -10) & (p < 15)).sum())
        rows.append(r)
    return pd.DataFrame(rows)


def params(tab: pd.DataFrame, out, stems=("x_s_tot", "x_p_rel", "x_psi_rel", "colr", "delta_t")):
    """D13: per-object posterior medians and 68 percent ranges, pairwise."""
    n = len(stems)
    fig, ax = plt.subplots(n, n, figsize=(1.9 * n, 1.9 * n))
    worst = tab[[s + "_rhat" for s in stems]].max(axis=1).to_numpy()
    bad = worst > 1.05
    for i in range(n):
        for j in range(n):
            a = ax[i, j]
            if j > i:
                a.axis("off")
                continue
            if i == j:
                a.hist(tab[stems[i]], bins=15, color=INK, histtype="step")
                a.set_yticks([])
            else:
                xs, ys = stems[j], stems[i]
                a.errorbar(tab[xs], tab[ys],
                           xerr=[tab[xs] - tab[xs + "_lo"], tab[xs + "_hi"] - tab[xs]],
                           yerr=[tab[ys] - tab[ys + "_lo"], tab[ys + "_hi"] - tab[ys]],
                           fmt="o", ms=2.5, lw=0.5, color=INK, alpha=0.7)
                a.plot(tab[xs][bad], tab[ys][bad], "o", ms=5, mfc="none", color=MODE_HI)
            a.tick_params(labelsize=6)
            if i == n - 1:
                a.set_xlabel(TEX.get(stems[j], stems[j]), fontsize=8)
            if j == 0 and i > 0:
                a.set_ylabel(TEX.get(stems[i], stems[i]), fontsize=8)
    fig.suptitle("Per-object parameters: median and 16-84% (orange ring: R-hat > 1.05)",
                 fontsize=9)
    fig.tight_layout()
    save(fig, out, "D13_object_params", paper=True)


def salt_compare(tab: pd.DataFrame, salt: pd.DataFrame, out):
    """D13b: downstream comparison with the catalogue's SALT2 x1 and c."""
    t = tab.merge(salt[["ztfname", "x1", "c"]], left_on="name", right_on="ztfname")
    if t.empty:
        return
    pairs = (("x1", "x_s_tot"), ("x1", "x_p_rel"), ("x1", "x_psi_rel"), ("c", "colr"))
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.4))
    for a, (sx, my) in zip(ax, pairs):
        a.errorbar(t[sx], t[my], yerr=[t[my] - t[my + "_lo"], t[my + "_hi"] - t[my]],
                   fmt="o", ms=3, lw=0.6, color=INK, alpha=0.75)
        rho = np.corrcoef(t[sx], t[my])[0, 1]
        a.set_title(f"Pearson r = {rho:+.2f}  (n = {len(t)})", fontsize=8)
        a.set_xlabel(f"SALT2 {TEX[sx]} (catalogue)")
        a.set_ylabel(TEX.get(my, my))
    fig.suptitle("Downstream only: catalogue SALT2 parameters never enter the fit",
                 fontsize=8, color=MUTED)
    fig.tight_layout()
    save(fig, out, "D13b_vs_salt2", paper=True)


def width_vs_coverage(tab: pd.DataFrame, out):
    """D14: how wide each object's amplitudes are against how much data it has."""
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    for a, s in zip(ax, ("x_p_rel", "x_psi_rel", "delta_t")):
        w = 0.5 * (tab[s + "_hi"] - tab[s + "_lo"])
        a.scatter(tab.n_peak, w, s=12, c=np.minimum(tab.n_g, tab.n_r), cmap="viridis")
        for _, r in tab.assign(w=w).nlargest(3, "w").iterrows():
            a.annotate(str(int(r.obj)), (r.n_peak, r.w), fontsize=7, xytext=(3, 2),
                       textcoords="offset points")
        a.set_xlabel("epochs with -10 < p < +15 d")
        a.set_ylabel(f"half 68% width of {TEX.get(s, s)}")
    sm = plt.cm.ScalarMappable(cmap="viridis",
                               norm=plt.Normalize(np.minimum(tab.n_g, tab.n_r).min(),
                                                  np.minimum(tab.n_g, tab.n_r).max()))
    fig.colorbar(sm, ax=ax, label="min(n_g, n_r)", shrink=0.8)
    save(fig, out, "D14_width_vs_coverage")
