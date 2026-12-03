"""Figures A: is the fit a measurement?

R-hat and bulk ESS are dgsn.stan.diag's, which reproduce stansummary; tail
ESS is the minimum over the 5 and 95 percent indicator chains (Vehtari et al.
2021).  Every figure keeps chains apart, because pooling turns chains that
disagree into a wide posterior.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from dgsn.stan import diag
from .run import Run, SAMPLER_COLS
from .style import chain_colour, save, INK, MUTED, BAND, MODE_LO, MODE_HI

# Per-epoch and bookkeeping columns: not quantities to converge on.
SKIP_STEMS = ("resid_z", "s_epoch", "lp_sn", "ll_sn", "chi2_sn", "s_pmin", "s_pmax",
              "flip_q", "flip_psi", "w_coef",
              # exact copies or sign-relabelled copies of a kept column
              "x_p", "x_psi", "x_p_dev", "x_psi_dev", "a", "c", "x_p_bar", "x_psi_bar")


def _stem(c: str) -> str:
    return c.split(".")[0]


def ess_tail(ch: np.ndarray) -> float:
    q05, q95 = np.quantile(ch, [0.05, 0.95])
    vals = []
    for ind in (ch <= q05, ch >= q95):
        ind = ind.astype(float)
        vals.append(diag.ess(ind) if ind.var() > 0 else np.nan)
    return float(np.nanmin(vals))


def table(run: Run) -> pd.DataFrame:
    cols = [c for c in run.draws.columns
            if c not in ("chain", "draw") and c not in SAMPLER_COLS[1:]
            and _stem(c) not in SKIP_STEMS]
    rows = []
    for c in cols:
        ch = run.by_chain(c)
        if not np.isfinite(ch).all() or ch.var() == 0:
            continue
        rows.append(dict(name=c, stem=_stem(c), mean=ch.mean(), sd=ch.std(),
                         rhat=diag.rhat(ch), ess_bulk=diag.ess_bulk(ch),
                         ess_tail=ess_tail(ch)))
    return pd.DataFrame(rows).sort_values("rhat", ascending=False).reset_index(drop=True)


def _rank_hist(ax, run: Run, name: str, bins: int = 20):
    ch = run.by_chain(name)
    from scipy.stats import rankdata
    r = rankdata(ch.ravel()).reshape(ch.shape)
    edges = np.linspace(0, r.max(), bins + 1)
    for k, c in enumerate(run.chains):
        h, _ = np.histogram(r[k], edges)
        ax.step(np.arange(bins), h, where="mid", color=chain_colour(c), lw=1)
    ax.axhline(ch.shape[1] / bins, color=MUTED, lw=0.8, ls=":")
    ax.set_yticks([])
    ax.set_xticks([])


def traces(run: Run, names, out, stem="A1_traces", title=""):
    names = [n for n in names if n in run.draws.columns]
    fig, axes = plt.subplots(len(names), 2, figsize=(10, 1.25 * len(names) + 0.6),
                             gridspec_kw=dict(width_ratios=(5, 1)), squeeze=False)
    for i, n in enumerate(names):
        a = axes[i, 0]
        for c in run.chains:
            m = run.draws.chain == c
            a.plot(run.draws.draw[m], run.draws[n][m], color=chain_colour(c), lw=0.5,
                   alpha=0.85, rasterized=True)
        a.set_ylabel(n, rotation=0, ha="right", va="center", fontsize=8)
        if i < len(names) - 1:
            a.set_xticklabels([])
        _rank_hist(axes[i, 1], run, n)
    axes[-1, 0].set_xlabel("post-warmup draw")
    axes[0, 1].set_title("rank histogram", fontsize=8)
    handles = [plt.Line2D([], [], color=chain_colour(c), lw=2) for c in run.chains]
    fig.legend(handles, [f"chain {c}" for c in run.chains], ncol=len(run.chains),
               loc="upper center", bbox_to_anchor=(0.45, 1.0))
    fig.suptitle(title, y=1.02, fontsize=10)
    fig.tight_layout()
    save(fig, out, stem)


def rhat_ess(run: Run, tab: pd.DataFrame, out, n_label: int = 8):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    r = tab.rhat.to_numpy()
    ax[0].plot(np.arange(1, len(r) + 1), r, ".", ms=3, color=INK)
    for y, ls in ((1.01, "--"), (1.05, ":")):
        ax[0].axhline(y, color=MUTED, ls=ls, lw=0.9)
        ax[0].text(len(r), y, f" {y}", va="center", fontsize=7, color=MUTED)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("rank (worst first)")
    ax[0].set_ylabel("split R-hat (rank-normalised)")
    ax[0].set_title(f"{len(r)} quantities: {np.sum(r > 1.01)} above 1.01, "
                    f"{np.sum(r > 1.05)} above 1.05")
    for k in range(min(n_label, len(tab))):
        ax[0].annotate(tab.name[k], (k + 1, r[k]), fontsize=6, xytext=(6, 6 - 9 * k),
                       textcoords="offset points", color=INK,
                       arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
    stems = tab.stem.unique()
    glob = tab.name.str.contains(r"\.") == False  # noqa: E712
    ax[1].scatter(tab.ess_bulk[~glob], tab.ess_tail[~glob], s=5, color=MUTED,
                  label="per-object and vector entries")
    ax[1].scatter(tab.ess_bulk[glob], tab.ess_tail[glob], s=14, color=BAND[2],
                  label="global scalars")
    for k, (_, row) in enumerate(tab.nsmallest(5, "ess_tail").iterrows()):
        ax[1].annotate(row["name"], (row.ess_bulk, row.ess_tail), fontsize=6,
                       xytext=(25, 30 - 9 * k), textcoords="offset points",
                       arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("bulk ESS")
    ax[1].set_ylabel("tail ESS")
    ax[1].legend(loc="lower right")
    nd = len(run.draws)
    ax[1].set_title(f"{nd} draws in {len(run.chains)} chains; "
                    f"min bulk {tab.ess_bulk.min():.0f}, min tail {tab.ess_tail.min():.0f}")
    fig.tight_layout()
    save(fig, out, "A2_rhat_ess")


def corner(run: Run, names, out, stem="A3_corner"):
    names = [n for n in names if n in run.draws.columns and n != "lp__"]
    n = len(names)
    fig, ax = plt.subplots(n, n, figsize=(1.55 * n, 1.55 * n))
    for i in range(n):
        for j in range(n):
            a = ax[i, j]
            if j > i:
                a.axis("off")
                continue
            for c in run.chains:
                m = run.draws.chain == c
                if i == j:
                    a.hist(run.draws[names[i]][m], bins=30, histtype="step",
                           color=chain_colour(c), density=True, lw=1)
                else:
                    a.plot(run.draws[names[j]][m], run.draws[names[i]][m], ".", ms=1,
                           alpha=0.3, color=chain_colour(c), rasterized=True)
            a.tick_params(labelsize=5)
            a.grid(False)
            if i == n - 1:
                a.set_xlabel(names[j], fontsize=7)
            else:
                a.set_xticklabels([])
            if j == 0 and i > 0:
                a.set_ylabel(names[i], fontsize=7)
            else:
                a.set_yticklabels([])
            if i == j:
                a.set_yticks([])
    handles = [plt.Line2D([], [], color=chain_colour(c), lw=2) for c in run.chains]
    fig.legend(handles, [f"chain {c}" for c in run.chains], loc="upper right")
    fig.tight_layout(h_pad=0.2, w_pad=0.2)
    save(fig, out, stem)


def sampler_summary(run: Run) -> pd.DataFrame:
    """Per chain: divergences, depth saturation, step, trajectory length.

    eps * n_leapfrog is reported because the step alone is in the adapted
    metric's units and is not comparable across runs (CLAUDE.md)."""
    rows = []
    md = int(run.meta.get("max_depth", 10) or 10)
    for c in run.chains:
        d = run.draws[run.draws.chain == c]
        if "stepsize__" not in d:
            continue
        rows.append(dict(chain=c, draws=len(d), divergent=int(d.divergent__.sum()),
                         at_max_depth=float((d.treedepth__ >= md).mean()),
                         stepsize=float(d.stepsize__.iloc[-1]),
                         n_leapfrog_mean=float(d.n_leapfrog__.mean()),
                         eps_x_nleap=float((d.stepsize__ * d.n_leapfrog__).mean())))
    return pd.DataFrame(rows)
