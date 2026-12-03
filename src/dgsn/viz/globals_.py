"""Figures A3: the global parameters, grouped by what they do.

About fifty numbers are global in rot_xgq at K = (12, 8, Kc = 8), and one
corner of fifty is unreadable.  They fall into five groups by role:

    scalars           sigma_g, sigma_r, mu_Delta, c_bar, b_0, and the derived
                      mean amplitudes and kappa_0
    traversal mean    b_k   (q_0, the sample-average speed along the track)
    traversal mode    a_k   (q_1, the shape x_p multiplies)
    turning mean      d_0, d_k  (Psi_0, the sample-average turning)
    turning mode      c_0, c_k  (Psi_1, the shape x_psi multiplies)

A3_corner_<group> is a ChainConsumer corner per group, one colour per chain,
so disagreement between chains shows as offset contours.  A3_globals_corr is
the pooled posterior correlation of every global, ordered by group, which is
where couplings between groups (the ones no single corner can show) are found;
A3_globals_chains is, per global, each chain's mean in units of the pooled sd,
the compact form of "do the chains agree".  Mode shapes are drawn
sign-relabelled (a_rel, c_rel, c_0 by flip_psi), as in every other figure.
Coefficients that are identically zero (the mode truncated at Kc < Kpsi) are
dropped.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from dgsn.stan import diag
from .run import Run
from .style import chain_colour, save, INK, MUTED


def table(run: Run) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Global draws with typeset column names, and the column names by group."""
    d = run.draws
    Kq, Kpsi = int(run.data["Kq"]), int(run.data["Kpsi"])
    sp = np.where(d["flip_psi"] > 0, -1.0, 1.0) if "flip_psi" in d else 1.0
    cols, groups = {}, {}

    def add(group, label, values):
        v = np.asarray(values, float)
        if np.ptp(v) == 0:
            return
        cols[label] = v
        groups.setdefault(group, []).append(label)

    for name, lab in (("sigma_b.1", r"$\sigma_g$"), ("sigma_b.2", r"$\sigma_r$"),
                      ("mu_delta", r"$\mu_\Delta$"), ("c_bar", r"$\bar c$"),
                      ("b_0", r"$b_0$"), ("x_p_bar_rel", r"$\bar x_p$"),
                      ("x_psi_bar_rel", r"$\bar x_\psi$"), ("kappa0", r"$\kappa_0$")):
        if name in d:
            add("scalars", lab, d[name])
    for k in range(1, Kq):
        add("traversal", f"$b_{{{k}}}$", d[f"b.{k}"])
    for k in range(1, Kq):
        add("traversal", f"$a_{{{k}}}$", d[f"a_rel.{k}"] if f"a_rel.{k}" in d else d[f"a.{k}"])
    if "d_0" in d:
        add("turning mean", r"$d_0$", d["d_0"])
    for k in range(1, Kpsi):
        add("turning mean", f"$d_{{{k}}}$", d[f"d.{k}"])
    if "c_0" in d:
        add("turning mode", r"$c_0$", d["c_0"] * sp)
    for k in range(1, Kpsi):
        add("turning mode", f"$c_{{{k}}}$", d[f"c_rel.{k}"] if f"c_rel.{k}" in d else d[f"c.{k}"])
    out = pd.DataFrame(cols)
    out["chain"] = d.chain.to_numpy()
    return out, groups


def corner(run: Run, tab: pd.DataFrame, labels: list[str], out, stem: str, title: str):
    from chainconsumer import Chain, ChainConsumer, PlotConfig, ChainConfig
    c = ChainConsumer()
    for ch in run.chains:
        sub = tab.loc[tab.chain == ch, labels].reset_index(drop=True)
        c.add_chain(Chain(samples=sub, name=f"chain {ch}", color=chain_colour(ch),
                          shade_alpha=0.12, linewidth=1.0, smooth=3, bins=18))
    c.set_plot_config(PlotConfig(label_font_size=11, tick_font_size=7, summary=False,
                                 legend_kwargs=dict(fontsize=10)))
    fig = c.plotter.plot(columns=labels)
    # the empty upper triangle holds the title, so the figure keeps its size
    fig.text(0.55, 0.72, title, fontsize=16, ha="left")
    save(fig, out, stem)


def correlation(tab: pd.DataFrame, groups: dict, out):
    labels = [l for g in groups.values() for l in g]
    C = np.corrcoef(tab[labels].to_numpy().T)
    n = len(labels)
    fig, ax = plt.subplots(figsize=(0.24 * n + 2.5, 0.24 * n + 1.5))
    im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.grid(False)
    edge = 0
    for g, ls in groups.items():
        if edge:
            ax.axhline(edge - 0.5, color=INK, lw=0.8)
            ax.axvline(edge - 0.5, color=INK, lw=0.8)
        ax.text(n + 0.6, edge + len(ls) / 2 - 0.5, g, va="center", fontsize=8)
        edge += len(ls)
    # name the strongest couplings between groups
    gid = np.concatenate([[i] * len(v) for i, v in enumerate(groups.values())])
    cross = [(abs(C[i, j]), i, j) for i in range(n) for j in range(i) if gid[i] != gid[j]]
    cross.sort(reverse=True)
    txt = "strongest between-group |r|: " + ", ".join(
        f"{labels[i]}–{labels[j]} {C[i, j]:+.2f}" for _, i, j in cross[:4])
    ax.set_title(txt, fontsize=8)
    fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.5, pad=0.1,
                 label="posterior correlation (pooled chains)")
    save(fig, out, "A3_globals_corr")
    return pd.DataFrame(C, index=labels, columns=labels)


def chains(run: Run, tab: pd.DataFrame, groups: dict, out):
    labels = [l for g in groups.values() for l in g]
    n = len(labels)
    fig, ax = plt.subplots(figsize=(6.5, 0.2 * n + 1.2))
    y = np.arange(n)[::-1]
    for k, ch in enumerate(run.chains):
        m = tab.chain == ch
        z = (tab.loc[m, labels].mean() - tab[labels].mean()) / tab[labels].std()
        ax.plot(z.to_numpy(), y + 0.15 * (k - 1.5), "o", ms=3.5, color=chain_colour(ch),
                label=f"chain {ch}")
    rh = []
    for l in labels:
        arr = [tab.loc[tab.chain == ch, l].to_numpy() for ch in run.chains]
        n_min = min(len(a) for a in arr)
        rh.append(diag.rhat(np.stack([a[:n_min] for a in arr])))
    for yy, r in zip(y, rh):
        ax.text(0.62, yy, f"{r:.3f}", va="center", fontsize=6,
                color=INK if r > 1.01 else MUTED)
    ax.text(0.62, n + 0.2, "R-hat", fontsize=7, ha="left")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlim(-0.6, 0.75)
    edge = 0
    for g, ls in groups.items():
        if edge:
            ax.axhline(n - edge - 0.5, color=MUTED, lw=0.6, ls=":")
        edge += len(ls)
    ax.set_xlabel("chain mean − pooled mean, in pooled posterior sd")
    ax.legend(loc="lower left", fontsize=7, ncol=2)
    ax.set_title("Do the chains agree on each global?", fontsize=10)
    save(fig, out, "A3_globals_chains")


GROUP_TITLES = {"scalars": "Global scalars", "traversal": r"Traversal: mean $q_0$ ($b_k$) and mode $q_1$ ($a_k$)",
                "turning mean": r"Turning mean $\Psi_0$ ($d_k$)",
                "turning mode": r"Turning mode $\Psi_1$ ($c_k$)"}


def all_figures(run: Run, out):
    tab, groups = table(run)
    for g, labels in groups.items():
        corner(run, tab, labels, out, "A3_corner_" + g.replace(" ", "_"),
               GROUP_TITLES.get(g, g))
    correlation(tab, groups, out)
    chains(run, tab, groups, out)
