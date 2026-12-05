"""Variance components of same-night pairs: per exposure, per chip scale, per chip offset.

Reads the ``pairs.csv`` that ``scripts/multifield_pairs.py`` writes.  A pair
under 72 min apart sees the same supernova, so the model curve cancels in
d = f1 - f2 and what is left is measurement.  Pairs are thinned to disjoint ones
(no exposure used twice, greedily in time order per object and band), then
grouped into blocks, one per (object, band, group pair).  Within a block

    Var(d_j)      = s_j^2 + 2 sm^2 fbar_j^2 + [cross] (2 sc^2 fbar_j^2 + 2 sa^2)
    Cov(d_j, d_l) =                           [cross] (2 sc^2 fbar_j fbar_l + 2 sa^2)

with sm a fractional excess on each exposure, sc a fractional scale per group
(zero point) and sa an additive offset per group in flux units; the factor 2
because d differences two independent groups.  The Gaussian likelihood is
maximised per band for four nestings (sm; sm + sa; sm + sc; all three) and
2 dlnL is reported against sm alone.  These widths are what
``dgsn.stan.chip_groups`` carries as ``ZP_SD`` and ``OFF_SD``.

    python scripts/multifield_varcomp.py --pairs runs/multifield/pairs.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def disjoint(p: pd.DataFrame) -> pd.DataFrame:
    keep = []
    for _, q in p.sort_values("phase").groupby(["ztfname", "band"]):
        used = set()
        for i, r in q.iterrows():
            a, b = (r.f1, r.e1), (r.f2, r.e2)
            if a in used or b in used:
                continue
            used.update((a, b))
            keep.append(i)
    return p.loc[keep]


def blocks(p: pd.DataFrame):
    out = []
    for _, q in p.groupby(["ztfname", "band", "g1", "g2"]):
        out.append((q.d.to_numpy(), q.s.to_numpy(), q.fbar.to_numpy(), bool(q.cross.iat[0])))
    return out


def nll(theta, B, use_c, use_a):
    sm, sc, sa = np.exp(theta[0]), (np.exp(theta[1]) if use_c else 0.0), (np.exp(theta[2]) if use_a else 0.0)
    tot = 0.0
    for d, s, f, cross in B:
        C = np.diag(s ** 2 + 2 * sm ** 2 * f ** 2)
        if cross:
            C = C + 2 * sc ** 2 * np.outer(f, f) + 2 * sa ** 2
        L = np.linalg.cholesky(C)
        y = np.linalg.solve(L, d)
        tot += 0.5 * y @ y + np.log(np.diag(L)).sum()
    return tot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path, default=Path("runs/multifield/pairs.csv"))
    a = ap.parse_args()
    p = pd.read_csv(a.pairs)
    p = disjoint(p)
    print(f"disjoint pairs: {len(p)} ({int(p.cross.sum())} cross-group, {int((~p.cross).sum())} within)")
    models = {"sm": (False, False), "sm+sa": (False, True), "sm+sc": (True, False), "all": (True, True)}
    for band, q in p.groupby("band"):
        B = blocks(q)
        res = {}
        for name, (uc, ua) in models.items():
            x0 = np.log([0.02, 0.02, 500.0])
            r = minimize(nll, x0, args=(B, uc, ua), method="Nelder-Mead",
                         options=dict(xatol=1e-4, fatol=1e-4, maxiter=4000))
            res[name] = (r.fun, np.exp(r.x))
        base = res["sm"][0]
        print(f"\n{band}: {len(B)} blocks, {len(q)} pairs")
        for name, (uc, ua) in models.items():
            f, x = res[name]
            parts = [f"sm {x[0]:.4f}"] + ([f"sc {x[1]:.4f}"] if uc else []) + ([f"sa {x[2]:.0f}"] if ua else [])
            print(f"  {name:6s} 2dlnL {2 * (base - f):8.1f}   " + ", ".join(parts))
        print(f"  sc given sa: {2 * (res['sm+sa'][0] - res['all'][0]):.1f};  "
              f"sa given sc: {2 * (res['sm+sc'][0] - res['all'][0]):.1f}")


if __name__ == "__main__":
    main()
