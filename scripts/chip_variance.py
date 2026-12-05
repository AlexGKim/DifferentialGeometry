"""Variance components of same-night pairs: per exposure, and per group.

    conda run -n dgsn python scripts/multifield_pairs.py --out runs/multifield
    conda run -n dgsn python scripts/chip_variance.py --pairs runs/multifield/pairs.csv

Two epochs of one object and band taken within 72 minutes see the same
supernova, so the model curve cancels in their difference d = f1 - f2 and
what is left is measurement.  Three terms are fitted to it, per band, by
maximising the Gaussian likelihood of the pairs:

  * sigma_m, a fractional excess on each exposure: 2 sigma_m^2 fbar^2 on the
    diagonal (both members contribute);
  * sigma_c, a fractional scale shared by every epoch of a (band, field,
    rcid) group -- the reference image's calibration: across a cross-group
    block it adds 2 sigma_c^2 fbar_k fbar_l to every element, correlating all
    the pairs of one (object, band, group pair);
  * sigma_a, an additive offset shared by a group: 2 sigma_a^2 to every
    element of a cross-group block.

Pairs are made disjoint (nearest first, each exposure used once) so the only
correlations are the ones modelled.  Each (object, band, group pair) is one
block with its full covariance.  Reported: the four nested fits and their
likelihood ratios.  These are the numbers Eq. (chip) of model-definition.tex
cites.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def disjoint(p: pd.DataFrame) -> pd.DataFrame:
    p = p.copy()
    p["k1"] = p.ztfname + p.band + p.f1.round(4).astype(str)
    p["k2"] = p.ztfname + p.band + p.f2.round(4).astype(str)
    p = p.sort_values("dt_min")
    used, keep = set(), []
    for a, b in zip(p.k1.values, p.k2.values):
        ok = a not in used and b not in used
        keep.append(ok)
        if ok:
            used.update((a, b))
    return p[np.array(keep)]


def blocks(q: pd.DataFrame, band: str):
    return [(g.d.values, g.s.values, g.fbar.values, bool(g.cross.iloc[0]))
            for _, g in q[q.band == band].groupby(["ztfname", "g1", "g2"])]


def nll(th, B, use_c, use_a):
    sm = np.exp(th[0])
    sc = np.exp(th[1]) if use_c else 0.0
    sa = np.exp(th[2]) if use_a else 0.0
    t = 0.0
    for d, s, f, cross in B:
        C = np.diag(s ** 2 + 2 * sm ** 2 * f ** 2)
        if cross:
            C = C + 2 * sc ** 2 * np.outer(f, f) + 2 * sa ** 2
        L = np.linalg.cholesky(C)
        z = np.linalg.solve(L, d)
        t += 0.5 * z @ z + np.log(np.diag(L)).sum()
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="runs/multifield/pairs.csv")
    args = ap.parse_args()
    q = disjoint(pd.read_csv(args.pairs))
    print(f"disjoint pairs: {len(q)} ({int(q.cross.sum())} cross-group, "
          f"{int((~q.cross).sum())} same-group)")
    for band in ("ztfg", "ztfr"):
        B = blocks(q, band)
        print(f"\n{band}: {len(B)} blocks, {sum(len(b[0]) for b in B)} pairs")
        res = {}
        for name, uc, ua in (("m", False, False), ("m+a", False, True),
                             ("m+c", True, False), ("m+c+a", True, True)):
            r = minimize(nll, np.log([0.015, 0.02, 300]), args=(B, uc, ua),
                         method="Nelder-Mead",
                         options=dict(xatol=1e-4, fatol=1e-3, maxiter=4000))
            res[name] = r.fun
            line = f"  {name:6s} -lnL {r.fun:10.1f}  sigma_m {np.exp(r.x[0]):.4f}"
            if uc:
                line += f"  sigma_c {np.exp(r.x[1]):.4f} ({1085.7 * np.exp(r.x[1]):.0f} mmag)"
            if ua:
                line += f"  sigma_a {np.exp(r.x[2]):.0f}"
            print(line)
        print(f"  2 dlnL: c {2 * (res['m'] - res['m+c']):.1f}, a {2 * (res['m'] - res['m+a']):.1f}, "
              f"c given a {2 * (res['m+a'] - res['m+c+a']):.1f}, "
              f"a given c {2 * (res['m+c'] - res['m+c+a']):.1f}")


if __name__ == "__main__":
    main()
