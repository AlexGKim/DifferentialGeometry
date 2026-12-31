"""CMAGIC standardisation of an out-of-sample run: g at a fiducial colour.

    python scripts/oos_cmagic.py --run runs/oos-kc12-mix-chip-n60 \\
        --table data/raw/ztfsniadr2_lite/tables/snia_data.csv --cref 0.2 0.4 0.6 0.8

For each draw (copy of the globals x local draw), each object's model g and r
are evaluated on a rest-frame phase grid through stan/viz_rot.stan.  Its
colour curve is de-reddened for the Milky Way, c0(p) = g(p) - r(p) - (R_g - R_r) E,
and on the post-peak branch (--branch, default 0 to 30 d) the first phase where
c0(p) = cref is found.  The fiducial magnitude is

    M_g(cref) = g(p_cref) - mu(z) - R_g E,

so each object is compared at the same intrinsic g - r rather than the same
phase.  Standardised then as in oos_dispersion.py (ML, per copy, median over
copies), with the reference-chip zero-point error and peculiar velocities in
each object's budget.  Covariates: none; the CMAGIC slope (the track's own
dM/dc0 at cref, per object); x_s, x_p; and colour at peak (colr0) added back.

Objects whose post-peak colour curve does not reach cref in every draw are left
out of that cref, and the count is reported.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oos_dispersion import C_KMS, R, evaluate, ml_sigma  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--cref", nargs="+", type=float, default=[0.2, 0.4, 0.6, 0.8])
    ap.add_argument("--branch", nargs=2, type=float, default=[0.0, 30.0])
    ap.add_argument("--mode", choices=["crossing", "line"], default="line",
                    help="line (CMAGIC as published): least-squares line g = B + beta (c0 - cref) "
                         "fitted to the model curve over --window rest-frame days, evaluated at cref "
                         "(extrapolated if the object never reaches it); crossing: the curve's own "
                         "first crossing of cref on --branch")
    ap.add_argument("--window", nargs=2, type=float, default=[8.0, 26.0])
    ap.add_argument("--R-g", type=float, default=3.16, help="A_g / E(B-V)_SFD")
    ap.add_argument("--R-gr", type=float, default=1.03, help="(A_g - A_r) / E(B-V)_SFD")
    ap.add_argument("--vpec", type=float, default=250.0)
    ap.add_argument("--per-copy", type=int, default=10)
    ap.add_argument("--omega-m", type=float, default=0.3)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--tag", default="cmagic")
    args = ap.parse_args()

    from astropy.cosmology import FlatLambdaCDM
    from dgsn.viz import variants as V
    run = R.load(args.run)
    names = run.names
    tab = pd.read_csv(args.table, comment="#").set_index("ztfname")
    out = Path(args.run) / f"dispersion-{args.tag}"
    out.mkdir(exist_ok=True)

    key = run.draws.train_chain.astype(str) + ":" + run.draws.train_draw.astype(str)
    copies = {k: np.flatnonzero(key.to_numpy() == k) for k in pd.unique(key)}
    rng = np.random.default_rng(0)
    use = [rng.choice(idx, min(args.per_copy, len(idx)), replace=False) for idx in copies.values()]
    rows = np.concatenate(use)
    cid = np.concatenate([np.full(len(v), j) for j, v in enumerate(use)])
    nc = len(use)

    keep = [i for i, n in enumerate(names, start=1) if n not in set(args.exclude)]
    zz = np.array([tab.loc[names[i - 1], "redshift"] for i in keep])
    ebv = np.array([tab.loc[names[i - 1], "mwebv"] for i in keep])
    mu = FlatLambdaCDM(H0=70, Om0=args.omega_m).distmod(zz).value
    Rg, Rgr = args.R_g, args.R_gr
    lo, hi = args.branch if args.mode == "crossing" else args.window
    P = np.arange(lo - 2, hi + 2.01, 0.25)
    br = (P >= lo) & (P <= hi)

    n, r = len(keep), len(rows)
    Mc = {c: np.full((n, r), np.nan) for c in args.cref}
    Sl = {c: np.full((n, r), np.nan) for c in args.cref}
    Ph = {c: np.full((n, r), np.nan) for c in args.cref}
    for a, i in enumerate(keep):
        inp = V.get("rot_xgq").object_inputs(run, rows, i)
        o = evaluate("viz_rot", run.data, inp, P)
        g = o["mag_g"][:, br]
        c0 = g - o["mag_r"][:, br] - Rgr * ebv[a]
        pb = P[br]
        if args.mode == "line":
            cc = c0 - c0.mean(1, keepdims=True)
            beta = (cc * (g - g.mean(1, keepdims=True))).sum(1) / (cc ** 2).sum(1)
            for c in args.cref:
                B = g.mean(1) + beta * (c - c0.mean(1))
                Mc[c][a] = B - mu[a] - Rg * ebv[a]
                Sl[c][a] = beta
                Ph[c][a] = np.array([np.interp(c, ck, pb) if ck[0] <= c <= ck[-1] else np.nan
                                     for ck in np.sort(c0, 1)])
            if a % 20 == 0:
                print(a, flush=True)
            continue
        for c in args.cref:
            for k in range(r):
                s = np.flatnonzero((c0[k, :-1] - c) * (c0[k, 1:] - c) <= 0)
                if not len(s):
                    continue
                j = s[0]
                t = (c - c0[k, j]) / (c0[k, j + 1] - c0[k, j])
                Mc[c][a, k] = g[k, j] + t * (g[k, j + 1] - g[k, j]) - mu[a] - Rg * ebv[a]
                Ph[c][a, k] = pb[j] + t * (pb[j + 1] - pb[j])
                Sl[c][a, k] = (g[k, j + 1] - g[k, j]) / (c0[k, j + 1] - c0[k, j])
        if a % 20 == 0:
            print(a, flush=True)

    s_ref = 2.5 / np.log(10) * np.asarray(run.data.get("zp_sd", [0.0, 0.0]), float)
    spv2_all = (5 / np.log(10) * args.vpec / (C_KMS * zz)) ** 2
    col = np.array([run.draws[f"colr.{i}"].to_numpy()[rows] for i in keep]) - Rgr * ebv[:, None]
    xs = np.array([run.draws[f"x_s_tot.{i}"].to_numpy()[rows] for i in keep])
    xp = np.array([run.draws[f"x_p_rel.{i}"].to_numpy()[rows] for i in keep])
    res = []
    for c in args.cref:
        ok = np.all(np.isfinite(Mc[c]), 1)
        M = Mc[c][ok]
        sets = {"none": [], "cmagic slope": [Sl[c][ok]], "x_s, x_p": [xs[ok], xp[ok]],
                "colour at peak": [col[ok]], "colour at peak, x_s, x_p": [col[ok], xs[ok], xp[ok]],
                "colour at peak, slope, x_s, x_p": [col[ok], Sl[c][ok], xs[ok], xp[ok]]}
        for label, X in sets.items():
            sig = []
            for j in range(nc):
                sel = cid == j
                Y = np.stack([M[:, sel]] + [x[:, sel] for x in X], axis=2)
                # the reference chip's zero point: g moves g(p) and, through c0 = cref,
                # the phase read; a fixed-colour read is set by the g - r difference, so
                # each band's zero-point error moves M by the local slope (g) or slope (r)
                slope = np.nanmedian(Sl[c][ok][:, sel], 1)
                vg = np.zeros(Y.shape[2]); vr = np.zeros(Y.shape[2])
                ex = np.zeros((ok.sum(), Y.shape[2], Y.shape[2]))
                for a in range(ok.sum()):
                    vg[:] = 0; vr[:] = 0
                    vg[0] = s_ref[0] * (1 - slope[a]); vr[0] = s_ref[1] * slope[a]
                    if X and label.startswith("colour"):
                        vg[1] = s_ref[0]; vr[1] = -s_ref[1]
                    ex[a] = np.outer(vg, vg) + np.outer(vr, vr)
                sig.append(ml_sigma(Y, spv2_all[ok], ex))
            sg = np.array([q[1] for q in sig]); es = np.array([q[2] for q in sig])
            be = np.array([q[3] for q in sig]) if X else np.zeros((len(sig), 0))
            res.append(dict(mode=args.mode, cref=c, standardised=label, n_obj=int(ok.sum()),
                            median_phase=float(np.nanmedian(Ph[c][ok])),
                            median_slope=float(np.nanmedian(Sl[c][ok])),
                            sigma_int=np.median(sg), sigma_err_stat=np.median(es),
                            sigma_spread_globals=np.std(sg),
                            beta=" ".join(f"{v:+.3f}" for v in np.median(be, 0))))
    res = pd.DataFrame(res)
    res.to_csv(out / "sigma_int.csv", index=False)
    np.savez_compressed(out / "fiducial.npz", names=np.array([names[i - 1] for i in keep]),
                        rows=rows, cid=cid, **{f"M_{c}": Mc[c] for c in args.cref},
                        **{f"phase_{c}": Ph[c] for c in args.cref},
                        **{f"slope_{c}": Sl[c] for c in args.cref})
    (out / "meta.json").write_text(json.dumps(vars(args), indent=1))
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
