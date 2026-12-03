"""Figures of a finished hierarchical fit, from its run directory alone.

    python scripts/viz_fit.py --run runs/xgq-R-k812-n60 --variant rot_xgq
    python scripts/viz_fit.py --run runs/X --variant rot_xgq --only A B --focus 14
    python scripts/viz_fit.py --run runs/X --variant rot_xgq \\
        --names-table data/raw/ztfsniadr2_lite/tables/snia_data.csv

Writes into <run>/figs (or --out) and an index.md that lists every figure,
marks paper candidates, and records the run's headline diagnostics.

  A  convergence: traces and rank plots of the globals (A1), R-hat and ESS of
     every quantity (A2), the globals by group -- a ChainConsumer corner each for
     scalars, traversal, turning mean and turning mode, one correlation map of
     all of them, and per-chain means against the pooled sd (A3) -- and a page per
     focus object (A4) for posteriors with more than one solution;
  B  the shared model: track in the magnitude plane (B5), turning (B6),
     traversal (B7), mean light curves and modes (B8), the CMAGIC view (B9);
  C  per object: gallery of all fits (C10, multi-page PDF) and a showcase,
     standardised residuals by phase and arclength (C11), chi2 and floors (C12);
  D  per-object parameters pairwise (D13), against catalogue SALT2 x1 and c
     downstream (D13b, needs --names-table), and width against coverage (D14).

The forward map is evaluated by the variant's fixed_param program
(stan/viz_rot.stan for the rotated programs) at stored draws; nothing of the
model is evaluated in Python.  Any sampler's output can be drawn if it leaves
data.json and either CmdStan CSVs or a draws file with rot_xgq's column names
(see src/dgsn/viz/run.py).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dgsn.viz import run as R, variants as V  # noqa: E402
from dgsn.viz import diagnostics as A, population as B, objects as C  # noqa: E402
from dgsn.viz import globals_ as G  # noqa: E402
from dgsn.viz.style import setup  # noqa: E402

PAPER = {"B5_track", "B6_turning", "B7_traversal", "B8_mean_lightcurves", "B9_cmagic",
         "C10_showcase", "C11_residuals", "D13_object_params", "D13b_vs_salt2"}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--variant", default="rot_xgq")
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", nargs="*", default=["A", "B", "C", "D"])
    ap.add_argument("--focus", nargs="*", type=int, default=None,
                    help="objects for A4 (default: the 3 with worst per-object R-hat)")
    ap.add_argument("--showcase", nargs="*", type=int, default=None)
    ap.add_argument("--names-table", default=None,
                    help="DR2 snia_data.csv: names by redshift match, and SALT2 for D13b")
    ap.add_argument("--chains", nargs="*", type=int, default=None)
    ap.add_argument("--n-draws", type=int, default=200)
    args = ap.parse_args()

    setup()
    t0 = time.time()
    run = R.load(args.run, args.names_table, chains=set(args.chains) if args.chains else None)
    v = V.get(args.variant)
    out = Path(args.out) if args.out else Path(args.run) / "figs"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{run.path}: {len(run.draws)} draws, chains {run.chains}, "
          f"N_sn {run.n_sn}, Kpsi {run.data['Kpsi']}, Kq {run.data['Kq']}")
    notes = []

    tab = C.summaries(run, v.locals_)
    tab.to_csv(out / "object_summary.csv", index=False)
    worst = tab[[s + "_rhat" for s in v.locals_]].max(axis=1)
    focus = args.focus or [int(k) for k in tab.obj[np.argsort(-worst.to_numpy())[:3]]]

    if "A" in args.only:
        dt = A.table(run)
        dt.to_csv(out / "diagnostics.csv", index=False)
        A.traces(run, v.globals_, out, title=f"{run.path.name}: global quantities")
        A.rhat_ess(run, dt, out)
        G.all_figures(run, out)
        for i in focus:
            C.focus(run, v, out, i)
        ss = A.sampler_summary(run)
        notes.append("## Run\n\n" + (ss.to_markdown(index=False) if len(ss) else "(no sampler columns)"))
        notes.append(f"Max R-hat {dt.rhat.max():.3f} ({dt.name[0]}); "
                     f"{(dt.rhat > 1.01).sum()} of {len(dt)} quantities above 1.01; "
                     f"min bulk ESS {dt.ess_bulk.min():.0f}, min tail ESS {dt.ess_tail.min():.0f}.")
        notes.append("Worst 10 by R-hat:\n\n" + dt.head(10)[["name", "mean", "sd", "rhat",
                                                            "ess_bulk", "ess_tail"]]
                     .to_markdown(index=False, floatfmt=".3f"))
    if "B" in args.only:
        pop = B.Population(run, v, n_draws=args.n_draws)
        pop.track(out)
        pop.turning(out)
        pop.traversal(out)
        pop.lightcurves(out)
        zmed, zall = pop.cmagic(out)
        notes.append("Zeros of kappa after peak, mean object (median curve, rest-frame days): "
                     + ", ".join(f"{z:+.1f}" for z in zmed) + ".")
    if "C" in args.only:
        C.gallery(run, v, out)
        if args.showcase:
            show = args.showcase
        else:
            n = tab.n_g + tab.n_r
            order = np.argsort(n.to_numpy())
            show = [int(tab.obj[order[int(q * (len(order) - 1))]]) for q in (0.9, 0.5, 0.1)]
            show += [f for f in focus[:1] if f not in show]
        C.showcase(run, v, out, show)
        C.residuals(run, v, out)
        C.chi2(run, out)
    if "D" in args.only:
        C.params(tab, out)
        if args.names_table and run.names:
            C.salt_compare(tab, pd.read_csv(args.names_table, comment="#"), out)
        C.width_vs_coverage(tab, out)

    lines = [f"# Figures of `{run.path.name}` ({args.variant})", "",
             f"{len(run.draws)} post-warmup draws, chains {run.chains}; "
             f"N_sn = {run.n_sn}, Kpsi = {run.data['Kpsi']}, Kq = {run.data['Kq']}. "
             f"Focus objects: {focus}. Made by `scripts/viz_fit.py` in {time.time()-t0:.0f} s.",
             "", "★ = paper candidate (PDF written too).", ""]
    for p in sorted(out.glob("*.png")) + sorted(out.glob("*.pdf")):
        if p.suffix == ".pdf" and p.with_suffix(".png").exists():
            continue
        star = "★ " if p.stem in PAPER else ""
        lines.append(f"- {star}[{p.name}]({p.name})")
    lines += [""] + notes
    (out / "index.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out / 'index.md'}")


if __name__ == "__main__":
    main()
