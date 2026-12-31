"""Fit held-out supernovae out of sample, at stored draws of a training run.

    python scripts/oos_fit.py --train-run runs/xgq-R-k812-n60 --out runs/oos-xgq-R-k812-n60
    python scripts/oos_fit.py --train-run R --out O --names valid.txt     # any list of names
    python scripts/oos_fit.py --train-run R --out O --refit-train 1 14 30 # check: training objects

Without ``--names`` the held-out list is ``training_split()``'s validation set.
Each object's locals are sampled at ``--G`` training draws by stan/rot_oos.stan
(see src/dgsn/eval/oos.py for the three steps).  Objects are saved one by one
under <out>/objects/, so an interrupted run resumes where it stopped.

<out> is a run directory that scripts/viz_fit.py reads like any other:
data.json (the held-out epochs on the training run's grids, plus the training
epochs as anc_* for the traversal anchor), names.json, and draws.parquet with
rot_xgq's column names, one row per (chain, iteration, copy) and the copy's
training globals in the global columns.  oos_summary.csv lists per object what
the starts found and anything flagged.

``--refit-train`` takes objects (1-based) of the training run itself.  Their
out-of-sample posterior is not their training posterior --- their data helped
fix the globals there --- but it should be close at 60 objects, and a large
difference is a fault here rather than a finding.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dgsn.eval import oos  # noqa: E402
from dgsn.viz import run as R  # noqa: E402


def _jsonable(d: dict) -> dict:
    return {k: (np.asarray(v).tolist() if isinstance(v, (np.ndarray, list, tuple)) else
                (v.item() if isinstance(v, np.generic) else v)) for k, v in d.items()}


def heldout_epochs(names: list[str], train_data: dict) -> list[dict]:
    """The likelihood epoch set of each named object (src/dgsn/data/epochs.py)."""
    from dgsn.data.epochs import likelihood_epochs
    from dgsn.data.sample import analysis_sample
    sample = analysis_sample()
    missing = [n for n in names if n not in sample.index]
    if missing:
        raise SystemExit(f"not in the analysis sample: {missing}")
    out = []
    for n in names:
        row = sample.loc[n]
        out.append(likelihood_epochs(n, row.t0, row.redshift))
    return out


def train_epochs(idx: list[int], train_data: dict) -> list[dict]:
    out = []
    for i in idx:
        lo, hi = train_data["start"][i - 1] - 1, train_data["stop"][i - 1]
        g = lambda k: np.asarray(train_data[k][lo:hi])
        out.append(dict(dt=g("dt").astype(float), f=g("f").astype(float),
                        sig_f=g("sig_f").astype(float), band=g("band").astype(int),
                        z=float(train_data["z"][i - 1]),
                        m_bright=float(train_data["m_bright"][i - 1])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-run", required=True)
    ap.add_argument("--out", required=True)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--names", help="file with one held-out ZTF name per line")
    g.add_argument("--refit-train", nargs="+", type=int, help="training objects, 1-based")
    ap.add_argument("--G", type=int, default=40, help="training draws (copies)")
    ap.add_argument("--samples", type=int, default=10, help="main draws per chain per copy")
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--starts", type=int, default=12)
    ap.add_argument("--first", type=int, default=None, help="only the first n objects")
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--timeout", type=float, default=None,
                    help="seconds allowed for one object's main run; an object over it is listed in "
                         "objects/timed_out.txt and left out")
    ap.add_argument("--skip", nargs="*", default=[], help="names to leave for later (no fit, no assembly)")
    args = ap.parse_args()

    train = R.load(args.train_run)
    td = train.data
    rows = oos.pick_rows(train.draws, args.G, args.seed)
    out = Path(args.out)
    (out / "objects").mkdir(parents=True, exist_ok=True)

    if args.refit_train:
        idx = args.refit_train
        names = [f"train{i:03d}" for i in idx]
        eps = train_epochs(idx, td)
    else:
        if args.names:
            names = [l.split()[0] for l in Path(args.names).read_text().splitlines()
                     if l.strip() and not l.startswith("#")]
        else:
            from dgsn.data.sample import training_split
            names = training_split()[1]
        eps = heldout_epochs(names, td)
    if args.first:
        names, eps = names[:args.first], eps[:args.first]

    # The run directory's data dict: held-out epochs, the training run's constants.
    start, stop, pos = [], [], 1
    for e in eps:
        start.append(pos)
        stop.append(pos + len(e["dt"]) - 1)
        pos += len(e["dt"])
    data = {k: td[k] for k in oos.GRID_KEYS if k in td}
    data.update(oos.anchor_block(td))
    data.update({k: td.get(k, v) for k, v in oos.MODEL_KEYS.items()})
    data.update(N_sn=len(eps), N=pos - 1, start=start, stop=stop,
                dt=np.concatenate([e["dt"] for e in eps]), f=np.concatenate([e["f"] for e in eps]),
                sig_f=np.concatenate([e["sig_f"] for e in eps]),
                band=np.concatenate([e["band"] for e in eps]).astype(int),
                z=[float(e["z"]) for e in eps],
                m_bright=[float(e.get("m_bright", np.nan)) for e in eps],
                grainsize=1)
    (out / "data.json").write_text(json.dumps(_jsonable(data)))
    (out / "names.json").write_text(json.dumps(names))
    meta = dict(train_run=str(Path(args.train_run).resolve()), G=args.G, samples=args.samples,
                warmup=args.warmup, starts=args.starts, seed=args.seed,
                train_rows=[[int(train.draws.chain.iloc[r]), int(train.draws.draw.iloc[r])]
                            for r in rows])
    (out / "oos_meta.json").write_text(json.dumps(meta, indent=1))

    t_all = time.time()
    for i, (name, ep) in enumerate(zip(names, eps), start=1):
        path = out / "objects" / f"{i:03d}_{name}.npz"
        timed = (out / "objects" / "timed_out.txt")
        if path.exists() or name in args.skip or (
                timed.exists() and name in timed.read_text().split()):
            continue
        t0 = time.time()
        try:
            fit = oos.fit_object(name, ep, td, train.draws, rows, n_starts=args.starts,
                                 warmup=args.warmup, samples=args.samples, seed=args.seed + i,
                                 tmp=out / "tmp", timeout=args.timeout)
        except TimeoutError:
            with open(out / "objects" / "timed_out.txt", "a") as fh:
                fh.write(f"{i} {name} {time.time() - t0:.0f}\n")
            shutil.rmtree(out / "tmp", ignore_errors=True)
            print(f"[{i}/{len(names)}] {name}: main run over {args.timeout:.0f} s, left out", flush=True)
            continue
        oos.save_object(fit, path)
        shutil.rmtree(out / "tmp", ignore_errors=True)
        print(f"[{i}/{len(names)}] {name}: {time.time() - t0:.0f} s, worst-copy R-hat "
              f"{fit.main_rhat:.3f}" + ("; " + "; ".join(fit.flags) if fit.flags else ""),
              flush=True)

    # Objects left out (--skip, --timeout) are dropped from the assembled run:
    # its data.json and names.json are rewritten to the fitted objects, which
    # are renumbered in order, and oos_meta.json lists the rest.
    fitted = [i for i, name in enumerate(names, start=1)
              if (out / "objects" / f"{i:03d}_{name}.npz").exists()]
    if len(fitted) < len(names):
        left = [names[i - 1] for i in range(1, len(names) + 1) if i not in fitted]
        print(f"assembling {len(fitted)} of {len(names)} objects; left out: {' '.join(left)}")
        meta["left_out"] = left
        (out / "oos_meta.json").write_text(json.dumps(meta, indent=1))
        start, stop, pos = [], [], 1
        for i in fitted:
            n = len(eps[i - 1]["dt"])
            start.append(pos); stop.append(pos + n - 1); pos += n
        sub = [eps[i - 1] for i in fitted]
        data.update(N_sn=len(sub), N=pos - 1, start=start, stop=stop,
                    dt=np.concatenate([e["dt"] for e in sub]), f=np.concatenate([e["f"] for e in sub]),
                    sig_f=np.concatenate([e["sig_f"] for e in sub]),
                    band=np.concatenate([e["band"] for e in sub]).astype(int),
                    z=[float(e["z"]) for e in sub],
                    m_bright=[float(e.get("m_bright", np.nan)) for e in sub])
        (out / "data.json").write_text(json.dumps(_jsonable(data)))
        (out / "names.json").write_text(json.dumps([names[i - 1] for i in fitted]))
    objs, summ = [], []
    for k, i in enumerate(fitted, start=1):
        name = names[i - 1]
        o, smp, m = oos.load_object(out / "objects" / f"{i:03d}_{name}.npz")
        objs.append((name, o))
        opt = pd.DataFrame(m["optima"])
        summ.append(dict(obj=k, fit_index=i, name=name, n_epochs=len(eps[i - 1]["dt"]),
                         main_rhat=m["main_rhat"],
                         main_div=int(smp["divergent__"].sum()),
                         mean_leapfrog=float(smp["n_leapfrog__"].mean()),
                         n_optima=len(opt), best_kept_lp=opt.lp[opt.kept].max(),
                         best_escaped_lp=opt.lp[~opt.kept].max() if (~opt.kept).any() else np.nan,
                         flags=" | ".join(m["flags"])))
    pd.DataFrame(summ).to_csv(out / "oos_summary.csv", index=False)
    draws = oos.assemble(objs, train.draws, rows, [s - 1 for s in start])
    draws.to_parquet(out / "draws.parquet")
    print(f"wrote {out / 'draws.parquet'}: {len(draws)} rows x {draws.shape[1]} columns; "
          f"{len(names)} objects in {time.time() - t_all:.0f} s")


if __name__ == "__main__":
    main()
