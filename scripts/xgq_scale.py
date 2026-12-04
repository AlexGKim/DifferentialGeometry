"""Carry a rot_xgq run to a larger sample: data, starts and metric, gated.

    conda run -n dgsn python scripts/xgq_scale.py --n-per-fifth 24
    conda run -n dgsn python scripts/xgq_scale.py --train
    conda run -n dgsn python scripts/xgq_scale.py --train --time

Builds a run directory and launches nothing.  The source is a rot_xgq run on
``stage3_sample(12)`` (default runs/xgq-kc8-k812-n60); the target is either
``stage3_sample(n)`` -- which contains the source's sixty, the per-fifth
shuffle being the same whatever n -- or the full training sample of
``training_split`` (442).

The data.  ``build(names, 12, 8, rot=True, k_c=Kc)`` plus qbar_on, qbar_npan,
the recipe of docs/kc-ladder-handoff.md.  The recipe is first applied to the
source's own sixty and must reproduce its data.json key by key, or nothing
built from it is the same model on more objects.

The starts.  Chain c starts from the source's chain c at its latest draw.
Each carried object keeps its light curve exactly; three things move under
it and each is undone:

  * the anchor.  With qbar_on = 1, A = P0v + Qbar and Qbar is a mean over
    the sample's epochs, so A moves with the sample.  The rate is
    x_s_tot - A . qc + (P(v) . qc) with qc = b + x_p a (arclength_a), so the
    object keeps its curve when x_s_tot absorbs (A_new - A_old) . qc;
  * the norm of a.  a = at / ||at||_Gvq and Gvq is taken about A, so the
    same z_a gives a_new = a_old / sqrt(a_old' Gvq_new a_old); x_p is scaled
    by that square root so that x_p a, and so qc, is unchanged;
  * the gauges.  x_p, x_psi, x_s, c_dev and d_dev sum to zero over the
    sample, so each is re-centred over the target and the mean folded back
    through its partner: b_til += <x_p> a, d_til += <x_psi> (c_0, c),
    b_0 += <x_s_tot> sqrt(vhi - vlo), c_bar += <colr>, mu_delta += <Delta>.
    Each of these leaves qc, alpha = d_0 + x_psi c_0, x_s_tot, colr and
    delta_t of every object unchanged.

A and Gvq are computed by stan/anchor_probe.stan, Python evaluating no basis.
An object new to the sample starts at the carried population's centre --
x_p = x_psi = 0, x_s and Delta at the population mean -- with m_peak and colr
from its SALT2 fit (model-definition.tex Section 5's initialisation).

The gate: per carried object, ll_sn at the start in the target data equals
ll_sn at the source draw in the source data.  The source draw is the CSV's
six-figure row, re-centred so its sum-to-zero blocks sum to zero, and that
same point is what both sides are evaluated at, so the comparison is exact
up to the program's own round-off.

The metric.  Chain c's adapted diagonal from its CSV header, in rot_xgq's
unconstrained order (w_coef, m_peak, c_bar, c_dev, b_0, x_s, x_p_dev,
x_psi_dev, mu_delta, d_dev, sigma_b).  Shared entries transfer; m_peak's are
carried by object name and padded with the block median; the sum-to-zero
blocks have N - 1 coordinates that are not objects, so they are the block
median throughout, as metric_from_run in stage3_hier.py pads.  Adaptation
stays on: data-pinned directions tighten as the sample grows, so this is a
start and not a fixed metric.

``--time`` measures seconds per gradient at the target, single-threaded and
at STAN_NUM_THREADS=3, by static HMC: 20 draws of 10 leapfrogs at a step too
small to reject, so 200 gradients, minus a zero-draw run for the fixed cost.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from dgsn.data.sample import analysis_sample, stage3_sample, training_split
from dgsn.salt.tracks import per_sn_start
from dgsn.stan.hier_data import build
from dgsn.stan.run import fixed_param
from dgsn.stan.rot_defaults import with_rot_defaults

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "stan" / "rot_xgq"
PER_SN = ("m_peak", "c_dev", "x_s", "x_p_dev", "x_psi_dev", "d_dev")
STZ = ("c_dev", "x_s", "x_p_dev", "x_psi_dev", "d_dev")


def rel(p: Path) -> str:
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def rung_data(names, kc):
    d = build(list(names), 12, 8, rot=True, k_c=kc)
    d.update(qbar_on=1, qbar_npan=4)
    d = with_rot_defaults(d)
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()}


def same(a, b):
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return np.shape(a) == np.shape(b) and np.array_equal(np.asarray(a), np.asarray(b))
    return a == b


def vec(row, name):
    cols = [c for c in row.index if c.split(".")[0] == name and "." in c]
    return np.array([row[c] for c in cols], dtype=float)


def gq(data_path: Path, init: dict, tmp: Path, tag: str) -> pd.Series:
    """rot_xgq's transformed parameters and generated quantities at a point.
    The executable is run directly: the chains in flight use it, and going
    through cmdstanpy would offer to rebuild it."""
    ij = tmp / f"{tag}.json"
    ij.write_text(json.dumps(init))
    out = tmp / f"{tag}.csv"
    subprocess.run([str(EXE), "sample", "algorithm=fixed_param", "num_samples=1",
                    "num_warmup=0", "data", f"file={data_path}", f"init={ij}",
                    "output", f"file={out}", "sig_figs=18"],
                   check=True, capture_output=True)
    return pd.read_csv(out, comment="#").iloc[0]


def probe(data: dict):
    g = fixed_param("anchor_probe", data)
    return (np.ravel(np.asarray(g["anchor"], dtype=float)),
            np.asarray(g["gram_vq"], dtype=float),
            float(np.ravel(g["v_span"])[0]))


def metric_row(csv: Path):
    lines = csv.read_text().splitlines()
    i = next((j for j, l in enumerate(lines) if "Diagonal elements" in l), None)
    if i is None:
        sys.exit(f"{csv} has no adapted metric: it has not finished warmup")
    step = float(next(l for l in lines[:i] if "Step size" in l).split("=")[1])
    return np.array([float(x) for x in lines[i + 1].lstrip("# ").split(",")]), step


def layout(n_w, n_sn):
    return [("w_coef", n_w), ("m_peak", n_sn), ("c_bar", 1), ("c_dev", n_sn - 1),
            ("b_0", 1), ("x_s", n_sn - 1), ("x_p_dev", n_sn - 1),
            ("x_psi_dev", n_sn - 1), ("mu_delta", 1), ("d_dev", n_sn - 1),
            ("sigma_b", 2)]


def carry_metric(m, n_w, src_names, names):
    blocks, o = {}, 0
    for nm, n in layout(n_w, len(src_names)):
        blocks[nm] = m[o:o + n]; o += n
    if o != len(m):
        sys.exit(f"metric has {len(m)} entries, layout sums to {o}: block list is wrong")
    pos = {nm: i for i, nm in enumerate(src_names)}
    out = []
    for nm, n in layout(n_w, len(names)):
        b = blocks[nm]
        if nm == "m_peak":
            med = np.median(b)
            out.append(np.array([b[pos[x]] if x in pos else med for x in names]))
        elif nm in STZ:
            out.append(np.full(n, np.median(b)))
        else:
            out.append(b)
    return np.concatenate(out)


def time_gradients(data_path: Path, init_path: Path, threads: int, tmp: Path) -> float:
    def run(n):
        env = dict(os.environ, STAN_NUM_THREADS=str(threads))
        t = time.perf_counter()
        subprocess.run([str(EXE), "sample", f"num_samples={n}", "num_warmup=0",
                        "adapt", "engaged=0", "algorithm=hmc", "engine=static",
                        "int_time=1e-6", "stepsize=1e-7", f"num_threads={threads}",
                        "data", f"file={data_path}", f"init={init_path}",
                        "output", f"file={tmp / f't{threads}-{n}.csv'}"],
                       check=True, capture_output=True, env=env)
        return time.perf_counter() - t
    fixed = run(0)
    return (run(20) - fixed) / 200.0


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--n-per-fifth", type=int)
    g.add_argument("--train", action="store_true")
    ap.add_argument("--src", default="runs/xgq-kc8-k812-n60")
    ap.add_argument("--seed", default=None,
                    help="JSON from jax/export_seed.py: a source run sampled outside CmdStan "
                         "(points, metrics, R and likelihood keys); replaces --src")
    ap.add_argument("--out", default=None)
    ap.add_argument("--time", action="store_true", help="also time a gradient at the target")
    args = ap.parse_args()

    src_names = list(stage3_sample(n_per_fifth=12))
    seed = None
    if args.seed:
        # a source sampled by the JAX port: the data are rebuilt by the recipe and
        # must reproduce the source's fluxes, which the seed carries as checksums
        seed = json.loads((ROOT / args.seed).read_text())
        kc = int(seed["data_keys"]["Kc"])
        sdat = rung_data(src_names, kc)
        for k, v in seed["data_keys"].items():
            sdat[k] = v
        for k, v in seed["checksums"].items():
            got = float(np.sum(np.asarray(sdat[k], dtype=float)))
            if abs(got - v) > 1e-9 * max(1.0, abs(v)):
                sys.exit(f"the recipe does not reproduce the seed's {k}: sum {got!r} against {v!r}")
        src = ROOT / "runs" / (Path(args.seed).stem + "-src")
        src.mkdir(parents=True, exist_ok=True)
        (src / "data.json").write_text(json.dumps(sdat))
        print(f"recipe reproduces the seed's data (checksums {sorted(seed['checksums'])}); "
              f"Kc {kc}, mix_eps {sdat['mix_eps']}, xpsi_box {sdat['xpsi_box']}")
    else:
        src = ROOT / args.src
        sdat = with_rot_defaults(json.loads((src / "data.json").read_text()))
        kc = int(sdat["Kc"])
        again = rung_data(src_names, kc)
        bad = [k for k in set(sdat) | set(again) if not same(sdat.get(k), again.get(k))]
        if bad:
            sys.exit(f"the recipe does not reproduce {src}/data.json: {sorted(bad)}")
        print(f"recipe reproduces {src.name}/data.json key by key ({len(sdat)} keys)")
    # the slices below act on the unrotated coefficients w = R w_coef; the target
    # keeps the source's R, the likelihood keys and the x_psi wall
    Rm = np.asarray(sdat["R"], dtype=float)

    if args.train:
        names, tag = training_split()[0], "train"
    else:
        names, tag = list(stage3_sample(n_per_fifth=args.n_per_fifth)), f"{args.n_per_fifth}pf"
    missing = [x for x in src_names if x not in names]
    if missing:
        sys.exit(f"{len(missing)} source objects are not in the target sample")
    pos = {x: i for i, x in enumerate(src_names)}
    new = [x for x in names if x not in pos]
    out = ROOT / (args.out or f"runs/xgq-{tag}-k812-n{len(names)}")
    out.mkdir(parents=True, exist_ok=False)
    tdat = rung_data(names, kc)
    for k in ("R", "mix_eps", "mix_k", "xpsi_box"):
        tdat[k] = sdat[k]
    (out / "data.json").write_text(json.dumps(tdat))
    print(f"target: {len(names)} objects ({len(src_names)} carried, {len(new)} new), "
          f"N = {tdat['N']} epochs against {sdat['N']}; wrote {rel(out)}")

    A_o, _, span = probe(sdat)
    A_n, G_n, span_n = probe(tdat)
    assert span == span_n
    rs = np.sqrt(span)
    sample = analysis_sample()
    salt = {x: per_sn_start(sample.loc[x]) for x in new}
    n_a, n_b, n_c = sdat["Ka"] - 1, sdat["Kq"] - 1, sdat["Kc"]
    ib, idd = slice(n_a, n_a + n_b), slice(n_a + n_b + n_c, None)
    print(f"anchor moves by {np.abs(A_n - A_o).max():.3e} (max over {len(A_o)} entries)")

    ok = True
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        for c in (1, 2, 3, 4):
            if seed is None:
                csv = src / f"rot_xgq-{c}.csv"
                df = pd.read_csv(csv, comment="#")
                row, n_draw = df.iloc[-1], len(df)
                del df
            else:
                ch = seed["chains"][c - 1]
                row = pd.Series({f"{k}.{i + 1}": x for k, v in ch["point"].items()
                                 for i, x in enumerate(np.atleast_1d(v))})
                for k in ("c_bar", "b_0", "mu_delta"):
                    row[k] = float(np.ravel(ch["point"][k])[0])
                n_draw = ch["draw"]
            # the source point, sum-to-zero blocks re-centred against the
            # six-figure rounding
            p = {"w_coef": vec(row, "w_coef"), "c_bar": row["c_bar"], "b_0": row["b_0"],
                 "mu_delta": row["mu_delta"], "sigma_b": vec(row, "sigma_b"),
                 "m_peak": vec(row, "m_peak")}
            for k in STZ:
                v = vec(row, k)
                p[k] = v - v.mean()
            ref = gq(src / "data.json", {k: np.asarray(v).tolist() for k, v in p.items()},
                     tmp, f"ref{c}")
            w_rot = p["w_coef"]
            p["w_coef"] = Rm @ w_rot
            ll_ref = vec(ref, "ll_sn")
            a_o, ce = vec(ref, "a"), np.r_[ref["c_0"], vec(ref, "c")]
            b_til = p["w_coef"][ib]
            # per-object totals at the source point
            x_p = p["x_p_dev"]
            x_psi = p["x_psi_dev"]
            xs_tot = p["x_s"] + p["b_0"] / rs
            colr = p["c_bar"] + p["c_dev"]
            dlt = p["mu_delta"] + p["d_dev"]
            # the anchor and a's norm, carried object by object
            k = np.sqrt(a_o @ G_n @ a_o)          # a_new = a_o / k
            qc = b_til[:, None] + np.outer(a_o, x_p)          # (Kq-1, N_src)
            xs_tot = xs_tot + (A_n - A_o) @ qc
            x_p = x_p * k
            # the target sample: carried by name, new at the population centre
            N = len(names)
            T = {key: np.zeros(N) for key in ("x_p", "x_psi", "xs", "colr", "dlt", "m_peak")}
            xs_new = p["b_0"] / rs + (A_n - A_o) @ b_til   # x_p = 0 object
            for i, x in enumerate(names):
                if x in pos:
                    j = pos[x]
                    T["x_p"][i], T["x_psi"][i] = x_p[j], x_psi[j]
                    T["xs"][i], T["colr"][i], T["dlt"][i] = xs_tot[j], colr[j], dlt[j]
                    T["m_peak"][i] = p["m_peak"][j]
                else:
                    T["x_p"][i] = T["x_psi"][i] = 0.0
                    T["xs"][i], T["dlt"][i] = xs_new, p["mu_delta"]
                    T["colr"][i], T["m_peak"][i] = salt[x]["colr"], salt[x]["m_peak"]
            # re-centre each gauge over the target and fold the mean back
            w = p["w_coef"].copy()
            mp, mpsi = T["x_p"].mean(), T["x_psi"].mean()
            w[ib] = b_til + mp * (a_o / k)
            w[idd] = w[idd] + mpsi * ce
            init = {
                "w_coef": Rm.T @ w, "m_peak": T["m_peak"], "sigma_b": p["sigma_b"],
                "x_p_dev": T["x_p"] - mp, "x_psi_dev": T["x_psi"] - mpsi,
                "b_0": T["xs"].mean() * rs, "x_s": T["xs"] - T["xs"].mean(),
                "c_bar": T["colr"].mean(), "c_dev": T["colr"] - T["colr"].mean(),
                "mu_delta": T["dlt"].mean(), "d_dev": T["dlt"] - T["dlt"].mean(),
            }
            init = {key: (np.asarray(v).tolist() if np.ndim(v) else float(v))
                    for key, v in init.items()}
            (out / f"inits-{c}.json").write_text(json.dumps(init, indent=1))
            res = gq(out / "data.json", init, tmp, f"new{c}")
            ll_new = vec(res, "ll_sn")
            carried = np.array([pos[x] for x in names if x in pos])
            idx = np.array([i for i, x in enumerate(names) if x in pos])
            d = ll_new[idx] - ll_ref[carried]
            dl_csv = (np.abs(ll_ref - vec(row, "ll_sn")).max() if seed is None
                      else float("nan"))
            passed = np.abs(d).max() < 1e-6 and np.isfinite(ll_new).all()
            ok &= passed
            print(f"chain {c} (source draw {n_draw}): carried max|d ll_sn| "
                  f"{np.abs(d).max():.1e}, sum {d.sum():+.1e}; new objects sum ll_sn "
                  f"{ll_new.sum() - ll_new[idx].sum():.1f} over {len(new)}; "
                  f"|a| factor {k:.6f}; source row vs CSV ll {dl_csv:.1e}  "
                  f"{'PASS' if passed else 'FAIL'}")
            # the metric
            if seed is None:
                m, step = metric_row(csv)
            else:
                m, step = np.asarray(ch["inv_metric"], dtype=float), float(ch["stepsize"])
            mt = carry_metric(m, len(p["w_coef"]), src_names, names)
            (out / f"metric-{c}.json").write_text(json.dumps({"inv_metric": mt.tolist()}))
            (out / f"stepsize-{c}.txt").write_text(f"{step}\n")
            print(f"         metric {len(m)} -> {len(mt)} entries, source step size {step:.3e}")
        if args.time:
            for th in (1, 3):
                s = time_gradients(out / "data.json", out / "inits-1.json", th, tmp)
                print(f"time: {len(names)} objects, {th} thread(s): {s:.4f} s per gradient")
    (out / "names.json").write_text(json.dumps(names))
    if not ok:
        sys.exit("gate FAILED: do not launch; files written for inspection only")
    R = rel(out)
    print(f"\ngate passed.  Nothing launched.  Each chain c = 1..4, from the repository root:\n"
          f"R={R}; ./stan/rot_xgq sample num_samples=500 num_warmup=500 save_warmup=1 "
          f"adapt delta=0.8 algorithm=hmc engine=nuts max_depth=12 "
          f"stepsize=$(cat $R/stepsize-$c.txt) metric=diag_e metric_file=$R/metric-$c.json "
          f"num_threads=$T id=$c random seed=1 data file=$R/data.json init=$R/inits-$c.json "
          f"output file=$R/rot_xgq-$c.csv refresh=10 > $R/chain-$c.log 2>&1")


if __name__ == "__main__":
    main()
