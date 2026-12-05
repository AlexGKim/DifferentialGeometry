"""Gate for partial_sum_floor_rot_fast: same lp and gradient as the scalar path.

rot_xgq's model block calls the vectorised forward map.  This builds a second
copy of the program with the call reverted to partial_sum_floor_rot, evaluates
both with CmdStan's log_prob method at stored draws of a run, and reports the
largest difference in lp and in any gradient component, and the time per call.
Pass: |d lp| < 1e-8 and relative gradient difference < 1e-7 at every draw.

    python scripts/check_fast_forward.py [--run runs/xgq-kc8-k812-n60] [--draws 8]
"""
import argparse, json, re, shutil, sys, tempfile, time
from pathlib import Path

import numpy as np
import pandas as pd
from cmdstanpy import CmdStanModel
from dgsn.stan.rot_defaults import rot_data_file

ROOT = Path(__file__).resolve().parents[1]
STAN = ROOT / "stan"
STZ = ["c_dev", "x_s", "x_p_dev", "x_psi_dev", "d_dev"]


def build(stan_file, opts):
    return CmdStanModel(stan_file=stan_file, stanc_options={"include-paths": [str(STAN)]},
                        cpp_options=opts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/xgq-kc8-k812-n60")
    ap.add_argument("--draws", type=int, default=8)
    a = ap.parse_args()
    run = ROOT / a.run
    dfile = rot_data_file(run / "data.json")
    opts = {"STAN_THREADS": True}
    if sys.platform == "darwin" and Path("/usr/bin/clang++").exists():
        opts["CXX"] = "/usr/bin/clang++"
    src = (STAN / "rot_xgq.stan").read_text()
    call = "reduce_sum(partial_sum_floor_rot_fast,"
    if src.count(call) != 1:
        sys.exit("rot_xgq.stan does not call partial_sum_floor_rot_fast exactly once")
    tmp = Path(tempfile.mkdtemp())
    slow_file = tmp / "rot_xgq_scalar.stan"
    slow_file.write_text(src.replace(call, "reduce_sum(partial_sum_floor_rot,"))
    fast, slow = build(STAN / "rot_xgq.stan", opts), build(slow_file, opts)

    csvs = sorted(run.glob("rot_xgq-[1-9].csv"))
    df = pd.concat([pd.read_csv(c, comment="#").iloc[-a.draws:] for c in csvs[:2]])
    hdr = list(df.columns)
    pars = hdr[hdr.index("lp__") + 7: hdr.index("sigma_b.2") + 1]
    blocks = {}
    for h in pars:
        blocks.setdefault(h.split(".")[0], []).append(h)
    worst_lp = worst_g = 0.0
    tf = ts = 0.0
    for _, r in df.iterrows():
        p = {}
        for b, cols in blocks.items():
            v = r[cols].to_numpy(float)
            if b in STZ:
                v = v - v.mean()        # CSVs carry 8 figures; the constraint wants 0
            p[b] = v.tolist() if len(cols) > 1 else float(v[0])
        t = time.time(); lf = fast.log_prob(p, dfile, sig_figs=18); tf += time.time() - t
        t = time.time(); ls = slow.log_prob(p, dfile, sig_figs=18); ts += time.time() - t
        gf, gs = lf.iloc[0, 1:].to_numpy(float), ls.iloc[0, 1:].to_numpy(float)
        worst_lp = max(worst_lp, abs(lf.iloc[0, 0] - ls.iloc[0, 0]))
        worst_g = max(worst_g, np.max(np.abs(gf - gs)) / np.max(np.abs(gs)))
    n = len(df)
    print(f"{n} draws: max |d lp| {worst_lp:.2e}, max relative gradient difference {worst_g:.2e}")
    print(f"log_prob wall time per call (includes process start): fast {tf/n:.3f} s, scalar {ts/n:.3f} s")
    shutil.rmtree(tmp, ignore_errors=True)
    ok = worst_lp < 1e-8 and worst_g < 1e-7
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
