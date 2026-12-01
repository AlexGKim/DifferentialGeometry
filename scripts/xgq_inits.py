"""Build the rot_xgq rung that pairs with runs/kc8-k812-n60, and gate it.

rot_xgq is hier_rot with both function pairs in the centred gauge
(sum x_psi = 0 and sum x_p = 0 in place of <Psi_0,Psi_1> = 0 and
<q_0,q_1> = 0).  This script

  1. compiles stan/rot_xgq (threaded, like hier_rot);
  2. copies kc8's data.json unchanged into runs/xgq-kc8-k812-n60;
  3. maps each of kc8's four inits into the centred coordinates:
       b_til(new) = b + mu_x_p a,   d_til(new) = (d_0, d) + mu_x_psi (c_0, c),
     everything else shared, mu_x_p and mu_x_psi dropped.  a, b, c, d are read
     from hier_rot's own transformed parameters at the init (fixed_param), so
     no Gram matrix is evaluated in Python;
  4. gates the map on the real data: the per-object log-likelihoods must agree
     to round-off, and log_prob (jacobian=0) of rot_xgq at the new init must
     exceed hier_rot's at the old init moved onto its gauge hyperplanes by
     exactly 2 * 0.5 log(2 pi), the two std_normal terms rot_xgq drops.

The same gate passed on synthetic data before this script was written:
forward map to 1e-12, log_prob to 1.4e-12, at three data seeds.

Run from the repository root with ./stan/hier_rot already built:

    conda run -n dgsn python scripts/xgq_inits.py
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from cmdstanpy import CmdStanModel

ROOT = Path(__file__).resolve().parents[1]
STAN = ROOT / "stan"
SRC = ROOT / "runs" / "kc8-k812-n60"
DST = ROOT / "runs" / "xgq-kc8-k812-n60"
HALF_LOG_2PI = 0.5 * np.log(2 * np.pi)


def compile_xgq() -> Path:
    opts = {"STAN_THREADS": True}
    if sys.platform == "darwin" and Path("/usr/bin/clang++").exists():
        opts["CXX"] = "/usr/bin/clang++"
    m = CmdStanModel(stan_file=STAN / "rot_xgq.stan",
                     stanc_options={"include-paths": [str(STAN)]},
                     cpp_options=opts)
    return Path(m.exe_file)


def run(exe: Path, data: Path, init: dict, tmp: Path, tag: str):
    """Transformed parameters and generated quantities (fixed_param) and
    log_prob (jacobian=0) at one constrained point."""
    ij = tmp / f"{tag}.json"
    ij.write_text(json.dumps(init))
    out, lpf = tmp / f"{tag}.csv", tmp / f"{tag}_lp.csv"
    subprocess.run([str(exe), "sample", "algorithm=fixed_param", "num_samples=1",
                    "num_warmup=0", "data", f"file={data}", f"init={ij}",
                    "output", f"file={out}", "sig_figs=18"],
                   check=True, capture_output=True)
    subprocess.run([str(exe), "log_prob", "jacobian=0",
                    f"constrained_params={ij}", "data", f"file={data}",
                    "output", f"file={lpf}", "sig_figs=18"],
                   check=True, capture_output=True)
    row = pd.read_csv(out, comment="#").iloc[0]
    lp = float(pd.read_csv(lpf, comment="#").iloc[0, 0])
    return row, lp


def vec(row, name):
    return np.array([row[c] for c in row.index if c.split(".")[0] == name])


def main():
    old_exe = STAN / "hier_rot"
    if not old_exe.exists():
        sys.exit("build ./stan/hier_rot first")
    new_exe = compile_xgq()
    d = json.loads((SRC / "data.json").read_text())
    n_a, n_b, n_c = d["Ka"] - 1, d["Kq"] - 1, d["Kc"]
    ib = slice(n_a, n_a + n_b)
    idd = slice(n_a + n_b + n_c, None)
    if not np.allclose(np.array(d["R"]), np.eye(len(d["R"]))):
        sys.exit("kc8's R is not the identity; the slice map below assumes it is")
    DST.mkdir(parents=True, exist_ok=False)
    shutil.copy(SRC / "data.json", DST / "data.json")
    data = DST / "data.json"
    ok = True
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        for c in (1, 2, 3, 4):
            old = json.loads((SRC / f"inits-{c}.json").read_text())
            ro, _ = run(old_exe, data, old, tmp, f"old{c}")
            a, b = vec(ro, "a"), vec(ro, "b")
            cc, dd = vec(ro, "c"), vec(ro, "d")
            c0, d0 = ro["c_0"], ro["d_0"]
            w = np.array(old["w_coef"], dtype=float)
            # the old point moved onto its gauge hyperplanes: same forward map,
            # both discarded components zero
            old0 = dict(old)
            w0 = w.copy()
            w0[ib] = b
            w0[idd] = np.r_[d0, dd]
            old0["w_coef"] = w0.tolist()
            ro0, lp0 = run(old_exe, data, old0, tmp, f"old0{c}")
            new = {k: v for k, v in old.items() if k not in ("mu_x_p", "mu_x_psi")}
            wn = w.copy()
            wn[ib] = b + old["mu_x_p"] * a
            wn[idd] = np.r_[d0, dd] + old["mu_x_psi"] * np.r_[c0, cc]
            new["w_coef"] = wn.tolist()
            new["x_p_dev"] = list(old["x_p_dev"])
            new["x_psi_dev"] = list(old["x_psi_dev"])
            rn, lpn = run(new_exe, data, new, tmp, f"new{c}")
            dll = np.abs(vec(ro, "ll_sn") - vec(rn, "ll_sn")).max()
            dlp = (lpn - lp0) - 2 * HALF_LOG_2PI
            dlab = max(abs(rn["x_p_bar"] - old["mu_x_p"]),
                       abs(rn["x_psi_bar"] - old["mu_x_psi"]))
            passed = dll < 1e-8 and abs(dlp) < 1e-8 and dlab < 1e-10
            ok &= passed
            print(f"chain {c}: max|d ll_sn| {dll:.1e}  lp error {dlp:+.1e}  "
                  f"label error {dlab:.1e}  {'PASS' if passed else 'FAIL'}")
            (DST / f"inits-{c}.json").write_text(json.dumps(new, indent=1))
    if not ok:
        sys.exit("gate FAILED: do not launch; inits written for inspection only")
    print(f"\ngate passed; launch each chain c = 1..4 from the repository root:\n"
          f"R={DST.relative_to(ROOT)}; ./stan/rot_xgq sample num_samples=500 "
          f"num_warmup=500 save_warmup=1 adapt delta=0.8 algorithm=hmc engine=nuts "
          f"max_depth=12 id=$c random seed=1 data file=$R/data.json "
          f"init=$R/inits-$c.json output file=$R/rot_xgq-$c.csv refresh=100 "
          f"> $R/chain-$c.log 2>&1")


if __name__ == "__main__":
    main()
