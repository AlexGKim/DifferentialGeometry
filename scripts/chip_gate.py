"""Gate for rot_xgq_chip.stan: at sigma_c -> 0 it is rot_xgq, and what it adds.

    conda run -n dgsn python scripts/chip_gate.py --src runs/xgq-kc8-k812-n60

1. ``build(..., chip=True)`` on the source's objects reproduces the source's
   data.json in every key the source has; the chip keys are the only new ones.
2. At each chain's last stored draw, with sigma_c = 1e-12, rot_xgq_chip's
   ll_sn equals rot_xgq's object by object (the rank-one term is s^2 B^2 and
   log1p(s^2 A), so it vanishes as s^2).
3. At the same draw, total ll as sigma_c is walked up with everything else
   held, per band: where the stored point, fitted without the term, would
   put it.  This is a profile at a point fitted without Eq. (chip), so it
   says which way the fit will move, not where it will land.

The executables are run directly, as xgq_scale.py does.
"""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from dgsn.data.sample import stage3_sample
from dgsn.stan.hier_data import build

ROOT = Path(__file__).resolve().parents[1]
STZ = ("c_dev", "x_s", "x_p_dev", "x_psi_dev", "d_dev")


def jsonable(d):
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()}


def vec(row, name):
    cols = [c for c in row.index if c.split(".")[0] == name and "." in c]
    return np.array([row[c] for c in cols], dtype=float)


def gq(exe: Path, data_path: Path, init: dict, tmp: Path, tag: str) -> pd.Series:
    ij = tmp / f"{tag}.json"
    ij.write_text(json.dumps(init))
    out = tmp / f"{tag}.csv"
    subprocess.run([str(exe), "sample", "algorithm=fixed_param", "num_samples=1",
                    "num_warmup=0", "data", f"file={data_path}", f"init={ij}",
                    "output", f"file={out}", "sig_figs=18"],
                   check=True, capture_output=True)
    return pd.read_csv(out, comment="#").iloc[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="runs/xgq-kc8-k812-n60")
    ap.add_argument("--stan-dir", default=str(ROOT / "stan"))
    args = ap.parse_args()
    src = Path(args.src) if Path(args.src).is_absolute() else ROOT / args.src
    stan = Path(args.stan_dir)
    sdat = json.loads((src / "data.json").read_text())
    names = list(stage3_sample(n_per_fifth=12))
    d = build(names, 12, 8, rot=True, k_c=int(sdat["Kc"]), chip=True)
    d.update(qbar_on=1, qbar_npan=4)
    d = jsonable(d)
    bad = [k for k in sdat if not np.array_equal(np.asarray(sdat[k]), np.asarray(d.get(k)))]
    extra = sorted(set(d) - set(sdat))
    print(f"1. source keys reproduced: {len(sdat) - len(bad)}/{len(sdat)}"
          f"{'' if not bad else ' MISMATCH ' + str(bad)}; new keys {extra}")
    grp, gs, ge, band = (np.asarray(d[k]) for k in ("grp", "gstart", "gstop", "band"))
    gband = np.zeros(d["G"], int)
    gband[grp - 1] = band
    multi = [any(np.sum(gband[gs[n] - 1:ge[n]] == b) > 1 for b in (1, 2)) for n in range(len(names))]
    print(f"   G = {d['G']} groups over {d['N_sn']} objects, {d['N']} epochs; "
          f"{sum(multi)} objects with more than one group in some band")

    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        dpath = tmp / "data.json"
        dpath.write_text(json.dumps(d))
        print("2. sigma_c = 1e-12 against rot_xgq, per chain's last draw")
        rows = []
        for c in (1, 2, 3, 4):
            df = pd.read_csv(src / f"rot_xgq-{c}.csv", comment="#")
            row = df.iloc[-1]
            del df
            p = {"w_coef": vec(row, "w_coef"), "c_bar": row["c_bar"], "b_0": row["b_0"],
                 "mu_delta": row["mu_delta"], "sigma_b": vec(row, "sigma_b"),
                 "m_peak": vec(row, "m_peak")}
            for k in STZ:
                v = vec(row, k)
                p[k] = v - v.mean()
            p = {k: np.asarray(v).tolist() for k, v in p.items()}
            ref = gq(stan / "rot_xgq", src / "data.json", p, tmp, f"ref{c}")
            chip0 = gq(stan / "rot_xgq_chip", dpath, {**p, "sigma_c": [1e-12, 1e-12]}, tmp, f"c0{c}")
            dl = vec(chip0, "ll_sn") - vec(ref, "ll_sn")
            print(f"   chain {c}: sigma_b = {np.round(p['sigma_b'], 4)}, "
                  f"max |d ll_sn| = {np.abs(dl).max():.2e}, sum ll = {vec(ref, 'll_sn').sum():.3f}")
            prof = []
            for sg in (0.0, 0.01, 0.02, 0.03, 0.04, 0.06):
                for b in (0, 1):
                    s = [1e-12, 1e-12]
                    s[b] = max(sg, 1e-12)
                    r = gq(stan / "rot_xgq_chip", dpath, {**p, "sigma_c": s}, tmp, f"p{c}")
                    prof.append(dict(chain=c, band="gr"[b], sigma_c=sg,
                                     d_ll=vec(r, "ll_sn").sum() - vec(chip0, "ll_sn").sum()))
            rows += prof
        pr = pd.DataFrame(rows).pivot_table(index="sigma_c", columns=["band", "chain"], values="d_ll")
        print("3. total ll - ll(sigma_c = 0), one band's sigma_c walked, the other at 0, "
              "everything else at the stored draw")
        print(pr.round(2).to_string())


if __name__ == "__main__":
    main()
