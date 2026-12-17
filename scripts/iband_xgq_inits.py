"""Starts for rot_xgq1n (the extended g/r model) on the g/r/i comparison's objects.

    python scripts/iband_xgq_inits.py --data runs/iband-n60/data-xgq1n.json \
        --place runs/iband-n60/gri/place.json --src /mnt/project-files/oos/kc12-normal1-n60 --out runs/iband-n60/xgq1n

The global functions, b_0, c_bar's scale, sigma_b and s_psi come from chain c
of the 60-SN normal-prior run at its last draw (its R and data keys are in
data-xgq1n.json, so the coordinates mean the same).  The objects are new, so
each starts where rot_mean3's do (scripts/iband_inits.py: m_peak, g - r and
t_g - t0 from SALT2) with x_p = x_psi = 0 and x_s at zero deviation, the
population centre.  Per-chip terms start at 0.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--place", required=True)
    ap.add_argument("--src", required=True); ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = json.loads(Path(a.data).read_text())
    names = json.loads((Path(a.data).parent / "names.json").read_text())
    place = json.loads(Path(a.place).read_text())
    Ns = d["N_sn"]
    stz = lambda v: (np.asarray(v, float) - np.mean(v)).tolist()
    mp = [place[n]["m_peak"] for n in names]; cl = [place[n]["colr"] for n in names]
    dtt = np.clip([place[n]["delta_t"] for n in names], -2.9, 2.9)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for c in range(1, a.chains + 1):
        row = pd.read_csv(Path(a.src) / f"draws-c{c}.csv.gz").iloc[-1]
        v = lambda nm: row[[h for h in row.index if h.startswith(nm + ".")]].to_numpy(float).tolist()
        p = dict(w_coef=v("w_coef"), m_peak=mp, c_bar=float(np.mean(cl)), c_dev=stz(cl), b_0=float(row["b_0"]),
                 x_s=[0.0] * Ns, x_p_dev=[0.0] * Ns, x_psi_dev=[0.0] * Ns, mu_delta=float(np.mean(dtt)),
                 d_dev=stz(dtt), sigma_b=v("sigma_b"), z_zp=[0.0] * d["N_grp"], z_off=[0.0] * d["N_grp"],
                 s_psi=float(row["s_psi.1"]))
        (out / f"init-{c}.json").write_text(json.dumps(p))
    print(f"{out}: {a.chains} starts")


if __name__ == "__main__":
    main()
