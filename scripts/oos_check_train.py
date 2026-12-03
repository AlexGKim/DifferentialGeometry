"""Compare out-of-sample refits of training objects with their training posteriors.

    python scripts/oos_check_train.py --train-run runs/xgq-R-k812-n60 --oos-run runs/oos-check-k812

The out-of-sample run must have been made with ``oos_fit.py --refit-train``.
For each object and local, prints the training and out-of-sample posterior
mean and sd and the difference of means in units of the training sd.  The two
are not the same posterior (in training the object's data also shape the
globals), so small differences are expected; differences of order one sd or
more mean the refit is wrong, not that the model is.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dgsn.viz import run as R  # noqa: E402

LOCALS = ("m_peak", "colr", "x_s_tot", "x_p_rel", "x_psi_rel", "delta_t")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-run", required=True)
    ap.add_argument("--oos-run", required=True)
    args = ap.parse_args()
    tr = R.load(args.train_run)
    oo = R.load(args.oos_run)
    names = json.loads((Path(args.oos_run) / "names.json").read_text())
    rows = []
    for j, nm in enumerate(names, start=1):
        i = int(nm.replace("train", ""))
        for s in LOCALS:
            a = tr.draws[f"{s}.{i}"].to_numpy()
            b = oo.draws[f"{s}.{j}"].to_numpy()
            rows.append(dict(obj=i, local=s, train_mean=a.mean(), train_sd=a.std(),
                             oos_mean=b.mean(), oos_sd=b.std(),
                             shift_in_sd=(b.mean() - a.mean()) / a.std(),
                             sd_ratio=b.std() / a.std()))
    t = pd.DataFrame(rows)
    t.to_csv(Path(args.oos_run) / "check_vs_train.csv", index=False)
    print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
