"""Add rot_xgq's per-chip calibration keys to an existing data.json.

The epochs are rebuilt by ``likelihood_epochs`` for the named objects, in the
order given, and must reproduce the file's ``dt``, ``f`` and ``sig_f``
exactly; then ``N_grp``, ``grp``, ``zp_sd`` and ``off_sd`` are added
(``dgsn.stan.chip_groups``) and the result is written to ``--out``.  Nothing
else changes, so the same inits and metric still apply: start ``z_zp`` and
``z_off`` at zero, where the density is the old one.

    python scripts/add_chip_terms.py --data runs/X/data.json --names runs/X/names.json \\
        --out runs/X-chip/data.json
    # with no --names, the 60-object stage-3 sample (stage3_sample(n_per_fifth=12))
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from dgsn.data.epochs import likelihood_epochs
from dgsn.data.sample import analysis_sample, stage3_sample
from dgsn.stan.chip_groups import OFF_SD, ZP_SD, chip_data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--names", default=None, help="JSON list of ztfnames in the data's order")
    ap.add_argument("--out", required=True)
    ap.add_argument("--zp-sd", type=float, nargs=2, default=ZP_SD, metavar=("G", "R"))
    ap.add_argument("--off-sd", type=float, nargs=2, default=OFF_SD, metavar=("G", "R"))
    a = ap.parse_args()

    d = json.loads(Path(a.data).read_text())
    names = (json.loads(Path(a.names).read_text()) if a.names
             else list(stage3_sample(n_per_fifth=12)))
    if len(names) != d["N_sn"]:
        sys.exit(f"{len(names)} names against N_sn = {d['N_sn']}")
    s = analysis_sample()
    groups, bands = [], []
    for n, (lo, hi) in enumerate(zip(d["start"], d["stop"])):
        ep = likelihood_epochs(names[n], s.loc[names[n]].t0, s.loc[names[n]].redshift)
        for k in ("dt", "f", "sig_f"):
            if not np.array_equal(np.asarray(d[k][lo - 1:hi], float), ep[k]):
                sys.exit(f"object {n + 1} ({names[n]}): rebuilt {k} differs from the file")
        groups.append(ep["group"]); bands.append(ep["band"])
    c = chip_data(groups, bands, a.zp_sd, a.off_sd)
    d.update({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in c.items()})
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(d))
    multi = len({int(np.searchsorted(np.asarray(d["stop"]), i + 1)) for i, g in enumerate(d["grp"]) if g})
    print(f"{d['N_sn']} objects, {d['N']} epochs: N_grp = {c['N_grp']} non-reference groups "
          f"over {multi} objects; zp_sd {c['zp_sd']}, off_sd {c['off_sd']}; wrote {out}")


if __name__ == "__main__":
    main()
