"""Start a per-chip run from a JAX seed (jax/export_seed.py) of a run without the chip terms.

Rebuilds the seed's data by the stage-3 recipe (the 60 of stage3_sample(12), K = (12, 8),
rot, qbar on), checks it against the seed's checksums, adds the per-chip keys
(dgsn.stan.chip_groups), and writes data.json plus, per chain, inits-c.json (the seed's
point; z_zp and z_off start at 0, where the density is the seed's own) and metric-c.json
(the seed's inverse metric with 1 appended for each new coordinate, their prior variance).

    python scripts/chip_from_seed.py jax/seeds/kc12-mix-n60.json runs/kc12-mix-chip-n60
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from dgsn.data.sample import stage3_sample
from dgsn.stan.hier_data import build
from dgsn.stan.rot_defaults import with_rot_defaults


def main() -> None:
    seed = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=False)
    names = list(stage3_sample(n_per_fifth=12))
    kc = int(seed["data_keys"]["Kc"])
    d = build(names, 12, 8, rot=True, k_c=kc, chip=True)
    d.update(qbar_on=1, qbar_npan=4)
    d = with_rot_defaults(d)
    d = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()}
    for k, v in seed["data_keys"].items():
        d[k] = v
    for k, v in seed["checksums"].items():
        got = float(np.sum(np.asarray(d[k], dtype=float)))
        if abs(got - v) > 1e-9 * max(1.0, abs(v)):
            sys.exit(f"the recipe does not reproduce the seed's {k}: sum {got!r} against {v!r}")
    (out / "data.json").write_text(json.dumps(d))
    (out / "names.json").write_text(json.dumps(names))
    ng = d["N_grp"]
    for c, ch in enumerate(seed["chains"], 1):
        p = dict(ch["point"]); p["z_zp"] = [0.0] * ng; p["z_off"] = [0.0] * ng
        (out / f"inits-{c}.json").write_text(json.dumps(p))
        im = list(ch["inv_metric"]) + [1.0] * (2 * ng)
        (out / f"metric-{c}.json").write_text(json.dumps({"stepsize": ch["stepsize"], "inv_metric": im}))
    multi = len({int(np.searchsorted(np.asarray(d["stop"]), i + 1)) for i, g in enumerate(d["grp"]) if g})
    print(f"{d['N_sn']} objects, {d['N']} epochs, N_grp {ng} over {multi} objects; "
          f"{len(seed['chains'])} chains; wrote {out}")


if __name__ == "__main__":
    main()
