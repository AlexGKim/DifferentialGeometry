"""Data for the g/r/i comparison (2026-12-12): three models on the same objects.

    python scripts/iband_data.py --out runs/iband-n60            # iband_sample(12), training
    python scripts/iband_data.py --valid --out runs/iband-valid   # the 110 validation objects

Writes, under --out:
  data-gri.json    rot_mean3, n_band = 3: every g, r and i likelihood epoch
  data-gr.json     rot_mean3, n_band = 2: the same objects, g and r only
  data-xgq1n.json  rot_xgq1n on the same g and r epochs, its R and keys taken
                   from --like (the 60-SN normal-prior run), so it is that
                   program on new objects
  names.json
All three share K_q = 8 (K_psi 12, and 16 for g/r/i: see KPSI_GRI), the qbar anchor, the 1% at 10 sigma mixture
and the per-chip terms (i's widths from chip_groups.ZP_SD_GRI / OFF_SD_GRI).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from dgsn.data.sample import iband_sample, split_hash, training_split
from dgsn.stan.hier_data import build
from dgsn.stan.rot_defaults import with_rot_defaults


def jsonable(d):
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()}


# K_psi of the g/r/i curve.  At 12 the basis holds the SALT2 track's i to 0.025 mag
# rms (0.055 max) and g to 0.014; at 16, to 0.010 in every band, near the g/r
# curve's 0.009 / 0.013 at 12 (scripts/iband_salt_start.py, grid-converged).
# The g/r programs keep 12.
KPSI_GRI = 16


def mean3(names, with_i, mix_eps=0.01, mix_k=10.0, sample=None):
    kp = KPSI_GRI if with_i else 12
    d = build(list(names), kp, 8, rot=True, k_c=kp, chip=True, with_i=with_i, sample=sample)
    d.update(qbar_on=1, qbar_npan=4, mix_eps=mix_eps, mix_k=mix_k, n_band=3 if with_i else 2)
    band, st, sp = np.asarray(d["band"]), np.asarray(d["start"]) - 1, np.asarray(d["stop"])
    has = np.array([(band[a:b] == 3).any() for a, b in zip(st, sp)])
    d["N_i"] = int(has.sum())
    d["i_index"] = np.where(has, np.cumsum(has), 0).astype(int)
    return jsonable(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--valid", action="store_true")
    ap.add_argument("--names", default=None, help="JSON list of object names (overrides the i-rich 60)")
    ap.add_argument("--like", default="/mnt/project-files/oos/kc12-normal1-n60/data.json")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    names = (json.loads(Path(a.names).read_text()) if a.names
             else training_split()[1] if a.valid else iband_sample(12))
    gri, gr = mean3(names, True), mean3(names, False)
    like = json.loads(Path(a.like).read_text())
    x = build(list(names), 12, 8, rot=True, k_c=12, chip=True)
    x.update(qbar_on=1, qbar_npan=4)
    for k in ("R", "mix_eps", "mix_k", "xpsi_box", "d_sd", "Ka", "Kc"):
        x[k] = like[k]
    x = jsonable(with_rot_defaults(x))
    assert np.array_equal(x["f"], gr["f"]) and np.array_equal(x["grp"], gr["grp"])
    for nm, d in (("gri", gri), ("gr", gr), ("xgq1n", x)):
        (out / f"data-{nm}.json").write_text(json.dumps(d))
    (out / "names.json").write_text(json.dumps(list(names)))
    b = np.asarray(gri["band"])
    print(f"{out}: {len(names)} objects (hash {split_hash(list(names))}); epochs g {np.sum(b == 1)} "
          f"r {np.sum(b == 2)} i {np.sum(b == 3)}; objects with i {gri['N_i']}; "
          f"chip groups gri {gri['N_grp']} gr {gr['N_grp']}")


if __name__ == "__main__":
    main()
