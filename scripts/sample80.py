"""A representative 80-SN training subset for convergence tests (2026-12-14).

    python scripts/sample80.py --out runs/conv/n80/names.json

16 objects per fifth of the analysis sample's x1 distribution, drawn at random
from the 441 training objects that are not in the i-rich 60 (iband_sample(12)),
with no i-band requirement.  Deterministic (seed 20261214).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from dgsn.data.sample import analysis_sample, iband_sample, split_hash, training_split, x1_fifth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-fifth", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261214)
    a = ap.parse_args()
    train, _ = training_split()
    irich = set(iband_sample(12))
    s = analysis_sample().loc[[n for n in train if n not in irich]]
    fifth = x1_fifth(s)
    rng = np.random.default_rng(a.seed)
    out = []
    for q in range(5):
        names = np.sort(s.index[fifth == q].to_numpy())
        out += list(rng.choice(names, a.per_fifth, replace=False))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out))
    print(f"{len(out)} objects, hash {split_hash(out)}; z median {s.loc[out].redshift.median():.3f}, "
          f"x1 median {s.loc[out].x1.median():.2f}, c median {s.loc[out].c.median():.3f}")


if __name__ == "__main__":
    main()
