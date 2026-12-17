"""Data keys rot_xgq gained on 2026-12-04, with the values that reproduce every earlier run.

mix_eps = 0 is the plain Gaussian measurement error (neg2_loglike_mix returns
neg2_loglike_floor exactly), and xpsi_box = 20 is the wall x_psi_dev had before.
A data.json written before 2026-12-04 lacks the three keys; these fill them so it
still runs and means what it meant.
"""
import json
import tempfile
from pathlib import Path

ROT_DEFAULTS = {"mix_eps": 0.0, "mix_k": 10.0, "xpsi_box": 20.0,
                # 2026-12-05 per-chip calibration: no groups is the old density
                "N_grp": 0, "zp_sd": [0.0, 0.0], "off_sd": [0.0, 0.0],
                # 2026-12-16 straight continuation past the turning range: off is the old density
                "lin_ext": 0}


def with_rot_defaults(d):
    """Copy of a rot_xgq data dict with any missing key set to its old-behaviour value."""
    out = dict(d)
    for k, v in ROT_DEFAULTS.items():
        out.setdefault(k, v)
    out.setdefault("grp", [0] * int(out["N"]))
    return out


def rot_data_file(path):
    """Path to a data.json usable by rot_xgq: the file itself if complete, else a filled temporary copy."""
    d = json.loads(Path(path).read_text())
    if all(k in d for k in ROT_DEFAULTS) and "grp" in d:
        return str(path)
    tmp = Path(tempfile.mkdtemp()) / "data.json"
    tmp.write_text(json.dumps(with_rot_defaults(d)))
    return str(tmp)
