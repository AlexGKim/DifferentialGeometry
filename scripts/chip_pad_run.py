"""Give a run directory built by xgq_scale.py the per-chip calibration terms.

    python scripts/chip_pad_run.py runs/X

xgq_scale.py carries a run to a larger sample without the chip groups.  This
adds them to RUN/data.json (scripts/add_chip_terms.py, which first checks that
the light curves rebuild exactly from RUN/names.json), starts every z_zp and
z_off at 0 in RUN/inits-c.json, where the density is the one xgq_scale.py
gated, and appends 1 (their prior variance) for each new coordinate to
RUN/metric-c.json.  The z coordinates are last in rot_xgq's unconstrained
order, so the existing entries keep their places.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def main() -> None:
    run = Path(sys.argv[1])
    data = run / "data.json"
    if int(json.loads(data.read_text()).get("N_grp", 0)) > 0:   # xgq_scale writes the default N_grp = 0
        sys.exit(f"{data} already has chip groups")
    subprocess.run([sys.executable, str(Path(__file__).with_name("add_chip_terms.py")),
                    "--data", str(data), "--names", str(run / "names.json"), "--out", str(data)],
                   check=True)
    ng = int(json.loads(data.read_text())["N_grp"])
    for f in sorted(run.glob("inits-*.json")):
        p = json.loads(f.read_text()); p["z_zp"] = [0.0] * ng; p["z_off"] = [0.0] * ng
        f.write_text(json.dumps(p))
    for f in sorted(run.glob("metric-*.json")):
        m = json.loads(f.read_text()); m["inv_metric"] = list(m["inv_metric"]) + [1.0] * (2 * ng)
        f.write_text(json.dumps(m))
    print(f"N_grp {ng}: z_zp = z_off = 0 in the inits, metric padded by {2 * ng}; {run}")


if __name__ == "__main__":
    main()
