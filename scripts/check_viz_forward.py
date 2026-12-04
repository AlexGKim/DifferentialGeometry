"""Check that stan/viz_rot.stan reproduces a run's own generated quantities.

    python scripts/check_viz_forward.py --run runs/xgq-R-k812-n60 [--objects 1 14 30]

For a few draws and objects, the figures' evaluator is asked for the model at
each epoch's phase, and the standardised residual and arclength it implies are
compared with the resid_z and s_epoch the sampler wrote.  The difference is
limited by the CSV's significant figures (about 1e-3 at CmdStan's default 6,
1e-9 at 18), so a larger one means the evaluator and the program have parted.
"""
import argparse

import numpy as np

from dgsn.viz import run as R, variants as V, forward as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--variant", default="rot_xgq")
    ap.add_argument("--objects", nargs="*", type=int, default=[1, 14, 30])
    ap.add_argument("--n-draws", type=int, default=8)
    a = ap.parse_args()
    r, v = R.load(a.run), V.get(a.variant)
    rows = np.linspace(0, len(r.draws) - 1, a.n_draws).astype(int)
    sf = np.array([r.draws[f"sigma_b.{b}"].to_numpy() for b in (1, 2)])
    for i in a.objects:
        ep = r.epochs(i)
        inp = v.object_inputs(r, rows, i)
        cols_r = [f"resid_z.{k + 1}" for k in range(ep["sl"].start, ep["sl"].stop)]
        cols_s = [f"s_epoch.{k + 1}" for k in range(ep["sl"].start, ep["sl"].stop)]
        worst = 0.0
        for j, row in enumerate(rows):
            p = (ep["dt"] - inp["delta_t_e"][j]) / (1 + ep["z"])
            o = F.evaluate(v.program, r.data, {k: np.asarray(x)[j:j + 1] for k, x in inp.items()},
                           p_eval=p)
            mag = np.where(ep["band"] == 1, o["mag_g"][0], o["mag_r"][0])
            fh = 10 ** (-0.4 * (mag - r.data["zp"]))
            V_ = ep["sig_f"] ** 2 + (0.4 * np.log(10) * sf[ep["band"] - 1, row] * ep["f"]) ** 2
            rz = (ep["f"] - fh) / np.sqrt(V_)
            worst = max(worst, np.abs(rz - r.draws.loc[row, cols_r].to_numpy(float)).max(),
                        np.abs(o["s_of_p"][0] - r.draws.loc[row, cols_s].to_numpy(float)).max())
        print(f"object {i}: max |difference| in resid_z and s_epoch over {len(rows)} draws "
              f"= {worst:.2e}")


if __name__ == "__main__":
    main()
