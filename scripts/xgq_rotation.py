"""Build rot_xgq's coefficient rotation R from the Hessian at stored draws.

    python scripts/xgq_rotation.py --run runs/xgq-kc8-k812-n60 [--per-chain 3]
        [--out runs/xgq-kc8-k812-n60/R-eig.json] [--apply-to runs/X/data.json]
    python scripts/xgq_rotation.py --at runs/xgq-train-k812-n442
        # no draws yet: Hessians at that directory's inits-*.json, in its own data

Why.  Under the centred gauge the step size of every xgq chain is set by one
direction of the coefficient block, d_til.1 + d_til.3 at nearly equal weight,
whose curvature in the adapted diagonal metric's units is 3.9e5 with a 3
percent spread over 24 draws and a direction that holds to |cos| >= 0.997.
A diagonal metric cannot scale a combination; a fixed rotation of the
coordinates it acts on can.  rot_xgq already reads that rotation as data:
raw = R w_coef, with R the identity in every run so far.  R constant means a
constant Jacobian, so the posterior over every derived quantity is unchanged.

What this does.  At `per-chain` draws of each chain of a run sampled with
R = I, it differentiates CmdStan's log_prob gradient by central differences
in the w_coef block only (2 x n_w calls per draw), averages the block of
-Hessian over draws, and takes R block-diagonal: the eigenvectors of that
mean within each of the four slices z_a, b_til, z_c, d_til.  R is orthogonal.
It then screens the result the way the ledger does, as the largest
eigenvalue of the Hessian in posterior-sd units, before and after.

Starts and metric for a rotated run: w_coef_new = R' w_coef_old, and each
w_coef coordinate's metric entry is the variance of R' w_coef over the run's
draws (printed to metric-R.json beside --out).  Adaptation then picks the
step size; measured at sixty objects it goes from 0.0015 to about 0.02.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from cmdstanpy import CmdStanModel
from dgsn.stan.rot_defaults import rot_data_file

ROOT = Path(__file__).resolve().parents[1]
STAN = ROOT / "stan"
STZ = ["c_dev", "x_s", "x_p_dev", "x_psi_dev", "d_dev"]
BLOCKS = ["w_coef", "m_peak", "c_bar", "c_dev", "b_0", "x_s", "x_p_dev",
          "x_psi_dev", "mu_delta", "d_dev", "sigma_b"]


def draw_dict(row):
    p = {}
    for b in BLOCKS:
        cols = [h for h in row.index if h == b or h.startswith(b + ".")]
        v = row[cols].to_numpy(float)
        if b in STZ:
            v = v - v.mean()
        p[b] = v
    return p


def as_json(p):
    return {k: (v.tolist() if v.size > 1 else float(v[0])) for k, v in p.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/xgq-kc8-k812-n60")
    ap.add_argument("--per-chain", type=int, default=3)
    ap.add_argument("--out", default=None)
    ap.add_argument("--apply-to", default=None, help="data.json to write a copy of with R set")
    ap.add_argument("--at", default=None,
                    help="run directory without draws (e.g. from xgq_scale.py): use its data.json and "
                         "inits-*.json as the points, and skip the screen, which needs draws")
    a = ap.parse_args()
    run = ROOT / (a.at or a.run)
    data = json.loads((run / "data.json").read_text())
    dfile = rot_data_file(run / "data.json")
    if not np.allclose(np.asarray(data["R"]), np.eye(len(data["R"]))):
        sys.exit("the source run must have been sampled with R = I")
    Ka, Kq, Kc, Kpsi = data["Ka"], data["Kq"], data["Kc"], data["Kpsi"]
    sl = np.cumsum([0, Ka - 1, Kq - 1, Kc, Kpsi])
    nw = sl[-1]
    opts = {"STAN_THREADS": True}
    if sys.platform == "darwin" and Path("/usr/bin/clang++").exists():
        opts["CXX"] = "/usr/bin/clang++"
    m = CmdStanModel(stan_file=STAN / "rot_xgq.stan",
                     stanc_options={"include-paths": [str(STAN)]}, cpp_options=opts)
    if a.at:
        points = [{k: np.atleast_1d(np.asarray(v, float)) for k, v in json.loads(f.read_text()).items()}
                  for f in sorted(run.glob("inits-*.json"))]
        for p in points:
            for b in STZ:
                p[b] = p[b] - p[b].mean()
        W = None
        sd = np.full(nw, 1e-2)
    else:
        dfs = [pd.read_csv(c, comment="#") for c in sorted(run.glob("rot_xgq-[1-9].csv"))]
        samp = [df.iloc[len(df) // 2:] for df in dfs]     # sampling half (save_warmup)
        W = np.concatenate([s[[f"w_coef.{i+1}" for i in range(nw)]].to_numpy() for s in samp])
        sd = W.std(0)
        points = [draw_dict(s.iloc[i]) for s in samp
                  for i in np.linspace(0, len(s) - 1, a.per_chain).astype(int)]
    Hs = []
    for p in points:
        H = np.zeros((nw, nw))
        for j in range(nw):
            h = 1e-4 * sd[j]
            g = []
            for sgn in (+1, -1):
                q = {k: v.copy() for k, v in p.items()}
                q["w_coef"][j] += sgn * h
                lp = m.log_prob(as_json(q), dfile, jacobian=True, sig_figs=18)
                g.append(lp.iloc[0, 1:1 + nw].to_numpy(float))
            H[:, j] = -(g[0] - g[1]) / (2 * h)
        Hs.append(0.5 * (H + H.T))
        print(f"draw {len(Hs)}: done", flush=True)
    Hs = np.array(Hs)
    Hm = Hs.mean(0)
    R = np.zeros((nw, nw))
    for k in range(4):
        b = slice(sl[k], sl[k + 1])
        _, V = np.linalg.eigh(Hm[b, b])
        R[b, b] = V

    def lmax(Rm):
        s = (W @ Rm).std(0)
        return np.median([np.linalg.eigvalsh((Rm.T @ H @ Rm) * s[:, None] * s[None, :])[-1] for H in Hs])
    if W is not None:
        l0, l1 = lmax(np.eye(nw)), lmax(R)
        print(f"coefficient block, largest curvature in posterior-sd units (median over {len(Hs)} draws): "
              f"R = I {l0:.3g}, R = eig {l1:.3g}; sqrt ratio {np.sqrt(l0 / l1):.2f}")
    else:
        e = np.linalg.eigvalsh(Hm)
        print(f"mean -Hessian of the coefficient block at {len(Hs)} starts: eigenvalues {e[-1]:.3g} .. {e[0]:.3g}")
    out = Path(a.out) if a.out else run / "R-eig.json"
    out.write_text(json.dumps({"R": R.tolist()}))
    if W is not None:
        (out.parent / "metric-R.json").write_text(json.dumps({"w_coef_var": (W @ R).var(0).tolist()}))
    print(f"wrote {out}")
    if a.apply_to:
        dst = json.loads(Path(a.apply_to).read_text())
        dst["R"] = R.tolist()
        p = Path(a.apply_to).with_name(Path(a.apply_to).stem + "-R.json")
        p.write_text(json.dumps(dst))
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
