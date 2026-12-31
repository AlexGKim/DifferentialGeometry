"""A warm_nuts.py run (one draws.csv per chain) as a run directory that
dgsn.viz.run.load and scripts/oos_fit.py read: draws.parquet with the
transformed parameters and generated quantities under rot_xgq.stan's names.

warm_nuts.py writes the constrained parameters only (w_coef, m_peak, c_bar,
c_dev, b_0, x_s, x_p_dev, x_psi_dev, mu_delta, d_dev, sigma_b, z_zp, z_off).
The globals the out-of-sample fit needs (a, b, c, d, c_0, d_0, flip_q,
flip_psi) and the per-object derived columns (colr, x_s_tot, x_p, x_psi,
delta_t, alpha) are computed here with rot_xgq.stan's own formulas, ported in
dgsn_jax.make_logp; --check compares them with a CmdStan run's columns.

    python jax/jax_to_run.py --data D/data.json --chains D/draws-c*.csv.gz \
        --names D/names.json --out runs/kc12-mix-chip-n60
    python jax/jax_to_run.py --check runs/xgq-R-k812-n60
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dgsn_jax as DJ  # noqa: E402


def derive(TD: dict, df: pd.DataFrame) -> pd.DataFrame:
    Kq, Kpsi, Ns = TD["Kq"], TD["Kpsi"], TD["N_sn"]
    na, nb, nc, nd = TD["Ka"] - 1, Kq - 1, TD["Kc"], Kpsi
    nw = na + nb + nc + nd
    W = df[[f"w_coef.{k}" for k in range(1, nw + 1)]].to_numpy()
    raw = W @ np.asarray(TD["R"]).T
    z_a, b_til, z_c, d_til = (raw[:, :na], raw[:, na:na + nb], raw[:, na + nb:na + nb + nc],
                              raw[:, na + nb + nc:])
    at = np.zeros((len(df), Kq - 1)); at[:, :na] = z_a
    ct = np.zeros((len(df), Kpsi)); ct[:, :nc] = z_c
    Gvq, Gse = TD["Gvq"], TD["Gse"]
    a = at / np.sqrt(np.einsum("ni,ij,nj->n", at, Gvq, at))[:, None]
    ce = ct / np.sqrt(np.einsum("ni,ij,nj->n", ct, Gse, ct))[:, None]
    out = {}
    for k in range(Kq - 1):
        out[f"a.{k + 1}"] = a[:, k]
        out[f"b.{k + 1}"] = b_til[:, k]
    for k in range(Kpsi - 1):
        out[f"c.{k + 1}"] = ce[:, k + 1]
        out[f"d.{k + 1}"] = d_til[:, k + 1]
    out["c_0"] = ce[:, 0]
    out["d_0"] = d_til[:, 0]
    out["x_p_bar"] = np.einsum("ni,ij,nj->n", b_til, Gvq, a)
    out["x_psi_bar"] = np.einsum("ni,ij,nj->n", d_til, Gse, ce)
    out["flip_q"] = (out["x_p_bar"] < 0).astype(int)
    out["flip_psi"] = (out["x_psi_bar"] < 0).astype(int)
    sq = np.sqrt(TD["vhi"] - TD["vlo"])
    for i in range(1, Ns + 1):
        out[f"colr.{i}"] = df["c_bar"].to_numpy() + df[f"c_dev.{i}"].to_numpy()
        out[f"x_s_tot.{i}"] = df[f"x_s.{i}"].to_numpy() + df["b_0"].to_numpy() / sq
        out[f"x_p.{i}"] = df[f"x_p_dev.{i}"].to_numpy()
        out[f"x_psi.{i}"] = df[f"x_psi_dev.{i}"].to_numpy()
        out[f"delta_t.{i}"] = df["mu_delta"].to_numpy() + df[f"d_dev.{i}"].to_numpy()
        out[f"alpha.{i}"] = out["d_0"] + out[f"x_psi.{i}"] * out["c_0"]
    return pd.DataFrame(out, index=df.index)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data")
    ap.add_argument("--chains", nargs="*")
    ap.add_argument("--names")
    ap.add_argument("--out")
    ap.add_argument("--check", help="a CmdStan rot_xgq run directory to compare against")
    args = ap.parse_args()

    if args.check:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from dgsn.viz import run as R
        r = R.load(args.check)
        TD = DJ.build(r.data)
        sub = r.draws.iloc[::97].reset_index(drop=True)
        got = derive(TD, sub)
        worst = 0.0
        for c in got.columns:
            if c in sub.columns:
                d = np.abs(got[c].to_numpy() - sub[c].to_numpy()).max()
                worst = max(worst, d)
                if d > 1e-5:
                    print("MISMATCH", c, d)
        print(f"{len(sub)} draws, {len(got.columns)} columns, worst |diff| {worst:.2e}")
        return

    d = json.loads(Path(args.data).read_text())
    TD = DJ.build(d)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for p in sorted(args.chains):
        c = int(Path(p).name.split("-c")[1].split(".")[0])
        df = pd.read_csv(p)
        df = pd.concat([df, derive(TD, df)], axis=1)
        df.insert(0, "chain", c)
        df["draw"] = df["draw"].astype(int)
        frames.append(df)
        print(p, len(df), "draws", flush=True)
    draws = pd.concat(frames, ignore_index=True)
    draws.to_parquet(out / "draws.parquet")
    shutil.copy(args.data, out / "data.json")
    if args.names:
        shutil.copy(args.names, out / "names.json")
    print("wrote", out, draws.shape)


if __name__ == "__main__":
    main()
