"""Rank-normalised split R-hat (bulk and folded, Vehtari et al. 2021) over chains' draws.csv (2026-12-14).

    python scripts/conv_rhat.py c1/draws.csv c2/draws.csv ... [--skip 0]

Reports max R-hat over the global parameters (everything not indexed by object)
and separately over per-object parameters, the worst columns, lp__ by chain,
and divergences.
"""
import argparse, json
import numpy as np, pandas as pd
from scipy.stats import rankdata, norm

PER_OBJ = ('m_peak', 'c_dev', 'ci_dev', 'x_s', 'd_dev', 'delta_t', 'x_s_tot', 'colr', 'cri', 'z_zp', 'z_off',
           'x_p_dev', 'x_psi_dev', 'x_p', 'x_psi')


def rhat(x):
    m, n = x.shape; h = n // 2; x = np.concatenate([x[:, :h], x[:, h:2 * h]])
    def r(z):
        n = z.shape[1]; W = z.var(1, ddof=1).mean(); B = n * z.mean(1).var(ddof=1)
        return np.sqrt(((n - 1) / n * W + B / n) / W) if W > 0 else np.nan
    z = lambda v: norm.ppf((rankdata(v).reshape(v.shape) - 0.375) / (v.size + 0.25))
    return max(r(z(x)), r(z(np.abs(x - np.median(x)))))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('draws', nargs='+'); ap.add_argument('--skip', type=int, default=0)
    ap.add_argument('--top', type=int, default=8); ap.add_argument('--json', default=None)
    a = ap.parse_args()
    D = [pd.read_csv(f) for f in a.draws]; n = min(len(d) for d in D)
    D = [d.iloc[a.skip:n] for d in D]
    cols = [c for c in D[0].columns if not c.endswith('__') and c != 'draw' and D[0][c].std() > 0]
    R = pd.Series({c: rhat(np.array([d[c].to_numpy() for d in D])) for c in cols}).sort_values(ascending=False)
    g = [c for c in R.index if c.split('.')[0] not in PER_OBJ]
    o = [c for c in R.index if c.split('.')[0] in PER_OBJ]
    lp = [round(float(d['lp__'].mean()), 1) for d in D]
    div = [int(d['divergent__'].sum()) for d in D]
    print(f"{len(D)} chains x {n - a.skip} draws; lp by chain {lp}; divergent {div}; R-hat(lp) {rhat(np.array([d['lp__'].to_numpy() for d in D])):.3f}")
    print(f"global: max {R[g].max():.3f}, n>1.01 {int((R[g] > 1.01).sum())}/{len(g)}; worst " +
          ", ".join(f"{c} {R[c]:.3f}" for c in g[:a.top]))
    if o:
        print(f"per-object: max {R[o].max():.3f}, n>1.01 {int((R[o] > 1.01).sum())}/{len(o)}; worst " +
              ", ".join(f"{c} {R[c]:.3f}" for c in o[:a.top]))
    if a.json:
        json.dump(dict(lp=lp, div=div, glob_max=float(R[g].max()), obj_max=float(R[o].max()) if o else None,
                       glob_top={c: float(R[c]) for c in g[:20]}, obj_top={c: float(R[c]) for c in o[:20]}), open(a.json, 'w'))


if __name__ == '__main__':
    main()
