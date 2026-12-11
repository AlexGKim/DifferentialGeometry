"""Convergence summary of a warm_nuts.py run: R-hat and bulk ESS by block, divergences,
chain-mean spread of w_coef, and one named object's per-chain state.

    PYTHONPATH=src python scripts/stage4_diag.py runs/X [ZTF name]
"""
import json, sys
import numpy as np, pandas as pd
from dgsn.stan.diag import rhat, ess_bulk

O = sys.argv[1]; obj = sys.argv[2] if len(sys.argv) > 2 else None
D = [pd.read_csv(f'{O}/c{c}/draws.csv') for c in (1, 2, 3, 4)]
n = min(len(d) for d in D); D = [d.iloc[:n] for d in D]
cols = [c for c in D[0].columns if not c.endswith('__') and c != 'draw']
A = np.stack([d[cols].to_numpy() for d in D])
r = np.array([rhat(A[..., j]) for j in range(A.shape[-1])]); e = np.array([ess_bulk(A[..., j]) for j in range(A.shape[-1])])
print(f'draws per chain {n}; {len(cols)} parameters: max R-hat {np.nanmax(r):.3f}, >1.01 {(r > 1.01).sum()}, '
      f'>1.05 {(r > 1.05).sum()}, min bulk ESS {np.nanmin(e):.0f}')
for g in ('w_coef', 'x_psi_dev', 's_psi', 'c_dev', 'x_s', 'x_p_dev', 'd_dev', 'm_peak', 'z_off'):
    m = np.array([c.startswith(g + '.') for c in cols])
    if m.any():
        print(f'  {g:10s} n {m.sum():4d}  max R-hat {np.nanmax(r[m]):.3f}  min ESS {np.nanmin(e[m]):.0f}')
print('worst', [(cols[i], round(float(r[i]), 3)) for i in np.argsort(-np.nan_to_num(r))[:6]])
lp = np.stack([d.lp__.to_numpy() for d in D])
print(f'lp R-hat {rhat(lp):.3f}; chain means {lp.mean(1).round(1)}')
print('divergences', [int(d.divergent__.sum()) for d in D], ' median leapfrogs', [int(d.n_leapfrog__.median()) for d in D])
w = [c for c in cols if c.startswith('w_coef.')]; W = np.stack([d[w].to_numpy() for d in D]); sd = W.reshape(-1, len(w)).std(0); mu = W.mean(1)
print('w_coef: max over coefficients of |chain mean a - chain mean b| / sd:',
      {f'{a + 1}-{b + 1}': round(float(np.max(np.abs(mu[a] - mu[b]) / sd)), 2) for a in range(4) for b in range(a + 1, 4)})
if obj:
    k = json.load(open(f'{O}/names.json')).index(obj) + 1
    print(obj, {b: [round(float(d[f'{b}.{k}'].mean()), 3) for d in D] for b in ('m_peak', 'x_s', 'x_psi_dev')})
