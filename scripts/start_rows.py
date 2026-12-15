"""Write each multistart end point (pool/start-k/x.npy) as a one-row draws.csv, warm_nuts' columns, so the
draw-reading diagnostics (mean3_gmax_fwd.py, ms_report-style tables) apply to optima (2026-12-15).

    python scripts/start_rows.py --data DATA --pool POOL      # writes POOL/start-k/row.csv
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, jax.numpy as jnp
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'jax'))
import dgsn_jax_mean3 as M3
ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--pool', required=True)
a = ap.parse_args()
TD = M3.build(json.load(open(a.data))); logp, constrain, dim, _ = M3.make_logp(TD)
for d in sorted((p for p in Path(a.pool).glob('start-*') if p.is_dir()), key=lambda p: int(p.name.split('-')[1])):
    if not (d / 'x.npy').exists(): continue
    x = jnp.asarray(np.load(d / 'x.npy')); cons = constrain(x)[0]; names, vals = [], []
    for k, v in cons.items():
        v = np.atleast_1d(np.asarray(v)); names += [k] if v.size == 1 and k in ('c_bar', 'b_0', 'mu_delta') else [f'{k}.{i+1}' for i in range(v.size)]
        vals += list(v.ravel())
    pd.DataFrame([[1, float(logp(x)), 1.0, 0, 0.0] + vals], columns=['draw', 'lp__', 'accept_stat__', 'n_leapfrog__', 'divergent__'] + names).to_csv(d / 'row.csv', index=False)
    print(d.name, 'lp', round(float(logp(x)), 2), 'd_til.1', round(float(cons['d_til'][0]), 4), 'mean delta_t', round(float(np.mean(cons['delta_t'])), 4))
