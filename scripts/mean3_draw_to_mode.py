"""L-BFGS from stored draws to the nearest mode, as the --map-ident start phase does (no screen).

    python scripts/mean3_draw_to_mode.py --data jax/seeds/conv/n60v/data-gri-v.json --draws c1/draws.csv c2/draws.csv ...

For each draws file, its last draw is mapped to unconstrained coordinates and optimised; reports lp,
P(0) = d_til.1, Q(0) = e_til.1, |(P(0), Q(0))| and mu_delta before and after (2026-12-15).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, jax.numpy as jnp
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'jax'))
import dgsn_jax_mean3 as M3
from multistart import start_phase

KEYS = ('b_til', 'd_til', 'e_til', 'm_peak', 'c_dev', 'ci_dev', 'x_s', 'd_dev', 'sigma_b', 'z_zp', 'z_off', 'ci_bar')
ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--draws', nargs='+', required=True)
ap.add_argument('--iters', type=int, default=20000)
a = ap.parse_args()
TD = M3.build(json.load(open(a.data))); logp, constrain, dim, _ = M3.make_logp(TD)
def summ(x):
    p = constrain(jnp.asarray(x))[0]; P0, Q0 = float(p['d_til'][0]), float(p['e_til'][0])
    return f"lp {float(logp(jnp.asarray(x))):.2f}  P(0) {P0:+.2f}  Q(0) {Q0:+.2f}  |v0| {np.hypot(P0, Q0):.2f}  mu_delta {float(p['mu_delta']):+.3f}"
for f in a.draws:
    r = pd.read_csv(f).iloc[-1]
    g = lambda k: np.array([r[c] for c in r.index if c.split('.')[0] == k and '.' in c])
    p = {k: g(k) for k in KEYS}
    for k in ('c_bar', 'b_0', 'mu_delta'): p[k] = float(r[k])
    x = jnp.asarray(M3.unconstrain(TD, p))
    print(f"{f} draw {int(r['draw'])}: {summ(x)}", flush=True)
    xm = start_phase(TD, logp, constrain, M3.unconstrain, x, a.iters, 1, 0, log=lambda m: print('   ', m, flush=True))
    print(f"    -> mode: {summ(xm)}", flush=True)
