"""Object 153 (ZTF19aaujzqh): at the final draw of each n441 chain, compare log p with its
current per-object values against values taken from the 442-object r153 run (the x_s ~ 0.17 state),
then maximise each over the object's six per-object values with everything else fixed.

    PYTHONPATH=src python scripts/stage4_swap153.py runs/stage4-n441/xgq1n-n441 runs/stage4-rescue/xgq1n-kc12mixchip-n442-r153
"""
import json, sys, numpy as np, pandas as pd
from scipy.optimize import minimize
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'jax'))
import jax; jax.config.update("jax_enable_x64", True); import jax.numpy as jnp
from dgsn_jax import build, csv_draw
from dgsn_jax1n import make_logp1n, unconstrain1n
O, S = sys.argv[1], sys.argv[2]
nm = ('w_coef', 'm_peak', 'c_bar', 'c_dev', 'b_0', 'x_s', 'x_p_dev', 'x_psi_dev', 'mu_delta', 'd_dev', 'sigma_b', 'z_zp', 'z_off', 's_psi')
CEN = ['c_dev', 'x_s', 'x_p_dev', 'x_psi_dev', 'd_dev']; OBJ = ['m_peak'] + CEN
TD = build(json.load(open(f'{O}/data.json'))); l = jax.jit(make_logp1n(TD)[0])
k = json.load(open(f'{O}/names.json')).index('ZTF19aaujzqh'); ks = json.load(open(f'{S}/names.json')).index('ZTF19aaujzqh')
def cen(p):
    for b in CEN: p[b] = p[b] - p[b].mean()
    return p
alt = []
for c in (1, 2, 3, 4):
    q = cen(csv_draw(pd.read_csv(f'{S}/c{c}/draws.csv').iloc[-1], names=nm)); alt.append({b: float(q[b][ks]) for b in OBJ})
print('alt states from r153:', [round(a['x_s'], 3) for a in alt])
def lp_at(p, v):
    q = {b: np.array(p[b], float) for b in p}
    for b, x in zip(OBJ, v): q[b][k] = x
    # keep sum-to-zero by spreading the change over the others, as the gauge does
    for b in CEN:
        q[b] = q[b] - (q[b].sum() - 0.0) / len(q[b]) * (np.arange(len(q[b])) != k) * len(q[b]) / (len(q[b]) - 1)
    return float(l(jnp.asarray(unconstrain1n(TD, q))))
for c in (1, 2, 3, 4):
    row = pd.read_csv(f'{O}/c{c}/draws.csv').iloc[-1]; p = cen(csv_draw(row, names=nm))
    v0 = np.array([p[b][k] for b in OBJ]); l0 = lp_at(p, v0); assert abs(l0 - row.lp__) < 1e-6 * abs(row.lp__), (l0, row.lp__)
    v1 = np.array([alt[c - 1][b] for b in OBJ]); l1 = lp_at(p, v1)
    f = lambda v: -lp_at(p, v)
    o0 = minimize(f, v0, method='Powell', options=dict(xtol=1e-5, ftol=1e-6, maxfev=4000))
    o1 = minimize(f, v1, method='Powell', options=dict(xtol=1e-5, ftol=1e-6, maxfev=4000))
    print(f'c{c}: current lp {l0:.2f} (x_s {v0[2]:.3f}) | alt as-is {l1:.2f} (x_s {v1[2]:.3f}) | '
          f'optimised: current-state {-o0.fun:.2f} (x_s {o0.x[2]:.3f}, m {o0.x[0]:.3f}) alt-state {-o1.fun:.2f} (x_s {o1.x[2]:.3f}, m {o1.x[0]:.3f}) | alt - current {(-o1.fun) - (-o0.fun):+.2f}')
