"""Re-whiten rot_mean3's shared block from posterior draws (2026-12-15).

    python scripts/mean3_rewhiten_draws.py --data jax/seeds/conv/n60bw/data-gri-b.json \
        --draws c1/draws.csv c2/draws.csv c4/draws.csv --out jax/seeds/conv/n60bw2/data-gri-b.json

Why.  n60bw's chains agree in lp but drift along a ridge in the curvature
coefficients that the start-of-run whitening (L = chol of the mode's
marginal inverse Hessian) does not scale: R-hat 1.33 on d_til after 3 x 1000
draws.  The pooled draws measure that ridge directly.

What.  Map each draw's shared values into the current coordinates,
w = L^-1 (g - w0); take the sample mean mbar and covariance S of w over the
pooled draws and M = chol(S); then w0' = w0 + L mbar and L' = L M, so that
g = w0' + L' w' with w' = M^-1 (w - mbar).  A constant affine map: the
posterior is unchanged, only the coordinates NUTS sees.  Checked: logp at
stored draws in the old and new coordinates agree (they differ by nothing,
since the model adds no log-det for the linear map).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jax"))
import dgsn_jax_mean3 as M3

KEYS = ('b_til', 'd_til', 'e_til', 'm_peak', 'c_dev', 'ci_dev', 'x_s', 'd_dev', 'sigma_b', 'z_zp', 'z_off', 'ci_bar')


def draw_params(row):
    g = lambda k: np.array([row[c] for c in row.index if c.split('.')[0] == k and '.' in c])
    p = {k: g(k) for k in KEYS}
    for k in ('c_bar', 'b_0', 'mu_delta'): p[k] = float(row[k])
    return p


ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--draws', nargs='+', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--ncheck', type=int, default=5)
a = ap.parse_args()
d = json.loads(Path(a.data).read_text()); TD = M3.build(d)
df = pd.concat([pd.read_csv(f) for f in a.draws], ignore_index=True)
L, w0 = TD['L'], TD['w0']
G = np.array([M3.global_vector(TD, draw_params(r)) for _, r in df.iterrows()])
W = np.linalg.solve(L, (G - w0).T).T
mbar = W.mean(0); S = np.cov(W, rowvar=False); M = np.linalg.cholesky(S)
w0n = w0 + L @ mbar; Ln = L @ M
ev = np.linalg.eigvalsh(S)
print(f"{len(df)} draws, n_w {len(mbar)}; |mbar| max {np.abs(mbar).max():.3f}; eig(S) of w: min {ev.min():.3e} max {ev.max():.3e}")
print("largest sd of w (old coords):", ', '.join(f"{v:.2f}" for v in np.sort(np.sqrt(np.diag(S)))[::-1][:6]))
dn = {**d, 'w0': w0n.tolist(), 'L': Ln.tolist()}
TDn = M3.build(dn)
lp_o = jax.jit(M3.make_logp(TD)[0]); lp_n = jax.jit(M3.make_logp(TDn)[0])
idx = np.linspace(0, len(df) - 1, a.ncheck).astype(int)
worst = 0.0
for i in idx:
    p = draw_params(df.iloc[i])
    # delta_t etc. are derived; unconstrain needs only the sampled blocks
    xo = M3.unconstrain(TD, p); xn = M3.unconstrain(TDn, p)
    vo, vn = float(lp_o(jnp.asarray(xo))), float(lp_n(jnp.asarray(xn)))
    worst = max(worst, abs(vo - vn) / abs(vo))
    print(f"draw {i}: lp old {vo:.10f} new {vn:.10f} diff {vo - vn:+.3e}  (stored lp__ {df.lp__.iloc[i]:.4f})")
print(f"max relative difference {worst:.2e}")
if worst > 1e-10:
    sys.exit("logp mismatch above 1e-10: not writing")
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(dn))
print("wrote", a.out)
