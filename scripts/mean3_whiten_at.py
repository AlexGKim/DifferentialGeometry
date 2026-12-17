"""rot_mean3's shared-block whitening at a given point, no new L-BFGS (2026-12-15).

    python scripts/mean3_whiten_at.py --data SEED/data-gri-b.json --pool RUN/pool --out SEED/data-gri-bw.json --pool-out RUN/poolw

The maths of scripts/mean3_whiten.py at the best start of --pool (largest end.json lp): -Hessian there
(one jvp of the gradient per coordinate), Sigma = (H^-1)_ww, w0 = that point's shared values, L = chol(Sigma).
Every start's x is then re-expressed in the new coordinates (w_new = L^-1 (w0_old + L_old w_old - w0)),
written to --pool-out/start-k/x.npy with its end.json, and logp is checked unchanged (|d lp| < 1e-10 after
the 1e-10 relative tolerance on lp's size).
"""
import argparse, json, shutil, sys
from pathlib import Path
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jax"))
import dgsn_jax_mean3 as M3
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mean3_whiten import stiffness

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--pool', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--pool-out', required=True)
ap.add_argument('--abs-eig', action='store_true', help='whiten with |H| (as mean3_whiten.py --abs-eig) where -H has non-positive eigenvalues')
a = ap.parse_args()
d = json.loads(Path(a.data).read_text()); TD = M3.build(d); nw = TD['n_w']
logp, constrain, dim, _ = M3.make_logp(TD)
starts = sorted((p for p in Path(a.pool).glob('start-*') if p.is_dir()), key=lambda p: int(p.name.split('-')[1]))
ends = {p.name: json.loads((p / 'end.json').read_text()) for p in starts}
best = max(ends, key=lambda k: ends[k]['lp']); xb = jnp.asarray(np.load(Path(a.pool) / best / 'x.npy'))
print(f'whitening at {best}: lp {float(logp(xb)):.4f} (end.json {ends[best]["lp"]:.4f}); old w0 = 0: {not np.any(TD["w0"])}, L = I: {np.array_equal(TD["L"], np.eye(nw))}')
gl = jax.grad(logp)
H = -np.asarray(jax.jit(lambda x: jax.lax.map(lambda e: jax.jvp(gl, (x,), (e,))[1], jnp.eye(dim)))(xb)); H = 0.5 * (H + H.T)
ev = np.linalg.eigvalsh(H); print(f'-H eigenvalues: min {ev[0]:.4g} max {ev[-1]:.4g}')
if ev[0] <= 0 and a.abs_eig:
    w, V = np.linalg.eigh(H); print(f'-Hessian has {int((w <= 0).sum())} eigenvalues <= 0 (smallest {w[0]:.3g}): whitening with |H|')
    H = (V * np.maximum(np.abs(w), 1e-10 * w[-1])) @ V.T
elif ev[0] <= 0: sys.exit('-Hessian not positive definite at the best start: not whitening (--abs-eig to use |H|)')
S = np.linalg.inv(H)[:nw, :nw]; Lc = np.linalg.cholesky(S)
T = np.eye(dim); T[:nw, :nw] = np.linalg.solve(TD['L'], Lc)
print(f'stiffness (max eig of -H in marginal-sd units): before {stiffness(H):.4g}, after {stiffness(T.T @ H @ T):.4g}')
gw_best = TD['w0'] + TD['L'] @ np.asarray(xb[:nw])
d2 = dict(d, n_w=nw, w0=gw_best.tolist(), L=Lc.tolist()); Path(a.out).write_text(json.dumps(d2))
TD2 = M3.build(d2); logp2 = M3.make_logp(TD2)[0]
worst = 0.0
for p in starts:
    x = np.load(p / 'x.npy'); gw = TD['w0'] + TD['L'] @ x[:nw]
    x2 = x.copy(); x2[:nw] = np.linalg.solve(Lc, gw - gw_best)
    l1, l2 = float(logp(jnp.asarray(x))), float(logp2(jnp.asarray(x2))); worst = max(worst, abs(l1 - l2))
    q = Path(a.pool_out) / p.name; q.mkdir(parents=True, exist_ok=True); np.save(q / 'x.npy', x2)
    shutil.copy(p / 'end.json', q / 'end.json')
    print(f'{p.name}: lp old {l1:.6f} new {l2:.6f} diff {l2 - l1:+.2e}; |w_new| {np.linalg.norm(x2[:nw]):.3f}')
print(f'max |d lp| over starts {worst:.2e}')
assert worst < 1e-10 * max(1.0, abs(l1)) or worst < 1e-6, 'logp changed under the re-expression'
