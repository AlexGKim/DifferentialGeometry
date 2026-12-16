"""Continue the xgq1n start-phase L-BFGS from multistart end points, with a larger evaluation budget (2026-12-16).
    python jax/xgq1n_continue.py --data DATA --pool POOL [--maxfun 200000]
scipy's L-BFGS-B stops at 15000 function evaluations by default, and three of n73x's eight start phases
stopped there.  Reports lp, mu_delta and how far each end moved."""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, jax, jax.numpy as jnp
from scipy.optimize import minimize
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from dgsn.stan.rot_defaults import with_rot_defaults
from dgsn_jax import build
from dgsn_jax1n import make_logp1n
ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--pool', required=True)
ap.add_argument('--maxfun', type=int, default=200000); a = ap.parse_args()
TD = build(with_rot_defaults(json.load(open(a.data)))); logp, con, dim = make_logp1n(TD)
nvg = jax.jit(jax.value_and_grad(lambda t: -logp(t)))
for p in sorted((q for q in Path(a.pool).glob('start-*') if q.is_dir()), key=lambda q: int(q.name.split('-')[1])):
    x0 = np.load(p / 'x.npy')
    r = minimize(lambda t: tuple(np.asarray(v, float) for v in nvg(jnp.asarray(t))), x0, jac=True, method='L-BFGS-B',
                 options=dict(maxiter=100000, maxfun=a.maxfun))
    q = con(jnp.asarray(r.x))[0]
    print(f'{p.name}: lp {-float(nvg(jnp.asarray(x0))[0]):.2f} -> {-r.fun:.2f} ({r.nit} it, {r.message}); mu_delta {float(np.squeeze(q["mu_delta"])):+.3f}; |dx| {np.linalg.norm(r.x - x0):.2f}', flush=True)
    np.save(p / 'x_cont.npy', r.x)
