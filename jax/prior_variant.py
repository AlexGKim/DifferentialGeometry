"""Re-optimise multistart end points under a changed prior (2026-12-16).

    python jax/prior_variant.py --data VARIANT.json --x POOL/start-k/x.npy --out OUTPOOL/start-k

Same as `multistart.py run` but starts from an existing end point x (in VARIANT.json's own coordinates, i.e. a
variant that keeps the base file's w0 and L) instead of an init file: screen, map-ident L-BFGS, screen, then the
diagonal -Hessian, and end.json / x.npy / inv_metric.npy in the layout `multistart.py select` reads."""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, jax.numpy as jnp
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dgsn_jax_mean3 as M3
from multistart import start_phase, diag_neg_hessian, inv_metric
ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--x', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--map-iters', type=int, default=20000)
A = ap.parse_args()
TD = M3.build(json.load(open(A.data))); logp, constrain, dim, _ = M3.make_logp(TD)
lg = lambda m: print(m, flush=True); t0 = time.time()
x = jnp.asarray(np.load(A.x)); lg(f'from {A.x}: lp under the variant {float(logp(x)):.2f}')
x = start_phase(TD, logp, constrain, M3.unconstrain, x, A.map_iters, 1, 1, log=lg)
h = diag_neg_hessian(logp, x, dim); imm = inv_metric(h); lp = float(logp(x)); lm = lp + 0.5 * float(np.sum(np.log(imm)))
os.makedirs(A.out, exist_ok=True); np.save(f'{A.out}/x.npy', np.asarray(x)); np.save(f'{A.out}/inv_metric.npy', imm)
p = constrain(x)[0]
info = dict(init=A.x, lp=lp, logmass=lm, n_nonpos_h=int((h <= 0).sum()), dim=dim, seconds=time.time() - t0,
            mu_delta=float(p['mu_delta']), d_til3=float(p['d_til'][2]), d0=float(p['d_til'][0]))
json.dump(info, open(f'{A.out}/end.json', 'w'), indent=1)
lg(f'end: lp {lp:.2f} log mass {lm:.2f}; mu_delta {info["mu_delta"]:.3f} d0 {info["d0"]:.3f}; {info["seconds"]:.0f}s')
