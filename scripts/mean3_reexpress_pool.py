"""Re-express a multistart pool's end points from one (w0, L) to another (2026-12-15).
    python scripts/mean3_reexpress_pool.py --old OLD.json --new NEW.json --pool POOL --pool-out POOL2
w_new = L_new^-1 (w0_old + L_old w_old - w0_new); every other coordinate unchanged; logp checked."""
import argparse, json, shutil, sys
from pathlib import Path
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jax"))
import dgsn_jax_mean3 as M3
ap = argparse.ArgumentParser(); [ap.add_argument(f'--{k}', required=True) for k in ('old', 'new', 'pool', 'pool-out')]
a = ap.parse_args()
T1, T2 = M3.build(json.load(open(a.old))), M3.build(json.load(open(a.new))); l1, l2 = M3.make_logp(T1)[0], M3.make_logp(T2)[0]; nw = T1['n_w']
worst = 0.0
for p in sorted((q for q in Path(a.pool).glob('start-*') if q.is_dir()), key=lambda q: int(q.name.split('-')[1])):
    x = np.load(p / 'x.npy'); x2 = x.copy(); x2[:nw] = np.linalg.solve(T2['L'], T1['w0'] + T1['L'] @ x[:nw] - T2['w0'])
    d = abs(float(l1(jnp.asarray(x))) - float(l2(jnp.asarray(x2)))); worst = max(worst, d)
    q = Path(a.pool_out) / p.name; q.mkdir(parents=True, exist_ok=True); np.save(q / 'x.npy', x2); shutil.copy(p / 'end.json', q / 'end.json')
    print(f'{p.name}: |d lp| {d:.2e}  |w_new| {np.linalg.norm(x2[:nw]):.2f}')
print(f'max |d lp| {worst:.2e}'); assert worst < 1e-6
