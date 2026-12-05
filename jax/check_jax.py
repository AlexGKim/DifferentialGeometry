"""Gate for jax/dgsn_jax.py: same lp and gradient as stan/rot_xgq.stan.

Evaluates both at stored draws of a run, Stan through CmdStan's log_prob
method (jacobian on, which is what the sampler sees) and JAX through
jax.value_and_grad, and reports the worst differences and the JAX time per
gradient.  Pass: |d lp| < 1e-8 and relative gradient difference < 1e-7.

    python jax/check_jax.py [--run runs/xgq-kc8-k812-n60] [--draws 4] [--set mix_eps=0.01 xpsi_box=50]
"""
import argparse, json, os, sys, tempfile, time
from pathlib import Path
import numpy as np, pandas as pd
import jax, jax.numpy as jnp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dgsn_jax import build, make_logp, unconstrain, csv_draw
from cmdstanpy import CmdStanModel

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument('--run', default='runs/xgq-kc8-k812-n60')
ap.add_argument('--draws', type=int, default=4)
ap.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE',
                help='override data entries, e.g. --set mix_eps=0.01 xpsi_box=50')
A = ap.parse_args()
run = ROOT / A.run
sys.path.insert(0, str(ROOT / 'src'))
from dgsn.stan.rot_defaults import with_rot_defaults
d = with_rot_defaults(json.load(open(run / 'data.json')))
for kv in A.set:
    k, v = kv.split('='); d[k] = float(v)
data = str(Path(tempfile.mkdtemp()) / 'data.json'); Path(data).write_text(json.dumps(d))
TD = build(d)
logp, constrain, dim = make_logp(TD)
vg = jax.jit(jax.value_and_grad(logp))
opts = {"STAN_THREADS": True}
if sys.platform == "darwin" and Path("/usr/bin/clang++").exists():
    opts["CXX"] = "/usr/bin/clang++"
sm = CmdStanModel(stan_file=ROOT / 'stan' / 'rot_xgq.stan',
                  stanc_options={"include-paths": [str(ROOT / 'stan')]}, cpp_options=opts)
csv = sorted(run.glob('rot_xgq-[1-9].csv'))[0]
df = pd.read_csv(csv, comment='#').iloc[-A.draws:]
wl = wg = 0.0
for _, r in df.iterrows():
    p = csv_draw(r)
    for b in ['c_dev', 'x_s', 'x_p_dev', 'x_psi_dev', 'd_dev']:
        p[b] = p[b] - p[b].mean()
    x = unconstrain(TD, p)
    lj, gj = vg(jnp.asarray(x))
    sp = {k: (v.tolist() if v.size > 1 else float(v[0])) for k, v in p.items()}
    ls = sm.log_prob(sp, data, jacobian=True, sig_figs=18)
    gs = ls.iloc[0, 1:].to_numpy(float)
    wl = max(wl, abs(float(lj) - ls.iloc[0, 0]))
    wg = max(wg, np.max(np.abs(np.asarray(gj) - gs)) / np.max(np.abs(gs)))
x = jnp.asarray(x); vg(x)[0].block_until_ready(); t = time.perf_counter(); n = 0
while time.perf_counter() - t < 5:
    vg(x)[0].block_until_ready(); n += 1
print(f'{len(df)} draws: max |d lp| {wl:.2e}, max relative gradient difference {wg:.2e}; '
      f'JAX {(time.perf_counter()-t)/n*1e3:.2f} ms/gradient on {jax.devices()[0]}')
ok = wl < 1e-8 and wg < 1e-7
print('PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
