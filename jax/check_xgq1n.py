"""Gate for rot_xgq1n (one turning direction, normal amplitude prior):
JAX against Stan's log_prob, with Jacobian.

Points are stored draws of a rot_xgq run (warm_nuts draws.csv, gz allowed) with
s_psi drawn from U(0.3, 5) so the new prior terms are exercised.
Pass: relative |d lp| < 1e-12, relative gradient difference < 1e-7.

    python jax/check_xgq1n.py --data runs/X/data.json --csv runs/X/draws-c1.csv.gz
"""
import argparse, json, os, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dgsn_jax import build, csv_draw
from dgsn_jax1n import make_logp1n, unconstrain1n
from cmdstanpy import CmdStanModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from dgsn.stan.rot_defaults import with_rot_defaults
ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--csv', required=True)
ap.add_argument('--draws', type=int, default=4); ap.add_argument('--seed', type=int, default=0)
A = ap.parse_args()
d = with_rot_defaults(json.load(open(A.data)))
tmp = Path(tempfile.mkdtemp()); (tmp / 'd.json').write_text(json.dumps(d))
TD = build(d)
logp, _, dim = make_logp1n(TD)
vg = jax.jit(jax.value_and_grad(logp))
opts = {"STAN_THREADS": True}
if sys.platform == "darwin" and Path("/usr/bin/clang++").exists():
    opts["CXX"] = "/usr/bin/clang++"
sm = CmdStanModel(stan_file=ROOT / 'stan' / 'rot_xgq1n.stan',
                  stanc_options={"include-paths": [str(ROOT / 'stan')]}, cpp_options=opts)
df = pd.read_csv(A.csv)
rng = np.random.default_rng(A.seed)
nm = ('w_coef', 'm_peak', 'c_bar', 'c_dev', 'b_0', 'x_s', 'x_p_dev', 'x_psi_dev', 'mu_delta', 'd_dev', 'sigma_b', 'z_zp', 'z_off')
worst = dict(lp=0.0, grad=0.0)
for _, row in df.iloc[-A.draws:].iterrows():
    p = csv_draw(row, names=nm)
    for b in ['c_dev', 'x_s', 'x_p_dev', 'x_psi_dev', 'd_dev']:
        p[b] = p[b] - p[b].mean()
    p['s_psi'] = float(rng.uniform(0.3, 5.0))
    lj, gj = vg(jnp.asarray(unconstrain1n(TD, p)))
    sp = {k: (np.asarray(v).tolist() if np.size(v) != 1 or k in ('z_zp', 'z_off', 'sigma_b', 'm_peak') else float(np.ravel(v)[0]))
          for k, v in p.items()}
    ls = sm.log_prob(sp, str(tmp / 'd.json'), jacobian=True, sig_figs=18)
    gs = ls.iloc[0, 1:].to_numpy(float)
    assert gs.shape == (dim,), (gs.shape, dim)
    rl = abs(float(lj) - ls.iloc[0, 0]) / abs(ls.iloc[0, 0])
    rg = np.max(np.abs(np.asarray(gj) - gs)) / np.max(np.abs(gs))
    worst['lp'] = max(worst['lp'], rl); worst['grad'] = max(worst['grad'], rg)
    print(f"lp jax {float(lj):.9f} stan {ls.iloc[0, 0]:.9f} rel {rl:.2e}  grad rel {rg:.2e}")
ok = worst['lp'] < 1e-12 and worst['grad'] < 1e-7
print('worst', worst, 'PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
