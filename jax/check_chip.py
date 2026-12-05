"""Gate for the per-chip terms: JAX against Stan's log_prob on a data.json that has them.

Points are stored draws of an earlier run (a CmdStan CSV, which has no z_zp or
z_off), with z_zp and z_off drawn N(0, 1) so that every chip term is active.
Also checks that z = 0 reproduces the same data's density without the chip keys.
Pass: relative |d lp| < 1e-12 and relative gradient difference < 1e-7.

    python jax/check_chip.py --data runs/X-chip/data.json --csv runs/X/rot_xgq-1.csv
"""
import argparse, json, os, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dgsn_jax import build, make_logp, unconstrain, csv_draw
from cmdstanpy import CmdStanModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from dgsn.stan.rot_defaults import with_rot_defaults
ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True)
ap.add_argument('--csv', default=None, help='a CmdStan CSV of a run without the chip terms')
ap.add_argument('--inits', nargs='*', default=[], help='or constrained points (inits-c.json)')
ap.add_argument('--draws', type=int, default=4)
ap.add_argument('--seed', type=int, default=0)
A = ap.parse_args()
d = with_rot_defaults(json.load(open(A.data)))
old = with_rot_defaults({k: v for k, v in d.items() if k not in ('N_grp', 'grp', 'zp_sd', 'off_sd')})
tmp = Path(tempfile.mkdtemp())
(tmp / 'chip.json').write_text(json.dumps(d)); (tmp / 'old.json').write_text(json.dumps(old))
TD, TDo = build(d), build(old)
logp, _, dim = make_logp(TD); logpo, _, dimo = make_logp(TDo)
vg = jax.jit(jax.value_and_grad(logp))
opts = {"STAN_THREADS": True}
if sys.platform == "darwin" and Path("/usr/bin/clang++").exists():
    opts["CXX"] = "/usr/bin/clang++"
sm = CmdStanModel(stan_file=ROOT / 'stan' / 'rot_xgq.stan',
                  stanc_options={"include-paths": [str(ROOT / 'stan')]}, cpp_options=opts)
if A.csv:
    pts = [csv_draw(r) for _, r in pd.read_csv(A.csv, comment='#').iloc[-A.draws:].iterrows()]
else:
    pts = [{k: np.atleast_1d(np.asarray(v, float)) for k, v in json.load(open(f)).items()} for f in A.inits]
rng = np.random.default_rng(A.seed); ng = TD['N_grp']
wl = wg = w0 = 0.0
for p in pts:
    p = {k: v for k, v in p.items() if k not in ('z_zp', 'z_off')}
    for b in ['c_dev', 'x_s', 'x_p_dev', 'x_psi_dev', 'd_dev']:
        p[b] = p[b] - p[b].mean()
    x0 = unconstrain(TD, p)                       # z = 0
    w0 = max(w0, abs(float(logp(jnp.asarray(x0))) - float(logpo(jnp.asarray(x0[:dimo])))))
    p['z_zp'] = rng.normal(size=ng); p['z_off'] = rng.normal(size=ng)
    x = unconstrain(TD, p)
    lj, gj = vg(jnp.asarray(x))
    sp = {k: (np.asarray(v).tolist() if np.size(v) != 1 or k in ('z_zp', 'z_off', 'sigma_b', 'm_peak') else float(np.ravel(v)[0]))
          for k, v in p.items()}
    ls = sm.log_prob(sp, str(tmp / 'chip.json'), jacobian=True, sig_figs=18)
    gs = ls.iloc[0, 1:].to_numpy(float)
    print(f"lp jax {float(lj):.6f} stan {ls.iloc[0, 0]:.6f}  (z = 0: {float(logp(jnp.asarray(x0))):.6f})")
    wl = max(wl, abs(float(lj) - ls.iloc[0, 0]) / abs(ls.iloc[0, 0]))
    wg = max(wg, np.max(np.abs(np.asarray(gj) - gs)) / np.max(np.abs(gs)))
print(f"N_grp {ng}: max relative |d lp| {wl:.2e}, gradient {wg:.2e}; z = 0 against no chip keys {w0:.2e}")
ok = wl < 1e-12 and wg < 1e-7 and w0 == 0.0
print('PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
