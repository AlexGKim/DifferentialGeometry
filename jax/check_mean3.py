"""Gate for rot_mean3: JAX against Stan's log_prob, with Jacobian, at random
points about a start.  Pass: relative |d lp| < 1e-12, relative gradient
difference < 1e-7 (CLAUDE.md, Stack).

    python jax/check_mean3.py --data runs/iband-n60/data-gri.json --start runs/iband-n60/salt-start.json
"""
import argparse, json, os, sys, tempfile
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dgsn_jax_mean3 import build, make_logp, unconstrain, global_vector
from cmdstanpy import CmdStanModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from iband_inits import start_point  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--start', required=True)
ap.add_argument('--points', type=int, default=4); ap.add_argument('--seed', type=int, default=0)
A = ap.parse_args()
d = json.load(open(A.data))
for k, v in (('bishop', 0), ('bish_n', 400), ('lin_ext', 0), ('chart_rot', 0), ('Rchart', np.eye(3).tolist()), ('mpk_sd', 0.0), ('d0_sd', 0.0), ('tvec', 0), ('tvec_a', 0.05), ('mu0', 0), ('dev_sd', 1.0), ('ci_sd', -1.0)):
    d.setdefault(k, v)
if 'm_bright' not in d: d['m_bright'] = [20.0] * d['N_sn']
d['m_bright'] = [x if np.isfinite(x) else float(np.nanmedian(d['m_bright'])) for x in np.asarray(d['m_bright'], float)]
A.data = tempfile.NamedTemporaryFile(suffix='.json', delete=False).name; json.dump(d, open(A.data, 'w'))
TD = build(d)
logp, _, dim, _ = make_logp(TD)
vg = jax.jit(jax.value_and_grad(logp))
opts = {"STAN_THREADS": True}
if sys.platform == "darwin" and Path("/usr/bin/clang++").exists():
    opts["CXX"] = "/usr/bin/clang++"
sm = CmdStanModel(stan_file=ROOT / 'stan' / 'rot_mean3.stan',
                  stanc_options={"include-paths": [str(ROOT / 'stan')]}, cpp_options=opts)
rng = np.random.default_rng(A.seed)
worst = dict(lp=0.0, grad=0.0)
for k in range(A.points):
    p = start_point(d, json.load(open(A.start)), rng, jitter=1.0)
    lj, gj = vg(jnp.asarray(unconstrain(TD, p)))
    sp = {k: np.asarray(v).tolist() for k, v in p.items()
          if k not in ('b_til', 'd_til', 'e_til', 'c_bar', 'ci_bar', 'b_0', 'mu_delta')}
    sp['w'] = np.linalg.solve(TD['L'], global_vector(TD, p) - TD['w0']).tolist()
    sp.setdefault('ci_dev', [0.0])
    ls = sm.log_prob(sp, A.data, jacobian=True, sig_figs=18)
    gs = ls.iloc[0, 1:].to_numpy(float)
    assert gs.shape == (dim,), (gs.shape, dim)
    rl = abs(float(lj) - ls.iloc[0, 0]) / abs(ls.iloc[0, 0])
    rg = np.max(np.abs(np.asarray(gj) - gs)) / np.max(np.abs(gs))
    worst['lp'] = max(worst['lp'], rl); worst['grad'] = max(worst['grad'], rg)
    print(f"lp jax {float(lj):.9f} stan {ls.iloc[0, 0]:.9f} rel {rl:.2e}  grad rel {rg:.2e}", flush=True)
ok = worst['lp'] < 1e-12 and worst['grad'] < 1e-7
print('worst', worst, 'PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
