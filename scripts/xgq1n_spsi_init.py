"""Turn a rot_xgq run directory (xgq_scale.py, then chip_pad_run.py) into a rot_xgq1n one.

    PYTHONPATH=src python scripts/xgq1n_spsi_init.py runs/X

Appends s_psi to each inits-c.json, started at max(1.5, sd of x_psi_dev), and
0.1 to each metric-c.json for its log coordinate, which rot_xgq1n declares
last.  Prints the start lp under rot_xgq and rot_xgq1n for each chain.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'jax'))
import jax; jax.config.update("jax_enable_x64", True); import jax.numpy as jnp
from dgsn_jax import build, make_logp, unconstrain
from dgsn_jax1n import make_logp1n, unconstrain1n

R = Path(sys.argv[1])
TD = build(json.load(open(R / 'data.json')))
l0 = jax.jit(make_logp(TD)[0]); l1, _, dim = make_logp1n(TD); l1 = jax.jit(l1)
for f in sorted(R.glob('inits-*.json')):
    c = f.stem.split('-')[1]
    p = {k: np.asarray(v) for k, v in json.load(open(f)).items()}
    if 's_psi' in p:
        sys.exit(f'{f} already has s_psi')
    a = float(l0(jnp.asarray(unconstrain(TD, p))))
    p['s_psi'] = max(1.5, float(np.std(p['x_psi_dev'])))
    b = float(l1(jnp.asarray(unconstrain1n(TD, p))))
    json.dump({k: np.asarray(v).tolist() for k, v in p.items()}, open(f, 'w'))
    mf = R / f'metric-{c}.json'; m = json.load(open(mf)); m['inv_metric'] = list(m['inv_metric']) + [0.1]
    assert len(m['inv_metric']) == dim, (len(m['inv_metric']), dim)
    json.dump(m, open(mf, 'w'))
    print(f'chain {c}: rot_xgq lp {a:.1f}, rot_xgq1n lp {b:.1f}, s_psi {p["s_psi"]:.2f}')
