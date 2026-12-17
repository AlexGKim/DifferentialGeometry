"""Plain g/r (rot_mean3, n_band 2) seed on the data-only time reference, common recipe (2026-12-16).

    conda run -n dgsn python scripts/make_tref_gr.py --like jax/seeds/conv/n73ba/data-gri-bw2-rc.json \
        --tref jax/seeds/conv/n73bd/t_ref.csv --place jax/seeds/conv/n73bd/inits8/place.json \
        --salt runs/iband-wt/runs/iband/n60/salt-start.json --out jax/seeds/conv/n73gr

Data: iband_data.mean3(names, with_i=False) with the sample's t0 set to t_ref (the references of the g/r/i
seed, read from --tref), so window and dt come from t_ref.  Recipe keys from --like (the g/r/i seed):
lin_ext, d0_sd (soft anchor), mu0 0 (mu_delta free), mpk_sd, d_sd, dev_sd, dt_cap, delta, quadrature; then
smin/smax = +-4.5 and bishop 0 (the g/r tangent is an angle and has no pole).  w0 = 0, L = I.
The g/r epochs are checked to equal the g and r epochs of --like's data (same t_ref, same cuts).

Starts (8): iband_inits.start_point with the SALT2 g/r template (--salt 'n2') for the mean curve as it is,
m_peak and colour from the SALT2 placement (--place), delta_t = 0 (t_ref is the data's own g maximum), rng seed
c, start 1 unjittered; SALT2 only places the start.

--guard (tref_guard.py, default pre10) and --guard-drop as make_tref_seed.py.  With objects dropped, the g/r epoch
check against --like no longer applies and is skipped.  Not the g/r/i seed's choices: the template's anchor is not
at g max (d_til.1 = 1.06), and either zeroing d_til.1 or taking the placement's delta_t puts the start lp at
-1e7 to -9e7 instead of -7e4 (n73gr, start 1).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from iband_data import mean3
from iband_inits import start_point
from dgsn.data.sample import analysis_sample
from tref_guard import MODES, guard_ok

ap = argparse.ArgumentParser()
for k in ('like', 'tref', 'place', 'salt', 'out'): ap.add_argument(f'--{k}', required=True)
ap.add_argument('--guard', default='pre10gr', choices=MODES); ap.add_argument('--guard-drop', type=int, default=0)
a = ap.parse_args()
like = json.loads(Path(a.like).read_text()); names = json.loads((Path(a.like).parent / 'names.json').read_text())
S1 = analysis_sample(); T = pd.read_csv(a.tref).set_index('name').loc[names]
ok = [guard_ok(n, float(S1.loc[n].redshift), T.t_ref[n], T.kind[n], a.guard) for n in names]
if not all(ok):
    bad = [n for n, o in zip(names, ok) if not o]; print(f'guard {a.guard}: {len(bad)} of {len(names)} fail: {bad}')
    if not a.guard_drop: sys.exit('objects fail the t_ref guard; pass --guard-drop 1 to drop them, or --guard none')
    names = [n for n, o in zip(names, ok) if o]; T = T.loc[names]
S1.loc[names, 't0'] = T.t_ref
d = mean3(names, False, sample=S1)
bl, bd = np.asarray(like['band']), np.asarray(d['band'])
for k in (('f', 'sig_f', 'dt') if len(names) == len(json.loads((Path(a.like).parent / 'names.json').read_text())) else ()):
    x, y = np.asarray(like[k])[bl < 3], np.asarray(d[k]); assert x.shape == y.shape and np.max(np.abs(x - y)) < 1e-6, f'g/r epochs differ from {a.like} in {k}: {np.max(np.abs(x - y)) if x.shape == y.shape else (x.shape, y.shape)}'
    print(k, 'max |diff|', np.max(np.abs(x - y)))
RECIPE = ('lin_ext', 'd0_sd', 'mu0', 'mpk_sd', 'd_sd', 'dev_sd', 'dt_cap', 'delta', 'delta_p', 'pmin', 'pmax', 'eps', 'eps_t', 'eps_s',
          'gsmin', 'gsmax', 'tvec', 'tvec_a', 'bish_n')
for k in RECIPE: d[k] = like[k]
nw = 8 - 1 + d['Kpsi'] + 3
d.update(smin=-4.5, smax=4.5, bishop=0, chart_rot=0, Rchart=np.eye(3).tolist(), Ke=d['Kpsi'], n_w=nw, ci_sd=-1.0, w0=[0.0] * nw, L=np.eye(nw).tolist())
out = Path(a.out); (out / 'inits8').mkdir(parents=True, exist_ok=True)
(out / 'data-gr.json').write_text(json.dumps(d)); (out / 'names.json').write_text(json.dumps(names))
print(f'{out}: {len(names)} objects, epochs g/r {np.sum(bd == 1)}/{np.sum(bd == 2)} (= --like g/r), N_grp {d["N_grp"]}; '
      + ', '.join(f'{k} {d[k]}' for k in RECIPE[:6] + ('smin', 'smax', 'bishop')))
pl = json.loads(Path(a.place).read_text()); salt = json.loads(Path(a.salt).read_text())
for c in range(1, 9):
    place = [dict(pl[n], delta_t=0.0) for n in names]
    p = {k: np.asarray(v).tolist() for k, v in start_point(d, salt, np.random.default_rng(c), 0.0 if c == 1 else 1.0, place).items()}
    (out / 'inits8' / f'init-{c}.json').write_text(json.dumps(p))
print('8 starts written')
