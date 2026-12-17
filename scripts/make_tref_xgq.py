"""Extended g/r (rot_xgq1n) seed on the data-only time reference t_ref (2026-12-16).

    conda run -n dgsn python scripts/make_tref_xgq.py --like jax/seeds/conv/n73/data-xgq1n-nt.json \
        --tref jax/seeds/conv/n73bd/t_ref.csv --place jax/seeds/conv/n73bd/inits8/place.json \
        --globals-from runs/conv-out/n73-xgq1n --out jax/seeds/conv/n73x

Data: the normal builder (hier_data.build, rot, K_psi 12, K_q 8, k_c 12, chip) is first checked to reproduce
--like's epoch arrays from the catalogue t0; then the sample's t0 is set to t_ref (make_tref_seed.py's
references, read from --tref) so the -15..+40 rest-day window and dt come from t_ref.  Every other key is
--like's (R, K's, delta, per-chip widths, mixture, qbar, xpsi_box), with lin_ext = 1 and smin/smax = +-4.5.

Starts (8): as scripts/iband_xgq_inits.py, which takes the global block (w_coef, b_0, sigma_b, s_psi) from a
previous run's draws and places each object from SALT2.  The cloud source it reads is not on this machine, so
the globals come from --globals-from (the Mac's n73 rot_xgq1n run, same R): chain c's last draw for starts 1-4
and its draw 500 for starts 5-8.  Objects: --place (the SALT2 placement moved to t_ref), x_p = x_psi = x_s = 0,
per-chip terms 0, delta_t clipped to +-2.9; starts 2-8 add iband_inits.start_point's jitter (m_peak 0.05,
colour 0.05, delta_t 0.3 d, per-chip 0.3) with rng seed c, start 1 none.

--guard (tref_guard.py, default pre10 since 2026-12-16, Alex's choice; none reproduces the earlier seeds): as make_tref_seed.py.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dgsn.stan.hier_data import build
from dgsn.data.sample import analysis_sample
from tref_guard import MODES, guard_ok

ap = argparse.ArgumentParser()
for k in ('like', 'tref', 'place', 'globals-from', 'out'): ap.add_argument(f'--{k}', required=True)
ap.add_argument('--guard', default='pre10gr', choices=MODES); ap.add_argument('--guard-drop', type=int, default=0)
a = ap.parse_args()
ref = json.loads(Path(a.like).read_text()); names = json.loads((Path(a.like).parent / 'names.json').read_text())
jl = lambda d: {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()}
S0 = analysis_sample()
mk = lambda S: jl(build(list(names), 12, 8, rot=True, k_c=12, chip=True, sample=S))
base = mk(S0)
EPOCH = ('dt', 'f', 'sig_f', 'band', 'start', 'stop', 'z', 'm_bright', 'N', 'grp', 'N_grp')
bad = [k for k in EPOCH if not (np.shape(base[k]) == np.shape(ref[k]) and np.allclose(np.asarray(base[k], float), np.asarray(ref[k], float), rtol=0, atol=0))]
assert not bad, f'builder does not reproduce {a.like}: {bad}'
print(f'builder reproduces {a.like} epochs exactly ({base["N"]} epochs, N_grp {base["N_grp"]})')
T = pd.read_csv(a.tref).set_index('name').loc[names]
ok = [guard_ok(n, float(S0.loc[n].redshift), T.t_ref[n], T.kind[n], a.guard) for n in names]
if not all(ok):
    bad = [n for n, o in zip(names, ok) if not o]; print(f'guard {a.guard}: {len(bad)} of {len(names)} fail: {bad}')
    if not a.guard_drop: sys.exit('objects fail the t_ref guard; pass --guard-drop 1 to drop them')
    names = [n for n, o in zip(names, ok) if o]; T = T.loc[names]
S1 = S0.copy(); S1.loc[names, 't0'] = T.t_ref
d1 = mk(S1)
new = dict(ref)
for k in EPOCH + tuple(k for k in d1 if k.startswith(('zp_sd', 'off_sd'))): new[k] = d1[k]
new.update(lin_ext=1, smin=-4.5, smax=4.5)
out = Path(a.out); (out / 'inits8').mkdir(parents=True, exist_ok=True)
(out / 'data-xgq1n.json').write_text(json.dumps(new)); (out / 'names.json').write_text(json.dumps(names))
b = np.asarray(new['band']); b0 = np.asarray(ref['band'])
print(f'{out}: epochs g/r {np.sum(b == 1)}/{np.sum(b == 2)} (catalogue-t0 {np.sum(b0 == 1)}/{np.sum(b0 == 2)}), N_grp {new["N_grp"]} ({ref["N_grp"]})')
place = json.loads(Path(a.place).read_text()); Ns = len(names)
stz = lambda v: (np.asarray(v, float) - np.mean(v)).tolist()
for c in range(1, 9):
    rng = np.random.default_rng(c); jit = 0.0 if c == 1 else 1.0; j = lambda n, sd: jit * sd * rng.standard_normal(n)
    src = pd.read_csv(Path(a.globals_from) / f'c{(c - 1) % 4 + 1}' / 'draws.csv')
    row = src.iloc[-1] if c <= 4 else src.iloc[499]
    v = lambda nm: row[[h for h in row.index if h.startswith(nm + '.')]].to_numpy(float).tolist()
    mp = np.array([place[n]['m_peak'] for n in names]) + j(Ns, 0.05)
    cl = np.array([place[n]['colr'] for n in names]) + j(Ns, 0.05)
    dtt = np.clip(np.array([place[n]['delta_t'] for n in names]) + j(Ns, 0.3), -2.9, 2.9)
    p = dict(w_coef=v('w_coef'), m_peak=mp.tolist(), c_bar=float(np.mean(cl)), c_dev=stz(cl), b_0=float(row['b_0']),
             x_s=[0.0] * Ns, x_p_dev=[0.0] * Ns, x_psi_dev=[0.0] * Ns, mu_delta=float(np.mean(dtt)), d_dev=stz(dtt),
             sigma_b=v('sigma_b'), z_zp=j(new['N_grp'], 0.3).tolist() if jit else [0.0] * new['N_grp'],
             z_off=j(new['N_grp'], 0.3).tolist() if jit else [0.0] * new['N_grp'], s_psi=float(row['s_psi.1'] if 's_psi.1' in row else row['s_psi']))
    (out / 'inits8' / f'init-{c}.json').write_text(json.dumps(p))
    print(f'init-{c}: globals from c{(c - 1) % 4 + 1} draw {int(row["draw"])}; mu_delta {p["mu_delta"]:+.3f}; s_psi {p["s_psi"]:.3f}')
