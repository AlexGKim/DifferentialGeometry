"""Bishop seed with a data-only time reference in place of the SALT2 t0 (2026-12-15).

    conda run -n dgsn python scripts/make_tref_seed.py --like jax/seeds/conv/n60bt --mean-from jax/seeds/conv/n60bw2 --out jax/seeds/conv/n60bd

t_ref per object, no SALT2: good g epochs (flag & 31 == 0) in native flux; t_b is the brightest of those with
S/N > 5 over the whole light curve among those with at least two other S/N > 5 epochs within 7 rest days
(an isolated bright epoch, such as ZTF20aaurmtf's at t0 - 231 d at twice the peak flux, is not the peak).  If at least 3 epochs with S/N > 5 lie within -7..+7 rest days of t_b, a
weighted quadratic in time is fitted to every good g epoch within +-6 observer days of t_b (the rules of
scripts/gmax_data.py, centred on t_b instead of t0); it needs an epoch on each side of t_b, negative curvature
and the vertex inside the fitted span, and t_ref is the vertex.  Otherwise t_ref = t_b.

t_ref replaces t0 everywhere the data use it: the likelihood window (-15..+40 rest days) and dt, through the
normal builder (iband_data.mean3 -> hier_data.build with the sample's t0 column set to t_ref).  The builder is
first checked to reproduce --like's epoch arrays exactly from the catalogue t0.  Every other key (Bishop, mu0,
d0_sd, smin/smax, delta, eps_t, quadrature) is --like's; w0 = 0 and L = I (whiten afterwards).

Starts: --like's eight starts (iband_inits.start_point, rng seed c, mean curve from --mean-from/inits/init-1.json,
d_til.1 = 0) with the SALT2 placement moved to the new origin, delta_t -> delta_t + (t0 - t_ref): SALT2 is left
only in the starting placement.

--guard (tref_guard.py, default pre10 since 2026-12-16, Alex's choice; none reproduces the earlier seeds) keeps t_ref only where the g peak is bracketed; failing objects stop the
build, or with --guard-drop 1 leave the seed (the builder check and start-code check still use --like's full list).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from iband_data import mean3
from iband_inits import start_point
from dgsn.data.sample import light_curve, analysis_sample
from tref_guard import MODES, guard_ok


def quad_vertex(t, f, e):
    A = np.vstack([np.ones_like(t), t, t * t]).T / e[:, None]
    c, *_ = np.linalg.lstsq(A, f / e, rcond=None)
    return (-c[1] / (2 * c[2]) if c[2] < 0 else np.nan)


def t_ref(name, z):
    lc = light_curve(name)
    g = lc[((lc.flag.astype(int) & 31) == 0) & (lc['filter'] == 'ztfg')]
    snr = g.flux / g.flux_err; hi = g[snr > 5]
    t = hi.mjd.to_numpy()
    near = (np.abs(t[:, None] - t[None, :]) / (1 + z) <= 7).sum(1)      # S/N > 5 epochs within 7 rest d, itself included
    cand = hi[near >= 2] if (near >= 2).any() else hi                   # an isolated bright epoch is not the peak
    tb = float(cand.mjd.iloc[np.argmax(cand.flux.to_numpy())])
    if (np.abs(hi.mjd - tb) / (1 + z) <= 7).sum() >= 3:
        w = g[np.abs(g.mjd - tb) <= 6]
        if (w.mjd < tb).any() and (w.mjd > tb).any():
            t = (w.mjd - tb).to_numpy(); v = quad_vertex(t, w.flux.to_numpy(), w.flux_err.to_numpy())
            if np.isfinite(v) and t.min() <= v <= t.max():
                return tb + v, 'quad', tb
    return tb, 'bright', tb


ap = argparse.ArgumentParser()
ap.add_argument('--like', required=True); ap.add_argument('--mean-from', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--guard', default='pre10', choices=MODES, help='tref_guard.py: keep t_ref only where the g peak is bracketed')
ap.add_argument('--guard-drop', type=int, default=0, help='1: drop objects failing --guard; 0: stop if any fails')
a = ap.parse_args()
like, out = Path(a.like), Path(a.out)
ref = json.loads((like / 'data-gri-b.json').read_text()); names = json.loads((like / 'names.json').read_text()); names_like = list(names)
S0 = analysis_sample()
CONFIG = []
base = mean3(names, True, sample=S0)
for k, v in base.items():
    same = np.shape(v) == np.shape(ref[k]) and np.array_equal(np.asarray(v), np.asarray(ref[k]))
    if not same: CONFIG.append(k)
EPOCH = ('dt', 'f', 'sig_f', 'band', 'start', 'stop', 'z', 'm_bright', 'N', 'grp', 'N_grp', 'i_index', 'N_i')
assert not set(CONFIG) & set(EPOCH), f'builder does not reproduce {like} epoch arrays: {set(CONFIG) & set(EPOCH)}'
print(f'builder reproduces {like} epochs exactly ({base["N"]} epochs); config keys kept from --like: {CONFIG}')
rows = []
for n in names:
    z = float(S0.loc[n].redshift); t0 = float(S0.loc[n].t0); tr, kind, tb = t_ref(n, z)
    rows.append(dict(name=n, z=z, t0=t0, t_ref=tr, kind=kind, t_b=tb, d_obs=tr - t0, d_rest=(tr - t0) / (1 + z)))
T = pd.DataFrame(rows).set_index('name')
T['guard_ok'] = [guard_ok(n, T.z[n], T.t_ref[n], T.kind[n], a.guard) for n in T.index]
if not T.guard_ok.all():
    bad = list(T.index[~T.guard_ok]); print(f'guard {a.guard}: {len(bad)} of {len(T)} fail: {bad}')
    if not a.guard_drop: sys.exit('objects fail the t_ref guard; pass --guard-drop 1 to drop them')
    names = [n for n in names if T.guard_ok[n]]; T = T.loc[names]
S1 = S0.copy(); S1.loc[names, 't0'] = T.t_ref
d = mean3(names, True, sample=S1)
new = dict(ref)
for k, v in d.items():
    if k not in CONFIG: new[k] = v
nw = len(ref['w0']); new.update(w0=[0.0] * nw, L=np.eye(nw).tolist())
out.mkdir(parents=True, exist_ok=True); (out / 'inits8').mkdir(exist_ok=True)
(out / 'data-gri-b.json').write_text(json.dumps(new)); (out / 'names.json').write_text(json.dumps(names))
T.to_csv(out / 't_ref.csv')
pl = json.loads((like / 'inits8' / 'place.json').read_text())
for n in names:
    pl[n] = dict(pl[n], delta_t=pl[n]['delta_t'] - float(T.loc[n, 'd_obs']))
(out / 'inits8' / 'place.json').write_text(json.dumps(pl))
place = [pl[n] for n in names]
i1 = json.loads((Path(a.mean_from) / 'inits' / 'init-1.json').read_text())
sq = np.sqrt(np.arcsinh(new['pmax'] / new['delta_p']) - np.arcsinh(new['pmin'] / new['delta_p']))
Sm = dict(b_til=i1['b_til'], d_til=i1['d_til'], x_s_tot=[np.ravel(i1['b_0'])[0] / sq], e_til=i1['e_til'])
for c in range(1, 9):
    p = {k: np.asarray(v).tolist() for k, v in start_point(new, {'n3': Sm}, np.random.default_rng(c), 0.0 if c == 1 else 1.0, place).items()}
    p['d_til'][0] = 0.0
    (out / 'inits8' / f'init-{c}.json').write_text(json.dumps(p))
# the same start code on --like's own data and placement must give --like's starts
pl0 = json.loads((like / 'inits8' / 'place.json').read_text())
p1 = start_point(ref, {'n3': Sm}, np.random.default_rng(3), 1.0, [pl0[n] for n in names_like]); p1['d_til'] = np.asarray(p1['d_til']); p1['d_til'][0] = 0
o3 = json.loads((like / 'inits8' / 'init-3.json').read_text())
print('start code reproduces', like, 'init-3:', max(float(np.max(np.abs(np.ravel(o3[k]) - np.ravel(p1[k])))) for k in o3))
b = np.asarray(new['band']); b0 = np.asarray(ref['band'])
print(f'{out}: {len(names)} objects; epochs g/r/i {np.sum(b == 1)}/{np.sum(b == 2)}/{np.sum(b == 3)} (catalogue-t0 data {np.sum(b0 == 1)}/{np.sum(b0 == 2)}/{np.sum(b0 == 3)}); N_grp {new["N_grp"]} ({ref["N_grp"]})')
print('reference kind:', T.kind.value_counts().to_dict())
ad = T.d_rest.abs()
print(f't_ref - t0 (rest d): mean {T.d_rest.mean():+.3f} median {T.d_rest.median():+.3f} sd {T.d_rest.std():.3f}; '
      f'|.| median {ad.median():.3f} 90% {ad.quantile(0.9):.3f} max {ad.max():.3f} ({ad.idxmax()}, {T.kind[ad.idxmax()]})')
for kind in ('quad', 'bright'):
    x = T.d_rest[T.kind == kind]
    if len(x): print(f'  {kind:6s} N {len(x)}: mean {x.mean():+.3f} sd {x.std():.3f}; |.| median {x.abs().median():.3f} max {x.abs().max():.3f}')
print('  |t_ref - t0| > 3 rest d:', ', '.join(f'{n} {r.d_rest:+.2f} ({r.kind})' for n, r in T[ad > 3].iterrows()) or 'none')
