"""Data-only time of g maximum against the catalogue t0, for a convergence sample (2026-12-15).

    conda run -n dgsn python scripts/gmax_data.py --names jax/seeds/conv/n60bw2/names.json --place jax/seeds/conv/n60bw2/inits/place.json

No model.  Per object: good g epochs (flag & 31 == 0) in native flux.  Requires at least 3 with
S/N > 5 within -7..+7 rest days of the catalogue t0, takes the brightest of those (t_b), and fits a
weighted quadratic in time to every good g epoch within +-6 observer days of t_b; it needs at least
one epoch on each side of t_b and a negative curvature.  The vertex minus t0, divided by (1 + z), is
the data's g-max phase.

Comparison: SALT2 (sncosmo salt2, ztfg, each object's x1, c, z, t0 and Galactic dust 0.86 E(B-V)_SFD as
in iband_inits.salt_place).  Two numbers: (i) its true g maximum minus t0 (place.json's delta_t, from
dgsn.salt.tracks.g_maximum), and (ii) the same quadratic fit applied to the SALT2 model's g flux at the
object's own fitted epochs, which carries the estimator's bias with it, so (data - (ii)) is free of
the bias of a quadratic over +-6 d of an asymmetric peak.
"""
import argparse, json
import numpy as np, pandas as pd
from dgsn.data.sample import light_curve, archive_root
from dgsn.salt.tracks import _model, SFD_TO_TRUE


def quad_vertex(t, f, e):
    A = np.vstack([np.ones_like(t), t, t * t]).T / e[:, None]
    c, *_ = np.linalg.lstsq(A, f / e, rcond=None)
    return (-c[1] / (2 * c[2]) if c[2] < 0 else np.nan), c[2]


ap = argparse.ArgumentParser()
ap.add_argument('--names', required=True); ap.add_argument('--place', required=True); ap.add_argument('--label', default='')
a = ap.parse_args()
names = json.load(open(a.names)); place = json.load(open(a.place))
meta = pd.read_csv(archive_root() / 'tables' / 'snia_data.csv', index_col='ztfname')
rows = []
for n in names:
    m = meta.loc[n]; t0, z = float(m.t0), float(m.redshift)
    lc = light_curve(n)
    g = lc[((lc.flag.astype(int) & 31) == 0) & (lc['filter'] == 'ztfg')]
    ph = (g.mjd - t0) / (1 + z); snr = g.flux / g.flux_err
    core = g[(ph >= -7) & (ph <= 7) & (snr > 5)]
    rec = dict(name=n, z=z, x1=float(m.x1), c=float(m.c), n_core=len(core), salt_true=place[n]['delta_t'] / (1 + z))
    if len(core) < 3:
        rows.append(rec); continue
    tb = float(core.mjd.iloc[np.argmax(core.flux.to_numpy())])
    w = g[np.abs(g.mjd - tb) <= 6]
    if not ((w.mjd < tb).any() and (w.mjd > tb).any()):
        rows.append(rec); continue
    t = (w.mjd - tb).to_numpy(); v, cv = quad_vertex(t, w.flux.to_numpy(), w.flux_err.to_numpy())
    if not np.isfinite(v) or v < t.min() or v > t.max():
        rows.append(rec); continue
    rec.update(n_fit=len(w), data=(tb + v - t0) / (1 + z))
    ebv = SFD_TO_TRUE * float(m.mwebv) if np.isfinite(m.mwebv) else 0.0
    mod = _model('salt2', ebv=ebv); mod.set(z=z, t0=t0, x0=float(m.x0), x1=float(m.x1), c=float(m.c))
    if 'mwebv' in mod.param_names: mod.set(mwebv=ebv)
    fm = mod.bandflux('ztfg', w.mjd.to_numpy(), zp=30.0, zpsys='ab')
    vs, _ = quad_vertex(t, fm, w.flux_err.to_numpy())
    rec['salt_quad'] = (tb + vs - t0) / (1 + z) if np.isfinite(vs) else np.nan
    rows.append(rec)
R = pd.DataFrame(rows); ok = R.dropna(subset=['data', 'salt_quad'])
sm = lambda x: f"mean {x.mean():+.3f}  median {x.median():+.3f}  sd/sqrt(N) {x.std() / np.sqrt(len(x)):.3f}"
print(f"{a.label}: {len(R)} objects, {len(ok)} with a usable quadratic peak (rest days, relative to catalogue t0)")
print(f"  data quadratic vertex      : {sm(ok.data)}")
print(f"  SALT2 quadratic, same epochs: {sm(ok.salt_quad)}")
print(f"  data - SALT2 quadratic     : {sm(ok.data - ok.salt_quad)}")
print(f"  SALT2 true g max (these N) : {sm(ok.salt_true)};  all {len(R)}: mean {R.salt_true.mean():+.3f}")
print(f"  x1 of these N: mean {ok.x1.mean():+.2f} sd {ok.x1.std():.2f}")
print('  dropped:', ', '.join(f"{r.name}({'n_core ' + str(r.n_core) if r.n_core < 3 else 'fit'})" for r in R[R.data.isna() if 'data' in R else R.index].itertuples()))
R.to_csv(f"/tmp/gmax_data_{a.label or 'out'}.csv", index=False)
