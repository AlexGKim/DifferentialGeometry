"""The data-only time reference t_ref (2026-12-15; rule v2 2026-12-16).

Good g epochs (flag & 31 == 0) in native flux, S/N > 5 ('hi').  t_b is the brightest candidate; if at least 3 hi g
epochs lie within -7..+7 rest d of t_b, a weighted quadratic in time is fitted to every good g epoch within +-6
observer d of t_b (scripts/gmax_data.py's rules, centred on t_b); it needs an epoch on each side of t_b, negative
curvature and the vertex inside the fitted span, and t_ref is the vertex ('quad').  Otherwise t_ref = t_b ('bright').

v1 (make_tref_seed.py as of 2026-12-15; reproduces n60bd/n73bd and every seed built from their t_ref.csv):
  candidates are hi g epochs with another hi g epoch within 7 rest d.  An isolated spike (ZTF20aaurmtf's, 231 d
  before t0 at twice the peak flux) is skipped -- but so is a true g maximum whenever g is sampled more sparsely
  than every 7 rest d around peak, and t_b falls to a cluster on the decline: ZTF19abrsssx +39 d, ZTF20abegiry
  +28.7, ZTF19actfpmy +21.6, ZTF19aamrdmm +19.2, ZTF20abxqtyg +15.4 (SALT2 t0 right in all five).
v2 (default): (a) the cluster test counts hi epochs in g or r: a candidate needs another hi g or r epoch, on a
  different night (|dt| > 0.5 d, so a same-night r point cannot confirm a g spike), within 7 rest d.  (b) Brightness
  guard: t_ref is accepted only if the g flux there -- the fitted quadratic at the vertex for 'quad', the epoch's own
  for 'bright' -- is at least 0.6 of the brightest candidate's; otherwise the next-brightest candidate is tried.
"""
import numpy as np
from dgsn.data.sample import light_curve

RULES = ('v1', 'v2')
DEFAULT = 'v2'


def quad_fit(t, f, e):
    A = np.vstack([np.ones_like(t), t, t * t]).T / e[:, None]
    c, *_ = np.linalg.lstsq(A, f / e, rcond=None)
    return c


def quad_vertex(t, f, e):
    c = quad_fit(t, f, e)
    return (-c[1] / (2 * c[2]) if c[2] < 0 else np.nan)


def _quad_at(g, hi, tb, z):
    """v1/v2 common step: the quadratic vertex near t_b, or None; returns (t_ref, fitted flux at the vertex)."""
    if (np.abs(hi.mjd - tb) / (1 + z) <= 7).sum() >= 3:
        w = g[np.abs(g.mjd - tb) <= 6]
        if (w.mjd < tb).any() and (w.mjd > tb).any():
            t = (w.mjd - tb).to_numpy(); c = quad_fit(t, w.flux.to_numpy(), w.flux_err.to_numpy())
            v = -c[1] / (2 * c[2]) if c[2] < 0 else np.nan
            if np.isfinite(v) and t.min() <= v <= t.max():
                return tb + v, c[0] + c[1] * v + c[2] * v * v
    return None


def t_ref(name, z, rule=DEFAULT):
    """(t_ref, kind, t_b) for one object."""
    lc = light_curve(name)
    good = lc[(lc.flag.astype(int) & 31) == 0]
    g = good[good['filter'] == 'ztfg']
    hi = g[g.flux / g.flux_err > 5]
    if rule == 'v1':
        t = hi.mjd.to_numpy()
        near = (np.abs(t[:, None] - t[None, :]) / (1 + z) <= 7).sum(1)      # hi g epochs within 7 rest d, itself included
        cand = hi[near >= 2] if (near >= 2).any() else hi
        tb = float(cand.mjd.iloc[np.argmax(cand.flux.to_numpy())])
        q = _quad_at(g, hi, tb, z)
        return (q[0], 'quad', tb) if q else (tb, 'bright', tb)
    if rule != 'v2':
        raise ValueError(rule)
    gr = good[good['filter'].isin(['ztfg', 'ztfr'])]
    tgr = gr.mjd[gr.flux / gr.flux_err > 5].to_numpy()
    t = hi.mjd.to_numpy(); dt = np.abs(t[:, None] - tgr[None, :])
    ok = ((dt > 0.5) & (dt / (1 + z) <= 7)).any(1)
    cand = hi[ok] if ok.any() else hi
    cand = cand.iloc[np.argsort(-cand.flux.to_numpy(), kind='stable')]
    fmax = float(cand.flux.iloc[0])
    for _, r in cand.iterrows():
        tb = float(r.mjd); q = _quad_at(g, hi, tb, z)
        if q and q[1] >= 0.6 * fmax:
            return q[0], 'quad', tb
        if float(r.flux) >= 0.6 * fmax:
            return tb, 'bright', tb
    return float(cand.mjd.iloc[0]), 'bright', float(cand.mjd.iloc[0])
