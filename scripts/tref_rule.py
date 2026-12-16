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

RULES = ('v1', 'v2', 'v3', 'v4')
DEFAULT = 'v4'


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
    if rule == 'v3':
        return t_ref_v3(name, z)
    if rule == 'v4':
        return t_ref_v4(name, z)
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


# ---- v3 (2026-12-16): both bands ----
# v3: a peak per band with the v2 logic, each band on its own (quad vertex on that band's good epochs, else the
# brightest candidate; candidates need another S/N > 5 g or r epoch on a different night within 7 rest d; the 0.6
# brightness guard within the band).  A peak is 'covered' if an S/N > 5 g or r epoch lies within 7 rest d on each
# side.  t_ref = the g peak if covered; else the r peak minus R_MINUS_G (the median r - g peak offset over objects
# where both bands have a quad vertex) if covered; else the band whose peak epoch has the higher S/N (shifted if r).
R_MINUS_G = 0.9710   # rest d: median r - g over the 238 of 552 with a quad vertex in both bands (obs-d median +1.007,
                     # IQR +0.48..+1.66 obs d); scripts/tref_v3_offset.py recomputes it.  Applied as R_MINUS_G * (1 + z).


def band_peak(good, band, z, tgr):
    b = good[good['filter'] == band]
    hi = b[b.flux / b.flux_err > 5]
    if not len(hi):
        return None
    t = hi.mjd.to_numpy(); dt = np.abs(t[:, None] - tgr[None, :])
    ok = ((dt > 0.5) & (dt / (1 + z) <= 7)).any(1)
    cand = hi[ok] if ok.any() else hi
    cand = cand.iloc[np.argsort(-cand.flux.to_numpy(), kind='stable')]
    fmax = float(cand.flux.iloc[0])
    for _, r in cand.iterrows():
        tb = float(r.mjd); q = _quad_at(b, hi, tb, z)
        if q and q[1] >= 0.6 * fmax:
            return dict(t=q[0], kind='quad', snr=float(r.flux / r.flux_err))
        if float(r.flux) >= 0.6 * fmax:
            return dict(t=tb, kind='bright', snr=float(r.flux / r.flux_err))
    r = cand.iloc[0]; return dict(t=float(r.mjd), kind='bright', snr=float(r.flux / r.flux_err))


def covered(tgr, t, z, w=7.0):
    ph = (tgr - t) / (1 + z)
    return bool(((ph < 0) & (ph >= -w)).any() and ((ph > 0) & (ph <= w)).any())


def peaks_v3(name, z):
    """Per-band peaks and coverage, the inputs of rule v3."""
    lc = light_curve(name); good = lc[(lc.flag.astype(int) & 31) == 0]
    gr = good[good['filter'].isin(['ztfg', 'ztfr'])]
    tgr = gr.mjd[gr.flux / gr.flux_err > 5].to_numpy()
    P = {k: band_peak(good, f'ztf{k}', z, tgr) for k in ('g', 'r')}
    for p in P.values():
        if p: p['cov'] = covered(tgr, p['t'], z)
    return P


def t_ref_v3(name, z, offset=None):
    off = R_MINUS_G if offset is None else offset
    P = peaks_v3(name, z); g, r = P['g'], P['r']
    if g and g['cov']:
        return g['t'], 'g-' + g['kind'], g['t']
    if r and r['cov']:
        return r['t'] - off * (1 + z), 'r-' + r['kind'], r['t']
    if g and (not r or g['snr'] >= r['snr']):
        return g['t'], 'g-' + g['kind'] + '-unc', g['t']
    return r['t'] - off * (1 + z), 'r-' + r['kind'] + '-unc', r['t']


# ---- v4 (2026-12-16, default): v3 with coverage counted within the band ----
# v3's either-band coverage let a late g point (first g after a gap over peak) count as covered by the r epochs
# before it.  v4: the g peak is covered by S/N > 5 g epochs within 7 rest d on each side, the r peak by r epochs.
# Same per-band peaks, offset and fallback as v3.  Guard: tref_guard 'pre10gr'.

def t_ref_v4(name, z, offset=None):
    off = (R_MINUS_G if offset is None else offset) * (1 + z)
    lc = light_curve(name); good = lc[(lc.flag.astype(int) & 31) == 0]
    gr = good[good['filter'].isin(['ztfg', 'ztfr'])]
    tgr = gr.mjd[gr.flux / gr.flux_err > 5].to_numpy()
    P = {}
    for k in ('g', 'r'):
        b = good[good['filter'] == f'ztf{k}']; tb = b.mjd[b.flux / b.flux_err > 5].to_numpy()
        P[k] = band_peak(good, f'ztf{k}', z, tgr)
        if P[k]: P[k]['cov'] = covered(tb, P[k]['t'], z)
    g, r = P['g'], P['r']
    if g and g['cov']:
        return g['t'], 'g-' + g['kind'], g['t']
    if r and r['cov']:
        return r['t'] - off, 'r-' + r['kind'], r['t']
    if g and (not r or g['snr'] >= r['snr']):
        return g['t'], 'g-' + g['kind'] + '-unc', g['t']
    return r['t'] - off, 'r-' + r['kind'] + '-unc', r['t']
