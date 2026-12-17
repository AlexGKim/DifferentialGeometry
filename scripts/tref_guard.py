"""Data-quality guard on the data-only time reference t_ref (2026-12-16).

make_tref_seed.py's t_ref is safe only where the g peak is observed.  Where the rise is missed, the brightest
S/N > 5 g epoch is simply the first one after the gap and t_ref lands at the start of the data (16 of the 552
analysis objects are more than 10 d later than SALT2's t0, up to +39 d).  The guard keeps t_ref only where the
data bracket it; an object that fails is a data-quality failure, with no fallback to t0.

Modes (S/N > 5 good g epochs, flag & 31 == 0, phases in rest days from t_ref):
  none        no guard
  quad7       t_ref is a quadratic vertex (kind 'quad') and an epoch lies within 7 d on each side
  bracket7    an epoch within 7 d on each side (kind 'bright' allowed)
  bracket10   an epoch within 10 d on each side
  pre10       an epoch within 10 d before t_ref (the looser variant)
  pre10gr     an S/N > 5 g OR r epoch within 10 d before t_ref (for t_ref rule v3)
Counts on the analysis sample (runs/conv-out/tref_guard.csv): 552 / 441 train / 110 valid pass
  quad7 303/241/62, bracket7 381/303/78, bracket10 453/367/86, pre10 505/412/93 (t_ref rule v1).
  pre10 on t_ref rule v2 (tref_rule.py, default since 2026-12-16): 500/407/93 (runs/conv-out/tref_v2.csv).
"""
import numpy as np
from dgsn.data.sample import light_curve

MODES = ('none', 'quad7', 'bracket7', 'bracket10', 'pre10', 'pre10gr')
DEFAULT = 'pre10gr'   # with t_ref rule v4 (2026-12-16): 436 / 105.  Before: pre10   # Alex's choice, 2026-12-16: 412 of 441 training, 93 of 110 validation on rule v1; 407 / 93 on v2


def guard_ok(name, z, t_ref, kind, mode):
    if mode == 'none':
        return True
    lc = light_curve(name)
    g = lc[((lc.flag.astype(int) & 31) == 0) & (lc['filter'].isin(['ztfg', 'ztfr']) if mode == 'pre10gr' else lc['filter'] == 'ztfg')]
    ph = (g.mjd[g.flux / g.flux_err > 5].to_numpy() - t_ref) / (1 + z)
    pre = lambda w: bool(((ph < 0) & (ph >= -w)).any()); post = lambda w: bool(((ph > 0) & (ph <= w)).any())
    if mode == 'quad7':
        return kind == 'quad' and pre(7) and post(7)
    if mode == 'bracket7':
        return pre(7) and post(7)
    if mode == 'bracket10':
        return pre(10) and post(10)
    if mode in ('pre10', 'pre10gr'):
        return pre(10)
    raise ValueError(mode)
