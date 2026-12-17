"""Compare two posterior states of rot_mean3 found by different chains (2026-12-14).

    python scripts/conv_states.py --data D.json --a c1.csv c2.csv --b c3.csv [--n 50] [--names names.json]

For each state (the pooled last --n draws of its chains): per-object
log-likelihood (mean over draws), the curve's turning angles along s
(psi, theta: range and closest approach to the chart pole), and the model
magnitudes at every epoch at the state's mean parameters.  Prints where the
lp difference sits (which objects, how concentrated) and how different the
light curves are at the data, in mag and in units of the flux error.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "jax"))
import dgsn_jax_mean3 as M3
from dgsn_jax import leg_series

KEYS = ('b_til', 'd_til', 'e_til', 'm_peak', 'c_dev', 'ci_dev', 'x_s', 'd_dev', 'sigma_b', 'z_zp', 'z_off')
SCAL = ('c_bar', 'b_0', 'mu_delta')


def row2p(r):
    p = {}
    for k in KEYS:
        cols = [c for c in r.index if c.split('.')[0] == k]
        if cols: p[k] = r[cols].values.astype(float)
    for k in SCAL: p[k] = float(r[k])
    if 'ci_bar.1' in r.index: p['ci_bar'] = [float(r['ci_bar.1'])]
    elif 'ci_bar' in r.index: p['ci_bar'] = [float(r['ci_bar'])]
    return p


def angles(TD, p):
    d = np.asarray(p['d_til']); d0, dd = d[0], d[1:]
    T, P0 = np.asarray(TD['T']), np.asarray(TD['P0'])
    u = np.linspace(TD['ulo'], TD['uhi'], 2001)
    Td = T @ dd; ps = -np.pi / 2 + d0 - P0 @ Td + np.asarray(leg_series(jnp.asarray(u), jnp.asarray(Td), TD['ulo'], TD['uhi']))
    if TD['n_band'] == 3:
        e = np.asarray(p['e_til']); ee = np.concatenate([e[1:], np.zeros(TD['Kpsi'] - TD['Ke'])])
        Te = T @ ee; th = e[0] - P0 @ Te + np.asarray(leg_series(jnp.asarray(u), jnp.asarray(Te), TD['ulo'], TD['uhi']))
    else:
        th = 0 * u
    return u, ps, th


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--a', nargs='+', required=True)
    ap.add_argument('--b', nargs='+', required=True); ap.add_argument('--n', type=int, default=50)
    ap.add_argument('--names', default=None)
    A = ap.parse_args()
    d = json.load(open(A.data)); TD = M3.build(d)
    logp, constrain, dim, pol = M3.make_logp(TD); pol = jax.jit(pol); lpj = jax.jit(logp)
    names = json.load(open(A.names or Path(A.data).parent / 'names.json'))
    res = {}
    for lab, files in (('A', A.a), ('B', A.b)):
        D = pd.concat([pd.read_csv(f).iloc[-A.n:] for f in files])
        ll, lp = [], []
        for _, r in D.iterrows():
            x = jnp.asarray(M3.unconstrain(TD, row2p(r))); ll.append(np.asarray(pol(x))); lp.append(float(lpj(x)))
        mean = D.mean(numeric_only=True); pm = row2p(mean)
        pm_c, _ = constrain(jnp.asarray(M3.unconstrain(TD, pm)))
        mag = np.asarray(M3.forward({k: (jnp.asarray(v) if isinstance(v, np.ndarray) else v) for k, v in TD.items()}, pm_c)[0])
        u, ps, th = angles(TD, pm)
        res[lab] = dict(ll=np.mean(ll, 0), lp=np.mean(lp), lp_csv=D['lp__'].mean(), mag=mag, ps=ps, th=th,
                        glob={k: np.round(np.atleast_1d(pm.get(k, [])), 2)[:6].tolist() for k in ('d_til', 'e_til')} |
                        {k: round(pm[k], 3) for k in SCAL})
    a, b = res['A'], res['B']
    dl = b['ll'] - a['ll']
    print(f"lp (csv) A {a['lp_csv']:.1f}  B {b['lp_csv']:.1f}  diff B-A {b['lp_csv'] - a['lp_csv']:+.1f}")
    print(f"sum per-object loglik diff B-A {dl.sum():+.1f}; prior/Jacobian share {(b['lp'] - a['lp']) - dl.sum():+.1f}")
    o = np.argsort(-np.abs(dl)); c = np.cumsum(np.abs(dl[o])) / np.abs(dl).sum()
    print(f"objects favouring B {int((dl > 0.5).sum())}, favouring A {int((dl < -0.5).sum())}, |diff|<0.5 {int((np.abs(dl) <= 0.5).sum())} of {len(dl)}")
    print(f"objects carrying half / 80% of |diff|: {int(np.searchsorted(c, 0.5)) + 1} / {int(np.searchsorted(c, 0.8)) + 1}")
    for i in o[:12]:
        print(f"  obj {i + 1:3d} {names[i]}  B-A {dl[i]:+7.1f}")
    print('quantiles of per-object diff (10,25,50,75,90%):', np.round(np.percentile(dl, [10, 25, 50, 75, 90]), 2).tolist())
    for lab in 'AB':
        r = res[lab]
        print(f"state {lab}: theta range {np.degrees(r['th'].min()):.0f}..{np.degrees(r['th'].max()):.0f} deg, "
              f"min |90-|theta|| {np.degrees(np.min(np.pi / 2 - np.abs(r['th']))):.1f} deg, psi range {r['ps'].min():.2f}..{r['ps'].max():.2f} rad; {r['glob']}")
    dm = b['mag'] - a['mag']; band = np.asarray(TD['band']); ff, fs = np.asarray(TD['ff']), np.asarray(TD['fsig'])
    snr = ff / fs; good = snr > 5
    emag = 1.0857 / np.maximum(snr, 1e-9)
    for bb, nm in ((1, 'g'), (2, 'r'), (3, 'i')):
        m = (band == bb) & good
        if m.any():
            print(f"band {nm}: model mag diff at S/N>5 epochs rms {np.sqrt(np.mean(dm[m] ** 2)):.4f} mag, "
                  f"rms in units of error {np.sqrt(np.mean((dm[m] / emag[m]) ** 2)):.2f}, n {int(m.sum())}")


if __name__ == '__main__':
    main()
