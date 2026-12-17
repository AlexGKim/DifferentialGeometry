"""SALT2 template floor for the tvec tangent (g max at s = 0 by construction), g/r/i and g/r.
Start: the Bishop +-6.5 SALT2 fit; its tangent converted to (P, Q) by least squares at the nodes."""
import json, sys, numpy as np
sys.path.insert(0, 'scripts'); sys.path.insert(0, 'jax')
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import iband_salt_start as S, bishop
from dgsn_jax_mean3 import build, tvec_T
from scipy.optimize import least_squares
from dgsn.data.sample import analysis_sample
smax = float(sys.argv[1]); avals = [float(a) for a in sys.argv[2:]]
like = {**json.load(open('/mnt/project-files/conv/input/n60x/data-gri-w.json')), 'smin': -smax, 'smax': smax, 'lin_ext': 1}
st = json.load(open('runs/conv/salt-start-bish400-s65.json'))
x1 = float(analysis_sample().x1.median()); p, mags = S.salt_track(x1)
Kq, Kpsi = like['Kq'], like['Kpsi']
for a in avals:
  for nb in (3, 2):
    # source tangent (Bishop at +-6.5) on a u grid
    dB, _, _ = S.synth({**like, 'smin': -6.5, 'smax': 6.5}, p, mags, 3, 10, 12); dB.update(bishop=1, bish_n=400)
    TB = build(dB); dd = np.asarray(st['d_til']); ee = np.asarray(st['e_til'])
    u, C, f, T = bishop.curve(TB, TB['T'] @ dd[1:], TB['T'] @ ee[1:], dd[0], ee[0]); T = np.asarray(T); u = np.asarray(u)
    d0s, _, _ = S.synth(like, p, mags, nb, 10, 12); d0s.update(tvec=1, tvec_a=a)
    TD = build(d0s)
    uu = np.linspace(TD['ulo'], TD['uhi'], 801)
    Ts = np.stack([np.interp(uu, u, T[:, k]) for k in range(3)], 1)
    if nb == 2: Ts[:, 2] = 0; Ts /= np.linalg.norm(Ts, axis=1, keepdims=True)
    from dgsn_jax import legendre_row
    X = (legendre_row(uu, Kpsi, TD['ulo'], TD['uhi'])[:, 1:] - TD['P0']) @ TD['T']
    ne = Kpsi if nb == 3 else 0
    def resid(c):
        P = c[0] + X @ c[1:Kpsi]
        Q = (c[Kpsi] + X @ c[Kpsi + 1:]) if nb == 3 else 0 * P
        tx, ty, tz = tvec_T(TD, jnp.asarray(uu), jnp.asarray(P), jnp.asarray(Q))
        return np.concatenate([np.asarray(tx) - Ts[:, 0], np.asarray(ty) - Ts[:, 1], np.asarray(tz) - Ts[:, 2]])
    c0 = np.zeros(Kpsi + ne); c0[0] = -1.0
    ls = least_squares(resid, c0)
    print(f'a {a} nb {nb}: tangent LS rms {np.sqrt(np.mean(ls.fun**2)):.4f} max {np.abs(ls.fun).max():.3f}', flush=True)
    x0 = np.concatenate([st['b_til'], ls.x[:Kpsi], ls.x[Kpsi:], [st['x_s_tot'][0], st['m_peak'][0], st['colr'][0]] + ([st['cri'][0]] if True else [])])
    for (m, J) in ((10, 12), (5, 8)):
        d, mag, band = S.synth(like, p, mags, nb, m, J); d.update(tvec=1, tvec_a=a)
        r, res, par = S.fit(d, mag, x0, Kq, Kpsi, nb); x0 = r.x
        print(f'  a {a} nb {nb} grid {(m, J)}:', ', '.join(f"{'gri'[b]} rms {np.sqrt(np.mean(res[band==b+1]**2)):.4f} max {np.abs(res[band==b+1]).max():.4f}" for b in range(nb)), r.nit, flush=True)
    json.dump({k: np.asarray(v).tolist() for k, v in par.items()}, open(f'runs/conv/salt-start-tvec-s{smax:g}-a{a:g}-n{nb}.json', 'w'))
