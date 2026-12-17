"""Where is g maximum on rot_mean3's mean curve (Bishop frame, lin_ext)?  (2026-12-15)

    python scripts/mean3_gmax.py --data jax/seeds/conv/n60bw2/data-gri-b.json --draws runs/.../c{1,2,3,4}/draws.csv --n 100

mu_delta is -2.90 d on the 60 and -1.65 d on the 73, against SALT2's g max minus t0 of about -0.1 d.
delta_t is the time of phase p = 0; whether p = 0 is g maximum depends on (a) s(p = 0) = 0 and (b) the
curve's g component being least at s = 0.  The tangent there is T0 = (cos e0 sin d0, ...), so g is
stationary at s = 0 only to the extent d0 = 0, and it need not be a minimum.

(a) s at p = 0 for x_s_tot = 0, from the model's own s(p) arithmetic (forward()).
(b) per draw, g(p) on p in [-15, 40] (0.05 d) at x_s_tot = 0 and at each object's x_s_tot; the phase of
    least g magnitude and the true g-max time minus t0 = delta_t + (1 + z) p_gmax.
(c) sign changes of the tangent's g component in |s| < 1 and over [smin, smax]; the curve near s = 0.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
import jax, jax.numpy as jnp
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'jax'))
import dgsn_jax_mean3 as M3, bishop
from dgsn_jax import prefix, panel, leg_series, clamp01

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--draws', nargs='+', required=True)
ap.add_argument('--n', type=int, default=100); ap.add_argument('--label', default='')
ap.add_argument('--dp', type=float, default=0.05, help='phase grid step (d)'); ap.add_argument('--ns', type=int, default=2601, help='s grid points')
a = ap.parse_args()
TD = M3.build(json.load(open(a.data))); Ns = TD['N_sn']
df = pd.concat([pd.read_csv(f) for f in a.draws], ignore_index=True)
df = df.iloc[np.linspace(0, len(df) - 1, a.n).astype(int)]
vec = lambda r, k: np.array([r[c] for c in r.index if c.split('.')[0] == k and '.' in c])
# per-object redshift: the epoch table's z indexed by sn_id
zs = np.asarray(TD['z'], float)   # per object, as forward() indexes it by sn_id


TJ = {k: (jnp.asarray(v) if isinstance(v, np.ndarray) else v) for k, v in TD.items()}


def s_of_p(b, xs_tot, P):
    """s at rest phases P for one object with x_s_tot = xs_tot: forward()'s arithmetic, unclamped in p."""
    TD = TJ
    Cv = prefix(jnp.exp(TD['Xv'] @ b) * TD['jacw_v'], TD['m'], TD['J'])
    v = jnp.arcsinh(P / TD['delta_p']); q = panel(v, TD['ev']); ev0 = TD['ev'][q]
    hw = 0.5 * (v - ev0); Vn = 0.5 * (v + ev0)[:, None] + hw[:, None] * TD['xg']
    part = (jnp.exp(leg_series(Vn, b, TD['vlo'], TD['vhi'])) * jnp.cosh(Vn) * TD['wg']).sum(1) * TD['delta_p'] * hw
    return jnp.exp(xs_tot - TD['anchor'] @ b) * (Cv[q] + part)


def table(r):
    b, dt = jnp.asarray(vec(r, 'b_til')), vec(r, 'd_til'); e = vec(r, 'e_til')
    d0, e0 = dt[0], e[0]; ee = np.concatenate([e[1:], np.zeros(TD['Kpsi'] - TD['Ke'])])
    return b, d0, e0, bishop.curve(TD, TD['T'] @ jnp.asarray(dt[1:]), TD['T'] @ jnp.asarray(ee), d0, e0)


def g_and_tg(tab, s):
    smin, smax = TD['smin'], TD['smax']
    sh = smin + (smax - smin) * clamp01((s - smin) / (smax - smin), TD['eps_s'])
    G = bishop.at(TD, tab, sh); Tn = bishop.tangent_at(TD, tab, sh)
    if TD['lin_ext']: G = G + (s - sh)[:, None] * Tn
    return G[:, 0], Tn[:, 0]


P = jnp.arange(-15.0, 40.0 + 1e-9, a.dp)
S = jnp.linspace(TD['smin'], TD['smax'], a.ns)
sp = jax.jit(s_of_p)
rows, objrows = [], []
for _, r in df.iterrows():
    b, d0, e0, tab = table(r)
    s0 = float(sp(b, 0.0, jnp.zeros(1))[0])
    g, _ = g_and_tg(tab, sp(b, 0.0, P)); g = np.asarray(g)
    pg0 = float(P[np.argmin(g)])
    nloc = int(np.sum((g[1:-1] < g[:-2]) & (g[1:-1] < g[2:])))
    _, tgS = g_and_tg(tab, S); tgS = np.asarray(tgS)
    sc = np.sign(tgS); ch = np.nonzero(sc[1:] * sc[:-1] < 0)[0]
    s_ch = np.asarray(S)[ch]
    near = jnp.array([-0.5, -0.2, -0.05, 0.05, 0.2, 0.5]); _, tgn = g_and_tg(tab, near)
    pp = np.asarray(sp(b, 0.0, P)); pn = np.interp(np.asarray(near), pp, np.asarray(P))
    xst, dts = vec(r, 'x_s_tot'), vec(r, 'delta_t')
    pgo = np.empty(Ns)
    for n in range(Ns):
        gn, _ = g_and_tg(tab, sp(b, float(xst[n]), P)); pgo[n] = float(P[np.argmin(np.asarray(gn))])
    tg = dts + (1 + zs) * pgo
    rows.append(dict(d0=float(d0), e0=float(e0), s_p0=s0, p_gmax0=pg0, nmin_g=nloc,
                     nchg_s1=int(np.sum(np.abs(s_ch) < 1)), nchg_all=len(s_ch), s_chg=list(np.round(s_ch, 3)),
                     tg_near=list(np.round(np.asarray(tgn), 4)), p_near=list(np.round(pn, 3)),
                     mu_delta=float(r['mu_delta']), mean_pgo=float(pgo.mean()), mean_tgmax=float(tg.mean())))
    objrows.append(tg)
R = pd.DataFrame(rows); TG = np.array(objrows)
print(f"[phase step {a.dp} d, {a.ns} s points]")
print(f"{a.label}: {len(R)} draws from {len(a.draws)} chains; N_sn {Ns}; s range [{TD['smin']}, {TD['smax']}]; lin_ext {TD['lin_ext']}")
print(f"(a) s(p = 0) at x_s_tot = 0: max |s| {np.abs(R.s_p0).max():.2e}  -> s = 0 is p = 0")
print(f"    d0: mean {R.d0.mean():+.4f} sd {R.d0.std():.4f};  e0: mean {R.e0.mean():+.4f} sd {R.e0.std():.4f};"
      f"  g tangent at s = 0 = cos e0 sin d0: mean {np.mean(np.cos(R.e0) * np.sin(R.d0)):+.4f}")
print(f"(b) phase of least g at x_s_tot = 0: mean {R.p_gmax0.mean():+.3f} sd {R.p_gmax0.std():.3f} d (range {R.p_gmax0.min():+.2f} .. {R.p_gmax0.max():+.2f});"
      f" local minima of g in [-15, 40]: {sorted(set(R.nmin_g))}")
print(f"    per object (own x_s_tot): mean p_gmax {R.mean_pgo.mean():+.3f} d")
print(f"    mu_delta {R.mu_delta.mean():+.3f} sd {R.mu_delta.std():.3f};  true g-max time - t0 (sample mean over objects): "
      f"{R.mean_tgmax.mean():+.3f} sd {R.mean_tgmax.std():.3f} d")
print(f"    per-object true g-max - t0, posterior mean: median {np.median(TG.mean(0)):+.3f}, sd over objects {TG.mean(0).std():.3f}")
print(f"(c) sign changes of T_g: in |s| < 1 {sorted(set(R.nchg_s1))}; over [smin, smax] {sorted(set(R.nchg_all))}")
print('    where (first 3 draws):', [[float(v) for v in x] for x in R.s_chg[:3]])
print('    near s = 0 (s = -0.5, -0.2, -0.05, 0.05, 0.2, 0.5), median over draws:')
print('      T_g  :', np.round(np.median(np.array(R.tg_near.tolist()), 0), 4))
print('      phase:', np.round(np.median(np.array(R.p_near.tolist()), 0), 3))
