"""Least-squares fit of a rot_mean3 model's shared curve to another converged run's mean curve (2026-12-16).

    python scripts/mean3_fit_curve.py --data jax/seeds/conv/n73gr/data-gr.json \
        --src-data jax/seeds/conv/n73ba/data-gri-bw2.json --src-draws runs/conv-out/n73ba/r2/c{1,2,3,4}/draws.csv \
        --init-x runs/conv-out/rc73/gr/pool/start-5/x.npy --out jax/seeds/conv/n73gr/curve-from-gri.json

Common recipe: the mean curve starts from a converged run on the same objects, only the per-object starts are
dispersed.  Target: the source run's posterior-mean globals (b_til, d_til, e_til) and per-object x_s_tot and
colr, every object at its own z with delta_t = 0 and m_peak = 0, g and r at rest phases -15..40 (step --dp),
through each model's own forward().  Fitted: the target model's b_til and d_til only (per-object x_s_tot and colr
held at the source's means), by L-BFGS on the summed squared magnitude difference plus the target's soft anchor
0.5 (d_til.1 / d0_sd)^2 scaled to a 0.01 mag residual.  Reports rms in mag (all, g, r) and d_til.1.
--src-xgq: the source is a rot_xgq1n run (x_p = x_psi = 0): its mean curve is rot_mean3 g/r's with b = b_til,
d = d_til[1:] and rotation alpha = d0, evaluated through rot_mean3's forward with the source's own data keys.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, jax, jax.numpy as jnp
from scipy.optimize import minimize
jax.config.update('jax_enable_x64', True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'jax'))
import dgsn_jax_mean3 as M3

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--src-data', required=True); ap.add_argument('--src-draws', nargs='+', required=True)
ap.add_argument('--init-x', default=None); ap.add_argument('--init-json', default=None); ap.add_argument('--out', required=True)
ap.add_argument('--dp', type=float, default=0.5); ap.add_argument('--free-obj', type=int, default=0, help='1: fit per-object x_s_tot and colr too (nuisance)'); ap.add_argument('--smax-fit', type=float, default=0.0, help='> 0: fit only points where the source curve has |s| <= this'); ap.add_argument('--src-xgq', type=int, default=0)
a = ap.parse_args()
P = np.arange(-15.0, 40.0 + 1e-9, a.dp); nP = len(P)
df = pd.concat([pd.read_csv(f) for f in a.src_draws], ignore_index=True)
vec = lambda k: np.array([df[c].mean() for c in df.columns if c.split('.')[0] == k and '.' in c])


def grid(TD):
    Ns = TD['N_sn']; z = np.asarray(TD['z'], float)
    T = {k: (jnp.asarray(v) if isinstance(v, np.ndarray) and v.dtype != object else v) for k, v in TD.items()}
    T['sn_id'] = jnp.asarray(np.tile(np.repeat(np.arange(Ns), nP), 2)); T['band'] = jnp.asarray(np.repeat([1, 2], Ns * nP))
    T['fdt'] = jnp.asarray(np.tile(((1 + z[:, None]) * P[None, :]).ravel(), 2)); return T


TG = M3.build(json.load(open(a.data))); Ns = TG['N_sn']; T1 = grid(TG)
if a.src_xgq:   # rot_xgq1n's mean curve (x_p = x_psi = 0) is rot_mean3 g/r's: stretch b, turning d, rotation alpha = d0
    dx = json.load(open(a.src_data)); TSx = __import__('dgsn_jax').build(dx)
    na, nb_, nc = TSx['Ka'] - 1, TSx['Kq'] - 1, TSx['Kc']
    raw = np.asarray(dx['R'], float) @ vec('w_coef')
    sq = np.sqrt(np.arcsinh(dx['pmax'] / dx['delta_p']) - np.arcsinh(dx['pmin'] / dx['delta_p']))
    dm = dict(dx); dm.update(n_band=2, N_i=0, i_index=[0] * dx['N_sn'], Ke=dx['Kpsi'], bishop=0, d0_sd=0.0, mpk_sd=0.0)
    TS = M3.build(dm); T0 = grid(TS)
    Nsx = dx['N_sn']
    src = dict(b_til=jnp.asarray(raw[na:na + nb_]), d_til=jnp.asarray(raw[na + nb_ + nc:]), e_til=jnp.zeros(1),
               x_s_tot=jnp.asarray(vec('x_s') + float(df['b_0'].mean()) / sq), colr=jnp.asarray(float(df['c_bar'].mean()) + vec('c_dev')),
               cri=jnp.zeros(Nsx), delta_t=jnp.zeros(Nsx), m_peak=jnp.zeros(Nsx))
    target = np.asarray(M3.forward(T0, src)[0])
    df = pd.concat([df, pd.DataFrame([{**{f'x_s_tot.{i + 1}': float(v) for i, v in enumerate(np.asarray(src['x_s_tot']))}, **{f'colr.{i + 1}': float(v) for i, v in enumerate(np.asarray(src['colr']))}}] * len(df))], axis=1)
    print(f'source rot_xgq1n mean curve: delta {dx["delta"]}, Kq {dx["Kq"]}, Kpsi {dx["Kpsi"]}, s +-{dx["smax"]}, lin_ext {dx.get("lin_ext", 0)}; d0 {float(src["d_til"][0]):+.4f}')
else:
    TS = M3.build(json.load(open(a.src_data))); T0 = grid(TS)
    src = {k: jnp.asarray(vec(k)) for k in ('b_til', 'd_til', 'e_til', 'x_s_tot', 'colr', 'cri')}
    src.update(delta_t=jnp.zeros(Ns), m_peak=jnp.zeros(Ns))
    target = np.asarray(M3.forward(T0, src)[0])
xs, cl = jnp.asarray(vec('x_s_tot')), jnp.asarray(vec('colr'))
nb, nd = TG['Kq'] - 1, TG['Kpsi']


def unpack(th): return dict(b_til=th[:nb], d_til=th[nb:nb + nd], x_s_tot=(th[nb + nd:nb + nd + Ns] if a.free_obj else xs), colr=(th[nb + nd + Ns:] if a.free_obj else cl), delta_t=jnp.zeros(Ns), m_peak=jnp.zeros(Ns), cri=jnp.zeros(Ns), e_til=jnp.zeros(1))


tj = jnp.asarray(target); d0sd = TG['d0_sd']
ssrc = np.asarray(M3.forward(T0, src)[2]); MSK = jnp.asarray((np.abs(ssrc) <= a.smax_fit) if a.smax_fit > 0 else np.ones_like(ssrc, bool), float)
print(f'fit points {int(MSK.sum())} of {MSK.size}')
def loss(th):
    r = M3.forward(T1, unpack(th))[0] - tj
    return 0.5 * jnp.sum(MSK * (r / 0.01) ** 2) + (0.5 * (th[nb] / d0sd) ** 2 if d0sd > 0 else 0.0)
vg = jax.jit(jax.value_and_grad(loss))
inits = []
if a.init_x:
    _, con, _, _ = M3.make_logp(TG); p = con(jnp.asarray(np.load(a.init_x)))[0]; inits.append(('init-x', np.concatenate([np.asarray(p['b_til']), np.asarray(p['d_til'])])))
if a.init_json:
    p = json.load(open(a.init_json)); inits.append(('init-json', np.concatenate([p['b_til'], p['d_til']])))
src_bd = np.concatenate([np.asarray(src['b_til'])[:nb], np.asarray(src['d_til'])[:nd]]); inits.append(('source coefficients' if a.src_xgq else 'source truncated', src_bd))
best = None
if a.free_obj: inits = [(l, np.concatenate([t, np.asarray(xs), np.asarray(cl)])) for l, t in inits]
for lab, th0 in inits:
    r = minimize(lambda t: tuple(np.asarray(v, float) for v in vg(jnp.asarray(t))), th0, jac=True, method='L-BFGS-B', options=dict(maxiter=20000, maxfun=50000))
    res = np.asarray(M3.forward(T1, unpack(jnp.asarray(r.x)))[0]) - target; h = len(res) // 2; mk = np.asarray(MSK) > 0
    print(f'   inside the fit mask: rms {np.sqrt(np.mean(res[mk] ** 2)):.4f} mag, max {np.abs(res[mk]).max():.4f}')
    rms = (np.sqrt(np.mean(res ** 2)), np.sqrt(np.mean(res[:h] ** 2)), np.sqrt(np.mean(res[h:] ** 2)))
    print(f'from {lab}: loss {r.fun:.2f} ({r.message}); rms all/g/r {rms[0]:.4f}/{rms[1]:.4f}/{rms[2]:.4f} mag; max |res| {np.abs(res).max():.4f}; d_til.1 {r.x[nb]:+.4f}; d_til.3 {r.x[nb + 2]:+.3f}', flush=True)
    if best is None or r.fun < best[0]: best = (r.fun, r.x, rms, lab)
out = dict(b_til=best[1][:nb].tolist(), d_til=best[1][nb:nb + nd].tolist(), b_0=float(df['b_0'].mean()), x_s_tot_mean=float(np.mean(vec('x_s_tot'))),
           rms=list(best[2]), from_=best[3], source=a.src_draws, c_bar=float(df['c_bar'].mean()))
Path(a.out).write_text(json.dumps(out)); print('best from', best[3], '->', a.out)
if __name__ == '__main__' and '--diag' in sys.argv[0:0] or True:
    res = np.asarray(M3.forward(T1, unpack(jnp.asarray(best[1])))[0]) - target
    R = res.reshape(2, Ns, nP); S0 = np.asarray(M3.forward(T0, src)[2]).reshape(2, Ns, nP); S1 = np.asarray(M3.forward(T1, unpack(jnp.asarray(best[1])))[2]).reshape(2, Ns, nP)
    for lo, hi in ((-15, -5), (-5, 5), (5, 15), (15, 25), (25, 40)):
        m = (P >= lo) & (P < hi); print(f'  phase {lo}..{hi}: rms g {np.sqrt(np.mean(R[0][:, m] ** 2)):.4f} r {np.sqrt(np.mean(R[1][:, m] ** 2)):.4f}; source s range {S0[0][:, m].min():+.2f}..{S0[0][:, m].max():+.2f}; target s {S1[0][:, m].min():+.2f}..{S1[0][:, m].max():+.2f}')
    o = np.sqrt(np.mean(R ** 2, axis=(0, 2))); print('  worst objects rms:', [(int(i), round(float(o[i]), 3)) for i in np.argsort(-o)[:5]], 'median', round(float(np.median(o)), 4))
