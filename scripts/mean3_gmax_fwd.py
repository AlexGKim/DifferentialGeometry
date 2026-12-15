"""Where is g maximum on rot_mean3's mean curve, any tangent (Bishop or tvec)?  (2026-12-15)

    python scripts/mean3_gmax_fwd.py --data jax/seeds/conv/n60v/data-gri-v.json --draws runs/.../c{1,2,3,4}/draws.csv --n 100

The model's own forward() at synthetic g epochs: for each draw and object, epochs at rest phases P
(default -15..40 in 0.05 d) placed at t - t0 = delta_t + (1 + z) P, so the curve is evaluated exactly
as the likelihood sees it (stretch, clamp, lin_ext, tangent).  Least g magnitude gives p_gmax and the
true g-max time minus t0 = delta_t + (1 + z) p_gmax.  T_g = dg/ds along the arclength s that forward
returns (s is arclength, so this is the tangent's g component); its sign changes are counted per object
within |s| < 1 and over the evaluated range, and its value read near s = 0.  Generalises
scripts/mean3_gmax.py, which handles the Bishop frame only.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
import jax, jax.numpy as jnp
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'jax'))
import dgsn_jax_mean3 as M3

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--draws', nargs='+', required=True)
ap.add_argument('--n', type=int, default=100); ap.add_argument('--label', default='')
ap.add_argument('--dp', type=float, default=0.05)
a = ap.parse_args()
TD = M3.build(json.load(open(a.data))); Ns = TD['N_sn']; zs = np.asarray(TD['z'], float)
df = pd.concat([pd.read_csv(f) for f in a.draws], ignore_index=True)
df = df.iloc[np.linspace(0, len(df) - 1, a.n).astype(int)]
P = np.arange(-15.0, 40.0 + 1e-9, a.dp); nP = len(P)
TF = {k: (jnp.asarray(v) if isinstance(v, np.ndarray) and v.dtype != object else v) for k, v in TD.items()}; TF['sn_id'] = jnp.asarray(np.repeat(np.arange(Ns), nP)); TF['band'] = jnp.ones(Ns * nP, int)
vec = lambda r, k: np.array([r[c] for c in r.index if c.split('.')[0] == k and '.' in c])
KEYS = ('b_til', 'd_til', 'e_til', 'x_s_tot', 'delta_t', 'm_peak', 'colr', 'cri')


@jax.jit
def run(p, fdt):
    T = dict(TF); T['fdt'] = fdt
    mag, _, s, _ = M3.forward(T, p)
    return mag - p['m_peak'][T['sn_id']], s


near = np.array([-0.5, -0.2, -0.05, 0.05, 0.2, 0.5])
R, TGM = [], []
for _, r in df.iterrows():
    p = {k: jnp.asarray(vec(r, k)) for k in KEYS}
    dt = vec(r, 'delta_t')
    fdt = jnp.asarray((dt[:, None] + (1 + zs[:, None]) * P[None, :]).ravel())
    g, s = run(p, fdt); g = np.asarray(g).reshape(Ns, nP); s = np.asarray(s).reshape(Ns, nP)
    pg = P[np.argmin(g, 1)]
    Tg = np.diff(g, axis=1) / np.diff(s, axis=1); sm = 0.5 * (s[:, 1:] + s[:, :-1])
    ch = (np.sign(Tg[:, 1:]) * np.sign(Tg[:, :-1]) < 0); smc = 0.5 * (sm[:, 1:] + sm[:, :-1])
    s0 = np.array([np.interp(0.0, P, s[n]) for n in range(Ns)])
    tgn = np.array([np.interp(near, sm[n], Tg[n], left=np.nan, right=np.nan) for n in range(Ns)])
    R.append(dict(mu_delta=float(r['mu_delta']), d1=float(vec(r, 'd_til')[0]), e1=float(vec(r, 'e_til')[0]) if 'e_til.1' in r else np.nan,
                  pg_mean=pg.mean(), tg_mean=float(np.mean(dt + (1 + zs) * pg)), s0max=float(np.abs(s0).max()),
                  nch_s1=float(np.mean((ch & (np.abs(smc) < 1)).sum(1))), nch_all=float(np.mean(ch.sum(1))),
                  nch_s1_max=int((ch & (np.abs(smc) < 1)).sum(1).max()), tgn=np.nanmedian(tgn, 0)))
    TGM.append(dt + (1 + zs) * pg)
D = pd.DataFrame(R); TGM = np.array(TGM)
print(f"[phase step {a.dp} d] {a.label}: {len(D)} draws, {Ns} objects, tvec {TD.get('tvec', 0)}, bishop {TD.get('bishop', 0)}, s range [{TD['smin']}, {TD['smax']}]")
print(f"  s at p = 0, max over objects and draws: {D.s0max.max():.2e}")
print(f"  P(0)=d_til.1 {D.d1.mean():+.3f} sd {D.d1.std():.3f};  Q(0)=e_til.1 {D.e1.mean():+.3f} sd {D.e1.std():.3f}")
print(f"  p_gmax (per object, own stretch): mean {D.pg_mean.mean():+.3f} sd over draws {D.pg_mean.std():.3f} d")
print(f"  mu_delta {D.mu_delta.mean():+.3f} sd {D.mu_delta.std():.3f};  true g max - t0 (object mean, observer d): {D.tg_mean.mean():+.3f} sd {D.tg_mean.std():.3f}")
print(f"  T_g sign changes per object: |s| < 1 mean {D.nch_s1.mean():.2f} (max {D.nch_s1_max.max()}), whole evaluated range mean {D.nch_all.mean():.2f}")
print(f"  T_g near s = {list(near)} (median): {np.round(np.nanmedian(np.array(D.tgn.tolist()), 0), 4)}")
np.save(f'/tmp/gmax_fwd_{a.label or "out"}.npy', TGM)
