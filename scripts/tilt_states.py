"""Re-express a rot_mean3 g/r/i posterior state in the tilted chart (2026-12-14).

    python scripts/tilt_states.py --data D.json --draws c3/draws.csv [--row -1] --rchart Rchart.json --out init.json

Takes one stored draw (untilted chart), computes the curve's unit tangent on a
fine grid in u = asinh(s/delta) over the turning range, rotates it into the
chart frame (T_chart = Rchart' T, since forward() maps chart -> (g, r, i) by
Rchart), and fits d_til and e_til to the chart-frame angles (psi unwrapped,
theta = asin T_z) by linear least squares in the same Legendre basis.  Every
other parameter is copied.  Prints the fit's angle rms and the closest approach
of the tangent to each chart's pole, so a state that cannot be expressed in the
tilted chart at this basis size is visible.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "jax")); sys.path.insert(0, str(R / "scripts"))
import dgsn_jax_mean3 as M3
from dgsn_jax import leg_series
from conv_states import row2p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--draws', required=True)
    ap.add_argument('--row', type=int, default=-1); ap.add_argument('--rchart', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--n', type=int, default=4001)
    A = ap.parse_args()
    d = json.load(open(A.data)); TD = M3.build(d)
    assert TD['n_band'] == 3 and not d.get('chart_rot', 0)
    Rc = np.asarray(json.load(open(A.rchart)), float)
    if isinstance(Rc, dict): Rc = np.asarray(Rc['Rchart'], float)
    Rc = Rc.reshape(3, 3)
    r = pd.read_csv(A.draws).iloc[A.row]; p = row2p(r)
    K, Ke = TD['Kpsi'], TD['Ke']
    T, P0 = np.asarray(TD['T']), np.asarray(TD['P0'])
    u = np.linspace(TD['ulo'], TD['uhi'], A.n)
    uj = jnp.asarray(u)[:, None]

    def ang(c, off, kmax):
        cc = np.concatenate([np.asarray(c[1:], float), np.zeros(K - kmax)])
        Tc = T @ cc
        return off + c[0] - P0 @ Tc + np.asarray(leg_series(uj, jnp.asarray(Tc), TD['ulo'], TD['uhi']))[:, 0]
    ps = ang(p['d_til'], -np.pi / 2, K); th = ang(p['e_til'], 0.0, Ke)
    Tv = np.stack([np.cos(th) * np.cos(ps), np.cos(th) * np.sin(ps), np.sin(th)])
    Tc = Rc.T @ Tv
    psc = np.unwrap(np.arctan2(Tc[1], Tc[0])); thc = np.arcsin(np.clip(Tc[2], -1, 1))
    # psi at u = 0 is -pi/2 + d0: pick the unwrapping branch nearest -pi/2 there
    i0 = int(np.argmin(np.abs(u))); psc = psc - 2 * np.pi * np.round((psc[i0] + np.pi / 2) / (2 * np.pi))
    out = []
    for tgt, off, kmax in ((psc, -np.pi / 2, K), (thc, 0.0, Ke)):
        E = np.eye(kmax)
        Amat = np.stack([ang(E[k], 0.0, kmax) - ang(0 * E[0], 0.0, kmax) for k in range(kmax)], 1)
        c = np.linalg.lstsq(Amat, tgt - ang(0 * E[0], off, kmax), rcond=None)[0]
        res = tgt - ang(c, off, kmax)
        out.append((c, np.sqrt(np.mean(res ** 2)), np.abs(res).max()))
    q = dict(p); q['d_til'] = out[0][0]; q['e_til'] = out[1][0]
    print(f"old chart: tangent closest to pole {np.degrees(np.pi / 2 - np.abs(np.arcsin(np.clip(Tv[2], -1, 1)))).min():.1f} deg; "
          f"tilted chart: {np.degrees(np.pi / 2 - np.abs(thc)).min():.1f} deg")
    print(f"chart psi range {psc.min():.2f}..{psc.max():.2f} rad, theta {np.degrees(thc.min()):.0f}..{np.degrees(thc.max()):.0f} deg")
    print(f"LS fit rms/max: psi {out[0][1]:.4f}/{out[0][2]:.3f} rad, theta {out[1][1]:.4f}/{out[1][2]:.3f} rad")
    print('d_til', np.round(out[0][0][:6], 2).tolist(), 'e_til', np.round(out[1][0][:6], 2).tolist())
    json.dump({k: (np.asarray(v).tolist() if np.ndim(v) else v) for k, v in q.items()}, open(A.out, 'w'))


if __name__ == '__main__':
    main()
