"""SALT2 places the g/r/i mean curve (model-definition.tex Section 5), and the
floor: how well rot_mean3's basis holds the SALT2 track, at two grid resolutions.

    python scripts/iband_salt_start.py --like runs/iband-n60/data-gri.json --out runs/iband-n60/salt-start.json

The SALT2 light curve at the sample-median x1, c = 0, z = 0, no dust, in ztfg,
ztfr and ztfi, on a 0.25 d grid over the selection window [-15, +40] d from the
g maximum, is fitted in magnitudes by rot_mean3's forward map (one object,
delta_t = 0): b_til, d_til, e_til, x_s, m_peak, colr, cri.  The fit starts from
the 60-SN g/r run's mean curve (--from) with e_til = 0.  Reported: rms and max
residual per band at (m, J) = (5, 8), the production grid, and (10, 12); the
two must agree or the grid is the limit.  n_band = 2 is fitted too, as the
reference for the g/r programs.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "jax"))
from dgsn_jax_mean3 import build, forward  # noqa: E402
from dgsn_jax import leg_series  # noqa: E402
from dgsn.data.sample import analysis_sample  # noqa: E402
from dgsn.salt.tracks import _model, g_maximum  # noqa: E402

jax.config.update("jax_enable_x64", True)
BANDS = ("ztfg", "ztfr", "ztfi")


def salt_track(x1, step=0.25):
    m = _model("salt2")
    m.set(z=0.0, t0=0.0, x0=1e-5, x1=float(x1), c=0.0)
    tg = g_maximum(m, 0.0, 5.0)
    p = np.arange(-15.0, 40.0 + 1e-9, step)
    return p, np.stack([m.bandmag(b, "ab", tg + p) for b in BANDS])


def synth(like, p, mags, n_band, m, J):
    xg, wg = np.polynomial.legendre.leggauss(J)
    nb = n_band
    dt = np.concatenate([p] * nb); band = np.concatenate([np.full(len(p), b + 1) for b in range(nb)])
    mag = np.concatenate(list(mags[:nb]))
    f = 10 ** (-0.4 * (mag - 30.0))
    d = {k: like[k] for k in ("Kpsi", "Kq", "delta", "delta_p", "pmin", "pmax", "smin", "smax", "gsmin", "gsmax",
                              "eps", "eps_t", "eps_s", "zp", "qbar_on", "qbar_npan", "d_sd", "mix_k")}
    d.update({k: like[k] for k in ("lin_ext", "chart_rot", "Rchart") if k in like})
    d.update(m=m, J=J, xg=xg.tolist(), wg=wg.tolist(), N_sn=1, N=len(dt), dt=dt.tolist(), f=f.tolist(),
             sig_f=(0.01 * f).tolist(), band=band.tolist(), start=[1], stop=[len(dt)], z=[0.0], mix_eps=0.0,
             n_band=nb, N_i=1 if nb == 3 else 0, i_index=[1 if nb == 3 else 0], N_grp=0,
             grp=[0] * len(dt), zp_sd=[0.0] * nb, off_sd=[0.0] * nb)
    return d, mag, band


def ls_angles(d, p, mags, nb):
    """d_til (and e_til) by linear least squares on the track's own tangent
    angles against its arclength from g maximum: a start for L-BFGS that does
    not depend on the basis (delta) the --from run used."""
    TD = build(d); Kpsi = d["Kpsi"]
    dm = np.gradient(mags[:nb], axis=1)
    if nb == 3 and d.get("chart_rot", 0):   # angles in the chart frame: T_chart = Rchart' T
        dm = np.asarray(d["Rchart"]).T @ dm
    sa = np.concatenate([[0.0], np.cumsum(np.sqrt((np.diff(mags[:nb], axis=1) ** 2).sum(0)))])
    ig = np.argmin(np.abs(p)); sa = sa - sa[ig]
    psi = np.unwrap(np.arctan2(dm[1], dm[0])); psi = psi - psi[ig] - np.pi / 2
    u = jnp.asarray(np.arcsinh(sa / d["delta"]))[:, None]

    def ang(c, off):
        Tc = TD["T"] @ c[1:]
        return off + c[0] - TD["P0"] @ Tc + np.asarray(leg_series(u, jnp.asarray(Tc), TD["ulo"], TD["uhi"]))[:, 0]
    E = np.eye(Kpsi)
    A = np.stack([ang(E[k], 0.0) - ang(0 * E[0], 0.0) for k in range(Kpsi)], 1)
    out = [np.linalg.lstsq(A, psi - ang(0 * E[0], -np.pi / 2), rcond=None)[0]]
    if nb == 3:
        th = np.arctan2(dm[2], np.hypot(dm[0], dm[1]))
        out.append(np.linalg.lstsq(A, th - ang(0 * E[0], 0.0), rcond=None)[0])
    return out


def fit(d, mag, x0, Kq, Kpsi, nb):
    TD = build(d)
    TDj = {k: (jnp.asarray(v) if isinstance(v, np.ndarray) else v) for k, v in TD.items()}
    ne = Kpsi if nb == 3 else 0

    def unpack(x):
        o = 0
        b = x[o:o + Kq - 1]; o += Kq - 1
        dd = x[o:o + Kpsi]; o += Kpsi
        e = x[o:o + ne]; o += ne
        xs, mp, cl, ci = x[o], x[o + 1], x[o + 2], x[o + 3]
        return dict(b_til=b, d_til=dd, e_til=e, x_s_tot=jnp.array([xs]), m_peak=jnp.array([mp]),
                    colr=jnp.array([cl]), cri=jnp.array([ci]), delta_t=jnp.zeros(1))

    def loss(x):
        mm = forward(TDj, unpack(x))[0]
        return jnp.sum((mm - mag) ** 2)
    vg = jax.jit(jax.value_and_grad(loss))
    r = minimize(lambda x: tuple(np.asarray(v, float) for v in vg(jnp.asarray(x))), x0, jac=True,
                 method="L-BFGS-B", options=dict(maxiter=60000, maxfun=120000, ftol=1e-15, gtol=1e-10))
    res = np.asarray(forward(TDj, unpack(jnp.asarray(r.x)))[0]) - mag
    return r, res, unpack(r.x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--like", required=True, help="the g/r/i data.json; its sibling data-gr.json is read for n_band 2")
    ap.add_argument("--from", dest="src", default="/mnt/project-files/oos/kc12-normal1-n60")
    ap.add_argument("--out", required=True)
    ap.add_argument("--delta", type=float, default=None, help="override the likes' arclength scale delta")
    a = ap.parse_args()
    likes = {3: json.loads(Path(a.like).read_text()),
             2: json.loads((Path(a.like).parent / "data-gr.json").read_text())}
    if a.delta is not None:
        for v in likes.values():
            v["delta"] = a.delta
    x1 = float(analysis_sample().x1.median())
    p, mags = salt_track(x1)
    src = json.loads((Path(a.src) / "data.json").read_text())
    row = pd.read_csv(Path(a.src) / "draws-c1.csv.gz").iloc[-1]
    w = row[[c for c in row.index if c.startswith("w_coef.")]].to_numpy(float)
    raw = np.asarray(src["R"]) @ w
    na = src["Ka"] - 1
    b0 = raw[na:na + src["Kq"] - 1]; d0 = raw[na + src["Kq"] - 1 + src["Kc"]:]
    xs0 = float(row["b_0"]) / np.sqrt(np.arcsinh(45.0) - np.arcsinh(-20.0))
    out = dict(x1_ref=x1)
    for nb in (2, 3):
        like = likes[nb]; Kq, Kpsi = like["Kq"], like["Kpsi"]
        dpad = np.concatenate([d0, np.zeros(max(Kpsi - len(d0), 0))])[:Kpsi]
        x0 = np.concatenate([b0, dpad, np.zeros(Kpsi if nb == 3 else 0),
                             [xs0, mags[0][np.argmin(np.abs(p))], 0.0, 0.3]])
        rows = []
        # (10, 12) first, then (5, 8) from its optimum: from the LS start, L-BFGS on the
        # coarse grid can stall (delta 0.05: rms 0.03 at (5, 8) against 0.01 via (10, 12))
        for (m, J) in ((10, 12), (5, 8)):
            d, mag, band = synth(like, p, mags, nb, m, J)
            if (m, J) == (10, 12) and like["delta"] != 0.005:   # the --from run's basis is delta 0.005
                ls = ls_angles(d, p, mags, nb)
                x0 = np.concatenate([b0, ls[0], ls[1] if nb == 3 else [], x0[-4:]])
            r, res, par = fit(d, mag, x0, Kq, Kpsi, nb)
            x0 = r.x
            if (m, J) == (5, 8):
                keep = {k: np.asarray(v).tolist() for k, v in par.items()}
            rows.append(f"  n_band {nb} (m, J) = ({m:2d}, {J:2d}): " + ", ".join(
                f"{BANDS[b][-1]} rms {np.sqrt(np.mean(res[band == b + 1] ** 2)):.4f} max {np.max(np.abs(res[band == b + 1])):.4f}"
                for b in range(nb)) + f"  (L-BFGS {r.nit} it, {r.message})")
        print("\n".join(rows), flush=True)
        out[f"n{nb}"] = keep
    Path(a.out).write_text(json.dumps(out))
    print(f"x1_ref {x1:.3f}; wrote {a.out}")


if __name__ == "__main__":
    main()
