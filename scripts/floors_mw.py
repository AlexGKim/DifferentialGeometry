"""The Galactic extinction floor at a training run's own globals: what the
constant the fit absorbs is, and what the phase drift does to the shape.

    python scripts/floors_mw.py --train-run runs/xgq-R-k812-n60 --out runs/floors-mw-xgq

scripts/floors.py measured this once, against SALT2-placed K = (24, 16)
globals and with E(B-V)_SFD passed to sncosmo as if it were the true value.
This repeats it through the program of record: each template light curve is
fitted by stan/rot_oos.stan (L-BFGS, best of several starts) at --G training
draws of the globals, and the forward map is read back through
stan/viz_rot.stan.  Templates are a systematic here, never a fit input.

Per template (Hsiao; SALT2 at x1 = -2, 0, 1.5, c = 0), redshift and
E = E(B-V)_SFD, three noise-free light curves on a 2 d cadence at
signal-to-noise 50 at peak, as floors.py makes them:

  clean       no dust;
  dusty       F99 R_V = 3.1 in the observer frame at E(B-V)_true = 0.86 E
              (Schlafly & Finkbeiner 2011), as SALT2 applies it;
  translated  clean, shifted by the dusty template's A_g, A_r at g maximum.

Reported per unit E, median and range over the G copies:

  dusty - clean        m_peak and colr: the constant the fit actually
                       absorbs, i.e. the coefficients to subtract downstream;
                       m_g at the kappa = 0 phase p0: the coefficient for the
                       dispersion step's magnitude;
  dusty - translated   x_s_tot, x_p, x_psi, lambda* (the slope dg/d(g-r) at
                       p0) and p0 itself: the drift, what is not a translation.

p0 is the zero of the fitted object's kappa in [+10, +20] d (as
oos_dispersion.py reads it for the sample average), one per fit.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dgsn.eval import oos  # noqa: E402
from dgsn.salt.tracks import BANDS, _model, g_maximum  # noqa: E402
from dgsn.stan import data as D  # noqa: E402
from dgsn.viz import run as R  # noqa: E402
from dgsn.viz.forward import evaluate  # noqa: E402

SFD_TO_TRUE = 0.86
PARS = ("m_peak", "colr", "x_s_tot", "x_p", "x_psi", "delta_t")


def epochs(source, z, ebv_sfd, x1=None, cadence=2.0, snr_peak=50.0, m_peak=18.0,
           shift=None):
    """Noise-free epochs, times from the dust-free template's g maximum at z."""
    ref = _model(source)
    m = _model(source, ebv=SFD_TO_TRUE * ebv_sfd)
    for mm in (ref, m):
        mm.set(z=z, t0=0.0)
        if x1 is not None:
            mm.set(x1=x1, c=0.0)
    if ebv_sfd:
        m.set(mwebv=SFD_TO_TRUE * ebv_sfd)
    ref.set_source_peakmag(m_peak, "ztfg", "ab")
    m.set_source_peakmag(m_peak, "ztfg", "ab")   # source amplitude only: dust stays on top
    t_g = g_maximum(ref)
    p_obs = np.arange(D.DATA_WINDOW[0], D.DATA_WINDOW[1] + 1e-9, cadence) * (1 + z)
    dt = np.concatenate([p_obs, p_obs + 0.5 * cadence])
    band = np.concatenate([np.ones(len(p_obs), int), 2 * np.ones(len(p_obs), int)])
    f = np.empty(len(dt))
    for b in (1, 2):
        s = band == b
        f[s] = m.bandflux(BANDS[b - 1], t_g + dt[s], zp=D.ZP, zpsys="ab")
    if shift is not None:
        f = f * 10 ** (-0.4 * np.where(band == 1, shift[0], shift[1]))
    ok = np.isfinite(f) & (f > 0)
    A = None
    if ebv_sfd:
        A = tuple(-2.5 * np.log10(m.bandflux(b, t_g) / ref.bandflux(b, t_g)) for b in BANDS)
    ref_flux = ref.bandflux("ztfg", t_g, zp=D.ZP, zpsys="ab")
    sig = np.full(ok.sum(), ref_flux / snr_peak)
    return dict(dt=dt[ok], f=f[ok], sig_f=sig, band=band[ok], z=z, m_bright=m_peak), A


def best_fit(data, starts, d_sd, tmp):
    opt = [r for r in (oos._optimize(data, u0, tmp) for u0 in starts) if r is not None]
    kept = [r for r in opt if abs(r["d"]) <= oos.D_KEEP * d_sd]
    if not kept:
        return None
    r = max(kept, key=lambda r: r["lp"])
    return {k: r[k] for k in PARS + ("lp", "u")}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--G", type=int, default=6, help="training draws (copies)")
    ap.add_argument("--starts", type=int, default=6)
    ap.add_argument("--z", nargs="*", type=float, default=[0.01, 0.04])
    ap.add_argument("--ebv", nargs="*", type=float, default=[0.1, 0.3, 1.06])
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args()

    train = R.load(args.train_run)
    td = train.data
    rows = oos.pick_rows(train.draws, args.G, args.seed)
    d_sd = float(td["d_sd"])
    vspan = float(np.arcsinh(td["pmax"] / td["delta_p"]) - np.arcsinh(td["pmin"] / td["delta_p"]))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "tmp"
    templates = [("hsiao", None), ("salt2", -2.0), ("salt2", 0.0), ("salt2", 1.5)]

    fits = []
    t_all = time.time()
    for src, x1 in templates:
        for z in args.z:
            cases = {("clean", 0.0): epochs(src, z, 0.0, x1)[0]}
            for E in args.ebv:
                dusty, A = epochs(src, z, E, x1)
                cases[("dusty", E)] = dusty
                cases[("translated", E)] = epochs(src, z, 0.0, x1, shift=A)[0]
            for gi, row in enumerate(rows):
                glob = oos.globals_block(td, train.draws, [row])
                pop = oos.start_points(train.draws, int(td["N_sn"]), 18.0,
                                       float(glob["b0_g"][0]), np.sqrt(vspan), args.starts,
                                       args.seed + gi)
                base = None
                for (kind, E), ep in cases.items():
                    dat = oos.object_data(td, ep, glob)
                    st = pop if base is None else np.vstack([base["u"], pop[:2]])
                    r = best_fit(dat, st, d_sd, tmp)
                    if r is None:
                        print(f"  {src} x1={x1} z={z} {kind} E={E} copy {gi}: no kept optimum")
                        continue
                    if base is None:
                        base = r
                    fits.append(dict(template=src if x1 is None else f"salt2 x1={x1:+.1f}",
                                     z=z, kind=kind, E=E, copy=gi, row=int(row),
                                     **{k: r[k] for k in PARS + ("lp",)}))
            print(f"{src} x1={x1} z={z}: {time.time() - t_all:.0f} s", flush=True)
    F = pd.DataFrame(fits)

    # forward map at every fit: kappa's zero in [10, 20] d, the slope there, m_g there
    Kq, Kpsi = int(td["Kq"]), int(td["Kpsi"])
    r_ = F.row.to_numpy()
    v = lambda stem, n: oos._vec(train.draws, stem, n, r_)
    c0 = train.draws["c_0"].to_numpy()[r_]
    inp = dict(a_e=v("a", Kq - 1), b_e=v("b", Kq - 1), c_e=v("c", Kpsi - 1), d_e=v("d", Kpsi - 1),
               alpha_e=train.draws["d_0"].to_numpy()[r_] + F.x_psi.to_numpy() * c0,
               m_peak_e=F.m_peak.to_numpy(), colr_e=F.colr.to_numpy(),
               x_s_e=F.x_s_tot.to_numpy(), x_p_e=F.x_p.to_numpy(), x_psi_e=F.x_psi.to_numpy(),
               delta_t_e=F.delta_t.to_numpy(), z_e=F.z.to_numpy())
    p = np.linspace(8.0, 22.0, 281)
    s = np.linspace(td["smin"], td["smax"], 1601)
    o = evaluate("viz_rot", td, inp, p, s)
    p0, lam, mg0 = (np.full(len(F), np.nan) for _ in range(3))
    for k in range(len(F)):
        kp = np.interp(o["s_of_p"][k], s, o["kappa"][k])
        ps = np.interp(o["s_of_p"][k], s, o["psi"][k])
        j = np.flatnonzero((p[:-1] >= 10) & (p[1:] <= 20) & (np.sign(kp[:-1]) != np.sign(kp[1:])))
        if len(j):
            j = j[np.argmin(np.abs(p[j] - 15))]
            f = kp[j] / (kp[j] - kp[j + 1])
            p0[k] = p[j] + f * (p[j + 1] - p[j])
            psi0 = ps[j] + f * (ps[j + 1] - ps[j])
            lam[k] = np.cos(psi0) / (np.cos(psi0) - np.sin(psi0))
            mg0[k] = np.interp(p0[k], p, o["mag_g"][k])
    F["p0"], F["lambda_star"], F["m_g_p0"] = p0, lam, mg0
    F.to_csv(out / "fits.csv", index=False)

    # differences per copy, per unit E
    key = ["template", "z", "copy"]
    clean = F[F.kind == "clean"].set_index(key)
    rowsout = []
    for E in args.ebv:
        dz = F[(F.kind == "dusty") & (F.E == E)].set_index(key)
        tr = F[(F.kind == "translated") & (F.E == E)].set_index(key)
        num = list(PARS) + ["lp", "p0", "lambda_star", "m_g_p0"]
        a = dz[num] - clean.reindex(dz.index)[num]
        b = dz[num] - tr.reindex(dz.index)[num]
        for idx in dz.index:
            rowsout.append(dict(zip(key, idx), E=E,
                                R_g_eff=a.loc[idx, "m_peak"] / E,
                                R_gr_eff=a.loc[idx, "colr"] / E,
                                R_g_p0=a.loc[idx, "m_g_p0"] / E,
                                **{f"drift_{k}": b.loc[idx, k] for k in
                                   ("m_peak", "colr", "x_s_tot", "x_p", "x_psi", "lambda_star",
                                    "p0", "lp")}))
    S = pd.DataFrame(rowsout)
    S.to_csv(out / "differences.csv", index=False)
    cols = ["R_g_eff", "R_gr_eff", "R_g_p0", "drift_x_psi", "drift_x_p", "drift_x_s_tot",
            "drift_lambda_star", "drift_p0", "drift_lp"]
    summ = S.groupby(["template", "z", "E"])[cols].median()
    pd.set_option("display.width", 200)
    print("\nmedian over copies (R_* per unit E(B-V)_SFD; drift_* = dusty - translated, absolute)")
    print(summ.to_string(float_format=lambda x: f"{x:+.3f}"))
    summ.to_csv(out / "summary.csv")
    print("\nspread over copies (max - min), largest over cases:")
    spread = S.groupby(["template", "z", "E"])[cols].agg(lambda x: x.max() - x.min()).max()
    print(spread.to_string(float_format=lambda x: f"{x:.3f}"))
    (out / "meta.json").write_text(json.dumps(dict(
        train_run=str(Path(args.train_run).resolve()), G=args.G, starts=args.starts, z=args.z,
        ebv_sfd=args.ebv, sfd_to_true=SFD_TO_TRUE,
        rows=[[int(train.draws.chain.iloc[r]), int(train.draws.draw.iloc[r])] for r in rows],
        seconds=time.time() - t_all), indent=1))
    print(f"\nwrote {out}/fits.csv, differences.csv, summary.csv in {time.time() - t_all:.0f} s")


if __name__ == "__main__":
    main()
