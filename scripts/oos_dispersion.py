"""Intrinsic dispersion of absolute g at the phase where the mean track's
curvature vanishes between +10 and +20 d, from an out-of-sample run.

    python scripts/oos_dispersion.py --run runs/oos-xgq-R-k812-n60 \\
        --table data/raw/ztfsniadr2_lite/tables/snia_data.csv --bandpass-g path/to/ztfg.dat

Per copy (one training draw of the globals):

  p0      the zero of kappa in [+10, +20] d rest frame of the sample-average
          supernova of the centred gauge (x_p = x_psi = 0, x_s = b_0/sqrt(vhi-vlo),
          the training sample's mean), through stan/viz_rot.stan;
  m_g     each held-out object's model g at rest-frame phase p0 (observed
          bandpass, no K-correction: z < 0.05), through the same program at the
          copy's own local draws;
  M_g     m_g - mu(z) - R_g E(B-V)_SFD, mu in flat LambdaCDM (Om = 0.3, H0 = 70;
          H0 only moves the zero point), R_g the SF11 coefficient synthesised
          for ZTF g (below);
  sigma   maximum likelihood of N(M_i | M0, sigma^2 + e_i^2 + s_pv,i^2), e_i the
          object's posterior sd within the copy, s_pv,i = (5/ln 10) v_pec / (c z).

Reported: the median over copies of sigma-hat and of its Fisher error, and the
spread of sigma-hat over copies (what the globals' uncertainty does), for each
v_pec in --vpec; once raw, and once standardised on this model's colour c
(M_i - beta c_i, beta fitted with M0 and sigma, the errors carrying
beta^2 var c - 2 beta cov(M, c) from each copy's draws).  The catalogue's
SALT2 parameters never enter.

R_g.  Schlafly & Finkbeiner (2011) coefficients are A_b / E(B-V)_SFD on the raw
SFD map: F99 at R_V = 3.1 on a 7000 K source, times 0.86.  The same synthesis
on Bessell B and V here gives 3.478 and 2.638 against SF11's Landolt 3.626 and
2.742, so the ZTF value is scaled by their mean ratio (``--sf11-cal``), and
that scale is a systematic of about 0.5 percent between B and V.  Without
--bandpass-g the Milky Way term is left out and the result says so.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dgsn.viz import run as R  # noqa: E402
from dgsn.viz.forward import evaluate  # noqa: E402

C_KMS = 299792.458
BV_SF11 = {"bessellb": 3.626, "bessellv": 2.742}     # SF11 Table 6, Landolt B, V at R_V = 3.1


def synth_R(wave, trans, T=7000.0, rv=3.1, ebv=0.01) -> float:
    """A_b / E(B-V)_true for F99 at R_V on a T blackbody, photon-counting."""
    import extinction
    w = np.linspace(wave.min(), wave.max(), 2000)
    t = np.interp(w, wave, trans)
    h, c, k = 6.626e-27, 2.998e10, 1.381e-16
    lam = w * 1e-8
    F = 1 / lam ** 5 / np.expm1(h * c / (lam * k * T))
    A = extinction.fitzpatrick99(w.astype(float), rv * ebv, rv)
    return float(-2.5 * np.log10(np.trapezoid(F * 10 ** (-0.4 * A) * t * w, w)
                                 / np.trapezoid(F * t * w, w)) / ebv)


def sf11_R(wave, trans) -> tuple[float, float]:
    """SF11-scale coefficient for a bandpass, and the calibration factor used."""
    import sncosmo
    cal = []
    for b, ref in BV_SF11.items():
        bp = sncosmo.get_bandpass(b)
        cal.append(ref / (0.86 * synth_R(bp.wave, bp.trans)))
    k = float(np.mean(cal))
    return 0.86 * k * synth_R(wave, trans), k


def kappa_zero(run, rows, lo=10.0, hi=20.0):
    """Zero of kappa in [lo, hi] d of the centred gauge's average object, per row."""
    d = run.data
    Kq, Kpsi = int(d["Kq"]), int(d["Kpsi"])
    vspan = np.arcsinh(d["pmax"] / d["delta_p"]) - np.arcsinh(d["pmin"] / d["delta_p"])
    v = lambda stem, n: run.vec(stem, n, rows)
    n = len(rows)
    inp = dict(a_e=v("a", Kq - 1), b_e=v("b", Kq - 1), c_e=v("c", Kpsi - 1), d_e=v("d", Kpsi - 1),
               alpha_e=run.draws["d_0"].to_numpy()[rows], m_peak_e=np.zeros(n),
               colr_e=np.zeros(n), x_s_e=run.draws["b_0"].to_numpy()[rows] / np.sqrt(vspan),
               x_p_e=np.zeros(n), x_psi_e=np.zeros(n), delta_t_e=np.zeros(n), z_e=np.zeros(n))
    p = np.linspace(lo - 2, hi + 2, 241)
    s = np.linspace(d["smin"], d["smax"], 1601)
    o = evaluate("viz_rot", d, inp, p, s)
    z0 = np.full(n, np.nan)
    nz = np.zeros(n, int)
    for k in range(n):
        kp = np.interp(o["s_of_p"][k], s, o["kappa"][k])
        j = np.flatnonzero((p[:-1] >= lo) & (p[1:] <= hi) & (np.sign(kp[:-1]) != np.sign(kp[1:])))
        zs = [p[i] - kp[i] * (p[i + 1] - p[i]) / (kp[i + 1] - kp[i]) for i in j]
        nz[k] = len(zs)
        if zs:
            z0[k] = zs[0] if len(zs) == 1 else zs[int(np.argmin(np.abs(np.array(zs) - 15)))]
    return z0, nz


def object_mag(run, i, rows, p0):
    """Object i's model g at rest-frame phase p0[k] for each row k."""
    from dgsn.viz import variants as V
    inp = V.get("rot_xgq").object_inputs(run, rows, i)
    p = np.arange(np.nanmin(p0) - 0.5, np.nanmax(p0) + 0.55, 0.1)
    o = evaluate("viz_rot", run.data, inp, p)
    return np.array([np.interp(p0[k], p, o["mag_g"][k]) for k in range(len(rows))])


def ml_sigma(M, vM, spv2, c=None, vc=None, cMc=None):
    """ML of N(M - beta c | M0, sigma^2 + e^2), e^2 = vM + beta^2 vc - 2 beta cMc + spv2;
    beta = 0 when c is None.  Returns M0, sigma, the error on sigma from the
    numerical Hessian of the negative log likelihood, and beta."""
    std = c is not None

    def nll(t):
        b = t[2] if std else 0.0
        e2 = vM + spv2 + ((b * b * vc - 2 * b * cMc) if std else 0.0)
        V = np.exp(2 * t[1]) + e2
        r = M - t[0] - (b * c if std else 0.0)
        return 0.5 * np.sum(r ** 2 / V + np.log(V))
    t0 = [np.mean(M), np.log(max(np.std(M), 0.02))] + ([1.0] if std else [])
    r = minimize(nll, np.array(t0), method="Nelder-Mead",
                 options=dict(xatol=1e-8, fatol=1e-10, maxiter=20000))
    x = r.x
    h = 1e-4
    n = len(x)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            ei, ej = np.eye(n)[i] * h, np.eye(n)[j] * h
            H[i, j] = (nll(x + ei + ej) - nll(x + ei - ej) - nll(x - ei + ej)
                       + nll(x - ei - ej)) / (4 * h * h)
    cov = np.linalg.inv(H)
    sig = np.exp(x[1])
    return x[0], sig, float(sig * np.sqrt(cov[1, 1])), (x[2] if std else 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--bandpass-g", default=None, help="two-column wavelength [A], transmission")
    ap.add_argument("--vpec", nargs="*", type=float, default=[150.0, 250.0, 300.0])
    ap.add_argument("--per-copy", type=int, default=10, help="local draws per copy used")
    ap.add_argument("--omega-m", type=float, default=0.3)
    ap.add_argument("--exclude", nargs="*", default=[], help="names to leave out")
    args = ap.parse_args()

    from astropy.cosmology import FlatLambdaCDM
    run = R.load(args.run)
    names = run.names
    tab = pd.read_csv(args.table, comment="#").set_index("ztfname")
    out = Path(args.run) / "dispersion"
    out.mkdir(exist_ok=True)

    if args.bandpass_g:
        w, t = np.loadtxt(args.bandpass_g, unpack=True)[:2]
        Rg, cal = sf11_R(w, t)
        mw_note = f"R_g = {Rg:.3f} (SF11 scale, calibration {cal:.4f})"
    else:
        Rg, mw_note = 0.0, "Milky Way extinction NOT removed (no --bandpass-g)"
    print(mw_note)

    # copies: rows sharing a training draw
    key = run.draws.train_chain.astype(str) + ":" + run.draws.train_draw.astype(str)
    copies = {k: np.flatnonzero(key.to_numpy() == k) for k in pd.unique(key)}
    rng = np.random.default_rng(0)
    first = np.array([idx[0] for idx in copies.values()])
    z0, nz = kappa_zero(run, first)
    print(f"kappa = 0 in [10, 20] d: median {np.nanmedian(z0):+.2f} d, 16-84% "
          f"{np.nanpercentile(z0, 16):+.2f} to {np.nanpercentile(z0, 84):+.2f}; "
          f"copies with none {np.sum(nz == 0)}, with several {np.sum(nz > 1)}")
    use = {k: rng.choice(idx, min(args.per_copy, len(idx)), replace=False)
           for (k, idx), zz in zip(copies.items(), z0) if np.isfinite(zz)}
    rows = np.concatenate(list(use.values()))
    p0 = np.concatenate([np.full(len(v), zz) for v, zz in
                         zip(use.values(), z0[np.isfinite(z0)])])
    cid = np.concatenate([np.full(len(v), j) for j, v in enumerate(use.values())])

    cosmo = FlatLambdaCDM(H0=70, Om0=args.omega_m)
    keep = [i for i, n in enumerate(names, start=1) if n not in set(args.exclude)]
    m = np.full((len(keep), len(rows)), np.nan)
    for r, i in enumerate(keep):
        m[r] = object_mag(run, i, rows, p0)
    col = np.array([run.draws[f"colr.{i}"].to_numpy()[rows] for i in keep])
    zz = np.array([tab.loc[names[i - 1], "redshift"] for i in keep])
    ebv = np.array([tab.loc[names[i - 1], "mwebv"] for i in keep])
    mu = cosmo.distmod(zz).value
    M = m - mu[:, None] - Rg * ebv[:, None]

    nc = cid.max() + 1
    per = pd.DataFrame(dict(name=[names[i - 1] for i in keep], z=zz, mwebv=ebv, mu=mu,
                            m_g=np.nanmean(m, 1), M_g=np.nanmean(M, 1), colr=col.mean(1),
                            sd_within=np.nanmean([np.nanstd(M[:, cid == j], 1)
                                                  for j in range(nc)], 0),
                            sd_total=np.nanstd(M, 1)))
    per.to_csv(out / "per_object.csv", index=False)
    res = []
    for std in (False, True):
        for vp in args.vpec:
            spv2 = (5 / np.log(10) * vp / (C_KMS * zz)) ** 2
            sig = []
            for j in range(nc):
                Mj, cj = M[:, cid == j], col[:, cid == j]
                cMc = ((Mj - Mj.mean(1, keepdims=True)) * (cj - cj.mean(1, keepdims=True))).mean(1)
                sig.append(ml_sigma(Mj.mean(1), Mj.var(1), spv2,
                                    *((cj.mean(1), cj.var(1), cMc) if std else ())))
            sig = np.array(sig)
            res.append(dict(standardised="colour" if std else "none", v_pec=vp, n_obj=len(keep),
                            n_copies=len(sig), sigma_int=np.median(sig[:, 1]),
                            sigma_err_stat=np.median(sig[:, 2]),
                            sigma_spread_globals=np.std(sig[:, 1]), M0=np.median(sig[:, 0]),
                            beta=np.median(sig[:, 3]), median_s_pv=np.median(np.sqrt(spv2))))
    res = pd.DataFrame(res)
    res.to_csv(out / "sigma_int.csv", index=False)
    meta = dict(p0_median=float(np.nanmedian(z0)), p0_16=float(np.nanpercentile(z0, 16)),
                p0_84=float(np.nanpercentile(z0, 84)), copies_without_zero=int(np.sum(nz == 0)),
                mw=mw_note, omega_m=args.omega_m, excluded=args.exclude)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
