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
          H0 only moves the zero point), R_g the coefficient for ZTF g (below);
  sigma   maximum likelihood of N(M_i | M0, sigma^2 + e_i^2 + s_pv,i^2), e_i the
          object's posterior sd within the copy, s_pv,i = (5/ln 10) v_pec / (c z).

Reported: the median over copies of sigma-hat and of its Fisher error, and the
spread of sigma-hat over copies (what the globals' uncertainty does), for each
v_pec in --vpec; raw, and standardised linearly on this model's own
parameters: colour (de-reddened for the Milky Way by (R_g - R_r) E(B-V)), then
colour and x_p, then colour, x_p and x_psi, and the same with x_s (a time
stretch is a fixed mix of x_s and x_p).  The coefficients are fitted with
M0 and sigma, and each object's error is the within-copy variance of
M - beta . X, so covariate errors and their correlation with M are carried.
The catalogue's SALT2 parameters never enter.

R_g.  The SF11 recipe applied to the ZTF bandpasses themselves: F99 at
R_V = 3.1, times 0.86, per unit raw SFD E(B-V), with no Bessell-to-Landolt
rescaling.  Defaults are the coefficients measured for this model's own
quantities by reddening the floors' SN templates and refitting: 3.16 for m_g
at the kappa zero and 1.03 for colr.  --synth uses a 7000 K blackbody on
--bandpass-g/-r instead; --no-mw leaves the Milky Way in.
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


def sf11_R(wave, trans) -> float:
    """SF11 recipe on a bandpass: F99 at R_V = 3.1 on a 7000 K blackbody, x 0.86."""
    return 0.86 * synth_R(wave, trans)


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


def ml_sigma(Y, spv2, extra=None):
    """ML of N(M_i - beta . X_i | M0, sigma^2 + e_i^2 + spv2_i).

    Y is (objects, draws, 1 + k): M and k covariates, the draws of one copy.
    e_i^2 is the within-copy variance of M - beta . X, so the errors on the
    covariates and their correlation with M are carried.  Returns M0, sigma,
    the error on sigma from the numerical Hessian, and beta."""
    k = Y.shape[2] - 1
    mean = Y.mean(1)
    C = np.einsum("ndi,ndj->nij", Y - mean[:, None], Y - mean[:, None]) / Y.shape[1]
    if extra is not None:                # (objects, 1 + k, 1 + k), e.g. the shared SFD error
        C = C + extra

    def nll(t):
        w = np.concatenate([[1.0], -t[2:]])
        e2 = np.einsum("i,nij,j->n", w, C, w) + spv2
        V = np.exp(2 * t[1]) + e2
        r = mean @ w - t[0]
        return 0.5 * np.sum(r ** 2 / V + np.log(V))
    t0 = np.concatenate([[mean[:, 0].mean(), np.log(max(mean[:, 0].std(), 0.02))], np.zeros(k)])
    r = minimize(nll, t0, method="Nelder-Mead",
                 options=dict(xatol=1e-8, fatol=1e-10, maxiter=40000, maxfev=40000))
    r = minimize(nll, r.x, method="BFGS")
    x = r.x
    h, n = 1e-4, len(x)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            ei, ej = np.eye(n)[i] * h, np.eye(n)[j] * h
            H[i, j] = (nll(x + ei + ej) - nll(x + ei - ej) - nll(x - ei + ej)
                       + nll(x - ei - ej)) / (4 * h * h)
    cov = np.linalg.inv(H)
    sig = np.exp(x[1])
    return x[0], sig, float(sig * np.sqrt(cov[1, 1])), x[2:]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--bandpass-g", default=None, help="two-column wavelength [A], transmission")
    ap.add_argument("--bandpass-r", default=None, help="the same for ZTF r")
    ap.add_argument("--R-g-p0", type=float, default=3.16,
                    help="A_g / E(B-V)_SFD for the SN spectrum at the kappa = 0 phase "
                         "(F99 x 0.86 on the P48 g curve, measured on the model's own fit)")
    ap.add_argument("--R-gr", type=float, default=1.03,
                    help="(R_g - R_r) / E(B-V)_SFD carried by colr, measured the same way")
    ap.add_argument("--synth", action="store_true",
                    help="use the 7000 K blackbody synthesis on --bandpass-g/-r instead")
    ap.add_argument("--no-mw", action="store_true", help="leave Milky Way extinction in")
    ap.add_argument("--sigma-E-frac", type=float, default=0.0,
                    help="fractional SFD error on E(B-V), carried as a variance correlated "
                         "between M_g and colr (the DR2 table's mwebv_err is zero)")
    ap.add_argument("--no-chip-ref", action="store_true",
                    help="leave out the reference chip's zero-point error (see below)")
    ap.add_argument("--tag", default="", help="write to <run>/dispersion-<tag>")
    ap.add_argument("--zp-sd", nargs=2, type=float, default=None,
                    help="reference-chip fractional zero-point sd (g, r); default the run's zp_sd")
    ap.add_argument("--vpec", nargs="*", type=float, default=[150.0, 250.0, 300.0])
    ap.add_argument("--per-copy", type=int, default=10, help="local draws per copy used")
    ap.add_argument("--omega-m", type=float, default=0.3)
    ap.add_argument("--exclude", nargs="*", default=[], help="names to leave out")
    args = ap.parse_args()

    from astropy.cosmology import FlatLambdaCDM
    run = R.load(args.run)
    names = run.names
    tab = pd.read_csv(args.table, comment="#").set_index("ztfname")
    out = Path(args.run) / (f"dispersion-{args.tag}" if args.tag else "dispersion")
    out.mkdir(exist_ok=True)

    if args.no_mw:
        Rg, Rr, mw_note = 0.0, 0.0, "Milky Way extinction NOT removed (--no-mw)"
    elif args.synth:
        w, t = np.loadtxt(args.bandpass_g, unpack=True)[:2]
        Rg = sf11_R(w, t)
        w, t = np.loadtxt(args.bandpass_r, unpack=True)[:2]
        Rr = sf11_R(w, t)
        mw_note = f"R_g = {Rg:.3f}, R_r = {Rr:.3f} (F99 x 0.86, 7000 K blackbody)"
    else:
        Rg, Rr = args.R_g_p0, args.R_g_p0 - args.R_gr
        mw_note = f"R_g(p0) = {Rg:.3f}, R_g - R_r = {Rg - Rr:.3f} (F99 x 0.86, SN spectrum)"
    mw_note += f"; sigma_E = {args.sigma_E_frac:.2f} E"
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
    # the model's colour is observed g - r at peak, so it carries Milky Way
    # reddening too; standardising on it as is would correct twice
    col0 = col - (Rg - Rr) * ebv[:, None]

    nc = cid.max() + 1
    xp_mean = np.array([run.draws[f"x_p_rel.{i}"].to_numpy()[rows].mean() for i in keep])
    xpsi_mean = np.array([run.draws[f"x_psi_rel.{i}"].to_numpy()[rows].mean() for i in keep])
    per = pd.DataFrame(dict(name=[names[i - 1] for i in keep], z=zz, mwebv=ebv, mu=mu,
                            m_g=np.nanmean(m, 1), M_g=np.nanmean(M, 1), colr=col.mean(1),
                            colr0=col0.mean(1), x_p=xp_mean, x_psi=xpsi_mean,
                            sd_within=np.nanmean([np.nanstd(M[:, cid == j], 1)
                                                  for j in range(nc)], 0),
                            sd_total=np.nanstd(M, 1)))
    per.to_csv(out / "per_object.csv", index=False)
    zp_sd = np.asarray(args.zp_sd if args.zp_sd else run.data.get("zp_sd", [0.0, 0.0]), float)
    s_ref = np.zeros(2) if args.no_chip_ref else 2.5 / np.log(10) * zp_sd
    mw_note += f"; reference-chip zero point {s_ref[0]:.4f} g, {s_ref[1]:.4f} r mag"
    res = []
    xp = np.array([run.draws[f"x_p_rel.{i}"].to_numpy()[rows] for i in keep])
    xpsi = np.array([run.draws[f"x_psi_rel.{i}"].to_numpy()[rows] for i in keep])
    xs = np.array([run.draws[f"x_s_tot.{i}"].to_numpy()[rows] for i in keep])
    covs = {"none": [], "colour": [col0], "colour+x_p": [col0, xp],
            "colour+x_p+x_psi": [col0, xp, xpsi], "colour+x_s+x_p": [col0, xs, xp],
            "colour+x_s+x_p+x_psi": [col0, xs, xp, xpsi]}
    for label, X in covs.items():
        for vp in args.vpec:
            spv2 = (5 / np.log(10) * vp / (C_KMS * zz)) ** 2
            sig = []
            for j in range(nc):
                Y = np.stack([M[:, cid == j]] + [x[:, cid == j] for x in X], axis=2)
                # the same E enters M_g (R_g) and colr0 (R_g - R_r): one correlated term
                gE = np.zeros((len(keep), Y.shape[2]))
                gE[:, 0] = Rg
                if X and X[0] is col0:
                    gE[:, 1] = Rg - Rr
                sE = args.sigma_E_frac * ebv
                extra = (sE ** 2)[:, None, None] * gE[:, :, None] * gE[:, None, :]
                # The reference chip of each band carries no per-chip term in
                # the fit (its zero point is m_peak and colr), so its zero-point
                # error, zp_sd per band, is not in the posterior and enters
                # here: g moves M_g and colr0 together, r moves colr0 alone.
                vg = np.zeros(Y.shape[2]); vr = np.zeros(Y.shape[2])
                vg[0] = s_ref[0]
                if X and X[0] is col0:
                    vg[1] = s_ref[0]
                    vr[1] = -s_ref[1]
                extra = extra + (np.outer(vg, vg) + np.outer(vr, vr))[None]
                sig.append(ml_sigma(Y, spv2, extra))
            M0 = np.array([q[0] for q in sig])
            sg = np.array([q[1] for q in sig])
            es = np.array([q[2] for q in sig])
            be = np.array([q[3] for q in sig]) if X else np.zeros((len(sig), 0))
            res.append(dict(standardised=label, v_pec=vp, n_obj=len(keep), n_copies=len(sig),
                            sigma_int=np.median(sg), sigma_err_stat=np.median(es),
                            sigma_spread_globals=np.std(sg), M0=np.median(M0),
                            beta=" ".join(f"{v:+.3f}" for v in np.median(be, 0)),
                            median_s_pv=np.median(np.sqrt(spv2))))
    res = pd.DataFrame(res)
    res.to_csv(out / "sigma_int.csv", index=False)
    meta = dict(p0_median=float(np.nanmedian(z0)), p0_16=float(np.nanpercentile(z0, 16)),
                p0_84=float(np.nanpercentile(z0, 84)), copies_without_zero=int(np.sum(nz == 0)),
                mw=mw_note, omega_m=args.omega_m, excluded=args.exclude)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
