"""Score the g/r/i comparison out of sample.

    python scripts/iband_score.py --train runs/iband-n60 --valid runs/iband-valid

1. Held-out g/r predictive density.  From oos-<model>-holdout.npz: each
   withheld g or r epoch's log mean likelihood over all copies and draws; summed
   per object; totals per model and paired differences against the extended
   g/r model with their standard error (sqrt(N) times the sd of the per-object
   difference).  Every model is scored on the same withheld fluxes.

2. Standardisation.  From oos-<model>-full.npz (validation) and the training
   draws: M = m_peak - R_g E - mu(z), mu flat LambdaCDM (Om 0.3, H0 70),
   linear in the model's own per-object terms, colours de-reddened for the
   Milky Way (g - r by 1.03 E, r - i by 0.60 E: R_g 3.16, R_r 2.13, R_i 1.53 per
   unit SFD E(B-V) on the F99 x 0.86 scale).  The coefficients, M0 and
   sigma_int are fitted by maximum likelihood on the training sixty, each
   object's error the posterior sd of M - beta.X, plus 300 km/s peculiar
   velocity; then frozen and sigma_int refitted (M0 frozen too) on validation.
   Also leave-one-out on validation alone (coefficients from the other
   validation objects), which does not lean on sixty training objects.
   Subsets: all 110, the 48 with any i, the 29 i-rich (sample.i_rich).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from dgsn.data.sample import analysis_sample, i_coverage, i_rich

C_KMS = 299792.458
R_G, E_GR, E_RI = 3.16, 1.03, 0.60
MODELS = ("xgq1n", "gri", "gr")
LABEL = dict(xgq1n="extended g/r", gri="g/r/i (2 colours + stretch)", gr="plain g/r")


def mu(z, om=0.3, h0=70.0):
    zz = np.linspace(0, 1, 2001)
    dc = np.cumsum(np.r_[0, np.diff(zz) / np.sqrt(om * (1 + zz[1:]) ** 3 + 1 - om)])
    return 5 * np.log10((1 + z) * np.interp(z, zz, dc) * C_KMS / h0) + 25


def train_draws(run, model, dtrain):
    """Per-object posterior draws (draws x objects) of the training run, chains pooled, second half... all kept."""
    D = pd.concat([pd.read_csv(Path(run) / model / f"c{c}" / "draws.csv") for c in (1, 2, 3, 4)])
    v = lambda nm: D[[h for h in D.columns if h.startswith(nm + ".")]].to_numpy(float)
    sq = np.sqrt(np.arcsinh(dtrain["pmax"] / dtrain["delta_p"]) - np.arcsinh(dtrain["pmin"] / dtrain["delta_p"]))
    out = dict(m_peak=v("m_peak"), colr=D["c_bar"].to_numpy()[:, None] + v("c_dev"),
               x_s_tot=v("x_s") + D["b_0"].to_numpy()[:, None] / sq)
    if model == "xgq1n":
        out.update(x_p=v("x_p_dev"), x_psi=v("x_psi_dev"))
    if model == "gri":
        out["cri"] = v("cri")
    return out


def features(P, model, ebv, cols):
    """draws x objects x k design, and M without mu (mu added by caller)."""
    X = []
    for c in cols:
        if c == "colr":
            X.append(P["colr"] - E_GR * ebv)
        elif c == "cri":
            X.append(P["cri"] - E_RI * ebv)
        else:
            X.append(P[c])
    return np.stack(X, -1) if X else np.zeros(P["m_peak"].shape + (0,)), P["m_peak"] - R_G * ebv


def nll(theta, Xm, Mm, Xd, Md, spv, beta=None, M0=None):
    k = Xm.shape[1]
    if beta is None:
        M0, beta, ls = theta[0], theta[1:1 + k], theta[-1]
    else:
        ls = theta[0]
    r = Mm - M0 - Xm @ beta
    e2 = np.var(Md - Xd @ beta, axis=0)
    V = np.exp(2 * ls) + e2 + spv ** 2
    return 0.5 * np.sum(r ** 2 / V + np.log(V))


def fit(Xd, Md, spv):
    Xm, Mm = Xd.mean(0), Md.mean(0)
    k = Xm.shape[1]
    A = np.column_stack([np.ones(len(Mm)), Xm])
    b0 = np.linalg.lstsq(A, Mm, rcond=None)[0]
    r = minimize(nll, np.r_[b0, np.log(0.15)], args=(Xm, Mm, Xd, Md, spv), method="Nelder-Mead",
                 options=dict(maxiter=20000, xatol=1e-6, fatol=1e-8))
    return r.x[0], r.x[1:1 + k], np.exp(r.x[-1])


def sig_frozen(Xd, Md, spv, M0, beta):
    r = minimize(lambda t: nll(t, Xd.mean(0), Md.mean(0), Xd, Md, spv, beta, M0), [np.log(0.15)], method="Nelder-Mead")
    return float(np.exp(r.x[0]))


def loo(Xd, Md, spv):
    """Leave-one-out residuals on one sample; sigma_int by ML on them with each object's error."""
    n = Md.shape[1]; res = np.zeros(n); e2 = np.zeros(n)
    for i in range(n):
        m = np.arange(n) != i
        M0, beta, _ = fit(Xd[:, m], Md[:, m], spv[m])
        res[i] = Md[:, i].mean() - M0 - Xd[:, i].mean(0) @ beta
        e2[i] = np.var(Md[:, i] - Xd[:, i] @ beta)
    r = minimize(lambda t: 0.5 * np.sum(res ** 2 / (np.exp(2 * t[0]) + e2 + spv ** 2)
                                         + np.log(np.exp(2 * t[0]) + e2 + spv ** 2)), [np.log(0.15)], method="Nelder-Mead")
    return float(np.exp(r.x[0])), float(np.sqrt(np.mean(res ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--valid", required=True)
    ap.add_argument("--vpec", type=float, default=300.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    A = analysis_sample()
    vnames = json.loads((Path(a.valid) / "names.json").read_text())
    tnames = json.loads((Path(a.train) / "names.json").read_text())
    dgri = json.loads((Path(a.valid) / "data-gri.json").read_text())
    any_i = np.asarray(dgri["i_index"]) > 0
    rich = np.array([i_rich(i_coverage(n, A.loc[n].t0, A.loc[n].redshift)) for n in vnames])
    subsets = {"all": np.ones(len(vnames), bool), "any i": any_i, "i-rich": rich}
    lines = [f"validation {len(vnames)} objects; {any_i.sum()} with any i, {rich.sum()} i-rich", ""]

    # 1. held-out predictive density
    lines.append("1. Held-out g/r epochs: log predictive density (higher is better)")
    per = {}
    for mdl in MODELS:
        f = Path(a.valid) / f"oos-{mdl}-holdout.npz"
        if not f.exists():
            lines.append(f"  {mdl}: missing {f}"); continue
        z = np.load(f)
        hl = z["hold_ll"].reshape(-1, z["hold_ll"].shape[-1])
        lpd = logsumexp(hl, 0) - np.log(hl.shape[0])
        d = json.loads((Path(a.valid) / f"data-{mdl}.json").read_text())
        sn = np.concatenate([np.full(b - s + 1, n) for n, (s, b) in enumerate(zip(d["start"], d["stop"]))])[z["hold"]]
        per[mdl] = np.bincount(sn, weights=lpd, minlength=len(vnames))
        nh = int(z["hold"].sum())
        divs = z["diag"][:, 1].sum()
        lines.append(f"  {LABEL[mdl]:30s} {nh} epochs; " + "; ".join(
            f"{k} {per[mdl][m].sum():9.1f}" for k, m in subsets.items()) + f"   (OOS divergences {int(divs)})")
    if "xgq1n" in per:
        for mdl in ("gri", "gr"):
            if mdl in per:
                dd = per[mdl] - per["xgq1n"]
                lines.append(f"  {LABEL[mdl]} minus extended g/r: " + "; ".join(
                    f"{k} {dd[m].sum():+.1f} +- {np.sqrt(m.sum()) * dd[m].std(ddof=1):.1f}" for k, m in subsets.items()))
    lines.append("")

    # 2. standardisation
    lines.append(f"2. Hubble residual scatter, sigma_int (mag), v_pec {a.vpec:.0f} km/s")
    lines.append("   train->valid: coefficients from the training sixty, frozen; LOO: within validation")
    sets = dict(xgq1n=[[], ["colr"], ["colr", "x_s_tot"], ["colr", "x_s_tot", "x_p", "x_psi"]],
                gri=[[], ["colr"], ["colr", "x_s_tot"], ["colr", "cri"], ["colr", "cri", "x_s_tot"]],
                gr=[[], ["colr"], ["colr", "x_s_tot"]])
    dtr = {m: json.loads((Path(a.train) / f"data-{m}.json").read_text()) for m in MODELS}
    zt = A.loc[tnames].redshift.to_numpy(); zv = A.loc[vnames].redshift.to_numpy()
    et = A.loc[tnames].mwebv.to_numpy(); ev = A.loc[vnames].mwebv.to_numpy()
    spt = 5 / np.log(10) * a.vpec / (C_KMS * zt); spv = 5 / np.log(10) * a.vpec / (C_KMS * zv)
    for mdl in MODELS:
        f = Path(a.valid) / f"oos-{mdl}-full.npz"
        if not f.exists():
            lines.append(f"  {mdl}: missing {f}"); continue
        z = np.load(f)
        PV = {k: z[k].reshape(-1, z[k].shape[-1]) for k in z.files if k in ("m_peak", "colr", "cri", "x_s_tot", "x_p", "x_psi")}
        PT = train_draws(a.train, mdl, dtr[mdl])
        for cols in sets[mdl]:
            Xt, Mt = features(PT, mdl, et, cols); Mt = Mt - mu(zt)
            Xv, Mv = features(PV, mdl, ev, cols); Mv = Mv - mu(zv)
            M0, beta, st = fit(Xt, Mt, spt)
            row = []
            for k, m in subsets.items():
                if "cri" in cols:
                    m = m & any_i      # r - i exists only where the object has i
                sv = sig_frozen(Xv[:, m], Mv[:, m], spv[m], M0, beta)
                sl, rl = loo(Xv[:, m], Mv[:, m], spv[m])
                row.append(f"{k} ({m.sum()}) {sv:.3f} / {sl:.3f}")
            lines.append(f"  {LABEL[mdl]:30s} [{', '.join(cols) or 'none':28s}] train {st:.3f}; " + "; ".join(row))
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt + "\n")


if __name__ == "__main__":
    main()
