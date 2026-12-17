"""Out-of-sample fits for the g/r/i comparison: each validation object at
frozen training globals, for rot_mean3 (g/r/i or g/r) or rot_xgq1n.

    python scripts/iband_oos.py --model gri --train runs/iband-n60 --valid runs/iband-valid --mode holdout
    python scripts/iband_oos.py --model xgq1n ... --mode full

Copies.  One training draw of the globals per copy: the last draw of each chain
and the draw halfway through it (--copies 2 per chain).  The anchor of
Eq. (qbar) is the training sample's, since x_s is read against it; for
rot_xgq1n so are a's normalisation and the training R.

Per object, at a copy's globals: m_peak (uniform on (5, 30)), g - r and, where
the object has i, r - i (flat), x_s (flat), delta_t = mu_delta + dev with dev ~
N(0, d_sd), the object's per-chip terms ~ N(0, 1), and for rot_xgq1n x_p
(uniform on (-20, 20)) and x_psi ~ N(0, s_psi) at the copy's s_psi: the
training model's per-object priors.  sigma_b, the mixture and the chip widths
are the training model's.  All objects of a copy are one NUTS chain on the
product density (independent blocks), Stan-style window adaptation, after an
L-BFGS start from the SALT2 placement.

--mode holdout withholds one in five of each object's g and r epochs inside
the [-15, +40] d window (every fifth by time, starting with the third) from the
fit and stores, per draw, the log likelihood of each withheld epoch: the
held-out predictive density of identical data under every model.  i epochs are
never withheld.  --mode full fits every epoch, for the standardisation.

Writes <valid>/oos-<model>-<mode>.npz.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
import blackjax
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "jax"))
import dgsn_jax as X  # noqa: E402
import dgsn_jax_mean3 as M  # noqa: E402

jax.config.update("jax_enable_x64", True)
LN10 = np.log(10.0)


def holdout_mask(d):
    """True for withheld epochs: every fifth g/r epoch by time inside the window, from the third."""
    dt, band, z = np.asarray(d["dt"]), np.asarray(d["band"]), np.asarray(d["z"])
    out = np.zeros(len(dt), bool)
    for n, (a, b) in enumerate(zip(np.asarray(d["start"]) - 1, np.asarray(d["stop"]))):
        idx = np.arange(a, b)
        ph = dt[idx] / (1 + z[n])
        sel = idx[(band[idx] <= 2) & (ph >= -15) & (ph <= 40)]
        sel = sel[np.argsort(dt[sel], kind="stable")]
        out[sel[2::5]] = True
    return out


def epoch_ll(TD, fhat, sigma_b, z_zp, z_off):
    """Per-epoch log likelihood (mixture, per-chip terms), no taper, as the training programs."""
    if TD.get("N_grp", 0) > 0:
        bi, gi, on = TD["fbidx"], TD["fgi"], TD["fgon"]
        fhat = jnp.where(on, (1 + TD["zp_sd"][bi] * z_zp[gi]) * fhat + TD["off_sd"][bi] * z_off[gi], fhat)
    f = TD["ff"]; sfr = 0.4 * LN10 * sigma_b[TD["fbidx"]]
    V = TD["fsig"] ** 2 + (sfr * f) ** 2
    r2 = (f - fhat) ** 2 / V
    e, k = TD["mix_eps"], TD["mix_k"]
    return jnp.logaddexp(jnp.log1p(-e) - 0.5 * r2, jnp.log(e) - jnp.log(k) - 0.5 * r2 / k ** 2) - 0.5 * jnp.log(V)


def xgq_mag(TD, m_peak, colr, x_s, x_p, x_psi, delta_t, alpha, a, b, c, d):
    """dgsn_jax.flat_loglike's forward map, stopped at the magnitudes (and taper)."""
    m, J = TD["m"], TD["J"]; xg, wg = TD["xg"], TD["wg"]
    pmin, pmax = TD["pmin"], TD["pmax"]

    def per_sn(xs, xp, xpsi):
        qc = b + xp * a
        C = X.prefix(jnp.exp(TD["Xv"] @ qc) * TD["jacw_v"], m, J)
        pc = d + xpsi * c
        psi = -jnp.pi / 2 + TD["Xu"] @ pc
        Cx = X.prefix(jnp.cos(psi) * TD["jacw_u"], m, J); Cy = X.prefix(jnp.sin(psi) * TD["jacw_u"], m, J)
        Tpc = TD["T"] @ pc
        return qc, xs - TD["anchor"] @ qc, C, Cx, Cy, Tpc, -jnp.pi / 2 - TD["P0"] @ Tpc
    qc, xsa, C, Cx, Cy, Tpc, off = jax.vmap(per_sn)(x_s, x_p, x_psi)
    i = TD["sn_id"]
    w = ((TD["fdt"] - delta_t[i]) / (1 + TD["z"][i]) - pmin) / (pmax - pmin)
    p_hat = pmin + (pmax - pmin) * X.clamp01(w, TD["eps"])
    lw = X.log_taper(w, TD["eps_t"])
    v = jnp.arcsinh(p_hat / TD["delta_p"]); q = X.panel(v, TD["ev"]); e0 = TD["ev"][q]
    hw = 0.5 * (v - e0); Vn = 0.5 * (v + e0)[:, None] + hw[:, None] * xg
    ser = jax.vmap(lambda x, cf: X.leg_series(x, cf, TD["vlo"], TD["vhi"]))(Vn, qc[i])
    part = (jnp.exp(ser) * jnp.cosh(Vn) * wg).sum(1) * TD["delta_p"] * hw
    s = jnp.exp(xsa[i]) * (C[i, q] + part)
    smin, smax = TD["smin"], TD["smax"]
    s_hat = smin + (smax - smin) * X.clamp01((s - smin) / (smax - smin), TD["eps_s"])
    u = jnp.arcsinh(s_hat / TD["delta"]); q = X.panel(u, TD["eu"]); e0 = TD["eu"][q]
    hw = 0.5 * (u - e0); Un = 0.5 * (u + e0)[:, None] + hw[:, None] * xg
    ps = off[i][:, None] + jax.vmap(lambda x, cf: X.leg_series(x, cf, TD["ulo"], TD["uhi"]))(Un, Tpc[i])
    jc = jnp.cosh(Un) * wg
    gx = Cx[i, q] + (jc * jnp.cos(ps)).sum(1) * hw * TD["delta"]
    gy = Cy[i, q] + (jc * jnp.sin(ps)).sum(1) * hw * TD["delta"]
    ca, sa = jnp.cos(alpha[i]), jnp.sin(alpha[i])
    g0 = ca * gx - sa * gy; g1 = sa * gx + ca * gy
    return jnp.where(TD["fisg"], g0 + m_peak[i], g1 + m_peak[i] - colr[i]), lw


def copies(run, per_chain):
    out = []
    for c in (1, 2, 3, 4):
        df = pd.read_csv(Path(run) / f"c{c}" / "draws.csv")
        n = len(df)
        for k in range(per_chain):
            out.append(df.iloc[n - 1 - k * (n // (2 * per_chain))])
    return out


def vec(row, nm):
    return row[[h for h in row.index if h.startswith(nm + ".")]].to_numpy(float)


def xgq_globals(TDt, dtrain, row):
    """a, b, c, d, c0, d0 of a rot_xgq1n draw, as dgsn_jax.make_logp builds them, on the training TD."""
    na, nb, nc = dtrain["Ka"] - 1, dtrain["Kq"] - 1, dtrain["Kc"]
    raw = np.asarray(dtrain["R"]) @ vec(row, "w_coef")
    z_a, b, z_c, d_til = raw[:na], raw[na:na + nb], raw[na + nb:na + nb + nc], raw[na + nb + nc:]
    at = np.zeros(dtrain["Kq"] - 1); at[:na] = z_a
    ct = np.zeros(dtrain["Kpsi"]); ct[:nc] = z_c
    a = at / np.sqrt(at @ TDt["Gvq"] @ at)
    ce = ct / np.sqrt(ct @ TDt["Gse"] @ ct)
    return dict(a=a, b=b, c=ce[1:], d=d_til[1:], c0=ce[0], d0=d_til[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["gri", "gr", "xgq1n"])
    ap.add_argument("--train", required=True); ap.add_argument("--valid", required=True)
    ap.add_argument("--mode", required=True, choices=["holdout", "full"])
    ap.add_argument("--copies", type=int, default=2, help="per training chain")
    ap.add_argument("--warmup", type=int, default=400); ap.add_argument("--draws", type=int, default=400)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    mdl = a.model
    dtrain = json.loads((Path(a.train) / f"data-{mdl}.json").read_text())
    dval = json.loads((Path(a.valid) / f"data-{mdl}.json").read_text())
    place = json.loads((Path(a.valid) / "place.json").read_text())
    names = json.loads((Path(a.valid) / "names.json").read_text())
    if mdl == "xgq1n":
        TDt = X.build(dtrain); TDv = X.build(dval)
    else:
        TDt = M.build(dtrain); TDv = M.build(dval)
    TDv["anchor"] = TDt["anchor"]
    TDj = {k: (jnp.asarray(v) if isinstance(v, np.ndarray) else v) for k, v in TDv.items()}
    hold = holdout_mask(dval) if a.mode == "holdout" else np.zeros(dval["N"], bool)
    fitw = jnp.asarray(~hold, float)
    Ns, Ng = dval["N_sn"], dval.get("N_grp", 0)
    Ni = dval.get("N_i", 0) if mdl != "xgq1n" else 0
    i_index = np.asarray(dval.get("i_index", np.zeros(Ns, int)))
    has_i = jnp.asarray(i_index > 0); ii = jnp.asarray(np.maximum(i_index - 1, 0))
    sq = np.sqrt(TDt["vhi"] - TDt["vlo"])
    blocks = [("um", Ns), ("colr", Ns), ("cri", Ni), ("xs", Ns), ("dev", Ns), ("z_zp", Ng), ("z_off", Ng)]
    if mdl == "xgq1n":
        blocks += [("uxp", Ns), ("xpsi", Ns)]
    offs = np.cumsum([0] + [n for _, n in blocks]); dim = int(offs[-1])

    def unpack(th):
        return {k: th[offs[j]:offs[j + 1]] for j, (k, _) in enumerate(blocks)}

    def local(th):
        P = unpack(th)
        mp = 5.0 + 25.0 * jax.nn.sigmoid(P["um"])
        lj = jnp.sum(jax.nn.log_sigmoid(P["um"]) + jax.nn.log_sigmoid(-P["um"]))
        cri = jnp.where(has_i, P["cri"][ii], 0.0) if Ni > 0 else jnp.zeros(Ns)
        out = dict(m_peak=mp, colr=P["colr"], cri=cri, x_s_tot=P["xs"], dev=P["dev"])
        if mdl == "xgq1n":
            out["x_p"] = -20.0 + 40.0 * jax.nn.sigmoid(P["uxp"])
            lj += jnp.sum(jax.nn.log_sigmoid(P["uxp"]) + jax.nn.log_sigmoid(-P["uxp"]))
            out["x_psi"] = P["xpsi"]
        return out, lj, P

    def make(G):
        def ll_epochs(th):
            p, lj, P = local(th)
            dtt = G["mu_delta"] + p["dev"]
            if mdl == "xgq1n":
                alpha = G["d0"] + p["x_psi"] * G["c0"]
                mag, lw = xgq_mag(TDj, p["m_peak"], p["colr"], p["x_s_tot"], p["x_p"], p["x_psi"], dtt, alpha,
                                  G["a"], G["b"], G["c"], G["d"])
            else:
                q = dict(b_til=G["b_til"], d_til=G["d_til"], e_til=G["e_til"], m_peak=p["m_peak"], colr=p["colr"],
                         cri=p["cri"], x_s_tot=p["x_s_tot"], delta_t=dtt)
                mag, lw, _, _ = M.forward(TDj, q)
            fhat = jnp.exp(-0.4 * LN10 * (mag - TDv["zp"]))
            return epoch_ll(TDj, fhat, G["sigma_b"], P["z_zp"], P["z_off"]), lw, p, lj, P

        def logp(th):
            ll, lw, p, lj, P = ll_epochs(th)
            lp = lj + jnp.sum(jnp.exp(lw) * ll * fitw)
            lp += -0.5 * jnp.sum((p["dev"] / dval["d_sd"]) ** 2)
            lp += -0.5 * jnp.sum(P["z_zp"] ** 2) - 0.5 * jnp.sum(P["z_off"] ** 2)
            if mdl == "xgq1n":
                lp += -0.5 * jnp.sum((p["x_psi"] / G["s_psi"]) ** 2)
            return lp
        return logp, ll_epochs

    rows = copies(Path(a.train) / mdl, a.copies)
    Gs = []
    for row in rows:
        G = dict(mu_delta=float(row["mu_delta"]), sigma_b=jnp.asarray(vec(row, "sigma_b")))
        if mdl == "xgq1n":
            G.update({k: jnp.asarray(v) for k, v in xgq_globals(TDt, dtrain, row).items()})
            G["s_psi"] = float(row["s_psi.1"]); xs0 = float(row["b_0"]) / sq
        else:
            G.update(b_til=jnp.asarray(vec(row, "b_til")), d_til=jnp.asarray(vec(row, "d_til")),
                     e_til=jnp.asarray(vec(row, "e_til")) if mdl == "gri" else jnp.zeros(0))
            xs0 = float(row["b_0"]) / sq
        Gs.append((G, xs0))

    pl = [place[n] for n in names]
    keep = ["m_peak", "colr", "cri", "x_s_tot", "delta_t"] + (["x_p", "x_psi"] if mdl == "xgq1n" else [])
    store = {k: [] for k in keep}; hold_ll = []; diag = []
    key = jax.random.PRNGKey(a.seed)
    for gi, (G, xs0) in enumerate(Gs):
        t0 = time.time()
        logp, ll_epochs = make(G)
        x0 = {"um": np.log((np.array([q["m_peak"] for q in pl]) - 5) / (30 - np.array([q["m_peak"] for q in pl]))),
              "colr": np.array([q["colr"] for q in pl]),
              "cri": np.array([pl[n]["cri"] for n in range(Ns) if i_index[n] > 0]) if Ni > 0 else np.zeros(0),
              "xs": np.full(Ns, xs0), "dev": np.clip([q["delta_t"] - G["mu_delta"] for q in pl], -5, 5),
              "z_zp": np.zeros(Ng), "z_off": np.zeros(Ng)}
        if mdl == "xgq1n":
            x0.update(uxp=np.zeros(Ns), xpsi=np.zeros(Ns))
        x0 = np.concatenate([x0[k] for k, _ in blocks])
        vg = jax.jit(jax.value_and_grad(lambda t: -logp(t)))
        r = minimize(lambda t: tuple(np.asarray(v, float) for v in vg(jnp.asarray(t))), x0, jac=True,
                     method="L-BFGS-B", options=dict(maxiter=5000))
        key, k1, k2 = jax.random.split(key, 3)
        warm = blackjax.window_adaptation(blackjax.nuts, logp, target_acceptance_rate=0.8, max_num_doublings=10)
        (st, par), _ = warm.run(k1, jnp.asarray(r.x), num_steps=a.warmup)
        kern = jax.jit(blackjax.nuts(logp, **{k_: v_ for k_, v_ in par.items() if k_ != "max_num_doublings"}, max_num_doublings=10).step)

        def one(carry, k):
            s, i2 = kern(k, carry)
            ll, _, p, _, _ = ll_epochs(s.position)
            p = dict(p); p["delta_t"] = G["mu_delta"] + p["dev"]
            return s, ({k_: p[k_] for k_ in keep}, ll[jnp.asarray(np.where(hold)[0])] if hold.any() else jnp.zeros(0),
                       i2.is_divergent, i2.num_integration_steps)
        _, (P, hl, dv, nl) = jax.lax.scan(one, st, jax.random.split(k2, a.draws))
        for k_ in keep:
            store[k_].append(np.asarray(P[k_]))
        hold_ll.append(np.asarray(hl))
        diag.append((float(-r.fun), int(np.sum(dv)), float(np.median(nl)), float(par["step_size"])))
        print(f"{mdl} {a.mode} copy {gi + 1}/{len(Gs)}: lp at L-BFGS {-r.fun:.1f}, div {int(np.sum(dv))}, "
              f"median leapfrog {np.median(nl):.0f}, eps {float(par['step_size']):.3g}, {time.time() - t0:.0f}s", flush=True)
    out = Path(a.valid) / f"oos-{mdl}-{a.mode}.npz"
    np.savez_compressed(out, names=np.array(names), hold=hold, hold_ll=np.stack(hold_ll), diag=np.array(diag),
                        **{k: np.stack(v) for k, v in store.items()})
    print("wrote", out)


if __name__ == "__main__":
    main()
