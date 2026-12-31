"""Out-of-sample fits: a held-out object's local parameters, with the global
functions held at stored draws of a training run.

For each held-out object and each of G training draws g, ``stan/rot_oos.stan``
samples the object's six locals from p(theta | object, globals_g) under
rot_xgq's own likelihood and per-object prior.  Pooled over g this is the cut
posterior: the training uncertainty of the globals is carried into each
object's error bars, and the object's data never act back on the globals.

Per object, three steps, all in Stan:

1. starts: L-BFGS from the population centre and from the posterior-mean locals
   of training objects, each with Delta t = 0 (the catalogue t0, as the
   training starts are placed), at one training draw.  Optima that left
   |d| <= ``D_KEEP`` d_sd are recorded and not used (see ``escaped``);
2. whitening: Stan's Laplace approximation at the best kept optimum, whose
   mean and covariance of u make the main run's copies near-isotropic;
3. main: four chains, all G copies at once in whitened coordinates, diagonal
   metric adapted on top; chains are shared out among the distinct optima
   within ``MODE_NATS`` of the best, so a second solution shows as a split
   between chains rather than going unseen.

More than one solution is flagged, not resolved: chains do not cross between
them, so the pooled draws weight each solution by the chains started there.

What Python does here is bookkeeping: choosing draws, packing data, the mean
and covariance of Laplace draws, and the logit of a box to place a start.  No
basis, quadrature or clamp is evaluated outside Stan.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from dgsn.stan.run import model

PROGRAM = "rot_oos"

# rot_oos.stan's boxes, in its order (m_peak, colr, x_s, x_p, x_psi); d is free.
LB = np.array([5.0, -5.0, -20.0, -20.0, -20.0])
UB = np.array([30.0, 5.0, 20.0, 20.0, 20.0])

# Constants copied from the training data dict, so the held-out objects are fitted
# on the training run's grids and windows, not on today's defaults.
GRID_KEYS = ("Kpsi", "Kq", "m", "J", "xg", "wg", "delta", "delta_p", "pmin", "pmax",
             "smin", "smax", "gsmin", "gsmax", "eps", "eps_t", "eps_s", "zp",
             "qbar_on", "qbar_npan", "d_sd", "Ka", "Kc")

# rot_xgq's per-object and per-epoch columns; every other non-sampler column of a
# training draw is global and is copied into the out-of-sample draws unchanged.
PER_OBJECT = {"m_peak", "c_dev", "x_s", "x_p_dev", "x_psi_dev", "d_dev", "delta_t", "x_p",
              "x_psi", "x_s_tot", "colr", "alpha", "x_p_rel", "x_psi_rel", "lp_sn", "ll_sn",
              "chi2_sn", "s_pmin", "s_pmax"}
PER_OBJECT |= {"z_zp", "z_off"}      # a training object's per-chip terms
PER_EPOCH = {"resid_z", "s_epoch"}

# rot_xgq's likelihood and prior keys of 2026-12-04/05, with the values that
# reproduce the runs before them (dgsn.stan.rot_defaults).
MODEL_KEYS = {"mix_eps": 0.0, "mix_k": 10.0, "xpsi_box": 20.0,
              "zp_sd": [0.0, 0.0], "off_sd": [0.0, 0.0]}
SAMPLER = {"lp__", "accept_stat__", "stepsize__", "treedepth__", "n_leapfrog__",
           "divergent__", "energy__", "chain", "draw"}
# rot_oos's per-copy outputs, written under rot_xgq's names.
OUT_SCALARS = ("m_peak", "colr", "x_s_tot", "x_p", "x_psi", "delta_t", "alpha", "x_p_rel",
               "x_psi_rel", "lp_sn", "ll_sn", "chi2_sn", "s_pmin", "s_pmax")
OUT_EPOCH = ("resid_z", "s_epoch")

D_KEEP = 3.0          # optima with |d| above D_KEEP * d_sd have left the catalogue t0
MODE_NATS = 5.0       # distinct optima this close to the best are treated as solutions
LAPLACE_DRAWS = 400


def _stem(col: str) -> str:
    return col.split(".")[0]


def global_columns(draws: pd.DataFrame) -> list[str]:
    return [c for c in draws.columns
            if _stem(c) not in PER_OBJECT | PER_EPOCH and c not in SAMPLER]


def pick_rows(draws: pd.DataFrame, G: int, seed: int = 0) -> np.ndarray:
    """G training draws, spread evenly over chains and over each chain."""
    rng = np.random.default_rng(seed)
    chains = sorted(draws.chain.unique())
    out = []
    for k, c in enumerate(chains):
        idx = np.flatnonzero(draws.chain.to_numpy() == c)
        n = G // len(chains) + (k < G % len(chains))
        out.append(np.sort(rng.choice(idx, n, replace=False)))
    return np.concatenate(out)


def _vec(draws: pd.DataFrame, stem: str, n: int, rows) -> np.ndarray:
    return draws[[f"{stem}.{k}" for k in range(1, n + 1)]].to_numpy()[rows]


def globals_block(train_data: dict, draws: pd.DataFrame, rows) -> dict:
    """rot_oos's global inputs at the chosen training draws."""
    Kq, Kpsi = int(train_data["Kq"]), int(train_data["Kpsi"])
    s = lambda k: draws[k].to_numpy()[rows]
    return dict(G=len(rows),
                a_g=_vec(draws, "a", Kq - 1, rows), b_g=_vec(draws, "b", Kq - 1, rows),
                c_g=_vec(draws, "c", Kpsi - 1, rows), d_g=_vec(draws, "d", Kpsi - 1, rows),
                c0_g=s("c_0"), d0_g=s("d_0"), b0_g=s("b_0"), mu_delta_g=s("mu_delta"),
                sigma_b_g=_vec(draws, "sigma_b", 2, rows),
                flip_q_g=s("flip_q").astype(int), flip_psi_g=s("flip_psi").astype(int),
                **xpsi_prior(draws, rows))


XPSI_SCALE = ("s_psi.1", "s_psi", "s_xpsi", "sigma_xpsi", "sigma_x_psi", "tau_xpsi")


def xpsi_prior(draws: pd.DataFrame, rows) -> dict:
    """The training run's x_psi ~ N(0, s^2) scale per copy, when it has one."""
    col = [k for k in XPSI_SCALE if k in draws.columns]
    if not col:
        return dict(xpsi_normal=0, s_xpsi_g=np.ones(len(rows)))
    return dict(xpsi_normal=1, s_xpsi_g=draws[col[0]].to_numpy()[rows])


def anchor_block(train_data: dict) -> dict:
    """The training epochs that define the traversal anchor."""
    t = train_data
    if "anc_dt" in t:                       # a training run that was itself out of sample
        return {k: t[k] for k in ("anc_N_sn", "anc_N", "anc_dt", "anc_z", "anc_start",
                                  "anc_stop")}
    return dict(anc_N_sn=t["N_sn"], anc_N=t["N"], anc_dt=t["dt"], anc_z=t["z"],
                anc_start=t["start"], anc_stop=t["stop"])


def object_groups(ep: dict, train_data: dict) -> tuple[np.ndarray, int]:
    """This object's per-chip groups (dgsn.stan.chip_groups), or none when the
    training run had no per-chip terms or the epochs carry no group labels."""
    if not any(train_data.get("zp_sd", [0, 0])) and not any(train_data.get("off_sd", [0, 0])):
        return np.zeros(len(ep["dt"]), int), 0
    if "group" not in ep:
        raise ValueError("the training run has per-chip terms but the epochs carry no group")
    from dgsn.stan.chip_groups import chip_groups
    return chip_groups([ep["group"]], [ep["band"]])


def object_data(train_data: dict, ep: dict, glob: dict, u_mu=None, u_L=None) -> dict:
    d = {k: train_data[k] for k in GRID_KEYS if k in train_data}
    d.update({k: train_data.get(k, v) for k, v in MODEL_KEYS.items()})
    grp, ng = object_groups(ep, train_data)
    d.update(N_grp=int(ng), grp=grp.astype(int))
    D = 6 + 2 * ng
    d.update(anchor_block(train_data))
    d.update(N=len(ep["dt"]), dt=ep["dt"], f=ep["f"], sig_f=ep["sig_f"],
             band=np.asarray(ep["band"], int), z_obj=float(ep["z"]))
    d.update(glob)
    d.update(u_mu=np.zeros(D) if u_mu is None else u_mu,
             u_L=np.eye(D) if u_L is None else u_L)
    return d


def _logit_box(th: np.ndarray, xpsi_box: float = 20.0) -> np.ndarray:
    lb, ub = LB.copy(), UB.copy()
    lb[4], ub[4] = -xpsi_box, xpsi_box
    q = np.clip((th - lb) / (ub - lb), 1e-6, 1 - 1e-6)
    return np.log(q / (1 - q))


def start_points(train_draws: pd.DataFrame, n_sn: int, m_bright: float, b0: float,
                 sq_v: float, n: int, seed: int = 0, xpsi_box: float = 20.0,
                 n_grp: int = 0) -> np.ndarray:
    """u-coordinates of candidate starts: the population centre (the centred
    gauge's average object) and the posterior-mean locals of training objects,
    all at Delta t = 0 and m_peak = the brightest good g epoch."""
    rng = np.random.default_rng(seed)
    mean = lambda stem: np.array([train_draws[f"{stem}.{i}"].mean() for i in range(1, n_sn + 1)])
    tr = np.column_stack([mean("colr"), mean("x_s_tot") - b0 / sq_v, mean("x_p"), mean("x_psi")])
    pick = rng.choice(n_sn, min(n - 1, n_sn), replace=False)
    loc = np.vstack([np.zeros(4), tr[pick]])
    mp = m_bright if np.isfinite(m_bright) else float(train_draws["m_peak.1"].mean())
    th = np.column_stack([np.full(len(loc), mp), loc])
    return np.column_stack([_logit_box(th, xpsi_box), np.zeros((len(loc), 1 + 2 * n_grp))])


@dataclass
class ObjectFit:
    name: str
    optima: pd.DataFrame                      # every L-BFGS optimum
    main_rhat: float
    u_mu: np.ndarray
    u_L: np.ndarray
    out: dict = field(default_factory=dict)   # stem -> (chains, iters, G[, N])
    sampler: dict = field(default_factory=dict)
    flags: list = field(default_factory=list)


def _od(tmp):
    """A fresh output directory per CmdStan call: CmdStan names its CSV by the
    second it started, so two calls in one second in one directory overwrite
    each other, and a Laplace step then reads another start's optimum."""
    return None if tmp is None else tempfile.mkdtemp(dir=Path(tmp).mkdir(parents=True,
                                                                         exist_ok=True) or tmp)


def _optimize(data: dict, u0: np.ndarray, tmp=None) -> dict | None:
    try:
        f = model(PROGRAM).optimize(data=data, inits={"w": [u0.tolist()]}, algorithm="lbfgs",
                                    jacobian=True, iter=3000, sig_figs=12, show_console=False,
                                    output_dir=_od(tmp))
    except RuntimeError:
        return None
    v = f.optimized_params_dict
    r = {k: float(v[f"{k}[1]"]) for k in ("m_peak", "colr", "x_s_tot", "x_p", "x_psi",
                                          "delta_t")}
    r["lp"] = float(v["lp__"])
    r["d"] = float(v["u[1,6]"])
    r["frac_tapered"] = float(v["frac_tapered"])
    D = 6 + 2 * int(data["N_grp"])
    r["u"] = np.array([float(v[f"u[1,{k}]"]) for k in range(1, D + 1)])
    r["fit"] = f
    return r


def _rhat(s: np.ndarray) -> float:
    """R-hat of (chains, draws), unsplit."""
    n = s.shape[1]
    W = s.var(axis=1, ddof=1).mean()
    B = n * s.mean(axis=1).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * W + B / n) / W)) if W > 0 else np.nan


def fit_object(name: str, ep: dict, train_data: dict, train_draws: pd.DataFrame,
               rows: np.ndarray, n_starts: int = 12, warmup: int = 200, samples: int = 8,
               chains: int = 4, seed: int = 0, tmp: Path | None = None,
               timeout: float | None = None) -> ObjectFit:
    n_sn = int(train_data["N_sn"])
    d_sd = float(train_data["d_sd"])
    vspan = float(np.arcsinh(train_data["pmax"] / train_data["delta_p"])
                  - np.arcsinh(train_data["pmin"] / train_data["delta_p"]))
    sq_v = np.sqrt(vspan)
    flags = []

    # 1. starts, at the first chosen draw
    g1 = globals_block(train_data, train_draws, rows[:1])
    d1 = object_data(train_data, ep, g1)
    D = 6 + 2 * int(d1["N_grp"])
    starts = start_points(train_draws, n_sn, ep.get("m_bright", np.nan), float(g1["b0_g"][0]),
                          sq_v, n_starts, seed, float(d1["xpsi_box"]), int(d1["N_grp"]))
    opt = [r for r in (_optimize(d1, u0, tmp) for u0 in starts) if r is not None]
    if not opt:
        raise RuntimeError(f"{name}: no optimum from {len(starts)} starts")
    optima = pd.DataFrame([{k: v for k, v in r.items() if k not in ("u", "fit")} for r in opt])
    optima["kept"] = np.abs(optima.d) <= D_KEEP * d_sd
    kept = [r for r, k in zip(opt, optima.kept) if k]
    if not kept:
        raise RuntimeError(f"{name}: every optimum left the catalogue t0 (|d| > {D_KEEP} d_sd)")
    best = max(r["lp"] for r in kept)
    if optima.lp.max() > best + 1:
        flags.append(f"escaped optimum {optima.lp.max() - best:+.1f} nats above the kept one "
                     f"(delta_t {optima.delta_t[optima.lp.idxmax()]:+.1f} d), not sampled")
    kept.sort(key=lambda r: -r["lp"])
    # distinct solutions near the best: a candidate for more than one mode
    sols = []
    for r in kept:
        if r["lp"] < best - MODE_NATS:
            break
        if all(np.max(np.abs(r["u"] - s["u"])) > 0.3 for s in sols):
            sols.append(r)
    if len(sols) > 1:
        flags.append(f"{len(sols)} distinct optima within {MODE_NATS:.0f} nats: "
                     + ", ".join(f"x_psi {s['x_psi']:+.2f} (lp {s['lp'] - best:+.1f})"
                                 for s in sols))

    # 2. whitening from the Laplace approximation at the best solution
    lap = model(PROGRAM).laplace_sample(data=d1, mode=sols[0]["fit"], draws=LAPLACE_DRAWS,
                                        jacobian=True, seed=seed, output_dir=_od(tmp))
    ul = np.asarray(lap.stan_variable("u")).reshape(-1, D)
    u_mu = ul.mean(axis=0)
    u_L = np.linalg.cholesky(np.cov(ul.T) + 1e-8 * np.eye(D))
    Linv = np.linalg.inv(u_L)

    # 3. main: all G copies, whitened; chain c starts every copy at solution c mod n
    gm = globals_block(train_data, train_draws, rows)
    dm = object_data(train_data, ep, gm, u_mu, u_L)
    rng = np.random.default_rng(seed + 1)
    inits = []
    for c in range(chains):
        w0 = Linv @ (sols[c % len(sols)]["u"] - u_mu)
        inits.append({"w": (w0[None, :] + 0.1 * rng.standard_normal((gm["G"], D))).tolist()})
    fm = model(PROGRAM).sample(data=dm, chains=chains, parallel_chains=chains, inits=inits,
                               iter_warmup=warmup, iter_sampling=samples, metric="diag_e",
                               seed=seed + 2, sig_figs=12, show_progress=False, show_console=False,
                               output_dir=_od(tmp), timeout=timeout)
    G = gm["G"]
    out = {}
    for k in OUT_SCALARS:
        out[k] = fm.stan_variable(k).reshape(chains, samples, G)
    for k in OUT_EPOCH:
        x = fm.stan_variable(k)
        out[k] = x.reshape(chains, samples, G, x.shape[-1])
    if dm["N_grp"]:
        for k in ("z_zp", "z_off"):
            out[k] = fm.stan_variable(k).reshape(chains, samples, G, dm["N_grp"])
    mv = fm.method_variables()
    sampler = {k: np.asarray(mv[k]).reshape(chains, samples)
               for k in ("lp__", "stepsize__", "treedepth__", "n_leapfrog__", "divergent__")}
    # Every chain holds the same G copies, so the chains' pooled draws (copies x
    # iterations) share one distribution, and R-hat across chains on them sees a
    # chain held in another solution.  Not split: the pooled axis is not time.
    main_rhat = max(_rhat(out[k].reshape(chains, -1))
                    for k in ("m_peak", "colr", "x_s_tot", "x_p", "x_psi", "delta_t"))
    if main_rhat > 1.05:
        flags.append(f"R-hat across chains {main_rhat:.2f}")
    ndiv = int(sampler["divergent__"].sum())
    if ndiv:
        flags.append(f"{ndiv} divergent transitions in the main run")
    far = np.abs(out["delta_t"] - gm["mu_delta_g"][None, None, :]) > D_KEEP * d_sd
    if far.any():
        flags.append(f"{far.mean():.1%} of main draws at |d| > {D_KEEP} d_sd")
    return ObjectFit(name, optima, main_rhat, u_mu, u_L, out, sampler, flags)


def save_object(fit: ObjectFit, path: Path) -> None:
    np.savez_compressed(path, **{f"out_{k}": v for k, v in fit.out.items()},
                        **{f"smp_{k}": v for k, v in fit.sampler.items()},
                        u_mu=fit.u_mu, u_L=fit.u_L)
    meta = dict(name=fit.name, main_rhat=fit.main_rhat,
                flags=fit.flags, optima=fit.optima.to_dict(orient="list"))
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=float))


def load_object(path: Path) -> tuple[dict, dict, dict]:
    z = np.load(path)
    out = {k[4:]: z[k] for k in z.files if k.startswith("out_")}
    smp = {k[4:]: z[k] for k in z.files if k.startswith("smp_")}
    meta = json.loads(path.with_suffix(".json").read_text())
    return out, smp, meta


def assemble(objects: list[tuple[str, dict]], train_draws: pd.DataFrame, rows: np.ndarray,
             epoch_offsets: list[int]) -> pd.DataFrame:
    """One row per (chain, iteration, copy), CmdStan's names, globals copied from the
    copy's training draw, so ``dgsn.viz.run.load`` reads it as any run."""
    out0 = objects[0][1]
    C, S, G = out0["m_peak"].shape
    chain = np.repeat(np.arange(1, C + 1), S * G)
    copy = np.tile(np.arange(G), C * S)
    cols = {"chain": chain, "draw": np.tile(np.arange(S * G), C),
            "train_chain": train_draws.chain.to_numpy()[rows][copy],
            "train_draw": train_draws.draw.to_numpy()[rows][copy]}
    glob = train_draws.iloc[rows][global_columns(train_draws)].reset_index(drop=True)
    for c in glob.columns:
        cols[c] = glob[c].to_numpy()[copy]
    lp = np.zeros(C * S * G)
    for i, (name, out) in enumerate(objects, start=1):
        for k in OUT_SCALARS:
            cols[f"{k}.{i}"] = out[k].reshape(-1)
        lp += out["ll_sn"].reshape(-1)
        for k in OUT_EPOCH:
            x = out[k].reshape(C * S * G, -1)
            for j in range(x.shape[1]):
                cols[f"{k}.{epoch_offsets[i - 1] + j + 1}"] = x[:, j]
    # lp__: the summed out-of-sample log likelihood; the training lp__ is a
    # global and kept as train_lp__.
    cols["train_lp__"] = train_draws["lp__"].to_numpy()[rows][copy]
    cols["lp__"] = lp
    return pd.DataFrame(cols)
