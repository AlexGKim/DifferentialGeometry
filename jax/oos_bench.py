"""Stan (rot_oos) against BlackJAX for the out-of-sample fit of one held-out
object: the density gate, then the same sampling task timed both ways.

    CMDSTAN=... python jax/oos_bench.py --train-run runs/xgq-R-k812-n60 \
        --oos-run runs/oos-xgq-R-k812-n60 --obj 35 --samples 200 --out bench/oos

Both samplers start from the production whitening (u_mu, u_L saved per
object) and from the same starting points, w ~ N(0, 0.1^2).

  stan        rot_oos, 4 chains over all G copies jointly (6G dimensions),
              diag_e, Stan's windowed warmup: the production configuration.
  bj_joint    BlackJAX NUTS on the same 6G-dimensional joint, 4 chains
              (vmapped), Stan-style window adaptation.
  bj_copy     BlackJAX NUTS with each copy its own 6-dimensional chain:
              4 G independent chains (vmapped), each adapting its own step
              size and diagonal metric.  The copies are independent given the
              data, so this is the same posterior.

Reported per method: wall and CPU seconds (warmup + sampling, compile apart),
gradients, divergences, and per copy and local the effective sample size over
the 4 chains (Stan's ess_bulk on the copy's 4 x S draws), summarised as the
median over copies of the minimum over the six locals, per second of wall.
Means of each local pooled over copies are compared across methods.
"""
import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import jax                                   # noqa: E402
import jax.numpy as jnp                      # noqa: E402
import blackjax                              # noqa: E402

import dgsn_jax as DJ                        # noqa: E402
import oos_jax as OJ                         # noqa: E402
from dgsn.eval import oos                    # noqa: E402
from dgsn.viz import run as R                # noqa: E402

LOCALS = ("m_peak", "colr", "x_s_tot", "x_p", "x_psi", "delta_t")


# ---------------- ESS (Stan's rank-normalised bulk ESS) ----------------
def _ess_basic(x):
    """x: (chains, draws).  Geyer initial-monotone-sequence ESS, as Stan."""
    m, n = x.shape
    xc = x - x.mean(1, keepdims=True)
    f = np.fft.rfft(xc, 2 * n, axis=1)
    acov = np.fft.irfft(f * np.conj(f), axis=1)[:, :n] / n
    cm = acov[:, 0] * n / (n - 1)
    w = cm.mean()
    B = n * x.mean(1).var(ddof=1) if m > 1 else 0.0
    var_plus = w * (n - 1) / n + B / n
    if var_plus <= 0:
        return float(m * n)
    rho = 1 - (w - acov.mean(0)) / var_plus
    rho[0] = 1.0
    t, s, prev = 0, 0.0, np.inf
    while t + 1 < n:
        p = rho[t] + rho[t + 1]
        if p < 0:
            break
        p = min(p, prev)
        s += p
        prev = p
        t += 2
    tau = -1 + 2 * s
    return float(m * n / max(tau, 1.0 / np.log10(m * n)))


def ess_bulk(x):
    from scipy.stats import norm, rankdata
    m, n = x.shape
    halves = np.concatenate([x[:, : n // 2], x[:, n - n // 2:]], 0)
    r = rankdata(halves, method="average").reshape(halves.shape)
    z = norm.ppf((r - 3 / 8) / (r.size + 1 / 4))
    return _ess_basic(z)


def summarise(name, draws, wall, cpu, grads, div, compile_s=0.0):
    """draws: dict local -> (chains, S, G)."""
    G = draws["m_peak"].shape[2]
    ess = np.array([[ess_bulk(draws[k][:, :, g]) for k in LOCALS] for g in range(G)])
    mins = ess.min(1)
    return dict(method=name, wall=wall, cpu=cpu, compile=compile_s, grads=int(grads),
                divergent=int(div), ess_min_median=float(np.median(mins)),
                ess_min_min=float(mins.min()), ess_min_per_s=float(np.median(mins) / wall),
                grads_per_s=grads / wall, ess_by_local=dict(zip(LOCALS, np.median(ess, 0).tolist())),
                means={k: float(draws[k].mean()) for k in LOCALS},
                sds={k: float(draws[k].std()) for k in LOCALS})


def cpu_now():
    a = resource.getrusage(resource.RUSAGE_SELF)
    b = resource.getrusage(resource.RUSAGE_CHILDREN)
    return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime


# ---------------- BlackJAX ----------------
def run_blackjax(logdensity, init_positions, warmup, samples, key):
    """Chains vmapped over the leading axis of init_positions.  Each chain
    adapts its own step size and diagonal metric (Stan's windows)."""
    def one(pos, k):
        k1, k2 = jax.random.split(k)
        wa = blackjax.window_adaptation(blackjax.nuts, logdensity, is_mass_matrix_diagonal=True,
                                        target_acceptance_rate=0.8)
        (state, params), _ = wa.run(k1, pos, num_steps=warmup)
        kern = blackjax.nuts(logdensity, **params).step

        def body(st, kk):
            st, info = kern(kk, st)
            return st, (st.position, info.num_integration_steps, info.is_divergent)
        _, (pos_s, nsteps, div) = jax.lax.scan(body, state, jax.random.split(k2, samples))
        return pos_s, nsteps, div, params["step_size"]
    keys = jax.random.split(key, init_positions.shape[0])
    return jax.jit(jax.vmap(one))(init_positions, keys)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-run", required=True)
    ap.add_argument("--oos-run", required=True)
    ap.add_argument("--obj", type=int, required=True, help="1-based object index in the oos run")
    ap.add_argument("--G", type=int, default=None, help="copies (default: the run's)")
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--methods", nargs="*", default=["stan", "bj_joint", "bj_copy"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="bench/oos")
    args = ap.parse_args()

    train = R.load(args.train_run)
    td = train.data
    od = json.loads((Path(args.oos_run) / "data.json").read_text())
    meta = json.loads((Path(args.oos_run) / "oos_meta.json").read_text())
    names = json.loads((Path(args.oos_run) / "names.json").read_text())
    i = args.obj - 1
    name = names[i]
    a, b = od["start"][i] - 1, od["stop"][i]
    ep = dict(dt=np.asarray(od["dt"][a:b]), f=np.asarray(od["f"][a:b]),
              sig_f=np.asarray(od["sig_f"][a:b]), band=np.asarray(od["band"][a:b]), z=od["z"][i])
    G = args.G or meta["G"]
    rows = oos.pick_rows(train.draws, meta["G"], meta["seed"])[:G]
    glob = oos.globals_block(td, train.draws, rows)
    z = np.load(sorted(Path(args.oos_run, "objects").glob(f"{args.obj:03d}_*.npz"))[0])
    u_mu, u_L = z["u_mu"], z["u_L"]
    garr = OJ.globals_arrays(glob, td)
    TD = DJ.build(td)
    print(f"{name}: {len(ep['dt'])} epochs, G = {G}", flush=True)

    rng = np.random.default_rng(args.seed)
    W0 = 0.1 * rng.standard_normal((4, G, 6))
    out = dict(obj=args.obj, name=name, n_epochs=len(ep["dt"]), G=G, warmup=args.warmup,
               samples=args.samples, threads=os.cpu_count(), results=[])

    # ---- gate: lp and gradient against CmdStan at random points ----
    sdata = oos.object_data(td, ep, glob, u_mu, u_L)
    joint = OJ.make_logp_joint(TD, ep, u_mu, u_L, garr)
    jl = jax.jit(jax.value_and_grad(joint))
    smod = oos.model(oos.PROGRAM)
    pts = [W0[0], W0[1], 0.5 * rng.standard_normal((G, 6))]
    lj, ls, gj, gs = [], [], [], []
    tmp = Path(args.out) / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    for W in pts:
        v, g = jl(jnp.asarray(W))
        lj.append(float(v)); gj.append(np.asarray(g))
        r = smod.log_prob(params={"w": W.tolist()}, data=sdata, jacobian=True, sig_figs=15)
        ls.append(float(r["lp__"].iloc[0]))
        gs.append(r.iloc[0, 1:].to_numpy(float))
    dl = np.array(lj) - np.array(ls)
    gate = dict(lp_offset=dl.tolist(), lp_offset_spread=float(dl.max() - dl.min()),
                grad_rel=float(max(np.abs(a.reshape(-1) - b).max() / np.abs(b).max()
                                   for a, b in zip(gj, gs))))
    out["gate"] = gate
    print("gate:", gate, flush=True)

    # gradient cost alone
    jg = jax.jit(jax.grad(joint)); jg(jnp.asarray(W0[0])).block_until_ready()
    t = time.perf_counter()
    for _ in range(50):
        jg(jnp.asarray(W0[0])).block_until_ready()
    out["jax_grad_ms_joint"] = (time.perf_counter() - t) / 50 * 1e3
    one = OJ.make_logp_copy(TD, ep, u_mu, u_L)
    gj0 = {k: jnp.asarray(v[0]) for k, v in garr.items()}
    jg1 = jax.jit(jax.grad(lambda w: one(w, gj0))); jg1(jnp.zeros(6)).block_until_ready()
    t = time.perf_counter()
    for _ in range(200):
        jg1(jnp.zeros(6)).block_until_ready()
    out["jax_grad_ms_copy"] = (time.perf_counter() - t) / 200 * 1e3
    print(f"grad: joint {out['jax_grad_ms_joint']:.2f} ms, one copy {out['jax_grad_ms_copy']:.3f} ms",
          flush=True)

    S = args.samples
    if "stan" in args.methods:
        c0, t0 = cpu_now(), time.perf_counter()
        fm = smod.sample(data=sdata, chains=4, parallel_chains=4,
                         inits=[{"w": W0[c].tolist()} for c in range(4)],
                         iter_warmup=args.warmup, iter_sampling=S, metric="diag_e",
                         seed=args.seed, show_progress=False, show_console=False,
                         output_dir=str(tmp), save_warmup=True)
        wall, cpu = time.perf_counter() - t0, cpu_now() - c0
        mv = fm.draws_pd(inc_warmup=True)
        grads = mv["n_leapfrog__"].sum()
        post = fm.draws_pd()
        dr = {k: fm.stan_variable(k).reshape(4, S, G) for k in LOCALS}
        res = summarise("stan", dr, wall, cpu, grads, post["divergent__"].sum())
        res["stepsize"] = post.groupby("chain__")["stepsize__"].first().tolist()
        res["mean_leapfrog_sampling"] = float(post["n_leapfrog__"].mean())
        out["results"].append(res)
        print(json.dumps({k: res[k] for k in ("method", "wall", "cpu", "grads", "ess_min_median",
                                              "ess_min_per_s", "divergent")}), flush=True)

    def bj(method, logd, init, reshape):
        key = jax.random.PRNGKey(args.seed)
        # compile with the same shapes, then time a fresh run
        t0 = time.perf_counter()
        fn = jax.jit(lambda p, k: run_blackjax(logd, p, args.warmup, S, k))
        comp = fn.lower(init, key).compile()
        compile_s = time.perf_counter() - t0
        c0, t0 = cpu_now(), time.perf_counter()
        pos, nsteps, div, eps = comp(init, key)
        pos.block_until_ready()
        wall, cpu = time.perf_counter() - t0, cpu_now() - c0
        Wd = reshape(np.asarray(pos))                         # (4, S, G, 6)
        cons = OJ.constrained(Wd, np.asarray(u_mu), np.asarray(u_L), garr)
        # gradients: sampling steps counted; warmup not returned, estimate it
        # from the sampling rate (reported as such)
        ns = np.asarray(nsteps).sum()
        res = summarise(method, cons, wall, cpu, ns * (1 + args.warmup / S), np.asarray(div).sum(),
                        compile_s)
        res["grads_note"] = "warmup gradients estimated at the sampling rate"
        res["mean_leapfrog_sampling"] = float(np.asarray(nsteps).mean())
        res["stepsize_median"] = float(np.median(np.asarray(eps)))
        out["results"].append(res)
        print(json.dumps({k: res[k] for k in ("method", "wall", "cpu", "compile", "ess_min_median",
                                              "ess_min_per_s", "divergent")}), flush=True)

    if "bj_joint" in args.methods:
        bj("bj_joint", joint, jnp.asarray(W0), lambda p: p)
    if "bj_copy" in args.methods:
        gj = {k: jnp.asarray(np.tile(v, (4,) + (1,) * (v.ndim - 1))) for k, v in garr.items()}
        # chain c * G + g carries copy g's globals
        def run_copy():
            key = jax.random.PRNGKey(args.seed)

            def chain(pos, gg, k):
                ld = lambda w: one(w, gg)
                k1, k2 = jax.random.split(k)
                wa = blackjax.window_adaptation(blackjax.nuts, ld, is_mass_matrix_diagonal=True,
                                                target_acceptance_rate=0.8)
                (state, params), _ = wa.run(k1, pos, num_steps=args.warmup)
                kern = blackjax.nuts(ld, **params).step

                def body(st, kk):
                    st, info = kern(kk, st)
                    return st, (st.position, info.num_integration_steps, info.is_divergent)
                _, (ps, nst, dv) = jax.lax.scan(body, state, jax.random.split(k2, S))
                return ps, nst, dv, params["step_size"]
            return jax.jit(jax.vmap(chain)), key
        fn, key = run_copy()
        init = jnp.asarray(W0.reshape(4 * G, 6))
        keys = jax.random.split(key, 4 * G)
        t0 = time.perf_counter()
        comp = fn.lower(init, gj, keys).compile()
        compile_s = time.perf_counter() - t0
        c0, t0 = cpu_now(), time.perf_counter()
        pos, nsteps, div, eps = comp(init, gj, keys)
        pos.block_until_ready()
        wall, cpu = time.perf_counter() - t0, cpu_now() - c0
        Wd = np.asarray(pos).reshape(4, G, S, 6).transpose(0, 2, 1, 3)
        cons = OJ.constrained(Wd, np.asarray(u_mu), np.asarray(u_L), garr)
        ns = np.asarray(nsteps).sum()
        res = summarise("bj_copy", cons, wall, cpu, ns * (1 + args.warmup / S),
                        np.asarray(div).sum(), compile_s)
        res["grads_note"] = ("6-dim gradients, warmup estimated at the sampling rate; under vmap "
                             "every chain waits for the longest trajectory in the batch")
        res["mean_leapfrog_sampling"] = float(np.asarray(nsteps).mean())
        res["max_leapfrog_sampling_per_iter"] = float(np.asarray(nsteps).reshape(4 * G, S).max(0).mean())
        res["stepsize_median"] = float(np.median(np.asarray(eps)))
        out["results"].append(res)
        print(json.dumps({k: res[k] for k in ("method", "wall", "cpu", "compile", "ess_min_median",
                                              "ess_min_per_s", "divergent")}), flush=True)

    Path(args.out).mkdir(parents=True, exist_ok=True)
    p = Path(args.out) / f"bench_{args.obj:03d}_{name}.json"
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p)


if __name__ == "__main__":
    main()
