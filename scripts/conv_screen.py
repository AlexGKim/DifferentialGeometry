"""Multi-start L-BFGS screen of rot_mean3 (2026-12-14, "a model that converges generally").

    python scripts/conv_screen.py --data D.json --start salt-start.json --place place.json \
        --seeds 1-8 [--set rough_lam=1 rough_ord=1] --out screen.jsonl

From each of iband_inits' dispersed starts (seed 1 = no jitter), L-BFGS to a
local mode in the unconstrained coordinates; one JSON line per start with lp,
the prior's share, and the global summaries that separated the states seen in
the delta = 0.05 NUTS runs (d_til, e_til, b_0, mu_delta).  A model whose starts
all reach the same mode is a candidate; distinct modes within a few nats are
the multimodality that stalls NUTS.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
from scipy.optimize import minimize
jax.config.update("jax_enable_x64", True)
R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "jax")); sys.path.insert(0, str(R / "scripts"))
import dgsn_jax_mean3 as M3
from iband_inits import start_point


def seeds(s):
    a, _, b = s.partition("-"); return range(int(a), int(b or a) + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--start", required=True)
    ap.add_argument("--place", required=True); ap.add_argument("--names", default=None)
    ap.add_argument("--seeds", default="1-4"); ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--iters", type=int, default=30000); ap.add_argument("--out", required=True)
    ap.add_argument("--save-x", default=None, help="directory for each mode's unconstrained vector (.npy)")
    a = ap.parse_args()
    d = json.loads(Path(a.data).read_text())
    for kv in a.set:
        k, v = kv.split("="); d[k] = float(v) if "." in v or "e" in v else int(v)
    salt = json.loads(Path(a.start).read_text())
    names = json.loads(Path(a.names or Path(a.data).parent / "names.json").read_text())
    P = json.loads(Path(a.place).read_text()); place = [P[n] for n in names]
    TD = M3.build(d); logp, constrain, dim, pol = M3.make_logp(TD); pol = jax.jit(pol)
    TD0 = M3.build({**d, "rough_lam": 0.0}); logp0 = M3.make_logp(TD0)[0]
    nvg = jax.jit(jax.value_and_grad(lambda t: -logp(t))); lp0 = jax.jit(logp0)
    for sd in seeds(a.seeds):
        p = start_point(d, salt, np.random.default_rng(sd), jitter=0.0 if sd == 1 else 1.0, place=place)
        x = np.asarray(M3.unconstrain(TD, p)); t0 = time.time()
        r = minimize(lambda t: tuple(np.asarray(v, float) for v in nvg(jnp.asarray(t))), x, jac=True,
                     method="L-BFGS-B", options=dict(maxiter=a.iters, maxfun=4 * a.iters, maxcor=30, ftol=1e-13, gtol=1e-7))
        c, _ = constrain(jnp.asarray(r.x)); f = lambda k: np.atleast_1d(np.asarray(c[k])).round(4).tolist()
        rec = dict(seed=sd, lp=-float(r.fun), lp_noprior=float(lp0(jnp.asarray(r.x))), nit=int(r.nit),
                   msg=str(r.message)[:40], gnorm=float(np.linalg.norm(r.jac)), sec=round(time.time() - t0),
                   d_til=f("d_til"), e_til=f("e_til") if d["n_band"] == 3 else [], b_0=f("b_0")[0],
                   mu_delta=f("mu_delta")[0], c_bar=f("c_bar")[0], set=a.set,
                   dt_range=[float(np.min(c["delta_t"])), float(np.max(c["delta_t"]))],
                   obj={k: f(k) for k in ("delta_t", "colr", "x_s_tot", "m_peak", "cri")},
                   obj_ll=np.asarray(pol(jnp.asarray(r.x))).round(3).tolist())
        with open(a.out, "a") as fh: fh.write(json.dumps(rec) + "\n")
        if a.save_x:
            Path(a.save_x).mkdir(parents=True, exist_ok=True); np.save(f"{a.save_x}/x-{sd}.npy", r.x)
        print(f"seed {sd}: lp {rec['lp']:.2f} (no prior {rec['lp_noprior']:.2f}) d0 {rec['d_til'][0]:.3f} "
              f"d1 {rec['d_til'][1]:.3f} mu_delta {rec['mu_delta']:.3f} nit {r.nit} {rec['sec']}s {rec['msg']}", flush=True)


if __name__ == "__main__":
    main()
