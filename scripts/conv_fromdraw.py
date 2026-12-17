"""L-BFGS from stored draws of rot_mean3 under modified priors (2026-12-14).

    python scripts/conv_fromdraw.py --data D.json --draws c1/draws.csv c3/draws.csv --set rough_lam=1 --out f.jsonl

Does a state that NUTS stayed in survive as a separate local mode once the
prior changes?  From the last draw of each chain: L-BFGS to the mode, then the
globals that separated the states, and lp with and without the prior.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import jax, jax.numpy as jnp
from scipy.optimize import minimize
jax.config.update("jax_enable_x64", True)
R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "jax"))
import dgsn_jax_mean3 as M3


def draw_params(row, TD):
    g = lambda k: np.array([row[c] for c in row.index if c.split('.')[0] == k and '.' in c])
    p = {k: g(k) for k in ('b_til', 'd_til', 'e_til', 'm_peak', 'c_dev', 'ci_dev', 'x_s', 'd_dev', 'sigma_b', 'z_zp', 'z_off', 'ci_bar')}
    for k in ('c_bar', 'b_0', 'mu_delta'): p[k] = float(row[k])
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--draws", nargs="+", required=True)
    ap.add_argument("--set", nargs="*", default=[]); ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--row", type=int, default=-1); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = json.loads(Path(a.data).read_text())
    for kv in a.set:
        k, v = kv.split("="); d[k] = float(v)
    TD = M3.build(d); logp, constrain, dim, _ = M3.make_logp(TD)
    logp0 = jax.jit(M3.make_logp(M3.build({**d, "rough_lam": 0.0}))[0])
    nvg = jax.jit(jax.value_and_grad(lambda t: -logp(t)))
    for fn in a.draws:
        row = pd.read_csv(fn).iloc[a.row]
        x = np.asarray(M3.unconstrain(TD, draw_params(row, TD))); t0 = time.time()
        r = minimize(lambda t: tuple(np.asarray(v, float) for v in nvg(jnp.asarray(t))), x, jac=True,
                     method="L-BFGS-B", options=dict(maxiter=a.iters, maxfun=4 * a.iters, maxcor=30, ftol=1e-14, gtol=1e-6))
        c, _ = constrain(jnp.asarray(r.x)); f = lambda k: np.atleast_1d(np.asarray(c[k])).round(3).tolist()
        rec = dict(draws=fn, set=a.set, lp=-float(r.fun), lp_noprior=float(logp0(jnp.asarray(r.x))), nit=int(r.nit),
                   gnorm=float(np.linalg.norm(r.jac)), sec=round(time.time() - t0), d_til=f("d_til"),
                   e_til=f("e_til") if d["n_band"] == 3 else [], b_0=f("b_0")[0], mu_delta=f("mu_delta")[0])
        with open(a.out, "a") as fh: fh.write(json.dumps(rec) + "\n")
        print(f"{fn} {a.set}: lp {rec['lp']:.2f} noprior {rec['lp_noprior']:.2f} d {rec['d_til'][:4]} "
              f"e {rec['e_til'][:3]} mu_delta {rec['mu_delta']} nit {r.nit} |g| {rec['gnorm']:.1e} {rec['sec']}s", flush=True)


if __name__ == "__main__":
    main()
