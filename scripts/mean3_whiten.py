"""rot_mean3's whitening of the shared parameters: w0 and L in data.json.

    python scripts/mean3_whiten.py --data runs/iband/n60/data-gri.json --init runs/iband/n60/gri/init-1.json \
        --out runs/iband/n60/data-gri.json [--Ke 8] [--iters 10000]

Why (2026-12-12).  Sampled raw, the turning coefficients of rot_mean3 have
combinations that bend the curve only within ~0.05 mag of arclength from g
max; at the 60 i-rich objects their marginal widths are up to 1500x their
conditional widths, and the first adapted diagonal metric dropped NUTS's
step size from 0.2 to 4e-4 in gr and gri.  rot_xgq's R fixes the same thing.

What.  L-BFGS to the mode in the identity coordinates (w0 = 0, L = I), the
dense -Hessian there (one jvp of the gradient per coordinate), the marginal
covariance of the shared block, Sigma = (H^-1)_ww, then w0 = the mode's
shared values and L = chol(Sigma).  Constant L: the posterior is unchanged.
Reported: the largest eigenvalue of H in marginal-sd units before and after,
which sets the step size a diagonal metric can take.  Refuses a Hessian that
is not positive definite (flat or negative directions: shorten Ke) unless
--abs-eig, which whitens with |H| (eigenvalues replaced by their absolute
values): any constant L leaves the posterior unchanged, it only sets the
coordinates, so this is safe wherever L-BFGS stopped short of a mode.
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jax"))
import dgsn_jax_mean3 as M3


def stiffness(H):
    C = np.linalg.inv(H); s = np.sqrt(np.diag(C))
    return float(np.linalg.eigvalsh(H * s[:, None] * s[None, :])[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--Ke", type=int, default=None)
    ap.add_argument("--iters", type=int, default=10000)
    ap.add_argument("--abs-eig", action="store_true", help="whiten with |H| when -H is not positive definite")
    a = ap.parse_args()
    d = json.loads(Path(a.data).read_text())
    for k in ("w0", "L", "n_w"): d.pop(k, None)
    d["Ke"] = a.Ke or d.get("Ke", d["Kpsi"]); d.setdefault("dt_cap", 10.0)
    TD = M3.build(d); nw = TD["n_w"]
    d["n_w"] = nw; d["w0"] = [0.0] * nw; d["L"] = np.eye(nw).tolist()
    logp, constrain, dim, _ = M3.make_logp(TD)
    x = M3.unconstrain(TD, json.loads(Path(a.init).read_text()))
    nvg = jax.jit(jax.value_and_grad(lambda t: -logp(t)))
    t = time.time()
    r = minimize(lambda t: tuple(np.asarray(v, float) for v in nvg(jnp.asarray(t))), x, jac=True,
                 method="L-BFGS-B", options=dict(maxiter=a.iters))
    print(f"L-BFGS {r.nit} it: lp {-r.fun:.2f} ({r.message}), {time.time() - t:.0f} s", flush=True)
    gl = jax.grad(logp)
    H = -np.asarray(jax.jit(lambda x: jax.lax.map(lambda e: jax.jvp(gl, (x,), (e,))[1], jnp.eye(dim)))(jnp.asarray(r.x)))
    H = 0.5 * (H + H.T)
    ev = np.linalg.eigvalsh(H)
    if ev[0] <= 0 and a.abs_eig:
        w, V = np.linalg.eigh(H); print(f"-Hessian has {int((w <= 0).sum())} eigenvalues <= 0 (smallest {w[0]:.3g}): whitening with |H|")
        H = (V * np.maximum(np.abs(w), 1e-10 * w[-1])) @ V.T
    elif ev[0] <= 0:
        sys.exit(f"-Hessian not positive definite (smallest eigenvalue {ev[0]:.3g}): shorten Ke")
    S = np.linalg.inv(H)[:nw, :nw]           # w is the first block of the layout
    Lc = np.linalg.cholesky(S)
    T = np.eye(dim); T[:nw, :nw] = Lc         # coordinates after: w_old = L w_new
    print(f"stiffness (max eig of -H in marginal-sd units): before {stiffness(H):.4g}, after {stiffness(T.T @ H @ T):.4g}")
    d["w0"] = np.asarray(r.x[:nw]).tolist(); d["L"] = Lc.tolist()
    Path(a.out).write_text(json.dumps(d))
    p, _ = constrain(jnp.asarray(r.x))
    mode = {k: np.asarray(v).tolist() for k, v in p.items()}
    Path(a.out).with_name(Path(a.out).stem + "-mode.json").write_text(json.dumps(mode))
    print(f"wrote {a.out} (Ke {d['Ke']}, n_w {nw}) and its -mode.json")


if __name__ == "__main__":
    main()
