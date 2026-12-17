"""Parallel tempering around NUTS: one chain, R replicas at inverse temperatures
beta_1 = 1 > beta_2 > ... > beta_R, each sampling beta_r * logp with its own step
size and diagonal metric; adjacent pairs swap states (Metropolis, deterministic
even/odd alternation) after every NUTS step.  Only the beta = 1 replica is written
to draws.csv, in warm_nuts.py's format; swaps.csv has the swap acceptance per pair.

    python jax/pt_nuts.py --model mean3 --data D.json --init I.json --betas 1,0.85,0.7 \
        --warmup 500 --draws 1000 --seed 1 --out RUN/c1

Why (2026-12-14).  rot_mean3 in g/r on the 60 i-rich SNe has two optima of the
shared curve 17 nats apart (odd Legendre coefficients of psi with a common stretch
and phase shift); NUTS chains stay in whichever they reach.  Tempered replicas
cross between them and pass states down to beta = 1, so every chain can visit
both and the cold chain stays a sample of the unchanged posterior.

Warmup per replica as warm_nuts.py (Stan windows 75 | 25, 50, ... | 50, dual
averaging toward --delta, metric = regularised window variance), with swaps on.
The replicas run vmapped in one process (a step costs the longest replica's tree).
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, jax, jax.numpy as jnp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blackjax

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--init', required=True)
ap.add_argument('--init-hot', default=None, help='optional start for replicas 2..R (default: --init)')
ap.add_argument('--betas', required=True, help='comma list, first must be 1')
ap.add_argument('--warmup', type=int, default=500); ap.add_argument('--draws', type=int, default=1000)
ap.add_argument('--max-depth', type=int, default=10); ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--delta', type=float, default=0.8); ap.add_argument('--stepsize', type=float, default=1e-2)
ap.add_argument('--map-iters', type=int, default=0); ap.add_argument('--model', default='mean3', choices=['mean3'])
ap.add_argument('--out', required=True)
A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
import dgsn_jax_mean3 as M3
TD = M3.build(json.load(open(A.data))); logp, constrain, dim, _ = M3.make_logp(TD)
B = np.array([float(b) for b in A.betas.split(',')]); R = len(B)
assert B[0] == 1.0 and np.all(np.diff(B) < 0), 'betas must start at 1 and decrease'
Bj = jnp.asarray(B)

x = np.asarray(M3.unconstrain(TD, json.load(open(A.init))), float)
if A.map_iters:
    from scipy.optimize import minimize
    nvg = jax.jit(jax.value_and_grad(lambda t: -logp(t)))
    r = minimize(lambda t: tuple(np.asarray(v, float) for v in nvg(jnp.asarray(t))), x, jac=True,
                 method='L-BFGS-B', options=dict(maxiter=A.map_iters))
    print(f'L-BFGS {r.nit} it: lp -> {-r.fun:.1f} ({r.message})', flush=True); x = r.x
xh = np.asarray(M3.unconstrain(TD, json.load(open(A.init_hot))), float) if A.init_hot else x
X0 = jnp.asarray(np.stack([x] + [xh] * (R - 1)))

gl = jax.grad(logp)
h = -np.asarray(jax.jit(lambda x: jax.lax.map(lambda e: jax.jvp(gl, (x,), (e,))[1] @ e, jnp.eye(dim)))(jnp.asarray(x)))
im1 = np.where(h > 0, 1 / np.maximum(h, 1e-12), 1.0).clip(1e-10, 10.0)
IMM = jnp.asarray(np.stack([im1 / b for b in B]))          # hotter: wider

def kern(b, e, m): return blackjax.nuts(lambda q: b * logp(q), e, m, max_num_doublings=A.max_depth)
init_v = jax.jit(jax.vmap(lambda q, b: blackjax.nuts.init(q, lambda z: b * logp(z))))
step_v = jax.jit(jax.vmap(lambda k, st, e, m, b: kern(b, e, m).step(k, st)))
st = init_v(X0, Bj)
key = jax.random.PRNGKey(A.seed); rng = np.random.default_rng(A.seed)
swp = np.zeros((R - 1, 2))                                  # accepted, proposed

def swap(st, parity):
    """Swap adjacent replicas (r, r+1) for r of the given parity; returns the new state."""
    L = np.asarray(st.logdensity) / B                     # untempered logp of each replica
    perm = np.arange(R)
    for r in range(parity, R - 1, 2):
        a = (B[r] - B[r + 1]) * (L[perm[r + 1]] - L[perm[r]])
        swp[r, 1] += 1
        if np.isfinite(a) and np.log(rng.uniform()) < a:
            perm[r], perm[r + 1] = perm[r + 1], perm[r]; swp[r, 0] += 1
    if np.all(perm == np.arange(R)):
        return st
    return init_v(st.position[jnp.asarray(perm)], Bj)

# dual averaging per replica (Stan's constants), numpy
class DA:
    def __init__(s, e0):
        s.mu = np.log(10 * e0); s.hb = np.zeros(R); s.lx = np.log(e0); s.lxb = np.zeros(R); s.t = 0
    def up(s, acc):
        s.t += 1; t = s.t; s.hb = (1 - 1 / (t + 10)) * s.hb + (A.delta - acc) / (t + 10)
        s.lx = s.mu - np.sqrt(t) / 0.05 * s.hb; w = t ** -0.75; s.lxb = w * s.lx + (1 - w) * s.lxb
        return np.exp(s.lx)
ib, tb, w = 75, 50, 25; ends = []; s = ib
while s + w + tb <= A.warmup:
    nw = w if s + 3 * w + tb <= A.warmup else A.warmup - tb - s
    ends.append(s + nw); s += nw; w *= 2
eps = np.full(R, A.stepsize); da = DA(eps); win = []; t0 = time.time(); rows = []

def run(it, e, m):
    global st, key
    key, sk = jax.random.split(key)
    st, info = step_v(jax.random.split(sk, R), st, jnp.asarray(e), m, Bj)
    st = swap(st, it % 2)
    return np.asarray(info.acceptance_rate), np.asarray(info.num_integration_steps), np.asarray(info.is_divergent)

for it in range(A.warmup):
    acc, nl, dv = run(it, eps, IMM)
    eps = da.up(np.nan_to_num(acc))
    if ib <= it < A.warmup - tb: win.append(np.asarray(st.position))
    if it + 1 in ends:
        W = np.array(win); n = len(W); v = W.var(0, ddof=1)
        IMM = jnp.asarray((n / (n + 5.0)) * v + 1e-3 * (5.0 / (n + 5.0))); win = []
        da = DA(eps)
    rows.append([it + 1] + list(np.asarray(st.logdensity) / B) + list(eps) + list(nl) + list(dv.astype(int)))
    if (it + 1) % 10 == 0:
        print(f'warm {it+1}: {time.time()-t0:.0f}s eps {np.round(eps, 4).tolist()} leap {nl.tolist()} '
              f'div {dv.astype(int).tolist()} swap {np.round(swp[:, 0] / np.maximum(swp[:, 1], 1), 2).tolist()}', flush=True)
eps = np.exp(da.lxb) if A.warmup else eps
cols = ['it'] + [f'lp{r}' for r in range(R)] + [f'eps{r}' for r in range(R)] + [f'nl{r}' for r in range(R)] + [f'dv{r}' for r in range(R)]
pd.DataFrame(rows, columns=cols).to_csv(f'{A.out}/warmup.csv', index=False)
json.dump({'betas': B.tolist(), 'stepsize': eps.tolist(), 'inv_metric': np.asarray(IMM).tolist()}, open(f'{A.out}/adapt.json', 'w'))
print(f'warmup done {time.time()-t0:.0f}s eps {np.round(eps, 4).tolist()} swap acc '
      f'{np.round(swp[:, 0] / np.maximum(swp[:, 1], 1), 3).tolist()}', flush=True)
swp[:] = 0
names = None; out = []; hot = []; t1 = time.time()
for it in range(A.draws):
    acc, nl, dv = run(it, eps, IMM)
    cons = constrain(st.position[0])[0]
    if names is None:
        names = []
        for k, v in cons.items():
            v = np.atleast_1d(np.asarray(v)); names += [k] if v.size == 1 and k in ('c_bar', 'b_0', 'mu_delta') else [f'{k}.{i+1}' for i in range(v.size)]
    out.append([it + 1, float(st.logdensity[0]), float(acc[0]), int(nl[0]), float(dv[0])] +
               list(np.concatenate([np.atleast_1d(np.asarray(v)).ravel() for v in cons.values()])))
    hot.append([it + 1] + list(np.asarray(st.logdensity) / B) + list(nl) + list(dv.astype(int)))
    if (it + 1) % 10 == 0 or it + 1 == A.draws:
        pd.DataFrame(out, columns=['draw', 'lp__', 'accept_stat__', 'n_leapfrog__', 'divergent__'] + names).to_csv(f'{A.out}/draws.csv', index=False)
        pd.DataFrame(hot, columns=['draw'] + [f'lp{r}' for r in range(R)] + [f'nl{r}' for r in range(R)] + [f'dv{r}' for r in range(R)]).to_csv(f'{A.out}/replicas.csv', index=False)
        pd.DataFrame({'pair': [f'{B[r]:g}-{B[r+1]:g}' for r in range(R - 1)], 'accepted': swp[:, 0], 'proposed': swp[:, 1]}).to_csv(f'{A.out}/swaps.csv', index=False)
        print(f'draw {it+1}: {time.time()-t1:.0f}s lp0 {out[-1][1]:.1f} leap {nl.tolist()} div0 {int(sum(r[4] for r in out))} '
              f'swap {np.round(swp[:, 0] / np.maximum(swp[:, 1], 1), 2).tolist()}', flush=True)
