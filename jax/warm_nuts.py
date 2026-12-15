"""One NUTS chain, Stan-style windowed warmup done in a Python loop (no scan; bounded memory).
init metric = 1/diag(-Hessian) at the start; windows 75 | 25,50,100,... | 50."""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, jax, jax.numpy as jnp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dgsn_jax import build, make_logp, unconstrain
import blackjax
from blackjax.adaptation.step_size import dual_averaging_adaptation
ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--init', required=True)
ap.add_argument('--warmup', type=int, default=300); ap.add_argument('--draws', type=int, default=600)
ap.add_argument('--max-depth', type=int, default=12); ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--out', required=True); ap.add_argument('--model', default='xgq', choices=['xgq', 'xgq1n', 'mean3']); ap.add_argument('--delta', type=float, default=0.8); ap.add_argument('--modejump', default=None); ap.add_argument('--jumpall', default=None); ap.add_argument('--jump-every', type=int, default=2); ap.add_argument('--adapt-from', default=None); ap.add_argument('--tag', default=''); ap.add_argument('--metric-from', default=None); ap.add_argument('--stepsize', type=float, default=1e-3); ap.add_argument('--map-iters', type=int, default=0)
ap.add_argument('--map-ident', type=int, default=0, help='mean3: run the L-BFGS pre-phase in the unwhitened shared coordinates (2026-12-14)')
ap.add_argument('--freeze-metric', type=int, default=0, help='keep the start metric (1/diag(-H) at the start) through warmup; adapt the step size only')
ap.add_argument('--screen', type=int, default=0, help='mean3: per-object start screen (jax/obj_screen.py) before and after L-BFGS')
A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
if A.model == 'mean3':   # stan/rot_mean3.stan, every object on one mean curve in g/r or g/r/i: jax/check_mean3.py
    import dgsn_jax_mean3 as M3
    TD = M3.build(json.load(open(A.data))); logp, constrain, dim, _ = M3.make_logp(TD); unconstrain = M3.unconstrain
else:
    TD = build(json.load(open(A.data))); logp, constrain, dim = make_logp(TD)
if A.model == 'xgq1n':   # one direction, normal amplitude prior: stan/rot_xgq1n.stan, gated by jax/check_xgq1n.py
    from dgsn_jax1n import make_logp1n, unconstrain1n
    logp, constrain, dim = make_logp1n(TD); unconstrain = unconstrain1n
PREV = None
if os.path.exists(f'{A.out}/draws.csv') and not A.warmup:      # resume after a restart
    from dgsn_jax import csv_draw
    PREV = pd.read_csv(f'{A.out}/draws.csv')
    nm = ('w_coef', 'm_peak', 'c_bar', 'c_dev', 'b_0', 'x_s', 'x_p_dev', 'x_psi_dev', 'mu_delta', 'd_dev', 'sigma_b', 'z_zp', 'z_off')
    p0 = csv_draw(PREV.iloc[-1], names=nm + (('s_psi',) if A.model == 'xgq1n' else ()))
    for b in ['c_dev', 'x_s', 'x_p_dev', 'x_psi_dev', 'd_dev']: p0[b] = p0[b] - p0[b].mean()
    x = jnp.asarray(unconstrain(TD, p0)); A.seed += 1000 + len(PREV)
else:
    x = jnp.asarray(unconstrain(TD, json.load(open(A.init))))
if A.screen and PREV is None:   # per-object start screen (2026-12-14): traps from the start, not modes
    from obj_screen import screen
    x, _ = screen(TD, logp, constrain, unconstrain, x, log=lambda m: print(m, flush=True))
if A.map_iters and PREV is None:   # L-BFGS toward the mode before warmup (2026-12-12): SALT2 starts sit 4-9 sigma off
    from scipy.optimize import minimize
    if A.map_ident:   # whitened coordinates fit one region; L-BFGS stalls in them elsewhere (2026-12-14)
        nw = TD['n_w']; L_ = jnp.asarray(TD['L']); w0_ = jnp.asarray(TD['w0'])
        to_w = lambda t: jnp.concatenate([jax.scipy.linalg.solve_triangular(L_, t[:nw] - w0_, lower=True), t[nw:]])
        from_w = lambda x: jnp.concatenate([w0_ + L_ @ x[:nw], x[nw:]])
        nvg = jax.jit(jax.value_and_grad(lambda t: -logp(to_w(t)))); x0 = np.asarray(from_w(x))
    else:
        to_w = lambda t: t
        nvg = jax.jit(jax.value_and_grad(lambda t: -logp(t))); x0 = np.asarray(x)
    r = minimize(lambda t: tuple(np.asarray(v, float) for v in nvg(jnp.asarray(t))), x0, jac=True,
                 method='L-BFGS-B', options=dict(maxiter=A.map_iters))
    print(f'L-BFGS {r.nit} it: lp {-float(nvg(jnp.asarray(x0))[0]):.1f} -> {-r.fun:.1f} ({r.message})', flush=True)
    x = jnp.asarray(to_w(jnp.asarray(r.x)))
    if A.screen:
        x, _ = screen(TD, logp, constrain, unconstrain, x, log=lambda m: print(m, flush=True))
MF = A.metric_from or (A.adapt_from if not A.warmup else None)
if MF:      # xgq_scale.py's metric-c.json or a resume's adapt.json; the dense Hessian is too big at large N
    imm = jnp.asarray(json.load(open(MF))['inv_metric'])
    assert imm.shape == (dim,), f'metric has {imm.shape[0]} entries, the model {dim}'
else:
    # the Hessian's diagonal one coordinate at a time (lax.map of a jvp of the
    # gradient): the same numbers as diag(jax.hessian), without holding the
    # dense Hessian's forward-over-reverse tape, which ran the cloud out of
    # memory at g/r/i's 8,000 epochs (2026-12-12)
    gl = jax.grad(logp)
    h = -np.asarray(jax.jit(lambda x: jax.lax.map(lambda e: jax.jvp(gl, (x,), (e,))[1] @ e, jnp.eye(dim)))(x))
    imm = jnp.asarray(np.where(h > 0, 1 / np.maximum(h, 1e-12), 1.0).clip(1e-10, 10.0))
MV = None
if A.modejump:
    from modejump import make_G, build_move
    from mj_setup import offs_names
    MJ = json.load(open(A.modejump)); MV = build_move(logp, make_G(offs_names(TD), TD['N_sn'], MJ['j']), MJ['tA0'], MJ['tB0'])
nacc = [0, 0]
SW = None
if A.jumpall:
    from modejump_all import make_sweep
    from mj_setup import offs_names
    SW, _ = make_sweep(TD, logp, constrain, offs_names(TD), np.load(A.jumpall), offs=(-5., 0., 5.), newton=12)
step = jax.jit(lambda k, st, e, m: blackjax.nuts(logp, e, m, max_num_doublings=A.max_depth).step(k, st))
st = blackjax.nuts.init(x, logp); key = jax.random.PRNGKey(A.seed)
da_init, da_up, da_fin = dual_averaging_adaptation(A.delta)
# schedule
ib, tb, w = 75, 50, 25; ends = []; s = ib
while s + w + tb <= A.warmup:
    nw = w if s + 3 * w + tb <= A.warmup else A.warmup - tb - s
    ends.append(s + nw); s += nw; w *= 2
eps = A.stepsize; da = da_init(eps); win = []; t0 = time.time(); rows = []
def run(it, e, m):
    global st, key
    key, sk = jax.random.split(key); st, info = step(sk, st, e, m)
    if MV is not None:
        key, sk = jax.random.split(key); xn, ln, ac, pa = MV(sk, st.position, st.logdensity)
        nacc[0] += int(ac); nacc[1] += 1
        if bool(ac): st = blackjax.nuts.init(xn, logp)
    if SW is not None and it % A.jump_every == 0:
        key, sk = jax.random.split(key); xn, ln, ac = SW(sk, st.position, st.logdensity)
        nacc[0] += int(ac.sum()); nacc[1] += len(ac)
        if ac.any(): st = blackjax.nuts.init(xn, logp)
    return float(info.acceptance_rate), int(info.num_integration_steps), bool(info.is_divergent)
for it in range(A.warmup):
    acc, nl, dv = run(it, jnp.asarray(eps), imm)
    da = da_up(da, acc); eps = float(np.exp(da.log_step_size))
    if it >= ib and it < A.warmup - tb: win.append(np.asarray(st.position))
    if it + 1 in ends and not A.freeze_metric:
        W = np.array(win); n = len(W); v = W.var(0, ddof=1)
        imm = jnp.asarray((n / (n + 5.0)) * v + 1e-3 * (5.0 / (n + 5.0))); win = []
        da = da_init(eps)
    elif it + 1 in ends:
        win = []; da = da_init(eps)
    rows.append([it + 1, float(st.logdensity), acc, nl, dv, eps])
    if (it + 1) % 10 == 0:
        print(f'warm {it+1}: {time.time()-t0:.0f}s eps {eps:.4g} leap {nl} div {int(dv)}', flush=True)
eps = float(np.exp(da.log_step_size_avg)) if A.warmup else eps
if A.adapt_from and not A.warmup:
    AF = json.load(open(A.adapt_from)); eps = AF['stepsize']; imm = jnp.asarray(AF['inv_metric'])
pd.DataFrame(rows, columns=['it', 'lp__', 'acc', 'nleap', 'div', 'eps']).to_csv(f'{A.out}/warmup.csv', index=False)
json.dump({'stepsize': eps, 'inv_metric': np.asarray(imm).tolist()}, open(f'{A.out}/adapt.json', 'w'))
print(f'warmup done {time.time()-t0:.0f}s eps {eps:.4g}', flush=True)
names = None; out = [] if PREV is None else PREV.values.tolist(); t1 = time.time(); E = jnp.asarray(eps)
for it in range(len(out), A.draws):
    acc, nl, dv = run(it, E, imm)
    cons = constrain(st.position)[0]
    if names is None:
        names = []
        for k, v in cons.items():
            v = np.atleast_1d(np.asarray(v)); names += [k] if v.size == 1 and k in ('c_bar', 'b_0', 'mu_delta') else [f'{k}.{i+1}' for i in range(v.size)]
    out.append([it + 1, float(st.logdensity), acc, nl, float(dv)] + list(np.concatenate([np.atleast_1d(np.asarray(v)).ravel() for v in cons.values()])))
    if (it + 1) % 10 == 0 or it + 1 == A.draws:
        pd.DataFrame(out, columns=['draw', 'lp__', 'accept_stat__', 'n_leapfrog__', 'divergent__'] + names).to_csv(f'{A.out}/draws.csv', index=False)
        print(f'draw {it+1}: {time.time()-t1:.0f}s leap {nl} div {int(sum(r[4] for r in out))} jumps acc {nacc[0]}/{nacc[1]}', flush=True)
