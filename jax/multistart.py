"""Multi-start start phase for rot_mean3 (2026-12-15).

n60bw and n60bw2 chain 3 sat ~40 nats below the other chains for 1000 draws
in a second global basin (mean-curve shape d_til.3 and the common phase
mu_delta, with ZTF19aaujzqh's delta_t alias as its largest per-object sign).
The per-object screen cannot see it: at that basin's shared values the
alias scores higher.  It is visible at the end of the start phase, where
init-3's L-BFGS ends ~40 nats below the other three.  So: run the start
phase from N dispersed inits, drop any end point more than ``--drop`` nats
below the best, and seed the chains from the survivors.

    # one start phase per process (they are independent), then select
    python jax/multistart.py run --data D --init inits8/init-3.json --out pool/start-3 [--map-iters 20000 --map-ident 1 --screen 1]
    python jax/multistart.py select --pool pool --nkeep 4 [--offset 4 --seed-dir run2/seeds]
    python jax/warm_nuts.py ... --start-x pool/seed-1.npy      # chain 1 skips its own start phase

Chains are seeded from the survivors in turn, in init order (no repeats
while there are at least nkeep), from the offset-th on.  The start phase is
deterministic: the same init and warm_nuts --seed reproduce an earlier run
bit for bit (n73ms c1-c4 were n73bs's chains), so a run meant to be
independent takes --offset past the starts already used, or new seeds.  At each end point a log mass
lp + 0.5 log det((-H)^-1), with the diagonal of -H that warm_nuts computes
for its metric, is logged as a diagnostic only: in the n60bw2 dry run it
moved 3-4 nats between end points of one basin whose lp agreed to 0.1.
"""
import argparse, json, os, sys, time
import numpy as np
import jax, jax.numpy as jnp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def diag_neg_hessian(logp, x, dim):
    """The Hessian's diagonal one coordinate at a time (lax.map of a jvp of the gradient): the same
    numbers as diag(jax.hessian) without the dense forward-over-reverse tape (2026-12-12)."""
    gl = jax.grad(logp)
    return -np.asarray(jax.jit(lambda x: jax.lax.map(lambda e: jax.jvp(gl, (x,), (e,))[1] @ e, jnp.eye(dim)))(x))


def inv_metric(h):
    """warm_nuts' start metric from diag(-H): 1/h where positive, else 1, clipped to [1e-10, 10]."""
    return np.where(h > 0, 1 / np.maximum(h, 1e-12), 1.0).clip(1e-10, 10.0)


def start_phase(TD, logp, constrain, unconstrain, x, map_iters=0, map_ident=0, screen=0, log=print, model='mean3'):
    """warm_nuts' start phase: per-object screen, L-BFGS (optionally in unwhitened shared coordinates), screen."""
    if model == 'xgq1n':
        from xgq_screen import screen as scr
    else:
        from obj_screen import screen as scr
    if screen:
        x, _ = scr(TD, logp, constrain, unconstrain, x, log=log)
    if map_iters:
        from scipy.optimize import minimize
        if map_ident:   # whitened coordinates fit one region; L-BFGS stalls in them elsewhere (2026-12-14)
            nw = TD['n_w']; L_ = jnp.asarray(TD['L']); w0_ = jnp.asarray(TD['w0'])
            to_w = lambda t: jnp.concatenate([jax.scipy.linalg.solve_triangular(L_, t[:nw] - w0_, lower=True), t[nw:]])
            from_w = lambda x: jnp.concatenate([w0_ + L_ @ x[:nw], x[nw:]])
            nvg = jax.jit(jax.value_and_grad(lambda t: -logp(to_w(t)))); x0 = np.asarray(from_w(x))
        else:
            to_w = lambda t: t
            nvg = jax.jit(jax.value_and_grad(lambda t: -logp(t))); x0 = np.asarray(x)
        r = minimize(lambda t: tuple(np.asarray(v, float) for v in nvg(jnp.asarray(t))), x0, jac=True,
                     method='L-BFGS-B', options=dict(maxiter=map_iters))
        log(f'L-BFGS {r.nit} it: lp {-float(nvg(jnp.asarray(x0))[0]):.1f} -> {-r.fun:.1f} ({r.message})')
        x = jnp.asarray(to_w(jnp.asarray(r.x)))
        if screen:
            x, _ = scr(TD, logp, constrain, unconstrain, x, log=log)
    return x


def select(ends, drop=10.0, nkeep=4, offset=0, log=print):
    """ends: list of dicts with 'name', 'lp', 'logmass', in init order.  Drop any end point more than ``drop``
    nats below the best lp; seed chains from the survivors in turn, in init order, so no start repeats
    while there are at least nkeep survivors.  Log mass is logged as a diagnostic only (2026-12-15): within
    one basin it moved 3-4 nats between end points whose lp agreed to 0.1, so it would weight noise."""
    lp = np.array([e['lp'] for e in ends]); best = lp.max(); keep = lp >= best - drop
    for e, k in zip(ends, keep):
        log(f"start {e['name']}: lp {e['lp']:.2f} ({e['lp'] - best:+.2f} from best), log mass {e['logmass']:.2f} "
            f"(diagnostic) -> {'keep' if k else f'DROP (more than {drop:g} nats below the best)'}")
    surv = [e['name'] for e, k in zip(ends, keep) if k]
    seeded = [surv[(offset + c) % len(surv)] for c in range(nkeep)]   # offset: skip starts an earlier run used
    if len(surv) < nkeep: log(f'only {len(surv)} survivors for {nkeep} chains: starts repeat')
    for c, n in enumerate(seeded, 1): log(f'chain {c} <- {n}')
    lm = np.array([e['logmass'] for e, k in zip(ends, keep) if k]); w = np.exp(lm - lm.max()); w /= w.sum()
    log('for comparison, weights by exp(log mass), not used: ' + ', '.join(f'{n} {x:.3f}' for n, x in zip(surv, w)))
    return surv, seeded


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run'); r.add_argument('--data', required=True); r.add_argument('--init', required=True)
    r.add_argument('--out', required=True); r.add_argument('--map-iters', type=int, default=20000)
    r.add_argument('--map-ident', type=int, default=1); r.add_argument('--screen', type=int, default=1)
    r.add_argument('--model', default='mean3', choices=['mean3', 'xgq1n'],
                   help='xgq1n (extended g/r, 2026-12-16): plain L-BFGS (no map-ident); screen = jax/xgq_screen.py')
    s = sub.add_parser('select'); s.add_argument('--pool', required=True); s.add_argument('--nkeep', type=int, default=4)
    s.add_argument('--drop', type=float, default=10.0)
    s.add_argument('--offset', type=int, default=0, help='begin seeding at the offset-th survivor (starts an earlier run did not use)')
    s.add_argument('--seed-dir', default=None, help='write seed-c.npy and select.json here (default the pool)')
    s.add_argument('--dry-run', type=int, default=0, help='log the decisions only; write no seed files')
    A = ap.parse_args()
    if A.cmd == 'run':
        if A.model == 'mean3':
            import dgsn_jax_mean3 as M3
            TD = M3.build(json.load(open(A.data))); logp, constrain, dim, _ = M3.make_logp(TD); unc = M3.unconstrain
        else:
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
            from dgsn.stan.rot_defaults import with_rot_defaults
            from dgsn_jax import build
            from dgsn_jax1n import make_logp1n, unconstrain1n
            TD = build(with_rot_defaults(json.load(open(A.data)))); logp, constrain, dim = make_logp1n(TD); unc = unconstrain1n
            A.map_ident = 0
        lg = lambda m: print(m, flush=True); t0 = time.time()
        x = jnp.asarray(unc(TD, json.load(open(A.init))))
        x = start_phase(TD, logp, constrain, unc, x, A.map_iters, A.map_ident, A.screen, log=lg, model=A.model)
        h = diag_neg_hessian(logp, x, dim); imm = inv_metric(h)
        lp = float(logp(x)); lm = lp + 0.5 * float(np.sum(np.log(imm)))
        os.makedirs(A.out, exist_ok=True); np.save(f'{A.out}/x.npy', np.asarray(x)); np.save(f'{A.out}/inv_metric.npy', imm)
        p = constrain(x)[0]
        info = dict(init=A.init, lp=lp, logmass=lm, n_nonpos_h=int((h <= 0).sum()), dim=dim, seconds=time.time() - t0,
                    mu_delta=float(np.ravel(p['mu_delta'])[0]), d_til3=float(np.ravel(p['d_til'])[2]) if 'd_til' in p else float('nan'))
        json.dump(info, open(f'{A.out}/end.json', 'w'), indent=1, default=float)
        lg(f'end: lp {lp:.2f} log mass {lm:.2f} (diag -H: {info["n_nonpos_h"]} non-positive of {dim}); '
           f'mu_delta {info["mu_delta"]:.3f} d_til.3 {info["d_til3"]:.3f}; {info["seconds"]:.0f}s')
    else:
        ends = []
        num = lambda d: int(d.rsplit('-', 1)[1]) if d.rsplit('-', 1)[-1].isdigit() else 10 ** 9
        for d in sorted(os.listdir(A.pool), key=lambda d: (num(d), d)):   # init order: start-2 before start-10
            f = os.path.join(A.pool, d, 'end.json')
            if os.path.exists(f): ends.append(dict(name=d, **json.load(open(f))))
        lines = []; lg = lambda m: (print(m, flush=True), lines.append(m))
        lg(f'{len(ends)} start phases in {A.pool}; drop {A.drop:g} nats; nkeep {A.nkeep}; offset {A.offset}')
        surv, seeded = select(ends, A.drop, A.nkeep, A.offset, log=lg)
        sd = A.seed_dir or A.pool; os.makedirs(sd, exist_ok=True)
        tag = 'select-dryrun' if A.dry_run else 'select'
        open(os.path.join(sd, f'{tag}.log'), 'w').write('\n'.join(lines) + '\n')
        if not A.dry_run:
            for c, n in enumerate(seeded, 1):
                np.save(os.path.join(sd, f'seed-{c}.npy'), np.load(os.path.join(A.pool, n, 'x.npy')))
            json.dump(dict(survivors=surv, seeded=seeded, ends=ends), open(os.path.join(sd, 'select.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
