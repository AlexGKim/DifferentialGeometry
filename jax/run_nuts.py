"""NUTS on rot_xgq's density in JAX, many chains at once (GPU or CPU).

Same posterior as stan/rot_xgq.stan (check_jax.py is the gate).  Chains are
vmapped, so on a GPU a batch of 64 costs little more than one.  Starts and
metric come from an existing CmdStan run (its CSV headers carry the adapted
diagonal and step size) or from inits-*.json / metric-*.json files, as
scripts/xgq_scale.py writes them; --warmup N runs BlackJAX's Stan-style window
adaptation per chain instead.

    python jax/run_nuts.py --data runs/X/data.json --from-run runs/xgq-kc8-k812-n60 \
        --chains 64 --draws 500 --out runs/X-jax
"""
import argparse, glob, json, os, sys, time
import numpy as np, pandas as pd
import jax, jax.numpy as jnp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dgsn_jax import build, make_logp, unconstrain, csv_draw
import blackjax

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True)
ap.add_argument('--from-run', help='CmdStan run dir: starts = random sampling draws, metric/step from its CSV headers')
ap.add_argument('--inits', help='glob of inits-*.json (constrained), cycled over chains')
ap.add_argument('--metrics', help='glob of metric json files {"inv_metric": [...]} cycled over chains')
ap.add_argument('--stepsize', type=float, default=None)
ap.add_argument('--warmup', type=int, default=0)
ap.add_argument('--chains', type=int, default=4)
ap.add_argument('--draws', type=int, default=100)
ap.add_argument('--max-depth', type=int, default=12)
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--out', required=True)
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)
rng = np.random.default_rng(A.seed)
TD = build(json.load(open(A.data)))
logp, constrain, dim = make_logp(TD)

x0, imm, eps = [], [], []
if A.from_run:
    csvs = sorted(glob.glob(os.path.join(A.from_run, '*-[1-9].csv')))
    heads, rows = [], []
    for c in csvs:
        L = open(c).read().split('\n'); i = [k for k, l in enumerate(L) if l.startswith('# Step size')][0]
        heads.append((float(L[i].split('=')[1]), [float(v) for v in L[i + 2][2:].split(',')]))
        df = pd.read_csv(c, comment='#'); n_w = sum(1 for l in L if l.startswith('# Adaptation terminated'))
        rows.append(df.iloc[len(df) // 2:])          # sampling half when save_warmup
    for k in range(A.chains):
        j = k % len(csvs); r = rows[j].iloc[rng.integers(len(rows[j]))]
        x0.append(unconstrain(TD, csv_draw(r))); eps.append(heads[j][0]); imm.append(heads[j][1])
else:
    ins = sorted(glob.glob(A.inits)); ms = sorted(glob.glob(A.metrics)) if A.metrics else []
    for k in range(A.chains):
        x0.append(unconstrain(TD, json.load(open(ins[k % len(ins)]))))
        imm.append(json.load(open(ms[k % len(ms)]))['inv_metric'] if ms else np.ones(dim))
        eps.append(A.stepsize or 1e-3)
x0 = jnp.asarray(np.array(x0)); imm = jnp.asarray(np.array(imm)); eps = jnp.asarray(np.array(eps))
key = jax.random.PRNGKey(A.seed)

if A.warmup:
    def warm(k, x):
        wa = blackjax.window_adaptation(blackjax.nuts, logp, is_mass_matrix_diagonal=True,
                                        target_acceptance_rate=0.8, max_num_doublings=A.max_depth)
        (st, par), _ = wa.run(k, x, num_steps=A.warmup)
        return st.position, par['step_size'], par['inverse_mass_matrix']
    key, sk = jax.random.split(key)
    t = time.time()
    x0, eps, imm = jax.jit(jax.vmap(warm))(jax.random.split(sk, A.chains), x0)
    print(f'warmup {A.warmup} done in {time.time()-t:.0f}s; step sizes {np.asarray(eps)}', flush=True)

def step(k, st, e, m):
    return blackjax.nuts(logp, e, m, max_num_doublings=A.max_depth).step(k, st)
states = jax.vmap(lambda x: blackjax.nuts.init(x, logp))(x0)
vstep = jax.jit(jax.vmap(step))
names = None; out = []
t0 = time.time()
for it in range(A.draws):
    key, sk = jax.random.split(key)
    states, info = vstep(jax.random.split(sk, A.chains), states, eps, imm)
    cons = jax.vmap(lambda x: constrain(x)[0])(states.position)
    if names is None:
        names = [];
        for k, v in cons.items():
            v = np.atleast_1d(np.asarray(v[0])); names += [k] if v.size == 1 and k in ('c_bar', 'b_0', 'mu_delta') else [f'{k}.{i+1}' for i in range(v.size)]
    vals = np.concatenate([np.asarray(v).reshape(A.chains, -1) for v in cons.values()], 1)
    meta = np.stack([np.asarray(states.logdensity), np.asarray(info.acceptance_rate),
                     np.asarray(info.num_integration_steps), np.asarray(info.is_divergent, float)], 1)
    for c in range(A.chains):
        out.append([c + 1, it + 1] + list(meta[c]) + list(vals[c]))
    if (it + 1) % 5 == 0 or it + 1 == A.draws:
        pd.DataFrame(out, columns=['chain', 'draw', 'lp__', 'accept_stat__', 'n_leapfrog__', 'divergent__'] + names
                     ).to_csv(os.path.join(A.out, 'draws.csv'), index=False)
        el = time.time() - t0
        print(f'draw {it+1}: {el:.0f}s, {el/(it+1):.1f} s/draw, mean leapfrog {meta[:,2].mean():.0f}, '
              f'divergent {int(meta[:,3].sum())}', flush=True)
