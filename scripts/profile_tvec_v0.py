import json, sys, time, numpy as np
sys.path.insert(0, 'jax')
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from scipy.optimize import minimize
import dgsn_jax_mean3 as M3
d = json.load(open('jax/seeds/conv/n60v/data-gri-v.json')); nw = len(d['w0']); d['w0'] = [0.0]*nw; d['L'] = np.eye(nw).tolist()
TD = M3.build(d); logp, constrain, dim, _ = M3.make_logp(TD)
x = M3.unconstrain(TD, json.load(open('jax/seeds/conv/n60v/data-gri-v-mode.json')))
iP, iQ = TD['Kq'] - 1, TD['Kq'] - 1 + TD['Kpsi']
x[iP] = np.arctan2(x[iQ], x[iP])
Rs = [float(a) for a in sys.argv[1:]]
for R in Rs:
    def full(y, R=R): return y.at[iP].set(R * jnp.cos(y[iP])).at[iQ].set(R * jnp.sin(y[iP]))
    nvg = jax.jit(jax.value_and_grad(lambda y: -logp(full(y))))
    t = time.time()
    r = minimize(lambda y: tuple(np.asarray(v, float) for v in nvg(jnp.asarray(y))), x, jac=True, method='L-BFGS-B', options=dict(maxiter=20000, maxfun=40000))
    x = r.x; p, _ = constrain(full(jnp.asarray(x)))
    print(f"R {R}: lp {-r.fun:.2f} it {r.nit} {time.time()-t:.0f}s P0 {float(p['d_til'][0]):.2f} Q0 {float(p['e_til'][0]):.2f} mu_delta {float(p['mu_delta']):.3f} {r.message}", flush=True)
