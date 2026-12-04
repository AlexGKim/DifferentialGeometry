"""Independence Metropolis move for one object's six local parameters between two solutions.
Slice: x = x_rest + G t, t in R^6 (m_peak logit; c_dev, x_s, x_p_dev, x_psi_dev, d_dev each along S^T e_j,
which moves object j by t(1-1/N) and every other object by -t/N, keeping each sum zero). x_rest is invariant,
the map is affine, so the conditional target is exp(logp(x_rest + G t)). Proposal: equal mixture of two Laplace
Gaussians, each found by damped Newton from a fixed start tA0 / tB0 (deterministic in x_rest), so the move is
a valid Metropolis-within-Gibbs step."""
import numpy as np, jax, jax.numpy as jnp
from dgsn_jax import stz
BLOCKS = ['m_peak', 'c_dev', 'x_s', 'x_p_dev', 'x_psi_dev', 'd_dev']
def make_G(sizes_offs, Ns, j):
    offs, names = sizes_offs
    S = np.asarray(jax.vmap(stz)(jnp.eye(Ns - 1))).T          # Ns x (Ns-1), v = S y
    dim = offs[-1]; G = np.zeros((6, dim))
    for k, b in enumerate(BLOCKS):
        o = offs[names.index(b)]
        if b == 'm_peak': G[k, o + j] = 1.0
        else: G[k, o:o + Ns - 1] = S[j]                        # S^T e_j
    return G
def t_of(G, x): return (G @ x) / (G * G).sum(1)
def build_move(logp, G, tA0, tB0, newton=25, infl=1.3):
    G = jnp.asarray(G); n2 = (G * G).sum(1)
    def split(x): t = (G @ x) / n2; return x - t @ G, t
    def f(t, xr): return logp(xr + t @ G)
    gf = jax.grad(f); hf = jax.hessian(f)
    def laplace(t0, xr):
        # Levenberg-Marquardt ascent: a step is kept only if it raises f; lam adapts.
        def body(c, _):
            t, ft, lam = c
            g = gf(t, xr); H = -hf(t, xr); H = 0.5 * (H + H.T)
            sc = jnp.sqrt(jnp.abs(jnp.diag(H)) + 1.0)
            Hs = H / sc[:, None] / sc[None, :]; gs = g / sc
            ev = jnp.linalg.eigvalsh(Hs); shift = jnp.maximum(0.0, -ev.min()) + lam
            st = jnp.linalg.solve(Hs + shift * jnp.eye(6), gs) / sc
            tn = t + st; fn = f(tn, xr); ok = jnp.isfinite(fn) & (fn > ft)
            return (jnp.where(ok, tn, t), jnp.where(ok, fn, ft), jnp.where(ok, lam / 3, lam * 10)), None
        (t, _, _), _ = jax.lax.scan(body, (t0, f(t0, xr), 1e-2), None, length=newton)
        H = -hf(t, xr); H = 0.5 * (H + H.T); ev, V = jnp.linalg.eigh(H)
        ev = jnp.maximum(ev, 1e-2); C = (V / ev) @ V.T * infl ** 2
        L = jnp.linalg.cholesky(C); ldC = jnp.sum(jnp.log(ev)) * -1 + 12 * jnp.log(infl)
        return t, L, C, ldC
    def lq(t, mu, C, ldC):
        r = t - mu; return -0.5 * r @ jnp.linalg.solve(C, r) - 0.5 * ldC
    @jax.jit
    def move(key, x, lpx):
        xr, t = split(x)
        mA, LA, CA, dA = laplace(jnp.asarray(tA0), xr); mB, LB, CB, dB = laplace(jnp.asarray(tB0), xr)
        k1, k2, k3 = jax.random.split(key, 3)
        pickA = jax.random.uniform(k1) < 0.5; z = jax.random.normal(k2, (6,))
        tn = jnp.where(pickA, mA + LA @ z, mB + LB @ z)
        def lmix(tt): return jnp.logaddexp(lq(tt, mA, CA, dA), lq(tt, mB, CB, dB))
        xn = xr + tn @ G; lpn = logp(xn)
        la = lpn - lpx + lmix(t) - lmix(tn)
        acc = jnp.log(jax.random.uniform(k3)) < la
        return jnp.where(acc, xn, x), jnp.where(acc, lpn, lpx), acc, jnp.where(jnp.isfinite(la), jnp.minimum(1.0, jnp.exp(la)), 0.0)
    return move
