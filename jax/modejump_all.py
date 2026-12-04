"""Jump move for every object: per-object Metropolis on six local parameters
u_j = (logit m_peak, c_dev, x_s, x_p_dev, x_psi_dev, d_dev)_j.
Proposal for object j: equal mixture of Laplace Gaussians, one per fixed start
(object mean from earlier runs, x_psi_dev offset by each of OFFS), each found by
batched Levenberg-Marquardt on the separable per-object density l_j(u_j | globals)
(likelihood of object j + d_dev prior + m_peak logit Jacobian).  The proposal
depends on the globals only, which the sweep does not change; acceptance uses
the exact logp, where moving object j by du shifts every other object's centred
value by -du/N (keeps each sum zero; constant Jacobian).  Valid Metropolis-within-Gibbs."""
import numpy as np, jax, jax.numpy as jnp
from dgsn_jax import one_sn, stz
BL = ['m_peak', 'c_dev', 'x_s', 'x_p_dev', 'x_psi_dev', 'd_dev']
def make_obj_lp(TD, constrain):
    Kq, Kpsi = TD['Kq'], TD['Kpsi']; Ns = TD['N_sn']
    na, nb, nc, nd = TD['Ka'] - 1, Kq - 1, TD['Kc'], Kpsi
    TDj = {k: (jnp.asarray(v) if isinstance(v, np.ndarray) else v) for k, v in TD.items()}
    sq = np.sqrt(TD['vhi'] - TD['vlo'])
    vsn = jax.vmap(lambda *a: one_sn(TDj, *a), in_axes=(0,) * 14 + (None,) * 4)
    def glob(x):
        p, _ = constrain(x)
        raw = TDj['R'] @ p['w_coef']
        z_a, b_til, z_c, d_til = raw[:na], raw[na:na + nb], raw[na + nb:na + nb + nc], raw[na + nb + nc:]
        at = jnp.zeros(Kq - 1).at[:na].set(z_a); ct = jnp.zeros(Kpsi).at[:nc].set(z_c)
        a = at / jnp.sqrt(at @ TDj['Gvq'] @ at)
        ce = ct / jnp.sqrt(ct @ TDj['Gse'] @ ct)
        return dict(a=a, b=b_til, c0=ce[0], d0=d_til[0], c=ce[1:], d=d_til[1:], mu=p['mu_delta'],
                    b0=p['b_0'], cbar=p['c_bar'], sig=p['sigma_b'])
    def obj_lp(g, U):
        y, cd, xs, xp, xpsi, dd = [U[:, k] for k in range(6)]
        mp = 5.0 + 25.0 * jax.nn.sigmoid(y); lj = jax.nn.log_sigmoid(y) + jax.nn.log_sigmoid(-y)
        sfr = 0.4 * np.log(10) * g['sig'][TDj['bidx']]
        ll = vsn(TDj['dt'], TDj['f'], TDj['sig_f'], TDj['isg'], sfr, TDj['mask'], TDj['z'],
                 mp, g['cbar'] + cd, xs + g['b0'] / sq, xp, xpsi, g['mu'] + dd, g['d0'] + xpsi * g['c0'],
                 g['a'], g['b'], g['c'], g['d'])
        oob = (jnp.abs(xs) > 20) | (jnp.abs(xp) > 20) | (jnp.abs(xpsi) > TD.get('xpsi_box', 20.0))
        return jnp.where(oob, -1e10, ll + lj - 0.5 * (dd / TD['d_sd']) ** 2)
    return glob, obj_lp
def make_sweep(TD, logp, constrain, offs_names, starts, offs=(-8., -4., 0., 4., 8.), newton=20, infl=1.3, every_obj=True):
    Ns = TD['N_sn']; offsv, names = offs_names
    glob, obj_lp = make_obj_lp(TD, constrain)
    S = np.asarray(jax.vmap(stz)(jnp.eye(Ns - 1))).T                 # Ns x (Ns-1)
    Sj = jnp.asarray(S); oi = {b: int(offsv[names.index(b)]) for b in BL}
    # constrained per-object values <-> x
    def get_U(x):
        cols = [x[oi['m_peak']:oi['m_peak'] + Ns]] + [Sj @ x[oi[b]:oi[b] + Ns - 1] for b in BL[1:]]
        return jnp.stack(cols, 1)
    def set_obj(x, j, du):                                          # move object j by du (6,)
        x = x.at[oi['m_peak'] + j].add(du[0])
        for k, b in enumerate(BL[1:], 1):
            x = x.at[oi[b]:oi[b] + Ns - 1].add(du[k] / (1 - 1 / Ns) * Sj[j])   # v += t(e_j - 1/N), t(1-1/N) = du
        return x
    st0 = np.repeat(np.asarray(starts)[None], len(offs), 0).copy()    # (K, Ns, 6)
    for i, o in enumerate(offs): st0[i, :, 4] = np.clip(st0[i, :, 4] + o, -TD.get('xpsi_box', 20.0) + 1, TD.get('xpsi_box', 20.0) - 1)
    st0 = jnp.asarray(st0)
    def F(g, U): return obj_lp(g, U)
    def blocks(g, U):
        gr = jax.grad(lambda V: F(g, V).sum())(U)
        def hv(k):
            E = jnp.zeros_like(U).at[:, k].set(1.0)
            return jax.jvp(lambda V: jax.grad(lambda W: F(g, W).sum())(V), (U,), (E,))[1]
        H = jnp.stack([hv(k) for k in range(6)], 2)                 # (Ns, 6, 6): H[j, :, k]
        return gr, -0.5 * (H + jnp.swapaxes(H, 1, 2))
    def lm(g, U0):
        def body(c, _):
            U, fU, lam = c
            gr, H = blocks(g, U)
            sc = jnp.sqrt(jnp.abs(jnp.diagonal(H, 0, 1, 2)) + 1.0)      # (Ns,6)
            Hs = H / sc[:, :, None] / sc[:, None, :]; gs = gr / sc
            ev = jnp.linalg.eigvalsh(Hs); sh = jnp.maximum(0.0, -ev.min(1)) + lam
            st = jnp.linalg.solve(Hs + sh[:, None, None] * jnp.eye(6), gs[..., None])[..., 0] / sc
            Un = U + st; fn = F(g, Un); ok = jnp.isfinite(fn) & (fn > fU)
            return (jnp.where(ok[:, None], Un, U), jnp.where(ok, fn, fU), jnp.where(ok, lam / 3, lam * 10)), None
        (U, _, _), _ = jax.lax.scan(body, (U0, F(g, U0), jnp.full(Ns, 1e-2)), None, length=newton)
        _, H = blocks(g, U); ev, V = jnp.linalg.eigh(H); ev = jnp.maximum(ev, 1e-2)
        C = jnp.einsum('nik,nk,njk->nij', V, 1 / ev, V) * infl ** 2
        L = jnp.einsum('nik,nk->nik', V, jnp.sqrt(1 / ev) * infl)
        ld = -jnp.log(ev).sum(1) + 12 * jnp.log(infl)
        return U, C, L, ld
    @jax.jit
    def prep(x):
        g = glob(x)
        M, C, L, ld = jax.vmap(lambda U0: lm(g, U0))(st0)            # (K, Ns, ...)
        return M, C, L, ld
    def lq(u, M, C, ld):                                            # u (6,), comps (K,6),(K,6,6),(K,)
        r = u[None] - M; q = -0.5 * jnp.einsum('ki,ki->k', r, jnp.linalg.solve(C, r[..., None])[..., 0]) - 0.5 * ld
        return jax.scipy.special.logsumexp(q) - jnp.log(M.shape[0])
    @jax.jit
    def one(key, x, lpx, j, M, C, L, ld):
        u = get_U(x)[j]; K = M.shape[0]
        k1, k2, k3 = jax.random.split(key, 3)
        i = jax.random.randint(k1, (), 0, K); un = M[i, j] + L[i, j] @ jax.random.normal(k2, (6,))
        xn = set_obj(x, j, un - u); lpn = logp(xn)
        la = lpn - lpx + lq(u, M[:, j], C[:, j], ld[:, j]) - lq(un, M[:, j], C[:, j], ld[:, j])
        acc = jnp.isfinite(la) & (jnp.log(jax.random.uniform(k3)) < la)
        return jnp.where(acc, xn, x), jnp.where(acc, lpn, lpx), acc
    def sweep(key, x, lpx):
        M, C, L, ld = prep(x); acc = np.zeros(Ns, bool)
        for j in range(Ns):
            key, sk = jax.random.split(key); x, lpx, a = one(sk, x, lpx, j, M, C, L, ld); acc[j] = bool(a)
        return x, lpx, acc
    return sweep, get_U
