"""Per-object start screen for rot_xgq1n (extended g/r), the analogue of obj_screen.py for rot_mean3 (2026-12-16).

n73x (extended g/r, t_ref data, lin_ext): 7 of 8 start phases ended 27 nats
below start-4, all in one object, ZTF18achaqmd (x_p_dev +3 and d_dev -2.5
relative to start-4).  That is a per-object alias like obj 32 on the 60, and
the extended start phase had no screen.

With the shared parameters held fixed, object n's log density depends only on
its six locals y = (m_peak, colr, x_s_tot, x_p, x_psi, delta_t) and its per-chip
terms (held fixed), so one bounded L-BFGS over all objects' locals optimises
every object independently.  The screen runs that optimisation from each point
of one grid of offsets (the same for every object), scores each object at each
end point (its likelihood plus its own prior terms: delta_t ~ N(mu_delta,
d_sd), x_psi ~ N(0, s_psi); x_s, x_p flat in their boxes), and keeps, per
object, the best end point if it beats the object's own optimised current state
by more than ``tol`` nats.

Afterwards the means are moved into shared parameters so that every object's
curve, and so the likelihood, is unchanged:
  colr    -> c_bar;  x_s_tot -> b_0;  delta_t -> mu_delta (box +-3, clipped);
  x_p     -> b_til += mean(x_p) a      (q = b + x_p a);
  x_psi   -> d_til += mean(x_psi) ce   (pc = d + x_psi c, alpha = d0 + x_psi c0);
b_til and d_til are flat, so only the weak priors move.  w_coef is solved
from raw = R w_coef.
"""
import itertools
import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize
from dgsn_jax import flat_loglike

GRID = dict(m_peak=(-0.5, 0.0, 0.5), x_s_tot=(-0.4, 0.0, 0.4), delta_t=(-3.0, 0.0, 3.0), x_p=(-3.0, 0.0, 3.0))


def shared(TD, p):
    """rot_xgq's globals (chart=None) from constrained p."""
    Kq, Kpsi = TD['Kq'], TD['Kpsi']; na, nb, nc = TD['Ka'] - 1, Kq - 1, TD['Kc']
    R = jnp.asarray(TD['R']); raw = R @ p['w_coef']
    z_a, b_til, z_c, d_til = raw[:na], raw[na:na + nb], raw[na + nb:na + nb + nc], raw[na + nb + nc:]
    at = jnp.zeros(Kq - 1).at[:na].set(z_a); ct = jnp.zeros(Kpsi).at[:nc].set(z_c)
    Gvq, Gse = jnp.asarray(TD['Gvq']), jnp.asarray(TD['Gse'])
    a = at / jnp.sqrt(at @ Gvq @ at); ce = ct / jnp.sqrt(ct @ Gse @ ct)
    return dict(raw=raw, a=a, b=b_til, ce=ce, d_til=d_til, na=na, nb=nb, nc=nc)


def make_scorer(TD, p):
    TDj = {k: (jnp.asarray(v) if isinstance(v, np.ndarray) else v) for k, v in TD.items()}
    S = shared(TD, p); a, b, ce, d_til = S['a'], S['b'], S['ce'], S['d_til']
    c0, d0, c, d = ce[0], d_til[0], ce[1:], d_til[1:]
    sb, zz, zo = p['sigma_b'], p['z_zp'], p['z_off']
    mu, s_psi, dsd = p['mu_delta'], p['s_psi'], TD['d_sd']

    def per_obj(y):
        m_peak, colr, x_s_tot, x_p, x_psi, dt = y
        ll = flat_loglike(TDj, m_peak, colr, x_s_tot, x_p, x_psi, dt, d0 + x_psi * c0, a, b, c, d, sb, zz, zo,
                          per_object=True)
        return ll - 0.5 * ((dt - mu) / dsd) ** 2 - 0.5 * (x_psi / s_psi) ** 2
    f = jax.jit(per_obj)
    vg = jax.jit(jax.value_and_grad(lambda y: -jnp.sum(per_obj(y))))
    return f, vg


def _opt(vg, y0, bnd, iters):
    Ns = y0.shape[1]
    r = minimize(lambda t: tuple(np.asarray(v, float) for v in vg(jnp.asarray(t.reshape(6, Ns)))),
                 np.asarray(y0, float).ravel(), jac=True, method='L-BFGS-B', bounds=bnd,
                 options=dict(maxiter=iters, maxcor=20))
    return r.x.reshape(6, Ns)


def screen(TD, logp, constrain, unconstrain, x, tol=1.0, iters=3000, grid=GRID, log=print):
    if TD.get('mix_eps', 0.0) <= 0:
        raise NotImplementedError('per-object likelihood needs the mixture likelihood (flat_loglike per_object)')
    p, _ = constrain(jnp.asarray(x)); Ns = TD['N_sn']
    sq = np.sqrt(TD['vhi'] - TD['vlo']); xs0 = float(p['b_0']) / sq; box = TD.get('xpsi_box', 20.0)
    f, vg = make_scorer(TD, p)
    y_cur = np.stack([np.asarray(p['m_peak']), np.asarray(p['c_bar'] + p['c_dev']), np.asarray(p['x_s'] + xs0),
                      np.asarray(p['x_p_dev']), np.asarray(p['x_psi_dev']), np.asarray(p['mu_delta'] + p['d_dev'])])
    # boxes kept 0.5 inside the sampler's (x_s, x_p +-20, x_psi +-box) so the recentred values stay inside
    bnd = ([(5.5, 29.5)] * Ns + [(None, None)] * Ns + [(xs0 - 19.0, xs0 + 19.0)] * Ns + [(-19.0, 19.0)] * Ns
           + [(-box + 1.0, box - 1.0)] * Ns + [(-25.0, 25.0)] * Ns)
    y0 = _opt(vg, y_cur, bnd, iters); s0 = np.asarray(f(jnp.asarray(y0)))
    best_y, best_s = y0.copy(), s0.copy(); best_k = np.full(Ns, -1)
    offs = list(itertools.product(grid['m_peak'], grid['x_s_tot'], grid['delta_t'], grid['x_p']))
    for k, (dm, dx, dt, dp) in enumerate(offs):
        if dm == 0 and dx == 0 and dt == 0 and dp == 0:
            continue
        yk = y_cur.copy(); yk[0] += dm; yk[1] -= 0.6 * dm; yk[2] += dx; yk[3] += dp; yk[5] += dt
        yk = np.clip(yk, [[b[0] if b[0] is not None else -np.inf] for b in bnd[::Ns]],
                     [[b[1] if b[1] is not None else np.inf] for b in bnd[::Ns]])
        yk = _opt(vg, yk, bnd, iters); sk = np.asarray(f(jnp.asarray(yk)))
        better = sk > best_s
        best_y[:, better] = yk[:, better]; best_s[better] = sk[better]; best_k[better] = k
    swap = best_s > s0 + tol
    y = np.where(swap[None, :], best_y, y0)
    nm = ('m_peak', 'colr', 'x_s_tot', 'x_p', 'x_psi', 'delta_t')
    for n in np.where(swap)[0]:
        log(f'screen: object {n + 1} start {offs[best_k[n]]} +{best_s[n] - s0[n]:.1f} nats ('
            + ', '.join(f'{k} {y0[i, n]:.2f}->{y[i, n]:.2f}' for i, k in enumerate(nm)) + ')')
    # move the means into shared parameters (likelihood unchanged; see module doc)
    S = shared(TD, p); raw = np.asarray(S['raw']).copy(); na, nb, nc = S['na'], S['nb'], S['nc']
    xpb, xqb = float(np.mean(y[3])), float(np.mean(y[4]))
    raw[na:na + nb] += xpb * np.asarray(S['a'])
    raw[na + nb + nc:] += xqb * np.asarray(S['ce'])
    q = {k: (np.asarray(v) if np.ndim(v) else float(v)) for k, v in p.items()}
    q['w_coef'] = np.linalg.solve(np.asarray(TD['R']), raw)
    q['m_peak'] = y[0]
    q['c_bar'] = float(np.mean(y[1])); q['c_dev'] = y[1] - q['c_bar']
    q['b_0'] = float(sq * np.mean(y[2])); q['x_s'] = y[2] - q['b_0'] / sq
    q['x_p_dev'] = y[3] - xpb; q['x_psi_dev'] = y[4] - xqb
    q['mu_delta'] = float(np.clip(np.mean(y[5]), -2.99, 2.99)); q['d_dev'] = y[5] - q['mu_delta']
    if abs(np.mean(y[5])) > 2.99:
        log(f'screen: mean delta_t {np.mean(y[5]):.2f} outside the mu_delta box; clipped (d_dev no longer sums to 0)')
    xn = jnp.asarray(unconstrain(TD, q))
    # self-check: the recentring must leave the summed per-object score unchanged (up to the s_psi prior's x_psi
    # term and the d_dev prior, which do not move the likelihood); compare likelihood-only sums
    pn, _ = constrain(xn); fn, _ = make_scorer(TD, pn)
    yn = np.stack([np.asarray(pn['m_peak']), np.asarray(pn['c_bar'] + pn['c_dev']),
                   np.asarray(pn['x_s'] + float(pn['b_0']) / sq), np.asarray(pn['x_p_dev']),
                   np.asarray(pn['x_psi_dev']), np.asarray(pn['mu_delta'] + pn['d_dev'])])
    pri = lambda yy, pp: -0.5 * ((yy[5] - float(pp['mu_delta'])) / TD['d_sd']) ** 2 - 0.5 * (yy[4] / float(pp['s_psi'])) ** 2
    l_old = float(np.sum(np.asarray(f(jnp.asarray(y))) - pri(y, p)))
    l_new = float(np.sum(np.asarray(fn(jnp.asarray(yn))) - pri(yn, pn)))
    log(f'screen: recentring check, summed likelihood {l_old:.4f} -> {l_new:.4f} (should agree)')
    log(f'screen: {int(swap.sum())} of {Ns} objects moved (gain {float(np.sum((best_s - s0)[swap])):.1f} nats at fixed '
        f'globals); lp {float(logp(jnp.asarray(x))):.1f} -> {float(logp(xn)):.1f}')
    return xn, swap
