"""Per-object start screen for rot_mean3 (2026-12-14, Alex chose this over tempering and a data cut).

With the shared parameters held where they are, the objects' log densities
separate: object n's likelihood depends only on its own (m_peak, colr, x_s_tot,
delta_t) and per-chip terms, and its prior terms are its own.  So one bounded
L-BFGS over all objects' locals at once optimises every object independently.
The screen runs that optimisation from each point of a fixed grid of offsets
(the same grid for every object), scores each object at each end point, and
keeps, per object, the best end point if it beats the object's own optimised
current state by more than ``tol`` nats.  Per-chip terms and sigma_b stay fixed.

After the swap the means of colr, x_s and delta_t are moved into c_bar, b_0 and
mu_delta, which leaves every object's (colr, x_s_tot, delta_t), and so the
likelihood, unchanged; only the weak priors on the deviations move.

The grid targets the traps seen at 73 objects: a brighter, bluer peak state
(no epochs near peak), x_s off by ~0.3, and delta_t off by a few days.
"""
import itertools
import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize

GRID = dict(m_peak=(-0.5, 0.0, 0.5), x_s_tot=(-0.4, 0.0, 0.4), delta_t=(-3.0, 0.0, 3.0))


def make_scorer(TD, logp):
    LT = logp.loglike_terms
    sid = jnp.asarray(TD['sn_id']); Ns = TD['N_sn']
    sq = np.sqrt(TD['vhi'] - TD['vlo'])
    mb = jnp.asarray(TD['m_bright']) if TD['mpk_sd'] > 0 else None

    def per_obj(y, base):
        """y = (4, Ns): m_peak, colr, x_s_tot, delta_t.  Per-object log density at fixed shared values."""
        p = dict(base); p['m_peak'], p['colr'], p['x_s_tot'], p['delta_t'] = y[0], y[1], y[2], y[3]
        ll = jax.ops.segment_sum(LT(p), sid, num_segments=Ns)
        ll += -0.5 * ((y[2] - base['b_0'] / sq) ** 2 + (y[1] - base['c_bar']) ** 2
                      + ((y[3] - base['mu_delta']) / TD['d_sd']) ** 2)
        if mb is not None:
            ll += -0.5 * ((y[0] - mb) / TD['mpk_sd']) ** 2
        return ll
    f = jax.jit(per_obj)
    vg = jax.jit(jax.value_and_grad(lambda y, b: -jnp.sum(per_obj(y, b))))
    return f, vg


def _opt(vg, y0, base, iters):
    Ns = y0.shape[1]
    bnd = [(5.5, 29.5)] * Ns + [(None, None)] * (2 * Ns) + [(-25.0, 25.0)] * Ns
    r = minimize(lambda t: tuple(np.asarray(v, float) for v in vg(jnp.asarray(t.reshape(4, Ns)), base)),
                 np.asarray(y0).ravel(), jac=True, method='L-BFGS-B', bounds=bnd,
                 options=dict(maxiter=iters, maxcor=20))
    return r.x.reshape(4, Ns)


def screen(TD, logp, constrain, unconstrain, x, tol=1.0, iters=3000, grid=GRID, log=print):
    p, _ = constrain(jnp.asarray(x))
    base = {k: v for k, v in p.items()}
    f, vg = make_scorer(TD, logp)
    y_cur = jnp.stack([p['m_peak'], p['colr'], p['x_s_tot'], p['delta_t']])
    Ns = TD['N_sn']
    y0 = _opt(vg, y_cur, base, iters); s0 = np.asarray(f(jnp.asarray(y0), base))
    best_y, best_s = y0.copy(), s0.copy(); best_k = np.full(Ns, -1)
    offs = list(itertools.product(grid['m_peak'], grid['x_s_tot'], grid['delta_t']))
    for k, (dm, dx, dt) in enumerate(offs):
        if dm == 0 and dx == 0 and dt == 0:
            continue
        yk = np.asarray(y_cur).copy(); yk[0] += dm; yk[1] -= 0.6 * dm; yk[2] += dx; yk[3] += dt
        yk = _opt(vg, yk, base, iters); sk = np.asarray(f(jnp.asarray(yk), base))
        better = sk > best_s
        best_y[:, better] = yk[:, better]; best_s[better] = sk[better]; best_k[better] = k
    swap = best_s > s0 + tol
    y = np.where(swap[None, :], best_y, y0)
    for n in np.where(swap)[0]:
        log(f'screen: object {n + 1} start {offs[best_k[n]]} +{best_s[n] - s0[n]:.1f} nats '
            f'(m_peak {float(y0[0, n]):.2f}->{y[0, n]:.2f}, colr {float(y0[1, n]):.2f}->{y[1, n]:.2f}, '
            f'x_s_tot {float(y0[2, n]):.2f}->{y[2, n]:.2f}, delta_t {float(y0[3, n]):.2f}->{y[3, n]:.2f})')
    sq = np.sqrt(TD['vhi'] - TD['vlo'])
    q = {k: (np.asarray(v) if np.ndim(v) else float(v)) for k, v in p.items()}
    q['m_peak'] = y[0]
    q['c_bar'] = float(np.mean(y[1])); q['c_dev'] = y[1] - q['c_bar']
    q['b_0'] = float(sq * np.mean(y[2])); q['x_s'] = y[2] - q['b_0'] / sq
    q['mu_delta'] = float(np.mean(y[3])); q['d_dev'] = y[3] - q['mu_delta']
    xn = jnp.asarray(unconstrain(TD, q))
    log(f'screen: {int(swap.sum())} of {Ns} objects moved; lp {float(logp(jnp.asarray(x))):.1f} -> {float(logp(xn)):.1f}')
    return xn, swap
