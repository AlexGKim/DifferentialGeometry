"""stan/rot_mean3.stan in JAX: every supernova on one mean curve, in (g, r)
or (g, r, i).  Unconstrained coordinates in Stan's order; gated against
CmdStan's log_prob by jax/check_mean3.py.

Parameters, in order: b_til (Kq-1), d_til (Kpsi), e_til (Kpsi if n_band = 3),
m_peak (N_sn, (5, 30)), c_bar ((-5, 5)), c_dev (stz N_sn), ci_bar ((-5, 5), if
N_i > 0), ci_dev (stz N_i), b_0, x_s (stz N_sn), mu_delta ((-3, 3)), d_dev
(stz N_sn), sigma_b (n_band, log), z_zp (N_grp), z_off (N_grp).
"""
import numpy as np
import jax
import jax.numpy as jnp
from dgsn_jax import build as build_xgq, stz, lub, stz_free, prefix, panel, leg_series, clamp01, log_taper

jax.config.update("jax_enable_x64", True)


def build(d):
    """Transformed data: rot_xgq's (with dummy mode keys, unused) plus n_band, N_i, i_index."""
    dd = dict(d)
    dd.setdefault('Ka', d['Kq']); dd.setdefault('Kc', d['Kpsi'])
    dd.setdefault('R', np.eye(1).tolist())
    TD = build_xgq(dd)
    TD.update(n_band=int(d['n_band']), N_i=int(d['N_i']), i_index=np.asarray(d['i_index'], int),
              band=np.asarray(d['band'], int))
    return TD


def layout(TD):
    Kq, Kpsi, Ns = TD['Kq'], TD['Kpsi'], TD['N_sn']
    ne = Kpsi if TD['n_band'] == 3 else 0
    Ni = TD['N_i']; nci = 1 if Ni > 0 else 0
    ng = TD.get('N_grp', 0)
    return [('b_til', Kq - 1), ('d_til', Kpsi), ('e_til', ne), ('m_peak', Ns), ('c_bar', 1), ('c_dev', Ns - 1),
            ('ci_bar', nci), ('ci_dev', max(Ni - 1, 0)), ('b_0', 1), ('x_s', Ns - 1), ('mu_delta', 1),
            ('d_dev', Ns - 1), ('sigma_b', TD['n_band']), ('z_zp', ng), ('z_off', ng)]


def curve3_prefix(TD, d, d0, e, e0):
    psi = -jnp.pi / 2 + d0 + TD['Xu'] @ d
    th = e0 + TD['Xu'] @ e
    m, J = TD['m'], TD['J']; w = TD['jacw_u']
    return (prefix(jnp.cos(th) * jnp.cos(psi) * w, m, J), prefix(jnp.cos(th) * jnp.sin(psi) * w, m, J),
            prefix(jnp.sin(th) * w, m, J))


def forward(TD, p, flat_eval=None):
    """Model magnitudes and log taper weights at every epoch (flat order), from constrained p."""
    xg, wg = TD['xg'], TD['wg']
    b, d_til = p['b_til'], p['d_til']
    d0, d = d_til[0], d_til[1:]
    if TD['n_band'] == 3:
        e0, e = p['e_til'][0], p['e_til'][1:]
    else:
        e0, e = 0.0, jnp.zeros(TD['Kpsi'] - 1)
    Cv = prefix(jnp.exp(TD['Xv'] @ b) * TD['jacw_v'], TD['m'], TD['J'])
    Cx, Cy, Cz = curve3_prefix(TD, d, d0, e, e0)
    x_s_a = p['x_s_tot'] - TD['anchor'] @ b
    i = TD['sn_id']
    pmin, pmax = TD['pmin'], TD['pmax']
    w = ((TD['fdt'] - p['delta_t'][i]) / (1 + TD['z'][i]) - pmin) / (pmax - pmin)
    p_hat = pmin + (pmax - pmin) * clamp01(w, TD['eps'])
    lw = log_taper(w, TD['eps_t'])
    v = jnp.arcsinh(p_hat / TD['delta_p']); q = panel(v, TD['ev']); ev0 = TD['ev'][q]
    hw = 0.5 * (v - ev0); Vn = 0.5 * (v + ev0)[:, None] + hw[:, None] * xg
    part = (jnp.exp(leg_series(Vn, b, TD['vlo'], TD['vhi'])) * jnp.cosh(Vn) * wg).sum(1) * TD['delta_p'] * hw
    s = jnp.exp(x_s_a[i]) * (Cv[q] + part)
    smin, smax = TD['smin'], TD['smax']
    s_hat = smin + (smax - smin) * clamp01((s - smin) / (smax - smin), TD['eps_s'])
    Td, Te = TD['T'] @ d, TD['T'] @ e
    offp = -jnp.pi / 2 + d0 - TD['P0'] @ Td; offt = e0 - TD['P0'] @ Te
    u = jnp.arcsinh(s_hat / TD['delta']); q = panel(u, TD['eu']); eu0 = TD['eu'][q]
    hw = 0.5 * (u - eu0); Un = 0.5 * (u + eu0)[:, None] + hw[:, None] * xg
    ps = offp + leg_series(Un, Td, TD['ulo'], TD['uhi'])
    jc = jnp.cosh(Un) * wg; sw = hw * TD['delta']
    if TD['n_band'] == 3:
        ts = offt + leg_series(Un, Te, TD['ulo'], TD['uhi'])
        gx = Cx[q] + (jc * jnp.cos(ts) * jnp.cos(ps)).sum(1) * sw
        gy = Cy[q] + (jc * jnp.cos(ts) * jnp.sin(ps)).sum(1) * sw
        gz = Cz[q] + (jc * jnp.sin(ts)).sum(1) * sw
    else:   # th = 0 exactly: cos th = 1 and sin th = 0, so this is the same arithmetic minus the th series
        gx = Cx[q] + (jc * jnp.cos(ps)).sum(1) * sw
        gy = Cy[q] + (jc * jnp.sin(ps)).sum(1) * sw
        gz = jnp.zeros_like(gx)
    band = TD['band']
    mag = jnp.where(band == 1, gx + p['m_peak'][i],
                    jnp.where(band == 2, gy + p['m_peak'][i] - p['colr'][i],
                              gz + p['m_peak'][i] - p['colr'][i] - p['cri'][i]))
    return mag, lw, s, p_hat


def make_logp(TD):
    sizes = layout(TD)
    offs = np.cumsum([0] + [n for _, n in sizes]); dim = int(offs[-1])
    TDj = {k: (jnp.asarray(v) if isinstance(v, np.ndarray) else v) for k, v in TD.items()}
    sq = np.sqrt(TD['vhi'] - TD['vlo'])
    Ns, Ni = TD['N_sn'], TD['N_i']
    has_i = jnp.asarray(TD['i_index'] > 0); ii = jnp.asarray(np.maximum(TD['i_index'] - 1, 0))

    def constrain(th):
        P = {k: th[offs[j]:offs[j + 1]] for j, (k, _) in enumerate(sizes)}
        lj = 0.0; out = {}
        for k in ('b_til', 'd_til', 'e_til', 'z_zp', 'z_off'): out[k] = P[k]
        x, j = lub(P['m_peak'], 5.0, 30.0); out['m_peak'] = x; lj += j.sum()
        x, j = lub(P['c_bar'][0], -5.0, 5.0); out['c_bar'] = x; lj += j
        if Ni > 0:
            x, j = lub(P['ci_bar'], -5.0, 5.0); out['ci_bar'] = x; lj += j.sum()
            out['ci_dev'] = stz(P['ci_dev'])
        x, j = lub(P['b_0'][0], -20 * sq, 10 * sq); out['b_0'] = x; lj += j
        x, j = lub(P['mu_delta'][0], -3.0, 3.0); out['mu_delta'] = x; lj += j
        out['sigma_b'] = jnp.exp(P['sigma_b']); lj += P['sigma_b'].sum()
        for k in ('c_dev', 'x_s', 'd_dev'): out[k] = stz(P[k])
        out['delta_t'] = out['mu_delta'] + out['d_dev']
        out['x_s_tot'] = out['x_s'] + out['b_0'] / sq
        out['colr'] = out['c_bar'] + out['c_dev']
        out['cri'] = (jnp.where(has_i, out['ci_bar'][0] + out['ci_dev'][ii], 0.0) if Ni > 0 else jnp.zeros(Ns))
        return out, lj

    def loglike_terms(p):
        mag, lw, _, _ = forward(TDj, p)
        fhat = jnp.exp(-0.4 * jnp.log(10.0) * (mag - TD['zp']))
        if TD.get('N_grp', 0) > 0:
            bi, gi, on = TDj['fbidx'], TDj['fgi'], TDj['fgon']
            fhat = jnp.where(on, (1 + TDj['zp_sd'][bi] * p['z_zp'][gi]) * fhat + TDj['off_sd'][bi] * p['z_off'][gi], fhat)
        f = TDj['ff']; sfr = 0.4 * np.log(10) * p['sigma_b'][TDj['fbidx']]
        V = TDj['fsig'] ** 2 + (sfr * f) ** 2
        r2 = (f - fhat) ** 2 / V
        e, k = TD['mix_eps'], TD['mix_k']
        if e > 0:
            ll = jnp.logaddexp(jnp.log1p(-e) - 0.5 * r2, jnp.log(e) - jnp.log(k) - 0.5 * r2 / k ** 2) - 0.5 * jnp.log(V)
        else:
            ll = -0.5 * (r2 + jnp.log(V))
        return jnp.exp(lw) * ll

    def logp(th):
        p, lj = constrain(th)
        lp = lj
        lp += -0.5 * jnp.sum((p['sigma_b'] / 0.1) ** 2)          # constants dropped, as Stan's ~ drops them
        lp += -0.5 * jnp.sum((p['d_dev'] / TD['d_sd']) ** 2)
        lp += -0.5 * jnp.sum(p['z_zp'] ** 2) - 0.5 * jnp.sum(p['z_off'] ** 2)
        oob = jnp.any(jnp.abs(p['x_s']) > 20)
        return jnp.where(oob, -jnp.inf, lp + jnp.sum(loglike_terms(p)))

    def per_object_ll(th):
        p, _ = constrain(th)
        return jax.ops.segment_sum(loglike_terms(p), TDj['sn_id'], num_segments=Ns)
    return logp, constrain, dim, per_object_ll


def unconstrain(TD, p):
    sq = np.sqrt(TD['vhi'] - TD['vlo'])
    logit = lambda x, lo, hi: np.log((np.asarray(x, float) - lo) / (hi - np.asarray(x, float)))
    c = lambda v: np.asarray(v, float) - np.mean(v)
    out = [p['b_til'], p['d_til'], p.get('e_til', []) if TD['n_band'] == 3 else [],
           logit(p['m_peak'], 5.0, 30.0), [logit(float(np.squeeze(p['c_bar'])), -5.0, 5.0)], stz_free(c(p['c_dev']))]
    if TD['N_i'] > 0:
        out += [np.atleast_1d(logit(np.atleast_1d(p['ci_bar']), -5.0, 5.0)),
                stz_free(c(p['ci_dev'])) if TD['N_i'] > 1 else []]
    out += [[logit(float(np.squeeze(p['b_0'])), -20 * sq, 10 * sq)], stz_free(c(p['x_s'])),
            [logit(float(np.squeeze(p['mu_delta'])), -3.0, 3.0)], stz_free(c(p['d_dev'])),
            np.log(np.asarray(p['sigma_b'], float)),
            p.get('z_zp', np.zeros(TD.get('N_grp', 0))), p.get('z_off', np.zeros(TD.get('N_grp', 0)))]
    return np.concatenate([np.atleast_1d(np.asarray(o, float)) for o in out])


NAMES = ('b_til', 'd_til', 'e_til', 'm_peak', 'c_bar', 'c_dev', 'ci_bar', 'ci_dev', 'b_0', 'x_s', 'mu_delta',
         'd_dev', 'sigma_b', 'z_zp', 'z_off')
