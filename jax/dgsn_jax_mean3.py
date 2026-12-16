"""stan/rot_mean3.stan in JAX: every supernova on one mean curve, in (g, r)
or (g, r, i).  Unconstrained coordinates in Stan's order; gated against
CmdStan's log_prob by jax/check_mean3.py.

Parameters, in order: w (n_w; (b_til, d_til, e_til, c_bar, ci_bar, b_0,
mu_delta) = w0 + L w, with Ke terms of e_til if n_band = 3 and ci_bar if
N_i > 0; the bounds of c_bar (5), ci_bar (5), b_0 and mu_delta (3) a hard
box), m_peak (N_sn, (5, 30)), c_dev (stz N_sn), ci_dev (stz N_i), x_s (stz
N_sn), d_dev (stz N_sn), sigma_b (n_band, log), z_zp (N_grp), z_off (N_grp).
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
    Ke = int(d.get('Ke', d['Kpsi'])); ne = Ke if TD['n_band'] == 3 else 0
    nw = TD['Kq'] - 1 + TD['Kpsi'] + ne + (1 if TD['N_i'] > 0 else 0) + 3
    TD.update(Ke=Ke, n_w=nw, w0=np.asarray(d.get('w0', np.zeros(nw)), float).reshape(nw),
              L=np.asarray(d.get('L', np.eye(nw)), float).reshape(nw, nw), dt_cap=float(d.get('dt_cap', 10.0)))
    TD.update(rough_lam=float(d.get('rough_lam', 0.0)), rough_ord=int(d.get('rough_ord', 1)),
              d0_sd=float(d.get('d0_sd', 0.0)), lin_ext=int(d.get('lin_ext', 0)),
              chart_rot=int(d.get('chart_rot', 0)), Rchart=np.asarray(d.get('Rchart', np.eye(3)), float),
              mpk_sd=float(d.get('mpk_sd', 0.0)), bishop=int(d.get('bishop', 0)), bish_n=int(d.get('bish_n', 400)),
              tvec=int(d.get('tvec', 0)), tvec_a=float(d.get('tvec_a', d['delta'])),
              mu0=int(d.get('mu0', 0)), dev_sd=float(d.get('dev_sd', 1.0)), ci_sd=float(d.get('ci_sd', -1.0)))
    eu = TD['eu']; h = 0.5 * np.diff(eu); c = 0.5 * (eu[1:] + eu[:-1])
    TD['un'] = (c[:, None] + h[:, None] * TD['xg']).ravel()      # turning-basis quadrature nodes in u
    if TD['mpk_sd'] > 0:
        mb = np.asarray(d['m_bright'], float)
        TD['m_bright'] = np.where(np.isfinite(mb), mb, np.nanmedian(mb))
    TD['Grough'] = rough_gram(TD, TD['rough_ord']) if TD['rough_lam'] > 0 else np.zeros((TD['Kpsi'] - 1,) * 2)
    return TD


def rough_gram(TD, order=1, n=40001):
    """G with c' G c = int (d^order/du^order sum_k c_k Ptilde_k(u))^2 du over the turning basis's
    whole u range (2026-12-14 roughness prior).  Gram of the order-th u-derivative of the shifted,
    re-orthonormalised Legendre basis (Xu's columns), by finite differences on a fine grid."""
    from dgsn_jax import legendre_row
    u = np.linspace(TD['ulo'], TD['uhi'], n); du = u[1] - u[0]
    B = (legendre_row(u, TD['Kpsi'], TD['ulo'], TD['uhi'])[:, 1:] - TD['P0']) @ TD['T']
    for _ in range(order):
        B = np.gradient(B, du, axis=0)
    w = np.full(n, du); w[0] = w[-1] = du / 2
    return (B * w[:, None]).T @ B


def wslices(TD):
    """(name, start, stop) of each shared parameter inside w0 + L w."""
    ne = TD['Ke'] if TD['n_band'] == 3 else 0; nci = 1 if TD['N_i'] > 0 else 0
    out, o = [], 0
    for k, n in (('b_til', TD['Kq'] - 1), ('d_til', TD['Kpsi']), ('e_til', ne), ('c_bar', 1), ('ci_bar', nci),
                 ('b_0', 1), ('mu_delta', 1)):
        out.append((k, o, o + n)); o += n
    return out


def layout(TD):
    Kq, Kpsi, Ns = TD['Kq'], TD['Kpsi'], TD['N_sn']
    Ni = TD['N_i']
    ng = TD.get('N_grp', 0)
    return [('w', TD['n_w']), ('m_peak', Ns), ('c_dev', Ns - 1), ('ci_dev', max(Ni - 1, 0)), ('x_s', Ns - 1),
            ('d_dev', Ns - 1), ('sigma_b', TD['n_band']), ('z_zp', ng), ('z_off', ng)]


def tvec_T(TD, u, P, Q):
    """Pole-free tangent with g maximum at s = 0 by construction (2026-12-15): T = v / |v|,
    v = (s / sqrt(s^2 + a^2), P(u), Q(u)), s = delta sinh u.  The g component has the sign of s, so
    the g magnitude falls for s < 0 and rises for s > 0: one turning point, a maximum, at s = 0.
    No angles, so no pole; singular only where v = 0 (s = 0 and P(0) = Q(0) = 0)."""
    s = TD['delta'] * jnp.sinh(u)
    vg = s / jnp.sqrt(s * s + TD['tvec_a'] ** 2)
    n = jnp.sqrt(vg * vg + P * P + Q * Q)
    return vg / n, P / n, Q / n


def curve3_prefix(TD, d, d0, e, e0):
    if TD.get('tvec', 0):
        P = d0 + TD['Xu'] @ d; Q = e0 + TD['Xu'] @ e
        tx, ty, tz = tvec_T(TD, jnp.asarray(TD['un']), P, Q)
        m, J = TD['m'], TD['J']; w = TD['jacw_u']
        return prefix(tx * w, m, J), prefix(ty * w, m, J), prefix(tz * w, m, J)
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
        e0 = p['e_til'][0]
        e = jnp.concatenate([p['e_til'][1:], jnp.zeros(TD['Kpsi'] - TD['Ke'])])
    else:
        e0, e = 0.0, jnp.zeros(TD['Kpsi'] - 1)
    Cv = prefix(jnp.exp(TD['Xv'] @ b) * TD['jacw_v'], TD['m'], TD['J'])
    BISH = TD['n_band'] == 3 and TD.get('bishop', 0)
    if not BISH:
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
    if BISH:   # pole-free frame (jax/bishop.py, 2026-12-14): no angles, no chart
        import bishop
        tab = bishop.curve(TD, Td, Te, d0, e0)
        G = bishop.at(TD, tab, s_hat); gx, gy, gz = G[:, 0], G[:, 1], G[:, 2]
        if TD.get('lin_ext', 0):
            Te_ = bishop.tangent_at(TD, tab, s_hat); rr = s - s_hat
            gx, gy, gz = gx + rr * Te_[:, 0], gy + rr * Te_[:, 1], gz + rr * Te_[:, 2]
        band = TD['band']
        mag = jnp.where(band == 1, gx + p['m_peak'][i],
                        jnp.where(band == 2, gy + p['m_peak'][i] - p['colr'][i],
                                  gz + p['m_peak'][i] - p['colr'][i] - p['cri'][i]))
        return mag, lw, s, p_hat
    if TD.get('tvec', 0):   # pole-free tangent, g max at s = 0 by construction (2026-12-15)
        offp = d0 - TD['P0'] @ Td; offt = e0 - TD['P0'] @ Te
        u = jnp.arcsinh(s_hat / TD['delta']); q = panel(u, TD['eu']); eu0 = TD['eu'][q]
        hw = 0.5 * (u - eu0); Un = 0.5 * (u + eu0)[:, None] + hw[:, None] * xg
        jc = jnp.cosh(Un) * wg; sw = hw * TD['delta']
        tx, ty, tz = tvec_T(TD, Un, offp + leg_series(Un, Td, TD['ulo'], TD['uhi']),
                            offt + leg_series(Un, Te, TD['ulo'], TD['uhi']))
        gx = Cx[q] + (jc * tx).sum(1) * sw; gy = Cy[q] + (jc * ty).sum(1) * sw; gz = Cz[q] + (jc * tz).sum(1) * sw
        if TD.get('lin_ext', 0):
            ue = jnp.arcsinh(s_hat / TD['delta']); rr = s - s_hat
            ex, ey, ez = tvec_T(TD, ue, offp + leg_series(ue, Td, TD['ulo'], TD['uhi']),
                                offt + leg_series(ue, Te, TD['ulo'], TD['uhi']))
            gx, gy, gz = gx + rr * ex, gy + rr * ey, gz + rr * ez
        band = TD['band']
        mag = jnp.where(band == 1, gx + p['m_peak'][i],
                        jnp.where(band == 2, gy + p['m_peak'][i] - p['colr'][i],
                                  gz + p['m_peak'][i] - p['colr'][i] - p['cri'][i]))
        return mag, lw, s, p_hat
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
    if TD.get('lin_ext', 0):   # straight continuation past the turning range (2026-12-14): epochs at s outside
        # [smin, smax] sit on the end tangent, C(s_hat) + (s - s_hat) T(s_hat), instead of all on the end point
        ue = jnp.arcsinh(s_hat / TD['delta']); rr = s - s_hat
        pe = offp + leg_series(ue, Td, TD['ulo'], TD['uhi'])
        te = offt + leg_series(ue, Te, TD['ulo'], TD['uhi']) if TD['n_band'] == 3 else 0.0 * pe
        gx = gx + rr * jnp.cos(te) * jnp.cos(pe); gy = gy + rr * jnp.cos(te) * jnp.sin(pe); gz = gz + rr * jnp.sin(te)
    if TD['n_band'] == 3 and TD.get('chart_rot', 0):   # chart frame -> (g, r, i) (2026-12-14): pole off the curve
        Rc = TD['Rchart']
        gx, gy, gz = (Rc[0, 0] * gx + Rc[0, 1] * gy + Rc[0, 2] * gz, Rc[1, 0] * gx + Rc[1, 1] * gy + Rc[1, 2] * gz,
                      Rc[2, 0] * gx + Rc[2, 1] * gy + Rc[2, 2] * gz)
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
    WS = wslices(TD)
    has_i = jnp.asarray(TD['i_index'] > 0); ii = jnp.asarray(np.maximum(TD['i_index'] - 1, 0))

    def constrain(th):
        P = {k: th[offs[j]:offs[j + 1]] for j, (k, _) in enumerate(sizes)}
        lj = 0.0; out = {}
        for k in ('z_zp', 'z_off'): out[k] = P[k]
        gw = TDj['w0'] + TDj['L'] @ P['w']
        for k, a, b in WS: out[k] = gw[a:b]
        for k in ('c_bar', 'b_0', 'mu_delta'): out[k] = out[k][0]
        x, j = lub(P['m_peak'], 5.0, 30.0); out['m_peak'] = x; lj += j.sum()
        if Ni > 0: out['ci_dev'] = stz(P['ci_dev'])
        out['sigma_b'] = jnp.exp(P['sigma_b']); lj += P['sigma_b'].sum()
        for k in ('c_dev', 'x_s', 'd_dev'): out[k] = stz(P[k])
        # mu0 = 1 (2026-12-15): time origin at the sample-mean catalogue t0, mean delta_t = 0 exactly
        # (d_dev sums to zero); mu_delta is then decoupled and only samples its N(0, d_sd) prior
        out['delta_t'] = (0.0 if TD.get('mu0', 0) else out['mu_delta']) + out['d_dev']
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

    Gr = jnp.asarray(TD['Grough']); lam = TD['rough_lam']

    def rough_prior(p):
        """-lam/2 [d' G d + e' G e]: roughness of Psi_0 and Theta_0 in u, constants excluded."""
        if lam <= 0:
            return 0.0
        d = p['d_til'][1:]; r = d @ Gr @ d
        if TD['n_band'] == 3 and TD['Ke'] > 1:
            e = jnp.concatenate([p['e_til'][1:], jnp.zeros(TD['Kpsi'] - TD['Ke'])]); r = r + e @ Gr @ e
        return -0.5 * lam * r

    def logp(th):
        p, lj = constrain(th)
        lp = lj
        lp += -0.5 * jnp.sum((p['sigma_b'] / 0.1) ** 2)          # constants dropped, as Stan's ~ drops them
        lp += -0.5 * jnp.sum((p['d_dev'] / TD['d_sd']) ** 2)
        lp += -0.5 * (p['mu_delta'] / TD['d_sd']) ** 2
        if TD['dev_sd'] > 0:   # weak priors, rot_mean3.stan; dev_sd = 0 switches them off (2026-12-16)
            lp += -0.5 / TD['dev_sd'] ** 2 * (jnp.sum(p['x_s'] ** 2) + jnp.sum(p['c_dev'] ** 2))
        csd = TD['dev_sd'] if TD['ci_sd'] < 0 else TD['ci_sd']   # ci_sd < 0: dev_sd's value; 0 = off (common recipe)
        if Ni > 1 and csd > 0: lp += -0.5 / csd ** 2 * jnp.sum(p['ci_dev'] ** 2)
        lp += -0.5 * jnp.sum(p['z_zp'] ** 2) - 0.5 * jnp.sum(p['z_off'] ** 2)
        lp += rough_prior(p)
        if TD['mpk_sd'] > 0:  # m_peak ~ N(m_bright, mpk_sd): no 'gave up' plateau at m_peak -> 30 (2026-12-14)
            lp += -0.5 * jnp.sum(((p['m_peak'] - TDj['m_bright']) / TD['mpk_sd']) ** 2)
        if TD['d0_sd'] > 0:   # anchor at g max: psi(0) = -pi/2 + d0 held near -pi/2 (2026-12-14)
            lp += -0.5 * (p['d_til'][0] / TD['d0_sd']) ** 2
        oob = ((jnp.abs(p['c_bar']) > 5)
               | (p['b_0'] < -20 * sq) | (p['b_0'] > 10 * sq) | jnp.any(jnp.abs(p['delta_t']) > TD['dt_cap']))
        if Ni > 0: oob = oob | (jnp.abs(p['ci_bar'][0]) > 5)
        return jnp.where(oob, -jnp.inf, lp + jnp.sum(loglike_terms(p)))

    def per_object_ll(th):
        p, _ = constrain(th)
        return jax.ops.segment_sum(loglike_terms(p), TDj['sn_id'], num_segments=Ns)
    logp.loglike_terms = loglike_terms   # jax/obj_screen.py rebuilds per-object scores from constrained values
    return logp, constrain, dim, per_object_ll


def unconstrain(TD, p):
    sq = np.sqrt(TD['vhi'] - TD['vlo'])
    logit = lambda x, lo, hi: np.log((np.asarray(x, float) - lo) / (hi - np.asarray(x, float)))
    c = lambda v: np.asarray(v, float) - np.mean(v)
    gw = global_vector(TD, p)
    out = [np.linalg.solve(TD['L'], gw - TD['w0']), logit(p['m_peak'], 5.0, 30.0), stz_free(c(p['c_dev']))]
    if TD['N_i'] > 0:
        out += [stz_free(c(p['ci_dev'])) if TD['N_i'] > 1 else []]
    out += [stz_free(c(p['x_s'])), stz_free(c(p['d_dev'])),
            np.log(np.asarray(p['sigma_b'], float)),
            p.get('z_zp', np.zeros(TD.get('N_grp', 0))), p.get('z_off', np.zeros(TD.get('N_grp', 0)))]
    return np.concatenate([np.atleast_1d(np.asarray(o, float)) for o in out])


def global_vector(TD, p):
    """(b_til, d_til, e_til[:Ke], c_bar, ci_bar, b_0, mu_delta) from constrained values, as w0 + L w orders them."""
    parts = []
    for k, a, b in wslices(TD):
        v = np.atleast_1d(np.asarray(p.get(k, []), float)).ravel()
        parts.append(v[:b - a])
    return np.concatenate(parts)


NAMES = ('b_til', 'd_til', 'e_til', 'm_peak', 'c_bar', 'c_dev', 'ci_bar', 'ci_dev', 'b_0', 'x_s', 'mu_delta',
         'd_dev', 'sigma_b', 'z_zp', 'z_off')
