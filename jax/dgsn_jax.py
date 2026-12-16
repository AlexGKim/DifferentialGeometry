"""rot_xgq's log density in JAX: a line-by-line port of stan/rot_xgq.stan's
transformed data, parameter transforms, model block and forward map, for
benchmarking only.  Checked against BridgeStan at stored draws."""
import json, numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

# ---------------- transformed data (numpy, float64) ----------------
def legendre_row(x, n, lo, hi):
    x = np.asarray(x, float); t = 2 * (x - lo) / (hi - lo) - 1
    P = np.zeros(x.shape + (n,)); P[..., 0] = 1
    if n > 1: P[..., 1] = t
    for k in range(2, n):  # stan k = 2..n-1 fills P[k+1] (1-based) = index k
        P[..., k] = ((2 * k - 1) * t * P[..., k - 1] - (k - 1) * P[..., k - 2]) / k
    return P * np.sqrt((2 * np.arange(1, n + 1) - 1) / (hi - lo))

def grid_edges(lo, hi, m):
    return np.concatenate([lo * (m - np.arange(m + 1)) / m, (hi * np.arange(m + 1) / m)[1:]])

def build(d):
    D = dict(d)
    for k in ['xg', 'wg', 'dt', 'f', 'sig_f', 'z']: D[k] = np.asarray(d[k], float)
    Kq, Kpsi, m, J = d['Kq'], d['Kpsi'], d['m'], d['J']
    xg, wg = D['xg'], D['wg']
    vlo, vhi = np.arcsinh(d['pmin'] / d['delta_p']), np.arcsinh(d['pmax'] / d['delta_p'])
    ulo, uhi = np.arcsinh(d['smin'] / d['delta']), np.arcsinh(d['smax'] / d['delta'])
    ev, eu = grid_edges(vlo, vhi, m), grid_edges(ulo, uhi, m)
    def nodes(e): h = 0.5 * np.diff(e); c = 0.5 * (e[1:] + e[:-1]); return (c[:, None] + h[:, None] * xg).ravel(), (h[:, None] * wg).ravel()
    vn, wv = nodes(ev); un, wu = nodes(eu)
    jacw_v = wv * d['delta_p'] * np.cosh(vn); jacw_u = wu * d['delta'] * np.cosh(un)
    P0 = legendre_row(0.0, Kpsi, ulo, uhi)[1:]
    G = np.eye(Kpsi - 1) + (uhi - ulo) * np.outer(P0, P0)
    Rc = np.linalg.cholesky(G); T = np.linalg.inv(Rc).T  # mdivide_left_tri_low(R, I)'
    P0v = legendre_row(0.0, Kq, vlo, vhi)[1:]
    Xv = legendre_row(vn, Kq, vlo, vhi)[:, 1:]
    Xu = (legendre_row(un, Kpsi, ulo, uhi)[:, 1:] - P0) @ T
    gulo, guhi = np.arcsinh(d['gsmin'] / d['delta']), np.arcsinh(d['gsmax'] / d['delta'])
    # turning_gram_ext, m = 200
    eg = grid_edges(gulo, guhi, 200); h = 0.5 * np.diff(eg); c = 0.5 * (eg[1:] + eg[:-1])
    uu = (c[:, None] + h[:, None] * xg).ravel(); ww = (h[:, None] * wg).ravel() * d['delta'] * np.cosh(uu)
    re = np.concatenate([np.ones((len(uu), 1)), (legendre_row(uu, Kpsi, ulo, uhi)[:, 1:] - P0) @ T], 1)
    Gse = (re * ww[:, None]).T @ re
    # v_ep0 and Qbar
    st, sp = np.asarray(d['start']) - 1, np.asarray(d['stop'])
    pmin, pmax, eps = d['pmin'], d['pmax'], d['eps']
    def sp_(x, e): z = x / e; return e * (np.maximum(z, 0) + np.log1p(np.exp(-np.abs(z))))
    clamp01 = lambda w, e: sp_(w, e) - sp_(w - 1, e)
    zep = np.concatenate([np.full(b - a, D['z'][n]) for n, (a, b) in enumerate(zip(st, sp))])
    wph = (D['dt'] / (1 + zep) - pmin) / (pmax - pmin)
    v_ep0 = np.arcsinh((pmin + (pmax - pmin) * clamp01(wph, eps)) / d['delta_p'])
    npan = d['qbar_npan']; acc = np.zeros(Kq - 1)
    for v in v_ep0:
        num = np.zeros(Kq - 1); den = 0.0
        for q in range(1, npan + 1):
            a0, a1 = v * (q - 1.0) / npan, v * q / npan
            vj = 0.5 * (a1 + a0) + 0.5 * (a1 - a0) * xg; wj = 0.5 * (a1 - a0) * wg
            cw = np.cosh(vj)
            num += ((wj * cw)[:, None] * (legendre_row(vj, Kq, vlo, vhi)[:, 1:] - P0v)).sum(0); den += (wj * cw).sum()
        acc += 0 if abs(den) < 1e-12 else num / den
    Qbar = acc / len(v_ep0) if d['qbar_on'] == 1 else np.zeros(Kq - 1)
    anchor = P0v + Qbar
    # traversal_gram_shift(..., 4)
    Gvq = np.zeros((Kq - 1, Kq - 1))
    for q in range(1, 5):
        a0 = vlo + (vhi - vlo) * (q - 1.0) / 4; a1 = vlo + (vhi - vlo) * q / 4
        vj = 0.5 * (a1 + a0) + 0.5 * (a1 - a0) * xg; wj = 0.5 * (a1 - a0) * wg
        r = legendre_row(vj, Kq, vlo, vhi)[:, 1:] - anchor
        Gvq += (r * wj[:, None]).T @ r
    # padded epochs
    N_sn = d['N_sn']; L = sp - st; Nmax = L.max()
    idx = np.zeros((N_sn, Nmax), int); mask = np.zeros((N_sn, Nmax), bool)
    for n in range(N_sn): idx[n, :L[n]] = np.arange(st[n], sp[n]); idx[n, L[n]:] = st[n]; mask[n, :L[n]] = True
    band = np.asarray(d['band'])
    sn_id = np.concatenate([np.full(b - a, n) for n, (a, b) in enumerate(zip(st, sp))])
    T_ = dict(Kq=Kq, Kpsi=Kpsi, m=m, J=J, xg=xg, wg=wg, vlo=vlo, vhi=vhi, ulo=ulo, uhi=uhi, ev=ev, eu=eu,
              jacw_v=jacw_v, jacw_u=jacw_u, P0=P0, T=T, Xv=Xv, Xu=Xu, Gse=Gse, Gvq=Gvq, anchor=anchor,
              R=np.asarray(d['R'], float), N_sn=N_sn, mask=mask,
              dt=D['dt'][idx], f=D['f'][idx], sig_f=D['sig_f'][idx], isg=(band[idx] == 1), bidx=band[idx] - 1,
              sn_id=sn_id, fdt=D['dt'], ff=D['f'], fsig=D['sig_f'], fisg=(band == 1), fbidx=band - 1,
              z=D['z'], delta=d['delta'], delta_p=d['delta_p'], pmin=pmin, pmax=pmax, smin=d['smin'], smax=d['smax'],
              eps=eps, eps_t=d['eps_t'], eps_s=d['eps_s'], zp=d['zp'], d_sd=d['d_sd'], Ka=d['Ka'], Kc=d['Kc'],
              xpsi_box=float(d.get('xpsi_box', 20.0)), nu=float(d.get('nu', 0.0)), mix_eps=float(d.get('mix_eps', 0.0)), mix_k=float(d.get('mix_k', 10.0)))
    # per-chip calibration (rot_xgq data block, 2026-12-05): grp 0 = reference group, no term
    N_grp = int(d.get('N_grp', 0))
    grp = np.asarray(d.get('grp', np.zeros(len(band), int)), int)
    T_['lin_ext'] = int(d.get('lin_ext', 0))
    T_.update(N_grp=N_grp, fgrp=grp, fgon=(grp > 0), fgi=np.maximum(grp - 1, 0),
              zp_sd=np.asarray(d.get('zp_sd', [0.0, 0.0]), float), off_sd=np.asarray(d.get('off_sd', [0.0, 0.0]), float))
    return T_

# ---------------- forward map (jax) ----------------
def softplus(x, e):
    z = x / e; return e * (jnp.maximum(z, 0) + jnp.log1p(jnp.exp(-jnp.abs(z))))
def clamp01(w, e): return softplus(w, e) - softplus(w - 1, e)
def log_taper(w, et):
    if et == 0: return jnp.zeros_like(w)      # taper off: stan/dgsn_functions.stan log_taper
    e = softplus(-w, et / 10) + softplus(w - 1, et / 10); return -(e / et) ** 2

def leg_series(x, coef, lo, hi):
    n = coef.shape[0]; t = 2 / (hi - lo) * (x - lo) - 1
    sc = coef * jnp.sqrt((2 * jnp.arange(1, n + 1) + 1) / (hi - lo))
    b1 = jnp.full_like(t, 1.0) * sc[n - 1]; b2 = jnp.zeros_like(t)
    for k in range(n - 1, 0, -1):
        b1, b2 = (2 * k + 1.0) / (k + 1) * t * b1 - (k + 1.0) / (k + 2) * b2 + sc[k - 1], b1
    return t * b1 - 0.5 * b2

def prefix(fw, m, J):
    S = fw.reshape(2 * m, J).sum(1)
    left = -jnp.cumsum(S[:m][::-1])[::-1]
    return jnp.concatenate([left, jnp.zeros(1), jnp.cumsum(S[m:])])

def panel(x, e):  # 0-based panel index, Stan's panel_of
    return jnp.sum(x[..., None] >= e[1:-1], -1)

def one_sn(TD, dt, f, sig_f, isg, sfr, mask, z, m_peak, colr, x_s, x_p, x_psi, delta_t, alpha, a, b, c, d):
    m, J = TD['m'], TD['J']; xg, wg = TD['xg'], TD['wg']
    pmin, pmax = TD['pmin'], TD['pmax']
    w = ((dt - delta_t) / (1 + z) - pmin) / (pmax - pmin)
    p_hat = pmin + (pmax - pmin) * clamp01(w, TD['eps'])
    lw = log_taper(w, TD['eps_t'])
    qc = b + x_p * a
    x_s_a = x_s - TD['anchor'] @ qc
    C = prefix(jnp.exp(TD['Xv'] @ qc) * TD['jacw_v'], m, J)
    v = jnp.arcsinh(p_hat / TD['delta_p']); q = panel(v, TD['ev']); e0 = TD['ev'][q]
    hw = 0.5 * (v - e0); Vn = 0.5 * (v + e0)[:, None] + hw[:, None] * xg
    part = (jnp.exp(leg_series(Vn, qc, TD['vlo'], TD['vhi'])) * jnp.cosh(Vn) * wg).sum(1) * TD['delta_p'] * hw
    s = jnp.exp(x_s_a) * (C[q] + part)
    smin, smax = TD['smin'], TD['smax']
    s_hat = smin + (smax - smin) * clamp01((s - smin) / (smax - smin), TD['eps_s'])
    pc = d + x_psi * c
    psi = -jnp.pi / 2 + TD['Xu'] @ pc
    Cx = prefix(jnp.cos(psi) * TD['jacw_u'], m, J); Cy = prefix(jnp.sin(psi) * TD['jacw_u'], m, J)
    Tpc = TD['T'] @ pc; off = -jnp.pi / 2 - TD['P0'] @ Tpc
    u = jnp.arcsinh(s_hat / TD['delta']); q = panel(u, TD['eu']); e0 = TD['eu'][q]
    hw = 0.5 * (u - e0); Un = 0.5 * (u + e0)[:, None] + hw[:, None] * xg
    ps = off + leg_series(Un, Tpc, TD['ulo'], TD['uhi']); jc = jnp.cosh(Un) * wg
    gx = Cx[q] + (jc * jnp.cos(ps)).sum(1) * hw * TD['delta']
    gy = Cy[q] + (jc * jnp.sin(ps)).sum(1) * hw * TD['delta']
    ca, sa = jnp.cos(alpha), jnp.sin(alpha)
    g0 = ca * gx - sa * gy; g1 = sa * gx + ca * gy
    mag = jnp.where(isg, g0 + m_peak, g1 + m_peak - colr)
    fhat = jnp.exp(-0.4 * jnp.log(10.0) * (mag - TD['zp']))
    V = sig_f ** 2 + (sfr * f) ** 2
    return -0.5 * jnp.sum(jnp.where(mask, jnp.exp(lw) * ((f - fhat) ** 2 / V + jnp.log(V)), 0.0))

# ---------------- parameter transforms ----------------
def stz(y):  # Stan's sum_to_zero_constrain
    N = y.shape[0]; i = jnp.arange(1, N + 1); w = y / jnp.sqrt(i * (i + 1.0))
    tail = jnp.cumsum(w[::-1])[::-1]
    return jnp.concatenate([tail, jnp.zeros(1)]) - jnp.concatenate([jnp.zeros(1), i * w])
def lub(y, lo, hi):
    return lo + (hi - lo) * jax.nn.sigmoid(y), jnp.log(hi - lo) + jax.nn.log_sigmoid(y) + jax.nn.log_sigmoid(-y)

def make_logp(TD, flat=True, chart=None):
    """chart=None: rot_xgq's own coordinates (z_a, z_c normalised, std_normal).
    chart=(r0a, r0c): each mode direction on a gnomonic chart of the projective
    space about the Euclidean unit vector r0, w = (r0 + Q y)/sqrt(1 + |y|^2),
    y in R^(n-1), density (1 + |y|^2)^(-n/2) -- the same direction law as the
    normalised std_normal, with the radius and the sign mirror removed."""
    Kq, Kpsi = TD['Kq'], TD['Kpsi']; Ns = TD['N_sn']
    na, nb, nc, nd = TD['Ka'] - 1, Kq - 1, TD['Kc'], Kpsi
    nw = na + nb + nc + nd
    if chart is not None:
        def comp(r0):
            r0 = np.asarray(r0, float); r0 = r0 / np.linalg.norm(r0)
            Qf, _ = np.linalg.qr(np.column_stack([r0, np.eye(len(r0))[:, :len(r0) - 1]]))
            Qf[:, 0] *= np.sign(Qf[:, 0] @ r0)
            return jnp.asarray(r0), jnp.asarray(Qf[:, 1:])
        r0a, Qa = comp(chart[0]); r0c, Qc = comp(chart[1])
        nw = (na - 1) + nb + (nc - 1) + nd
    sizes = [('w_coef', nw), ('m_peak', Ns), ('c_bar', 1), ('c_dev', Ns - 1), ('b_0', 1), ('x_s', Ns - 1),
             ('x_p_dev', Ns - 1), ('x_psi_dev', Ns - 1), ('mu_delta', 1), ('d_dev', Ns - 1), ('sigma_b', 2),
             ('z_zp', TD.get('N_grp', 0)), ('z_off', TD.get('N_grp', 0))]
    offs = np.cumsum([0] + [n for _, n in sizes]); dim = offs[-1]
    TDj = {k: (jnp.asarray(v) if isinstance(v, np.ndarray) else v) for k, v in TD.items()}
    sq = np.sqrt(TD['vhi'] - TD['vlo'])
    vsn = jax.vmap(lambda *args: one_sn(TDj, *args),
                   in_axes=(0,) * 14 + (None,) * 4)
    def unpack(th):
        P = {k: th[offs[i]:offs[i + 1]] for i, (k, _) in enumerate(sizes)}; return P
    def constrain(th):
        P = unpack(th); lj = 0.0; out = {}
        out['w_coef'] = P['w_coef']
        x, j = lub(P['m_peak'], 5.0, 30.0); out['m_peak'] = x; lj += j.sum()
        x, j = lub(P['c_bar'][0], -5.0, 5.0); out['c_bar'] = x; lj += j
        x, j = lub(P['b_0'][0], -20 * sq, 10 * sq); out['b_0'] = x; lj += j
        x, j = lub(P['mu_delta'][0], -3.0, 3.0); out['mu_delta'] = x; lj += j
        out['sigma_b'] = jnp.exp(P['sigma_b']); lj += P['sigma_b'].sum()
        for k in ['c_dev', 'x_s', 'x_p_dev', 'x_psi_dev', 'd_dev']: out[k] = stz(P[k])
        out['z_zp'] = P['z_zp']; out['z_off'] = P['z_off']
        return out, lj
    def logp(th):
        p, lj = constrain(th)
        if chart is None:
            raw = TDj['R'] @ p['w_coef']
            z_a, b_til, z_c, d_til = raw[:na], raw[na:na + nb], raw[na + nb:na + nb + nc], raw[na + nb + nc:]
            lprior = -0.5 * (z_a @ z_a) - 0.5 * (z_c @ z_c)
        else:
            wc = p['w_coef']; o = 0
            ya = wc[o:o + na - 1]; o += na - 1
            b_til = wc[o:o + nb]; o += nb
            yc = wc[o:o + nc - 1]; o += nc - 1
            d_til = wc[o:]
            z_a = (r0a + Qa @ ya) / jnp.sqrt(1 + ya @ ya)
            z_c = (r0c + Qc @ yc) / jnp.sqrt(1 + yc @ yc)
            lprior = -0.5 * na * jnp.log1p(ya @ ya) - 0.5 * nc * jnp.log1p(yc @ yc)
        at = jnp.zeros(Kq - 1).at[:na].set(z_a); ct = jnp.zeros(Kpsi).at[:nc].set(z_c)
        a = at / jnp.sqrt(at @ TDj['Gvq'] @ at); b = b_til
        ce = ct / jnp.sqrt(ct @ TDj['Gse'] @ ct); c0, d0 = ce[0], d_til[0]; c, d = ce[1:], d_til[1:]
        x_psi = p['x_psi_dev']; x_p = p['x_p_dev']
        delta_t = p['mu_delta'] + p['d_dev']
        x_s_tot = p['x_s'] + p['b_0'] / sq
        colr = p['c_bar'] + p['c_dev']
        alpha = d0 + x_psi * c0
        lp = lj + lprior
        lp += jnp.log(jnp.linalg.norm(TDj['Gvq'] @ a)) + jnp.log(jnp.linalg.norm(TDj['Gse'] @ ce))
        lp += -0.5 * jnp.sum((p['sigma_b'] / 0.1) ** 2)
        lp += -0.5 * jnp.sum((p['d_dev'] / TD['d_sd']) ** 2)
        lp += -0.5 * jnp.sum(p['z_zp'] ** 2) - 0.5 * jnp.sum(p['z_off'] ** 2)
        oob = (jnp.any(jnp.abs(p['x_s']) > 20) | jnp.any(jnp.abs(p['x_p_dev']) > 20) | jnp.any(jnp.abs(p['x_psi_dev']) > TD.get('xpsi_box', 20.0)))
        if flat:
            ll = flat_loglike(TDj, p['m_peak'], colr, x_s_tot, x_p, x_psi, delta_t, alpha, a, b, c, d, p['sigma_b'],
                              p['z_zp'], p['z_off'])
        else:
            if TD.get('N_grp', 0) > 0:
                raise NotImplementedError('per-chip terms are in the flat likelihood only')
            sfr = 0.4 * np.log(10) * p['sigma_b'][TDj['bidx']]
            ll = vsn(TDj['dt'], TDj['f'], TDj['sig_f'], TDj['isg'], sfr, TDj['mask'], TDj['z'],
                     p['m_peak'], colr, x_s_tot, x_p, x_psi, delta_t, alpha, a, b, c, d).sum()
        return jnp.where(oob, -jnp.inf, lp + ll)
    return logp, constrain, dim


def flat_loglike(TD, m_peak, colr, x_s, x_p, x_psi, delta_t, alpha, a, b, c, d, sigma_b, z_zp=None, z_off=None,
                 per_object=False):
    """Same likelihood as one_sn summed over objects, on the flat epoch list:
    per-object tables are built by a vmap over objects, then gathered.
    c may be (N_sn, Kpsi-1), one turning departure per object, used
    as is when x_psi = 1.  per_object=True returns the
    vector of per-object log-likelihoods (mixture likelihood only)."""
    m, J = TD['m'], TD['J']; xg, wg = TD['xg'], TD['wg']
    pmin, pmax = TD['pmin'], TD['pmax']
    def per_sn(xs, xp, xpsi, cn):
        qc = b + xp * a
        C = prefix(jnp.exp(TD['Xv'] @ qc) * TD['jacw_v'], m, J)
        pc = d + xpsi * cn
        psi = -jnp.pi / 2 + TD['Xu'] @ pc
        Cx = prefix(jnp.cos(psi) * TD['jacw_u'], m, J); Cy = prefix(jnp.sin(psi) * TD['jacw_u'], m, J)
        Tpc = TD['T'] @ pc
        return qc, xs - TD['anchor'] @ qc, C, Cx, Cy, Tpc, -jnp.pi / 2 - TD['P0'] @ Tpc
    qc, xsa, C, Cx, Cy, Tpc, off = jax.vmap(per_sn, in_axes=(0, 0, 0, 0 if jnp.ndim(c) == 2 else None))(x_s, x_p, x_psi, c)
    i = TD['sn_id']
    w = ((TD['fdt'] - delta_t[i]) / (1 + TD['z'][i]) - pmin) / (pmax - pmin)
    p_hat = pmin + (pmax - pmin) * clamp01(w, TD['eps'])
    lw = log_taper(w, TD['eps_t'])
    v = jnp.arcsinh(p_hat / TD['delta_p']); q = panel(v, TD['ev']); e0 = TD['ev'][q]
    hw = 0.5 * (v - e0); Vn = 0.5 * (v + e0)[:, None] + hw[:, None] * xg
    qe = qc[i]
    ser = jax.vmap(lambda x, cf: leg_series(x, cf, TD['vlo'], TD['vhi']))(Vn, qe)
    part = (jnp.exp(ser) * jnp.cosh(Vn) * wg).sum(1) * TD['delta_p'] * hw
    s = jnp.exp(xsa[i]) * (C[i, q] + part)
    smin, smax = TD['smin'], TD['smax']
    s_hat = smin + (smax - smin) * clamp01((s - smin) / (smax - smin), TD['eps_s'])
    u = jnp.arcsinh(s_hat / TD['delta']); q = panel(u, TD['eu']); e0 = TD['eu'][q]
    hw = 0.5 * (u - e0); Un = 0.5 * (u + e0)[:, None] + hw[:, None] * xg
    ps = off[i][:, None] + jax.vmap(lambda x, cf: leg_series(x, cf, TD['ulo'], TD['uhi']))(Un, Tpc[i])
    jc = jnp.cosh(Un) * wg
    gx = Cx[i, q] + (jc * jnp.cos(ps)).sum(1) * hw * TD['delta']
    gy = Cy[i, q] + (jc * jnp.sin(ps)).sum(1) * hw * TD['delta']
    if TD.get('lin_ext', 0):   # straight continuation past [smin, smax] (2026-12-16), as rot_mean3
        ue = jnp.arcsinh(s_hat / TD['delta']); rr = s - s_hat
        pe = off[i] + jax.vmap(lambda x, cf: leg_series(x[None], cf, TD['ulo'], TD['uhi'])[0])(ue, Tpc[i])
        gx = gx + rr * jnp.cos(pe); gy = gy + rr * jnp.sin(pe)
    ca, sa = jnp.cos(alpha[i]), jnp.sin(alpha[i])
    g0 = ca * gx - sa * gy; g1 = sa * gx + ca * gy
    mag = jnp.where(TD['fisg'], g0 + m_peak[i], g1 + m_peak[i] - colr[i])
    fhat = jnp.exp(-0.4 * jnp.log(10.0) * (mag - TD['zp']))
    if TD.get('N_grp', 0) > 0:  # per-chip scale and offset; reference groups (grp 0) untouched
        bi, gi, on = TD['fbidx'], TD['fgi'], TD['fgon']
        fhat = jnp.where(on, (1 + TD['zp_sd'][bi] * z_zp[gi]) * fhat + TD['off_sd'][bi] * z_off[gi], fhat)
    f = TD['ff']; sfr = 0.4 * np.log(10) * sigma_b[TD['fbidx']]
    V = TD['fsig'] ** 2 + (sfr * f) ** 2
    r2 = (f - fhat) ** 2 / V
    if TD.get('mix_eps', 0.0) > 0:  # Gaussian core + broad outlier component (weight eps, width k sigma)
        e, k = TD['mix_eps'], TD['mix_k']
        ll = jnp.logaddexp(jnp.log1p(-e) - 0.5 * r2, jnp.log(e) - jnp.log(k) - 0.5 * r2 / k ** 2) - 0.5 * jnp.log(V)
        if per_object:
            return jax.ops.segment_sum(jnp.exp(lw) * ll, TD['sn_id'], num_segments=TD['N_sn'])
        return jnp.sum(jnp.exp(lw) * ll)
    if TD.get('nu', 0.0) > 0:      # Student-t measurement error, scale sqrt(V); nu = 1 is Cauchy
        nu = TD['nu']
        return jnp.sum(jnp.exp(lw) * (-0.5 * (nu + 1) * jnp.log1p(r2 / nu) - 0.5 * jnp.log(V)))
    return -0.5 * jnp.sum(jnp.exp(lw) * (r2 + jnp.log(V)))


# ---------------- inverse transforms (numpy), for starting points ----------------
def stz_free(z):
    z = np.asarray(z, float); N = len(z) - 1; w = np.zeros(N); tail = 0.0
    w[N - 1] = -z[N] / N
    tail = w[N - 1]
    for k in range(N - 1, 0, -1):
        w[k - 1] = (tail - z[k]) / k; tail += w[k - 1]
    return w * np.sqrt(np.arange(1, N + 1) * (np.arange(1, N + 1) + 1.0))

def unconstrain(TD, p):
    """p: dict of constrained parameters as in a CmdStan CSV or inits json."""
    sq = np.sqrt(TD['vhi'] - TD['vlo'])
    logit = lambda x, lo, hi: np.log((x - lo) / (hi - x))
    out = [np.asarray(p['w_coef'], float),
           logit(np.asarray(p['m_peak'], float), 5.0, 30.0),
           [logit(float(np.squeeze(p['c_bar'])), -5.0, 5.0)],
           stz_free(np.asarray(p['c_dev']) - np.mean(p['c_dev'])),
           [logit(float(np.squeeze(p['b_0'])), -20 * sq, 10 * sq)],
           stz_free(np.asarray(p['x_s']) - np.mean(p['x_s'])),
           stz_free(np.asarray(p['x_p_dev']) - np.mean(p['x_p_dev'])),
           stz_free(np.asarray(p['x_psi_dev']) - np.mean(p['x_psi_dev'])),
           [logit(float(np.squeeze(p['mu_delta'])), -3.0, 3.0)],
           stz_free(np.asarray(p['d_dev']) - np.mean(p['d_dev'])),
           np.log(np.asarray(p['sigma_b'], float)),
           np.asarray(p.get('z_zp', np.zeros(TD.get('N_grp', 0))), float),
           np.asarray(p.get('z_off', np.zeros(TD.get('N_grp', 0))), float)]
    return np.concatenate([np.atleast_1d(np.asarray(o, float)) for o in out])

def csv_draw(row, names=('w_coef', 'm_peak', 'c_bar', 'c_dev', 'b_0', 'x_s', 'x_p_dev',
                         'x_psi_dev', 'mu_delta', 'd_dev', 'sigma_b', 'z_zp', 'z_off')):
    """A CmdStan CSV row (pandas Series) as a dict of constrained blocks."""
    p = {}
    for n in names:
        cols = [h for h in row.index if h == n or h.startswith(n + '.')]
        if not cols and n in ('z_zp', 'z_off'):
            continue  # a run sampled before the per-chip terms: unconstrain starts them at 0
        p[n] = row[cols].to_numpy(float)
    return p
