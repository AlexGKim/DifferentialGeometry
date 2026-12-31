"""rot_oos's density in JAX: one held-out object, its six locals per copy, with
the globals held at G stored training draws (stan/rot_oos.stan, line by line).

The copies are independent given the data, so the density is a sum of G
six-dimensional terms.  ``make_logp_copy`` returns the term for one copy as a
function of (w, globals_g); ``make_logp_joint`` sums it over copies on Stan's
(G, 6) parameter array, which is what check_oos compares with CmdStan.

The traversal anchor and every other piece of transformed data come from
dgsn_jax.build(train_data), i.e. from the training epochs, as rot_oos rebuilds
them from anc_*."""
import numpy as np
import jax
import jax.numpy as jnp

import dgsn_jax as DJ

jax.config.update("jax_enable_x64", True)

LB = np.array([5.0, -5.0, -20.0, -20.0, -20.0])
UB = np.array([30.0, 5.0, 20.0, 20.0, 20.0])
MAG2FRAC = 0.4 * np.log(10.0)


def globals_arrays(glob: dict, train_data: dict) -> dict:
    """oos.globals_block's output as arrays, one leading row per copy."""
    sq_v = np.sqrt(np.arcsinh(train_data["pmax"] / train_data["delta_p"])
                   - np.arcsinh(train_data["pmin"] / train_data["delta_p"]))
    return dict(a=np.asarray(glob["a_g"], float), b=np.asarray(glob["b_g"], float),
                c=np.asarray(glob["c_g"], float), d=np.asarray(glob["d_g"], float),
                c0=np.asarray(glob["c0_g"], float), d0=np.asarray(glob["d0_g"], float),
                xs_off=np.asarray(glob["b0_g"], float) / sq_v,
                mu_delta=np.asarray(glob["mu_delta_g"], float),
                sigma_b=np.asarray(glob["sigma_b_g"], float))


def make_logp_copy(TD: dict, ep: dict, u_mu, u_L):
    """logp(w, g) for one copy, g a dict of that copy's globals (one row of
    globals_arrays).  Equal to rot_oos's target for that copy, constants
    dropped exactly as Stan drops them."""
    TDj = {k: (jnp.asarray(v) if isinstance(v, np.ndarray) else v) for k, v in TD.items()}
    dt = jnp.asarray(ep["dt"], float)
    f = jnp.asarray(ep["f"], float)
    sig_f = jnp.asarray(ep["sig_f"], float)
    band = np.asarray(ep["band"], int)
    isg = jnp.asarray(band == 1)
    bidx = jnp.asarray(band - 1)
    mask = jnp.ones(len(band), bool)
    z = float(ep["z"])
    d_sd = float(TD["d_sd"])
    u_mu = jnp.asarray(u_mu, float)
    u_L = jnp.asarray(u_L, float)
    lb, ub = jnp.asarray(LB), jnp.asarray(UB)

    def logp(w, g):
        u = u_mu + u_L @ w
        h = u[:5]
        th = lb + (ub - lb) * jax.nn.sigmoid(h)
        lp = jnp.sum(jax.nn.log_sigmoid(h) + jax.nn.log_sigmoid(-h))
        lp += -0.5 * (u[5] / d_sd) ** 2
        x_psi = th[4]
        sfr = MAG2FRAC * g["sigma_b"][bidx]
        ll = DJ.one_sn(TDj, dt, f, sig_f, isg, sfr, mask, z,
                       th[0], th[1], th[2] + g["xs_off"], th[3], x_psi,
                       g["mu_delta"] + u[5], g["d0"] + x_psi * g["c0"],
                       g["a"], g["b"], g["c"], g["d"])
        return lp + ll

    return logp


def make_logp_joint(TD, ep, u_mu, u_L, garr: dict):
    """Sum over copies, on rot_oos's (G, 6) parameter array."""
    one = make_logp_copy(TD, ep, u_mu, u_L)
    gj = {k: jnp.asarray(v) for k, v in garr.items()}
    vm = jax.vmap(one, in_axes=(0, 0))
    return lambda W: jnp.sum(vm(W, gj))


def constrained(w, u_mu, u_L, garr):
    """rot_oos's transformed parameters from w (..., G, 6) in numpy."""
    u = u_mu + np.einsum("ij,...j->...i", u_L, w)
    th = LB + (UB - LB) / (1 + np.exp(-u[..., :5]))
    return dict(m_peak=th[..., 0], colr=th[..., 1], x_s_tot=th[..., 2] + garr["xs_off"],
                x_p=th[..., 3], x_psi=th[..., 4], delta_t=garr["mu_delta"] + u[..., 5])
