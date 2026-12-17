"""rot_xgq1n in JAX: rot_xgq with x_psi ~ N(0, s_psi^2), s_psi ~ half-normal(10)
(stan/rot_xgq1n.stan).  s_psi is the last parameter, log-transformed, so the
other blocks keep rot_xgq's order.  Gate: jax/check_xgq1n.py."""
import numpy as np
import jax.numpy as jnp
from dgsn_jax import make_logp, unconstrain


def make_logp1n(TD):
    base, cbase, dim0 = make_logp(TD)

    def constrain(th):
        out, lj = cbase(th[:-1]); out = dict(out); out['s_psi'] = jnp.exp(th[-1])
        return out, lj + th[-1]

    def logp(th):
        s = jnp.exp(th[-1]); x = cbase(th[:-1])[0]['x_psi_dev']
        return (base(th[:-1]) + th[-1] - 0.5 * (s / 10.0) ** 2
                - 0.5 * (x @ x) / s ** 2 - x.shape[0] * jnp.log(s))
    return logp, constrain, dim0 + 1


def unconstrain1n(TD, p):
    return np.concatenate([unconstrain(TD, p), [np.log(float(np.squeeze(p['s_psi'])))]])
