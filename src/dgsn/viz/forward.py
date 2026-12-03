"""Evaluate a variant's forward map at many draws in one CmdStan call.

The model is never evaluated in Python: the inputs built by ``variants.py`` go
to the variant's fixed_param program (``stan/viz_rot.stan``) in batches, and
what comes back is reshaped into arrays.  The run's own data.json is passed
whole, so grid constants and the traversal anchor are the run's, not today's
defaults.
"""

from __future__ import annotations

import numpy as np

from dgsn.stan.run import model

OUTS = ("mag_g", "mag_r", "s_of_p", "ln_rate", "gam_x", "gam_y", "psi", "kappa")


def evaluate(program: str, data: dict, inputs: dict, p_eval=(), s_eval=(),
             batch: int = 1500) -> dict[str, np.ndarray]:
    p_eval = np.asarray(p_eval, float)
    s_eval = np.asarray(s_eval, float)
    E = len(inputs["x_s_e"])
    out = {k: [] for k in OUTS}
    base = anchor_data(data)
    for lo in range(0, E, batch):
        hi = min(E, lo + batch)
        d = dict(base)
        d.update({k: np.asarray(v)[lo:hi] for k, v in inputs.items()})
        d.update(E=hi - lo, Np=len(p_eval), p_eval=p_eval, Ns=len(s_eval), s_eval=s_eval)
        fit = model(program).sample(
            data=d, fixed_param=True, chains=1, iter_warmup=0, iter_sampling=1,
            adapt_engaged=False, sig_figs=12, show_progress=False, show_console=False)
        have = fit.metadata.stan_vars
        for k in OUTS:
            if k in have:  # zero-length outputs are not written at all
                v = np.asarray(fit.stan_variable(k))[0].reshape(hi - lo, -1)
            else:
                v = np.zeros((hi - lo, 0))
            out[k].append(v)
    return {k: np.concatenate(v, axis=0) for k, v in out.items()}


def anchor_data(data: dict) -> dict:
    """The run's data dict with the anchor epochs (``anc_*``) filled in.

    The traversal anchor belongs to the sample the globals were fitted to.  A
    run that fitted them carries those epochs as its own ``dt``, ``z``,
    ``start``, ``stop``; an out-of-sample run (``scripts/oos_fit.py``) carries
    the training sample's as ``anc_*`` and its own objects in the plain names."""
    base = {k: v for k, v in data.items() if k != "R"}
    if "anc_dt" not in base:
        base.update(anc_N_sn=data["N_sn"], anc_N=data["N"], anc_dt=data["dt"],
                    anc_z=data["z"], anc_start=data["start"], anc_stop=data["stop"])
    return base


def thin_rows(run, n: int, seed: int = 0, chains=None) -> np.ndarray:
    """n draw rows spread evenly over chains (positional indices)."""
    rng = np.random.default_rng(seed)
    rows = []
    ch = run.chains if chains is None else chains
    per = max(1, n // len(ch))
    for c in ch:
        idx = np.flatnonzero(run.draws.chain.to_numpy() == c)
        take = min(per, len(idx))
        rows.append(np.sort(rng.choice(idx, take, replace=False)))
    return np.concatenate(rows)
