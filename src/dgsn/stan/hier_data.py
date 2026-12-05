"""Data and initial values for ``stan/hier.stan`` (stages 3 and 4).

Epochs are ragged by supernova and passed flat with 1-based inclusive
``start``/``stop``.  Initialization follows Section 5: per supernova as
stage 2, the global functions from the ridge-regularized SALT2 fits, with the
non-centred ``z`` recovered from the gauge-fixed coefficients at the initial
``tau`` and ``alpha``.
"""

from __future__ import annotations

import numpy as np

from dgsn.data.epochs import likelihood_epochs
from dgsn.data.sample import analysis_sample
from dgsn.salt.globals import fit_globals
from dgsn.salt.tracks import per_sn_start
from dgsn.stan import data as D

INIT_ALPHA = 2.0        # alpha at the start; the ridge of the SALT2 fits uses the same
INIT_SIGMA_B = 0.05     # mag; Eq. (modelerr)'s fractional model error at the
                        # start, between the 0.039 the old fitted scatter
                        # reached at (24, 16) and the 0.06 to 0.09 that
                        # runs/stage3-k88-n60's chi2 implies at (8, 8)
DELTA_BOUND = 3.0       # d; must match <lower=-3, upper=3> on mu_delta and the
                        # uniform wall on d_dev in the hierarchies


def _v_span() -> float:
    """``vhi - vlo`` of Eq. (vmap), which sets P_0 = 1/sqrt(vhi - vlo).

    Stan builds this in ``transformed data``; the same two ``asinh`` calls are
    repeated here only to place ``b_0``, never to evaluate the basis."""
    return float(np.arcsinh(D.MODEL_WINDOW[1] / D.DELTA_P)
                 - np.arcsinh(D.MODEL_WINDOW[0] / D.DELTA_P))


def build(names, k_psi: int, k_q: int, grainsize: int = 1, m_per_side: int = D.M_PER_SIDE,
          sample=None, R=None, mode: bool = True, trav: bool = True,
          prior_shape: int = 0, sigma_q=None, sigma_psi=None, alpha_q=None,
          alpha_psi=None, nu_coef: float = 1.0, free_mean: bool = True,
          k_a=None, k_c=None, d_sd: float = 3.0, rot: bool = False,
          chip: bool = False) -> dict:
    """The data block of ``hier.stan`` for the objects ``names``.

    ``mode=False`` is for ``hier_nomode.stan``, where Eq. (curvlin) carries no
    ``x_psi Psi_1`` term, so the coefficient block is shorter by ``Kpsi - 1``
    and ``R`` with it."""
    sample = analysis_sample() if sample is None else sample
    dt, f, sig_f, band, z, m_bright, start, stop = [], [], [], [], [], [], [], []
    grp, gstart, gstop = [], [], []
    pos = 1
    gpos = 1
    for name in names:
        row = sample.loc[name]
        ep = likelihood_epochs(name, row.t0, row.redshift)
        n = len(ep["dt"])
        dt.append(ep["dt"]); f.append(ep["f"]); sig_f.append(ep["sig_f"]); band.append(ep["band"])
        z.append(ep["z"]); m_bright.append(ep["m_bright"])
        start.append(pos); stop.append(pos + n - 1); pos += n
        # Eq. (chip)'s groups: one per (band, field, rcid) within the object,
        # numbered contiguously across objects so that object n owns
        # gstart[n]..gstop[n].
        keys = list(zip(ep["band"], ep["field_id"], ep["rcid"]))
        local = {k: i for i, k in enumerate(dict.fromkeys(keys))}
        grp.append(np.array([gpos + local[k] for k in keys], dtype=int))
        gstart.append(gpos); gstop.append(gpos + len(local) - 1); gpos += len(local)
    data = D.grid_data(k_psi=k_psi, k_q=k_q, m_per_side=m_per_side)
    data.update(
        N_sn=len(names), N=pos - 1,
        dt=np.concatenate(dt), f=np.concatenate(f), sig_f=np.concatenate(sig_f),
        band=np.concatenate(band).astype(int), start=np.array(start), stop=np.array(stop),
        z=np.array(z), m_bright=np.array(m_bright), grainsize=int(grainsize),
        R=(np.eye(n_coef(k_psi, k_q, mode, trav, k_a, k_c, rot)) if R is None
           else np.asarray(R, dtype=float)),
    )
    # Eq. (coefprior)'s treatment, read only by stan/hier_common_scale.stan.
    # The other programs sample the scales unconditionally and ignore these;
    # CmdStan reads the names a program declares and leaves the rest, so one
    # data dict serves every program and the arms of a ladder cannot drift
    # apart through their data.
    data.update(
        prior_shape=int(prior_shape),
        sigma_q_fix=float(D.TAU_Q if sigma_q is None else sigma_q),
        sigma_psi_fix=float(D.TAU_PSI if sigma_psi is None else sigma_psi),
        alpha_q_fix=float(D.ALPHA_Q if alpha_q is None else alpha_q),
        alpha_psi_fix=float(D.ALPHA_PSI if alpha_psi is None else alpha_psi),
        nu_coef=float(nu_coef),
    )
    # <Delta>, read only by stan/hier_common.stan, which declares a coordinate
    # for it when this is 1 and none when it is 0.  Default True is the
    # program as every run on record was sampled, so a data dict built without
    # naming it reproduces those runs.
    data.update(free_mean=int(bool(free_mean)))
    # The departure modes' orders, read only by stan/hier_modes.stan.  Every
    # other program carries one order a pair and ignores these, so a data dict
    # built without naming them reproduces every run on record.
    ka, kc = _mode_orders(k_psi, k_q, k_a, k_c)
    data.update(Ka=int(ka), Kc=int(kc), d_sd=float(d_sd))
    # Eq. (chip)'s calibration groups, read only by stan/rot_xgq_chip.stan.
    # Added only on request so that every data.json on record is reproduced
    # key by key by a call that does not name it.
    if chip:
        data.update(G=gpos - 1, grp=np.concatenate(grp), gstart=np.array(gstart),
                    gstop=np.array(gstop))
    return data


def for_free_mean(ini: dict, data: dict) -> dict:
    """Shape a start's ``mu_delta`` for ``hier_common``'s ``free_mean``.

    The sampled mean is declared as a length-``free_mean`` vector, so a start
    that carries only the scalar ``mu_delta`` --- which every start here does,
    the scalar being what the CSVs report and what the other programs sample
    --- leaves ``mu_delta_raw`` uninitialised, and CmdStan then draws it
    uniformly on the unconstrained scale.  Silently: a start that has lost its
    phase origin still runs, and the only check that catches it is the ``lp``
    at the transferred point, which is why one is printed.  Applied to a start
    for any other program this is inert, the extra name being ignored."""
    out = dict(ini)
    fm = int(data.get("free_mean", 1))
    out["mu_delta_raw"] = ([float(out.get("mu_delta", 0.0))] if fm else [])
    return out


def _mode_orders(k_psi: int, k_q: int, k_a=None, k_c=None) -> tuple[int, int]:
    """The departure modes' own orders, defaulting to the mean functions'.

    ``hier_modes.stan`` declares ``Ka`` and ``Kc`` so that q_1 and Psi_1 may be
    truncated below q_0 and Psi_0.  Every other program carries one order a
    pair, so the default reproduces them exactly and no existing call changes."""
    return (k_q if k_a is None else int(k_a), k_psi if k_c is None else int(k_c))


def n_coef(k_psi: int, k_q: int, mode: bool = True, trav: bool = True,
           k_a=None, k_c=None, rot: bool = False) -> int:
    """The rotated block: z_a, b_til, z_c, d_til laid end to end, dropping
    z_c when the turning mode is absent and z_a when the traversal mode is.

    ``mode`` is Psi_1 of Eq. (curvlin), ``trav`` is q_1 of Eq. (travlog).
    ``k_a`` and ``k_c`` shorten z_a and z_c alone, which is hier_modes.stan's
    truncation of the departure modes; they default to ``k_q`` and ``k_psi``.

    ``rot`` is hier_rot.stan, where Eq. (basispsi)'s constant modes put one
    more coefficient in each of z_c and d_til.  It is a separate flag and not
    a bump to ``k_c`` because the constant is not a Legendre mode: raising
    ``k_c`` would lengthen z_c and change Psi_1's polynomial order with it."""
    k_a, k_c = _mode_orders(k_psi, k_q, k_a, k_c)
    return (((k_a - 1) if trav else 0) + (k_q - 1)
            + ((k_c - 1) if mode else 0) + (k_psi - 1)
            + (2 if rot else 0))


def pack(*vectors) -> np.ndarray:
    """The coefficient coordinates in the order the program slices them:
    ``z_a, b_til, z_c, d_til``, or ``z_a, b_til, d_til`` without the mode."""
    return np.concatenate([np.asarray(v, dtype=float) for v in vectors])


def unpack(raw, k_psi: int, k_q: int, mode: bool = True, trav: bool = True,
           k_a=None, k_c=None) -> dict:
    k_a, k_c = _mode_orders(k_psi, k_q, k_a, k_c)
    n_a, n_b, n_c, n_d = k_a - 1, k_q - 1, k_c - 1, k_psi - 1
    raw = np.asarray(raw, dtype=float)
    if not trav:                       # b_til, d_til alone
        return dict(b_til=raw[:n_b], d_til=raw[n_b:n_b+n_d])
    if not mode:
        return dict(z_a=raw[:n_a], b_til=raw[n_a:n_a+n_b],
                    d_til=raw[n_a+n_b:n_a+n_b+n_d])
    return dict(z_a=raw[:n_a], b_til=raw[n_a:n_a+n_b],
                z_c=raw[n_a+n_b:n_a+n_b+n_c],
                d_til=raw[n_a+n_b+n_c:n_a+n_b+n_c+n_d])


def inits(names, k_psi: int, k_q: int, x1_ref: float, sample=None, globals_=None,
          tau: dict | None = None, R=None, mode: bool = True,
          trav: bool = True, k_a=None, k_c=None) -> dict:
    """Initial values: per-supernova from SALT2 and the sample, global
    functions from the SALT2 fits.  The centred pair starts at the coefficients
    themselves; ``z`` is put on unit scale by the same power law.  ``tau`` is
    no longer an initial value --- Eq. (ccoef)'s scales are ``data``, fixed at
    ``D.TAU_Q`` and ``D.TAU_PSI`` --- and the argument is kept only so that a
    caller can still override the weights used for ``a`` and ``c``."""
    sample = analysis_sample() if sample is None else sample
    G = globals_ if globals_ is not None else fit_globals(k_psi, k_q, x1_ref)
    kq, kp = np.arange(1, k_q), np.arange(1, k_psi)
    # the pivot of hier.stan: tau is the scale at the geometric-mean mode
    wq = (kq / np.exp(np.log(kq).mean())) ** -INIT_ALPHA
    wp = (kp / np.exp(np.log(kp).mean())) ** -INIT_ALPHA
    if tau is None:
        # the measured scales of D.TAU_Q, D.TAU_PSI; starting there costs the
        # chain nothing and is where a fit at this K has been seen to land
        tau = dict(q=float(D.TAU_Q), psi=float(D.TAU_PSI))
    per = [per_sn_start(sample.loc[n]) for n in names]
    colr0 = np.array([q["colr"] for q in per])
    # The departure modes may be truncated below their mean functions, in
    # which case the \salt\ start keeps its leading coefficients and drops
    # the rest.  Dropping is not an embedding, so the start is not the \salt\
    # function any more, only its low-order part -- which is all the program
    # can carry, and the gauge renormalises it.
    ka, kc = _mode_orders(k_psi, k_q, k_a, k_c)
    a0 = (G["a"] / wq)[:ka - 1]
    c0 = (G["c"] / wp)[:kc - 1]
    if not trav:
        # No departure mode, so nothing carries the a-direction that
        # fix_gauge projects out of b for <q_0,q_1> = 0.  Start from the
        # track's own traversal fit, b + x_p a, or the start omits that
        # piece outright: with the anchored gauge of Eq. (gauge) the
        # reference x_p is 5.46 and omitting it cost 19 nats per epoch at
        # 255 objects (lp at start -9.87e6 against -5.0e5).
        raw = pack(G["b"] + G["x_p"] * G["a"], G["d"])   # no z_a, no z_c
    elif mode:
        raw = pack(a0, G["b"], c0, G["d"])
    else:
        raw = pack(a0, G["b"], G["d"])
    out = dict(
        # w = R^-1 raw, so that the start is the same point whatever rotation
        # is in force
        w_coef=raw if R is None else np.linalg.solve(np.asarray(R, dtype=float), raw),
        tau_q=tau["q"], tau_psi=tau["psi"],
        alpha_q_m=INIT_ALPHA - 0.5, alpha_psi_m=INIT_ALPHA - 0.5,
        m_peak=np.array([p["m_peak"] for p in per]),
        # the anchor colour as a named mean and deviations about it; the
        # start is the same point in colr either way
        c_bar=float(colr0.mean()),
        c_dev=colr0 - colr0.mean(),
        # the mean log rate is q_0's k = 0 coefficient now, so the SALT2 value
        # enters as b_0 = sqrt(vhi - vlo) * x_s rather than as a named mean
        b_0=float(G["x_s"]) * np.sqrt(_v_span()),
        x_s=np.zeros(len(names)),      # sums to zero, as sum_to_zero_vector requires
        # <Delta> is not a gauge: s(0) = 0, gamma(0) = (0,0) and psi(0) = -pi/2
        # hold for every coefficient vector, so the phase origin is pinned and
        # the mean offset is measured.  It is named so the metric can scale the
        # common mode apart from the deviations.
        mu_delta=0.0,
        d_dev=np.zeros(len(names)),    # deviations sum to zero
        sigma_b=np.full(2, INIT_SIGMA_B),
    )
    if mode:
        out.update(mu_psi=G["x_psi"], u_psi=np.zeros(len(names)))
    if trav:
        out.update(mu_p=G["x_p"], u_p=np.zeros(len(names)))
    return out


def _from_mode(mode: dict, name: str):
    """One parameter out of an ``optimize`` result, scalar or vector.

    CmdStan reports ``alpha_q_m`` but ``d_dev[1]``, so the shape has to be
    discovered rather than assumed."""
    if name in mode:
        return float(mode[name])
    vals = []
    i = 1
    while f"{name}[{i}]" in mode:
        vals.append(mode[f"{name}[{i}]"])
        i += 1
    if not vals:
        raise KeyError(f"{name} not in the optimize result")
    return np.array(vals, dtype=float)


def inits_from_optimize(program: str, data: dict, start: dict, k_psi: int, k_q: int,
                        mode: bool = True, trav: bool = True, verbose: bool = True,
                        polish: bool = True) -> dict:
    """Initial values from Stan's own optimizer on the data.

    Why this exists.  Section 5 starts the chains at a \\salt\\ fit, which the
    third standing commitment permits as its one exemption, licensed by
    dispersed-start agreement.  A start found by optimizing the model's own
    log density on the observed epochs needs no exemption: the only template
    left is the one that starts the optimizer, a dependence on a basin rather
    than on a point.

    What used to be here.  The mode of the previous parameterization was not
    finite in ``s_delta``: scaling it while dividing ``u_del`` by the same
    factor left ``delta_t``, and so the likelihood, exactly unchanged while
    the prior ``-1/2 sum u_del^2`` rose toward zero, so the optimizer walked
    up that ridge and returned ``s_delta`` 5.48 against a posterior 0.186.
    Every start had to be re-placed along it.  The ridge was a ridge in the
    scale of a population of ``delta_t``, and that population is gone ---
    ``delta_t`` is now a ``sum_to_zero_vector`` with no scale of its own ---
    so the re-placement has gone with it.

    This voids the reason ``polish`` defaults to False at the call sites.
    That default was not about cost: ``optimize``'s restart loop could not
    terminate in ``s_delta``, each restart walking further up the ridge by
    fractions of a nat for about three minutes, and the re-placement then
    discarded the distance gained.  With the ridge removed the restarts may
    well converge, and whether they earn their time is now an open question
    to be measured rather than an answered one.

    ``tau_q`` and ``tau_psi`` need no start at all now, being ``data``.
    """
    from dgsn.stan.run import optimize

    m = optimize(program, data, start, jacobian=False, polish=polish)
    # s_bar and x_s_dev, not x_s: the optimizer reports x_s too, as a
    # transformed parameter, but an inits dict has to name what is sampled.
    keys = ["w_coef", "tau_q", "tau_psi", "alpha_q_m", "alpha_psi_m",
            "b_0", "x_s", "c_bar", "c_dev", "mu_delta", "d_dev", "m_peak",
            "sigma_b"]
    if mode:
        keys += ["mu_psi", "u_psi"]
    if trav:
        keys += ["mu_p", "u_p"]
    out = {k: _from_mode(m, k) for k in keys}
    # Back onto the constraint surfaces after the roundtrip through text: the
    # mode is written at 18 significant figures, whose sum is no longer
    # exactly zero, and sum_to_zero_vector requires that it is.
    for k in ("x_s", "c_dev", "d_dev"):
        v = np.asarray(out[k], dtype=float)
        out[k] = v - v.mean()
    out["mu_delta"] = float(np.clip(out["mu_delta"],
                                    -DELTA_BOUND + 1e-6, DELTA_BOUND - 1e-6))
    if verbose:
        print(f"optimize start: lp {float(m['lp__']):.1f}")
    return out


def _perp(v, u, tol: float = 1e-8):
    """``v`` with its component along ``u`` removed, or None if nothing is left.

    Nothing is left when ``v`` and ``u`` are parallel, and in particular
    whenever both are one-dimensional: a mode with a single coefficient cannot
    be both nonzero and orthogonal to anything.  The caller reports that rather
    than returning a zero vector the gauge cannot normalize."""
    v = np.asarray(v, dtype=float)
    u = np.asarray(u, dtype=float)
    uu = float(u @ u)
    if uu <= 0:
        return v
    w = v - (float(v @ u) / uu) * u
    return None if np.linalg.norm(w) <= tol * max(np.linalg.norm(v), 1.0) else w


def inits_from_run(out_dir, names, k_psi: int, k_q: int, x1_ref: float,
                   mode: bool = True, trav: bool = True, sample=None, globals_=None,
                   R=None, program: str | None = None, data: dict | None = None,
                   use_mean: bool = False, verbose: bool = True,
                   src_names=None, k_a=None, k_c=None, adapt=None) -> dict:
    """Start a richer model at a simpler one's posterior mean.

    The three hierarchy programs are nested, and a departure mode reaches the
    likelihood only through ``x_p q_1`` or ``x_psi Psi_1``, so setting the
    amplitudes to zero --- ``mu_p = u_p = 0``, ``mu_psi = u_psi = 0`` --- takes
    the mode term out of the prediction.  The mode vector itself cannot be set
    to zero: the gauge normalizes it, and ``at / ||at||`` is undefined there.

    **That is not by itself exact, and the gauge is why.**  A program without
    the mode uses ``b = b_til``; one with it uses
    ``b = b_til - (b_til . a) a``, and the forward map reads ``b`` whatever
    ``x_p`` is.  So a carried ``b_til`` arrives short of its component along
    ``a``, and no choice of ``b_til`` repairs it --- orthogonal projection is
    idempotent and its image is ``a``'s orthogonal complement.  What is free
    is ``a``'s *direction*: the gauge fixes ``||a|| = 1`` and nothing else,
    and the posterior's ``a`` is orthogonal to ``b`` by construction anyway.
    So the start places ``a`` perpendicular to the carried ``b_til``, keeping
    the \\salt\\ direction as far as the projection allows, and the transfer
    becomes exact.  The turning pair is the same under ``Gs``, which
    ``stan/gauge_gram.stan`` supplies because Python evaluates no basis.  A
    mode with one coefficient cannot be made orthogonal to anything, so at
    ``Ka = 2`` or ``Kc = 2`` the placement is skipped and said to be skipped,
    and the transfer is inexact by whatever the ``lp`` line then shows.

    Why bother.  A converged posterior of a simpler model is a better start
    than the \\salt\\ fit or an optimizer's mode: it is a point a sampler has
    actually occupied, so the scatters, the coefficient scales and every
    per-supernova placement are where the data put them rather than where a
    template or a maximum put them.

    Raising K is the same argument again, and the embedding is again exact.
    The bases nest: ``traversal_row`` truncates the Legendre row and nothing
    more, and ``turning_transform`` returns the inverse Cholesky factor of
    ``I + (uhi - ulo) P0' P0``, whose leading block is the lower order's own
    factor because Cholesky nests, so basis function j depends only on
    P_2..P_{j+1}.  Padding the centred blocks with zeros therefore reproduces
    the source's curve exactly -- measured at 5e-12 over eight orders from
    (8, 8) to (24, 16).  The non-centred ``z_a`` and ``z_c`` keep their own
    \\salt\\ values past the source's length, zero being forbidden there by
    the gauge.

    ``adapt``, when given, is applied to the assembled start before the log
    density is reported -- see the call below.

    ``src_names`` is the source run's object list, needed when this fit's
    differs.  The per-supernova blocks are then carried by name: an object the
    source saw keeps its placement and one it did not keeps its \\salt\\ start.
    Without it a wider sample silently keeps \\salt\\ values for every object,
    the shape test below failing on all of them at once.
    """
    from dgsn.stan.precondition import best_draw, posterior_mean

    src = posterior_mean(out_dir) if use_mean else best_draw(out_dir)
    out = inits(names, k_psi, k_q, x1_ref, sample=sample, globals_=globals_, R=R,
                mode=mode, trav=trav)
    # carried across: everything the simpler model also had
    carried = []
    # Where the two samples differ, the per-supernova blocks are matched on
    # name.  take[i] is the source row for destination object i, or -1 when
    # the source never saw it and the SALT2 start stands.
    take = None
    if src_names is not None and list(src_names) != list(names):
        pos = {nm: i for i, nm in enumerate(src_names)}
        take = np.array([pos.get(nm, -1) for nm in names])
        if verbose:
            print(f"  objects: {int((take >= 0).sum())} carried by name from "
                  f"{len(src_names)}, {int((take < 0).sum())} started from SALT2")
    for k in list(out):
        if k in src and k != "w_coef":
            v = np.asarray(src[k], dtype=float)
            d = np.asarray(out[k], dtype=float)
            if np.shape(v) == np.shape(d):
                out[k] = v if np.ndim(out[k]) else float(v)
                carried.append(k)
            elif (take is not None and v.ndim == 1 and d.ndim == 1
                  and v.size == len(src_names) and d.size == len(names)):
                merged = d.copy()
                hit = take >= 0
                merged[hit] = v[take[hit]]
                out[k] = merged
                carried.append(f"{k} (by name)")
    # A source that predates the constrained placements carries colr whole.
    # Split it, or c_bar and c_dev keep their \salt\ values while everything
    # around them comes from the posterior.
    if "colr" in src and "c_bar" in out:
        c = np.asarray(src["colr"], dtype=float)
        if c.shape == np.shape(out["c_dev"]):
            out["c_bar"], out["c_dev"] = float(c.mean()), c - c.mean()
            carried.append("colr -> c_bar, c_dev")
    for k in ("x_s", "c_dev", "d_dev"):
        if k in out:
            out[k] = np.asarray(out[k], dtype=float) - np.mean(out[k])
    # delta_t is declared on a box now, not on the sum-to-zero hyperplane, so
    # it is clipped rather than projected: a source drawn under a wider prior
    # can sit outside the bound, and a start outside its own support is
    # rejected.  The largest |Delta| ever drawn is 2.43 d, so this normally
    # does nothing.
    # a source that predates the split carries delta_t whole: separate it
    if "delta_t" in src and "mu_delta" in out:
        dt = np.asarray(src["delta_t"], dtype=float)
        if dt.shape == np.shape(out["d_dev"]):
            out["mu_delta"] = float(np.clip(dt.mean(), -DELTA_BOUND + 1e-6,
                                            DELTA_BOUND - 1e-6))
            out["d_dev"] = dt - dt.mean()
            carried.append("delta_t as mu_delta + d_dev")

    # the coefficient block, by name, so a shorter source lands in the right slots
    # From the relabeled blocks, not from w_coef: w_coef is the sampled vector
    # and the relabeling cannot act on it, R mixing its slots, so a point
    # assembled from w_coef beside relabeled mu_p and u_p has a's sign against
    # x_p's.  That inverted the traversal and cost 38109 nats.
    s_un = {k: np.asarray(src[k], dtype=float)
            for k in ("z_a", "b_til", "z_c", "d_til") if k in src}
    if not s_un:
        s_un = unpack(np.asarray(src["w_coef"], dtype=float), k_psi, k_q,
                      mode="z_c" in _slots(out_dir), trav="z_a" in _slots(out_dir))
    d_un = unpack(np.asarray(out["w_coef"], dtype=float), k_psi, k_q, mode, trav,
                  k_a, k_c)
    for key in d_un:
        if key not in s_un:
            continue
        v = np.asarray(s_un[key], dtype=float)
        if v.size == d_un[key].size:
            d_un[key] = v
            carried.append(key)
        elif v.size < d_un[key].size:
            # Raising K.  The leading coefficients are the source's; the rest
            # start at zero for the centred blocks, which reproduces the
            # source's curve exactly, and at their SALT2 values for z_a and
            # z_c, where the gauge forbids zero.
            full = d_un[key].size
            tail = (np.zeros(full - v.size) if key in ("b_til", "d_til")
                    else d_un[key][v.size:])
            d_un[key] = np.concatenate([v, tail])
            carried.append(f"{key} (leading {v.size} of {full})")
        else:
            raise ValueError(
                f"{key}: the source carries {v.size} coefficients and this fit "
                f"declares {d_un[key].size}; lowering K is not an embedding")
    # Onto the gauge surface, which is what makes the transfer exact; see the
    # docstring.  After the blocks are assembled and before the rotation, so it
    # acts on the coefficients the program will actually build a and c from.
    gauged, skipped = [], []
    if "z_a" in d_un and "b_til" in d_un:
        w = np.arange(1.0, k_q) ** -(float(out["alpha_q_m"]) + 0.5)
        n_a = np.size(d_un["z_a"])
        at = _perp(np.asarray(d_un["z_a"], dtype=float) * w[:n_a],
                   np.asarray(d_un["b_til"], dtype=float)[:n_a])
        if at is None:
            skipped.append(f"a (Ka = {n_a + 1}, one coefficient)")
        else:
            d_un["z_a"] = at / w[:n_a]
            gauged.append("a _|_ b")
    if "z_c" in d_un and "d_til" in d_un and data is not None:
        from dgsn.stan.run import fixed_param
        Gs = np.asarray(fixed_param("gauge_gram", data)["gram_s"], dtype=float)
        w = np.arange(1.0, k_psi) ** -(float(out["alpha_psi_m"]) + 0.5)
        n_c = np.size(d_un["z_c"])
        g = (Gs @ np.asarray(d_un["d_til"], dtype=float))[:n_c]
        ct = _perp(np.asarray(d_un["z_c"], dtype=float) * w[:n_c], g)
        if ct is None:
            skipped.append(f"c (Kc = {n_c + 1}, one coefficient)")
        else:
            d_un["z_c"] = ct / w[:n_c]
            gauged.append("c _|_Gs d")
    raw = pack(*[d_un[k] for k in ("z_a", "b_til", "z_c", "d_til") if k in d_un])
    out["w_coef"] = raw if R is None else np.linalg.solve(np.asarray(R, dtype=float), raw)
    # A source from before Eq. (xsmean) carries x_s itself; split it the way
    # the gauge now does, which is exactly how the constraint defines it.
    if "x_s" in src and "b_0" in out and "b_0" not in src:
        xs = np.asarray(src["x_s"], dtype=float)
        out["b_0"] = float(xs.mean()) * np.sqrt(_v_span())
        out["x_s"] = xs - xs.mean()
        carried.append("x_s as b_0 + x_s")
    # A MODE-BEARING source carries Eq. (ampmean)'s mu_x_p and x_p_dev, or x_p
    # itself.  Neither is one of the hierarchy's names, so neither is in `out`
    # and the carry loop above cannot see them: the amplitudes would then be
    # zeroed below as though the source had no modes, which lands the start at
    # Psi_1 and q_1 unused.  On hier_full -> hier_rot that is lp -7.7e6 against
    # the source's -6.8e4.  Every earlier transfer came from a base program,
    # where zeroing is right, which is why this went unnoticed.
    for amp, mu, dev in (("x_p", "mu_x_p", "x_p_dev"),
                         ("x_psi", "mu_x_psi", "x_psi_dev")):
        if amp in src:
            tot = np.ravel(np.asarray(src[amp], dtype=float))
        elif mu in src and dev in src:
            tot = (float(np.ravel(src[mu])[0])
                   + np.ravel(np.asarray(src[dev], dtype=float)))
        else:
            continue
        if take is not None:
            placed = np.zeros(len(names))
            ok = take >= 0
            placed[ok] = tot[take[ok]]
            tot = placed
        if len(tot) == len(names):
            out[amp] = tot
            carried.append(amp)
    # the new modes start unused -- unless the source supplied them above
    zeroed = [k for k in ("mu_p", "mu_psi")
              if k in out and k not in src
              and ("x_p" if k == "mu_p" else "x_psi") not in out]
    for k in zeroed:
        out[k] = 0.0
        out["u" + ("_p" if k == "mu_p" else "_psi")] = np.zeros(len(names))
    # Before the lp check below, not after: the check is the only thing that
    # catches a start whose phase origin was left to CmdStan's random draw.
    if data is not None:
        out = for_free_mean(out, data)
    if verbose:
        msg = (f"started from {out_dir}: carried {len(set(carried))} blocks"
               + (f", new modes zeroed: {', '.join(zeroed)}" if zeroed else "")
               + (f", gauge-placed: {', '.join(gauged)}" if gauged else "")
               + (f", GAUGE PLACEMENT SKIPPED: {'; '.join(skipped)}" if skipped else ""))
        # A count of blocks says nothing about fidelity: a transfer that
        # silently drops x_s reports nineteen blocks carried and lands fifteen
        # thousand nats below the Salt2 start.  Report the log density, which
        # cannot be fooled that way.
        if program is not None and data is not None:
            from dgsn.stan.run import log_prob
            # ``adapt`` carries the point into the TARGET program's parameter
            # set before the density is evaluated.  inits() writes the
            # hierarchy's names -- mu_p, u_p, mu_psi, u_psi -- and hier_full
            # declares x_p and x_psi instead, so without this the call is made
            # with two declared vectors missing and CmdStan refuses the point
            # ("dims declared=(N); dims found=()").  The reported number is
            # then the density at the point the chain actually starts from,
            # which is the only version of it worth printing.
            point = out if adapt is None else adapt(out)
            msg += f"; lp at the transferred point {log_prob(program, data, point)[0]:.1f}"
        print(msg)
    return out


def _slots(out_dir) -> set:
    """Which coefficient blocks the run in ``out_dir`` sampled."""
    from dgsn.stan.run import chain_csvs

    for line in open(chain_csvs(out_dir)[0]):
        if line.startswith("#"):
            continue
        cols = line.strip().split(",")
        return {n for n in ("z_a", "b_til", "z_c", "d_til")
                if any(c.startswith(n + ".") for c in cols)}
    raise ValueError(f"no header yet in {out_dir}: Stan writes its configuration "
                     "comments before the column names, so a run still in early warmup "
                     "has no header to read")


PARAM_NAMES = ["m_peak", "colr", "x_s", "x_p", "x_psi", "delta_t"]
