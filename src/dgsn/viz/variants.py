"""What each model variant's draws mean, for the figures.

A variant names (i) the Stan program that evaluates its forward map at stored
draws, (ii) how a draw's columns become that program's inputs, and (iii) which
scalars are its globals for the convergence figures.  Adding a variant (a
K = 12 run, a JAX sampler writing the same names) is a new entry here, not a
change to any figure.

Sign conventions.  The pairs (a, x_p) and (c, c_0, x_psi) are each defined up to
a joint sign.  rot_xgq writes ``flip_q`` and ``flip_psi`` (the sign of the
mean amplitude in hier_rot's gauge) and the relabelled ``x_p_rel``,
``x_psi_rel``; inputs built here apply the same flip to the shape vectors so
that a curve drawn at "+1 sd" means the same thing in every chain.  Curves at
an object's own amplitudes are unaffected by the flip, as they must be.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .run import Run


@dataclass(frozen=True)
class Variant:
    name: str
    program: str
    globals_: tuple[str, ...]
    locals_: tuple[str, ...]           # per-object vectors, CmdStan stems
    slow_hint: tuple[str, ...] = field(default=())

    # ------------------------------------------------------------------
    def shapes(self, run: Run, rows: np.ndarray) -> dict:
        """Global shape vectors of the chosen draws, sign-relabelled."""
        Kq, Kpsi = int(run.data["Kq"]), int(run.data["Kpsi"])
        a = run.vec("a", Kq - 1, rows)
        b = run.vec("b", Kq - 1, rows)
        c = run.vec("c", Kpsi - 1, rows)
        d = run.vec("d", Kpsi - 1, rows)
        d0 = run.draws["d_0"].to_numpy()[rows] if "d_0" in run.draws else np.zeros(len(rows))
        c0 = run.draws["c_0"].to_numpy()[rows] if "c_0" in run.draws else np.zeros(len(rows))
        sq = np.where(run.draws["flip_q"].to_numpy()[rows] > 0, -1.0, 1.0) \
            if "flip_q" in run.draws else np.ones(len(rows))
        sp = np.where(run.draws["flip_psi"].to_numpy()[rows] > 0, -1.0, 1.0) \
            if "flip_psi" in run.draws else np.ones(len(rows))
        return dict(a=a * sq[:, None], b=b, c=c * sp[:, None], d=d,
                    c0=c0 * sp, d0=d0, sq=sq, sp=sp)

    def object_inputs(self, run: Run, rows: np.ndarray, i: int,
                      rest_frame: bool = False) -> dict:
        """Forward inputs for object i (1-based) at each chosen draw.

        ``rest_frame`` sets z = 0 and delta_t = 0 so that p_eval is the
        abscissa; otherwise dt = p (1 + z) + delta_t, the observed frame."""
        sh = self.shapes(run, rows)
        g = lambda stem: run.draws[f"{stem}.{i}"].to_numpy()[rows]
        x_p = g("x_p") * sh["sq"]
        x_psi = g("x_psi") * sh["sp"]
        n = len(rows)
        return dict(a_e=sh["a"], b_e=sh["b"], c_e=sh["c"], d_e=sh["d"],
                    alpha_e=g("alpha"), m_peak_e=g("m_peak"), colr_e=g("colr"),
                    x_s_e=g("x_s_tot"), x_p_e=x_p, x_psi_e=x_psi,
                    delta_t_e=np.zeros(n) if rest_frame else g("delta_t"),
                    z_e=np.zeros(n) if rest_frame else np.full(n, run.data["z"][i - 1]))

    def population_inputs(self, run: Run, rows: np.ndarray, x_p: float | np.ndarray = 0.0,
                          x_psi: float | np.ndarray = 0.0, in_sd: bool = True) -> dict:
        """The sample-average supernova, optionally displaced along the modes.

        Under the centred gauge the sample mean of each amplitude is zero, so
        (x_p, x_psi) = (0, 0) is the average object and Psi_0, q_0 are its
        functions.  With ``in_sd`` the displacements are in units of that
        draw's object-to-object sd of the amplitude.  m_peak = colr = 0 puts
        the anchor at the origin of the magnitude plane; x_s is the draw's
        mean over objects of x_s_tot."""
        sh = self.shapes(run, rows)
        N = run.n_sn
        xs = run.vec("x_s_tot", N, rows).mean(axis=1)
        sdp = run.vec("x_p", N, rows).std(axis=1) if in_sd else 1.0
        sdpsi = run.vec("x_psi", N, rows).std(axis=1) if in_sd else 1.0
        n = len(rows)
        xp = np.broadcast_to(np.asarray(x_p, float) * sdp, (n,)).copy()
        xpsi = np.broadcast_to(np.asarray(x_psi, float) * sdpsi, (n,)).copy()
        return dict(a_e=sh["a"], b_e=sh["b"], c_e=sh["c"], d_e=sh["d"],
                    alpha_e=sh["d0"] + xpsi * sh["c0"], m_peak_e=np.zeros(n),
                    colr_e=np.zeros(n), x_s_e=xs, x_p_e=xp, x_psi_e=xpsi,
                    delta_t_e=np.zeros(n), z_e=np.zeros(n))


ROT_GLOBALS = ("lp__", "sigma_b.1", "sigma_b.2", "mu_delta", "c_bar", "b_0",
               "x_p_bar_rel", "x_psi_bar_rel", "kappa0", "d_0", "c_0")
ROT_LOCALS = ("m_peak", "colr", "x_s_tot", "x_p_rel", "x_psi_rel", "delta_t")

VARIANTS = {
    "rot_xgq": Variant("rot_xgq", "viz_rot", ROT_GLOBALS, ROT_LOCALS),
    # hier_rot shares the forward map (alpha = d_0 + x_psi c_0) and the names.
    "hier_rot": Variant("hier_rot", "viz_rot", ROT_GLOBALS, ROT_LOCALS),
    # rot_xgq_chart: same transformed parameters under another chart.
    "rot_xgq_chart": Variant("rot_xgq_chart", "viz_rot", ROT_GLOBALS, ROT_LOCALS),
}


def get(name: str) -> Variant:
    try:
        return VARIANTS[name]
    except KeyError:
        raise SystemExit(f"unknown variant {name!r}; known: {', '.join(VARIANTS)}")
