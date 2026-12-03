"""Figures B: the shared model, i.e. the sample-average supernova and its modes.

Every curve comes from the variant's fixed_param program at stored draws.
"Mean" is the population-average object of the centred gauge, x_p = x_psi = 0;
the modes are drawn at +-1 object sd of the amplitude in that draw.  Bands are
the 16-84 percent posterior range across draws.  Arithmetic on Stan's outputs
(differences of magnitudes, the CMAGIC slope from psi) is the only thing done
here.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from .forward import evaluate, thin_rows
from .run import Run
from .style import save, INK, MUTED, MODE_LO, MODE_HI, BAND

PHASE_TICKS = (-15, -10, 0, 10, 20, 30, 40)


def _band(ax, x, Y, colour, label=None, lw=1.6, alpha=0.22, ls="-"):
    lo, med, hi = np.nanpercentile(Y, [16, 50, 84], axis=0)
    ax.fill_between(x, lo, hi, color=colour, alpha=alpha, lw=0)
    ax.plot(x, med, color=colour, lw=lw, label=label, ls=ls)
    return med


class Population:
    """Evaluate the mean object and the +-1 sd modes once; draw many figures."""

    def __init__(self, run: Run, variant, n_draws: int = 200, p_grid=None, s_grid=None):
        self.run, self.v = run, variant
        self.rows = thin_rows(run, n_draws, seed=1)
        d = run.data
        # Phases the data reach.  Outside them the curves are prior and
        # extrapolation (the window runs to pmin, but no epoch does), and the
        # mode displacements there are large enough to swamp every figure, so
        # the default grid stops at the 0.5 and 99.5 percent epoch phases.
        ph = []
        for i in range(1, run.n_sn + 1):
            ep = run.epochs(i)
            ph.append((ep["dt"] - np.median(run.draws[f"delta_t.{i}"])) / (1 + ep["z"]))
        ph = np.concatenate(ph)
        self.p_data = np.percentile(ph, [0.5, 99.5])
        self.p = np.linspace(max(d["pmin"], self.p_data[0]), min(d["pmax"], self.p_data[1]), 261) \
            if p_grid is None else np.asarray(p_grid)
        s_ep = np.nanmedian(run.vec("s_epoch", int(d["N"])), axis=0) \
            if "s_epoch.1" in run.draws else None
        self.s_epoch = s_ep
        if s_grid is None:
            lo = max(d["smin"], np.nanpercentile(s_ep, 0.5) - 0.2) if s_ep is not None else d["smin"]
            hi = min(d["smax"], np.nanpercentile(s_ep, 99.5) + 0.2) if s_ep is not None else d["smax"]
            s_grid = np.linspace(lo, hi, 301)
        self.s = np.asarray(s_grid)
        self.cases = {}
        for key, (xp, xpsi) in {"mean": (0, 0), "p-": (-1, 0), "p+": (1, 0),
                                 "psi-": (0, -1), "psi+": (0, 1)}.items():
            inp = variant.population_inputs(run, self.rows, x_p=xp, x_psi=xpsi)
            self.cases[key] = evaluate(variant.program, run.data, inp, self.p, self.s)
        self.sd_p = run.vec("x_p", run.n_sn, self.rows).std(axis=1)
        self.sd_psi = run.vec("x_psi", run.n_sn, self.rows).std(axis=1)

    # ------------------------------------------------------------------
    def track(self, out):
        """B5: the curve in the magnitude plane."""
        fig, ax = plt.subplots(figsize=(5.6, 5.4))
        m = self.cases["mean"]
        for k in range(min(80, len(self.rows))):
            ax.plot(m["mag_g"][k], m["mag_r"][k], color=MUTED, lw=0.4, alpha=0.35)
        for key, col, lab in (("psi-", MODE_LO, r"$x_\psi=-1\,$sd"),
                              ("psi+", MODE_HI, r"$x_\psi=+1\,$sd")):
            c = self.cases[key]
            ax.plot(np.median(c["mag_g"], 0), np.median(c["mag_r"], 0), color=col,
                    lw=1.3, ls="--", label=lab)
        gx, gy = np.median(m["mag_g"], 0), np.median(m["mag_r"], 0)
        ax.plot(gx, gy, color=INK, lw=2, label="sample-average object")
        for t in PHASE_TICKS:
            j = np.argmin(np.abs(self.p - t))
            ax.plot(gx[j], gy[j], "o", ms=5, color=INK, mec="white", mew=1)
            ax.annotate(f"{t:+d} d", (gx[j], gy[j]), xytext=(6, -3),
                        textcoords="offset points", fontsize=7)
        ax.invert_xaxis()
        ax.invert_yaxis()
        ax.set_xlabel(r"$\Delta g$ from $g$ maximum  [mag]")
        ax.set_ylabel(r"$\Delta r$ from $g$ maximum, colour removed  [mag]")
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(loc="lower left")
        ax.set_title(f"Track in the magnitude plane, {self.p[0]:.0f} to {self.p[-1]:+.0f} d (grey: posterior draws)")
        save(fig, out, "B5_track", paper=True)

    def turning(self, out):
        """B6: psi(s) and kappa(s), with where the epochs sit in s."""
        fig, ax = plt.subplots(2, 1, figsize=(6.4, 6), sharex=True)
        for k, lab in ((0, r"$\psi(s) + \pi/2$  [rad]"), (1, r"$\kappa(s)=d\psi/ds$  [rad/mag]")):
            key = "psi" if k == 0 else "kappa"
            off = np.pi / 2 if k == 0 else 0
            _band(ax[k], self.s, self.cases["mean"][key] + off, INK, "mean")
            _band(ax[k], self.s, self.cases["psi-"][key] + off, MODE_LO, r"$x_\psi=-1\,$sd",
                  lw=1.1, alpha=0.12, ls="--")
            _band(ax[k], self.s, self.cases["psi+"][key] + off, MODE_HI, r"$x_\psi=+1\,$sd",
                  lw=1.1, alpha=0.12, ls="--")
            ax[k].set_ylabel(lab)
            ax[k].axvline(0, color=MUTED, lw=0.7)
        ax[1].axhline(0, color=MUTED, lw=0.7)
        ax[1].set_yscale("symlog", linthresh=1)
        if self.s_epoch is not None:
            band = np.asarray(self.run.data["band"])
            for b in (1, 2):
                se = self.s_epoch[band == b]
                ax[1].plot(se, np.full(se.size, 0.0), "|", ms=8, alpha=0.25,
                           color=BAND[b], transform=ax[1].get_xaxis_transform())
        ax[1].set_xlabel("arclength $s$  [mag]   (ticks: epochs, g and r)")
        ax[0].legend(loc="best")
        ax[0].set_title("Turning: tangent angle and curvature")
        save(fig, out, "B6_turning", paper=True)

    def traversal(self, out):
        """B7: ln ds/dp and s(p)."""
        fig, ax = plt.subplots(2, 1, figsize=(6.4, 6), sharex=True)
        for k, key, lab in ((0, "ln_rate", r"$\ln\, ds/dp$"), (1, "s_of_p", r"$s(p)$  [mag]")):
            _band(ax[k], self.p, self.cases["mean"][key], INK, "mean")
            _band(ax[k], self.p, self.cases["p-"][key], MODE_LO, r"$x_p=-1\,$sd",
                  lw=1.1, alpha=0.12, ls="--")
            _band(ax[k], self.p, self.cases["p+"][key], MODE_HI, r"$x_p=+1\,$sd",
                  lw=1.1, alpha=0.12, ls="--")
            ax[k].set_ylabel(lab)
            ax[k].axvline(0, color=MUTED, lw=0.7)
        ax[1].set_xlabel("rest-frame phase $p$  [d]")
        ax[0].legend(loc="best")
        ax[0].set_title("Traversal: speed along the track")
        save(fig, out, "B7_traversal", paper=True)

    def lightcurves(self, out):
        """B8: g, r, g-r of the mean object, and what each mode does."""
        fig, ax = plt.subplots(3, 2, figsize=(9, 8), sharex=True)
        for j, (lo, hi, name) in enumerate((("p-", "p+", "x_p"), ("psi-", "psi+", r"x_\psi"))):
            for i, f in enumerate((lambda c: c["mag_g"], lambda c: c["mag_r"],
                                   lambda c: c["mag_g"] - c["mag_r"])):
                a = ax[i, j]
                _band(a, self.p, f(self.cases["mean"]), INK, "mean")
                _band(a, self.p, f(self.cases[lo]), MODE_LO, f"${name}=-1\\,$sd", lw=1.1,
                      alpha=0.12, ls="--")
                _band(a, self.p, f(self.cases[hi]), MODE_HI, f"${name}=+1\\,$sd", lw=1.1,
                      alpha=0.12, ls="--")
                if i < 2:
                    a.invert_yaxis()
                a.axvline(0, color=MUTED, lw=0.7)
            ax[0, j].set_title(f"mode ${name}$")
            ax[0, j].legend(loc="lower center")
            ax[2, j].set_xlabel("rest-frame phase $p$  [d]")
        ax[0, 0].set_ylabel(r"$g - g_{\max}$")
        ax[1, 0].set_ylabel(r"$r - r(t_{g\,\max})$")
        ax[2, 0].set_ylabel(r"$g - r - c$")
        save(fig, out, "B8_mean_lightcurves", paper=True)

    def cmagic(self, out):
        """B9: g against g - r along the mean track; the slope lambda and the
        zeros of kappa against phase.

        lambda = dg/d(g - r) = cos psi / (cos psi - sin psi), Section 6.  psi
        and kappa come from Stan on the arclength grid and are carried to
        phase through each draw's own s(p), by interpolation only.  Every
        zero of kappa after peak is reported, not just the first: at this
        order the first one sits inside the peak hairpin."""
        m = self.cases["mean"]
        p, s = self.p, self.s
        psi_p = np.array([np.interp(m["s_of_p"][k], s, m["psi"][k]) for k in range(len(m["psi"]))])
        kap_p = np.array([np.interp(m["s_of_p"][k], s, m["kappa"][k]) for k in range(len(m["psi"]))])
        lam = np.cos(psi_p) / (np.cos(psi_p) - np.sin(psi_p))
        zeros = []                      # (draw, phase) of each sign change after peak
        for k, row in enumerate(kap_p):
            j = np.flatnonzero((p[:-1] > 0) & (np.sign(row[:-1]) != np.sign(row[1:])))
            for i in j:
                zeros.append(p[i] - row[i] * (p[i + 1] - p[i]) / (row[i + 1] - row[i]))
        zeros = np.array(zeros)
        km = np.median(kap_p, 0)
        jz = np.flatnonzero((p[:-1] > 0) & (np.sign(km[:-1]) != np.sign(km[1:])))
        zmed = [p[i] - km[i] * (p[i + 1] - p[i]) / (km[i + 1] - km[i]) for i in jz]
        fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.4))
        g, gr = m["mag_g"], m["mag_g"] - m["mag_r"]
        for r in range(min(60, len(g))):
            ax[0].plot(gr[r], g[r], color=MUTED, lw=0.4, alpha=0.35)
        gx, gy = np.median(gr, 0), np.median(g, 0)
        ax[0].plot(gx, gy, color=INK, lw=2)
        for t in PHASE_TICKS:
            j = np.argmin(np.abs(p - t))
            ax[0].plot(gx[j], gy[j], "o", ms=5, color=INK, mec="white", mew=1)
            ax[0].annotate(f"{t:+d} d", (gx[j], gy[j]), xytext=(6, -3),
                           textcoords="offset points", fontsize=7)
        for z in zmed:
            j = np.argmin(np.abs(p - z))
            ax[0].plot(gx[j], gy[j], "D", ms=6, color=MODE_HI, mec="white", mew=1)
        ax[0].invert_yaxis()
        ax[0].set_xlabel(r"$g - r - c$  [mag]")
        ax[0].set_ylabel(r"$g - g_{\max}$  [mag]")
        ax[0].set_title("Colour-magnitude view (diamonds: zeros of $\\kappa$)")
        post = p >= 0
        _band(ax[1], p[post], lam[:, post], INK, r"$\lambda=dg/d(g-r)$")
        ax[1].set_ylim(-4, 8)
        ax[1].axhline(0, color=MUTED, lw=0.7)
        for z in zmed:
            ax[1].axvline(z, color=MODE_HI, lw=1)
        if zeros.size:
            ax[1].hist(zeros, bins=np.arange(0, p[-1] + 0.5, 0.5), bottom=-4,
                       weights=np.full(zeros.size, 3.0 / len(kap_p)), color=MODE_HI, alpha=0.35)
        ax[1].set_xlabel("rest-frame phase $p$  [d]")
        ax[1].set_ylabel(r"CMAGIC slope $\lambda$ (poles: $g-r$ stationary)")
        ax[1].set_title("zeros of $\\kappa$ (median): " +
                        ", ".join(f"{z:+.1f} d" for z in zmed) + "; histogram: per draw")
        ax[1].legend(loc="upper right")
        fig.suptitle(f"Kpsi = {self.run.data['Kpsi']}, Kc = {self.run.data.get('Kc', '-')}: "
                     "resolution near peak is coarse, zeros of kappa are provisional",
                     fontsize=8, color=MUTED, y=0.995)
        save(fig, out, "B9_cmagic", paper=True)
        return np.array(zmed), zeros
