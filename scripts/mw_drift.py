"""How far Galactic dust is from a translation in ZTF g, r, measured on
templates (a systematic, never a fit input; CLAUDE.md commitment 3).

    python scripts/mw_drift.py

F99 at R_V = 3.1 applied in the observer frame, as sncosmo applies it to
SALT2, at E(B-V)_true = 0.86 E(B-V)_SFD (Schlafly & Finkbeiner 2011), so every
coefficient below is per unit of the catalogue's raw ``mwebv``.

1. A_b / E for a 7000 K source (the SF11 convention scripts/oos_dispersion.py
   uses) against the SN Ia spectrum at the phases where quantities are read:
   0 d (where colr's translation is anchored) and +16.7 d (the kappa = 0 phase
   the dispersion step evaluates m_g at).
2. The drift A_b(p) - A_b(g max) over [-12, +40] d.
3. What the drift does to the track: max |kappa| over +10..+30 d and the
   chord slope dg/d(g-r) over +20..+35 d, at E(B-V)_SFD = 0, 0.1, 0.3, 1.06
   (the sample maximum).

(3) differentiates a cubic spline through the SALT2 template, whose phase
grid puts wiggles in kappa: its zeros land on grid features (+16.98 d for
every x1) and are not read.  Only changes with E at fixed x1, z are, the
wiggles being common to both; what the drift does to x_psi through the
model's own basis is scripts/floors.py's measurement.
"""

import numpy as np
import sncosmo
from scipy.interpolate import CubicSpline

SF = 0.86
P = np.linspace(-12, 40, 1041)
H, C, K = 6.626e-27, 2.998e10, 1.381e-16


def band_R(band, flux_of_wave, ebv=0.01):
    bp = sncosmo.get_bandpass(band)
    w = np.linspace(bp.wave.min(), bp.wave.max(), 2000)
    t = np.interp(w, bp.wave, bp.trans)
    F = flux_of_wave(w)
    A = sncosmo.F99Dust(r_v=3.1)
    A.set(ebv=SF * ebv)
    trans = A.propagate(w, np.ones_like(w))
    return float(-2.5 * np.log10(np.trapezoid(F * trans * t * w, w) / np.trapezoid(F * t * w, w)) / ebv)


def track(z, E, **par):
    m = sncosmo.Model("salt2", effects=[sncosmo.F99Dust(r_v=3.1)], effect_names=["mw"],
                      effect_frames=["obs"])
    m.set(z=z, t0=0.0, mwebv=SF * E, **par)
    t = P * (1 + z)
    return m.bandmag("ztfg", "ab", t), m.bandmag("ztfr", "ab", t)


def geometry(g, r):
    G, R = CubicSpline(P, g), CubicSpline(P, r)
    g1, r1, g2, r2 = G(P, 1), R(P, 1), G(P, 2), R(P, 2)
    sp = np.hypot(g1, r1)
    kap = (g1 * r2 - r1 * g2) / sp ** 3
    w = (P >= 10) & (P <= 30)
    lin = (P >= 20) & (P <= 35)
    chord = np.polyfit((g - r)[lin], g[lin], 1)[0]
    return np.abs(kap[w]).max(), chord


def main():
    print("1. A_b / E(B-V)_SFD")
    bb = lambda w: 1 / (w * 1e-8) ** 5 / np.expm1(H * C / (w * 1e-8 * K * 7000.0))
    src = sncosmo.get_source("salt2")
    for b in ("ztfg", "ztfr"):
        r0 = band_R(b, bb)
        row = [band_R(b, lambda w, ph=ph: src.flux(ph, w)) for ph in (0.0, 16.7, 30.0)]
        print(f"  {b}: 7000 K {r0:.3f};  SN 0 d {row[0]:.3f}, +16.7 d {row[1]:.3f}, +30 d {row[2]:.3f}"
              f"  (ratio to 7000 K {row[0]/r0:.3f}, {row[1]/r0:.3f}, {row[2]/r0:.3f})")

    print("\n2-3. drift and geometry (SALT2 x1, z; E = E(B-V)_SFD)")
    print("  x1    z     E   | drift g [min,max]   drift r [min,max] | max|k| 10-30d  chord 20-35d")
    for z in (0.0, 0.03):
        for x1 in (-2.0, 0.0, 1.5):
            g0, r0 = track(z, 0.0, x1=x1)
            ig = np.nanargmin(g0)
            for E in (0.0, 0.1, 0.3, 1.06):
                g, r = track(z, E, x1=x1)
                dg = (g - g0) - (g - g0)[ig]
                dr = (r - r0) - (r - r0)[ig]
                km, ch = geometry(g, r)
                print(f"  {x1:+.1f} {z:.2f} {E:5.2f} | [{np.nanmin(dg):+.3f},{np.nanmax(dg):+.3f}]     "
                      f"[{np.nanmin(dr):+.3f},{np.nanmax(dr):+.3f}]     | {km:8.3f}     {ch:7.3f}")


if __name__ == "__main__":
    main()
