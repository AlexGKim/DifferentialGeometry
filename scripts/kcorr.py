"""K-correction of the fitted curves, applied after the fit and never inside it.

K_b(p, z) = m_b(template observed at redshift z) - m_b(template at z = 0) at rest-frame
phase p, distance modulus excluded, for the Hsiao template through the ZTF filters.
Subtract it from the model magnitudes before reading a distance.  It is computed for no
host dust.  ``python scripts/kcorr.py`` prints the table at z = 0.05.
"""
from functools import lru_cache

import numpy as np
import sncosmo

BANDS = ("ztfg", "ztfr", "ztfi")
Z_GRID = np.linspace(0.0, 0.05, 6)


def _mags(z, phase, dwave=5.0):
    source = sncosmo.get_source("hsiao")
    out = []
    for name in BANDS:
        band = sncosmo.get_bandpass(name)
        wave = np.arange(band.minwave() + 1.0, band.maxwave(), dwave)
        # observed f_lambda = f_rest(lambda / (1 + z)) / (1 + z); photon-counting filters
        flux = source.flux(phase, wave / (1.0 + z)) / (1.0 + z)
        out.append(-2.5 * np.log10((flux * wave * band(wave)).sum(axis=1)))
    return np.array(out)


@lru_cache(maxsize=8)
def _table(phase):
    phase = np.array(phase)
    rest = _mags(0.0, phase)
    return np.array([_mags(z, phase) - rest for z in Z_GRID])


def kcorr(z, phase):
    """K in magnitudes, shape (3 bands, len(phase)); phase in rest-frame days from g maximum."""
    if not 0.0 <= z <= Z_GRID[-1]:
        raise ValueError(f"z = {z} is outside [0, {Z_GRID[-1]}]")
    table = _table(tuple(np.asarray(phase, float)))
    j = min(int(np.searchsorted(Z_GRID, z, side="right")) - 1, len(Z_GRID) - 2)
    r = (z - Z_GRID[j]) / (Z_GRID[j + 1] - Z_GRID[j])
    return (1 - r) * table[j] + r * table[j + 1]


if __name__ == "__main__":
    phases = np.array([-10.0, 0.0, 8.0, 15.0, 26.0])
    print("phase", *(f"{p:7.0f}" for p in phases))
    for name, row in zip(BANDS, kcorr(0.05, phases)):
        print(name, *(f"{v:+7.3f}" for v in row))
