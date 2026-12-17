"""Per-chip calibration groups for ``stan/rot_xgq.stan`` (2026-12-05).

A group is one (object, band, field/rcid).  In each (object, band) the group
with the most likelihood epochs is the reference and gets index 0, which
carries no term: its zero point is ``m_peak`` (and ``colr``).  Every other
group gets an index 1..N_grp and, in the Stan program, a flux scale
``1 + zp_sd[b] z_zp`` and an offset ``off_sd[b] z_off``.

The widths are measured, not fitted: a Gaussian variance-components fit to
12,111 disjoint same-night pairs (under 72 min apart, so the model curve
cancels) of the 552-object analysis sample, with a per-exposure fractional
term, a per-group scale and a per-group offset fitted jointly per band.
``scripts/multifield_pairs.py`` writes the pairs.
"""

from __future__ import annotations

import numpy as np

# (g, r).  Fractional scale per group, and offset per group in flux units at ZP = 30.
# scripts/multifield_varcomp.py on the 552-object pairs, "all" row (2026-12-05).  r's scale trades
# against r's offset (worth 49 in 2 dlnL given the offset) and moves by ~10% with the pairing rule.
ZP_SD = (0.0261, 0.0170)
OFF_SD = (584.0, 1412.0)
# (g, r, i) for the g/r/i programs.  i from the same script on the pairs with
# ztfi added (``multifield_pairs.py --bands ztfg ztfr ztfi``), "all" row,
# 2026-12-12: 87 blocks, 795 pairs; sc 0.0196, sa 123, the offset not
# detected (2 dlnL 0.0 given the scale).  g and r keep their recorded values.
ZP_SD_GRI = ZP_SD + (0.0196,)
OFF_SD_GRI = OFF_SD + (123.0,)


def chip_groups(groups, bands) -> tuple[np.ndarray, int]:
    """``grp`` per epoch, flat over objects, and ``N_grp``.

    ``groups`` and ``bands`` are per-object sequences of per-epoch arrays (the
    ``group`` and ``band`` of ``likelihood_epochs``), in the order the epochs
    are stacked.  Ties for the reference go to the label that sorts first, so
    the assignment is deterministic."""
    out, k = [], 0
    for lab, bnd in zip(groups, bands):
        lab = np.asarray(lab).astype(str)
        bnd = np.asarray(bnd)
        g = np.zeros(len(lab), dtype=int)
        for b in np.unique(bnd):
            sel = bnd == b
            names, counts = np.unique(lab[sel], return_counts=True)
            ref = names[np.lexsort((names, -counts))[0]]
            for nm in names:
                if nm == ref:
                    continue
                k += 1
                g[sel & (lab == nm)] = k
        out.append(g)
    return (np.concatenate(out) if out else np.zeros(0, int)), k


def chip_data(groups, bands, zp_sd=ZP_SD, off_sd=OFF_SD) -> dict:
    """The four data keys of rot_xgq's per-chip calibration."""
    grp, n = chip_groups(groups, bands)
    return dict(N_grp=int(n), grp=grp.astype(int), zp_sd=[float(x) for x in zp_sd],
                off_sd=[float(x) for x in off_sd])
