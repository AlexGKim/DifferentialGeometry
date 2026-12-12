"""How one supernova's photometry differs between the ZTF fields and chips that saw it.

A supernova in the overlap of two ZTF fields is measured on two difference-image
pipelines with different reference images, so each (field, rcid, band) group
carries its own baseline and its own calibration.  This script asks what that
does to the likelihood epochs (``dgsn.data.epochs.likelihood_epochs``'s mask),
model-free, using pairs of same-band epochs taken within ``--dt-max`` minutes,
where the supernova cannot have changed:

* **cross-group pairs** (different field or rcid) see both the per-exposure
  noise and anything tied to the reference image -- an additive baseline
  offset, a zero-point difference;
* **same-group pairs** (repeat exposures on one chip) share the reference, so
  the same statistic on them is the control.

For each pair, d = f1 - f2 and s = sqrt(e1^2 + e2^2).  Reported:

1. how many objects and epochs are multi-group at all;
2. rms of d/s by flux, cross-group against same-group -- a ratio above one at
   low flux is an additive term, at high flux a fractional one;
3. the fractional per-exposure scatter at high signal-to-noise,
   sqrt((var(d) - mean s^2) / 2) / f, for both kinds of pair;
4. per (object, band, group pair) with at least ``--min-pairs`` pairs, the
   weighted-mean difference, its significance, and the same over DR2's own
   offset uncertainty -- the coherent additive offset DR2's baseline missed;
5. the requested objects' groups and pairs in full.

Read-only over the archive; writes CSVs under ``--out`` (default
``runs/multifield``, gitignored -- the per-epoch rows are DR2 data).

    python scripts/multifield_pairs.py --show ZTF19abaosan
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from dgsn.data.sample import QUALITY_MASK, analysis_sample, light_curve, stage3_sample
from dgsn.stan import data as D

BANDS = ["ztfg", "ztfr"]   # a list so that --bands can set it in place


def epochs(name: str, t0: float, z: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The likelihood epochs (same mask as ``likelihood_epochs``) and the
    baseline epochs, both with their group columns."""
    lc = light_curve(name)
    lc["phase"] = (lc.mjd - t0) / (1 + z)
    good = lc["filter"].isin(BANDS) & ((lc.flag.astype(int) & QUALITY_MASK) == 0)
    base = lc.loc[good & (lc.in_baseline.astype(int) == 1)].copy()
    sel = lc.loc[
        good
        & (lc.in_baseline.astype(int) == 0)
        & (lc.phase >= D.DATA_WINDOW[0])
        & (lc.phase <= D.DATA_WINDOW[1])
    ].copy()
    for df in (sel, base):
        df["group"] = df.field_id.astype(int).astype(str) + "/" + df.rcid.astype(int).astype(str)
        df["ztfname"] = name
    return sel, base


def pairs(sel: pd.DataFrame, dt_max_days: float) -> pd.DataFrame:
    rows = []
    for (_, band), b in sel.groupby(["ztfname", "filter"]):
        b = b.sort_values("mjd")
        mjd, f, e, g, ph = (b[c].to_numpy() for c in ("mjd", "flux", "flux_err", "group", "phase"))
        for i, j in combinations(range(len(b)), 2):
            if abs(mjd[j] - mjd[i]) > dt_max_days:
                continue
            # order the two groups so that d has a fixed sign per group pair
            a, c = (i, j) if g[i] <= g[j] else (j, i)
            w = np.array([e[a] ** -2, e[c] ** -2])
            rows.append(dict(
                ztfname=b.ztfname.iat[0], band=band, phase=ph[a],
                g1=g[a], g2=g[c], cross=g[a] != g[c],
                f1=f[a], e1=e[a], f2=f[c], e2=e[c],
                d=f[a] - f[c], s=np.hypot(e[a], e[c]),
                fbar=(w[0] * f[a] + w[1] * f[c]) / w.sum(),
                dt_min=abs(mjd[c] - mjd[a]) * 1440.0,
            ))
    return pd.DataFrame(rows)


def by_flux(p: pd.DataFrame) -> pd.DataFrame:
    """rms(d/s) and robust rms in bins of the pair's signal-to-noise."""
    snr = p.fbar / (p.s / np.sqrt(2))
    bins = [-np.inf, 3, 10, 30, 100, np.inf]
    out = []
    for cross in (False, True):
        q = p[p.cross == cross]
        cut = pd.cut(snr[q.index], bins)
        for k, r in q.groupby(cut, observed=True):
            zz = r.d / r.s
            out.append(dict(cross=cross, snr_bin=str(k), n=len(r),
                            rms_z=np.sqrt(np.mean(zz ** 2)),
                            mad_z=1.4826 * np.median(np.abs(zz - np.median(zz))),
                            frac_gt3=np.mean(np.abs(zz) > 3)))
    return pd.DataFrame(out)


def fractional(p: pd.DataFrame, min_snr: float = 50.0) -> pd.DataFrame:
    """Per-exposure fractional scatter beyond the quoted errors at high S/N."""
    out = []
    snr = p.fbar / (p.s / np.sqrt(2))
    for (cross, band), q in p[snr > min_snr].groupby(["cross", "band"]):
        r = q.d / q.fbar
        excess = np.mean(q.d ** 2 - q.s ** 2) / 2
        rob = (1.4826 * np.median(np.abs(r - np.median(r)))) ** 2 / 2 - np.median((q.s / q.fbar) ** 2) / 2
        out.append(dict(cross=cross, band=band, n=len(q),
                        median_frac_d=np.median(r),
                        frac_scatter_mean=np.sqrt(max(np.mean((q.d ** 2 - q.s ** 2) / q.fbar ** 2) / 2, 0)),
                        frac_scatter_robust=np.sqrt(max(rob, 0)),
                        abs_excess_rms=np.sqrt(max(excess, 0))))
    return pd.DataFrame(out)


def offsets(p: pd.DataFrame, groups: pd.DataFrame, min_pairs: int) -> pd.DataFrame:
    """Coherent difference per (object, band, group pair)."""
    out = []
    for (n, band, g1, g2), q in p[p.cross].groupby(["ztfname", "band", "g1", "g2"]):
        if len(q) < min_pairs:
            continue
        w = q.s ** -2
        mean = np.sum(w * q.d) / w.sum()
        err = w.sum() ** -0.5
        u1 = groups.loc[(n, band, g1), "offset_unc"]
        u2 = groups.loc[(n, band, g2), "offset_unc"]
        # fractional alternative: d/fbar at S/N > 10
        hi = q[q.fbar > 10 * q.s]
        lo = q[q.fbar < 20 * q.s]   # where an additive term is not swamped by a fractional one
        wl = lo.s ** -2
        mean_lo = np.sum(wl * lo.d) / wl.sum() if len(lo) else np.nan
        err_lo = wl.sum() ** -0.5 if len(lo) else np.nan
        out.append(dict(ztfname=n, band=band, g1=g1, g2=g2, n_pairs=len(q),
                        mean_d=mean, err_d=err, z_mean=mean / err,
                        chi2_dof_about_mean=np.sum(w * (q.d - mean) ** 2) / max(len(q) - 1, 1),
                        dr2_offset_unc=np.hypot(u1, u2), z_vs_dr2=mean / np.hypot(u1, u2),
                        n_base1=groups.loc[(n, band, g1), "n_base"],
                        n_base2=groups.loc[(n, band, g2), "n_base"],
                        n_faint=len(lo), mean_d_faint=mean_lo, z_faint=mean_lo / err_lo,
                        z_faint_vs_dr2=mean_lo / np.hypot(u1, u2),
                        frac_d_bright=np.median(hi.d / hi.fbar) if len(hi) else np.nan,
                        n_bright=len(hi)))
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dt-max", type=float, default=72.0, help="minutes")
    ap.add_argument("--min-pairs", type=int, default=3)
    ap.add_argument("--show", nargs="*", default=["ZTF19abaosan"])
    ap.add_argument("--n-per-fifth", type=int, default=12,
                    help="stage-3 subset to flag: 12 per fifth is the 60-object sample")
    ap.add_argument("--out", type=Path, default=Path("runs/multifield"))
    ap.add_argument("--bands", nargs="+", default=["ztfg", "ztfr"],
                    help="ztfg ztfr by default; add ztfi for the g/r/i widths (2026-12-12)")
    a = ap.parse_args()
    BANDS[:] = a.bands
    a.out.mkdir(parents=True, exist_ok=True)

    s = analysis_sample()
    st3 = set(stage3_sample(n_per_fifth=a.n_per_fifth))
    sels, bases = [], []
    for name, r in s.iterrows():
        sel, base = epochs(name, r.t0, r.redshift)
        sels.append(sel)
        bases.append(base)
    sel = pd.concat(sels, ignore_index=True)
    base = pd.concat(bases, ignore_index=True)

    gcols = ["ztfname", "filter", "group"]
    groups = sel.groupby(gcols).agg(
        n_epochs=("flux", "size"), flux_offset=("flux_offset", "first"),
        offset_unc=("offset_unc", "first"), err_scale=("err_scale", "first"),
        n_offset_values=("flux_offset", "nunique"))
    nb = base.groupby(gcols).size().rename("n_base")
    bstat = base.groupby(gcols).apply(
        lambda b: pd.Series(dict(base_mean=np.average(b.flux, weights=b.flux_err ** -2),
                                 base_chi2_dof=np.mean((b.flux / b.flux_err) ** 2))),
        include_groups=False)
    groups = groups.join(nb).join(bstat)
    groups["n_base"] = groups.n_base.fillna(0).astype(int)
    groups.index = groups.index.set_names(["ztfname", "band", "group"])
    groups.to_csv(a.out / "groups.csv")

    print(f"analysis sample {len(s)} objects ({len(st3)} in stage-3 sample); "
          f"{len(sel)} likelihood epochs")
    ng = groups.reset_index().groupby(["ztfname", "band"]).size().unstack()
    for band in BANDS:
        print(f"  {band}: groups per object {ng[band].value_counts().sort_index().to_dict()}")
    multi = ng.max(axis=1) > 1
    ep_multi = sel.ztfname.isin(ng.index[multi]).mean()
    print(f"  objects with >1 group in some band: {multi.sum()} "
          f"({multi.mean():.0%}); they hold {ep_multi:.0%} of epochs")
    print(f"  stage-3 objects multi-group: {multi[multi.index.isin(st3)].sum()} of {len(st3)}")
    print(f"  groups with no baseline epochs: {(groups.n_base == 0).sum()} of {len(groups)}; "
          f"with <5: {(groups.n_base < 5).sum()}")
    print(f"  flux_offset constant within each group: {(groups.n_offset_values == 1).all()}")
    print(f"  DR2 offset_unc: median {groups.offset_unc.median():.0f}, "
          f"90th pct {groups.offset_unc.quantile(0.9):.0f}")
    print(f"  baseline chi2/dof about zero: median {groups.base_chi2_dof.median():.2f}")

    p = pairs(sel, a.dt_max / 1440.0)
    p["stage3"] = p.ztfname.isin(st3)
    p.to_csv(a.out / "pairs.csv", index=False)
    print(f"\npairs within {a.dt_max:.0f} min: {len(p)} "
          f"({p.cross.sum()} cross-group, {(~p.cross).sum()} same-group)")
    print("\nrms of d/s by pair S/N (cross = different field or chip):")
    print(by_flux(p).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nfractional per-exposure scatter beyond quoted errors, S/N > 50:")
    print(fractional(p).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    o = offsets(p, groups, a.min_pairs)
    o.to_csv(a.out / "offsets.csv", index=False)
    if len(o):
        print(f"\ncoherent offsets, {len(o)} (object, band, group pair) with >= {a.min_pairs} pairs:")
        print(f"  |z_mean| > 3: {(o.z_mean.abs() > 3).sum()}  > 5: {(o.z_mean.abs() > 5).sum()}")
        print(f"  |mean_d| > 2 x DR2 offset_unc: {(o.z_vs_dr2.abs() > 2).sum()}")
        print(f"  faint pairs only (S/N < 20): |z| > 3: {(o.z_faint.abs() > 3).sum()}, "
              f"|mean| > 2 x DR2 offset_unc: {(o.z_faint_vs_dr2.abs() > 2).sum()}")
        print(f"  chi2/dof about the mean: median {o.chi2_dof_about_mean.median():.2f}")
        print(f"  median |frac_d_bright|: {o.frac_d_bright.abs().median():.4f}")
        print("  the 15 most significant on faint pairs:")
        print(o.reindex(o.z_faint.abs().sort_values(ascending=False).index).head(15).to_string(
            index=False, float_format=lambda x: f"{x:.2f}"))

    for name in a.show:
        if name not in set(sel.ztfname):
            print(f"\n{name}: not in the analysis sample")
            continue
        print(f"\n==== {name} groups")
        print(groups.loc[name].to_string(float_format=lambda x: f"{x:.1f}"))
        q = p[p.ztfname == name].sort_values(["band", "phase"])
        print(f"==== {name} pairs")
        print(q[["band", "phase", "g1", "g2", "f1", "e1", "f2", "e2", "d", "s", "dt_min"]].to_string(
            index=False, float_format=lambda x: f"{x:.1f}"))
        print(f"==== {name} cross-group pairs, d/s vs flux")
        c = q[q.cross]
        if len(c):
            print(f"  weighted mean d {np.average(c.d, weights=c.s**-2):.0f}, "
                  f"rms d/s {np.sqrt(np.mean((c.d / c.s) ** 2)):.2f}, "
                  f"corr(d, fbar) {np.corrcoef(c.d, c.fbar)[0, 1]:.2f}")


if __name__ == "__main__":
    main()
