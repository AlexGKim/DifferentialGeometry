"""Starting points for rot_mean3 (model-definition.tex Section 5: SALT2 places them).

    python scripts/iband_inits.py --data runs/iband-n60/data-gri.json --start runs/iband-n60/salt-start.json \
        --chains 4 --out runs/iband-n60/gri

The mean curve (b_til, d_til, e_til, and x_s through b_0) is the SALT2 track's
fit of scripts/iband_salt_start.py.  Per object: m_peak, g - r and r - i at the
SALT2 g maximum on the observed scale (Galactic dust at 0.86 E(B-V)_SFD, as
per_sn_start), delta_t = t_g - t0, x_s at zero deviation.  Chain c > 1 adds
jitter so the chains start dispersed (sd 0.05 mag, 0.3 d, 0.1 in x_s, 0.02 in
sigma_b's log, and 3% of each mean-curve coefficient's size plus 0.01).
"""
import argparse
import json
from pathlib import Path

import numpy as np


def salt_place(row):
    from dgsn.salt.tracks import SFD_TO_TRUE, _model, g_maximum
    ebv = SFD_TO_TRUE * float(row.mwebv) if np.isfinite(row.mwebv) else 0.0
    m = _model("salt2", ebv=ebv)
    m.set(z=float(row.redshift), t0=float(row.t0), x0=float(row.x0), x1=float(row.x1), c=float(row.c))
    if m.param_names.count("mwebv"):
        m.set(mwebv=ebv)
    tg = g_maximum(m, float(row.t0), 5.0 * (1 + float(row.redshift)))
    g, r, i = (float(m.bandmag(b, "ab", tg)) for b in ("ztfg", "ztfr", "ztfi"))
    return dict(m_peak=g, colr=g - r, cri=r - i, delta_t=tg - float(row.t0))


def start_point(d, salt, rng, jitter=0.0, place=None):
    """Constrained parameters of rot_mean3.  ``place``: per-object dicts from
    salt_place (default: m_peak from the data's m_bright, colours 0 and 0.3)."""
    nb, Ns, Ni = d["n_band"], d["N_sn"], d["N_i"]
    S = salt[f"n{nb}"]
    sq = np.sqrt(np.arcsinh(d["pmax"] / d["delta_p"]) - np.arcsinh(d["pmin"] / d["delta_p"]))
    j = lambda n, sd: jitter * sd * rng.standard_normal(n)
    stz = lambda v: np.asarray(v) - np.mean(v)
    if place is None:
        mb = np.asarray(d["m_bright"], float); mb = np.where(np.isfinite(mb), mb, np.nanmedian(mb))
        place = [dict(m_peak=m, colr=0.0, cri=0.3, delta_t=0.0) for m in mb]
    mp = np.array([q["m_peak"] for q in place]) + j(Ns, 0.05)
    cl = np.array([q["colr"] for q in place]) + j(Ns, 0.05)
    dtt = np.clip(np.array([q["delta_t"] for q in place]) + j(Ns, 0.3), -2.9, 2.9)
    coef = lambda v: np.asarray(v, float) + j(len(v), 1.0) * (0.03 * np.abs(v) + 0.01)
    p = dict(b_til=coef(S["b_til"]), d_til=coef(S["d_til"]),
             m_peak=np.clip(mp, 5.5, 29.5), c_bar=float(np.mean(cl)), c_dev=stz(cl),
             b_0=float(S["x_s_tot"][0] * sq + jitter * 0.1 * rng.standard_normal()),
             x_s=stz(j(Ns, 0.1)), mu_delta=float(np.mean(dtt)), d_dev=stz(dtt),
             sigma_b=0.05 * np.exp(j(nb, 0.02)),
             z_zp=j(d["N_grp"], 0.3), z_off=j(d["N_grp"], 0.3))
    if nb == 3:
        p["e_til"] = coef(S["e_til"])
    if Ni > 0:
        idx = np.asarray(d["i_index"])
        ci = np.array([place[n]["cri"] for n in range(Ns) if idx[n] > 0]) + j(Ni, 0.05)
        p["ci_bar"] = [float(np.mean(ci))]; p["ci_dev"] = stz(ci)
    return p


def main():
    from dgsn.data.sample import analysis_sample
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--start", required=True)
    ap.add_argument("--names", default=None); ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = json.loads(Path(a.data).read_text()); salt = json.loads(Path(a.start).read_text())
    names = json.loads(Path(a.names or Path(a.data).parent / "names.json").read_text())
    A = analysis_sample()
    place = [salt_place(A.loc[n]) for n in names]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "place.json").write_text(json.dumps(dict(zip(names, place))))
    for c in range(1, a.chains + 1):
        p = start_point(d, salt, np.random.default_rng(c), jitter=0.0 if c == 1 else 1.0, place=place)
        (out / f"init-{c}.json").write_text(json.dumps({k: np.asarray(v).tolist() for k, v in p.items()}))
    print(f"{out}: {a.chains} starts for {len(names)} objects")


if __name__ == "__main__":
    main()
