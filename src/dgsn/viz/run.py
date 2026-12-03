"""A finished fit, read once: its draws, its data dict and its object names.

Everything the figures need comes from the run directory, so the same code
draws any run that left the same files behind:

    <run>/data.json                 the data dict the program was given
    <run>/<program>-<k>.csv[.gz]    CmdStan output, one file per chain
  or
    <run>/draws.csv[.gz] | draws.parquet
                                    any other sampler's draws, one row per draw,
                                    CmdStan's column names ("a.1", "x_psi.14"),
                                    plus integer columns ``chain`` and ``draw``.

The second form is the contract for a non-Stan sampler (JAX, BridgeStan): it
has to write the transformed parameters and generated quantities under the
names rot_xgq.stan gives them, which is what the variant table in
``variants.py`` reads.

Warmup rows are dropped whenever the CSV header says they were saved: a corner
plot that pools adaptation with the posterior shows clusters the fit does not
have (scripts/plot_fit.py records the case).
"""

from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

SAMPLER_COLS = ("lp__", "accept_stat__", "stepsize__", "treedepth__",
                "n_leapfrog__", "divergent__", "energy__")


def _open(p: Path):
    return gzip.open(p, "rt") if p.suffix == ".gz" else open(p)


def _chain_files(run: Path) -> list[Path]:
    got = sorted(p for p in run.iterdir()
                 if re.fullmatch(r".+-[0-9]+\.csv(\.gz)?", p.name)
                 and not p.name.startswith("draws"))
    return got


def _chain_number(p: Path) -> int:
    return int(re.search(r"-([0-9]+)\.csv", p.name).group(1))


def _read_cmdstan(p: Path) -> tuple[pd.DataFrame, dict]:
    meta, header = {}, None
    with _open(p) as fh:
        for line in fh:
            if line.startswith("#"):
                t = line.lstrip("# ").strip().replace(" ", "")
                for key in ("num_warmup", "num_samples", "save_warmup", "max_depth",
                            "model"):
                    if t.startswith(key + "="):
                        meta[key] = t.split("=", 1)[1].split("(")[0]
                continue
            header = line
            break
    df = pd.read_csv(p, comment="#", engine="c", low_memory=False)
    df = df.apply(pd.to_numeric, errors="coerce").dropna(how="any", subset=["lp__"])
    saved = meta.get("save_warmup", "0") not in ("0", "false")
    warm = int(meta.get("num_warmup", 0))
    if saved and warm:
        df = df.iloc[warm:]
    return df.reset_index(drop=True), meta


@dataclass
class Run:
    path: Path
    data: dict
    draws: pd.DataFrame            # post-warmup, with 'chain' and 'draw'
    meta: dict = field(default_factory=dict)
    names: list[str] | None = None

    # ------------------------------------------------------------------
    @property
    def n_sn(self) -> int:
        return int(self.data["N_sn"])

    @property
    def chains(self) -> list[int]:
        return sorted(int(c) for c in self.draws.chain.unique())

    def label(self, i: int) -> str:
        """1-based object index -> a printable label."""
        nm = self.names[i - 1] if self.names else None
        return f"{i}  {nm}" if nm else f"object {i}"

    def col(self, name: str) -> np.ndarray:
        return self.draws[name].to_numpy()

    def vec(self, stem: str, n: int | None = None, rows=None) -> np.ndarray:
        """(draws, n) array of ``stem.1 .. stem.n``; n inferred if None."""
        if n is None:
            n = 0
            while f"{stem}.{n + 1}" in self.draws.columns:
                n += 1
        cols = [f"{stem}.{k}" for k in range(1, n + 1)]
        d = self.draws if rows is None else self.draws.iloc[rows]
        return d[cols].to_numpy()

    def by_chain(self, name: str) -> np.ndarray:
        """(chains, draws) array, truncated to the shortest chain."""
        parts = [self.draws.loc[self.draws.chain == c, name].to_numpy() for c in self.chains]
        n = min(len(p) for p in parts)
        return np.stack([p[:n] for p in parts])

    def epochs(self, i: int) -> dict:
        """Data of object i (1-based) as the likelihood sees them."""
        lo, hi = self.data["start"][i - 1] - 1, self.data["stop"][i - 1]
        g = lambda k: np.asarray(self.data[k][lo:hi], float)
        return dict(dt=g("dt"), f=g("f"), sig_f=g("sig_f"),
                    band=np.asarray(self.data["band"][lo:hi], int),
                    z=float(self.data["z"][i - 1]), sl=slice(lo, hi))


def load(path, names_table: str | Path | None = None, chains=None) -> Run:
    path = Path(path)
    data = json.loads((path / "data.json").read_text())
    frames, meta = [], {}
    single = [p for p in (path / "draws.parquet", path / "draws.csv.gz", path / "draws.csv")
              if p.exists()]
    if single:
        p = single[0]
        draws = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
        if "draw" not in draws:
            draws["draw"] = draws.groupby("chain").cumcount()
        meta["model"] = "external"
    else:
        files = _chain_files(path)
        if not files:
            raise FileNotFoundError(f"no chain CSVs or draws file in {path}")
        for p in files:
            k = _chain_number(p)
            if chains is not None and k not in chains:
                continue
            df, m = _read_cmdstan(p)
            df["chain"] = k
            df["draw"] = np.arange(len(df))
            frames.append(df)
            meta = meta or m
        draws = pd.concat(frames, ignore_index=True)
    run = Run(path=path, data=data, draws=draws, meta=meta)
    run.names = _names(run, names_table)
    return run


def _names(run: Run, table) -> list[str] | None:
    """Object names, if they can be recovered without guessing.

    A ``names.json`` in the run directory wins.  Otherwise each object's
    redshift in data.json is matched to the DR2 table's: redshifts there are
    quoted to many figures, and a match is accepted only if it is unique for
    every object.  No table and no names.json gives numeric labels only."""
    f = run.path / "names.json"
    if f.exists():
        return list(json.loads(f.read_text()))
    if table is None:
        return None
    t = pd.read_csv(table, comment="#")
    if "ztfname" not in t.columns:
        t = t.rename(columns={t.columns[0]: "ztfname"})
    out = []
    for zz in run.data["z"]:
        hit = t.loc[np.isclose(t.redshift.to_numpy(float), zz, rtol=0, atol=1e-9), "ztfname"]
        if len(hit) != 1:
            return None
        out.append(str(hit.iloc[0]))
    return out
