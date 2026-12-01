# Ridge and mixing diagnostics, 2026-11-30

The code behind the `2026-11-30` sections of `docs/runs-ledger.md` from
`### kc8 has no second solution anywhere` onwards. Preserved because those
entries quote numbers and CLAUDE.md requires a claim to trace to the code that
produced it; they were written in a session scratchpad that a reboot clears.

Verbatim from the run copies apart from one path-only change: a hardcoded
scratchpad path became `S = os.environ.get("S", os.getcwd())`. Two were re-run
from these copies as a gate and reproduce their recorded numbers exactly --
`priceR.py` (1,631,870 / 39,081 / 1,403) and `cross.py` (265, 240, 203, 219
against 0, 0, 0, 0).

## Running

`S` is a writable cache directory. Run from the repository root, since the
scripts open `runs/<name>/` by relative path.

```
export S=/tmp/ridge-cache && mkdir -p $S
conda run -n dgsn python scripts/ridge-2026-11-30/two.py kc8-k812-n60   # builds the draw cache first
conda run -n dgsn python scripts/ridge-2026-11-30/priceR.py
```

`two.py` must run before anything that reads `$S/x_<run>.npy`: `rhat.py`,
`tail.py`, `sep.py`, `coup.py`, `cca.py`, `cca2.py`, `ridge.py`, `ridge2.py`,
`why.py`, `where.py`, `priceR.py`. `qual.py` must run before `corr.py`, and
`corr.py` before `bad.py`, `both.py` and `essq.py`.

The barrier scripts call `./stan/hier_rot log_prob`, so the program must be
built; they need no cache.

## What produced what

| script | ledger section | the number |
|---|---|---|
| `two.py` | — | loader: post-warmup draws to `$S/x_<run>.npy` |
| `sep.py`, `sep2.py` | kc8 has no second solution | max between-chain separation 0.74 within-sd, nothing disjoint over 4952 coords |
| `cross.py` | kc8 has no second solution | median crossings 265/240/203/219 against 0/0/0/0 |
| `warm.py` | kc8 has no second solution | separation by warmup window, max 1.50 |
| `rhat.py`, `tail.py` | kc8's R-hat tail | quantiles to max 1.1112; 61 de-aliased over 1.05; all bulk-driven |
| `qual.py` | x_psi R-hat vs data quality | per-object quality table; gates the name order against `start`/`stop`/`N` |
| `corr.py`, `bad.py`, `both.py`, `essq.py` | x_psi R-hat vs data quality | the null; cross-run rho +0.241; `min(n_g,n_r)` 7.5 against 20.5 |
| `barrier_path.py` | method note | the `d/4` shell-effect artefact, chain means as endpoints |
| `barrier_path3.py` | only one object has a barrier | 11.4 nats, two resolutions 11.38 / 11.43 |
| `barrier_path4.py` | reversing the path | both directions; no shared double well |
| `coup.py` | the globals' slowness | R-squared of `z_a.1` on the per-object blocks, 0.793 from `d_dev` |
| `cca.py`, `cca2.py` | what to rotate is not R | canonical correlations, held out 0.975 / 0.946 / 0.915; null 0.238 |
| `ridge.py`, `ridge2.py` | what I mean by ridge | posterior sd against the prior; anisotropy 148 / 167 / 383 |
| `why.py` | R is the identity | the rank-6 shear is worth 1.08x, refuting the projected 9x |
| `where.py` | R is the identity | the two stiffest directions are 99.2% and 96.9% inside the coefficient block |
| `priceR.py` | R is the identity | condition and steps with `R = I` against whitened; see that section's correction |
| `modes.py`, `disc.py` | the second anchor (withdrawn) | the disjoint-interval test, which cannot tell a branch from a conditional optimum |

`modes.py` and `disc.py` produced a conclusion since withdrawn. They are kept
because the withdrawal is part of the record and the test's defect is the
lesson: a disjoint 95 percent interval does not distinguish a barrier from an
optimum that moves with the globals. Use `barrier_path4.py` instead.
