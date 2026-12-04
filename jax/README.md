# rot_xgq in JAX (experimental)

`CLAUDE.md` puts the model in Stan only. This directory is a deliberate,
benchmark-only exception: a port of `stan/rot_xgq.stan` (transformed data,
constraints, model block, forward map) so the same posterior can be sampled on
GPUs and with samplers Stan does not offer. Stan stays the program of record;
this code is gated against it rather than replacing it.

| file | what |
|---|---|
| `dgsn_jax.py` | the density: `build(data)` then `make_logp(TD)` gives `logp(theta)` on Stan's unconstrained coordinates, in Stan's order; `unconstrain` and `csv_draw` map CmdStan draws and inits across |
| `check_jax.py` | the gate: lp and gradient against CmdStan's `log_prob` at stored draws (pass: \|d lp\| < 1e-8, relative gradient < 1e-7) |
| `run_nuts.py` | BlackJAX NUTS, chains vmapped; starts and metric from a CmdStan run or from `inits-*.json`, or `--warmup N` for Stan-style window adaptation |
| `nersc/perlmutter_gpu.sbatch` | one Perlmutter GPU node, a process per A100; untested on Perlmutter |

Measured (`docs/runs-ledger.md`, 2026-12-03): lp agrees with Stan to 1e-11 and
the gradient to 1e-12 at xgq draws; a gradient costs about 5 ms on one CPU core
against 28 ms for the vectorised Stan; with the rotation `R` from
`scripts/xgq_rotation.py` a 600-draw chain at sixty objects takes 12 minutes on
one core.

    pip install jax blackjax pandas cmdstanpy        # "jax[cuda12]" on a GPU
    python jax/check_jax.py --run runs/xgq-kc8-k812-n60
    python jax/run_nuts.py --data runs/X/data.json --from-run runs/X --chains 4 --draws 500 --out runs/X-jax

The port covers `rot_xgq` only. A change to the Stan program has to be made here
too, and `check_jax.py` is what says whether it was.
