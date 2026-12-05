# rot_xgq in JAX

The production sampler (`CLAUDE.md`, Stack). A port of `stan/rot_xgq.stan`
(transformed data, constraints, model block, forward map) sampled with BlackJAX
NUTS. Stan stays the reference definition of the model: this code is gated
against it with `check_jax.py` before any result is used.

| file | what |
|---|---|
| `dgsn_jax.py` | the density: `build(data)` then `make_logp(TD)` gives `logp(theta)` on Stan's unconstrained coordinates, in Stan's order; `unconstrain` and `csv_draw` map CmdStan draws and inits across |
| `check_jax.py` | the gate: lp and gradient against CmdStan's `log_prob` at stored draws (pass: \|d lp\| < 1e-8, relative gradient < 1e-7) |
| `warm_nuts.py` | one chain per process with Stan's windowed warmup (75, 25 doubling, 50; dual averaging; regularised diagonal metric), `--adapt-from` to reuse a metric, resumes from `draws.csv` after a restart; optional per-object jump moves |
| `run_nuts.py` | BlackJAX NUTS, chains vmapped; starts and metric from a CmdStan run or from `inits-*.json`, or `--warmup N` for Stan-style window adaptation |
| `nersc/perlmutter_gpu.sbatch` | one Perlmutter GPU node, a process per A100; untested on Perlmutter |

Measured (`docs/runs-ledger.md`, 2026-12-03): lp agrees with Stan to 1e-11 and
the gradient to 1e-12 at xgq draws; a gradient costs about 5 ms on one CPU core
against 28 ms for the vectorised Stan; with the rotation `R` from
`scripts/xgq_rotation.py` a 600-draw chain at sixty objects takes 12 minutes on
one core.

    pip install jax blackjax pandas scipy cmdstanpy  # "jax[cuda12]" on a GPU
    python jax/check_jax.py --run runs/xgq-kc8-k812-n60
    python jax/check_jax.py --run runs/xgq-kc8-k812-n60 --set mix_eps=0.01 xpsi_box=50
    XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" \
      python jax/warm_nuts.py --data runs/X/data.json --init runs/X/inits-1.json \
      --warmup 300 --draws 600 --seed 1 --out runs/X-jax/c1 --tag X1
    python jax/run_nuts.py --data runs/X/data.json --from-run runs/X --chains 4 --draws 500 --out runs/X-jax

The port covers `rot_xgq` only. A change to the Stan program has to be made here
too, and `check_jax.py` is what says whether it was.
