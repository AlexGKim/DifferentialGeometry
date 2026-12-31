#!/bin/bash
# One rot_xgq1n chain with the JAX/BlackJAX sampler, from the repository root:
#   scripts/stage4_launch_chain.sh RUN_DIR c [extra warm_nuts args]
# Needs DG_JAX_PY, the python of an environment with jax 0.12 and blackjax 1.7.
# Runs under caffeinate -i; for an overnight run also block system sleep, e.g.
#   caffeinate -dims sh -c 'while pgrep -f "tag TAGc" >/dev/null; do sleep 60; done'
R=$(cd "$1" && pwd); c=$2; shift 2
export PYTHONPATH=$PWD/src XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
tag=$(basename "$R")
nohup caffeinate -i "${DG_JAX_PY:?set DG_JAX_PY}" jax/warm_nuts.py --model xgq1n --data $R/data.json \
  --init $R/inits-$c.json --metric-from $R/metric-$c.json \
  --stepsize $(cat $R/stepsize-$c.txt) --warmup 500 --draws 1000 --seed $c --out $R/c$c --tag ${tag}c$c "$@" \
  >> $R/c$c.log 2>&1
