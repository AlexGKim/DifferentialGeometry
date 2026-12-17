#!/bin/zsh
# Bishop frame, n60bw re-whitened from its pooled draws (n60bw2), frozen start metric (2026-12-15). Args: chain numbers.
cd /tmp/conv-an
PY=/Users/akim/Projects/DG-speed/.venv-jax/bin/python
export PYTHONPATH=src XLA_FLAGS=--xla_cpu_multi_thread_eigen=false OMP_NUM_THREADS=1
R=/Users/akim/Projects/DifferentialGeometry/runs/conv-out
first=1
for ds in n60bw2; do
  for c in ${@:-1 2 3 4}; do
    [[ $first == 1 ]] || sleep 20; first=0
    nohup $PY jax/warm_nuts.py --model mean3 --data jax/seeds/conv/$ds/data-gri-b.json --init jax/seeds/conv/$ds/inits/init-$c.json --warmup 500 --draws 1000 --map-iters 20000 --map-ident 1 --screen 1 --freeze-metric 1 --seed $c --out $R/$ds/c$c > $R/$ds/c$c.log 2>&1 < /dev/null &
    p=$!; echo "$ds c$c $p" >> $R/pids-bishop-n60bw2.txt; nohup caffeinate -ims -w $p > /dev/null 2>&1 < /dev/null &
  done
done
