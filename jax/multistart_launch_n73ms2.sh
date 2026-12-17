#!/bin/bash
# n73ms2: 4 chains from n73ms's starts 5-8 (select --offset 4), sampler seeds 101-104, 500+1000, --freeze-metric 1
R=/Users/akim/Projects/DifferentialGeometry/runs/conv-out; PY=/Users/akim/Projects/DG-speed/.venv-jax/bin/python
cd /tmp/conv-an; export PYTHONPATH=src XLA_FLAGS=--xla_cpu_multi_thread_eigen=false OMP_NUM_THREADS=1
for c in 1 2 3 4; do
  nohup $PY jax/warm_nuts.py --model mean3 --data jax/seeds/conv/n73bs/data-gri-b.json --init jax/seeds/conv/n73bs/inits8/init-1.json \
    --start-x $R/n73ms2/seeds/seed-$c.npy --warmup 500 --draws 1000 --freeze-metric 1 --seed $((100 + c)) \
    --out $R/n73ms2/c$c > $R/n73ms2/c$c.log 2>&1 < /dev/null &
  p=$!; echo "n73ms2 c$c $p" >> $R/pids-n73ms2.txt; nohup caffeinate -ims -w $p > /dev/null 2>&1 &
  sleep 5
done
