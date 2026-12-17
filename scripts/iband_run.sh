#!/bin/bash
# The g/r/i comparison end to end, on a machine with the DR2 light curves.
#
#   ZTFCOSMODIR=/path/to/ztfsniadr2_lite scripts/iband_run.sh runs/iband [chains-only|oos-only]
#
# 1. data for the i-rich 60 and the 110 validation objects, checked against the
#    checksums of the data the cloud built (jax/seeds/iband/*/checksums.json);
# 2. twelve chains: extended g/r (rot_xgq1n), g/r/i and plain g/r (rot_mean3),
#    four each, L-BFGS toward the mode then 500 warmup + 1000 draws, from the
#    SALT2-placed starts in jax/seeds/iband/n60 (the extended g/r with the 60-SN
#    normal-prior run's adapted metric);
# 3. validation fits at frozen training globals (four copies, holdout and full)
#    and the scores (scripts/iband_oos.py, scripts/iband_score.py).
# Run from the repository root.  PYTHONPATH puts this checkout's src first.
set -e
O=${1:-runs/iband}; STEP=${2:-all}; S=jax/seeds/iband
export PYTHONPATH="$PWD/src:$PYTHONPATH" XLA_FLAGS="--xla_cpu_multi_thread_eigen=false" OMP_NUM_THREADS=1
PY=${PY:-python}
if [ "$STEP" != oos-only ]; then
  $PY scripts/iband_data.py --out $O/n60 --like $S/like-kc12-normal1-n60.json
  $PY scripts/iband_data.py --valid --out $O/valid --like $S/like-kc12-normal1-n60.json
  $PY - "$O" <<'PYEOF'
import json, sys, numpy as np
O = sys.argv[1]
for run, src in (("n60", "n60"), ("valid", "valid")):
    ref = json.load(open(f"jax/seeds/iband/{src}/checksums.json"))
    for m, r in ref.items():
        d = json.load(open(f"{O}/{run}/data-{m}.json"))
        got = {k: float(np.sum(np.asarray(d[k], float))) for k in ("f", "sig_f", "dt", "band", "grp")}
        bad = {k: (got[k], r[k]) for k in got if abs(got[k] - r[k]) > 1e-6 * max(1.0, abs(r[k]))}
        if bad or d["N"] != r["N"] or d["N_grp"] != r["N_grp"]:
            sys.exit(f"{run}/{m}: data differ from the cloud build: {bad}")
print("data match the cloud build")
PYEOF
  cp $S/n60/place.json $S/n60/salt-start.json $O/n60/; cp $S/valid/place.json $O/valid/
  for m in gri gr xgq1n; do mkdir -p $O/n60/$m; cp $S/n60/$m/*.json $O/n60/$m/; done
  for c in 1 2 3 4; do
    R=$O/n60/xgq1n
    nohup $PY jax/warm_nuts.py --model xgq1n --data $O/n60/data-xgq1n.json --init $R/init-$c.json \
      --metric-from $R/metric-c$c.json --stepsize 0.01 --map-iters 10000 --warmup 500 --draws 1000 \
      --seed $c --out $R/c$c > $R/c$c.log 2>&1 &
    for m in gri gr; do
      R=$O/n60/$m
      nohup $PY jax/warm_nuts.py --model mean3 --data $O/n60/data-$m.json --init $R/init-$c.json \
        --map-iters 10000 --warmup 500 --draws 1000 --seed $c --out $R/c$c > $R/c$c.log 2>&1 &
    done
  done
  wait
  echo "chains done"
fi
[ "$STEP" = chains-only ] && exit 0
for m in gri gr xgq1n; do for mode in holdout full; do
  nohup $PY scripts/iband_oos.py --model $m --train $O/n60 --valid $O/valid --mode $mode --copies 1 \
    --warmup 300 --draws 300 > $O/valid/oos-$m-$mode.log 2>&1 &
done; done
wait
$PY scripts/iband_score.py --train $O/n60 --valid $O/valid --out $O/valid/score.txt
