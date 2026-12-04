#!/bin/bash
# rot_xgq NUTS in JAX on one Perlmutter GPU node: four A100s, one process per
# GPU, CHAINS chains vmapped inside each process.  Untested on Perlmutter --
# written from the cloud prototype; first run should be the smoke test below.
#
#   one-time setup (login node):
#     module load python; conda create -y -p $SCRATCH/dgsn-jax python=3.12
#     conda activate $SCRATCH/dgsn-jax
#     pip install "jax[cuda12]" blackjax pandas cmdstanpy
#   smoke test (interactive GPU node, ~2 min):
#     salloc -C gpu -q interactive -t 30 -N 1 --gpus 1 -A $ACCOUNT
#     python jax/check_jax.py --run runs/xgq-kc8-k812-n60     # PASS + ms/gradient on the GPU
#     python jax/run_nuts.py --data runs/xgq-kc8-k812-n60/data.json \
#         --from-run runs/xgq-kc8-k812-n60 --chains 64 --draws 3 --out $SCRATCH/smoke
#
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH -t 12:00:00
#SBATCH -J dgsn-jax
#SBATCH -o %x-%j.out
# #SBATCH -A <account>          set the NERSC project here

module load python
conda activate $SCRATCH/dgsn-jax
export XLA_PYTHON_CLIENT_PREALLOCATE=false
RUN=${RUN:-runs/xgq-kc8-k812-n60}        # data.json + the run whose draws and metric start the chains
CHAINS=${CHAINS:-64}
DRAWS=${DRAWS:-500}
OUT=${OUT:-$SCRATCH/dgsn-jax-$SLURM_JOB_ID}
srun bash -c 'python jax/run_nuts.py --data '$RUN'/data.json --from-run '$RUN' \
    --chains '$CHAINS' --draws '$DRAWS' --seed $((100 + SLURM_PROCID)) \
    --out '$OUT'/gpu$SLURM_PROCID > '$OUT'.gpu$SLURM_PROCID.log 2>&1'
