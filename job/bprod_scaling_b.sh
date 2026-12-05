#!/bin/bash
#SBATCH --job-name=neoqcd-scaling-b
#SBATCH -e reports/errors_%x_%j
#SBATCH -o reports/output_%x_%j
#SBATCH --nodes=65
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_bprod
#SBATCH --time=12:00:00
#SBATCH --no-kill

# 30^4 scaling grid and tau chains at A = 0.50 (plan/scaling_grid_30x4_plan.md), job B of two in sequence:
# submitted with --dependency=afterany on job A (job/bprod_scaling_a.sh), it starts when A ends. The tau chains
# go on from the exports of A on 12 nodes; the grid at L_d = 2, 3 and the runs A did not complete on 53
# (plan/scaling_grid_30x4_runs_b.json). Same campaign as A.
# Outputs: reports/scaling_30x4/<run>; exports: $SCRATCH/neoqcd_bprod/scaling_30x4/.
# Debug rehearsal (cold runs, no phase-C inputs):
#   sbatch -A <account> --qos=boost_qos_dbg --nodes=8 --time=00:30:00 job/bprod_scaling_b.sh \
#     --campaign scaling_check --rehearsal --margin-minutes 3 --only ... --steps 30 --equil-first 20 \
#     --equil-inherited 10 --thermal-steps 10

set -euo pipefail

module load profile/deeplrn
module load cineca-ai/
source .sunenv/bin/activate
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export NCCL_SHM_DISABLE=1
# CUDA graph captures abort if NCCL's cleanup thread polls its events meanwhile (torch 2.0)
export NCCL_ASYNC_ERROR_HANDLING=0

echo "job $SLURM_JOB_ID: $SLURM_JOB_NUM_NODES nodes, commit $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) local changes"
python job/bprod_scheduler.py --runs plan/scaling_grid_30x4_runs_b.json --campaign scaling_30x4 "$@"
