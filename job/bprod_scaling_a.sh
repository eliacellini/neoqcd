#!/bin/bash
#SBATCH --job-name=neoqcd-scaling-a
#SBATCH -e reports/errors_%x_%j
#SBATCH -o reports/output_%x_%j
#SBATCH --nodes=65
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_bprod
#SBATCH --time=24:00:00
#SBATCH --no-kill

# 30^4 scaling grid and tau chains at A = 0.50 (plan/scaling_grid_30x4_plan.md), job A of two in sequence:
# the tau chains on 12 nodes and the grid at L_d = 4, 5 on 53, the runs of plan/scaling_grid_30x4_runs_a.json
# (plan/scaling_grid_30x4.py --split) in turns over the nodes, by job/bprod_scheduler.py. Job B
# (job/bprod_scaling_b.sh) starts when A ends. Submit both from the root of the checkout that ran phase C (the
# tau chains continue its runs: exports in $SCRATCH/neoqcd_bprod/phaseC_30x4, rex_n24 resumes in
# reports/phaseC_30x4/rex_n24):
#   jid=$(sbatch --parsable -A <account> job/bprod_scaling_a.sh)
#   sbatch -A <account> --dependency=afterany:$jid job/bprod_scaling_b.sh
# Outputs: reports/scaling_30x4/<run>; exports: $SCRATCH/neoqcd_bprod/scaling_30x4/.
# Debug rehearsal (cold runs, no phase-C inputs):
#   sbatch -A <account> --qos=boost_qos_dbg --nodes=8 --time=00:30:00 job/bprod_scaling_a.sh \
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
python job/bprod_scheduler.py --runs plan/scaling_grid_30x4_runs_a.json --campaign scaling_30x4 "$@"
