#!/bin/bash
#SBATCH --job-name=neoqcd-tau-ext4
#SBATCH -e reports/errors_%x_%j
#SBATCH -o reports/output_%x_%j
#SBATCH --nodes=6
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH -p boost_usr_prod
#SBATCH --time=24:00:00
#SBATCH --no-kill

# 30^4 tau chains at A = 0.50, one more 24 h for each (plan/tau_30x4_ext4_runs.json): O-REX n4 K77, NEO-REX class
# n4 K24 and residual n4 K13 on one node each, TREX residual n11 on three. Each continues, until the deadline,
# from the export its chain left in job B of the scaling grid (66320957, in rdionisi's $SCRATCH: absolute init_from).
# Campaign scaling_30x4 of this checkout: outputs in reports/scaling_30x4/<run>, exports in
# $SCRATCH/neoqcd_bprod/scaling_30x4/exports/<run>; the flows are converted at the start from the public fields.
# Six nodes: normal production QOS (no --qos=boost_qos_bprod, which is for the large jobs).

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
python job/bprod_scheduler.py --runs plan/tau_30x4_ext4_runs.json --campaign scaling_30x4 "$@"
