#!/bin/bash
#SBATCH --job-name=neoqcd-phaseC
#SBATCH -e reports/errors_%x_%j
#SBATCH -o reports/output_%x_%j
#SBATCH --nodes=88
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_bprod
#SBATCH --time=24:00:00
#SBATCH --no-kill

# Phase C at 30^4 (plan/phaseC_30x4_README.md, plan/phaseC_30x4_bprod.md): the runs of plan/phaseC_30x4_bprod_runs.json in turns over
# the nodes of one job, by job/bprod_scheduler.py. Submit from the root of the checkout, with your account:
#   sbatch -A <account> job/bprod_phaseC.sh
# A second job with the same command continues the campaign: finished runs are skipped, runs stopped by the
# end of the job resume, the others start. Outputs: reports/phaseC_30x4/<run>; configurations exported at the
# end of each run and resume checkpoints: $SCRATCH/neoqcd_bprod/phaseC_30x4/.
# Extra arguments go to the scheduler (see its --help), e.g. the debug rehearsal:
#   sbatch -A <account> --qos=boost_qos_dbg --nodes=8 --time=00:30:00 job/bprod_phaseC.sh \
#     --campaign rehearsal --margin-minutes 3 --only ... --steps 200 --equil-first 50 --equil-inherited 50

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
python job/bprod_scheduler.py "$@"
