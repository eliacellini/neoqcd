#!/bin/bash
#SBATCH --job-name=trexfix
#SBATCH -o reports/trexfix_%j.out
#SBATCH -e reports/trexfix_%j.err
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00

# Debug test of the residual-flow inverse fix (branch trex-inverse-fix): job/debug_trexfix.py runs the given runs
# of plan/trexfix_test_runs.json side by side through main/diag_residual_inverse.py. From the root of the worktree:
#   sbatch -A <account> --chdir=$PWD --export=ALL,PYTHONPATH=$PWD/src job/debug_trexfix.sh \
#     --only trex-res_n6,trex-res_n3,trex-res_n4
# With UNIT_TESTS=1 in the environment, LinkTest of test/test_fused_residual.py (CPU kernels) runs next to them.

set -euo pipefail

module load profile/deeplrn
module load cineca-ai/
# the virtual environment of the main checkout (a worktree has none); the code is the worktree's, via PYTHONPATH
source /leonardo_work/INF26_sft/ecellini/neoqcd/.sunenv/bin/activate
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"  # after the module path of cineca-ai (torch)
export OMP_NUM_THREADS=1
export NCCL_SHM_DISABLE=1
# CUDA graph captures abort if NCCL's cleanup thread polls its events meanwhile (torch 2.0)
export NCCL_ASYNC_ERROR_HANDLING=0

echo "job $SLURM_JOB_ID: $SLURM_JOB_NUM_NODES nodes, commit $(git rev-parse --short HEAD), $(git status --porcelain --untracked-files=no | wc -l) local changes"
tests=""
if [ "${UNIT_TESTS:-0}" = 1 ]; then
    python -m unittest -v test.test_fused_residual.LinkTest > "reports/trexfix_${SLURM_JOB_ID}_unittest.out" 2>&1 &
    tests=$!
fi
code=0
python job/debug_trexfix.py "$@" || code=$?
if [ -n "$tests" ]; then
    wait "$tests" && echo "unit tests passed" || { echo "unit tests failed"; code=1; }
fi
exit "$code"
