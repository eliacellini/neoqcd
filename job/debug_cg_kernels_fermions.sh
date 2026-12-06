#!/bin/bash
#SBATCH --account=INF26_sft
#SBATCH --job-name=neoqcd-cg-kernels-fermions
#SBATCH -e reports/errors_%x_%j
#SBATCH -o reports/output_%x_%j
#SBATCH --gpus-per-node=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00

# Cost of one CG iteration of the N_f = 2 Wilson solves on one A100 (main/bench_cg_kernels_fermions.py;
# doc/fermions_solver_profile.md section 8), in a test worktree (sbatch --chdir=$PWD; reports/ must
# exist). Configurations, read only: CONFIG8 (default: the thermalised w8f ensemble, 8^4, beta 5.6,
# kappa 0.153, 16 replicas, trajectory 500) and CONFIG16 (default: the 16^4 ensemble of the same
# point, 16 chains, trajectory 301).
# UNITS (optional, space-separated unittest names, e.g. "test.test_fermions_fused_cg") run first.
# Every other argument goes to the benchmark (e.g. --sections hop iteration --variants step fused).
# Outputs in output/cg_kernels_fermions/<job id>/ (results.json); log in reports/.
# Usage: sbatch --chdir=$PWD -J ferm-skern-base job/debug_cg_kernels_fermions.sh
#        UNITS="test.test_fermions_fused_cg" sbatch --chdir=$PWD -J ferm-skern-cand job/debug_cg_kernels_fermions.sh \
#            --variants step iter fused iter12 fused12 --hop-variants soa soa12

set -uo pipefail

module load profile/deeplrn
module load cineca-ai/
source /leonardo_work/INF26_sft/ecellini/neoqcd/.sunenv/bin/activate
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export NEOQCD_KERNEL_CACHE="${NEOQCD_KERNEL_CACHE:-$HOME/.cache/neoqcd/kernels}"
mkdir -p reports
echo "=== worktree $PWD commit $(git rev-parse HEAD) node $(hostname) $(date -Is)"
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm,clocks.max.mem --format=csv || true

CONFIG8="${CONFIG8:-/leonardo_work/INF26_sft/ecellini/ferm_runs/dd3/output/start_sources/wilson_8x8_b5.6_k0.153_fused}"
CONFIG16="${CONFIG16:-/leonardo_work/INF26_sft/ecellini/ferm_runs/orex16_e/output/thermalise16/66380032/hmc}"
out="output/cg_kernels_fermions/${SLURM_JOB_ID:-manual}"
mkdir -p "$out"
rc_all=0

if [[ -n "${UNITS:-}" ]]; then
  echo "=== unit tests ${UNITS} $(date -Is)"
  # shellcheck disable=SC2086
  if srun python -m unittest -v ${UNITS} 2>&1 | tee "$out/units.log" | tail -n 60; then :; fi
  if grep -q '^OK' "$out/units.log"; then echo "=== units OK"; else echo "=== units FAILED"; rc_all=1; fi
fi

echo "=== benchmark $(date -Is)"
#  [:·:]   one benchmark per job: the baseline and the candidates are timed on the same node
if srun python main/bench_cg_kernels_fermions.py --config8 "$CONFIG8" --config16 "$CONFIG16" --out "$out" "$@"; then
  echo "=== benchmark OK $(date -Is)"
else
  echo "=== benchmark FAILED rc=$? $(date -Is)"
  rc_all=1
fi
echo "=== done rc=${rc_all} $(date -Is)"
exit "$rc_all"
