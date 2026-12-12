#!/bin/bash
#SBATCH --account=INF26_sft
#SBATCH --job-name=neoqcd-orex-schur-fermions
#SBATCH -e reports/errors_%x_%j
#SBATCH -o reports/output_%x_%j
#SBATCH --gpus-per-node=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --chdir=/leonardo_work/INF26_sft/ecellini/neoqcd_test

# Runs in a test worktree; never in the production checkout. Override the directory with
# sbatch --chdir=<worktree>; reports/ must exist there before sbatch.

# Noise of the Schur term along a block-only protocol (orex_neorex_fermions_plan.md, step 1;
# main/measure_orex_schur_fermions.py; doc/fermions.md section 5h), one A100, fp64, N_f = 2 Wilson,
# beta and kappa of the start ensemble CONFIG (default: the 16 chains of the 8^4 fused-kernel
# validation run, beta 5.6, kappa 0.153, kept in ferm_runs/dd3; read only). Outputs in OUT (default
# output/orex_schur/<job id>). Fused hop kernel by default (KERNEL=cuda; it falls back to the torch
# operator with a warning if it cannot load; KERNEL=off for the torch operator).
# Extra arguments go to the measurement driver (e.g. --block-sizes 6 --n-steps 4,16 --c-end 0).
# Several runs in one job: separate their argument lists with --next; run i writes to OUT/run<i>.
# Each run stops starting protocols after MAX_MINUTES (default: its share of the time left before
# the DEADLINE of job/debug_tests_fermions.sh, minus 2 minutes, split evenly over the runs left;
# 25 minutes in total without a DEADLINE).
# It runs standalone (sbatch) or as the command of job/debug_tests_fermions.sh:
#   sbatch --chdir=$PWD -J ferm-orex-tests job/debug_tests_fermions.sh test_fermions_defect_block \
#       test_fermions_orex_schur -- bash job/debug_orex_schur_fermions.sh

set -euo pipefail

if [[ -z "${VIRTUAL_ENV:-}" ]]; then
  module load profile/deeplrn
  module load cineca-ai/
  # The environment lives only in the production checkout: activate it by absolute path, but import
  # the package of this worktree (PYTHONPATH first).
  source /leonardo_work/INF26_sft/ecellini/neoqcd/.sunenv/bin/activate
fi
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
mkdir -p reports
echo "=== worktree $PWD commit $(git rev-parse HEAD)"

JOB="${SLURM_JOB_ID:-manual}"
OUT="${OUT:-output/orex_schur/${JOB}}"
CONFIG="${CONFIG:-/leonardo_work/INF26_sft/ecellini/ferm_runs/dd3/output/start_sources/wilson_8x8_b5.6_k0.153_fused/checkpoint}"
END="${DEADLINE:-$(( $(date +%s) + 25 * 60 + 120 ))}"

# split the arguments into runs at --next
runs=() cur=""
for a in "$@" --next; do
  if [[ "$a" == "--next" ]]; then runs+=("$cur"); cur=""; else cur+="$(printf '%q ' "$a")"; fi
done
n_runs=${#runs[@]}
status=0
for i in "${!runs[@]}"; do
  out="$OUT"
  if (( n_runs > 1 )); then out="$OUT/run$i"; fi
  minutes="${MAX_MINUTES:-$(( (END - $(date +%s) - 120) / 60 / (n_runs - i) ))}"
  mkdir -p "$out"
  #  ~~~~~:>   one run after the other, each with its share of the clock
  echo "=== $(date -Is) run $i of $n_runs -> $out (budget ${minutes} min): ${runs[$i]}"
  eval "set -- ${runs[$i]}"
  python main/measure_orex_schur_fermions.py --config "$CONFIG" --out "$out" --device cuda \
    --kernel "${KERNEL:-cuda}" --max-minutes "$minutes" "$@" || status=$?
done
echo "=== $(date -Is) done: $OUT (exit $status)"
exit "$status"
