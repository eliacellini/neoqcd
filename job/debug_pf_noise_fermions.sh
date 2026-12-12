#!/bin/bash
#SBATCH --account=INF26_sft
#SBATCH --job-name=neoqcd-pf-noise-fermions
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

# First measurements of the pseudofermion noise in the work (doc/pseudofermion_flow.md, section 4;
# main/measure_pf_noise_fermions.py), one A100, fp64, beta = 5.6, kappa = 0.153, N_f = 2 Wilson:
#   1. the 4^4 ensemble: main/main_hmc.py from cold, BATCH4 (default 32) independent chains, THERM4 +
#      NTRAJ4 trajectories (default 120 + 60), the fast operator with the fused hop (--kernel auto), the
#      settings of the 4^4 NE-MCMC pool (tau 1, 8 Omelyan steps, 4 gauge substeps); its final links
#      (one configuration per chain) are the 4^4 ensemble. HMC4=<checkpoint prefix> skips this step;
#   2. the measurement on the 4^4 ensemble (dense determinant) and on the 8^4 w8f ensemble CONFIG8
#      (default: the 16 chains of the fused-kernel validation run, trajectory 500, P = 0.56637(20)
#      against openQCD 0.5661(5)), all sections, outputs in OUT (default output/pf_noise/<job id>).
# Extra arguments go to the measurement driver (e.g. --sections m8,blocks --K 32).
# It runs standalone (sbatch) or as the command of job/debug_tests_fermions.sh:
#   sbatch --chdir=$PWD -J ferm-pfnoise-run job/debug_tests_fermions.sh test_fermions_pf_noise \
#       -- bash job/debug_pf_noise_fermions.sh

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
OUT="${OUT:-output/pf_noise/${JOB}}"
SEED="${SEED:-2711}"
CONFIG8="${CONFIG8:-/leonardo_work/INF26_sft/ecellini/neoqcd_test/output/hmc_fermions/wilson_8x8_b5.6_k0.153_fused/checkpoint}"
mkdir -p "$OUT"

if [[ -z "${HMC4:-}" ]]; then
  echo "=== $(date -Is) 4^4 ensemble: ${BATCH4:-32} chains, ${THERM4:-120} + ${NTRAJ4:-60} trajectories"
  # --reference: the solver defaults of before 12 December (main_hmc.py module doc, Defaults); the flags given win
  python main/main_hmc.py --reference --D 4 --T 4 --L 4 --N 3 --fermions wilson --beta 5.6 --kappa 0.153 \
    --batch "${BATCH4:-32}" --tau 1.0 --n-steps 8 --n-gauge-substeps 4 --integrator omelyan \
    --fast --kernel auto --start cold --therm "${THERM4:-120}" --n-traj "${NTRAJ4:-60}" \
    --meas-every 20 --checkpoint-every 0 --seed "$SEED" --device cuda --out "$OUT/hmc4"
  HMC4="$OUT/hmc4/checkpoint"
fi

#   ><(((('>   the 8^4 links are read, never written
echo "=== $(date -Is) measurement -> $OUT"
python main/measure_pf_noise_fermions.py --hmc4 "$HMC4" --config8 "$CONFIG8" --out "$OUT" \
  --device cuda --seed "$SEED" "$@"
echo "=== $(date -Is) done: $OUT"
