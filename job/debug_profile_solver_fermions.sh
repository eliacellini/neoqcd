#!/bin/bash
#SBATCH --account=INF26_sft
#SBATCH --job-name=neoqcd-profile-solver-fermions
#SBATCH -e reports/errors_%x_%j
#SBATCH -o reports/output_%x_%j
#SBATCH --gpus-per-node=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00

# Solver profile of the N_f = 2 Wilson HMC (main/profile_solver_fermions.py; doc/fermions_solver_profile.md)
# on one A100, in a test worktree (submit with sbatch --chdir=$PWD from it; reports/ must exist).
# Configurations: the thermalised w8f ensemble (8^4, beta 5.6, kappa 0.153, trajectory 500), read
# only from CONFIG (default: the copy of the w8f checkpoint in ferm_runs/dd3).
# RUNS (space-separated, in order; default "tiny4 tiny8 tiny16 b16"):
#   tiny4   rough 4^4 start, batch 2, every section with tiny settings (validation of the script);
#   tiny8   the same from CONFIG, batch 2;
#   tiny16  the same from CONFIG, replica 0 tiled to 16^4;
#   b16     8^4, replicas 0-15, every section (with the hop grid over 4^4, 8^4, 16^4 x B 1, 4, 16);
#   b1      8^4, replica 0, every section but the hop grid and the Hasenbusch trajectories;
#   t16     16^4 = replica 0 tiled 2^4, every section but the hop grid;
#   b16c, t16c   only the combo section (production vs zero guess / loose tolerance / mixed) of b16, t16;
#   t16b16  16^4 = replicas 0-15 tiled 2^4: solve, traj, combo and Hasenbusch (kappa' 0.13, 0.14,
#           twice the ratio steps of the force rule, 2 trajectories each), one timed trajectory per row.
# First the unit tests of the helpers (test/test_fermions_profile_solver.py; UNIT=0 skips them).
# Extra flags are appended to every run (later flags win).
# Outputs in output/profile_solver_fermions/<job id>/<run>/ (results.json, trajectory_*.csv); log in reports/.
# Usage: sbatch --chdir=$PWD -J ferm-prof-<what> job/debug_profile_solver_fermions.sh
#        RUNS="b16 t16 b1" sbatch --chdir=$PWD -J ferm-prof-<what> job/debug_profile_solver_fermions.sh

set -euo pipefail

module load profile/deeplrn
module load cineca-ai/
source /leonardo_work/INF26_sft/ecellini/neoqcd/.sunenv/bin/activate
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export NEOQCD_KERNEL_CACHE="${NEOQCD_KERNEL_CACHE:-$HOME/.cache/neoqcd/kernels}"
mkdir -p reports
echo "=== worktree $PWD commit $(git rev-parse HEAD)"

CONFIG="${CONFIG:-/leonardo_work/INF26_sft/ecellini/ferm_runs/dd3/output/start_sources/wilson_8x8_b5.6_k0.153_fused}"
out="output/profile_solver_fermions/${SLURM_JOB_ID:-manual}"
mkdir -p "$out"
TINY=(--hop-lattices 4^4 --hop-batches 1 2 --fixed-iters 20 --traj-repeats 1 --guesses zero last poly2 mre3
      --rev-guesses zero last --tols 1e-10 1e-6 --inner-tols 1e-6 --kappa-heavy 0.14 --hb-traj 1
      --hb-ratio-scale 1.0 --lanczos-steps 40 --deflation-k 0 2 4 --sap-cycles 1 --target-time 0.05 --trials 2)
rc_all=0

#     \o/   every run reports its own exit code
run() {
  local name=$1
  shift
  echo "=== ${name} $(date -Is)"
  if srun python main/profile_solver_fermions.py --out "$out/$name" "$@"; then
    echo "=== ${name} OK $(date -Is)"
  else
    echo "=== ${name} FAILED rc=$? $(date -Is)"
    rc_all=1
  fi
}

if [[ "${UNIT:-1}" == 1 ]]; then
  echo "=== unit tests of the helpers $(date -Is)"
  srun python -m unittest test.test_fermions_profile_solver -v || { echo "=== unit tests FAILED"; rc_all=1; }
fi

for r in ${RUNS:-tiny4 tiny8 tiny16 b16}; do
  case "$r" in
    tiny4) run tiny4 --lattice 4 --batch 2 "${TINY[@]}" --block 2 "$@" ;;
    tiny8) run tiny8 --config "$CONFIG" --batch 2 "${TINY[@]}" "$@" ;;
    tiny16) run tiny16 --config "$CONFIG" --batch 1 --tile 2 "${TINY[@]}" --sections solve traj deflation schwarz "$@" ;;
    b16) run b16 --config "$CONFIG" --batch 16 --time-budget 540 "$@" ;;
    b1) run b1 --config "$CONFIG" --batch 1 --hb-traj 0 --time-budget 360 \
          --sections solve traj chrono tol mixed hasenbusch deflation schwarz "$@" ;;
    t16) run t16 --config "$CONFIG" --batch 1 --tile 2 --lanczos-steps 800 --hb-traj 4 --time-budget 600 \
          --sections solve traj chrono tol mixed hasenbusch deflation schwarz "$@" ;;
    b16c) run b16c --config "$CONFIG" --batch 16 --sections combo "$@" ;;
    t16c) run t16c --config "$CONFIG" --batch 1 --tile 2 --sections combo "$@" ;;
    t16b16) run t16b16 --config "$CONFIG" --batch 16 --tile 2 --traj-repeats 1 --kappa-heavy 0.13 0.14 \
          --hb-ratio-scale 2.0 --hb-traj 2 --time-budget 900 --sections solve traj combo hasenbusch "$@" ;;
    *) echo "unknown run $r"; rc_all=2 ;;
  esac
done
echo "=== all runs done rc=${rc_all} $(date -Is)"
exit "$rc_all"
