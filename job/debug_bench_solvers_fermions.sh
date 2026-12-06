#!/bin/bash
#SBATCH --account=INF26_sft
#SBATCH --job-name=neoqcd-bench-solvers-fermions
#SBATCH -e reports/errors_%x_%j
#SBATCH -o reports/output_%x_%j
#SBATCH --gpus-per-node=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00

# Solver benchmark of the N_f = 2 Wilson HMC (main/bench_solvers_fermions.py; doc/fermions_solver_profile.md,
# section 8) on one A100, in a test worktree (submit with sbatch --chdir=$PWD from it; reports/ must exist),
# or as the command of job/debug_tests_fermions.sh (`-- bash job/debug_bench_solvers_fermions.sh`).
# Configurations (read only): CONFIG8, the 8^4 chains of the long plaquette run (16 chains at trajectory
# 1900, beta 5.6, kappa 0.153); CONFIG16, the thermalised 16^4 ensemble (16 chains, trajectory 301).
# Valence kappas 0.153 and 0.1545 on both (no ensemble exists at 0.1545).
# RUNS (space-separated, in order; default "b8 b16"):
#   tiny  8^4, batch 2, few repetitions: a check of the script;
#   b8    8^4, batch 16, every section (knee: 8 trajectories x 16 per tolerance);
#   b16   16^4, batch 16, every section with fewer repetitions (time budget);
#   r8    8^4, the second round: trajectories present / rucg at force tolerances 1e-7 and 1e-5, the knee
#         near 1e-5 (16 trajectories x 16 per tolerance), reversibility;
#   r16   16^4, the same with fewer repetitions;
#   rev   reversibility at 8^4 and 16^4: double precision against the mixed solvers, 1e-7 and 1e-5.
# Extra flags are appended to every run (later flags win).
# Outputs in output/bench_solvers_fermions/<job id>/<run>/results.json; the log in reports/ (or the job log).

set -uo pipefail

if [[ -z "${VIRTUAL_ENV:-}" ]]; then  # standalone; inside debug_tests_fermions.sh the environment is set
  module load profile/deeplrn
  module load cineca-ai/
  source /leonardo_work/INF26_sft/ecellini/neoqcd/.sunenv/bin/activate
  export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
fi
export OMP_NUM_THREADS=1
export NEOQCD_KERNEL_CACHE="${NEOQCD_KERNEL_CACHE:-$HOME/.cache/neoqcd/kernels}"
mkdir -p reports
echo "=== worktree $PWD commit $(git rev-parse HEAD) job ${SLURM_JOB_ID:-manual} $(date -Is)"
nvidia-smi --query-gpu=name,compute_mode,memory.total --format=csv,noheader 2>/dev/null || true

RUNS_DIR=/leonardo_work/INF26_sft/ecellini/ferm_runs
CONFIG8="${CONFIG8:-$RUNS_DIR/plaq_e/output/plaquette_8x8_fermions/fast/a}"
CONFIG16="${CONFIG16:-$RUNS_DIR/orex16_e/output/thermalise16/66380032/hmc}"
out="output/bench_solvers_fermions/${SLURM_JOB_ID:-manual}"
mkdir -p "$out"
rc_all=0

run() {
  local name=$1
  shift
  echo "=== ${name} $(date -Is)"
  if python main/bench_solvers_fermions.py --out "$out/$name" "$@"; then
    echo "=== ${name} OK $(date -Is)"
  else
    echo "=== ${name} FAILED rc=$? $(date -Is)"
    rc_all=1
  fi
}

for r in ${RUNS:-b8 b16}; do
  case "$r" in
    tiny) run tiny --config "$CONFIG8" --batch 2 --repeats 1 --traj-repeats 1 --knee-repeats 1 \
            --knee-tols 1e-10 1e-6 --methods cg dc rucg cr bicgstab gcr sap:4:1:4 "$@" ;;
    b8) run b8 --config "$CONFIG8" --batch 16 --repeats 3 --traj-repeats 5 --knee-repeats 8 --time-budget 420 "$@" ;;
    b16) run b16 --config "$CONFIG16" --batch 16 --repeats 3 --traj-repeats 3 --knee-repeats 3 \
           --knee-tols 1e-10 1e-7 1e-6 1e-5 1e-4 \
           --methods cg dc rucg rucg:0.1 cr bicgstab gcr sap:4:1:4 --time-budget 660 "$@" ;;
    r8) run r8 --config "$CONFIG8" --batch 16 --sections traj knee rev \
          --traj-variants present rucg present@1e-5 rucg@1e-5 --traj-repeats 6 \
          --knee-tols 1e-7 3e-6 1e-5 3e-5 1e-4 --knee-repeats 16 \
          --rev-variants present present@1e-5 rucg rucg@1e-5 rucg@1e-4 --time-budget 400 "$@" ;;
    r16) run r16 --config "$CONFIG16" --batch 16 --sections traj knee rev \
           --traj-variants present rucg present@1e-5 rucg@1e-5 --traj-repeats 3 \
           --knee-tols 1e-7 1e-5 3e-5 --knee-repeats 4 --rev-variants present rucg@1e-5 --time-budget 800 "$@" ;;
    rev) run rev8 --config "$CONFIG8" --batch 16 --sections rev \
           --rev-variants double double@1e-5 present present@1e-5 rucg rucg@1e-5 "$@"
         run rev16 --config "$CONFIG16" --batch 16 --sections rev \
           --rev-variants double double@1e-5 present present@1e-5 rucg rucg@1e-5 "$@" ;;
    *) echo "unknown run $r"; rc_all=2 ;;
  esac
done
echo "=== all runs done rc=$rc_all $(date -Is)"
exit "$rc_all"
