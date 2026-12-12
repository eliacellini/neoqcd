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
# Every other argument goes to the benchmark (e.g. --sections hop iteration --variants step fused);
# BENCH=0 skips it.
# VALIDATE=<cg kernel> (optional): then the HMC validation of that kernel at the w8f point, as the
# long plaquette run of job/debug_plaquette_8x8_fermions.sh (VARIANT fast) plus --cg-kernel: two
# main_hmc.py processes on the GPU, 16 chains each, from that script's two thermalised sources, seeds
# SEED_A and SEED_B (default 52621, 52622), stopped at RUN_SECONDS (default 1100); then that script's
# analysis (ANALYSE_ONLY=1, OLD=0, cut 100): plaquette, <exp(-dH)>, acceptance with Gamma errors, in
# <out>/validate_<kernel>/
# (or VOUT: a chain with a checkpoint there is extended with --resume, e.g. an earlier job's outputs).
# Outputs in output/cg_kernels_fermions/<job id>/ (results.json); log in reports/.
# Usage: sbatch --chdir=$PWD -J ferm-skern-base job/debug_cg_kernels_fermions.sh
#        UNITS="test.test_fermions_fused_cg" sbatch --chdir=$PWD -J ferm-skern-cand job/debug_cg_kernels_fermions.sh \
#            --variants step iter fused iter12 fused12 --hop-variants soa soa12
#        VALIDATE=fused12 sbatch --chdir=$PWD -J ferm-skern-val job/debug_cg_kernels_fermions.sh \
#            --sections trajectory --traj-variants step fused12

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

if [[ "${BENCH:-1}" == 1 ]]; then
  echo "=== benchmark $(date -Is)"
  #  [:·:]   one benchmark per job: the baseline and the candidates are timed on the same node
  if srun python main/bench_cg_kernels_fermions.py --config8 "$CONFIG8" --config16 "$CONFIG16" --out "$out" "$@"; then
    echo "=== benchmark OK $(date -Is)"
  else
    echo "=== benchmark FAILED rc=$? $(date -Is)"
    rc_all=1
  fi
fi

if [[ -n "${VALIDATE:-}" ]]; then
  RUNS=/leonardo_work/INF26_sft/ecellini/ferm_runs
  srcs=("${SRC_A:-$RUNS/dd3/output/start_sources/wilson_8x8_b5.6_k0.153_fused}"
        "${SRC_B:-$RUNS/infra3/output/hmc_fermions/wilson_8x8_b5.6_k0.153_fusedmd}")
  seeds=("${SEED_A:-52621}" "${SEED_B:-52622}")  # other seeds for an independent second validation
  vout="${VOUT:-$out/validate_${VALIDATE}}"  # VOUT: the outputs of an earlier job, extended (--resume)
  mkdir -p "$vout"
  echo "=== validation --cg-kernel ${VALIDATE} RUN_SECONDS=${RUN_SECONDS:-1100} out=$vout $(date -Is)"
  pids=()
  for i in 0 1; do
    name=$([[ $i == 0 ]] && echo a || echo b)
    resume=()
    [[ -f "$vout/$name/checkpoint.json" ]] && resume=(--resume)
    echo "=== chain $name source ${srcs[$i]} seed ${seeds[$i]} ${resume[*]:-}"
    # --reference: the solver defaults of before 12 December (main_hmc.py module doc, Defaults); the flags given win
    timeout -s TERM "${RUN_SECONDS:-1100}" python main/main_hmc.py --device cuda --reference --D 4 --T 8 --L 8 --N 3 \
      --fermions wilson --beta 5.6 --kappa 0.153 --batch 16 --tau 1.0 --n-steps 10 --n-gauge-substeps 4 \
      --integrator omelyan --fast --kernel cuda --md-kernels all --force-guess zero --force-tol 1e-7 \
      --precision mixed --cg-kernel "$VALIDATE" --therm 0 --n-traj 5000 --meas-every 50 --checkpoint-every 50 \
      --start-config "${srcs[$i]}" --seed "${seeds[$i]}" --out "$vout/$name" ${resume[@]+"${resume[@]}"} \
      >> "$vout/$name.log" 2>&1 &
    pids+=($!)
  done
  wait "${pids[@]}"
  for name in a b; do
    echo "=== tail of $vout/$name.log"
    tail -n 4 "$vout/$name.log"
  done
  ANALYSE_ONLY=1 OLD=0 VARIANT=fast OUT="$vout" bash job/debug_plaquette_8x8_fermions.sh || rc_all=1
fi
echo "=== done rc=${rc_all} $(date -Is)"
exit "$rc_all"
