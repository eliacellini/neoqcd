#!/bin/bash
#SBATCH --account=INF26_sft
#SBATCH --job-name=neoqcd-force-solves-fermions
#SBATCH -e reports/errors_%x_%j
#SBATCH -o reports/output_%x_%j
#SBATCH --gpus-per-node=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00

# Validation of the force-solve options of the N_f = 2 Wilson fast path (--force-guess zero,
# --force-tol, the per-sample freeze of the batched CG; doc/fermions.md, fast path) on one A100,
# in a test worktree (submit with sbatch --chdir=$PWD from it; reports/ must exist), or as the
# command of job/debug_tests_fermions.sh (-- bash job/debug_force_solves_fermions.sh).
# 1. main/main_hmc.py at 8^4, beta 5.6, kappa 0.153, batch 16, from the thermalised w8f
#    configurations (CONFIG, read only), production settings (--fast --kernel cuda --md-kernels all,
#    tau 1, 10 steps, 4 gauge substeps, solver tol 1e-10, last guess) against VARIANTS:
#      production   the defaults;
#      zero         --force-guess zero --force-tol FORCE_TOL;
#      zero_mixed   the same with --precision mixed.
#    N_TRAJ measured trajectories each, no thermalisation; the summary (s/traj, acceptance,
#    <exp(-dH)>, plaquette, CG loops per trajectory) is printed at the end of each run.
#    VARIANTS: space- or comma-separated, in order. RESUME=1 continues the runs in OUT (default
#    output/force_solves_fermions/<job id>; e.g. a previous job's) up to N_TRAJ (main_hmc --resume).
# 0. B16C=1 (default 0), first: the cost of the freeze at 8^4 B16, profile_solver_fermions combo
#    section twice, the zero-guess variants with the guess replaced from outside (no freeze) and
#    with the term's own options (--combo-native, freeze).
# 2. T16=1 (default): 16^4 = replicas 0-15 tiled 2^4, batch 16, timing only (profile_solver_fermions
#    combo section with --combo-native: production, zero FORCE_TOL, mixed last, mixed zero FORCE_TOL).
# Outputs in OUT/<variant>/; log in reports/ (or the tests job's log).
# Usage: sbatch --chdir=$PWD -J ferm-<tag>-force job/debug_force_solves_fermions.sh
#        VARIANTS="zero_mixed" N_TRAJ=100 T16=0 sbatch --chdir=$PWD -J ferm-<tag>-force job/debug_force_solves_fermions.sh
#        RESUME=1 OUT=output/force_solves_fermions/<old id> N_TRAJ=500 T16=0 sbatch ... (as above)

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
echo "=== worktree $PWD commit $(git rev-parse HEAD)"

CONFIG="${CONFIG:-/leonardo_work/INF26_sft/ecellini/ferm_runs/dd3/output/start_sources/wilson_8x8_b5.6_k0.153_fused}"
N_TRAJ="${N_TRAJ:-250}"
FORCE_TOL="${FORCE_TOL:-1e-7}"
out="${OUT:-output/force_solves_fermions/${SLURM_JOB_ID:-manual}}"
mkdir -p "$out"
# --reference: the solver defaults of before 12 December (main_hmc.py module doc, Defaults); the flags given win
COMMON=(--device cuda --reference --D 4 --T 8 --L 8 --N 3 --fermions wilson --beta 5.6 --kappa 0.153 --batch 16
        --tau 1.0 --n-steps 10 --n-gauge-substeps 4 --fast --kernel cuda --md-kernels all
        --start-config "$CONFIG" --therm 0 --n-traj "$N_TRAJ" --meas-every 25 --checkpoint-every 50)
[[ "${RESUME:-0}" == 1 ]] && COMMON+=(--resume)
rc_all=0

if [[ "${B16C:-0}" == 1 ]]; then
  for how in outside native; do
    echo "=== b16c_${how} $(date -Is)"
    flag=(); [[ "$how" == native ]] && flag=(--combo-native)
    if python main/profile_solver_fermions.py --config "$CONFIG" --batch 16 --sections combo ${flag[@]+"${flag[@]}"} \
        --combo-tols "$FORCE_TOL" --combo-mixed-tols "$FORCE_TOL" --traj-repeats 3 --out "$out/b16c_${how}"; then
      echo "=== b16c_${how} OK $(date -Is)"
    else
      echo "=== b16c_${how} FAILED rc=$? $(date -Is)"
      rc_all=1
    fi
  done
fi

#   [:·:]   one seed per variant: the trajectories differ, the ensembles do not
run() {
  local name=$1 seed=$2
  shift 2
  echo "=== ${name} $(date -Is)"
  if python main/main_hmc.py "${COMMON[@]}" --seed "$seed" --out "$out/$name" "$@"; then
    echo "=== ${name} OK $(date -Is)"
    python - "$out/$name/run_meta.json" "$name" <<'EOF'
import json, sys
meta = json.load(open(sys.argv[1]))
s, r = meta["summary"], meta["run"]

def ve(x):
    return f"{x['value']:.6g}({x['error']:.2g})" if x.get("error") is not None else f"{x['value']:.6g}"

print(f"=== summary {sys.argv[2]}: n_traj {s['n_traj_measured']} s/traj {s['seconds_per_traj']:.4f} "
      f"(excl. first {s['seconds_per_traj_excluding_first']:.4f}) acceptance {ve(s['acceptance'])} "
      f"<exp(-dH)> {ve(s['exp_minus_dH'])} plaquette {ve(s['plaquette'])} dH rms {s['dH']['rms']:.4g} "
      f"cg_iter/traj {s['cg_iter_per_traj']:.1f} solve s/traj {s['solve_seconds_per_traj']:.4f} "
      f"force_solves {r.get('force_solves')}", flush=True)
EOF
  else
    echo "=== ${name} FAILED rc=$? $(date -Is)"
    rc_all=1
  fi
}

VARIANTS="${VARIANTS:-production zero zero_mixed}"
for v in ${VARIANTS//,/ }; do
  case "$v" in
    production) run production 11 ;;
    zero) run zero 12 --force-guess zero --force-tol "$FORCE_TOL" ;;
    zero_mixed) run zero_mixed 13 --force-guess zero --force-tol "$FORCE_TOL" --precision mixed ;;
    *) echo "unknown variant $v"; rc_all=2 ;;
  esac
done

if [[ "${T16:-1}" == 1 ]]; then
  echo "=== t16b16 timing $(date -Is)"
  if python main/profile_solver_fermions.py --config "$CONFIG" --batch 16 --tile 2 --sections combo --combo-native \
      --combo-tols "$FORCE_TOL" --combo-mixed-tols "$FORCE_TOL" --traj-repeats 1 --out "$out/t16b16"; then
    echo "=== t16b16 OK $(date -Is)"
  else
    echo "=== t16b16 FAILED rc=$? $(date -Is)"
    rc_all=1
  fi
fi
echo "=== all runs done rc=${rc_all} $(date -Is)"
exit "$rc_all"
