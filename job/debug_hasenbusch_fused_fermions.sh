#!/bin/bash
#SBATCH --account=INF26_sft
#SBATCH --job-name=neoqcd-hasenbusch-fused-fermions
#SBATCH -e reports/errors_%x_%j
#SBATCH -o reports/output_%x_%j
#SBATCH --gpus-per-node=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00

# Fused Hasenbusch (neoqcd.fermions.fused_hasenbusch) against the plain fused trajectory on one A100,
# in a test worktree (submit with sbatch --chdir=$PWD from it; reports/ must exist), or as the command
# of job/debug_tests_fermions.sh (`-- bash job/debug_hasenbusch_fused_fermions.sh`).
# Configurations: the thermalised w8f ensemble (8^4, beta 5.6, kappa 0.153), read only from CONFIG.
# STEPS (space-separated, in order; default "main hb8 hb16"):
#   main  main_hmc.py on 8^4, B = 16 from CONFIG, --kernel cuda --md-kernels all: the plain term
#         (10 x 4 omelyan) and Hasenbusch kappa' = 0.13, 6 x 2 x 4 (MAIN_TRAJ trajectories each, default
#         4): the driver path end to end, seconds and CG iterations per trajectory, acceptance;
#   hb8   profile_solver_fermions.py --sections hbfused on 8^4, B = 16: production vs fused Hasenbusch
#         at HB_STEPS (HB8_TRAJ timed trajectories each, default 16, after one warm-up), plus the
#         exactness check (one trajectory, every kernel vs the torch molecular dynamics, tol 1e-12);
#   hb16  the same on 16^4 = replicas 0-15 tiled 2^4 (HB16_TRAJ, default 6), without the exactness check.
# HB_STEPS default "0.14:4x2x5 0.13:6x2x4" (the two best settings of doc/fermions_solver_profile.md 5.5);
# HB_SEED (optional) is the profile's --seed (another seed: independent momenta and pseudofermions).
# Outputs in output/hasenbusch_fused/<job id>/ (main_hmc run directories, results.json of each profile run).

set -uo pipefail

module load profile/deeplrn
module load cineca-ai/
source /leonardo_work/INF26_sft/ecellini/neoqcd/.sunenv/bin/activate
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export NEOQCD_KERNEL_CACHE="${NEOQCD_KERNEL_CACHE:-$HOME/.cache/neoqcd/kernels}"
mkdir -p reports
echo "=== worktree $PWD commit $(git rev-parse HEAD)"

CONFIG="${CONFIG:-/leonardo_work/INF26_sft/ecellini/ferm_runs/dd3/output/start_sources/wilson_8x8_b5.6_k0.153_fused}"
out="output/hasenbusch_fused/${SLURM_JOB_ID:-manual}"
mkdir -p "$out"
read -r -a HB <<< "${HB_STEPS:-0.14:4x2x5 0.13:6x2x4}"
rc_all=0

# [:·:]  every step reports its own exit code
step() {
  local name=$1
  shift
  echo "=== ${name} $(date -Is)"
  if "$@"; then
    echo "=== ${name} OK $(date -Is)"
  else
    echo "=== ${name} FAILED rc=$? $(date -Is)"
    rc_all=1
  fi
}

# --reference: the solver defaults of before 12 December (main_hmc.py module doc, Defaults); the flags given win
MAIN=(python main/main_hmc.py --reference --D 4 --T 8 --L 8 --N 3 --beta 5.6 --kappa 0.153 --batch 16 --device cuda
      --fast --kernel cuda --md-kernels all --start-config "$CONFIG"
      --start-replicas 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 --n-traj "${MAIN_TRAJ:-4}" --checkpoint-every 0)
PROF=(python main/profile_solver_fermions.py --config "$CONFIG" --batch 16 --sections hbfused --hb-steps "${HB[@]}"
      ${HB_SEED:+--seed "$HB_SEED"})

for s in ${STEPS:-main hb8 hb16}; do
  case "$s" in
    main)
      step main_plain srun "${MAIN[@]}" --n-steps 10 --n-gauge-substeps 4 --out "$out/main_plain"
      step main_hb srun "${MAIN[@]}" --kappa-heavy 0.13 --n-steps 6 --n-heavy-substeps 2 --n-gauge-substeps 4 \
        --out "$out/main_hb"
      for d in main_plain main_hb; do
        python - "$out/$d/run_meta.json" <<'EOF' || true
import json, sys
m = json.load(open(sys.argv[1]))
s = m["summary"]
print(f"=== {sys.argv[1]}: {s['seconds_per_traj_excluding_first']} s/traj (first excluded), "
      f"cg_iter/traj {s['cg_iter_per_traj']}, solves/traj {s['solves_per_traj']}, dH rms {s['dH']['rms']}, "
      f"acceptance {s['acceptance']['value']}, md_kernels {m['run']['md_kernels']['target']}, "
      f"levels {(m['run']['hasenbusch'] or {}).get('levels')}")
EOF
      done ;;
    hb8) step hb8 srun "${PROF[@]}" --hb-traj "${HB8_TRAJ:-16}" --hb-exact-traj 1 --out "$out/hb8" ;;
    hb16) step hb16 srun "${PROF[@]}" --tile 2 --hb-traj "${HB16_TRAJ:-6}" --hb-exact-traj 0 --out "$out/hb16" ;;
    *) echo "unknown step $s"; rc_all=2 ;;
  esac
done
echo "=== all steps done rc=${rc_all} $(date -Is)"
exit "$rc_all"
