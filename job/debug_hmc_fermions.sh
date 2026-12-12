#!/bin/bash
#SBATCH --account=INF26_sft
#SBATCH --job-name=neoqcd-hmc-fermions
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

# Runs in the test worktree; never in the production checkout.
# reports/ must exist in the test worktree before sbatch (SLURM opens -o/-e before the script runs).

# N_f = 2 Wilson HMC benchmarks of fermions_plan.md (phase 1, Benchmark and cost), one A100, fp64:
#   w4  4^4 SU(3), beta = 1.0, kappa = 0.1, with the exact log det every trajectory (1536 x 1536);
#   w8  8^4 SU(3), beta = 5.6, kappa = 0.153 (MIT point), no exact log det;
#   w8b as w8 with kappa = 0.1545 (optional, not in the default POINTS).
# All points use the fast even-odd operator (--fast, fp64, default colour product); the output
# directories end in _fast so no old non-fast checkpoint is resumed.
# Fused CUDA hop kernel (neoqcd.fermions.fused, --kernel cuda, default link layout soa; optional,
# not in the default POINTS; output directories end in _fused, so they never resume a --fast run):
#   w4f  as w4 with --kernel cuda (validate against w4: plaquette 0.06084(19), <log det> 0.9248(50);
#        openQCD 0.060765(28));
#   w8f  as w8 with --kernel cuda (validate against w8: plaquette 0.56609(29) after trajectory 120;
#        openQCD 0.5661(5));
#   w16  16^4 SU(3), beta = 5.6, kappa = 0.153, --kernel cuda --precision double, batch 16, cold
#        start, 20 thermalisation + 60 trajectories, checkpoint every 10 (n-steps 16: a first
#        guess for the 16x larger volume; adjust after the first acceptance numbers). It needs
#        more than one 30-minute debug slot: resubmit to extend (--resume is automatic).
# DD-HMC (Luescher hep-lat/0409106, --dd-blocks; optional, not in the default POINTS):
#   dd8  the physics of w8f (8^4 SU(3), beta = 5.6, kappa = 0.153, batch 16, --fast --kernel cuda)
#        with 4^4 blocks (active-link fraction 0.094), the paper's translations (--dd-translation
#        luscher), tau 0.5, Schur 4 x block 2 x gauge 4 steps, cold start, 200 thermalisation + 300
#        trajectories (directory suffix _ddfused). A pilot: compare the plaquette with w8f /
#        openQCD 0.5661(5) (the small active fraction makes thermalisation and autocorrelation
#        long: resubmit to extend) and read the acceptance and the Schur/block cost split in
#        run_meta.json ("run"."dd").
#   dd8r the same chain on the reference operators, 20 trajectories (suffix _dd): with the same
#        seed its rows must reproduce the first 20 of dd8 (dH equal to the solver level at first,
#        the difference growing slowly along the chain; the same accept decisions): the GPU check
#        of the fused DD path, and the reference cost per trajectory.
#   dd8t the physics of dd8 from THERMALISED configurations: replicas 0-3 of the w8f checkpoint
#        (--start-config $W8F_SOURCE, default output/start_sources/wilson_8x8_b5.6_k0.153_fused: a
#        copy of checkpoint.* and run_meta.json of the w8f run $W8F_ORIGIN, made by the job when
#        absent; default origin the fused w8f run of the neoqcd_test worktree, read only),
#        batch 4, --fast --kernel cuda, luscher translations, no thermalisation, tau and steps from
#        DD_TAU (2.0), DD_N_STEPS (Schur, 3), DD_N_BLOCK (2), DD_N_GAUGE (4) (the dd8s scan: 2 Schur
#        steps at tau 2 are unstable, 3 give ~75% acceptance, 4 give ~92%),
#        DD_N_TRAJ trajectories (400; resubmit with a larger DD_N_TRAJ to extend; suffix
#        _ddfused_w8f; seed DD_SEED, default 4321, not the source's 1234). Compare the plaquette
#        with w8f / openQCD 0.5661(5).
#   dd8s an integrator scan for dd8t: the same start, DD_SCAN="tau:n_steps:n_block:n_gauge ..."
#        (default below), DD_SCAN_TRAJ (12) trajectories each, into dd8s_<tau>_<n>_<m>_<k>
#        directories (rerunning a setting resumes it); read acceptance, dH rms and seconds per
#        trajectory from each run_meta.json.
# Every point runs with --reference (run_point): the solver defaults of before 12 December for what it does
# not give (main_hmc.py module doc, Defaults), so the points keep their meaning and their checkpoints resume.
# Outputs in output/hmc_fermions/<name>/ (observables.csv, run_meta.json, checkpoint.*).
# A point whose checkpoint exists is resumed (--resume), so resubmitting extends a run that hit
# the wall time; to restart from scratch remove its directory first.
# Usage: sbatch job/debug_hmc_fermions.sh            (both points)
#        POINTS="w8" sbatch job/debug_hmc_fermions.sh [extra flags for main/main_hmc.py]
#        POINTS="w4f w8f" sbatch job/debug_hmc_fermions.sh      (fused kernel validation)
#        POINTS="dd8r dd8" sbatch job/debug_hmc_fermions.sh      (DD-HMC check and pilot)
#        POINTS="dd8s" sbatch job/debug_hmc_fermions.sh           (DD integrator scan from w8f)
#        POINTS="dd8t" DD_N_TRAJ=1200 sbatch job/debug_hmc_fermions.sh   (DD-HMC from w8f)

set -euo pipefail

module load profile/deeplrn
module load cineca-ai/
# The environment lives only in the production checkout: activate it by absolute path, but import
# the package of the test worktree (PYTHONPATH first).
source /leonardo_work/INF26_sft/ecellini/neoqcd/.sunenv/bin/activate
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
mkdir -p reports
echo "=== worktree $PWD commit $(git rev-parse HEAD)"
export OMP_NUM_THREADS=1

POINTS="${POINTS:-w4 w8}"
SEED="${SEED:-1234}"

run_point() {
  # run_point <name> <suffix: fast|fused|dd|ddfused> <main_hmc.py arguments...>
  local name="$1" suffix="$2"; shift 2
  local out="output/hmc_fermions/${name}_${suffix}"
  local resume=()
  if [[ -f "${out}/checkpoint.json" ]]; then resume=(--resume); fi
  mkdir -p "$out"
  echo "=== ${name} $(date -Is) ${resume[*]:-}"
  # --reference: the solver defaults of before 12 December (main_hmc.py module doc, Defaults); the flags given win
  srun python main/main_hmc.py --device cuda --reference --seed "$SEED" --out "$out" "${resume[@]}" "$@"
}

W8F_SOURCE="${W8F_SOURCE:-output/start_sources/wilson_8x8_b5.6_k0.153_fused}"
W8F_ORIGIN="${W8F_ORIGIN:-/leonardo_work/INF26_sft/ecellini/neoqcd_test/output/hmc_fermions/wilson_8x8_b5.6_k0.153_fused}"
ensure_w8f_source() {
  # a private copy of the thermalised w8f checkpoint (the origin is only read)
  if [[ ! -f "${W8F_SOURCE}/checkpoint.json" ]]; then
    mkdir -p "$W8F_SOURCE"
    cp "${W8F_ORIGIN}/checkpoint.pt" "${W8F_ORIGIN}/checkpoint.json" "${W8F_ORIGIN}/run_meta.json" "$W8F_SOURCE/"
    echo "=== copied ${W8F_ORIGIN} -> ${W8F_SOURCE}"
  fi
}

for point in $POINTS; do
  case "$point" in
    w4) run_point "wilson_4x4_b1.0_k0.1" fast \
          --D 4 --T 4 --L 4 --N 3 --fermions wilson --beta 1.0 --kappa 0.1 --batch 4 \
          --tau 1.0 --n-steps 6 --n-gauge-substeps 2 --integrator omelyan --start cold \
          --therm 50 --n-traj 300 --meas-every 1 --checkpoint-every 50 --exact-logdet --fast "${@}" ;;
    w8) run_point "wilson_8x8_b5.6_k0.153" fast \
          --D 4 --T 8 --L 8 --N 3 --fermions wilson --beta 5.6 --kappa 0.153 --batch 16 \
          --tau 1.0 --n-steps 10 --n-gauge-substeps 4 --integrator omelyan --start cold \
          --therm 100 --n-traj 400 --meas-every 10 --checkpoint-every 25 --fast "${@}" ;;
    w8b) run_point "wilson_8x8_b5.6_k0.1545" fast \
          --D 4 --T 8 --L 8 --N 3 --fermions wilson --beta 5.6 --kappa 0.1545 --batch 16 \
          --tau 1.0 --n-steps 10 --n-gauge-substeps 4 --integrator omelyan --start cold \
          --therm 100 --n-traj 400 --meas-every 10 --checkpoint-every 25 --fast "${@}" ;;
    w4f) run_point "wilson_4x4_b1.0_k0.1" fused \
          --D 4 --T 4 --L 4 --N 3 --fermions wilson --beta 1.0 --kappa 0.1 --batch 4 \
          --tau 1.0 --n-steps 6 --n-gauge-substeps 2 --integrator omelyan --start cold \
          --therm 50 --n-traj 300 --meas-every 1 --checkpoint-every 50 --exact-logdet --fast --kernel cuda "${@}" ;;
    w8f) run_point "wilson_8x8_b5.6_k0.153" fused \
          --D 4 --T 8 --L 8 --N 3 --fermions wilson --beta 5.6 --kappa 0.153 --batch 16 \
          --tau 1.0 --n-steps 10 --n-gauge-substeps 4 --integrator omelyan --start cold \
          --therm 100 --n-traj 400 --meas-every 10 --checkpoint-every 25 --fast --kernel cuda "${@}" ;;
    w16) run_point "wilson_16x16_b5.6_k0.153" fused \
          --D 4 --T 16 --L 16 --N 3 --fermions wilson --beta 5.6 --kappa 0.153 --batch 16 \
          --tau 1.0 --n-steps 16 --n-gauge-substeps 4 --integrator omelyan --start cold \
          --therm 20 --n-traj 60 --meas-every 1 --checkpoint-every 10 \
          --fast --kernel cuda --precision double "${@}" ;;
    dd8) run_point "wilson_8x8_b5.6_k0.153" ddfused \
          --D 4 --T 8 --L 8 --N 3 --fermions wilson --beta 5.6 --kappa 0.153 --batch 16 \
          --tau 0.5 --n-steps 4 --n-block-substeps 2 --n-gauge-substeps 4 --integrator omelyan --start cold \
          --dd-blocks 4,4,4,4 --dd-translation luscher \
          --therm 200 --n-traj 300 --meas-every 10 --checkpoint-every 50 --fast --kernel cuda "${@}" ;;
    dd8r) run_point "wilson_8x8_b5.6_k0.153" dd \
          --D 4 --T 8 --L 8 --N 3 --fermions wilson --beta 5.6 --kappa 0.153 --batch 16 \
          --tau 0.5 --n-steps 4 --n-block-substeps 2 --n-gauge-substeps 4 --integrator omelyan --start cold \
          --dd-blocks 4,4,4,4 --dd-translation luscher \
          --therm 0 --n-traj 20 --meas-every 1 --checkpoint-every 10 "${@}" ;;
    dd8t) ensure_w8f_source
          run_point "wilson_8x8_b5.6_k0.153" ddfused_w8f \
          --D 4 --T 8 --L 8 --N 3 --fermions wilson --beta 5.6 --kappa 0.153 --batch 4 \
          --tau "${DD_TAU:-2.0}" --n-steps "${DD_N_STEPS:-3}" --n-block-substeps "${DD_N_BLOCK:-2}" \
          --n-gauge-substeps "${DD_N_GAUGE:-4}" --integrator omelyan \
          --start-config "$W8F_SOURCE" --start-replicas 0,1,2,3 --seed "${DD_SEED:-4321}" \
          --dd-blocks 4,4,4,4 --dd-translation luscher \
          --therm 0 --n-traj "${DD_N_TRAJ:-400}" --meas-every 10 --checkpoint-every 20 --fast --kernel cuda "${@}" ;;
    dd8s) ensure_w8f_source
          for cfg in ${DD_SCAN:-2.0:2:2:4 2.0:3:2:4 2.0:2:3:4 1.5:2:2:3 2.0:4:2:4}; do
            IFS=: read -r tau n m k <<< "$cfg"
            run_point "dd8s_${tau}_${n}_${m}_${k}" ddfused_w8f \
              --D 4 --T 8 --L 8 --N 3 --fermions wilson --beta 5.6 --kappa 0.153 --batch 4 \
              --tau "$tau" --n-steps "$n" --n-block-substeps "$m" --n-gauge-substeps "$k" --integrator omelyan \
              --start-config "$W8F_SOURCE" --start-replicas 0,1,2,3 --seed "${DD_SEED:-4321}" \
              --dd-blocks 4,4,4,4 --dd-translation luscher \
              --therm 0 --n-traj "${DD_SCAN_TRAJ:-12}" --meas-every 1 --checkpoint-every 0 --fast --kernel cuda "${@}"
          done ;;
    *) echo "unknown point $point" >&2; exit 2 ;;
  esac
done
