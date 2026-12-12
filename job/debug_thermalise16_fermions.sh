#!/bin/bash
#SBATCH --account=INF26_sft
#SBATCH --job-name=neoqcd-thermalise16-fermions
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

# A 16^4 N_f = 2 Wilson ensemble at beta 5.6, kappa 0.153 (doc/fermions.md section 5h) in ONE job:
# 1. main/tile_start_fermions.py tile: BATCH (16) thermalised 8^4 configurations from SOURCES, the
#    ones with cooled charge 0 first (--select zero-charge), each tiled 2^4;
# 2. main/main_hmc.py from them on the fastest validated path (fused hop and MD kernels, force
#    solves from zero at 1e-7, mixed precision), tau 1, NSTEPS (10) Omelyan steps, 4 gauge substeps,
#    as many trajectories as fit: --max-minutes stops it RESERVE seconds (default 150) before the
#    deadline and writes the final checkpoint;
# 3. main/tile_start_fermions.py inspect on the final checkpoint: plaquette, cooled charge and the
#    translation correlation of the plaquette field at distance 8 (1 for the tiled start).
# Outputs in OUT (default output/thermalise16/<job id>): start/ (the tiled checkpoint), hmc/ (the run),
# inspect_final.json. Run as the command of job/debug_tests_fermions.sh (its DEADLINE is used):
#   sbatch --chdir=$PWD -J ferm-orex16-therm job/debug_tests_fermions.sh test_fermions_tile_start \
#       -- bash job/debug_thermalise16_fermions.sh
# MODE=resume (with OUT of an earlier job) continues OUT/hmc with --resume (same arguments, until the
# deadline), after copying its checkpoint to OUT/hmc_traj<k> (k = its trajectory) so that what was
# measured on it stays; the inspection goes to OUT/inspect_<job id>.json.
# MODE=analyse (with OUT of a finished run) only analyses OUT/hmc/observables.csv: Gamma method of
# main_hmc.gamma_summary (neoqcd.obs, S = 2, the chains as replicas) for the plaquette, the acceptance
# and exp(-dH) after the cuts CUTS (default "0 25 50 75 100"), written to OUT/analysis.json.

set -euo pipefail

if [[ -z "${VIRTUAL_ENV:-}" ]]; then
  module load profile/deeplrn
  module load cineca-ai/
  source /leonardo_work/INF26_sft/ecellini/neoqcd/.sunenv/bin/activate
fi
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
mkdir -p reports
echo "=== worktree $PWD commit $(git rev-parse HEAD)"

JOB="${SLURM_JOB_ID:-manual}"
OUT="${OUT:-output/thermalise16/${JOB}}"
RUNS=/leonardo_work/INF26_sft/ecellini/ferm_runs/plaq_e/output/plaquette_8x8_fermions/fast
SOURCES="${SOURCES:-$RUNS/a/checkpoint $RUNS/b/checkpoint}"
BATCH="${BATCH:-16}"
NSTEPS="${NSTEPS:-10}"
SEED="${SEED:-16016}"
RESERVE="${RESERVE:-150}"
END="${DEADLINE:-$(( $(date +%s) + 28 * 60 ))}"
mkdir -p "$OUT"

if [[ "${MODE:-run}" == analyse ]]; then
  echo "=== $(date -Is) analyse $OUT/hmc/observables.csv"
  python - "$OUT/hmc/observables.csv" "$OUT/analysis.json" ${CUTS:-0 25 50 75 100} <<'EOF'
import json
import sys

import numpy as np

sys.path.insert(0, "main")
from main_hmc import gamma_summary  # noqa: E402
from neoqcd.fermions.io import read_observables  # noqa: E402

cols = read_observables(sys.argv[1])
B = int(cols["replica"].max()) + 1
n = int(cols["traj"].max()) + 1
order = np.lexsort((cols["replica"], cols["traj"]))
data = {k: cols[k][order].reshape(n, B) for k in ("plaquette", "accepted", "exp_mdH", "dH")}
out = {"trajectories": n, "chains": B, "cuts": {}}
for cut in (int(c) for c in sys.argv[3:]):
    if n - cut < 10:
        continue
    res = {k: gamma_summary(data[k][cut:]) for k in ("plaquette", "accepted", "exp_mdH")}
    res["dH_rms"] = float(np.sqrt((data["dH"][cut:] ** 2).mean()))
    out["cuts"][str(cut)] = res
    p = res["plaquette"]
    print(f"cut {cut}: {n - cut} trajectories x {B} chains: plaquette {p['value']:.6f}({p['error']:.6f}) "
          f"tau_int {p['tau_int']} [{p['status']}], acceptance {res['accepted']['value']:.4f}"
          f"({res['accepted']['error']:.4f}), <exp(-dH)> {res['exp_mdH']['value']:.4f}({res['exp_mdH']['error']:.4f}), "
          f"rms dH {res['dH_rms']:.3f}")
json.dump(out, open(sys.argv[2], "w"), indent=1)
EOF
  exit 0
fi

resume=() inspect_json="$OUT/inspect_final.json"
if [[ "${MODE:-run}" == resume ]]; then
  k=$(python -c "import json; print(json.load(open('$OUT/hmc/checkpoint.json'))['trajectory'])")
  mkdir -p "$OUT/hmc_traj$k"
  cp -n "$OUT/hmc/checkpoint.json" "$OUT/hmc/checkpoint.pt" "$OUT/hmc_traj$k/"
  echo "=== $(date -Is) resume $OUT/hmc from trajectory $k (copy in $OUT/hmc_traj$k)"
  resume=(--resume) inspect_json="$OUT/inspect_${JOB}.json"
else
  echo "=== $(date -Is) tile: $SOURCES -> $OUT/start"
  # shellcheck disable=SC2086
  python main/tile_start_fermions.py tile --source $SOURCES --tile 2 --batch "$BATCH" --select zero-charge \
    --out "$OUT/start/checkpoint" --device cuda
fi

minutes=$(python -c "print(max(1.0, ($END - $(date +%s) - $RESERVE) / 60.0))")
echo "=== $(date -Is) HMC 16^4, batch $BATCH, n_steps $NSTEPS, --max-minutes $minutes ${resume[*]+${resume[*]}}"
#  T: [#####.....] -> equilibrium   as many trajectories as the clock allows, then one checkpoint
# --reference: the solver defaults of before 12 December (main_hmc.py module doc, Defaults); the flags given win
python main/main_hmc.py --device cuda --reference --D 4 --T 16 --L 16 --N 3 --fermions wilson --beta 5.6 --kappa 0.153 \
  --batch "$BATCH" --tau 1.0 --n-steps "$NSTEPS" --n-gauge-substeps 4 --integrator omelyan \
  --fast --kernel cuda --md-kernels all --force-guess zero --force-tol 1e-7 --precision mixed \
  --start-config "$OUT/start" --therm 0 --n-traj 2000 --meas-every 5 --checkpoint-every 25 \
  --seed "$SEED" --max-minutes "$minutes" --out "$OUT/hmc" ${resume[@]+"${resume[@]}"}

echo "=== $(date -Is) inspect the final configurations"
python main/tile_start_fermions.py inspect --config "$OUT/hmc" --period 8 --json "$inspect_json" \
  --device cuda || echo "=== inspect failed (the ensemble is unaffected)"
echo "=== $(date -Is) done: $OUT"
