#!/bin/bash
#SBATCH --account=INF26_sft
#SBATCH --job-name=neoqcd-rex-fermions-ladder
#SBATCH -e reports/errors_%x_%j
#SBATCH -o reports/output_%x_%j
#SBATCH --gpus-per-node=4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --chdir=/leonardo_work/INF26_sft/ecellini/neoqcd_test

# Runs in a test worktree (sbatch --chdir=...); never in the production checkout.
# reports/ must exist in the worktree before sbatch (SLURM opens -o/-e before the script runs).
# Also runs as the command of job/debug_tests_fermions.sh (-- bash job/debug_rex_fermions_ladder.sh):
# it then keeps that job's environment and its DEADLINE.

# Pilot of the fermionic REX on the optimal ladder (fermions_plan.md phase 5; main/main_rex_fermions.py,
# single process, one run per GPU, fused hop and MD kernels): 8^4 SU(3), N_f = 2 Wilson, beta = 5.6,
# kappa = 0.153 (antiperiodic quarks), gauge-only cube defect of size L_d at time slice 4, spatial
# corner 3 (utils.Defect, as job/debug_pg_fermions.sh); two set-ups, L_d = 2 with N2 rungs and L_d = 3
# with N3 rungs, CHAINS ladders each; HMC tau = 1, 8 Omelyan steps x 4 gauge substeps; DEO swaps
# (alternating), periodic translation of the bc = 1 replica. Start: the thermalised 8^4 configurations
# at bc = 1 (START: the fused w8f run, 16 chains, trajectory 500, P = 0.56637(20); START2 for the
# second seed: the independent --fast w8 run, trajectory 325), reused cyclically (--start-repeat).
#
# MODE (environment):
#   ladder  (default) three stages in one job:
#           1. uniform ladders: GPU 0/1 L_d = 2 seeds 1/2, GPU 2/3 L_d = 3 seeds 1/2 (u2_s1 ... u3_s2),
#              THERM1 REX steps (with swaps), then measured steps until the stage's time is up
#              (--max-run-minutes: a fraction FRAC1 of the time left);
#           2. main/optimal_ladder.py on the two seeds of each set-up (variance metric, pooled; same
#              number of rungs) -> ladder2.json, ladder3.json;
#           3. the same runs on the optimal ladders (o2_s1 ... o3_s2), each started from the final
#              configurations of its stage-1 run, THERM3 REX steps, then measured steps until the end.
#           A stage-1 run that dies within the first minutes is restarted without the MD kernels
#           (FALLBACK, default --kernel cuda only), so one kernel problem does not cost the job.
#   extend  the runs of RUNS (default "u2_s1 o2_s1 u3_s1 o3_s1", one per GPU) until the end: resumed if
#           they have a checkpoint, else started. o<L_d>e_s<seed> (e.g. o3e_s1) is the optimal-ladder run
#           with both swap rounds every step (--swap-parity even_odd), started from the final
#           configurations of o<L_d>_s<seed>.
# Then a summary per run (from run_meta.json): swap acceptance per edge, round trips, plaquette per rung,
# <exp(-dH)> per rung, HMC acceptance, seconds and solves per step.
# Exit code: the first non-zero exit code of a run (after its restart without the MD kernels), of
# optimal_ladder.py or of a summary; the later runs still go on.
# Outputs in PILOT (default output/rex_fermions/pilot_ladder): <run>/ (main_rex_fermions.py outputs),
# <run>.log, ladder2.json/.log, ladder3.json/.log.
# Usage: sbatch --chdir=<worktree> -J ferm-<tag>-ladder job/debug_rex_fermions_ladder.sh
#        sbatch --chdir=<worktree> -J ferm-<tag>-tests job/debug_tests_fermions.sh <units> -- bash job/debug_rex_fermions_ladder.sh
#        MODE=extend RUNS="o2_s1 o2_s2 o3_s1 o3_s2" sbatch ... job/debug_rex_fermions_ladder.sh

set -uo pipefail

if [[ -z "${DEADLINE:-}" ]]; then  # standalone: own environment and deadline (job end - 90 s)
  module load profile/deeplrn
  module load cineca-ai/
  source /leonardo_work/INF26_sft/ecellini/neoqcd/.sunenv/bin/activate
  export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
  left=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %L 2>/dev/null)
  if [[ "$left" =~ ^(([0-9]+)-)?(([0-9]+):)?([0-9]+):([0-9]+)$ ]]; then  # [D-][HH:]MM:SS
    left=$(( 10#${BASH_REMATCH[2]:-0} * 86400 + 10#${BASH_REMATCH[4]:-0} * 3600 + 10#${BASH_REMATCH[5]} * 60
             + 10#${BASH_REMATCH[6]} ))
  else left=1800; fi
  DEADLINE=$(( $(date +%s) + left - 90 ))
fi
mkdir -p reports
export OMP_NUM_THREADS=1
echo "=== rex ladder pilot: worktree $PWD commit $(git rev-parse HEAD) $(date -Is), deadline $(date -d "@$DEADLINE" -Is)"

MODE="${MODE:-ladder}"
P="${PILOT:-output/rex_fermions/pilot_ladder}"
W8="/leonardo_work/INF26_sft/ecellini/neoqcd_test/output/hmc_fermions"
START="${START:-$W8/wilson_8x8_b5.6_k0.153_fused/checkpoint}"
START2="${START2:-$W8/wilson_8x8_b5.6_k0.153_fast/checkpoint}"
N2="${N2:-10}" N3="${N3:-14}" CHAINS="${CHAINS:-2}"
THERM1="${THERM1:-40}" THERM3="${THERM3:-20}" FRAC1="${FRAC1:-0.47}"
KERNELS=(${KERNELS---kernel cuda --md-kernels all})  # KERNELS="" : the --fast operator
FALLBACK=(${FALLBACK---kernel cuda})
SUMMARY_S=40  # kept for the summary at the end
mkdir -p "$P"

PHYS=(--D 4 --T 8 --L 8 --N 3 --beta 5.6 --fermions wilson --kappa 0.153 --time-sign -1
      --defect-shape cube --time-slice 4 --space-slice 3 --n-chains "$CHAINS"
      --tau 1.0 --n-steps 8 --n-gauge-substeps 4 --integrator omelyan
      --swap-parity alternating --periodic-translation --fast
      --steps 1000000 --checkpoint-every 100 --log-every 50)

ld_of() { echo "${1:1:1}"; }            # u2_s1 -> 2
seed_of() { echo "${1##*_s}"; }         # u2_s1 -> 1
rungs_of() { [[ "$(ld_of "$1")" == 2 ]] && echo "$N2" || echo "$N3"; }

run_args() {  # NAME: the options of that run (ladder, defect size, seed, start, therm)
  local name="$1" ld seed
  ld=$(ld_of "$name"); seed=$(seed_of "$name")
  local args=("${PHYS[@]}" --defect-size "$ld" --seed "$seed" --out "$P/$name")
  case "$name" in
    u*) args+=(--n-rep "$(rungs_of "$name")" --therm "$THERM1" --start-repeat
               --start-config "$([[ $seed == 1 ]] && echo "$START" || echo "$START2")") ;;
    o?e_*) args+=(--ladder "$P/ladder${ld}.json" --therm "$THERM3" --swap-parity even_odd --seed "$((seed + 100))"
                  --start-config "$P/o${ld}_s${seed}/checkpoint") ;;  # own seed: not the streams of o<L_d>_s<seed>
    o*) args+=(--ladder "$P/ladder${ld}.json" --therm "$THERM3" --start-config "$P/u${ld}_s${seed}/checkpoint") ;;
  esac
  printf '%s\n' "${args[@]}"
}

launch() {  # GPU NAME MINUTES [kernel flags...]: one run in the background, its pid in PIDS[NAME]
  # The kernel flags of a new run are kept in <run>.kernels; a resume uses those (resume key).
  local gpu="$1" name="$2" minutes="$3"; shift 3
  local -a args kflags=("$@")
  mapfile -t args < <(run_args "$name")
  if [[ -f "$P/$name/rex_state.pt" ]]; then
    args+=(--resume)
    [[ -f "$P/$name.kernels" ]] && read -r -a kflags < "$P/$name.kernels"
  else
    echo "${kflags[*]}" > "$P/$name.kernels"
  fi
  echo "=== $(date -Is) GPU ${gpu} ${name} (${minutes} min) ${kflags[*]} ${args[*]}"
  CUDA_VISIBLE_DEVICES="$gpu" timeout -s TERM "$(awk -v m="$minutes" 'BEGIN{printf "%d", m * 60 + 120}')" \
    python main/main_rex_fermions.py --device cuda --max-run-minutes "$minutes" "${kflags[@]}" "${args[@]}" \
    >> "$P/$name.log" 2>&1 &
  PIDS[$name]=$!
}

minutes_until() {  # SECONDS_FROM_NOW_TO_STOP -> minutes (one decimal)
  awk -v s="$1" 'BEGIN{printf "%.1f", (s > 60 ? s : 60) / 60}'
}

declare -A PIDS
GPUS=(0 1 2 3)
RUN3=()
JOB_RC=0  # the job's exit code: the first non-zero exit code of a run, a ladder or a summary

failed() {  # CODE: keep CODE in JOB_RC unless an earlier failure is there
  (( $1 == 0 || JOB_RC != 0 )) || JOB_RC=$1
}

wait_runs() {  # NAME...: wait for the runs, print their exit codes, keep a failure in JOB_RC
  local name st
  for name in "$@"; do
    st=0; wait "${PIDS[$name]}" || st=$?
    echo "=== ${name} exit ${st}"; failed "$st"
  done
}

summary() {
  python - "$P" "$@" <<'EOF'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
for name in sys.argv[2:]:
    meta_path = root / name / "run_meta.json"
    if not meta_path.exists():
        print(f"--- {name}: no run_meta.json"); continue
    m = json.loads(meta_path.read_text()); s = m.get("summary", {}); h = s.get("history", {})
    lad = m["parameters"]["ladder_values"]
    print(f"--- {name}: ladder {[round(v, 4) for v in lad]}")
    print(f"    steps {s.get('steps_total')} (measured {s.get('steps_measured')}), {s.get('seconds_per_step')} s/step "
          f"({s.get('seconds_per_step_per_configuration')} s per configuration), solves/step {s.get('solves_per_step')}, "
          f"cg_iter/step {s.get('cg_iter_per_step')}, hmc acc {s.get('hmc_acceptance')}")
    print(f"    swap acceptance per edge {[round(a, 3) for a in s.get('swap_acceptance', [])]}")
    print(f"    round trips {h.get('round_trips')} mean {h.get('round_trip_steps')} +- {h.get('round_trip_steps_sem')} steps, "
          f"per walker-step {h.get('round_trips_per_walker_step')}")
    print(f"    plaquette per rung {[round(v, 5) for v in s.get('plaquette_per_rung', [])]}")
    print(f"    <exp(-dH)> per rung {[round(v, 3) for v in s.get('exp_minus_dH_per_rung', [])]}")
    top = h.get("plaquette_top", {})
    print(f"    top rung plaquette {top.get('value')} +- {top.get('error')} tau_int {top.get('tau_int')} (steps)")
    da = h.get("defect_action", {})
    if da.get("variance"):
        print(f"    Var(S_D) per rung {[round(v, 3) for v in da['variance']]}")
    print(f"    convergence {s.get('convergence')}")
EOF
}

case "$MODE" in
  ladder)
    now=$(date +%s); budget=$(( DEADLINE - now - SUMMARY_S ))
    stage1=$(awk -v b="$budget" -v f="$FRAC1" 'BEGIN{printf "%d", b * f}')
    m1=$(minutes_until "$stage1")
    i=0
    for name in u2_s1 u2_s2 u3_s1 u3_s2; do launch "${GPUS[$i]}" "$name" "$m1" "${KERNELS[@]}"; i=$((i + 1)); done
    sleep 180  # a run that died at start (kernel build or load problem) is restarted without the MD kernels
    i=0
    for name in u2_s1 u2_s2 u3_s1 u3_s2; do
      if ! kill -0 "${PIDS[$name]}" 2>/dev/null; then
        wait "${PIDS[$name]}"; rc=$?
        if (( rc != 0 )); then
          echo "=== ${name} exited with ${rc} at start: last lines"; tail -n 20 "$P/$name.log"
          mv "$P/$name" "$P/${name}_failed_$(date +%s)" 2>/dev/null
          left=$(( now + stage1 - $(date +%s) ))
          launch "${GPUS[$i]}" "$name" "$(minutes_until "$left")" "${FALLBACK[@]}"
        fi
      fi
      i=$((i + 1))
    done
    wait_runs u2_s1 u2_s2 u3_s1 u3_s2
    summary u2_s1 u2_s2 u3_s1 u3_s2; failed $?
    for ld in 2 3; do
      echo "=== $(date -Is) optimal ladder L_d = ${ld}"
      python main/optimal_ladder.py "$P/u${ld}_s1" "$P/u${ld}_s2" --output "$P/ladder${ld}.json" 2>&1 | tee "$P/ladder${ld}.log"
      failed $?  # stage 3 then extends the uniform run instead
    done
    now=$(date +%s); m3=$(minutes_until $(( DEADLINE - now - SUMMARY_S )))
    i=0
    for name in o2_s1 o2_s2 o3_s1 o3_s2; do
      ld=$(ld_of "$name"); seed=$(seed_of "$name")
      if [[ -f "$P/ladder${ld}.json" && -f "$P/u${ld}_s${seed}/checkpoint.json" ]]; then
        launch "${GPUS[$i]}" "$name" "$m3" "${KERNELS[@]}"
      else  # no optimal ladder: extend the uniform run instead
        echo "=== no ladder${ld}.json or no u${ld}_s${seed} checkpoint: extending u${ld}_s${seed} on GPU ${GPUS[$i]}"
        launch "${GPUS[$i]}" "u${ld}_s${seed}" "$m3" "${KERNELS[@]}"
        name="u${ld}_s${seed}"
      fi
      RUN3[$i]="$name"; i=$((i + 1))
    done
    wait_runs "${RUN3[@]}"
    summary u2_s1 u2_s2 u3_s1 u3_s2 o2_s1 o2_s2 o3_s1 o3_s2; failed $?
    ;;
  extend)
    r="${RUNS:-u2_s1 o2_s1 u3_s1 o3_s1}"
    read -r -a runs <<< "${r//:/ }"  # spaces or colons (sbatch --export=ALL,MODE=extend,RUNS=a:b:c:d)
    now=$(date +%s); m=$(minutes_until $(( DEADLINE - now - SUMMARY_S )))
    i=0
    for name in "${runs[@]}"; do launch "${GPUS[$i]}" "$name" "$m" "${KERNELS[@]}"; i=$((i + 1)); done
    wait_runs "${runs[@]}"
    summary "${runs[@]}"; failed $?
    ;;
  *)
    echo "unknown MODE=${MODE}"; exit 2 ;;
esac
#  \o/
echo "=== rex ladder pilot done $(date -Is), exit ${JOB_RC}"
exit "$JOB_RC"
