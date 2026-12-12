#!/bin/bash
#SBATCH --account=INF26_sft
#SBATCH --job-name=neoqcd-pg-fermions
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

# Pilot of the PG training with dynamical fermions (main/main_pg_fermions.py, doc/fermions.md section 5d):
# one node, 4 A100, one bc rung per GPU (torchrun, NCCL, rank l on cuda:l), fp64, fast even-odd operator.
# 8^4 SU(3), N_f = 2 Wilson, beta = 5.6, kappa = 0.153; gauge-only defect L_d = 2 (utils.Defect, time slice 4,
# spatial corner 3: the patch of the defect field needs a 2-site buffer); 4 rungs evenly spaced in [0, 1]
# (or LADDER=<json of main/optimal_ladder.py>), 4 chains per rank, alternating swaps, no translation.
# Field: defect-hyper-smearing, class mode, hidden 16, depth 2; patch-local gauge residual (--pg-action local).
# Epoch = 1 HMC trajectory per replica (tau = 1, 8 Omelyan steps, 4 gauge substeps), swaps, PG loss, one
# Adam step (lr 1e-3). Start: the 16 thermalised configurations of the 8^4 HMC run of 14 November (START,
# 500 trajectories at bc = 1, plaquette 0.5661(5) as openQCD), THERM trajectories at fixed labels and WARMUP
# REX steps re-equilibrate the defect, then EPOCHS epochs (checkpoint every 5; --resume always: a resubmitted
# job continues, a run killed before its first checkpoint restarts).
#
# MODE (environment):
#   train     (default) training into OUT; with EVAL=1 then --phase evaluate of OUT/cnf_initial.pt (the
#             untrained field) and OUT/cnf_checkpoint.pt (+ EXTRA_FIELDS, comma-separated name=path) on the
#             same ladder: PINN by rung, flowed swaps, phi noise per rung, phi floor (EVAL_* below).
#   evaluate  only the evaluation of FIELDS (comma-separated name=path) into OUT.
#   plaquette pure-gauge HMC (main_hmc.py --fermions none) at BETAS on 8^4: the quenched plaquette, to match
#             the dynamical 0.5661(5) (--loss-beta of the quenched baseline).
#   smoke     a few epochs of each mode (joint, quenched loss, evaluation) and a short plaquette scan: the
#             CUDA / torch 2.0 / NCCL shakedown, with timings.
#   pilot     one single-process run per GPU (RUNGS rungs evenly spaced in [0, 1] x 2 chains = the 16
#             START configurations on one A100, `pg.FermionCNFREXTrainer`): GPU 0 the joint loss, GPU 1 the
#             quenched loss at QBETA (the quenched model), GPU 2 the quenched loss at beta (no shift: the
#             fermion term alone removed); GPU 3 meanwhile the plaquette scan (GPU3=plaquette, default) or
#             the field-independent floor (GPU3=floor; it starts when the joint run has written its
#             cnf_initial.pt). TRAIN_S seconds of training (killed, resumable from
#             the last checkpoint: resubmitting continues), then EVAL_S seconds of evaluation, each GPU its
#             run's field against the untrained one (same seed and start: the same ensemble on every GPU,
#             the untrained field the common reference; EVAL_GRADIENT=1 adds the phi-noise gradient on
#             GPU 0). Sampling does not depend on the field, so the three trainings see the same chains
#             too. Outputs in PILOT (default output/pg_fermions/pilot<RUNGS>): joint/, quenched_q/,
#             quenched_b/, eval_<run>_<job>/, *.log.
#   train16   16^4 training of two fields side by side (doc 5j "NEO-REX with fermions"): one single-process
#             run per GPU on the 10 rungs of LADDER16 (the L_d = 2 ladder of doc 5j "Full ladder") x 2
#             chains, the defect at t = s = 8 (the patch of a NEO-REX layer must not wrap), the HMC of the
#             16^4 O-REX runs without their fused kernels (tau 1, N16 (10) Omelyan steps, 4 gauge substeps),
#             mixed precision. GPU 0 the joint loss, GPU 1 the quenched loss at loss_beta = beta (5.6). Start:
#             the 16 chains of START16C (the continued HMC, trajectory 503) and chains 0-3 once more (20
#             configurations; the --start-repeat rule of main_orex_fermions.py). THERM16 (0) trajectories and
#             WARMUP16 (0) REX steps first: a 16^4 trajectory costs minutes on this path. Checkpoint every
#             epoch, killed TRAIN_S seconds after the start (default: the job's time left - 90 s; resumable).
#             NEO16 (empty) = NRUNS of job/debug_orex_fermions.sh MODE=neorex16, run meanwhile on GPUs 2 and 3
#             (e.g. NEO16="o16= i16=<OUT16>/joint/cnf_initial.pt", with OUT16 given at submission).
#             Outputs in OUT16 (default output/pg_fermions/train16_<job>): joint/, quenched_b/, start20/, *.log.
#   train16k  train16 with the fast sampler of the O-REX runs (main_pg_fermions.py --kernel cuda --md-kernels
#             all --force-guess zero --force-tol FTOL16 (1e-5), mixed precision; the loss unchanged): B16 (4)
#             chains per rung, --pg-chunk-size CHUNK16 (20, memory only), THERM16 (10) trajectories and
#             WARMUP16 (5) REX steps first. RUNS16 (default "0:q:1234 1:j:1234 2:q:1235 3:j:1235") lists
#             GPU:loss:seed, loss q = quenched at loss_beta = beta, j = joint; run directory <loss>_s<seed>.
#             Start: 10 x B16 configurations of START16C (entry b = configuration b mod 16), made once in
#             OUT16/start. Resubmitting with the same OUT16 continues every run (--resume).
# Extra flags after the script name go to main_pg_fermions.py (e.g. --quenched-loss --loss-beta 5.79).
# Exit code: train, evaluate, plaquette and smoke stop at the first failed command (set -e); pilot, train16
# and train16k wait for every run and exit with the first failure (a training stopped at TRAIN_S, exit 124,
# is the normal end; an evaluation stopped there is a failure).
# Outputs in output/pg_fermions/<name>/ (metrics.jsonl, config.json, run_info.json, cnf_initial.pt,
# cnf_checkpoint.pt and its rank shards; evaluation: evaluation.json, pinn.csv, flowed_swaps*.csv,
# phi_noise*.csv, phi_floor.csv).
# Usage: sbatch --chdir=<worktree> -J ferm-<tag>-<what> job/debug_pg_fermions.sh [flags]
#        MODE=smoke sbatch ...;  EVAL=1 EPOCHS=200 sbatch ... --quenched-loss --loss-beta 5.79

set -euo pipefail

if [[ -z "${PG_JOB_ENV_DONE:-}" ]]; then
  module load profile/deeplrn
  module load cineca-ai/
  # The environment lives only in the production checkout: activate it by absolute path, but import
  # the package of the test worktree (PYTHONPATH first).
  source /leonardo_work/INF26_sft/ecellini/neoqcd/.sunenv/bin/activate
fi
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
mkdir -p reports
echo "=== worktree $PWD commit $(git rev-parse HEAD) $(date -Is)"
export OMP_NUM_THREADS=1
export NCCL_SHM_DISABLE=1

MODE="${MODE:-train}"
NPROC="${NPROC:-4}"
MASTER_ADDR=$(scontrol show hostnames "$SLURM_NODELIST" | head -n 1)
PORT=$((29500 + SLURM_JOB_ID % 1000))
SEED="${SEED:-1234}"
START="${START:-/leonardo_work/INF26_sft/ecellini/neoqcd_test/output/hmc_fermions/wilson_8x8_b5.6_k0.153_fast/checkpoint}"
THERM="${THERM:-20}"
WARMUP="${WARMUP:-10}"
EPOCHS="${EPOCHS:-100}"
EVAL_MEASUREMENTS="${EVAL_MEASUREMENTS:-8}"
EVAL_FLOW_STEPS="${EVAL_FLOW_STEPS:-4}"
EVAL_PHI_DRAWS="${EVAL_PHI_DRAWS:-8}"
EVAL_FLOOR="${EVAL_FLOOR:-4}"

set_physics() {  # PHYSICS from THERM and WARMUP
  PHYSICS=(--D 4 --T 8 --L 8 --N 3 --beta 5.6 --fermions wilson --kappa 0.153 --time-sign -1
           --defect-shape cube --defect-size 2 --time-slice 4 --space-slice 3
           --parameter-min 0.0 --parameter-max 1.0 --replicas "$NPROC" --batch-size 4 --swap-parity alternating
           --tau 1.0 --n-steps 8 --n-gauge-substeps 4 --integrator omelyan --fast --seed "$SEED"
           --start-config "$START" --therm "$THERM" --warmup "$WARMUP")
  if [[ -n "${LADDER:-}" ]]; then
    PHYSICS+=(--parameter-ladder "$LADDER")
  fi
}
set_physics
FIELD=(--architecture defect-hyper-smearing --hyper-smearing-mode class --hidden-dim 16 --depth 2
       --lr 1e-3 --grad-clip-norm 1.0 --save-every 5)

pg() {  # torchrun, one rank per GPU
  srun --ntasks=1 python -m torch.distributed.run --nnodes=1 --node_rank=0 --nproc_per_node="$NPROC" \
    --rdzv_id="$SLURM_JOB_ID-$PORT" --rdzv_backend=c10d --rdzv_endpoint="$MASTER_ADDR:$PORT" \
    main/main_pg_fermions.py --device cuda "$@"
  PORT=$((PORT + 1))
}

train() {  # OUT, then flags
  local out="$1"; shift
  mkdir -p "$out"
  echo "=== train ${out} $(date -Is) epochs ${EPOCHS}"
  pg "${PHYSICS[@]}" "${FIELD[@]}" --epochs "$EPOCHS" --resume --output-dir "$out" "$@"
}

evaluate() {  # OUT FIELDS, then flags
  local out="$1" fields="$2"; shift 2
  echo "=== evaluate ${out} $(date -Is) fields ${fields}"
  pg "${PHYSICS[@]}" --phase evaluate --fields "$fields" --measurements "$EVAL_MEASUREMENTS" \
    --flow-steps "$EVAL_FLOW_STEPS" --phi-noise-draws "$EVAL_PHI_DRAWS" --phi-floor-trajectories "$EVAL_FLOOR" \
    --overwrite --output-dir "$out" "$@"
}

plaquette() {  # quenched plaquette at BETAS (8^4, 16 chains from a cold start)
  for beta in ${BETAS:-5.75 5.80 5.85}; do
    local out="output/pg_fermions/quenched_plaquette/b${beta}"
    echo "=== plaquette beta ${beta} $(date -Is)"
    python main/main_hmc.py --device cuda --fermions none --D 4 --T 8 --L 8 --N 3 --beta "$beta" --batch 16 \
      --tau 1.0 --n-steps "${PLAQ_STEPS:-40}" --start cold --therm "${PLAQ_THERM:-100}" --n-traj "${PLAQ_TRAJ:-200}" \
      --meas-every 50 --seed "$SEED" --overwrite --out "$out" | tail -n 3
    python - "$out/observables.csv" <<'EOF'
import csv, math, sys
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r.get("therm", "0") in ("0", "0.0", "False")]
key = "plaquette" if "plaquette" in rows[0] else [k for k in rows[0] if "plaq" in k][0]
x = [float(r[key]) for r in rows]
n, m = len(x), sum(x) / len(x)
bins = [sum(x[i:i + 20]) / len(x[i:i + 20]) for i in range(0, n, 20)]
err = math.sqrt(sum((b - m) ** 2 for b in bins) / (len(bins) * (len(bins) - 1))) if len(bins) > 1 else float("nan")
print(f"quenched plaquette {sys.argv[1]}: {m:.5f} +- {err:.5f} ({n} rows, bins of 20)")
EOF
  done
}

# ---- 16^4 (train16, train16k) ----
R16=/leonardo_work/INF26_sft/ecellini/ferm_runs
START16C="${START16C:-$R16/scal_e/output/orex_fermions/plaq16_66489415/hmc_cont/checkpoint}"
LADDER16="${LADDER16:-$R16/rex/output/rex_fermions/pilot_ladder/ladder2.json}"

start16() {  # N DIR: DIR/checkpoint with N configurations, entry b = configuration b mod n of START16C
  python - "$START16C" "$2" "$1" <<'EOF'
import sys
from pathlib import Path
from neoqcd.fermions.io import load_state, save_state
from neoqcd.fermions.lattice import Geometry
U, meta, _ = load_state(sys.argv[1])
g, n = meta["geometry"], U.shape[0]
idx = [b % n for b in range(int(sys.argv[3]))]  # entry b <- configuration b mod n (main_orex_fermions.py --start-repeat)
Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
save_state(Path(sys.argv[2], "checkpoint"), U[idx].clone(), geometry=Geometry(g["D"], g["T"], g["L"], g["N"]),
           beta=meta["beta"], fermions=meta["fermions"], trajectory=meta["trajectory"], time_sign=meta["time_sign"],
           kappa=meta["kappa"], extra={"source": sys.argv[1], "chains": idx})
print(f"=== start{len(idx)}: chains {idx} of {sys.argv[1]} (trajectory {meta['trajectory']})", flush=True)
EOF
}

seconds_left() {  # the job's time left in seconds (1800 when squeue does not say)
  local left
  left=$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null || true)
  if [[ "$left" =~ ^(([0-9]+)-)?(([0-9]+):)?([0-9]+):([0-9]+)$ ]]; then  # [D-][HH:]MM:SS
    left=$(( 10#${BASH_REMATCH[2]:-0} * 86400 + 10#${BASH_REMATCH[4]:-0} * 3600 + 10#${BASH_REMATCH[5]} * 60
             + 10#${BASH_REMATCH[6]} ))
  else left=1800; fi
  echo "$left"
}

JOB_RC=0  # the job's exit code (pilot, train16, train16k): the first failure of a background run

collect() {  # PID [ALLOWED]: wait for PID; its exit code goes to JOB_RC unless 0 or ALLOWED
  local st=0
  wait "$1" || st=$?
  if (( st != 0 && st != ${2:-0} && JOB_RC == 0 )); then JOB_RC=$st; fi
}

train_one() {  # GPU NAME flags...: one single-process 16^4 training on one GPU, killed after TRAIN_S
  # (exit 124 then: the normal end, the run resumes from its last checkpoint)
  local gpu="$1" name="$2" st=0; shift 2
  echo "=== $(date -Is) GPU ${gpu} ${name} (${TRAIN_S} s): $*"
  CUDA_VISIBLE_DEVICES="$gpu" timeout --signal=TERM "$TRAIN_S" \
    python main/main_pg_fermions.py --device cuda "${PHYS16[@]}" "${FIELD[@]}" --save-every 1 --epochs 100000 \
    --resume --quiet --output-dir "$OUT16/$name" "$@" > "$OUT16/${name}.log" 2>&1 || st=$?
  (( st == 0 )) || echo "=== GPU ${gpu} ${name}: exit ${st} (124: stopped at ${TRAIN_S} s)"
  return "$st"
}

summary16() {  # runs...: epochs and last metrics line of each
  local run
  for run in "$@"; do
    if [[ -f "$OUT16/$run/metrics.jsonl" ]]; then
      echo "--- ${run}: $(wc -l < "$OUT16/$run/metrics.jsonl") epochs; last line:"
      tail -n 1 "$OUT16/$run/metrics.jsonl" | cut -c1-1500
    else
      echo "--- ${run}: no metrics; log tail:"; tail -n 20 "$OUT16/${run}.log" || true
    fi
  done
}

OUT="${OUT:-output/pg_fermions/pgf_r${NPROC}_c4_cube2_b5.6_k0.153_8x8p3_dhs_class_fast}"
case "$MODE" in
  train)
    train "$OUT" "$@"
    if [[ -n "${EVAL:-}" ]]; then
      fields="init=${OUT}/cnf_initial.pt,trained=${OUT}/cnf_checkpoint.pt"
      # EXTRA_FIELDS=name=path,...: only those whose checkpoint exists when the evaluation starts (e.g. the
      # field of a concurrent job)
      IFS=',' read -ra extra_fields <<< "${EXTRA_FIELDS:-}"
      for item in ${extra_fields[@]+"${extra_fields[@]}"}; do
        if [[ -f "${item#*=}" ]]; then fields="${fields},${item}"; else echo "=== skipped ${item}: not there"; fi
      done
      evaluate "${OUT}/evaluation" "$fields"
    fi
    ;;
  evaluate)
    evaluate "$OUT" "${FIELDS:?FIELDS=name=path,... needed}" "$@"
    ;;
  plaquette)
    plaquette
    ;;
  pilot)
    #    ,_,
    #   (O,O)   the night pilot
    #   (   )
    #   -"-"-
    RUNGS="${RUNGS:-8}" QBETA="${QBETA:-5.79}" TRAIN_S="${TRAIN_S:-900}" EVAL_S="${EVAL_S:-560}"
    P="${PILOT:-output/pg_fermions/pilot${RUNGS}}"
    mkdir -p "$P"
    NPROC="$RUNGS" set_physics
    SINGLE=("${PHYSICS[@]}")
    for i in "${!SINGLE[@]}"; do  # 2 chains per rung: RUNGS x 2 <= the 16 START configurations
      if [[ "${SINGLE[$i]}" == "--batch-size" ]]; then SINGLE[$((i + 1))]=2; fi
    done
    single() {  # GPU NAME SECONDS flags...: one process on one GPU, killed after SECONDS (exit 124)
      local gpu="$1" name="$2" seconds="$3" st=0; shift 3
      echo "=== $(date -Is) GPU ${gpu} ${name} (${seconds} s): $*"
      CUDA_VISIBLE_DEVICES="$gpu" timeout --signal=TERM "$seconds" \
        python main/main_pg_fermions.py --device cuda "${SINGLE[@]}" "$@" > "$P/${name}.log" 2>&1 || st=$?
      (( st == 0 )) || echo "=== GPU ${gpu} ${name}: exit ${st} (124: stopped at ${seconds} s)"
      return "$st"
    }
    train_args=("${FIELD[@]}" --epochs "${PILOT_EPOCHS:-100000}" --resume --quiet)
    init="init=$P/joint/cnf_initial.pt"
    eval_args=(--phase evaluate --measurements "$EVAL_MEASUREMENTS" --flow-steps "$EVAL_FLOW_STEPS"
               --phi-noise-draws "$EVAL_PHI_DRAWS" --overwrite)
    single 0 joint "$TRAIN_S" "${train_args[@]}" --output-dir "$P/joint" & p0=$!
    single 1 quenched_q "$TRAIN_S" "${train_args[@]}" --output-dir "$P/quenched_q" --quenched-loss --loss-beta "$QBETA" & p1=$!
    single 2 quenched_b "$TRAIN_S" "${train_args[@]}" --output-dir "$P/quenched_b" --quenched-loss & p2=$!
    case "${GPU3:-plaquette}" in  # GPU 3 meanwhile: the quenched plaquette scan, or the (field-independent) floor
      plaquette)
        (CUDA_VISIBLE_DEVICES=3 PLAQ_THERM="${PLAQ_THERM:-60}" PLAQ_TRAJ="${PLAQ_TRAJ:-100}" plaquette > "$P/plaquette.log" 2>&1) & p3=$! ;;
      floor)  # the untrained field is written by the joint run at its start: wait for it (bounded by TRAIN_S)
        ( waited=0
          while [[ ! -f "$P/joint/cnf_initial.pt" ]] && (( waited < TRAIN_S - 60 )); do sleep 5; waited=$(( waited + 5 )); done
          if [[ ! -f "$P/joint/cnf_initial.pt" ]]; then
            echo "=== GPU 3 floor: no $P/joint/cnf_initial.pt after ${waited} s, not run"; exit 1
          fi
          single 3 "eval_floor_${SLURM_JOB_ID}" "$(( TRAIN_S - waited ))" --phase evaluate --fields "$init" \
            --measurements "${FLOOR_MEASUREMENTS:-$EVAL_MEASUREMENTS}" \
            --flow-steps 0 --phi-noise-draws 0 --phi-floor-trajectories "$EVAL_FLOOR" --overwrite \
            --output-dir "$P/eval_floor_${SLURM_JOB_ID}" ) & p3=$! ;;
      *) p3= ;;
    esac
    # the trainings end at TRAIN_S (exit 124, resumable); an evaluation cut there did not finish
    collect "$p0" 124; collect "$p1" 124; collect "$p2" 124; [[ -z "$p3" ]] || collect "$p3"
    for run in joint quenched_q quenched_b; do
      if [[ -f "$P/$run/metrics.jsonl" ]]; then
        echo "--- ${run}: $(wc -l < "$P/$run/metrics.jsonl") epochs; last line:"; tail -n 1 "$P/$run/metrics.jsonl" | cut -c1-1500
      else
        echo "--- ${run}: no metrics; log tail:"; tail -n 20 "$P/${run}.log" || true
      fi
    done
    grep -h "quenched plaquette\|^done" "$P/plaquette.log" || true
    single 0 "eval_joint_${SLURM_JOB_ID}" "$EVAL_S" "${eval_args[@]}" --fields "$init,joint=$P/joint/cnf_checkpoint.pt" \
      ${EVAL_GRADIENT:+--phi-noise-gradient} --output-dir "$P/eval_joint_${SLURM_JOB_ID}" & e0=$!
    single 1 "eval_quenched_q_${SLURM_JOB_ID}" "$EVAL_S" "${eval_args[@]}" \
      --fields "$init,quenched_q=$P/quenched_q/cnf_checkpoint.pt" --output-dir "$P/eval_quenched_q_${SLURM_JOB_ID}" & e1=$!
    single 2 "eval_quenched_b_${SLURM_JOB_ID}" "$EVAL_S" "${eval_args[@]}" \
      --fields "$init,quenched_b=$P/quenched_b/cnf_checkpoint.pt" --output-dir "$P/eval_quenched_b_${SLURM_JOB_ID}" & e2=$!
    collect "$e0"; collect "$e1"; collect "$e2"
    for run in joint quenched_q quenched_b floor; do
      d="$P/eval_${run}_${SLURM_JOB_ID}"
      [[ -d "$d" ]] || continue
      for f in pinn.csv flowed_swaps_summary.csv phi_noise.csv phi_noise_gradient.csv phi_floor.csv; do
        [[ -f "$d/$f" ]] && { echo "--- $d/$f"; cat "$d/$f"; }
      done
      [[ -f "$d/evaluation.json" ]] || { echo "--- $d: no evaluation.json; log tail:"; tail -n 5 "$P/eval_${run}_${SLURM_JOB_ID}.log" || true; }
    done
    ;;
  train16)
    OUT16="${OUT16:-output/pg_fermions/train16_${SLURM_JOB_ID}}"
    mkdir -p "$OUT16"
    start16 20 "$OUT16/start20"
    TRAIN_S="${TRAIN_S:-$(( $(seconds_left) - 90 ))}"
    PHYS16=(--D 4 --T 16 --L 16 --N 3 --beta 5.6 --fermions wilson --kappa 0.153 --time-sign -1
            --defect-shape cube --defect-size 2 --time-slice 8 --space-slice 8
            --parameter-ladder "$LADDER16" --replicas 10 --batch-size 2 --swap-parity alternating
            --tau 1.0 --n-steps "${N16:-10}" --n-gauge-substeps 4 --integrator omelyan --fast --precision mixed
            --seed "$SEED" --start-config "$OUT16/start20/checkpoint" --therm "${THERM16:-0}" --warmup "${WARMUP16:-0}")
    #   [s0]->[s1]->[s1]->[s2]   both chains of a rung walk the ladder
    train_one 0 joint & p0=$!
    train_one 1 quenched_b --quenched-loss --loss-beta 5.6 & p1=$!
    if [[ -n "${NEO16:-}" ]]; then
      (GPUS="2 3" MODE=neorex16 NRUNS="$NEO16" bash job/debug_orex_fermions.sh > "$OUT16/neorex16.log" 2>&1) & p2=$!
    else
      p2=
    fi
    collect "$p0" 124; collect "$p1" 124; [[ -z "$p2" ]] || collect "$p2"
    summary16 joint quenched_b
    [[ -z "${NEO16:-}" ]] || tail -n 40 "$OUT16/neorex16.log"
    ;;
  train16k)
    OUT16="${OUT16:-output/pg_fermions/train16k_${SLURM_JOB_ID}}"
    B16="${B16:-4}"
    mkdir -p "$OUT16"
    [[ -f "$OUT16/start/checkpoint.pt" ]] || start16 $(( 10 * B16 )) "$OUT16/start"
    TRAIN_S="${TRAIN_S:-$(( $(seconds_left) - 90 ))}"
    PHYS16=(--D 4 --T 16 --L 16 --N 3 --beta 5.6 --fermions wilson --kappa 0.153 --time-sign -1
            --defect-shape cube --defect-size 2 --time-slice 8 --space-slice 8
            --parameter-ladder "$LADDER16" --replicas 10 --batch-size "$B16" --swap-parity alternating
            --tau 1.0 --n-steps "${N16:-10}" --n-gauge-substeps 4 --integrator omelyan --fast --precision mixed
            --kernel cuda --md-kernels all --force-guess zero --force-tol "${FTOL16:-1e-5}"
            --pg-chunk-size "${CHUNK16:-20}" --start-config "$OUT16/start/checkpoint"
            --therm "${THERM16:-10}" --warmup "${WARMUP16:-5}")
    pids=() names=()
    for spec in ${RUNS16:-0:q:1234 1:j:1234 2:q:1235 3:j:1235}; do  # GPU:loss:seed
      IFS=: read -r gpu loss seed <<< "$spec"
      name="${loss}_s${seed}"
      if [[ "$loss" == q ]]; then extra=(--quenched-loss --loss-beta 5.6); else extra=(); fi
      train_one "$gpu" "$name" --seed "$seed" "${extra[@]}" & pids+=($!)
      names+=("$name")
    done
    for p in "${pids[@]}"; do collect "$p" 124; done
    summary16 "${names[@]}"
    ;;
  smoke)
    S=output/pg_fermions/smoke_${SLURM_JOB_ID}
    THERM=2 WARMUP=1
    set_physics
    EPOCHS=4 train "$S/joint" --pg-rung-weight lambda
    EPOCHS=3 train "$S/quenched" --quenched-loss --loss-beta 5.79
    EVAL_MEASUREMENTS=2 EVAL_FLOW_STEPS=2 EVAL_PHI_DRAWS=3 EVAL_FLOOR=2 \
      evaluate "$S/evaluation" "init=$S/joint/cnf_initial.pt,joint=$S/joint/cnf_checkpoint.pt,quenched=$S/quenched/cnf_checkpoint.pt" \
      --phi-noise-gradient
    for f in pinn.csv flowed_swaps_summary.csv phi_noise.csv phi_noise_gradient.csv phi_floor.csv; do
      echo "--- $S/evaluation/$f"; cat "$S/evaluation/$f"
    done
    PLAQ_THERM=30 PLAQ_TRAJ=40 BETAS="5.80" plaquette
    ;;
  *)
    echo "unknown MODE=$MODE" >&2; exit 2 ;;
esac
echo "=== done $(date -Is), exit ${JOB_RC}"
exit "$JOB_RC"
