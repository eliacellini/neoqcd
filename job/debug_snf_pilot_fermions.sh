#!/bin/bash
#SBATCH --account=INF26_sft
#SBATCH --job-name=neoqcd-snf-pilot-fermions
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

# Runs in a test worktree; never in the production checkout. Override the directory with
# sbatch --chdir=<worktree>; reports/ must exist there before sbatch.

# SNF-against-NE-MCMC pilot with N_f = 2 Wilson fermions (fermions_plan.md phase 4 step 3,
# main/main_snf_fermions.py), 4^4 SU(3), fp64, --fast, one LANE per GPU (up to 4 in parallel).
# A lane is "proto,n,layers,lr[,scan]":
#   proto  beta  : beta BETA0 -> BETA1 (default 5.5 -> 5.6) at kappa 0.153 (the jumps carry no
#                  pseudofermion noise: only the layers do, at fixed phi). With the measured 4^4
#                  plaquette fluctuations (0.009 per configuration, tau_int 2.3 trajectories) the
#                  NE-MCMC work variance is ~1.2 for 5.5 -> 5.6 in 4 steps (ESS ~0.3), ~5 for 5.4 -> 5.6;
#          kappa : kappa KAPPA0 -> KAPPA1 (default 0.145 -> 0.153) at beta 5.6 (the hard case: the jump
#                  work is dominated by the pseudofermion noise, which a gauge layer cannot remove;
#                  ~0.26 of noise variance per step of 2e-3, from doc/pseudofermion_flow.md 4.1);
#          proto@lambda_0-lambda_n (e.g. beta@5.4-5.6) sets the endpoints of one lane;
#   n      protocol steps (one layer and one HMC trajectory per step);
#   layers stout (signed stout, --rho-init 0) or residual (static, two frozen-link convolutions,
#          mask mod 2, --residual-coeff-init 0): both start exactly at the identity;
#   lr     Adam learning rate (linear warm-up over WARMUP steps);
#   scan   (optional) also NE-MCMC at the step numbers SCAN (EVAL_SCAN samples each) and at REF_N
#          steps (EVAL_REF samples), the long-protocol reference of dF.
# Every lane, in OUT/<proto><lambda_0>-<lambda_n>_n<n>_<layers>_lr<lr>/ (seeds 100+g, 200+g, 300+g for GPU g):
#   therm/      NTHERM HMC trajectories from cold at lambda_0 (the prior of the protocol), batch B;
#   nemcmc_n<n>/ NE-MCMC, EVAL samples from therm/pool, eval seed;
#   [scan]      nemcmc_n<m>/ for m in SCAN and REF_N, same pool and eval seed;
#   train/      SNF training from therm/pool, TRAIN Adam steps on mean(W), batch B, stopped at the
#               training deadline (the job's end minus EVAL_RESERVE) and resumed by the next job
#               (TRAIN is in the resume key: keep it fixed across jobs);
#   snf_t<K>/   the flow of train/flow.pt (train step K) evaluated with --load-flow on EVAL samples
#               from therm/pool with the SAME eval seed as nemcmc_n<n>: the two runs start every
#               batch from the same configurations and consume the same random numbers in the HMC
#               blocks (the layers draw none), so they are paired.
# A finished run (run_meta.json "finished") is skipped, an unfinished one resumed. Each run's log
# is <run>.log next to its directory; the job log has a summary table at the end.
# HMC blocks and pool: tau 1, 6 Omelyan steps, 4 gauge substeps, one trajectory per block,
# NB_EVAL (eval) / 1 (training) pool trajectories between batches.
# Usage: sbatch --chdir=$PWD -J ferm-snf-pilot job/debug_snf_pilot_fermions.sh
#        LANES="beta,4,stout,1e-4,scan kappa,4,stout,1e-4,scan" sbatch ... (one lane per GPU)

set -uo pipefail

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
echo "=== worktree $PWD commit $(git rev-parse HEAD) job ${SLURM_JOB_ID:-manual} $(date -Is)"
nvidia-smi -L 2>/dev/null || true

LANES="${LANES:-beta,4,stout,1e-4,scan beta,4,stout,3e-4 kappa,4,stout,1e-4,scan beta,4,residual,3e-4}"
OUT="${OUT:-output/snf_pilot}"
B="${B:-64}"; EVAL="${EVAL:-512}"; EVAL_SCAN="${EVAL_SCAN:-128}"; EVAL_REF="${EVAL_REF:-256}"; NTHERM="${NTHERM:-120}"
TRAIN="${TRAIN:-400}"; WARMUP="${WARMUP:-10}"; NB_EVAL="${NB_EVAL:-2}"
SCAN="${SCAN:-2 8}"; REF_N="${REF_N:-32}"
BETA0="${BETA0:-5.5}"; BETA1="${BETA1:-5.6}"; KAPPA0="${KAPPA0:-0.145}"; KAPPA1="${KAPPA1:-0.153}"
MARGIN="${MARGIN:-60}"; EVAL_RESERVE="${EVAL_RESERVE:-150}"

to_seconds() {  # [D-]HH:MM:SS | MM:SS | SS -> seconds
  local s="$1" d=0 t=0 x
  if [[ "$s" == *-* ]]; then d="${s%%-*}"; s="${s#*-}"; fi
  IFS=: read -r -a parts <<< "$s"
  for x in "${parts[@]}"; do t=$(( t * 60 + 10#$x )); done
  echo $(( d * 86400 + t ))
}
left=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %L 2>/dev/null)
if [[ "$left" =~ ^[0-9:-]+$ ]]; then left=$(to_seconds "$left"); else left="${LIMIT:-1800}"; fi
END=$(( $(date +%s) + left - MARGIN ))
TRAIN_END=$(( END - EVAL_RESERVE ))
echo "=== time left ${left} s: training stops at $(date -d "@$TRAIN_END" -Is), everything at $(date -d "@$END" -Is)"

finished() {  # run_meta.json of $1 says finished
  [[ -f "$1/run_meta.json" ]] && python -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('finished') else 1)" "$1/run_meta.json"
}

run() {  # run <out> <deadline> <driver args...>: skip if finished, resume if a checkpoint exists
  local out="$1" deadline="$2"; shift 2
  if finished "$out"; then echo "--- $(date +%T) $out: finished, skipped"; return 0; fi
  local resume=()
  [[ -f "$out/pool.json" ]] && resume=(--resume)
  local budget=$(( deadline - $(date +%s) ))
  if (( budget < 30 )); then echo "--- $(date +%T) $out: no time left, not run"; return 124; fi
  mkdir -p "$out"
  echo "--- $(date +%T) $out ${resume[*]:-} (budget ${budget} s)"
  timeout -s TERM -k 30 "$budget" python main/main_snf_fermions.py --device cuda --out "$out" "${resume[@]}" "$@" \
    >> "$out.log" 2>&1
  local rc=$?
  echo "--- $(date +%T) $out: exit $rc$([[ $rc == 124 ]] && echo ' (deadline)')"
  grep -E "^(done|thermalised|solver)" "$out.log" | tail -3
  return $rc
}

lane() {  # lane <spec> <gpu index>
  local spec="$1" g="$2"
  IFS=, read -r proto n layers lr scan <<< "$spec"
  local physics range lam0 lam1
  case "$proto" in  # proto@lambda_0-lambda_n overrides the endpoints of this lane
    *@*-*) range="${proto#*@}"; proto="${proto%%@*}"; lam0="${range%%-*}"; lam1="${range#*-}" ;;
    beta)  lam0="$BETA0"; lam1="$BETA1" ;;
    kappa) lam0="$KAPPA0"; lam1="$KAPPA1" ;;
    *)     lam0=""; lam1="" ;;  # refused below
  esac
  range="$lam0-$lam1"
  case "$proto" in
    beta)  physics=(--protocol beta --beta "$lam0" --kappa 0.153 --initial "$lam0" --final "$lam1") ;;
    kappa) physics=(--protocol kappa --beta 5.6 --kappa "$lam0" --initial "$lam0" --final "$lam1") ;;
    *) echo "unknown protocol $proto"; return 2 ;;
  esac
  local layer_args
  case "$layers" in
    stout)    layer_args=(--layers smearing_signed --rho-init 0) ;;
    residual) layer_args=(--layers residual --residual-n-pt 2 --residual-mask-mod 2 --residual-coeff-init 0) ;;
    *) echo "unknown layers $layers"; return 2 ;;
  esac
  local dir="$OUT/${proto}${range}_n${n}_${layers}_lr${lr}"
  local common=(--D 4 --T 4 --L 4 --N 3 "${physics[@]}" --tau 1.0 --n-steps 6 --n-gauge-substeps 4
                --integrator omelyan --n-traj 1 --batch "$B" --fast --checkpoint-every 5)
  local pool="$dir/therm/pool" eseed=$((300 + g))
  mkdir -p "$dir"
  echo "=== lane $spec on GPU $g -> $dir"
  run "$dir/therm" "$END" "${common[@]}" --n-step "$n" --mode nemcmc --therm "$NTHERM" --eval-samples 0 \
    --seed $((100 + g)) || return 1
  run "$dir/nemcmc_n$n" "$END" "${common[@]}" --n-step "$n" --mode nemcmc --start-config "$pool" \
    --eval-samples "$EVAL" --n-between "$NB_EVAL" --seed "$eseed"
  if [[ "${scan:-}" == scan ]]; then
    local m
    for m in $SCAN; do
      run "$dir/nemcmc_n$m" "$END" "${common[@]}" --n-step "$m" --mode nemcmc --start-config "$pool" \
        --eval-samples "$EVAL_SCAN" --n-between "$NB_EVAL" --seed "$eseed"
    done
    run "$dir/nemcmc_n$REF_N" "$END" "${common[@]}" --n-step "$REF_N" --mode nemcmc --start-config "$pool" \
      --eval-samples "$EVAL_REF" --n-between "$NB_EVAL" --seed "$eseed"
  fi
  #   [s0]->[s1]->[s1]->[s2]   the same chain of random numbers for both samplers of a lane
  run "$dir/train" "$TRAIN_END" "${common[@]}" --n-step "$n" --mode snf "${layer_args[@]}" --start-config "$pool" \
    --train-steps "$TRAIN" --lr "$lr" --lr-warmup "$WARMUP" --eval-samples 0 --n-between 1 --seed $((200 + g))
  [[ -f "$dir/train/flow.pt" ]] || { echo "no flow in $dir/train"; return 1; }
  local K
  K=$(python -c "import sys, torch; print(int(torch.load(sys.argv[1], map_location='cpu')['train_step']))" "$dir/train/flow.pt")
  run "$dir/snf_t$K" "$END" "${common[@]}" --n-step "$n" --mode snf "${layer_args[@]}" --start-config "$pool" \
    --load-flow "$dir/train/flow.pt" --train-steps 0 --lr "$lr" --eval-samples "$EVAL" --n-between "$NB_EVAL" \
    --seed "$eseed"
}

mkdir -p "$OUT"
g=0
for spec in $LANES; do
  CUDA_VISIBLE_DEVICES=$g lane "$spec" "$g" > "$OUT/lane_${g}_${SLURM_JOB_ID:-manual}.log" 2>&1 &
  g=$((g + 1))
done
wait
for f in "$OUT"/lane_*_"${SLURM_JOB_ID:-manual}".log; do echo; echo "##### $f"; cat "$f"; done

echo; echo "=== summary $(date -Is) (dF = -log<exp(-W)> with jackknife error; per sample: solves of the flow, seconds of the flow)"
python - "$OUT" <<'EOF'
import json, sys
from pathlib import Path
print(f"{'run':58s} {'N':>5s} {'dF':>16s} {'ESS':>6s} {'<W>':>9s} {'solves':>7s} {'s/smp':>7s} {'unconv':>6s}")
for meta in sorted(Path(sys.argv[1]).glob("*/*/run_meta.json")):
    m = json.load(open(meta)); s = m.get("summary", {})
    name = str(meta.parent.relative_to(sys.argv[1]))
    if "dF" in s:
        print(f"{name:58s} {s['n_samples']:5d} {s['dF']:9.4f}({s['dF_error']:.4f}) {s['ess']:6.3f} {s['work_mean']:9.4f} "
              f"{s['solves_per_sample']:7.1f} {s['seconds_per_sample']:7.4f} {s['convergence']['unconverged_solves']:6d}")
        w = s.get("work_split")
        if w and w.get("layer_fermion_work_var", 0) > 0:
            print(f"{'':58s} split: jump {w['jump_work_mean']:.4f} (var {w['jump_work_var']:.4f}), layer gauge "
                  f"{w['layer_gauge_work_mean']:.4f} (var {w['layer_gauge_work_var']:.4f}), layer fermion "
                  f"{w['layer_fermion_work_mean']:.4f} (var {w['layer_fermion_work_var']:.4f})")
    elif "training" in s:
        t = s["training"]
        print(f"{name:58s} train steps {t['steps']} loss {t['loss_first']:.3f} -> last10 {t['loss_last10_mean']:.3f}, "
              f"ESS {t['ess_first']:.3f} -> last10 {t['ess_last10_mean']:.3f}, {t['seconds_per_step']:.2f} s/step, "
              f"max inj. ratio {t.get('injectivity_ratio_max')}")
EOF
echo; echo "=== trained layer parameters (train/flow.pt): stout rho per layer and mask slot; residual max/rms |p|"
python - "$OUT" <<'EOF'
import sys
from pathlib import Path
import torch
for f in sorted(Path(sys.argv[1]).glob("*/train/flow.pt")):
    p = torch.load(f, map_location="cpu")
    print(f"{f.parent.parent.name} (train step {p['train_step']}):")
    for k, v in p["state_dict"].items():
        v = v.detach().to(torch.float64).reshape(-1)
        if v.numel() <= 16:
            print(f"  {k:40s} " + " ".join(f"{x:+.5f}" for x in v.tolist()))
        else:
            print(f"  {k:40s} n {v.numel()} max|p| {v.abs().max():.5f} rms {v.square().mean().sqrt():.5f}")
EOF
