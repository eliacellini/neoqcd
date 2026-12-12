#!/bin/bash
#SBATCH --account=INF26_sft
#SBATCH --job-name=neoqcd-orex-fermions
#SBATCH -e reports/errors_%x_%j
#SBATCH -o reports/output_%x_%j
#SBATCH --gpus-per-node=2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --chdir=/leonardo_work/INF26_sft/ecellini/neoqcd_test

# Runs in a test worktree (sbatch --chdir=...); never in the production checkout.
# reports/ must exist in the worktree before sbatch (SLURM opens -o/-e before the script runs).
# Also runs as the command of job/debug_tests_fermions.sh (-- bash job/debug_orex_fermions.sh): it
# then keeps that job's environment and its DEADLINE.

# Pilots of the O-REX driver with fermions (main/main_orex_fermions.py; doc/fermions.md section 5j):
# N_f = 2 Wilson, beta 5.6, kappa 0.153 (antiperiodic quarks), gauge-only cube defect of size 2, HMC
# on the fast path with the fused kernels (tau 1, Omelyan, 4 gauge substeps), periodic translation
# of the bc = 1 replica; block-only protocols with the fused hop (--orex-kernel cuda) in mixed
# precision. The K cycle measures plain REX (K = 1) and O-REX (K > 1) on the same ensemble.
# MODE (environment):
#   smoke    8^4, 3 rungs x 2 chains, 2 + 6 steps, K cycle 1,4: option 1 then option 2 on GPU 0;
#   pilot8   8^4, the top 5 rungs of the optimal L_d = 2 ladder (LADDER8) x CHAINS8 chains, THERM8
#            plain REX steps, then the K cycle KS8 until the deadline: option 1 on GPU 0 (start: the
#            chains of fast/a), option 2 on GPU 1 (fast/b); block BLOCK8 at margin MARGIN8 (6^4 at
#            margin 3: the 2^4 core of 32 links around the defect, doc section 5h);
#   pilot16  16^4, LADDER16 x 8 chains from the 16 thermalised chains (trajectory 301), swaps every
#            step (even_odd), THERM16 plain steps, then KS16: option 1 on GPU 0, option 2 on GPU 1;
#            the 10^4 block at margin 4 (768 active links, all 104 c-dependent links);
#   bench8, bench16  main/bench_orex_fermions.py on one GPU with the settings of pilot8 (start fast/a, seed
#            11) / pilot16 (seed 21): the protocols of one swap round at the start, options
#            BENCH_OPTIONS (1,2), K in BENCH_KS (1,4,8), BENCH_REPS (3) repetitions and one profiled,
#            for each variant of BENCH_VARIANTS ('|'-separated "name=driver options"; default full and
#            sub block lattice); new cells start until BENCH_MINUTES (default: the job's deadline).
#   ladder   full ladders from c = 0 to 1 (doc section 5j, "Full ladder"): the runs of LRUNS, one per GPU
#            (LGPUS, default 4), all at once, each until the deadline. LRUNS = "name:K:option:block:margin[:ladder]
#            ..." (ladder: a comma list or a main/optimal_ladder.py JSON file; default LADDER_FULL, the 8^4
#            optimal ladder of job 65398036 for L_d = LDEFECT). LAT = 8: the pilot8 physics (time slice 4, corner
#            3, 8 Omelyan steps, start START8A); LAT = 16: the pilot16 physics (start START16). LCHAINS (8)
#            ladders per run, LTHERM (40) plain REX steps first, DEO swaps (alternating), periodic
#            translation, seeds LSEED + 1, 2, ... in the order of LRUNS; HMC force solves at LFORCE_TOL (1e-5,
#            doc/fermions_solver_profile.md 9.8) and the exact options of doc 5j "All together" (LOREX).
#            LREDUCE = "c list|Lambda(c) list|n_rep" first writes OUT/ladder_reduced.json, the n_rep rungs
#            evenly spaced in Lambda (neoqcd.ladder.optimal_ladder), for the runs whose ladder field is "reduced".
#   plaq16   the low c = 1 plaquette at 16^4, L_d = 2 (doc 5j "Full ladder"), four runs until the deadline:
#            GPU 0 hmc_cont, main_hmc.py on the 16 chains of START16 with the settings of the thermalisation
#            run (seed SSEED + 6); GPU 1 ii_rex, plain REX on chains 6-15 (seed SSEED + 2); GPU 2 iii_off,
#            O-REX option 1 K = 8 with the driver defaults (full block lattice, double precision, tolerances
#            1e-10), and GPU 3 iv_on, the same with LOREX: both on chains 0-9, seed SSEED + 3. One ladder of
#            LADDER_FULL (L_d = 2), 10^4 block at margin 4, STHERM (20) plain steps, HMC force solves at 1e-5,
#            --region-plaquettes and --save-config.
#   plaq16b  the same check again (seeds SSEED (16220) + 1..4): plain REX on chains 0-9 and O-REX option 1
#            K = 8 (LOREX) on chains 6-15 (the start subsets of plaq16 swapped, from SUB), once with the
#            defect at t = 0 (block across the time boundary) and once at t = 8, x = 8 (no boundary).
#   plaq16c  REX against O-REX at c = 1 (seeds SSEED (16230) + 1..4): the 16 chains of the continued HMC
#            (HSTART) split into start_c (0-7) and start_d (8-15), reused cyclically by SCHAINS (2) ladders
#            per GPU. GPU 0 rex_c, GPU 1 orex_d, GPU 2 rex_d, GPU 3 orex_c (O-REX option 1 K = 8 with LOREX).
#   neorex8  NEO-REX against O-REX at 8^4 (doc 5j "NEO-REX with fermions"): the pilot8 physics (defect at
#            t = 4, corner 3), LADDER8 x CHAINS8 chains from START8A, THERM8 plain REX steps, then the K
#            cycle NKS (4,8), option 1, the 6^4 block at margin NMARGIN (2: its active links hold the 226 links
#            of the L_d = 2 patch layer). One run per entry of NRUNS ("name=flow checkpoint", or "name=" for
#            O-REX), all with the same seed NSEED (8400) and start, one per GPU (round robin over the
#            visible GPUs). Default: O-REX, and the defect-hyper-smearing class fields of the 5d PG pilot
#            (PG, trained on the dynamical chains): joint loss, quenched loss with no shift (quenched_b),
#            and the joint run's initial field (cnf_initial.pt). NFLOW_FLAGS: their network flags.
#   neorex16 NEO-REX against O-REX at 16^4, L_d = 2 (doc 5j "NEO-REX with fermions"): the pilot16 physics with
#            the defect at t = s = 8 (at t = s = 0 the patch of the layer would wrap), LADDER_FULL (the
#            10-rung L_d = 2 ladder), N16CHAINS (2) ladders from START16C (the 16 chains of the continued
#            HMC, trajectory 503; --start-repeat), N16THERM (20) plain REX steps, then the K cycle NKS
#            (4,8,16), option 1, the 12^4 block at margin 5, block HMC tau 1 with 3 steps, HMC force solves at
#            1e-5 and LOREX (as MODE=ladder, the K scan of doc 5j). NRUNS as neorex8 ("name=flow checkpoint",
#            or "name=" for O-REX; "name@seed=..." gives that run its own seed, default NSEED (16400)), one per
#            GPU of GPUS (round robin; default all). A checkpoint that is not there yet is waited for up to NWAIT (900) s: the cnf_initial.pt
#            of a PG run of the same job (job/debug_pg_fermions.sh MODE=train16) appears after its start.
#            N16FLOW_EXTRA (empty): more driver options of the NEO-REX runs (e.g. "$FLOW_OPTS_FAST" below);
#            NFLOW_FLAGS="$NFLOW_FAST" runs the patch map with the pure-gauge kernels and CUDA graphs.
#   benchneo16  main/bench_orex_fermions.py on one GPU with the neorex16 settings (2 ladders from START16C,
#            seed NSEED, no thermalisation) and the layer FLOW16: option 1, K in BENCH_KS16 (4,8,16),
#            BENCH_REPS repetitions and one profiled (the layer keys), variants BENCH_VARIANTS16 (default:
#            --flow-tol 1e-12 (t12, the reference), 1e-10, 1e-8, 1e-6; fk: the map with --fused-kernels, fg:
#            and --cuda-graphs (NFLOW_FAST); gp: --flow-gauge-plaquettes; cg: --flow-cg-kernel; all: fg + gp
#            + cg (FLOW_OPTS_FAST); all8: all at --flow-tol 1e-8): the cost of the layer by part and the
#            |dW| and decisions of every option against t12. BENCH_PICK16: keep only these names.
#   warm16   the warm start of the layer solve (--flow-warm-start) on top of every other layer option:
#            benchneo16 at K = 4 on GPU 0 and at K = 16 on GPU 1, in parallel, variants all / allw (flow_tol
#            1e-12) and all8 / all8w (1e-8), the layer FLOW16 (default: the quenched field of train16k).
#   layer16  the layer's cost options at 16^4 in one 4-GPU job: on GPU 0 benchneo16 at K = 4 with every
#            variant (L16K4MIN = 12 min of new cells), then at K = 16 with L16PICK (t12,all,all8); on GPUs
#            L16GPUS (1 2 3) the neorex16 runs L16RUNS (fields of T16 = output/pg_fermions/train16k at the
#            seeds of the plain-layer pilot, so that each pairs with its run there) with every option
#            (NFLOW_FAST, FLOW_OPTS_FAST).
#   defaults8  the defaults of 12 December on the GPU (main_hmc.py and main_orex_fermions.py module docs,
#            Defaults): main_hmc.py at 8^4 (w8 physics, batch 4, cold, DTRAJ (6) trajectories) once without
#            solver flags (hmc_def), once with the defaults spelled out (hmc_exp) and once with --reference
#            (hmc_ref); the smoke O-REX (options 1 and 2) without flags (orex_o<n>_def) and spelled out
#            (orex_o<n>_exp). Then the resolved options in run_meta.json and the outputs: def and exp equal
#            (bitwise: the same options), ref on the reference path; exit 3 if not.
# Every mode but defaults8 runs main_orex_fermions.py and main_hmc.py with --reference (PHYS, hmc_cont).
# BLOCK_LATTICE (full) is --orex-block-lattice of the pilots; OREX_EXTRA (empty) more O-REX driver
# options for every run (e.g. "--orex-md-kernels all --schur-lambda-sub"); GPU_B (1) is the GPU of
# their second run (0 on a one-GPU job: both runs share it).
# Each run writes OUT/<run>/ (driver outputs) and OUT/<run>.log; a table of the summaries at the end.
# Exit code: the first non-zero exit code of a run, a flow checkpoint not there, or the summary (every run still
# goes on). A mode that needs more GPUs than the job has (CUDA_VISIBLE_DEVICES, else nvidia-smi -L) stops before
# any run with exit 2: ladder min(LGPUS, runs of LRUNS), plaq16/b/c and layer16 4 (sbatch --gpus-per-node=4),
# pilot8/16 GPU_B + 1, neorex8/16 NGPUS / GPUS. LAT other than 8 or 16 is refused (exit 2).
# Usage: sbatch --chdir=<worktree> -J ferm-<tag>-orex job/debug_tests_fermions.sh <units> -- \
#            env MODE=pilot8 bash job/debug_orex_fermions.sh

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
MODE="${MODE:-smoke}"
OUT="${OUT:-output/orex_fermions/${MODE}_${SLURM_JOB_ID:-manual}}"
mkdir -p "$OUT"
echo "=== orex pilot ${MODE}: worktree $PWD commit $(git rev-parse HEAD) $(date -Is), deadline $(date -d "@$DEADLINE" -Is) -> $OUT"

R=/leonardo_work/INF26_sft/ecellini/ferm_runs
START8A="${START8A:-$R/plaq_e/output/plaquette_8x8_fermions/fast/a/checkpoint}"
START8B="${START8B:-$R/plaq_e/output/plaquette_8x8_fermions/fast/b/checkpoint}"
START16="${START16:-$R/orex16_e/output/thermalise16/66380032/hmc/checkpoint}"
LADDER8="${LADDER8:-0.6195381147564702,0.7117479450842094,0.8032176435797718,0.898691024923705,1.0}"
LADDER16="${LADDER16:-0.898691024923705,1.0}"
CHAINS8="${CHAINS8:-8}" THERM8="${THERM8:-30}" KS8="${KS8:-1,2,4,8}" BLOCK8="${BLOCK8:-6}" MARGIN8="${MARGIN8:-3}"
THERM16="${THERM16:-8}" KS16="${KS16:-1,4}"
BLOCK_LATTICE="${BLOCK_LATTICE:-full}" GPU_B="${GPU_B:-1}"
BENCH_VARIANTS="${BENCH_VARIANTS:-full=--orex-block-lattice full|sub=--orex-block-lattice sub}"
BENCH_OPTIONS="${BENCH_OPTIONS:-1,2}" BENCH_KS="${BENCH_KS:-1,4,8}" BENCH_REPS="${BENCH_REPS:-3}"
SUMMARY_S=45

FAST=(--fast --kernel cuda --md-kernels all --force-guess zero --force-tol 1e-7 --precision mixed)
OREX=(--orex-kernel cuda --orex-precision mixed --block-tau 1.0 --block-md-steps 3 --block-gauge-substeps 4
      --orex-block-lattice "$BLOCK_LATTICE")
read -r -a OREX_X <<< "${OREX_EXTRA:-}"
OREX+=("${OREX_X[@]}")
PHYS0=(--D 4 --N 3 --beta 5.6 --fermions wilson --kappa 0.153 --time-sign -1 --defect-shape cube --defect-size 2
       --tau 1.0 --n-gauge-substeps 4 --integrator omelyan --periodic-translation --steps 1000000 --log-every 10)
# --reference: every mode keeps the driver defaults of before 12 December for the options it does not give
# (main_orex_fermions.py module doc, Defaults), so the documented runs keep their meaning; defaults8 uses PHYS0
PHYS=("${PHYS0[@]}" --reference)
P8=("${PHYS[@]}" --T 8 --L 8 --n-steps 8 --time-slice 4 --space-slice 3)
P16=("${PHYS[@]}" --T 16 --L 16 --n-steps 10 --time-slice 0 --space-slice 0)
# neorex16 and benchneo16: the 16^4 NEO-REX settings
LADDER_FULL="${LADDER_FULL:-$R/rex/output/rex_fermions/pilot_ladder/ladder2.json}"
START16C="${START16C:-$R/scal_e/output/orex_fermions/plaq16_66489415/hmc_cont/checkpoint}"
LOREX="${LOREX:---orex-block-lattice sub --orex-md-kernels all --schur-lambda-sub --schur-guess --block-force-tol 1e-6 --schur-tol 1e-6 --block-action-guess --orex-compact-md --orex-gauge-box --wgauge-defect-plaquettes}"
read -r -a lorex <<< "$LOREX"
NFLOW_FLAGS="${NFLOW_FLAGS:---nf-layer-type smearing --use-hyper-smearing --hyper-smearing-mode class --hyper-hidden-dim 16 --hyper-depth 2}"
N16COMMON=("${P16[@]}" --time-slice 8 --space-slice 8 "${FAST[@]}" --force-tol 1e-5 "${OREX[@]}" "${lorex[@]}"
           --ladder "$LADDER_FULL" --start-repeat --swap-parity alternating --option 1 --block-size 12 --margin 5
           --start-config "$START16C")
read -r -a n16flow <<< "${N16FLOW_EXTRA:-}"  # more driver options of the NEO-REX runs of neorex16
# the layer's cost options of benchneo16 and of the fast pilots (all equal to rounding)
NFLOW_FAST="${NFLOW_FAST:-$NFLOW_FLAGS --fused-kernels --cuda-graphs}"
FLOW_OPTS_FAST="--flow-gauge-plaquettes --flow-cg-kernel"

minutes_left() {  # minutes until DEADLINE - SUMMARY_S, divided by $1 (runs still to go one after the other)
  awk -v s="$(( DEADLINE - $(date +%s) - SUMMARY_S ))" -v n="${1:-1}" 'BEGIN{m = s / 60 / n; printf "%.1f", (m > 1 ? m : 1)}'
}

gpu_count() {  # GPUs of this job: CUDA_VISIBLE_DEVICES (set by SLURM), else the lines of nvidia-smi -L
  local -a ids
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then IFS=, read -r -a ids <<< "$CUDA_VISIBLE_DEVICES"; echo "${#ids[@]}"
  else nvidia-smi -L 2>/dev/null | wc -l; fi
}

need_gpus() {  # N: stop before any run when the job has fewer than N GPUs (a run on a missing GPU dies at once)
  local have; have=$(gpu_count)
  if (( have < $1 )); then
    echo "=== MODE=${MODE} needs $1 GPUs, this job has ${have} (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}):" \
         "submit with sbatch --gpus-per-node=$1 (the header asks for 2); nothing run" >&2
    exit 2
  fi
}

JOB_RC=0  # the job's exit code: the first non-zero exit code of a run, or of the summary
declare -A PIDS
run() {  # GPU NAME MINUTES driver args...: one run in the background
  local gpu="$1" name="$2" minutes="$3"; shift 3
  echo "=== $(date -Is) GPU ${gpu} ${name} (${minutes} min): $*"
  CUDA_VISIBLE_DEVICES="$gpu" timeout -s TERM "$(awk -v m="$minutes" 'BEGIN{printf "%d", m * 60 + 60}')" \
    python main/main_orex_fermions.py --device cuda --max-run-minutes "$minutes" --out "$OUT/$name" "$@" \
    > "$OUT/$name.log" 2>&1 &
  PIDS[$name]=$!
}

finish() {  # wait for the runs, print their last lines; a failed run sets JOB_RC (the later runs still go on)
  local name st
  for name in "$@"; do
    st=0; wait "${PIDS[$name]}" || st=$?
    echo "=== ${name} exit ${st}"; tail -n 25 "$OUT/$name.log"
    failed "$st"
  done
}

failed() {  # CODE: keep CODE in JOB_RC unless an earlier failure is there
  (( $1 == 0 || JOB_RC != 0 )) || JOB_RC=$1
}

#  ><(((('>   the runs swim in parallel, one per GPU
case "$MODE" in
  smoke)
    need_gpus 1
    m=$(minutes_left 2)
    run 0 smoke_o1 "$m" "${P8[@]}" "${FAST[@]}" "${OREX[@]}" --ladder 0.8032176435797718,0.898691024923705,1.0 \
      --n-chains 2 --therm 2 --steps 6 --orex-steps 1,4 --option 1 --start-config "$START8A" --start-repeat --seed 1
    finish smoke_o1
    m=$(minutes_left 1)
    run 0 smoke_o2 "$m" "${P8[@]}" "${FAST[@]}" "${OREX[@]}" --ladder 0.8032176435797718,0.898691024923705,1.0 \
      --n-chains 2 --therm 2 --steps 6 --orex-steps 1,4 --option 2 --start-config "$START8A" --start-repeat --seed 2
    finish smoke_o2
    NAMES=(smoke_o1 smoke_o2) ;;
  defaults8)
    need_gpus 1
    hmc=(python main/main_hmc.py --device cuda --D 4 --T 8 --L 8 --N 3 --fermions wilson --beta 5.6 --kappa 0.153
         --batch 4 --tau 1.0 --n-steps 10 --n-gauge-substeps 4 --integrator omelyan --start cold --therm 0
         --n-traj "${DTRAJ:-6}" --meas-every 1 --checkpoint-every 0 --seed 1234)
    new_hmc=(--fast --kernel cuda --md-kernels all --cg-kernel iter12_c3 --precision mixed --solver rucg
             --force-guess zero --force-tol 1e-5)
    for v in def exp ref; do
      case "$v" in def) x=() ;; exp) x=("${new_hmc[@]}") ;; ref) x=(--reference) ;; esac
      echo "=== $(date -Is) GPU 0 hmc_${v}: ${x[*]:-(no solver flags)}"
      CUDA_VISIBLE_DEVICES=0 timeout -s TERM "$(( DEADLINE - $(date +%s) - SUMMARY_S ))" "${hmc[@]}" \
        ${x[@]+"${x[@]}"} --out "$OUT/hmc_${v}" > "$OUT/hmc_${v}.log" 2>&1
      st=$?
      echo "=== hmc_${v} exit ${st}"; grep -h "defaults\|WARNING" "$OUT/hmc_${v}.log"; tail -n 3 "$OUT/hmc_${v}.log"
      failed "$st"
    done
    new_orex=("${FAST[@]}" --force-tol 1e-5 --orex-kernel cuda --orex-precision mixed --orex-block-lattice sub
              --orex-md-kernels all --schur-lambda-sub --orex-compact-md --orex-gauge-box --wgauge-defect-plaquettes
              --block-action-guess --block-force-tol 1e-6 --schur-difference --schur-tol 1e-5)
    smoke=("${PHYS0[@]}" --T 8 --L 8 --n-steps 8 --time-slice 4 --space-slice 3 --block-tau 1.0 --block-md-steps 3
           --block-gauge-substeps 4 --ladder 0.8032176435797718,0.898691024923705,1.0 --n-chains 2 --therm 2 --steps 6
           --orex-steps 1,4 --start-config "$START8A" --start-repeat)
    NAMES=() left_runs=4
    for o in 1 2; do
      for v in def exp; do
        x=(); [[ "$v" == exp ]] && x=("${new_orex[@]}")
        run 0 "orex_o${o}_${v}" "$(minutes_left "$left_runs")" "${smoke[@]}" --option "$o" --seed "$o" ${x[@]+"${x[@]}"}
        finish "orex_o${o}_${v}"
        grep -h "defaults\|WARNING" "$OUT/orex_o${o}_${v}.log"
        NAMES+=("orex_o${o}_${v}"); left_runs=$(( left_runs - 1 ))
      done
    done
    python - "$OUT" <<'PYEOF' || failed 3
import csv, json, sys
from pathlib import Path
import numpy as np
out, bad = Path(sys.argv[1]), []
def meta(name):
    return json.loads((out / name / "run_meta.json").read_text())
def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))
# main_hmc.py: the resolved options, then the observables (all but the timing columns)
keys = ("fast", "kernel", "link_layout", "md_kernels", "cg_kernel", "precision", "solver", "force_guess", "force_tol")
res = {v: meta(f"hmc_{v}") for v in ("def", "exp", "ref")}
for v, m in res.items():
    print(f"hmc_{v}: {json.dumps({k: m['parameters'][k] for k in keys})}; defaults filled "
          f"{m['run']['defaults']['filled']}, notes {m['run']['defaults']['notes']}; kernels {m['run']['segments'][-1].get('kernels')}")
if any(res["def"]["parameters"][k] != res["exp"]["parameters"][k] for k in keys):
    bad.append("hmc: def and exp resolve differently")
if res["def"]["parameters"]["kernel"] != "cuda" or res["def"]["parameters"]["cg_kernel"] != "iter12_c3":
    bad.append("hmc: the defaults did not resolve to the kernels on this GPU")
if res["ref"]["parameters"]["fast"] is not False:
    bad.append("hmc: --reference is not the reference path")
def same(x, y):  # bitwise, NaN equal to NaN
    return np.array_equal(x, y) or (x.dtype.kind in "fc" and np.array_equal(x, y, equal_nan=True))
a, b, r = (rows(out / f"hmc_{v}" / "observables.csv") for v in ("def", "exp", "ref"))
cols = [c for c in a[0] if c not in ("wall_s", "solve_s", "s_per_solve")]
diff = [c for c in cols if [x[c] for x in a] != [x[c] for x in b]]
print(f"hmc def vs exp: {len(a)} rows, columns {cols}: {'identical' if not diff else 'differ in ' + str(diff)}")
if diff or len(a) != len(b):
    bad.append(f"hmc: def and exp outputs differ ({diff})")
dh = [abs(float(x["dH"]) - float(y["dH"])) for x, y in zip(a, r)]
acc = sum(x["accepted"] != y["accepted"] for x, y in zip(a, r))
print(f"hmc def vs ref: max |dH - dH_ref| {max(dH for dH in dh):.2e}, accept decisions that differ {acc} of {len(a)}")
# main_orex_fermions.py: resolved options, attempts and steps (all but the timings)
okeys = ("fast", "kernel", "md_kernels", "precision", "force_guess", "force_tol", "orex_kernel", "orex_precision",
         "orex_block_lattice", "orex_md_kernels", "schur_lambda_sub", "orex_compact_md", "orex_gauge_box",
         "wgauge_defect_plaquettes", "block_action_guess", "block_force_tol", "schur_difference", "schur_tol",
         "schur_guess")
for o in (1, 2):
    d, e = meta(f"orex_o{o}_def"), meta(f"orex_o{o}_exp")
    print(f"orex_o{o}_def: {json.dumps({k: d['parameters'][k] for k in okeys})}; notes {d['run']['defaults']['notes']}")
    if any(d["parameters"][k] != e["parameters"][k] for k in okeys):
        bad.append(f"orex option {o}: def and exp resolve differently")
    za, zb = np.load(out / f"orex_o{o}_def" / "attempts.npz"), np.load(out / f"orex_o{o}_exp" / "attempts.npz")
    adiff = [k for k in za.files if not same(za[k], zb[k])]
    sa, sb = rows(out / f"orex_o{o}_def" / "steps.csv"), rows(out / f"orex_o{o}_exp" / "steps.csv")
    scols = [c for c in sa[0] if not c.endswith("_s")]
    sdiff = [c for c in scols if [x[c] for x in sa] != [x[c] for x in sb]]
    print(f"orex option {o} def vs exp: {za['work'].size} protocol replicas, {len(sa)} steps: "
          f"{'identical' if not adiff and not sdiff else 'differ in ' + str(adiff + sdiff)}")
    if adiff or sdiff or len(sa) != len(sb):
        bad.append(f"orex option {o}: def and exp outputs differ ({adiff + sdiff})")
print("=== DEFAULTS CHECK", "PASS" if not bad else "FAIL: " + "; ".join(bad))
sys.exit(1 if bad else 0)
PYEOF
    ;;
  pilot8)
    need_gpus $(( GPU_B + 1 ))
    m=$(minutes_left 1)
    common=("${P8[@]}" "${FAST[@]}" "${OREX[@]}" --ladder "$LADDER8" --n-chains "$CHAINS8" --therm "$THERM8"
            --orex-steps "$KS8" --block-size "$BLOCK8" --margin "$MARGIN8" --swap-parity alternating --start-repeat)
    run 0 p8_o1 "$m" "${common[@]}" --option 1 --start-config "$START8A" --seed 11
    run "$GPU_B" p8_o2 "$m" "${common[@]}" --option 2 --start-config "$START8B" --seed 12
    finish p8_o1 p8_o2
    NAMES=(p8_o1 p8_o2) ;;
  pilot16)
    need_gpus $(( GPU_B + 1 ))
    m=$(minutes_left 1)
    common=("${P16[@]}" "${FAST[@]}" "${OREX[@]}" --ladder "$LADDER16" --n-chains 8 --therm "$THERM16"
            --orex-steps "$KS16" --block-size 10 --margin 4 --swap-parity even_odd --start-config "$START16"
            --save-every 2)
    run 0 p16_o1 "$m" "${common[@]}" --option 1 --seed 21
    run "$GPU_B" p16_o2 "$m" "${common[@]}" --option 2 --seed 22
    finish p16_o1 p16_o2
    NAMES=(p16_o1 p16_o2) ;;
  ladder)
    LAT="${LAT:-8}" LDEFECT="${LDEFECT:-2}" LCHAINS="${LCHAINS:-8}" LTHERM="${LTHERM:-40}" LSEED="${LSEED:-8100}"
    LGPUS="${LGPUS:-4}" LFORCE_TOL="${LFORCE_TOL:-1e-5}"
    LADDER_FULL="${LADDER_FULL:-$R/rex/output/rex_fermions/pilot_ladder/ladder${LDEFECT}.json}"
    LOREX="${LOREX:---orex-block-lattice sub --orex-md-kernels all --schur-lambda-sub --schur-guess --block-force-tol 1e-6 --schur-tol 1e-6 --block-action-guess --orex-compact-md --orex-gauge-box --wgauge-defect-plaquettes}"
    read -r -a lorex <<< "$LOREX"
    read -r -a specs <<< "${LRUNS:?LRUNS: name:K:option:block:margin[:ladder] ...}"
    case "$LAT" in
      8) base=("${P8[@]}" --start-config "$START8A") ;;
      16) base=("${P16[@]}" --start-config "$START16") ;;
      *) echo "=== LAT=${LAT}: only 8 or 16; nothing run" >&2; exit 2 ;;
    esac
    need_gpus $(( ${#specs[@]} < LGPUS ? ${#specs[@]} : LGPUS ))  # run i on GPU i % LGPUS
    if [[ -n "${LREDUCE:-}" ]]; then  # "c list|Lambda(c) list|n_rep": that ladder (neoqcd.ladder) -> ladder "reduced"
      python - "$LREDUCE" "$OUT/ladder_reduced.json" <<'EOF' || exit 2
import json, sys
import numpy as np
from neoqcd.ladder import optimal_ladder, predicted_acceptance
c, lam, n = sys.argv[1].split("|")
c, lam, n = np.array([float(x) for x in c.split(",")]), np.array([float(x) for x in lam.split(",")]), int(n)
lad = optimal_ladder(c, lam, n)
payload = {"ladder": [float(v) for v in lad], "n_rep": n, "metric": "protocol work lengths sqrt(Var W_pair / 2)",
           "Lambda": float(lam[-1]), "predicted_acceptance_per_link": predicted_acceptance(lam[-1], n),
           "couplings": c.tolist(), "Lambda_c": lam.tolist()}
open(sys.argv[2], "w").write(json.dumps(payload, indent=2) + "\n")
print(f"=== reduced ladder, {n} rungs, Lambda {lam[-1]:.4f}: {[round(float(v), 6) for v in lad]} -> {sys.argv[2]}")
EOF
    fi
    m=$(minutes_left 1); i=0; NAMES=()
    # one seed per run: LSEED + its place in LRUNS
    for spec in "${specs[@]}"; do [[ "$spec" == *:reduced ]] && [[ ! -f "$OUT/ladder_reduced.json" ]] && { echo "no reduced ladder"; exit 2; }; done
    for spec in "${specs[@]}"; do
      IFS=: read -r name K opt blk mrg lad <<< "$spec"
      [[ "$lad" == reduced ]] && lad="$OUT/ladder_reduced.json"
      run $(( i % LGPUS )) "$name" "$m" "${base[@]}" --defect-size "$LDEFECT" "${FAST[@]}" --force-tol "$LFORCE_TOL" \
        "${OREX[@]}" "${lorex[@]}" --ladder "${lad:-$LADDER_FULL}" --n-chains "$LCHAINS" --therm "$LTHERM" \
        --start-repeat --swap-parity alternating --orex-steps "$K" --option "$opt" --block-size "$blk" \
        --margin "$mrg" --seed $(( LSEED + i + 1 )) --save-every 25 --log-every 50
      NAMES+=("$name"); i=$(( i + 1 ))
    done
    finish "${NAMES[@]}" ;;
  plaq16)
    need_gpus 4
    SSEED="${SSEED:-16210}" STHERM="${STHERM:-20}"
    LADDER_FULL="${LADDER_FULL:-$R/rex/output/rex_fermions/pilot_ladder/ladder2.json}"
    LOREX="${LOREX:---orex-block-lattice sub --orex-md-kernels all --schur-lambda-sub --schur-guess --block-force-tol 1e-6 --schur-tol 1e-6 --block-action-guess --orex-compact-md --orex-gauge-box --wgauge-defect-plaquettes}"
    read -r -a lorex <<< "$LOREX"
    python - "$START16" "$OUT" <<'EOF' || exit 2
import sys
from pathlib import Path
from neoqcd.fermions.io import load_state, save_state
from neoqcd.fermions.lattice import Geometry
U, meta, _ = load_state(sys.argv[1])
g = meta["geometry"]
for name, idx in (("start_a", list(range(6, 16))), ("start_b", list(range(10)))):
    Path(sys.argv[2], name).mkdir(parents=True, exist_ok=True)
    save_state(Path(sys.argv[2], name, "checkpoint"), U[idx].clone(), geometry=Geometry(g["D"], g["T"], g["L"], g["N"]),
               beta=meta["beta"], fermions=meta["fermions"], trajectory=meta["trajectory"], time_sign=meta["time_sign"],
               kappa=meta["kappa"], extra={"source": sys.argv[1], "chains": idx})
    print(f"=== {name}: chains {idx} of {sys.argv[1]} (trajectory {meta['trajectory']})")
EOF
    m=$(minutes_left 1)
    echo "=== $(date -Is) GPU 0 hmc_cont (${m} min)"
    CUDA_VISIBLE_DEVICES=0 timeout -s TERM "$(awk -v m="$m" 'BEGIN{printf "%d", m * 60 + 60}')" \
      python main/main_hmc.py --device cuda --reference --D 4 --T 16 --L 16 --N 3 --fermions wilson --beta 5.6 \
      --kappa 0.153 \
      --batch 16 --tau 1.0 --n-steps 10 --n-gauge-substeps 4 --integrator omelyan --fast --kernel cuda --md-kernels all \
      --force-guess zero --force-tol 1e-7 --precision mixed --start-config "$START16" --therm 0 --n-traj 2000 \
      --meas-every 5 --checkpoint-every 25 --seed $(( SSEED + 6 )) --max-minutes "$m" --out "$OUT/hmc_cont" \
      > "$OUT/hmc_cont.log" 2>&1 &
    PIDS[hmc_cont]=$!
    common=("${P16[@]}" "${FAST[@]}" --force-tol 1e-5 --ladder "$LADDER_FULL" --n-chains 1 --therm "$STHERM"
            --swap-parity alternating --option 1 --block-size 10 --margin 4 --block-tau 1.0 --block-md-steps 3
            --block-gauge-substeps 4 --save-every 5 --region-plaquettes --save-config)
    run 1 ii_rex "$m" "${common[@]}" "${OREX[@]}" "${lorex[@]}" --orex-steps 1 --start-config "$OUT/start_a/checkpoint" \
      --seed $(( SSEED + 2 ))
    run 2 iii_off "$m" "${common[@]}" --orex-steps 8 --start-config "$OUT/start_b/checkpoint" --seed $(( SSEED + 3 )) \
      --save-every 1 --log-every 1
    run 3 iv_on "$m" "${common[@]}" "${OREX[@]}" "${lorex[@]}" --orex-steps 8 --start-config "$OUT/start_b/checkpoint" \
      --seed $(( SSEED + 3 ))
    NAMES=(ii_rex iii_off iv_on)
    finish hmc_cont "${NAMES[@]}" ;;
  plaq16b)  # the block plaquettes of plaq16 again, start subsets swapped, and a defect away from t = 0
    need_gpus 4
    SSEED="${SSEED:-16220}" STHERM="${STHERM:-20}"
    LADDER_FULL="${LADDER_FULL:-$R/rex/output/rex_fermions/pilot_ladder/ladder2.json}"
    LOREX="${LOREX:---orex-block-lattice sub --orex-md-kernels all --schur-lambda-sub --schur-guess --block-force-tol 1e-6 --schur-tol 1e-6 --block-action-guess --orex-compact-md --orex-gauge-box --wgauge-defect-plaquettes}"
    read -r -a lorex <<< "$LOREX"
    SUB="${SUB:-output/orex_fermions/plaq16_66489415}"  # start_a = chains 6-15, start_b = chains 0-9
    m=$(minutes_left 1)
    common=("${P16[@]}" "${FAST[@]}" --force-tol 1e-5 --ladder "$LADDER_FULL" --n-chains 1 --therm "$STHERM"
            --swap-parity alternating --option 1 --block-size 10 --margin 4 --block-tau 1.0 --block-md-steps 3
            --block-gauge-substeps 4 --save-every 5 --region-plaquettes --save-config "${OREX[@]}" "${lorex[@]}")
    t8=(--time-slice 8 --space-slice 8)
    run 0 rex_t0 "$m" "${common[@]}" --orex-steps 1 --start-config "$SUB/start_b/checkpoint" --seed $(( SSEED + 1 ))
    run 1 orex_t0 "$m" "${common[@]}" --orex-steps 8 --start-config "$SUB/start_a/checkpoint" --seed $(( SSEED + 2 ))
    run 2 rex_t8 "$m" "${common[@]}" "${t8[@]}" --orex-steps 1 --start-config "$SUB/start_b/checkpoint" --seed $(( SSEED + 3 ))
    run 3 orex_t8 "$m" "${common[@]}" "${t8[@]}" --orex-steps 8 --start-config "$SUB/start_a/checkpoint" --seed $(( SSEED + 4 ))
    NAMES=(rex_t0 orex_t0 rex_t8 orex_t8)
    finish "${NAMES[@]}" ;;
  plaq16c)  # REX against O-REX at c = 1: disjoint start subsets of the continued HMC, swapped between the two pairs
    need_gpus 4
    SSEED="${SSEED:-16230}" STHERM="${STHERM:-20}" SCHAINS="${SCHAINS:-2}"
    LADDER_FULL="${LADDER_FULL:-$R/rex/output/rex_fermions/pilot_ladder/ladder2.json}"
    LOREX="${LOREX:---orex-block-lattice sub --orex-md-kernels all --schur-lambda-sub --schur-guess --block-force-tol 1e-6 --schur-tol 1e-6 --block-action-guess --orex-compact-md --orex-gauge-box --wgauge-defect-plaquettes}"
    read -r -a lorex <<< "$LOREX"
    HSTART="${HSTART:-output/orex_fermions/plaq16_66489415/hmc_cont/checkpoint}"
    python - "$HSTART" "$OUT" <<'EOF' || exit 2
import sys
from pathlib import Path
from neoqcd.fermions.io import load_state, save_state
from neoqcd.fermions.lattice import Geometry
U, meta, _ = load_state(sys.argv[1])
g = meta["geometry"]
for name, idx in (("start_c", list(range(8))), ("start_d", list(range(8, 16)))):
    Path(sys.argv[2], name).mkdir(parents=True, exist_ok=True)
    save_state(Path(sys.argv[2], name, "checkpoint"), U[idx].clone(), geometry=Geometry(g["D"], g["T"], g["L"], g["N"]),
               beta=meta["beta"], fermions=meta["fermions"], trajectory=meta["trajectory"], time_sign=meta["time_sign"],
               kappa=meta["kappa"], extra={"source": sys.argv[1], "chains": idx})
    print(f"=== {name}: chains {idx} of {sys.argv[1]} (trajectory {meta['trajectory']})")
EOF
    m=$(minutes_left 1)
    common=("${P16[@]}" "${FAST[@]}" --force-tol 1e-5 --ladder "$LADDER_FULL" --n-chains "$SCHAINS" --therm "$STHERM"
            --start-repeat --swap-parity alternating --option 1 --block-size 10 --margin 4 --block-tau 1.0
            --block-md-steps 3 --block-gauge-substeps 4 --save-every 5 --region-plaquettes --save-config "${OREX[@]}"
            "${lorex[@]}")
    run 0 rex_c "$m" "${common[@]}" --orex-steps 1 --start-config "$OUT/start_c/checkpoint" --seed $(( SSEED + 1 ))
    run 1 orex_d "$m" "${common[@]}" --orex-steps 8 --start-config "$OUT/start_d/checkpoint" --seed $(( SSEED + 2 ))
    run 2 rex_d "$m" "${common[@]}" --orex-steps 1 --start-config "$OUT/start_d/checkpoint" --seed $(( SSEED + 3 ))
    run 3 orex_c "$m" "${common[@]}" --orex-steps 8 --start-config "$OUT/start_c/checkpoint" --seed $(( SSEED + 4 ))
    NAMES=(rex_c orex_d rex_d orex_c)
    finish "${NAMES[@]}" ;;
  neorex8)
    PG="${PG:-$R/pg/output/pg_fermions/pilot8}"
    NRUNS="${NRUNS:-n8_orex= n8_joint=$PG/joint/cnf_checkpoint.pt n8_qb=$PG/quenched_b/cnf_checkpoint.pt n8_init=$PG/joint/cnf_initial.pt}"
    NFLOW_FLAGS="${NFLOW_FLAGS:---nf-layer-type smearing --use-hyper-smearing --hyper-smearing-mode class --hyper-hidden-dim 16 --hyper-depth 2}"
    NKS="${NKS:-4,8}" NMARGIN="${NMARGIN:-2}" NSEED="${NSEED:-8400}"
    NG="${NGPUS:-$(gpu_count)}"; [[ "$NG" -ge 1 ]] || NG=1
    need_gpus "$NG"  # an explicit NGPUS above the job's GPUs
    m=$(minutes_left 1)
    common=("${P8[@]}" "${FAST[@]}" "${OREX[@]}" --ladder "$LADDER8" --n-chains "$CHAINS8" --therm "$THERM8"
            --orex-steps "$NKS" --option 1 --block-size 6 --margin "$NMARGIN" --swap-parity alternating
            --start-config "$START8A" --start-repeat --seed "$NSEED" --save-every 5)
    read -r -a nruns <<< "$NRUNS"
    i=0; NAMES=()
    for spec in "${nruns[@]}"; do
      name="${spec%%=*}"; ckpt="${spec#*=}"
      if [[ -n "$ckpt" ]]; then
        [[ -f "$ckpt" ]] || { echo "=== ${name}: no checkpoint ${ckpt}"; failed 1; continue; }
        run $(( i % NG )) "$name" "$m" "${common[@]}" --flow "$ckpt" --flow-flags="$NFLOW_FLAGS"
      else
        run $(( i % NG )) "$name" "$m" "${common[@]}"
      fi
      NAMES+=("$name"); i=$(( i + 1 ))
    done
    finish "${NAMES[@]}" ;;
  neorex16)
    NRUNS="${NRUNS:?NRUNS: name=flow checkpoint (or name= for O-REX) ...}"
    NKS="${NKS:-4,8,16}" NSEED="${NSEED:-16400}" NWAIT="${NWAIT:-900}"
    read -r -a gpus <<< "${GPUS:-$(seq -s ' ' 0 $(( $(gpu_count) - 1 )))}"
    [[ "${#gpus[@]}" -ge 1 ]] || gpus=(0)
    gmax=0; for g in "${gpus[@]}"; do (( g > gmax )) && gmax=$g; done
    need_gpus $(( gmax + 1 ))  # an explicit GPUS beyond the job's GPUs
    common=("${N16COMMON[@]}" --n-chains "${N16CHAINS:-2}" --therm "${N16THERM:-20}" --orex-steps "$NKS"
            --seed "$NSEED" --save-every 25)
    read -r -a nruns <<< "$NRUNS"
    i=0; NAMES=()
    for spec in "${nruns[@]}"; do
      name="${spec%%=*}"; ckpt="${spec#*=}"; gpu="${gpus[$(( i % ${#gpus[@]} ))]}"; i=$(( i + 1 ))
      seed="$NSEED"; [[ "$name" == *@* ]] && { seed="${name#*@}"; name="${name%%@*}"; }
      if [[ -n "$ckpt" ]]; then
        waited=0
        while [[ ! -f "$ckpt" && "$waited" -lt "$NWAIT" ]]; do sleep 10; waited=$(( waited + 10 )); done
        [[ -f "$ckpt" ]] || { echo "=== ${name}: no checkpoint ${ckpt} after ${NWAIT} s"; failed 1; continue; }
        run "$gpu" "$name" "$(minutes_left 1)" "${common[@]}" --seed "$seed" --flow "$ckpt" --flow-flags="$NFLOW_FLAGS" \
          "${n16flow[@]}"
      else
        run "$gpu" "$name" "$(minutes_left 1)" "${common[@]}" --seed "$seed"
      fi
      NAMES+=("$name")
    done
    finish "${NAMES[@]}" ;;
  bench8|bench16)
    if [[ "$MODE" == bench8 ]]; then
      common=("${P8[@]}" "${FAST[@]}" "${OREX[@]}" --ladder "$LADDER8" --n-chains "$CHAINS8" --block-size "$BLOCK8"
              --margin "$MARGIN8" --swap-parity alternating --start-config "$START8A" --start-repeat --seed 11)
    else
      common=("${P16[@]}" "${FAST[@]}" "${OREX[@]}" --ladder "$LADDER16" --n-chains 8 --block-size 10 --margin 4
              --swap-parity even_odd --start-config "$START16" --seed 21)
    fi
    IFS='|' read -r -a variants <<< "$BENCH_VARIANTS"
    m="${BENCH_MINUTES:-$(minutes_left 1)}"
    echo "=== $(date -Is) ${MODE} (new cells for ${m} min): options ${BENCH_OPTIONS}, K ${BENCH_KS}, ${BENCH_REPS} reps, variants: ${variants[*]}"
    timeout -s TERM "$(( DEADLINE - $(date +%s) ))" python main/bench_orex_fermions.py --device cuda "${common[@]}" \
      --bench-options "$BENCH_OPTIONS" --bench-ks "$BENCH_KS" --bench-reps "$BENCH_REPS" --bench-profile \
      --bench-minutes "$m" --bench-out "$OUT/${MODE}.json" --bench-variants "${variants[@]}"
    st=$?
    echo "=== $(date -Is) ${MODE} exit ${st}: $OUT/${MODE}.json"
    exit "$st" ;;
  benchneo16)
    FLOW16="${FLOW16:?FLOW16: the flow (a CNF checkpoint of main_pg_fermions.py)}"
    fk="--flow-flags '$NFLOW_FLAGS --fused-kernels'"
    fg="--flow-flags '$NFLOW_FAST'"
    variants="${BENCH_VARIANTS16:-t12=--flow-tol 1e-12|t10=--flow-tol 1e-10|t8=--flow-tol 1e-8|t6=--flow-tol 1e-6|fk=$fk|fg=$fg|gp=--flow-gauge-plaquettes|cg=--flow-cg-kernel|all=$fg $FLOW_OPTS_FAST|all8=$fg $FLOW_OPTS_FAST --flow-tol 1e-8}"
    IFS='|' read -r -a variants <<< "$variants"
    if [[ -n "${BENCH_PICK16:-}" ]]; then  # keep only these variant names (comma list), in their order
      picked=()
      for v in "${variants[@]}"; do [[ ",${BENCH_PICK16}," == *",${v%%=*},"* ]] && picked+=("$v"); done
      variants=("${picked[@]}")
    fi
    m="${BENCH_MINUTES:-$(minutes_left 1)}"
    echo "=== $(date -Is) ${MODE} (new cells for ${m} min): flow ${FLOW16}, K ${BENCH_KS16:-4,8,16}, variants: ${variants[*]}"
    timeout -s TERM "$(( DEADLINE - $(date +%s) ))" python main/bench_orex_fermions.py --device cuda \
      "${N16COMMON[@]}" --n-chains 2 --seed "${NSEED:-16400}" --flow "$FLOW16" --flow-flags="$NFLOW_FLAGS" \
      --bench-options 1 --bench-ks "${BENCH_KS16:-4,8,16}" --bench-reps "$BENCH_REPS" --bench-profile \
      --bench-minutes "$m" --bench-out "$OUT/${MODE}.json" --bench-variants "${variants[@]}"
    st=$?
    echo "=== $(date -Is) ${MODE} exit ${st}: $OUT/${MODE}.json"
    exit "$st" ;;
  warm16)
    FLOW16="${FLOW16:-$R/neo3_e/output/pg_fermions/train16k/q_s1234/cnf_checkpoint.pt}"
    fg="--flow-flags '$NFLOW_FAST'"
    W16="all=$fg $FLOW_OPTS_FAST|allw=$fg $FLOW_OPTS_FAST --flow-warm-start"
    W16="$W16|all8=$fg $FLOW_OPTS_FAST --flow-tol 1e-8|all8w=$fg $FLOW_OPTS_FAST --flow-tol 1e-8 --flow-warm-start"
    export DEADLINE FLOW16
    echo "=== $(date -Is) ${MODE}: benches K 4 (GPU 0) and K 16 (GPU 1), flow ${FLOW16}"
    CUDA_VISIBLE_DEVICES=0 MODE=benchneo16 OUT="$OUT/bench_k4" BENCH_KS16=4 BENCH_VARIANTS16="$W16" bash "$0" \
      > "$OUT/bench_k4.log" 2>&1 &
    p4=$!
    CUDA_VISIBLE_DEVICES=1 MODE=benchneo16 OUT="$OUT/bench_k16" BENCH_KS16=16 BENCH_VARIANTS16="$W16" bash "$0" \
      > "$OUT/bench_k16.log" 2>&1 &
    p16=$!
    st=0
    wait "$p4" || st=$?
    wait "$p16" || st=$?
    for k in 4 16; do echo "=== K $k"; grep -E "^option|layers:|profile" "$OUT/bench_k$k.log" | tail -n 30; done
    exit "$st" ;;
  layer16)
    T16="${T16:-output/pg_fermions/train16k}"
    FLOW16="${FLOW16:-$T16/q_s1234/cnf_checkpoint.pt}"
    L16RUNS="${L16RUNS:-qkf@16400=$T16/q_s1234/cnf_checkpoint.pt jkf@16400=$T16/j_s1234/cnf_checkpoint.pt qkbf@16401=$T16/q_s1235/cnf_checkpoint.pt}"
    export DEADLINE FLOW16
    gmax=0; for g in ${L16GPUS:-1 2 3}; do (( g > gmax )) && gmax=$g; done
    need_gpus $(( gmax + 1 ))
    echo "=== $(date -Is) ${MODE}: benches on GPU 0 (K 4 every variant, then K 16 ${L16PICK:-t12,all,all8}), runs ${L16RUNS} on GPUs ${L16GPUS:-1 2 3}"
    ( CUDA_VISIBLE_DEVICES=0 MODE=benchneo16 OUT="$OUT/bench_k4" BENCH_KS16=4 BENCH_MINUTES="${L16K4MIN:-12}" bash "$0"
      s4=$?
      CUDA_VISIBLE_DEVICES=0 MODE=benchneo16 OUT="$OUT/bench_k16" BENCH_KS16=16 BENCH_PICK16="${L16PICK:-t12,all,all8}" bash "$0"
      s16=$?
      exit $(( s4 != 0 ? s4 : s16 ))
    ) > "$OUT/bench.log" 2>&1 &
    bench_pid=$!
    MODE=neorex16 OUT="$OUT" GPUS="${L16GPUS:-1 2 3}" NRUNS="$L16RUNS" NFLOW_FLAGS="$NFLOW_FAST" \
      N16FLOW_EXTRA="$FLOW_OPTS_FAST" bash "$0"
    failed $?
    st=0; wait "$bench_pid" || st=$?
    echo "=== bench exit ${st}"; grep -E "^option|layers:|profile" "$OUT/bench.log" | tail -n 60
    failed "$st"
    exit "$JOB_RC" ;;
  *) echo "unknown MODE ${MODE}"; exit 2 ;;
esac

python - "$OUT" "${NAMES[@]}" <<'EOF'
import json, sys
from pathlib import Path


def f(x):
    """A number of run_meta.json for a format spec: None (NaN or inf, written as null) -> nan."""
    return float("nan") if x is None else x


root = Path(sys.argv[1])
for name in sys.argv[2:]:
    path = root / name / "run_meta.json"
    if not path.exists():
        print(f"--- {name}: no run_meta.json"); continue
    m = json.loads(path.read_text()); s = m.get("summary", {}); b = m["run"]["block"]
    if "flow" in m["run"]:
        print(f"--- {name}: flow {m['run']['flow'].get('flow', {}).get('source')}")
    print(f"--- {name}: option {m['parameters']['option']}, ladder {[round(v, 4) for v in m['parameters']['ladder_values']]}, "
          f"block {b}, steps {s.get('steps_total')} (measured {s.get('steps_measured')}), finished {m.get('finished')}")
    print(f"    hmc acc {s.get('hmc_acceptance')}, {s.get('seconds_per_step')} s/step, plaquette per rung "
          f"{[(round(f(g['value']), 5), round(f(g['error']), 5)) for g in s.get('plaquette_per_rung', [])]}")
    for K, pairs in s.get("pairs", {}).items():
        c = {k: f(v) for k, v in s["cost"].get(K, {}).items()}
        print(f"    K {K}: {c.get('steps')} steps, {c.get('protocol_seconds_per_attempt', 0):.3f} s protocol/attempt, "
              f"per attempt: {c.get('schur_replica_solves_per_attempt', 0):.2f} Schur and "
              f"{c.get('block_replica_solves_per_attempt', 0):.1f} block solves (per replica), "
              f"{c.get('schur_cg_iter_per_attempt', 0):.0f} / {c.get('block_cg_iter_per_attempt', 0):.0f} CG iterations "
              f"(batched); {c.get('seconds_per_step', 0):.2f} s/step, HMC {c.get('hmc_seconds_per_step', 0):.2f} s/step"
              + (f"; layers {c['flow_seconds_per_attempt']:.3f} s and {c['flow_replica_solves_per_attempt']:.1f} "
                 f"pseudofermion solves per attempt" if "flow_seconds_per_attempt" in c else ""))
        for k, e in pairs.items():
            g = e.get("acceptance_gamma") or {}
            print(f"      pair {k}: acc {f(e['acceptance']):.3f} +- {f(e['acceptance_error_chains']):.3f} (chains) "
                  f"+- {f(g.get('error')):.3f} (Gamma, tau {g.get('tau_int')}) [{e['attempts']}]; "
                  f"<min(1,e^-W)> {f(e['min1_exp_minus_W']):.3f}; <W_pair> {f(e['W_pair_mean']):.3f} "
                  f"Var {e['W_pair_var']}; Var W_gauge {e['replica_gauge_var']} Var W_Schur {e['replica_schur_var']}; "
                  f"block acc {e.get('block_hmc_acceptance')} opt-2 acc {e.get('option2_acceptance')}")
            if "replica_lnJ_var" in e:
                print(f"        layers: Var flow_gauge {e['replica_flow_gauge_var']} Var lnJ {e['replica_lnJ_var']} "
                      f"Var flow_pf {e['replica_flow_pf_var']}; up means flow_gauge "
                      f"{f(e['replica_flow_gauge_mean_up']):.4f} lnJ {f(e['replica_lnJ_mean_up']):.4f} "
                      f"flow_pf {f(e['replica_flow_pf_mean_up']):.4f}; "
                      f"<e^-W_pair> {f(e['exp_minus_W_pair']):.3f} +- {f(e['exp_minus_W_pair_error_chains']):.3f}")
EOF
failed $?
echo "=== $(date -Is) done: $OUT (exit ${JOB_RC})"
exit "$JOB_RC"
