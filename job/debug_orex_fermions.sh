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
#   valdef8  validation run of the main_hmc.py defaults (doc 5b "Defaults": no HMC chain had run with the CG
#            kernel iter12_c3), 4 GPUs: the w8f physics (8^4, beta 5.6, kappa 0.153, B = 16, tau 1, 10 x 4
#            Omelyan) from the thermalised chains of START8A / START8B (the long 8^4 run, trajectory 1900),
#            seeds VSEED + 1 / + 2 (52641 / 52642): def_a, def_b (GPUs 0-1) without solver flags, ref_a, ref_b
#            (GPUs 2-3) the identical commands with --reference (paired: same start and seed). Run length:
#            main_hmc.py --max-minutes (the deadline less VRESERVE (150) s), no timeout. Then the analysis
#            (numpy, analysis/orex_fermions/_load.py): per setting, plaquette, acceptance, dH, exp(-dH) and
#            cost, with the Gamma method (the 32 chains as replicas), the error from the 32 chain means and
#            binned errors (def from trajectory VCUT (100) on, ref from 0); def against 0.566053(54) (doc 5b);
#            def - ref unpaired and paired (same chain and trajectory: dH, decisions, plaquette); the resolved
#            options of run_meta.json. Exit 3 if the analysis fails. -> OUT/valdef8_analysis.json
#   valdef16 validation run of the main_orex_fermions.py defaults (doc 5j "Defaults": no pilot had run the
#            difference form of the Schur solves), 4 GPUs: the O-REX runs o16 / o16b of neorex16 (jobs
#            66842708 and 66844411: seeds 16400 / 16401, start START16C, LADDER_FULL x 2 ladders, 20 plain REX
#            steps, K cycle 4,8,16, option 1, the 12^4 block at margin 5, block HMC tau 1 with 3 steps) once
#            without --reference and without solver or protocol-option flags (d16, d16b on GPUs 0-1: the
#            defaults, i.e. --schur-difference --schur-tol 1e-5) and once with their own flags (l16, l16b on
#            GPUs 2-3: N16COMMON, the LOREX Schur path --schur-guess --schur-tol 1e-6; same-job controls).
#            Then the resolved Schur options (exit 3 unless d16 has the difference form at 1e-5 and l16 not)
#            and, numpy only, the attempts step by step against o16 / o16b (VREF16A / VREF16B) and between l16
#            and d16: works, decisions until the first differing decision of each ladder, the step where the
#            configurations part. -> OUT/valdef16_steps.json
# Every mode but defaults8, valdef8 and valdef16 (d16, d16b) runs main_orex_fermions.py and main_hmc.py with
# --reference (PHYS, hmc_cont).
# BLOCK_LATTICE (full) is --orex-block-lattice of the pilots; OREX_EXTRA (empty) more O-REX driver
# options for every run (e.g. "--orex-md-kernels all --schur-lambda-sub"); GPU_B (1) is the GPU of
# their second run (0 on a one-GPU job: both runs share it).
# Each run writes OUT/<run>/ (driver outputs) and OUT/<run>.log; a table of the summaries at the end.
# Exit code: the first non-zero exit code of a run, a flow checkpoint not there, or the summary (every run still
# goes on). A mode that needs more GPUs than the job has (CUDA_VISIBLE_DEVICES, else nvidia-smi -L) stops before
# any run with exit 2: ladder min(LGPUS, runs of LRUNS), plaq16/b/c and layer16 4 (sbatch --gpus-per-node=4),
# pilot8/16 GPU_B + 1, neorex8/16 NGPUS / GPUS, valdef8/16 4. LAT other than 8 or 16 is refused (exit 2).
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
  valdef8)
    need_gpus 4
    VSEED="${VSEED:-52640}" VCUT="${VCUT:-100}" SUMMARY_S="${VRESERVE:-150}"
    m=$(minutes_left 1)
    # the w8f physics of doc 5b (the long 8^4 run): no solver option on the command line
    hmc8=(main/main_hmc.py --device cuda --D 4 --T 8 --L 8 --N 3 --fermions wilson --beta 5.6 --kappa 0.153 --batch 16
          --tau 1.0 --n-steps 10 --n-gauge-substeps 4 --integrator omelyan --therm 0 --n-traj 1000000 --meas-every 10
          --checkpoint-every 100 --max-minutes "$m")
    gpu=0 NAMES=()
    for v in def ref; do
      for s in a b; do
        if [[ "$s" == a ]]; then start="$START8A" seed=$(( VSEED + 1 )); else start="$START8B" seed=$(( VSEED + 2 )); fi
        x=(); [[ "$v" == ref ]] && x=(--reference)
        echo "=== $(date -Is) GPU ${gpu} ${v}_${s} (--max-minutes ${m}): start ${start}, seed ${seed}, ${x[*]:-no solver flags}"
        CUDA_VISIBLE_DEVICES="$gpu" python "${hmc8[@]}" ${x[@]+"${x[@]}"} --start-config "$start" --seed "$seed" \
          --out "$OUT/${v}_${s}" > "$OUT/${v}_${s}.log" 2>&1 &
        PIDS[${v}_${s}]=$!
        NAMES+=("${v}_${s}"); gpu=$(( gpu + 1 ))
      done
    done
    finish "${NAMES[@]}"
    python - "$OUT" "$VCUT" <<'PYEOF' || failed 3
import csv, json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path("analysis/orex_fermions").resolve()))
from _load import clean, fmt, gamma_method  # noqa: E402  (numpy only: Wolff's Gamma method, the chains as replicas)

out, cut = Path(sys.argv[1]), int(sys.argv[2])
P_LONG, E_LONG = 0.566053, 0.000054  # doc 5b, the long 8^4 run (64 chains)
FIELDS = ("plaquette", "accepted", "exp_mdH", "dH", "wall_s", "solves", "cg_iter", "cg_iter_replica", "max_residual")
KEYS = ("fast", "kernel", "link_layout", "md_kernels", "cg_kernel", "precision", "solver", "force_guess", "force_tol",
        "solver_tol", "action_tol", "check_every", "inner_tol", "max_outer", "on_unconverged", "seed", "start_config",
        "batch", "tau", "n_steps", "n_gauge_substeps", "integrator", "max_minutes")
WANT = {"fast": True, "kernel": "cuda", "md_kernels": ["gauge_force", "update", "fermion_force", "cg"],
        "cg_kernel": "iter12_c3", "precision": "mixed", "solver": "rucg", "force_guess": "zero", "force_tol": 1e-5}


def load(name):
    """Columns (n, B) of the complete trajectories 0 .. n-1 of OUT/name/observables.csv."""
    rows = {}
    with open(out / name / "observables.csv", newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        head = next(reader)
        col = {k: i for i, k in enumerate(head)}
        for row in reader:
            if len(row) != len(head):
                continue
            try:
                rows[(int(row[col["traj"]]), int(row[col["replica"]]))] = [
                    float(row[col[k]]) if row[col[k]] != "" else math.nan for k in FIELDS]
            except ValueError:
                continue
    B = 1 + max(b for _, b in rows)
    n = 0
    while all((n, b) in rows for b in range(B)):
        n += 1
    d = np.array([[rows[(t, b)] for b in range(B)] for t in range(n)])
    return {k: d[:, :, i] for i, k in enumerate(FIELDS)}


def mean_stats(x):
    """x (n, C), one column per chain: the Gamma method (chains as replicas, S = 2), the error from the C
    chain means (each chain one block), errors of bins of b trajectories of every chain, chi^2 of the
    chain means (chain errors from the common tau_int); "error" = the larger of Gamma and chain means."""
    g = gamma_method(x)
    m = x.mean(axis=0)
    res = {"value": float(x.mean()), "n_per_chain": int(x.shape[0]), "chains": int(x.shape[1]),
           "gamma_error": g["error"], "tau_int": g["tau_int"], "window": g["window"],
           "chain_means_error": float(m.std(ddof=1) / math.sqrt(m.size)), "binned_errors": {}}
    e = x.std(axis=0, ddof=1) * math.sqrt(2 * g["tau_int"] / x.shape[0]) if math.isfinite(g["tau_int"]) else None
    if e is not None and np.all(e > 0):
        res["chi2_chain_means"], res["dof"] = float((((m - x.mean()) / e) ** 2).sum()), int(m.size - 1)
    for b in (10, 25, 50, 100, 200, 400):
        nb = x.shape[0] // b
        if nb >= 2:
            bm = x[:nb * b].reshape(nb, b, x.shape[1]).mean(axis=1).reshape(-1)
            res["binned_errors"][str(b)] = float(bm.std(ddof=1) / math.sqrt(bm.size))
    res["error"] = float(max([res["chain_means_error"]] + ([g["error"]] if math.isfinite(g["error"]) else [])))
    return res


def setting(names, c):
    runs = [load(n) for n in names]
    n = min(r["plaquette"].shape[0] for r in runs)
    res = {"runs": list(names), "trajectories": [int(r["plaquette"].shape[0]) for r in runs], "cut": c, "used": n - c}
    if n - c < 8:
        return res
    for k in ("plaquette", "accepted", "exp_mdH", "dH"):
        res[k] = mean_stats(np.hstack([r[k][c:n] for r in runs]))
    dh = np.hstack([r["dH"][c:n] for r in runs])
    res["dH_rms"] = float(np.sqrt((dh ** 2).mean()))
    res["plaquette_cut_scan"] = {str(cc): mean_stats(np.hstack([r["plaquette"][cc:n] for r in runs]))
                                 for cc in (0, 200, 500, 1000) if cc != c and n - cc >= 200}
    res["cost"] = []
    for name, r in zip(names, runs):
        sv, it, rep = r["solves"][:, 0], r["cg_iter"][:, 0], r["cg_iter_replica"]
        res["cost"].append({"run": name, "trajectories": int(sv.size),
                            "seconds_per_traj": float(r["wall_s"][1:, 0].mean()) if sv.size > 1 else math.nan,
                            "solves_per_traj": float(sv.mean()), "cg_iter_per_traj": float(it.mean()),
                            "cg_iter_per_solve": float(it.sum() / sv.sum()),
                            "cg_iter_replica_per_solve": float(rep.sum() / (sv.sum() * rep.shape[1])),
                            "max_residual": float(np.nanmax(r["max_residual"]))})
    return res


def paired(dn, rn):
    """The same chain and trajectory of the default run dn and the --reference run rn (same start and seed)."""
    D, R = load(dn), load(rn)
    n = min(D["plaquette"].shape[0], R["plaquette"].shape[0])
    ddh = D["dH"][:n] - R["dH"][:n]
    same = D["accepted"][:n] == R["accepted"][:n]
    dP = D["plaquette"][:n] - R["plaquette"][:n]
    where = np.argwhere(~same)
    return {"pair": [dn, rn], "trajectories": int(n), "rows": int(same.size), "decisions_differ": int(where.shape[0]),
            "first_differing_trajectory_per_chain": [int(np.argmin(same[:, b])) if not same[:, b].all() else None
                                                     for b in range(same.shape[1])],
            "differing": [{"traj": int(t), "chain": int(b), "dH_def": float(D["dH"][t, b]), "dH_ref": float(R["dH"][t, b]),
                           "accepted_def": int(D["accepted"][t, b])} for t, b in where[:20]],
            "abs_ddH_max_per_traj": np.abs(ddh).max(axis=1).tolist(),
            "abs_ddH_median_per_traj": np.median(np.abs(ddh), axis=1).tolist(),
            "abs_dP_max_per_traj": np.abs(dP).max(axis=1).tolist()}, dP


res, bad = {"cut": cut, "P_long": [P_LONG, E_LONG]}, []
for name in ("def_a", "def_b", "ref_a", "ref_b"):
    meta = json.loads((out / name / "run_meta.json").read_text())
    p, r = meta["parameters"], meta["run"]
    fk, mk = r.get("fused_kernel") or {}, r.get("md_kernels") or {}
    res[f"meta_{name}"] = {"parameters": {k: p.get(k) for k in KEYS}, "defaults": r.get("defaults"),
                           "force_solves": r.get("force_solves"), "hop": fk.get("resolved"), "md": mk.get("target"),
                           "kernels": (r.get("segments") or [{}])[-1].get("kernels"), "commit": r.get("commit"),
                           "dirty": r.get("dirty"), "cg_iter_definition": r.get("cg_iter_definition"),
                           "trajectories_done": meta.get("trajectories_done"), "time_limit": r.get("time_limit")}
    print(f"--- {name}: {json.dumps(res[f'meta_{name}'], default=str)}")
    if name.startswith("def"):
        miss = {k: p.get(k) for k, v in WANT.items() if p.get(k) != v}
        if miss:
            bad.append(f"{name} resolved {miss}")
    elif p.get("fast") is not False:
        bad.append(f"{name}: --reference is not the reference path")
print("=== OPTIONS CHECK", "PASS" if not bad else "FAIL: " + "; ".join(bad))

for label, names, c in (("def", ("def_a", "def_b"), cut), ("ref", ("ref_a", "ref_b"), 0)):
    s = res[label] = setting(names, c)
    print(f"=== {label} ({', '.join(names)}): trajectories per run {s['trajectories']}, cut {c}, {s['used']} used per chain")
    if "plaquette" not in s:
        continue
    for k in ("plaquette", "accepted", "exp_mdH", "dH"):
        g = s[k]
        line = (f"    {k:9s} {fmt(g['value'], g['error'])}: Gamma {g['gamma_error']:.2e} (tau_int {g['tau_int']:.2f}, "
                f"window {g['window']}), {g['chains']} chain means {g['chain_means_error']:.2e}")
        if "chi2_chain_means" in g:
            line += f" (chi2 {g['chi2_chain_means']:.1f} / {g['dof']})"
        print(line + f"; binned {', '.join(f'{b}: {e:.2e}' for b, e in g['binned_errors'].items())}")
    print(f"    rms dH {s['dH_rms']:.4f}; <exp(-dH)> - 1 = {(s['exp_mdH']['value'] - 1) / s['exp_mdH']['error']:+.2f} sigma")
    for cc, g in s["plaquette_cut_scan"].items():
        print(f"    plaquette from trajectory {cc}: {fmt(g['value'], g['error'])}")
    for cst in s["cost"]:
        print(f"    {cst['run']}: {cst['trajectories']} trajectories, {cst['seconds_per_traj']:.3f} s/traj, "
              f"{cst['solves_per_traj']:.1f} solves/traj, {cst['cg_iter_per_traj']:.0f} CG it/traj, "
              f"{cst['cg_iter_per_solve']:.1f} CG it/solve (batch), {cst['cg_iter_replica_per_solve']:.1f} per replica, "
              f"max residual {cst['max_residual']:.2e}")

d, r = res["def"].get("plaquette"), res["ref"].get("plaquette")
if d:
    e = math.hypot(d["error"], E_LONG)
    res["def_minus_long"] = {"value": d["value"] - P_LONG, "error": e}
    print(f"=== def - 0.566053(54) = {fmt(d['value'] - P_LONG, e)} ({(d['value'] - P_LONG) / e:+.2f} sigma); "
          f"resolvable: 2 sigma = {2 * e:.1e}, 3 sigma = {3 * e:.1e}")
if d and r:
    e = math.hypot(d["error"], r["error"])
    res["def_minus_ref_unpaired"] = {"value": d["value"] - r["value"], "error": e}
    print(f"=== def - ref, unpaired (def from {cut}, ref all): {fmt(d['value'] - r['value'], e)} "
          f"({(d['value'] - r['value']) / e:+.2f} sigma)")
pp, dps = [], []
for s in ("a", "b"):
    x, dP = paired(f"def_{s}", f"ref_{s}")
    pp.append(x)
    dps.append(dP)
    t = np.array(x["abs_dP_max_per_traj"])
    print(f"=== paired def_{s} / ref_{s}: {x['trajectories']} trajectories x 16 chains; decisions that differ "
          f"{x['decisions_differ']} of {x['rows']} (first per chain {x['first_differing_trajectory_per_chain']}); "
          f"|dH_def - dH_ref| max at trajectory 0 {x['abs_ddH_max_per_traj'][0]:.2e}, median per trajectory "
          f"{', '.join(f'{v:.1e}' for v in x['abs_ddH_median_per_traj'][:12])}; max |dP| per trajectory "
          f"{', '.join(f'{v:.1e}' for v in t[:12])}")
    for row in x["differing"]:
        print(f"    differs: {row}")
res["paired"] = pp
n = min(dp.shape[0] for dp in dps)
if n:
    m = np.hstack([dp[:n] for dp in dps]).mean(axis=0)
    res["paired_dP"] = {"trajectories": int(n), "value": float(m.mean()), "error": float(m.std(ddof=1) / math.sqrt(m.size))}
    print(f"=== paired plaquette difference def - ref over trajectories 0-{n - 1} (error from the {m.size} chains): "
          f"{fmt(res['paired_dP']['value'], res['paired_dP']['error'])}")
(out / "valdef8_analysis.json").write_text(json.dumps(clean(res), indent=1) + "\n")
print(f"=== analysis written to {out / 'valdef8_analysis.json'}")
sys.exit(1 if bad else 0)
PYEOF
    echo "=== $(date -Is) done: $OUT (exit ${JOB_RC})"
    exit "$JOB_RC" ;;
  valdef16)
    need_gpus 4
    VREF16A="${VREF16A:-$R/neo2_e/output/orex_fermions/neorex16_66842708/o16}"
    VREF16B="${VREF16B:-$R/neo2_e/output/orex_fermions/neorex16_66844411/o16b}"
    m=$(minutes_left 1)
    # the physics, ladder, start and protocol of o16 / o16b (their run_meta.json), without --reference and without
    # any solver or protocol-option flag: the HMC, block and Schur options are the driver's defaults
    v16=("${PHYS0[@]}" --T 16 --L 16 --n-steps 10 --time-slice 8 --space-slice 8 --ladder "$LADDER_FULL" --n-chains 2
         --therm 20 --start-repeat --swap-parity alternating --orex-steps 4,8,16 --option 1 --block-size 12 --margin 5
         --block-tau 1.0 --block-md-steps 3 --block-gauge-substeps 4 --start-config "$START16C" --save-every 25)
    l16=("${N16COMMON[@]}" --n-chains 2 --therm 20 --orex-steps 4,8,16 --save-every 25)  # the neorex16 O-REX runs
    run 0 d16 "$m" "${v16[@]}" --seed 16400
    run 1 d16b "$m" "${v16[@]}" --seed 16401
    run 2 l16 "$m" "${l16[@]}" --seed 16400
    run 3 l16b "$m" "${l16[@]}" --seed 16401
    NAMES=(d16 d16b l16 l16b)
    finish "${NAMES[@]}"
    python - "$OUT" "$VREF16A:$OUT/d16" "$VREF16B:$OUT/d16b" "$VREF16A:$OUT/l16" "$VREF16B:$OUT/l16b" \
      "$OUT/l16:$OUT/d16" "$OUT/l16b:$OUT/d16b" <<'PYEOF' || failed 3
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path("analysis/orex_fermions").resolve()))
from _load import clean, load_attempts, load_history, load_meta  # noqa: E402  (numpy only)

out = Path(sys.argv[1])
KEYS = ("step", "parity", "n_step", "pair", "chain", "up", "c_start", "c_target")
OPTS = ("reference", "fast", "kernel", "md_kernels", "precision", "force_guess", "force_tol", "orex_kernel",
        "orex_precision", "orex_block_lattice", "orex_md_kernels", "schur_lambda_sub", "orex_compact_md", "orex_gauge_box",
        "wgauge_defect_plaquettes", "block_action_guess", "block_tol", "block_force_tol", "schur_difference", "schur_tol",
        "schur_guess")
bad, res = [], {"runs": {}, "pairs": []}
for name in ("d16", "d16b", "l16", "l16b"):
    meta = load_meta(out / name)
    p = meta.get("parameters", {})
    res["runs"][name] = {"options": {k: p.get(k) for k in OPTS}, "defaults": meta.get("run", {}).get("defaults"),
                         "steps_done": meta.get("steps_done")}
    print(f"--- {name}: {json.dumps(res['runs'][name], default=str)}")
    diff = name.startswith("d")
    if p.get("schur_difference") is not diff or p.get("schur_tol") != (1e-5 if diff else 1e-6) or p.get("schur_guess") is diff:
        bad.append(name)
print("=== SCHUR OPTIONS CHECK", "PASS" if not bad else f"FAIL: {bad}")


def ordered(a):
    idx = np.lexsort((a["up"], a["chain"], a["pair"], a["parity"], a["step"]))  # step first, down before up
    return {k: v[idx] for k, v in a.items()}


def quant(x):
    return {q: float(np.quantile(x, v)) for q, v in (("median", 0.5), ("q90", 0.9), ("max", 1.0))} if x.size else None


#  \_(o_o)_/   two runs, one seed: where do they part?
for spec in sys.argv[2:]:
    f, r = spec.split(":")
    A, B = ordered(load_attempts(f)), ordered(load_attempts(r))
    pf, pr = load_meta(f).get("parameters", {}), load_meta(r).get("parameters", {})
    common = np.intersect1d(np.unique(A["step"]), np.unique(B["step"]))
    A = {k: v[np.isin(A["step"], common)] for k, v in A.items()}
    B = {k: v[np.isin(B["step"], common)] for k, v in B.items()}
    pair = {"ref": f, "run": r, "steps": [int(common.min()), int(common.max())] if common.size else None,
            "parameters_that_differ": {k: [pf.get(k), pr.get(k)] for k in sorted(set(pf) | set(pr))
                                       if pf.get(k) != pr.get(k) and k not in ("out", "max_run_minutes", "defaults")}}
    print(f"=== {Path(f).name} -> {Path(r).name}: common steps {pair['steps']}; parameters that differ "
          f"{json.dumps(pair['parameters_that_differ'], default=str)}")
    if A["step"].size != B["step"].size or any(not np.array_equal(A[k], B[k]) for k in KEYS):
        pair["matched"] = False
        print("    attempts do not match row by row: no step-by-step comparison")
        res["pairs"].append(pair)
        continue
    pair["matched"], pair["ladders"] = True, []
    for c in np.unique(A["chain"]):
        a = {k: v[A["chain"] == c] for k, v in A.items()}
        b = {k: v[B["chain"] == c] for k, v in B.items()}
        n2 = a["step"].size // 2
        two = {k: a[k][:2 * n2].reshape(n2, 2) for k in ("step", "parity", "pair", "up")}
        if a["step"].size % 2 or not (np.all(two["up"] == [False, True])
                                      and all(np.all(two[k][:, 0] == two[k][:, 1]) for k in ("step", "parity", "pair"))):
            print(f"    ladder {c}: rows are not up/down pairs; skipped")
            continue
        wa, wb = a["work"].reshape(n2, 2).sum(axis=1), b["work"].reshape(n2, 2).sum(axis=1)
        da, db = a["accepted"].reshape(n2, 2)[:, 0], b["accepted"].reshape(n2, 2)[:, 0]
        k = np.flatnonzero(da != db)
        first = int(k[0]) if k.size else n2  # attempts compared: those before the first differing decision
        rows, K = slice(0, 2 * first), a["n_step"][:2 * first]
        dW = np.abs(a["work"][rows] - b["work"][rows])
        lad = {"ladder": int(c), "attempts": int(n2), "compared": first, "decisions_differ_in_all": int(k.size),
               "max_abs_d_gauge": float(np.abs(a["gauge"][rows] - b["gauge"][rows]).max()) if first else None,
               "max_abs_d_schur_S0": float(np.nanmax(np.abs(a["schur_S0"][rows] - b["schur_S0"][rows]))) if first else None,
               "max_abs_dW_K1": float(dW[K == 1].max()) if np.any(K == 1) else None,
               "abs_dW_replica_K": {str(kk): quant(dW[K == kk]) for kk in sorted(set(K.tolist())) if kk > 1},
               "abs_dW_pair": quant(np.abs(wa[:first] - wb[:first])),
               "same_block_decisions": bool(np.array_equal(a["block_accepted"][rows], b["block_accepted"][rows]))}
        if k.size:
            i = int(k[0])
            lad["first_differing"] = {"step": int(two["step"][i, 0]), "K": int(a["n_step"][2 * i]), "edge": int(two["pair"][i, 0]),
                                      "W_pair_ref": float(wa[i]), "W_pair_run": float(wb[i]), "abs_dW_pair": float(abs(wa[i] - wb[i])),
                                      "accepted_ref": bool(da[i]), "accepted_run": bool(db[i]),
                                      "exp_minus_W_ref": float(np.exp(-wa[i])), "exp_minus_W_run": float(np.exp(-wb[i]))}
        pair["ladders"].append(lad)
        print(f"    ladder {c}: {first} of {n2} attempts before the first differing decision"
              + (f" {lad['first_differing']}" if k.size else " (none differs)")
              + f"; max |d gauge| {lad['max_abs_d_gauge']}, max |d eta^dag eta| {lad['max_abs_d_schur_S0']}, "
              f"max |dW| at K = 1 {lad['max_abs_dW_K1']}; |dW| per replica by K {lad['abs_dW_replica_K']}; "
              f"|dW_pair| {lad['abs_dW_pair']}; same block decisions {lad['same_block_decisions']}")
    try:
        hf, hr = load_history(f), load_history(r)
        n = min(hf["n_steps"], hr["n_steps"])
        part = ((hf["labels"][:n] != hr["labels"][:n]) | (np.abs(hf["plaquette"][:n] - hr["plaquette"][:n]) > 1e-12)).any(axis=1)
        pair["configurations_differ_from_step"] = [int(np.argmax(part[:, c])) if part[:, c].any() else None
                                                  for c in range(part.shape[1])]
        keep = np.broadcast_to((~part)[:, None, :], hf["plaquette"][:n].shape)
        dP = np.abs(hf["plaquette"][:n] - hr["plaquette"][:n])[keep]
        pair["max_abs_dP_while_identical"] = float(dP.max()) if dP.size else None
        print(f"    configurations differ from step (per ladder; None = never in {n} steps) "
              f"{pair['configurations_differ_from_step']}; max |dP| before {pair['max_abs_dP_while_identical']}")
    except (OSError, KeyError, ValueError) as exc:
        print(f"    history: {exc}")
    res["pairs"].append(pair)
(out / "valdef16_steps.json").write_text(json.dumps(clean(res), indent=1, default=str) + "\n")
print(f"=== written {out / 'valdef16_steps.json'}")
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
