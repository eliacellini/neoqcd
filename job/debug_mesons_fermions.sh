#!/bin/bash
#SBATCH --account=INF26_sft
#SBATCH --job-name=neoqcd-mesons-fermions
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

# Pion correlators and the PCAC quark mass, N_f = 2 Wilson, beta 5.6, kappa 0.153 (doc/fermions.md
# section 5i; main/measure_mesons_fermions.py), one A100, on the kept ensembles of ferm_runs/ (read
# only). MODES (default "measure8 measure16"), any of:
#   mutants    six contraction mutants of src/neoqcd/fermions/mesons.py: each in its own copy of src/
#              under $OUT/mutants/<name> (the worktree is not touched), test_fermions_mesons run on it;
#              every mutant must make it fail ("killed"), a surviving one fails this job;
#   measure8   8^4: w8_t1900 = plaq_e fast/{a,b} (32 chains, trajectory 1900) and w8_t606 =
#              production/{a,b} (32 chains, trajectory ~606), N8 point sources each (default 8);
#   measure16  16^4: w16_t301 = orex16_e thermalise16/66380032 hmc/ (16 chains, trajectory 301) and
#              w16_t175 = hmc_traj175/ (the same chains at trajectory 175), N16 sources (default 8).
# Outputs in OUT (default output/mesons/<job id>): w8/ and w16/ (results.json, <ensemble>.npz),
# mutants/. Extra arguments go to the measurement script. Run as the command of
# job/debug_tests_fermions.sh, whose DEADLINE stops the sources in time:
#   sbatch --chdir=$PWD -J ferm-obs-mesons job/debug_tests_fermions.sh test_fermions_mesons \
#       -- env MODES="mutants measure8 measure16" bash job/debug_mesons_fermions.sh

set -uo pipefail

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
OUT="${OUT:-output/mesons/${JOB}}"
MODES="${MODES:-measure8 measure16}"
N8="${N8:-8}"
N16="${N16:-8}"
END="${DEADLINE:-$(( $(date +%s) + 28 * 60 ))}"
RUNS=/leonardo_work/INF26_sft/ecellini/ferm_runs
W8="$RUNS/plaq_e/output/plaquette_8x8_fermions"
W16="$RUNS/orex16_e/output/thermalise16/66380032"
mkdir -p "$OUT"
rc=0

mutant() {  # name, sed expression applied to the copy of mesons.py
  local name="$1" expr="$2" dir="$OUT/mutants/$1"
  mkdir -p "$dir"
  cp -r src "$dir/"
  sed -i "$expr" "$dir/src/neoqcd/fermions/mesons.py"
  if cmp -s src/neoqcd/fermions/mesons.py "$dir/src/neoqcd/fermions/mesons.py"; then
    echo "=== mutant $name: the expression changed nothing (stale pattern)"
    return 2
  fi
  PYTHONPATH="$PWD/$dir/src:$PYTHONPATH" python -m unittest test.test_fermions_mesons > "$dir/test.log" 2>&1
  if (( $? == 0 )); then
    echo "=== mutant $name: SURVIVED"
    return 1
  fi
  echo "=== mutant $name: killed by $(grep -cE '^(FAIL|ERROR):' "$dir/test.log") test(s):" \
       "$(grep -E '^(FAIL|ERROR):' "$dir/test.log" | sed -E 's/^(FAIL|ERROR): //; s/ \(.*\)$//' | tr '\n' ' ')"
}

for mode in $MODES; do
  case "$mode" in
    mutants)
      echo "=== $(date -Is) mutants of mesons.py"
      #    ,_,
      #   (O,O)    six mutants in parallel, each in its own copy of src/,
      #   (   )    watched by the same test file
      #   -"-"-
      pids=()
      mutant a0_sign 's/"A0": g0 @ g5}/"A0": g5 @ g0}/' & pids+=($!)
      mutant a0_dirac_basis 's/g0 = gammas\[0\]/g0 = g5/' & pids+=($!)
      mutant array_time 's/torch.remainder(t_y - torch.arange(T), T)/torch.remainder(t_y + torch.arange(T), T)/' & pids+=($!)
      mutant reversed_index 's/torch.remainder(t_y - torch.arange(T), T)/torch.remainder(torch.arange(T) - t_y, T)/' & pids+=($!)
      mutant no_gamma5_source 's/G2 = gamma_source.to(prop) @ g5/G2 = gamma_source.to(prop)/' & pids+=($!)
      mutant gamma5_sink_order 's/G1 = g5 @ gamma_sink.to(prop)/G1 = gamma_sink.to(prop) @ g5/' & pids+=($!)
      for p in "${pids[@]}"; do wait "$p" || rc=1; done
      ;;
    measure8)
      echo "=== $(date -Is) 8^4 ensembles, $N8 sources"
      python main/measure_mesons_fermions.py \
        --ensemble "w8_t1900=$W8/fast/a/checkpoint,$W8/fast/b/checkpoint" \
        --ensemble "w8_t606=$W8/production/a/checkpoint,$W8/production/b/checkpoint" \
        --n-sources "$N8" --deadline "$END" --device cuda --out "$OUT/w8" "$@" || rc=1
      ;;
    measure16)
      echo "=== $(date -Is) 16^4 ensembles, $N16 sources"
      python main/measure_mesons_fermions.py \
        --ensemble "w16_t301=$W16/hmc/checkpoint" --ensemble "w16_t175=$W16/hmc_traj175/checkpoint" \
        --n-sources "$N16" --deadline "$END" --device cuda --out "$OUT/w16" "$@" || rc=1
      ;;
    *)
      echo "=== unknown mode $mode" >&2
      rc=2
      ;;
  esac
done
echo "=== $(date -Is) done (rc $rc): $OUT"
exit $rc
