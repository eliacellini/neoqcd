#!/bin/bash
#SBATCH --account=INF26_sft
#SBATCH --job-name=neoqcd-tests-fermions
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

# Runs in the test worktree; never in the production checkout. Override the directory with
# sbatch --chdir=<worktree> (command-line options win over the #SBATCH lines; so do -J, --time,
# --cpus-per-task, --gpus-per-node).
# reports/ must exist in that worktree before sbatch (SLURM opens -o/-e before the script runs).

# Unit tests of the fermion code on one debug-QOS GPU node (the CPU tests too: the serial partition
# is not used), optionally followed by one command (a pilot) in the same job, so that one
# 30-minute job packs both. Same environment as the other fermion job scripts (cineca-ai module,
# the production .sunenv, the worktree's src first on PYTHONPATH). Every unit runs in its own
# python -m unittest process; the units run in parallel on the job's CPUs (NPAR, default
# SLURM_CPUS_PER_TASK), OMP_NUM_THREADS=1, and share the job's GPU(s), so the CUDA twins run too.
# For the two-GPU device tests of test_fermions_fused use job/debug_gpu_tests_fermions.sh.
# Arguments: [unit ...] [-- command ...]
#   no unit           the whole fermion suite: one `unittest discover -p <file>` per test/test_fermions*.py,
#                     the slowest files first
#   units             test file stems (test_fermions_ddhmc; a quoted glob such as 'test_fermions_pg*'
#                     gives one unit per file) or dotted unittest names below test/
#                     (test_fermions_pg_loss.SomeTest, test_fermions_pg_loss.SomeTest.test_x);
#                     test/<stem>.py and test.<name> are accepted too; `none` runs no test.
#   -- command ...    run after the tests (whatever their outcome) in the worktree, with the
#                     job's GPU(s), its output in the job log; e.g. -- python main/main_hmc.py ...
#                     or -- bash job/<pilot>.sh (prefix srun / torchrun yourself if needed).
# Deadline: every unit and the command are killed at the job's end minus MARGIN seconds (default
# 90), so the summary is always printed. A unit that times out is killed with SIGABRT (python -X
# faulthandler dumps the stacks of all threads into its log) and shows rc 124; a unit that cannot
# start any more shows "notrun"; the command gets SIGTERM (rc 124). Logs in
# output/tests_fermions/<job id>/<unit>.log; the summary table (by name, then the slowest units,
# skips with their reasons, the tails of failed logs) is printed before the command runs. The job
# exits 1 if a unit failed, timed out or did not run, or the command failed (sacct: FAILED).
# Environment variables pass through (sbatch exports the caller's environment by default), e.g.
# NEOQCD_SLOW=1 for the slow statistical tests; the NEOQCD_* variables are printed in the header.
# Usage: sbatch --chdir=$PWD -J ferm-<tag>-tests job/debug_tests_fermions.sh
#        sbatch --chdir=$PWD -J ferm-<tag>-dd job/debug_tests_fermions.sh test_fermions_ddhmc test_fermions_pg_loss.SomeTest
#        sbatch --chdir=$PWD -J ferm-<tag>-slow --export=ALL,NEOQCD_SLOW=1 job/debug_tests_fermions.sh test_fermions_ddhmc
#        sbatch --chdir=$PWD -J ferm-<tag>-pilot job/debug_tests_fermions.sh test_fermions_pg_loss -- python main/main_pg_fermions.py ...

set -uo pipefail

module load profile/deeplrn
module load cineca-ai/
# The environment lives only in the production checkout: activate it by absolute path, but import
# the package of the test worktree (PYTHONPATH first).
source /leonardo_work/INF26_sft/ecellini/neoqcd/.sunenv/bin/activate
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
mkdir -p reports
export OMP_NUM_THREADS=1

JOB="${SLURM_JOB_ID:-manual}"
NPAR="${NPAR:-${SLURM_CPUS_PER_TASK:-8}}"
MARGIN="${MARGIN:-90}"
# Measured on a debug node (job 65385077, 16 units in parallel, 27/11): 190 s down to 89 s; the
# other files take 70 s or less.
SLOW_FIRST="${SLOW_FIRST:-test_fermions_clover test_fermions_hasenbusch test_fermions_ddhmc test_fermions_rhmc
  test_fermions_nemcmc test_fermions_staggered_hmc test_fermions_hmc_fermions test_fermions_snf_residual
  test_fermions_rex test_fermions_ddhmc_fast test_fermions_hmc test_fermions_snf test_fermions_snf_layer_checks
  test_fermions_rex_distributed}"
LOGDIR="output/tests_fermions/${JOB}"
mkdir -p "$LOGDIR"

echo "=== worktree $PWD commit $(git rev-parse HEAD) ($(git status --porcelain --untracked-files=no | wc -l) modified tracked files)"
echo "=== node $(hostname) cpus ${SLURM_CPUS_PER_TASK:-?} (affinity $(env -u OMP_NUM_THREADS nproc)) parallel units ${NPAR}"
echo "=== python $(python -c 'import sys, torch; print(sys.version.split()[0], "torch", torch.__version__, "cuda devices", torch.cuda.device_count())')"
echo "=== c++: $(command -v c++ || echo none) $(c++ --version 2>/dev/null | head -1)"
echo "=== nvcc: $(command -v nvcc || echo none) $(nvcc --version 2>/dev/null | tail -1)"
echo "=== environment: $(env | grep -E '^(NEOQCD_|CXX=|CUDA_HOME=)' | sort | tr '\n' ' ')"

to_seconds() {  # [D-]HH:MM:SS | MM:SS | SS -> seconds
  local s="$1" d=0 t=0 x
  if [[ "$s" == *-* ]]; then d="${s%%-*}"; s="${s#*-}"; fi
  IFS=: read -r -a parts <<< "$s"
  for x in "${parts[@]}"; do t=$(( t * 60 + 10#$x )); done
  echo $(( d * 86400 + t ))
}
left=$(squeue -h -j "$JOB" -o %L 2>/dev/null)
if [[ "$left" =~ ^[0-9:-]+$ ]]; then left=$(to_seconds "$left"); else left=1800; fi
export DEADLINE=$(( $(date +%s) + left - MARGIN ))
echo "=== time left ${left} s; units and the command are killed at $(date -d "@$DEADLINE" -Is)"

# Units before `--`, the command after it; units are validated before anything runs.
args=() post=()
while (( $# )); do
  if [[ "$1" == "--" ]]; then shift; post=("$@"); break; fi
  args+=("$1"); shift
done
units=()
if (( ${#args[@]} == 0 )); then
  # The slowest files first, so that the last units to start are short ones and the wall time is
  # close to (total CPU time) / NPAR.
  for s in $SLOW_FIRST; do [[ -f "test/$s.py" ]] && units+=("$s"); done
  for f in test/test_fermions*.py; do
    u="$(basename "$f" .py)"
    [[ " ${units[*]} " == *" $u "* ]] || units+=("$u")
  done
elif [[ "${args[*]}" != "none" ]]; then
  for a in "${args[@]}"; do
    a="${a#test/}"; a="${a#test.}"; a="${a%.py}"
    if [[ "$a" == *.* ]]; then
      if [[ ! -f "test/${a%%.*}.py" ]]; then echo "=== no file test/${a%%.*}.py for unit $a" >&2; exit 2; fi
      units+=("$a")
    else
      # (nullglob alone does not drop a word without wildcards: check that each match is a file)
      n0=${#units[@]}
      for f in test/$a.py; do [[ -f "$f" ]] && units+=("$(basename "$f" .py)"); done
      if (( ${#units[@]} == n0 )); then echo "=== no test file matches test/$a.py" >&2; exit 2; fi
    fi
  done
fi

status=0
if (( ${#units[@]} )); then
  echo "=== $(date -Is) ${#units[@]} units, ${NPAR} in parallel -> ${LOGDIR}"
  export LOGDIR
  t_suite=$(date +%s)
  printf '%s\n' "${units[@]}" | xargs -d '\n' -P "$NPAR" -n 1 bash -c '
    u="$1"; t0=$(date +%s); budget=$(( DEADLINE - t0 ))
    if (( budget < 30 )); then echo "notrun 0" > "$LOGDIR/$u.rc"; exit 0; fi
    if [[ "$u" == *.* ]]; then cmd=(python -X faulthandler -m unittest "test.$u" -v)
    else cmd=(python -X faulthandler -m unittest discover -s test -t . -p "$u.py" -v); fi
    timeout -s ABRT -k 20 "$budget" "${cmd[@]}" > "$LOGDIR/$u.log" 2>&1
    echo "$? $(( $(date +%s) - t0 ))" > "$LOGDIR/$u.rc"' _
  echo "=== tests done $(date -Is): wall $(( $(date +%s) - t_suite )) s"

  #    @_'-'    every unit in its own process, none past the deadline
  python - "$LOGDIR" <<'EOF'
import re, sys
from pathlib import Path
logdir = Path(sys.argv[1])
tot = {"ran": 0, "fail": 0, "err": 0, "skip": 0}
rows, bad = [], []
for rc_file in sorted(logdir.glob("*.rc")):
    rc, secs = rc_file.read_text().split()
    log_path = rc_file.with_suffix(".log")
    log = log_path.read_text(errors="replace") if log_path.exists() else ""
    ran = re.findall(r"^Ran (\d+) tests? in", log, re.M)
    res = re.findall(r"^(OK.*|FAILED.*)$", log, re.M)
    n = int(ran[-1]) if ran else 0
    tot["ran"] += n
    for key, word in (("fail", "failures"), ("err", "errors"), ("skip", "skipped")):
        m = re.search(rf"{word}=(\d+)", res[-1]) if res else None
        tot[key] += int(m.group(1)) if m else 0
    result = res[-1] if res else {"124": "TIMEOUT (killed at the deadline)", "notrun": "NOT RUN (deadline)"}.get(rc, "NO RESULT LINE")
    rows.append((rc_file.stem, rc, int(secs), n, result))
    if rc != "0" or not res or not res[-1].startswith("OK"):
        bad.append(rc_file.stem)
print(f"{'unit':52s} {'rc':>6s} {'s':>5s} {'ran':>4s} result")
for name, rc, secs, n, result in rows:
    print(f"{name:52s} {rc:>6s} {secs:5d} {n:4d} {result}")
print("TOTAL", tot, f"units {len(rows)} failed units {len(bad)}")
print("=== slowest units:")
for name, rc, secs, n, result in sorted(rows, key=lambda r: -r[2])[:10]:
    print(f"  {secs:5d} s  {name}")
print("=== skipped tests (reason):")
for log in sorted(logdir.glob("*.log")):
    for line in log.read_text(errors="replace").splitlines():
        if re.search(r"\.\.\. skipped", line):
            print(f"  {log.stem}: {line.strip()}")
for name in bad:
    log = logdir / f"{name}.log"
    print(f"=== FAILED unit {name}: last 150 lines of its log")
    if log.exists():
        print("\n".join(log.read_text(errors="replace").splitlines()[-150:]))
sys.exit(1 if bad else 0)
EOF
  status=$?
  echo "=== TESTS $([[ $status == 0 ]] && echo OK || echo FAILED)"
fi

if (( ${#post[@]} )); then
  budget=$(( DEADLINE - $(date +%s) ))
  echo "=== command $(date -Is) (killed after ${budget} s): ${post[*]}"
  if (( budget < 30 )); then
    echo "=== command NOT RUN (deadline)"; status=1
  else
    timeout -s TERM -k 30 "$budget" "${post[@]}"
    rc=$?
    echo "=== command exit ${rc}$([[ $rc == 124 ]] && echo ' (killed at the deadline)')"
    (( rc == 0 )) || status=1
  fi
fi
echo "=== end $(date -Is)"
exit "$status"
