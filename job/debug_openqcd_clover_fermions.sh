#!/bin/bash
#SBATCH --account=INF26_sft
#SBATCH --job-name=neoqcd-openqcd-clover
#SBATCH -e reports/errors_%x_%j
#SBATCH -o reports/output_%x_%j
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-node=1
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --chdir=/leonardo_work/INF26_sft/ecellini/neoqcd_test

# Runs in a test worktree (override with sbatch --chdir=<worktree>); reports/ must exist there.
# External reference for the clover HMC (doc/fermions.md, section 5f): openQCD 2.4.3 qcd1 (the
# builds of the 14 November Wilson comparison, used read-only: b4 = 4^4 on 1 rank, b8 = 8^4 on
# 2x2x2x2 ranks) with the traditional SW term (isw 0) at (BETA, KAPPA, CSW): N_f = 2 through one
# full-lattice pseudofermion (ACF_TM1, mu = 0, CGNE), Wilson gauge action, periodic gauge field,
# antiperiodic quarks in time (bc type 3), the inputs of the Wilson comparison with csw changed.
# CPU only (the GPU is requested for the partition). Inputs, logs and .dat files are written to
# OUTQ (default output/openqcd_clover) in the worktree; nothing is written to openqcd_ref. qcd1 is
# started in each run directory with relative log/dat/cnfg paths: it refuses file names longer
# than its NAME_SIZE (absolute paths under ferm_wt are too long).
# Runs: N4 replicas at 4^4 (1 rank each, seeds 1001, 1002, ...) and, if N8 = 1, one 8^4 run on 16
# ranks; every run is cut at TLIM seconds (the .dat file holds one record per trajectory, flushed
# every trajectory: int32 nt, int32 iac, double dH, double avpl with avpl = 3 x our plaquette).
# Environment (defaults): BETA (5.6), KAPPA (0.135), CSW (1.0), N4 (4), N8 (1), NTH4 (200), NTH8
# (100), NSTEP4 (3), NSTEP8 (4), TLIM (1560), OUTQ (output/openqcd_clover). N4 + 16 N8 <= 32 ranks.
# Exit code: 1 if a run ended with a code other than 0 or 124 (the stop at TLIM, the normal end).
# Usage: sbatch --chdir=$PWD -J ferm-clover-oqcd job/debug_openqcd_clover_fermions.sh

set -uo pipefail
unset SLURM_GPUS_PER_NODE SLURM_TRES_PER_TASK
# the MPI of the qcd1 builds; purge first, so that this also runs as the command of another job
# (job/debug_tests_fermions.sh, whose environment has the cineca-ai modules)
module purge >/dev/null 2>&1
module load gcc/12.2.0 openmpi/4.1.6--gcc--12.2.0-cuda-12.2 >/dev/null 2>&1
R=/leonardo_work/INF26_sft/ecellini/openqcd_ref
BETA="${BETA:-5.6}"; KAPPA="${KAPPA:-0.135}"; CSW="${CSW:-1.0}"
N4="${N4:-4}"; N8="${N8:-1}"; NTH4="${NTH4:-200}"; NTH8="${NTH8:-100}"; NSTEP4="${NSTEP4:-3}"; NSTEP8="${NSTEP8:-4}"
TLIM="${TLIM:-1560}"
if [[ -n "${DEADLINE:-}" ]]; then  # under job/debug_tests_fermions.sh: stop 60 s before its deadline
  (( TLIM > DEADLINE - $(date +%s) - 60 )) && TLIM=$(( DEADLINE - $(date +%s) - 60 ))
fi
OUTQ="$PWD/${OUTQ:-output/openqcd_clover}"
mkdir -p "$OUTQ" reports
echo "=== job ${SLURM_JOB_ID:-manual} on $(hostname) $(date -Is): beta $BETA kappa $KAPPA csw $CSW, $N4 x 4^4, $N8 x 8^4"
echo "=== qcd1 builds: $(ls -l $R/b4/main/qcd1 $R/b8/main/qcd1 | awk '{print $6, $7, $8, $9}' | tr '\n' ';')"

write_input() {  # write_input <name> <seed> <nth> <nstep of the fermion level>
  # qcd1 needs dtr_log | dtr_ms | dtr_cnfg, dtr_cnfg | nth and dtr_cnfg | ntr (qcd1.c, read_hmc_parms):
  # dtr_ms = dtr_cnfg = nth, ntr = 500 nth (never reached: every run is stopped by TLIM)
  local name="$1" seed="$2" nth="$3" nstep="$4" d="$OUTQ/$1"
  local ntr=$(( 500 * nth ))
  mkdir -p "$d/log" "$d/dat" "$d/cnfg"
  cat > "$d/$name.in" <<EOF
# openQCD-2.4.3 qcd1: N_f=2 O(a)-improved Wilson quarks, traditional SW term (isw 0, csw $CSW), Wilson
# plaquette action (c0 = 1), periodic gauge field, quarks antiperiodic in time (bc type 3, theta = 0).
# Plain HMC: one full-lattice pseudofermion, S_pf = (phi, (D^dag D)^-1 phi), mu = 0 (ACF_TM1), CGNE.

[Run name]
name         $name

[Log and data directories]
log_dir      log
dat_dir      dat

[Initial configuration]
type         e
cnfg_dir     cnfg

[Configurations]
types        e
cnfg_dir     cnfg

[Random number generator]
level        0
seed         $seed

[Lattice parameters]
beta         $BETA
c0           1.0
kappa        $KAPPA
isw          0
csw          $CSW

[Boundary conditions]
type         3
theta        0.0 0.0 0.0

[HMC parameters]
actions      0 1
npf          1
mu           0.0
nlv          2
tau          1.0

[MD trajectories]
nth          $nth
ntr          $ntr
dtr_log      1
dtr_ms       $nth
dtr_cnfg     $nth

[Level 0]
integrator   OMF4
nstep        1
forces       0

[Level 1]
integrator   OMF4
nstep        $nstep
forces       1

[Action 0]
action       ACG

[Action 1]
action       ACF_TM1
ipf          0
im0          0
imu          0
isp          0

[Force 0]
force        FRG

[Force 1]
force        FRF_TM1
isp          1
ncr          0

[Solver 0]
solver       CGNE
nmx          8192
istop        0
res          1.0e-12

[Solver 1]
solver       CGNE
nmx          8192
istop        0
res          1.0e-10
EOF
}

run() {  # run <name> <build> <ranks>
  local name="$1" build="$2" np="$3" d="$OUTQ/$1"
  echo "=== start $name build=$build np=$np $(date -Is)"
  ( cd "$d" && OMP_NUM_THREADS=1 timeout "$TLIM" srun --gres=none --exact -N 1 -n "$np" -c 1 --mem-per-cpu=3000M \
      --mpi=pmix_v3 --cpu-bind=cores "$R/$build/main/qcd1" -i "$name.in" -noms > "$d/stdout" 2>&1
    rc=$?
    echo "=== end $name rc=$rc $(date -Is)"
    (( rc == 0 || rc == 124 )) )  # 124: stopped at TLIM, the normal end
}

pids=()

tag="b${BETA}_k${KAPPA}_csw${CSW}"
for r in $(seq 1 "$N4"); do
  name="q4_${tag}_r${r}"
  [[ -f "$OUTQ/$name/dat/$name.dat" ]] && name="${name}_${SLURM_JOB_ID:-manual}"  # never overwrite a run
  write_input "$name" $(( 1000 + r )) "$NTH4" "$NSTEP4"
  run "$name" b4 1 &
  pids+=($!)
done
# o---o---o
# |   |   |
# o---o---o
if (( N8 > 0 )); then
  name="q8_${tag}"
  [[ -f "$OUTQ/$name/dat/$name.dat" ]] && name="${name}_${SLURM_JOB_ID:-manual}"
  write_input "$name" 2718 "$NTH8" "$NSTEP8"
  run "$name" b8 16 &
  pids+=($!)
fi
JOB_RC=0
for p in "${pids[@]}"; do wait "$p" || JOB_RC=1; done
echo "=== all done $(date -Is), exit ${JOB_RC}"
for d in "$OUTQ"/q*; do
  [[ -d "$d" ]] || continue
  echo "=== $d: $(grep -c "^Trajectory no" "$d"/log/*.log 2>/dev/null) trajectories logged; last lines of the log"
  tail -n 8 "$d"/log/*.log 2>/dev/null
  tail -n 3 "$d/stdout" 2>/dev/null
done
exit "$JOB_RC"
