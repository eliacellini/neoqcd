#!/bin/bash
#SBATCH --account=INF26_sft
#SBATCH --job-name=neoqcd-plaquette-8x8-fermions
#SBATCH -e reports/errors_%x_%j
#SBATCH -o reports/output_%x_%j
#SBATCH --gpus-per-node=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00

# Long plaquette run of N_f = 2 Wilson HMC at the w8f point (8^4, beta 5.6, kappa 0.153; doc/fermions.md,
# 5b), on one A100, in a test worktree (submit with sbatch --chdir=$PWD from it; reports/ must exist).
# Two main/main_hmc.py processes share the GPU, one per thermalised source ensemble (read only):
#   a  SRC_A: the fused w8f run (--kernel cuda, cold start, seed 1234), trajectory 500, 16 replicas;
#   b  SRC_B: the --md-kernels all run of the same point (cold start, seed 1234), trajectory 500.
# Each process runs batch 16 (one chain per source replica), tau 1, 10 x 4 omelyan steps,
# --fast --kernel cuda --md-kernels all, --therm 0, with its own seed (SEED_A, SEED_B), until RUN_SECONDS
# (default 1560 s; the runs are stopped there, rc 124; checkpoints every 50 trajectories) or N_TRAJ.
# VARIANT (solver of the force solves):
#   production  the defaults (last guess, solver tol 1e-10, double): the setting of the earlier 8^4
#               validations (0.56626(14) cold start, trajectories 150-499; 0.56584(14) from SRC_A);
#   fast        --force-guess zero --force-tol 1e-7 --precision mixed (the fastest validated path);
#   rucg        the same with --solver rucg (complex64 CG with complex128 reliable updates) and the force
#               tolerance FORCE_TOL (default 1e-7) (doc/fermions_solver_profile.md, section 9);
#   split       process a: fast at FORCE_TOL (default 1e-5), process b: rucg at FORCE_TOL (the analysis
#               shows each process alone: one check per solver at the loose tolerance).
# Outputs in output/plaquette_8x8_fermions/<VARIANT>[_tol<FORCE_TOL> when set]/{a,b}/ (observables.csv, run_meta.json, checkpoint.*;
# main_hmc's log in <VARIANT>/{a,b}.log). A chain whose checkpoint exists is resumed (--resume), so the
# same command in a new job extends the run (same worktree path, or OUT pointing at the old outputs).
# Then the analysis (neoqcd.obs.Obs, the Gamma method of main_hmc's summary, S = 2): the trajectories
# from CUT on (default 100: the chains start from shared configurations), all chains of both processes
# as replicas of one ensemble: plaquette, acceptance and <exp(-dH)> with Gamma errors and tau_int, rms dH,
# the chi^2 of the chain means around the common mean (chain errors from the common tau_int) and the
# error from the spread of the chain means (the plaquette's autocorrelation has a tail: rho(20) ~ 0.15 in
# the earlier runs), each process alone, and the plaquette for other cuts. With OLD=1 (default) the earlier runs kept in
# ferm_runs/ are analysed the same way (read only). Summary JSON: <VARIANT>/analysis_<job id>.json.
# Exit code: 1 if a chain failed (an exit code other than 0 or 124, the stop at RUN_SECONDS) or the analysis failed.
# Usage: VARIANT=fast sbatch --chdir=$PWD -J ferm-<tag>-fast job/debug_plaquette_8x8_fermions.sh
#        VARIANT=production sbatch --chdir=$PWD -J ferm-<tag>-prod job/debug_plaquette_8x8_fermions.sh
#        ANALYSE_ONLY=1 VARIANT=fast bash job/debug_plaquette_8x8_fermions.sh   (analysis of existing outputs)

set -uo pipefail

if [[ -z "${VIRTUAL_ENV:-}" ]]; then  # standalone; inside debug_tests_fermions.sh the environment is set
  module load profile/deeplrn
  module load cineca-ai/
  source /leonardo_work/INF26_sft/ecellini/neoqcd/.sunenv/bin/activate
  export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
fi
export OMP_NUM_THREADS=1
export NEOQCD_KERNEL_CACHE="${NEOQCD_KERNEL_CACHE:-$HOME/.cache/neoqcd/kernels}"
mkdir -p reports
echo "=== worktree $PWD commit $(git rev-parse HEAD) job ${SLURM_JOB_ID:-manual} $(date -Is)"
nvidia-smi --query-gpu=name,compute_mode,memory.total --format=csv,noheader 2>/dev/null || true

RUNS=/leonardo_work/INF26_sft/ecellini/ferm_runs
SRC_A="${SRC_A:-$RUNS/dd3/output/start_sources/wilson_8x8_b5.6_k0.153_fused}"
SRC_B="${SRC_B:-$RUNS/infra3/output/hmc_fermions/wilson_8x8_b5.6_k0.153_fusedmd}"
VARIANT="${VARIANT:-fast}"
case "$VARIANT" in
  production) EXTRA=(); seeds=(52611 52612) ;;
  fast) EXTRA=(--force-guess zero --force-tol 1e-7 --precision mixed); seeds=(52601 52602) ;;
  rucg) EXTRA=(--force-guess zero --force-tol "${FORCE_TOL:-1e-7}" --precision mixed --solver rucg)
        seeds=(52621 52622) ;;
  split) EXTRA=(--force-guess zero --force-tol "${FORCE_TOL:-1e-5}" --precision mixed)
         EXTRA_B=("${EXTRA[@]}" --solver rucg); seeds=(52631 52632) ;;
  *) echo "unknown VARIANT $VARIANT (production | fast | rucg | split)"; exit 2 ;;
esac
EXTRA_B=(${EXTRA_B[@]+"${EXTRA_B[@]}"})
(( ${#EXTRA_B[@]} )) || EXTRA_B=(${EXTRA[@]+"${EXTRA[@]}"})
SEED_A="${SEED_A:-${seeds[0]}}"
SEED_B="${SEED_B:-${seeds[1]}}"
RUN_SECONDS="${RUN_SECONDS:-1560}"
N_TRAJ="${N_TRAJ:-5000}"
CUT="${CUT:-100}"
out="${OUT:-output/plaquette_8x8_fermions/${VARIANT}${FORCE_TOL:+_tol$FORCE_TOL}}"
mkdir -p "$out"
# --reference: the solver defaults of before 12 December (main_hmc.py module doc, Defaults); the flags given win
COMMON=(--device cuda --reference --D 4 --T 8 --L 8 --N 3 --fermions wilson --beta 5.6 --kappa 0.153 --batch 16
        --tau 1.0 --n-steps 10 --n-gauge-substeps 4 --integrator omelyan --fast --kernel cuda --md-kernels all
        --therm 0 --n-traj "$N_TRAJ" --meas-every 50 --checkpoint-every 50)
echo "=== VARIANT=$VARIANT extra=[${EXTRA[*]:-}] seeds $SEED_A $SEED_B RUN_SECONDS=$RUN_SECONDS N_TRAJ=$N_TRAJ CUT=$CUT out=$out"

chain() {
  # chain <name> <source> <seed>: one main_hmc process, stopped at RUN_SECONDS
  local name=$1 src=$2 seed=$3
  local o="$out/$name"
  local resume=() extra=(${EXTRA[@]+"${EXTRA[@]}"})
  [[ "$name" == b ]] && extra=(${EXTRA_B[@]+"${EXTRA_B[@]}"})
  [[ -f "$o/checkpoint.json" ]] && resume=(--resume)
  echo "=== chain $name start $(date -Is) source $src seed $seed ${resume[*]:-} extra [${extra[*]:-}]"
  timeout -s TERM "$RUN_SECONDS" python main/main_hmc.py "${COMMON[@]}" ${extra[@]+"${extra[@]}"} \
    --start-config "$src" --seed "$seed" --out "$o" ${resume[@]+"${resume[@]}"} >> "$o.log" 2>&1
  local rc=$?
  echo "=== chain $name end $(date -Is) rc=$rc (124 = stopped at RUN_SECONDS)"
  (( rc == 0 || rc == 124 ))  # the stop at RUN_SECONDS is the normal end
}

JOB_RC=0
if [[ "${ANALYSE_ONLY:-0}" != 1 ]]; then
  chain a "$SRC_A" "$SEED_A" &
  pid_a=$!
  chain b "$SRC_B" "$SEED_B" &
  pid_b=$!
  wait "$pid_a" || JOB_RC=1
  wait "$pid_b" || JOB_RC=1
  for name in a b; do
    echo "=== tail of $out/$name.log"
    tail -n 5 "$out/$name.log"
  done
fi

groups=("new_${VARIANT}=${CUT}=$out/a/observables.csv,$out/b/observables.csv")
if [[ "${OLD:-1}" == 1 ]]; then
  fs="$RUNS/freeze_d5/output/force_solves_fermions/66244449"
  groups+=("old_cold_fusedmd=150=$SRC_B/observables.csv"
           "old_from_A_production=0=$fs/production/observables.csv"
           "old_from_A_zero=0=$fs/zero/observables.csv"
           "old_from_A_zero_mixed=0=$fs/zero_mixed/observables.csv"
           "old_from_A_all3_cut50=50=$fs/production/observables.csv,$fs/zero/observables.csv,$fs/zero_mixed/observables.csv")
fi
echo "=== analysis $(date -Is)"
python - "$out/analysis_${SLURM_JOB_ID:-manual}.json" "${groups[@]}" <<'EOF'
import csv
import json
import sys

import numpy as np
from scipy.stats import chi2

from neoqcd.obs import Obs

FIELDS = ("plaquette", "accepted", "exp_mdH", "dH", "wall_s")
SCAN = (0, 50, 100, 200, 300, 500)


def load(path):
    """Columns (n, B) of the complete trajectories 0..n-1 of one observables.csv (a row cut by the stop is skipped)."""
    rows = {}
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        col = {k: i for i, k in enumerate(header)}
        for row in reader:
            if len(row) != len(header):
                continue
            try:
                rows[(int(row[col["traj"]]), int(row[col["replica"]]))] = [float(row[col[k]]) for k in FIELDS]
            except ValueError:
                continue
    B = 1 + max(b for _, b in rows)
    n = 0
    while all((n, b) in rows for b in range(B)):
        n += 1
    data = np.array([[rows[(t, b)] for b in range(B)] for t in range(n)])
    return {k: data[:, :, i] for i, k in enumerate(FIELDS)}


def chains(runs, field, cut):
    return [r[field][cut:, b] for r in runs for b in range(r[field].shape[1]) if r[field].shape[0] - cut >= 5]


def gamma(cs):
    """Gamma method of main_hmc.gamma_summary (neoqcd.obs.Obs, S = 2), chains as replicas of one ensemble."""
    obs = Obs([np.array(c, dtype=np.float64) for c in cs], [f"hmc|r{k}" for k in range(len(cs))])
    obs.gamma_method(S=2.0)
    ens = next(iter(obs.e_tauint))
    return {"value": float(obs.value), "error": float(obs.dvalue), "error_of_error": float(obs.ddvalue),
            "tau_int": float(obs.e_tauint[ens]), "tau_int_error": float(obs.e_dtauint[ens]),
            "window": float(obs.e_windowsize[ens])}


def spread(cs, g):
    """chi^2 of the chain means around the common mean (chain error^2 = 2 tau_int var / n), and the error
    of the mean from the spread of the chain means (main_hmc.robust_summary, "replica_means")."""
    m = np.array([c.mean() for c in cs])
    e = np.array([c.std(ddof=1) * np.sqrt(2.0 * g["tau_int"] / c.size) for c in cs])
    x2 = float(np.sum(((m - g["value"]) / e) ** 2))
    dof = len(cs) - 1
    return {"chi2": x2, "dof": dof, "p": float(chi2.sf(x2, dof)), "chain_means_min": float(m.min()),
            "chain_means_max": float(m.max()), "chain_error_median": float(np.median(e)),
            "error_from_chain_means": float(m.std(ddof=1) / np.sqrt(m.size))}


def fmt(g):
    return f"{g['value']:.6f}({g['error']:.6f}) tau_int {g['tau_int']:.2f}({g['tau_int_error']:.2f}) W {g['window']:.0f}"


# [s0]->[s1]->[s1]->[s2]   each chain one replica of the ensemble
result = {}
for spec in sys.argv[2:]:
    label, cut, paths = spec.split("=", 2)
    cut = int(cut)
    try:
        runs = [load(p) for p in paths.split(",")]
    except (OSError, ValueError, StopIteration) as exc:
        print(f"--- {label}: cannot read ({exc.__class__.__name__}: {exc})")
        continue
    lengths = [r["plaquette"].shape[0] for r in runs]
    cs = chains(runs, "plaquette", cut)
    if not cs:
        print(f"--- {label}: no chain longer than the cut {cut} (lengths {lengths})")
        continue
    res = {"cut": cut, "paths": paths.split(","), "trajectories_per_run": lengths, "chains": len(cs),
           "measurements": int(sum(c.size for c in cs))}
    g = gamma(cs)
    res["plaquette"] = g
    res["spread"] = spread(cs, g)
    res["acceptance"] = gamma(chains(runs, "accepted", cut))
    res["exp_minus_dH"] = gamma(chains(runs, "exp_mdH", cut))
    dh = np.concatenate(chains(runs, "dH", cut))
    res["dH_rms"] = float(np.sqrt(np.mean(dh ** 2)))
    res["seconds_per_traj"] = [float(r["wall_s"][1:, 0].mean()) if r["wall_s"].shape[0] > 1 else None for r in runs]
    res["per_run"] = [gamma(chains([r], "plaquette", cut)) for r in runs] if len(runs) > 1 else []
    res["cut_scan"] = {str(c): gamma(chains(runs, "plaquette", c)) for c in SCAN
                       if c != cut and min(lengths) - c >= 50}
    result[label] = res
    s = res["spread"]
    print(f"--- {label}: cut {cut}, runs of {lengths} trajectories, {res['chains']} chains, "
          f"{res['measurements']} measurements")
    print(f"    plaquette {fmt(g)}")
    print(f"    acceptance {fmt(res['acceptance'])}")
    print(f"    <exp(-dH)> {fmt(res['exp_minus_dH'])}  rms dH {res['dH_rms']:.4f}")
    print(f"    chain means: chi2 {s['chi2']:.1f} / dof {s['dof']} (p {s['p']:.3f}), range "
          f"{s['chain_means_min']:.5f} .. {s['chain_means_max']:.5f}, median chain error {s['chain_error_median']:.5f}; "
          f"error from the chain means {s['error_from_chain_means']:.6f}")
    print(f"    s/traj per run: {', '.join(f'{x:.3f}' for x in res['seconds_per_traj'] if x is not None)}")
    for k, gr in enumerate(res["per_run"]):
        print(f"    run {k} alone: {fmt(gr)}")
    for c, gc in res["cut_scan"].items():
        print(f"    cut {c}: {fmt(gc)}")
json.dump(result, open(sys.argv[1], "w"), indent=1)
print(f"=== analysis written to {sys.argv[1]}")
EOF
rc=$?
(( rc == 0 )) || JOB_RC=1
echo "=== all done rc=$rc (job exit ${JOB_RC}) $(date -Is)"
exit "$JOB_RC"
