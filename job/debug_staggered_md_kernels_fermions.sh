#!/bin/bash
#SBATCH --account=INF26_sft
#SBATCH --job-name=neoqcd-staggered-md-kernels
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

# Runs in a test worktree (override with sbatch --chdir=<worktree>); never in the production
# checkout. reports/ must exist there before sbatch.
#
# The staggered N_f = 4 HMC with the fermion-independent fused MD kernels (main_hmc.py --fermions
# staggered --fast --md-kernels gauge_force,update; doc/fermions.md, section 5e) at the 8^4 point of
# section 5e (beta 5.2, am 0.1, batch 16, tau 1, Omelyan 24 x 4). Measurement only. Lanes, lane k on
# GPU k:
#   lane 0  tests   the unit tests UNITS through job/debug_tests_fermions.sh (CUDA twins on GPU 0); then
#           time    seconds per trajectory without and with the kernels from the same thermalised links
#                   (the cold 8^4 checkpoint of section 5e, trajectory 320) and the same seeds, for every
#                   mass of TIME_MASSES: TIME_TRAJ timed trajectories after TIME_WARMUP, then TIME_INSTR
#                   instrumented ones (bench_fermions.PartTimer: solve / fermion force / gauge force /
#                   update / energy / refresh / other, the device synchronised around every call);
#                   dH of both from the same seed (to rounding); the gauge force per call; then
#           prec    one MD integration from the same (U, P, phi) with both paths, with the solver settings
#                   of the timing (warm start, 1e-10) and with CG from zero at 1e-13: |U' diff|, |P' diff|,
#                   |dH diff| (the kernels' rounding, separated from the solver tolerance); then
#           bitwise main_hmc.py without --md-kernels at this commit against the base commit BASE (a git
#                   archive): staggered reference and --fast on the CPU (2^3 x 4) and --fast on the GPU
#                   (8^4, two trajectories): the observables bitwise and the final links equal.
#   lane 1  run     main_hmc.py --md-kernels gauge_force,update, cold start, seed 1234 (the seed and start
#                   of the cold run of section 5e: its first trajectories must agree to rounding);
#   lane 2  run     the same from the disordered start of section 5e, seed 5678 (as there);
#   lane 3  run     the same, cold start, seed 4321 (independent of section 5e).
# The runs are stopped at TOTAL_SECONDS and resumed by a resubmission. Then `analyse`: per run and
# combined, the Gamma-method plaquette after the cut CUT (60, as section 5e) and 100, acceptance,
# <exp(-dH)>, seconds per trajectory, solves and CG iterations; the first trajectories of the runs
# with the seeds of section 5e against its observables.csv (S5E).
#
# Environment (defaults): UNITS (the units of the touched modules, below; "none" skips the tests),
# BETA (5.2), MASS (0.1), N_STEPS (24), N_GAUGE (4), TIME_MASSES ("0.1 0.05"), TIME_WARMUP (1),
# TIME_TRAJ (3), TIME_INSTR (2), CUT (60), BASE (0c876dd), TOTAL_SECONDS (1560), S5E (the section 5e
# outputs, read only), OUT (output/staggered_md_kernels), LANE0 (the parts of lane 0 after the tests,
# "time prec bitwise"; "none" for none), START_MASS (empty; a mass: lanes 1-3 instead continue the
# three runs of that mass at MASS from their last links, seeds 101-103, runs from-<run>, no reference
# plaquette).
# Usage: sbatch --chdir=$PWD -J ferm-stagk-md job/debug_staggered_md_kernels_fermions.sh

set -uo pipefail

module load profile/deeplrn
module load cineca-ai/
source /leonardo_work/INF26_sft/ecellini/neoqcd/.sunenv/bin/activate
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
mkdir -p reports
export OMP_NUM_THREADS=2

JOB="${SLURM_JOB_ID:-manual}"
UNITS="${UNITS:-test_fermions_staggered* test_fermions_action* test_fermions_fused_hmc* test_fermions_main_hmc*
  test_fermions_rex_kernels test_fermions_fused_hasenbusch test_fermions_snf_staggered test_fermions_main_snf_rex}"
BETA="${BETA:-5.2}"; MASS="${MASS:-0.1}"; N_STEPS="${N_STEPS:-24}"; N_GAUGE="${N_GAUGE:-4}"
TIME_MASSES="${TIME_MASSES:-0.1 0.05}"; TIME_WARMUP="${TIME_WARMUP:-1}"; TIME_TRAJ="${TIME_TRAJ:-3}"
TIME_INSTR="${TIME_INSTR:-2}"; CUT="${CUT:-60}"; BASE="${BASE:-0c876dd}"; LANE0="${LANE0:-time prec bitwise}"
START_MASS="${START_MASS:-}"
TOTAL_SECONDS="${TOTAL_SECONDS:-1560}"
S5E="${S5E:-/leonardo_work/INF26_sft/ecellini/ferm_runs/stag_d5/output/staggered_validation}"
OUT="${OUT:-output/staggered_md_kernels}"
mkdir -p "$OUT"
TAG="b${BETA}_m${MASS}"

echo "=== worktree $PWD commit $(git rev-parse HEAD) ($(git status --porcelain --untracked-files=no | wc -l) modified tracked files)"
echo "=== node $(hostname) job $JOB $(date -Is); 8^4 beta $BETA mass $MASS n_steps $N_STEPS x $N_GAUGE"
NGPU=$(python -c 'import torch; print(max(torch.cuda.device_count(), 1))')
echo "=== python $(python -c 'import sys, torch; print(sys.version.split()[0], "torch", torch.__version__)') GPUs $NGPU"
nvidia-smi -L || true

gpu() { echo $(( $1 % NGPU )); }
left() { local r=$(( TOTAL_SECONDS - SECONDS )); (( r < 10 )) && r=10; echo "$r"; }
note_rc() { echo "=== $2 rc $1 $(date -Is)"; }

# inputs of section 5e, copied once (read only there): thermalised links and the disordered start
LINKS="$OUT/snap8_${TAG}_cold/checkpoint"
DIS="$OUT/start8_${TAG}_disordered/checkpoint"
for pair in "$S5E/s8_${TAG}_cold/checkpoint:$LINKS" "$S5E/start8_${TAG}_disordered/checkpoint:$DIS"; do
  src="${pair%%:*}"; dst="${pair#*:}"
  [[ -f "${src}.json" ]] || continue  # section 5e has no run at this mass
  if [[ ! -f "${dst}.json" ]]; then
    mkdir -p "$(dirname "$dst")" && cp "${src}.pt" "${src}.json" "$(dirname "$dst")/"
  fi
done
[[ -f "${LINKS}.json" ]] && echo "=== links for the timing: $(grep -o '"trajectory": [0-9]*' "${LINKS}.json")"

PY="$OUT/staggered_md_kernels_${JOB}.py"
cat > "$PY" <<'PYEOF'
"""Timing, bitwise comparison and analysis for job/debug_staggered_md_kernels_fermions.sh (parts:
time, compare, analyse; see the job script)."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path.cwd()
for _sub in ("src", "main"):
    if str(ROOT / _sub) not in sys.path:
        sys.path.insert(0, str(ROOT / _sub))

from neoqcd.fermions import fused_hmc  # noqa: E402
from neoqcd.fermions import hmc as hmc_mod  # noqa: E402
from neoqcd.fermions.fast_terms import FastStaggeredHamiltonian  # noqa: E402
from neoqcd.fermions.hmc import HMC, WilsonGaugeAction, random_momenta  # noqa: E402
from neoqcd.fermions.io import load_state, read_observables  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402


def now(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def timed(fn, device, trials=5, target=0.2):
    fn()
    t0 = now(device)
    fn()
    single = max(now(device) - t0, 1e-6)
    k = max(1, int(target / single))
    times = []
    for _ in range(trials):
        t0 = now(device)
        for _ in range(k):
            fn()
        times.append((now(device) - t0) / k)
    return float(np.median(times))


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=1, default=float)


# ---- time ---------------------------------------------------------------------------------------
def make_hmc(args, geo, mass, fused, **solver):
    solver = dict(dict(solver_tol=1e-10, max_iter=5000), **solver)
    ham = FastStaggeredHamiltonian(args.beta, mass, geo, n_gauge_substeps=args.n_gauge, on_unconverged="raise",
                                   **solver)
    if not fused:  # the torch path: the "before" of this measurement
        # @_'-'
        return HMC(geo, ham, tau=1.0, n_steps=args.n_steps, integrator="omelyan")
    fused_hmc.fuse_gauge_force(ham, "cuda", strict=True)
    return fused_hmc.FusedHMC(geo, ham, tau=1.0, n_steps=args.n_steps, integrator="omelyan", target="cuda",
                              strict=True)


def part_time(args, device):
    from bench_fermions import TRAJECTORY_PARTS, PartTimer
    U0, meta, _ = load_state(args.links, device=device)
    geo = Geometry(4, meta["geometry"]["T"], meta["geometry"]["L"], meta["geometry"]["N"])
    print(f"  time: links {args.links} (trajectory {meta['trajectory']}), lattice {geo.lattice}, B {U0.shape[0]}",
          flush=True)
    res = {"links": args.links, "trajectory": meta["trajectory"], "masses": {}}
    gauge_t, gauge_f = WilsonGaugeAction(args.beta, geo), fused_hmc.FusedWilsonGaugeAction(args.beta, geo, target="cuda",
                                                                                         strict=True)
    P = random_momenta(U0.shape, generator=torch.Generator(device=device).manual_seed(5), dtype=U0.dtype,
                       device=device)
    res["gauge_force_ms"] = {"torch": 1e3 * timed(lambda: gauge_t.force(U0), device),
                             "kernel": 1e3 * timed(lambda: gauge_f.force(U0), device),
                             "kernel_kick_move": 1e3 * timed(lambda: gauge_f.force_kick_move(U0, P, 0.01, 0.01), device)}
    print(f"  time: gauge force per call (ms) {res['gauge_force_ms']}", flush=True)
    for mass in args.masses:
        rows = {}
        for variant in ("torch", "fused"):
            hmc = make_hmc(args, geo, mass, variant == "fused")
            ham, fermion = hmc.hamiltonian, hmc.hamiltonian.fermion
            gen = torch.Generator(device=device).manual_seed(args.seed)
            U, dHs, acc, times = U0.clone(), [], [], []
            s0, i0 = fermion.stats["solves"], fermion.stats["cg_iterations"]
            for i in range(args.warmup + args.n_traj):
                if i == args.warmup:
                    s0, i0 = fermion.stats["solves"], fermion.stats["cg_iterations"]
                t0 = now(device)
                U, a, dH, stats = hmc.trajectory(U, gen)
                t = now(device) - t0
                dHs.append(dH.double().cpu().numpy())
                acc.append(a.double().cpu().numpy())
                if i >= args.warmup:
                    times.append(t)
            solves = (fermion.stats["solves"] - s0) / args.n_traj
            cg = (fermion.stats["cg_iterations"] - i0) / args.n_traj
            timer = PartTimer(device)
            try:
                timer.wrap(fermion, "_solve", "solve")
                timer.wrap(fermion, "force", "fermion_force")
                for name in ("force", "force_kick", "force_kick_move"):
                    timer.wrap(ham.gauge, name, "gauge_force")
                timer.wrap(fermion, "refresh", "refresh")
                timer.wrap(ham, "energy_difference", "energy")
                for cls in (hmc_mod._MDState, fused_hmc._FusedMDState):
                    for name in ("move", "flush", "_kick"):
                        timer.wrap(cls, name, "update")
                t0 = now(device)
                for _ in range(args.n_instr):
                    U, _, _, _ = hmc.trajectory(U, gen)
                total = (now(device) - t0) / args.n_instr
            finally:
                timer.restore()
            parts = {k: v / args.n_instr for k, v in timer.seconds.items()}
            parts["other"] = max(0.0, total - sum(v for k, v in parts.items() if k != "other"))
            calls = {k: timer.calls[k] / args.n_instr for k in TRAJECTORY_PARTS}
            rows[variant] = dict(seconds_per_traj=times, mean=float(np.mean(times)), solves_per_traj=solves,
                                 cg_per_solve=cg / max(solves, 1), instrumented_total=total, parts=parts, calls=calls,
                                 dH=np.stack(dHs).tolist(), accepted=np.stack(acc).tolist(),
                                 force_evals=list(stats["force_evals"]),
                                 counts=getattr(hmc, "last_counts", None))
            share = " ".join(f"{k} {parts[k]:.3f} s ({parts[k] / total:.0%}, {calls[k]:g} calls)" for k in TRAJECTORY_PARTS)
            print(f"  time m={mass} {variant}: s/traj {['%.3f' % t for t in times]} (mean {np.mean(times):.3f}), "
                  f"{solves:.0f} solves x {cg / max(solves, 1):.1f} CG; instrumented {total:.3f} s: {share}", flush=True)
            del hmc, ham, fermion
            torch.cuda.empty_cache()
        d = np.abs(np.array(rows["fused"]["dH"]) - np.array(rows["torch"]["dH"]))
        same_acc = bool(np.array_equal(rows["fused"]["accepted"], rows["torch"]["accepted"]))
        speedup = rows["torch"]["mean"] / rows["fused"]["mean"]
        print(f"  time m={mass}: speed-up {speedup:.3f} ({rows['torch']['mean']:.3f} -> {rows['fused']['mean']:.3f} s); "
              f"max |dH(fused) - dH(torch)| per trajectory {['%.1e' % x for x in d.max(axis=1)]} "
              f"(|dH| up to {np.abs(np.array(rows['torch']['dH'])).max():.3f}), same accept decisions {same_acc}",
              flush=True)
        res["masses"][str(mass)] = dict(rows, speedup=speedup, max_dH_difference=d.max(axis=1).tolist(),
                                        same_accept_decisions=same_acc)
    save_json(res, Path(args.out) / f"time_{args.label}.json")


# ---- prec ---------------------------------------------------------------------------------------
PREC_SOLVERS = {"production": {},  # make_hmc's defaults: force solves at 1e-10, warm start
                "from_zero_1e-13": dict(solver_tol=1e-13, action_tol=1e-13, reuse_guess=False)}


def part_prec(args, device):
    """One MD integration from the same (U, P, phi) with the torch and the fused path, for each solver
    setting of PREC_SOLVERS: how far apart the kernels and the torch code end (U', P', dH). With CG from
    zero at a tight tolerance the difference is the rounding of the kernels; with the warm-started solves
    at 1e-10 it includes the solver tolerance (two different but equally converged solves)."""
    U0, meta, _ = load_state(args.links, device=device)
    geo = Geometry(4, meta["geometry"]["T"], meta["geometry"]["L"], meta["geometry"]["N"])
    res = {"links": args.links, "trajectory": meta["trajectory"], "masses": {}}
    for mass in args.masses:
        res["masses"][str(mass)] = {}
        for label, solver in PREC_SOLVERS.items():
            ends = {}
            for variant in ("torch", "fused"):
                hmc = make_hmc(args, geo, mass, variant == "fused", **solver)
                ham = hmc.hamiltonian
                gen = torch.Generator(device=device).manual_seed(args.seed)
                ham.refresh(U0, gen)
                P = random_momenta(U0.shape, generator=gen, dtype=U0.dtype, device=device)
                U1, P1, evals = hmc.integrate(U0, P)
                U1 = hmc_mod.unitarize(U1)
                dH = ham.energy_difference(U0, P, U1, P1)
                ends[variant] = (U1, P1, dH, list(evals), ham.fermion.stats["cg_iterations"])
                del hmc, ham
            (Ut, Pt, dHt, et, ct), (Uf, Pf, dHf, ef, cf) = ends["torch"], ends["fused"]
            r = {"max_U_difference": (Ut - Uf).abs().max().item(), "max_P_difference": (Pt - Pf).abs().max().item(),
                 "max_dH_difference": (dHt - dHf).abs().max().item(), "max_abs_dH": dHt.abs().max().item(),
                 "force_evals": [et, ef], "cg_iterations": [ct, cf]}
            res["masses"][str(mass)][label] = r
            print(f"  prec m={mass} {label}: max |U' diff| {r['max_U_difference']:.1e}, max |P' diff| "
                  f"{r['max_P_difference']:.1e}, max |dH diff| {r['max_dH_difference']:.1e} (|dH| up to "
                  f"{r['max_abs_dH']:.3f}); CG iterations torch {ct} fused {cf}", flush=True)
            del ends
            torch.cuda.empty_cache()
    save_json(res, Path(args.out) / f"prec_{args.label}.json")


# ---- compare (bitwise, defaults)----------------------------------------------------------------
DETERMINISTIC = ("traj", "replica", "therm", "plaquette", "dH", "accepted", "exp_mdH", "solves", "cg_iter",
                 "cg_iter_replica", "max_residual")


def part_compare(args, device):
    import csv
    ok = True
    for old, new in zip(args.old, args.new):
        with open(Path(old) / "observables.csv", newline="") as h:
            a = list(csv.DictReader(h))
        with open(Path(new) / "observables.csv", newline="") as h:
            b = list(csv.DictReader(h))
        same_rows = len(a) == len(b) and all([x[c] for c in DETERMINISTIC] == [y[c] for c in DETERMINISTIC]
                                             for x, y in zip(a, b))
        Ua, Ub = load_state(Path(old) / "checkpoint")[0], load_state(Path(new) / "checkpoint")[0]
        same_links = bool(torch.equal(Ua, Ub))
        print(f"  compare {old} vs {new}: {len(a)} rows, observables bitwise {same_rows}, final links equal "
              f"{same_links}", flush=True)
        ok = ok and same_rows and same_links
    print(f"  compare: {'BITWISE' if ok else 'DIFFERENT'}", flush=True)
    return 0 if ok else 1


# ---- analyse -------------------------------------------------------------------------------------
def per_replica(path, B):
    cols = read_observables(path)
    order = np.lexsort((cols["replica"], cols["traj"]))
    cols = {k: v[order] for k, v in cols.items()}
    n = cols["traj"].size // B
    return {k: v[:n * B].reshape(n, B) for k, v in cols.items()}


def part_analyse(args, device):
    from main_hmc import gamma_summary
    out = {}
    combos = {}
    for spec in args.runs:
        name, path, ref = spec.split(":")
        csv_path = Path(path) / "observables.csv"
        if not csv_path.exists():
            print(f"  analyse {name}: no observables", flush=True)
            continue
        c = per_replica(csv_path, args.batch)
        n = c["traj"].shape[0]
        r = {"n_traj": int(n), "seconds_per_traj": float(c["wall_s"][1:, 0].mean()) if n > 1 else None,
             "solves_per_traj": float(c["solves"][:, 0].mean()), "cg_per_solve":
                 float(c["cg_iter"][:, 0].sum() / max(c["solves"][:, 0].sum(), 1))}
        for cut in sorted({args.cut, 100}):
            if n - cut >= 10:
                r[f"cut{cut}"] = {k: gamma_summary(c[col][cut:], 2.0) for k, col in
                                  (("plaquette", "plaquette"), ("acceptance", "accepted"), ("exp_mdH", "exp_mdH"))}
                r[f"cut{cut}"]["dH_rms"] = float(np.sqrt((c["dH"][cut:] ** 2).mean()))
                combos.setdefault(cut, []).append((name, c["plaquette"][cut:]))
        if ref != "-" and Path(ref).exists():  # the run of section 5e with the same seed and start
            e = per_replica(Path(ref), args.batch)
            m = min(n, e["traj"].shape[0])
            ddH = np.abs(c["dH"][:m] - e["dH"][:m])
            dP = np.abs(c["plaquette"][:m] - e["plaquette"][:m])
            dacc = c["accepted"][:m] != e["accepted"][:m]
            apart = np.nonzero((dP > 1e-8).any(axis=1) | dacc.any(axis=1))[0]
            first = int(apart[0]) if apart.size else m
            r["against_5e"] = {"compared": int(m), "first_apart": first,
                               "max_dH_difference_before": float(ddH[:first].max()) if first else None,
                               "max_plaquette_difference_before": float(dP[:first].max()) if first else None,
                               "dH_difference_per_traj": ddH.max(axis=1)[:12].tolist()}
        out[name] = r
        line = f"  analyse {name}: {n} trajectories, s/traj {r['seconds_per_traj']}, solves/traj " \
               f"{r['solves_per_traj']:.1f}, CG/solve {r['cg_per_solve']:.1f}"
        for cut in sorted({args.cut, 100}):
            if f"cut{cut}" in r:
                s = r[f"cut{cut}"]
                line += (f"\n    cut {cut}: P {s['plaquette']['value']:.5f} +- {s['plaquette']['error']:.5f} (tau_int "
                         f"{s['plaquette']['tau_int']}), acc {s['acceptance']['value']:.3f}, <exp(-dH)> "
                         f"{s['exp_mdH']['value']:.4f} +- {s['exp_mdH']['error']:.4f}, dH rms {s['dH_rms']:.3f}")
        if "against_5e" in r:
            a = r["against_5e"]
            line += (f"\n    against section 5e (same seed and start): identical to rounding up to trajectory "
                     f"{a['first_apart']} of {a['compared']} (max |dH diff| before {a['max_dH_difference_before']}, "
                     f"max |P diff| {a['max_plaquette_difference_before']}); per trajectory "
                     f"{['%.1e' % x for x in a['dH_difference_per_traj']]}")
        print(line, flush=True)
    for cut, items in combos.items():
        for label, chosen in (("all", items), ("5e seeds", [x for x in items if x[0] in ("cold1234", "disordered5678")])):
            if len(chosen) < 2:
                continue
            sums = [gamma_summary(p, 2.0) for _, p in chosen]
            w = np.array([1.0 / s["error"] ** 2 for s in sums])
            val = float(sum(wi * s["value"] for wi, s in zip(w, sums)) / w.sum())
            err = float(1.0 / math.sqrt(w.sum()))
            z = (val - args.ref_value) / math.hypot(err, args.ref_error)
            out[f"combined_{label}_cut{cut}"] = {"value": val, "error": err, "runs": [n for n, _ in chosen],
                                                 "sigma_from_5e": z}
            print(f"  analyse combined ({label}: {[n for n, _ in chosen]}) cut {cut}: P {val:.5f} +- {err:.5f}; "
                  f"section 5e {args.ref_value} +- {args.ref_error}: {z:+.2f} sigma", flush=True)
    save_json(out, Path(args.out) / f"analyse_{args.label}.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("time", "prec", "compare", "analyse"))
    p.add_argument("--out", required=True)
    p.add_argument("--label", default="run")
    p.add_argument("--links", default=None)
    p.add_argument("--beta", type=float, default=5.2)
    p.add_argument("--masses", type=float, nargs="*", default=[0.1])
    p.add_argument("--n-steps", type=int, default=24)
    p.add_argument("--n-gauge", type=int, default=4)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--n-traj", type=int, default=3)
    p.add_argument("--n-instr", type=int, default=2)
    p.add_argument("--seed", type=int, default=91)
    p.add_argument("--old", nargs="*", default=[])
    p.add_argument("--new", nargs="*", default=[])
    p.add_argument("--runs", nargs="*", default=[], help="name:directory:5e observables.csv or -")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--cut", type=int, default=60)
    p.add_argument("--ref-value", type=float, default=0.50211)
    p.add_argument("--ref-error", type=float, default=0.00015)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rc = {"time": part_time, "prec": part_prec, "compare": part_compare,
          "analyse": part_analyse}[args.part](args, device)
    sys.exit(rc or 0)


if __name__ == "__main__":
    main()
PYEOF

run8() {  # run8 <lane> <name> <seed> <start arguments...>: main_hmc.py with the MD kernels (resumed if possible)
  local lane="$1" name="$2" seed="$3"; shift 3
  local dir="$OUT/s8_${TAG}_${name}"
  local resume=()
  [[ -f "$dir/checkpoint.json" ]] && resume=(--resume)
  mkdir -p "$dir"
  CUDA_VISIBLE_DEVICES=$(gpu "$lane") timeout "$(left)" python main/main_hmc.py --device cuda --seed "$seed" \
    --out "$dir" "${resume[@]}" --D 4 --T 8 --L 8 --N 3 --fermions staggered --beta "$BETA" --mass "$MASS" \
    --batch 16 --tau 1.0 --n-steps "$N_STEPS" --n-gauge-substeps "$N_GAUGE" --integrator omelyan "$@" \
    --therm 0 --n-traj 5000 --meas-every 10 --checkpoint-every 10 --fast --md-kernels gauge_force,update \
    >> "$dir/log.txt" 2>&1
  local rc=$?
  (( rc == 124 )) && rc=0  # stopped by the time limit, as intended
  return $rc
}

lane0() {
  local units=()
  set -f; units=($UNITS); set +f  # the globs go to debug_tests_fermions.sh as they are
  if [[ "$UNITS" != "none" ]]; then
    CUDA_VISIBLE_DEVICES=$(gpu 0) NPAR=12 bash job/debug_tests_fermions.sh "${units[@]}"
    note_rc $? "lane 0 tests"
  fi
  local part
  for part in time prec; do
    [[ " $LANE0 " == *" $part "* ]] || continue
    CUDA_VISIBLE_DEVICES=$(gpu 0) timeout "$(left)" python "$PY" "$part" --out "$OUT" --label "${TAG}_${JOB}" \
      --links "$LINKS" --beta "$BETA" --masses $TIME_MASSES --n-steps "$N_STEPS" --n-gauge "$N_GAUGE" \
      --warmup "$TIME_WARMUP" --n-traj "$TIME_TRAJ" --n-instr "$TIME_INSTR"
    note_rc $? "lane 0 $part"
  done
  [[ " $LANE0 " == *" bitwise "* ]] || return 0
  # defaults unchanged: this commit against BASE without --md-kernels, bitwise (new2: the GPU run of
  # this commit twice, a control of the determinism of the GPU path)
  local here="$PWD"
  local old="$here/$OUT/base_${BASE}_${JOB}"
  local small=(--D 4 --T 4 --L 2 --N 3 --beta 5.0 --batch 2 --tau 0.5 --n-steps 3 --n-gauge-substeps 2 --seed 11
               --start hot --quiet --fermions staggered --mass 0.3 --n-traj 3)
  local big=(--D 4 --T 8 --L 8 --N 3 --beta "$BETA" --batch 16 --tau 1.0 --n-steps "$N_STEPS" --n-gauge-substeps
             "$N_GAUGE" --seed 1234 --start cold --quiet --fermions staggered --mass "$MASS" --n-traj 2 --fast)
  mkdir -p "$old" && git archive "$BASE" | tar -x -C "$old"
  local which root stem
  for which in old new new2; do
    root="$here"; [[ "$which" == old ]] && root="$old"
    stem="$here/$OUT/bitwise_${JOB}_${which}"
    if [[ "$which" != new2 ]]; then
      (cd "$root" && python main/main_hmc.py --device cpu "${small[@]}" --out "${stem}_ref")
      (cd "$root" && python main/main_hmc.py --device cpu "${small[@]}" --fast --out "${stem}_fast")
    fi
    (cd "$root" && CUDA_VISIBLE_DEVICES=$(gpu 0) timeout "$(left)" python main/main_hmc.py --device cuda "${big[@]}" \
      --out "${stem}_gpu8")
  done
  local b="$OUT/bitwise_${JOB}"
  python "$PY" compare --out "$OUT" --old "${b}_old_ref" "${b}_old_fast" "${b}_old_gpu8" "${b}_new_gpu8" \
    --new "${b}_new_ref" "${b}_new_fast" "${b}_new_gpu8" "${b}_new2_gpu8"
  note_rc $? "lane 0 bitwise"
}

lane0 > "$OUT/lane0_${JOB}.txt" 2>&1 &
if [[ -z "$START_MASS" ]]; then
  RUNS=("cold1234:$OUT/s8_${TAG}_cold1234:$S5E/s8_${TAG}_cold/observables.csv"
        "disordered5678:$OUT/s8_${TAG}_disordered5678:$S5E/s8_${TAG}_disordered/observables.csv"
        "cold4321:$OUT/s8_${TAG}_cold4321:-")
  REF=()
  { run8 1 cold1234 1234 --start cold; note_rc $? "lane 1 run cold 1234"; } > "$OUT/lane1_${JOB}.txt" 2>&1 &
  { run8 2 disordered5678 5678 --start-config "$DIS"; note_rc $? "lane 2 run disordered 5678"; } \
    > "$OUT/lane2_${JOB}.txt" 2>&1 &
  { run8 3 cold4321 4321 --start cold; note_rc $? "lane 3 run cold 4321"; } > "$OUT/lane3_${JOB}.txt" 2>&1 &
else  # the three runs at START_MASS continued at MASS: their last links, new seeds
  RUNS=()
  REF=(--ref-value nan --ref-error nan)  # no reference plaquette at this mass
  lane=1
  for src in cold1234 disordered5678 cold4321; do
    { run8 "$lane" "from-$src" "$((100 + lane))" --start-config "$OUT/s8_b${BETA}_m${START_MASS}_${src}/checkpoint"
      note_rc $? "lane $lane run from $src"; } > "$OUT/lane${lane}_${JOB}.txt" 2>&1 &
    RUNS+=("from-$src:$OUT/s8_${TAG}_from-$src:-")
    lane=$((lane + 1))
  done
fi
wait

FAILED=0
for lane in 0 1 2 3; do echo "=== lane $lane"; cat "$OUT/lane${lane}_${JOB}.txt"; done
grep -q "rc [1-9]" "$OUT"/lane?_"${JOB}".txt && FAILED=1
for dir in "$OUT"/s8_*; do
  [[ -f "$dir/log.txt" ]] || continue
  echo "=== $dir/log.txt (last 8 lines)"
  tail -n 8 "$dir/log.txt"
done
echo "=== analyse $(date -Is)"
python "$PY" analyse --out "$OUT" --label "${TAG}_${JOB}" --cut "$CUT" --runs "${RUNS[@]}" \
  ${REF[@]+"${REF[@]}"} || FAILED=1
echo "=== done $(date -Is) failed=$FAILED"
exit $FAILED
