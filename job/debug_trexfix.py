"""Debug test of the residual-flow inverse fix (branch trex-inverse-fix): runs of a phase-C style run list side by
side in one debug allocation, one srun per run, each through main/diag_residual_inverse.py (main_pt_obc.py with
the inverse instrumented). Commands, geometry, flags and flows as job/bprod_scheduler.py builds them; cold start,
no equilibration beyond the thermal sweeps. Called by job/debug_trexfix.sh inside the allocation:

    python job/debug_trexfix.py --only trex-res_n6,trex-res_n3,trex-res_n4 --steps 300

Outputs: reports/<campaign>/<run> (run_meta.json, pt_metrics.csv) and reports/<campaign>/logs/<run>.out.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bprod_scheduler as bs  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default="plan/trexfix_test_runs.json")
    parser.add_argument("--only", required=True, help="comma-separated run names, placed on the nodes in this order")
    parser.add_argument("--campaign", default="trexfix_test")
    parser.add_argument("--steps", type=int, default=300, help="measured steps of every run")
    parser.add_argument("--thermal-steps", type=int, default=220)
    parser.add_argument("--margin-minutes", type=float, default=3.0, help="runs stop this long before the job end")
    args = parser.parse_args(argv)
    plan = json.loads((bs.ROOT / args.runs).read_text())
    nodes = bs._job_nodes(False, 0)
    deadline = bs._job_deadline(args.margin_minutes, False, 0.5)
    sargs = argparse.Namespace(campaign=args.campaign, only=args.only, steps=args.steps, dry_run=False,
                               thermal_steps=args.thermal_steps, equil_first=0, equil_inherited=0)
    sched = bs.Scheduler(sargs, plan, nodes, deadline)
    by_name = {r["name"]: r for r in sched.pending}
    order = [by_name[name] for name in args.only.split(",")]
    sched.log(f"nodes {' '.join(nodes)}; runs {', '.join(r['name'] for r in order)}")
    sched.convert_flows()
    procs, free = {}, list(nodes)
    for run in order:
        if len(free) < run["nodes"]:
            raise SystemExit(f"{run['name']} needs {run['nodes']} nodes, {len(free)} left")
        mine, free = free[: run["nodes"]], free[run["nodes"]:]
        minutes = (deadline - time.time()) / 60
        cmd = sched.command(run, mine, None, 0, False, minutes)
        cmd[-1] = cmd[-1].replace("main/main_pt_obc.py", "main/diag_residual_inverse.py")
        p = sched.paths(run)
        p["log"].parent.mkdir(parents=True, exist_ok=True)
        p["out"].mkdir(parents=True, exist_ok=True)
        sched.log(f"start {run['name']} on {','.join(mine)} ({minutes:.1f} min)")
        env = {**os.environ, **run.get("env", {})}  # e.g. DIAG_MAX_ITER for main/diag_residual_inverse.py
        procs[run["name"]] = (subprocess.Popen(cmd, cwd=bs.ROOT, env=env, stdout=open(p["log"], "w"),
                                               stderr=subprocess.STDOUT), p)
    codes = {name: proc.wait() for name, (proc, _) in procs.items()}
    # one line per run, from its run_meta.json
    #   (o<
    #   //\
    #   V_/_
    for name, (_, p) in procs.items():
        meta = p["out"] / "run_meta.json"
        m = json.loads(meta.read_text()) if meta.is_file() else {}
        swap, work, timing = m.get("swap", {}), m.get("work", {}), m.get("timing", {})
        steps = m.get("steps_completed", 0)
        s_step = timing.get("measurement_seconds", float("nan")) / steps if steps else float("nan")
        sched.log(f"{name}: exit {codes[name]}, steps {steps}, {s_step:.3f} s/step, W {work.get('mean', float('nan')):.3f}, "
                  f"A {swap.get('acceptance_mean', float('nan')):.3f}, W per link "
                  f"{[round(w, 3) for w in work.get('link_mean', [])]}, A per link "
                  f"{[round(a, 3) for a in swap.get('link_acceptance', [])]}")
    return max(codes.values()) if codes else 0


if __name__ == "__main__":
    sys.exit(main())
