"""Debug validation of the class-flow inverse fix (branch class-inverse-fix): phase-C class runs side by side in one
debug allocation, one srun per run, each through main/diag_class_run.py (main_pt_obc.py with the graph replays of
the flow layer counted). Geometry, flags, ladders and flows as job/bprod_scheduler.py builds them (the converted
flows of the phase-C job, copied), without the resume checkpoint and the export of the configurations; cold
start, the thermal sweeps, then measured steps until the time limit of the job. Called by job/debug_classfix.sh
(MODE=validate) inside the allocation:

    python job/debug_classfix.py --only class_n4_K6_h1,class_n4_K9_h1,class_n3_K15_h1,class_n4_K15_h1

Outputs: reports/<campaign>/<run> (run_meta.json, pt_metrics.csv, link_work_values.npz), reports/<campaign>/logs,
and reports/<campaign>/summary_<job>.md: s/step (whole run, and after the first WARM steps), the fraction of
inverse replays repeated eagerly, W (mean of the proposed works) and A (accepted / proposed, and the estimate
mean(min(1, exp(-W)))) after the first SKIP steps with blocked errors, against phase C. --summarize redoes the
summary from the outputs (numpy only).
"""
import argparse
import csv
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bprod_scheduler as bs  # noqa: E402

FLOWS = "/leonardo_scratch/large/userexternal/rdionisi/neoqcd/reports/phaseC_30x4/flows"
PHASE_C = os.environ.get("PHASE_C_DIR", "/leonardo_scratch/large/userexternal/rdionisi/neoqcd/reports/phaseC_30x4")
SKIP, WARM, BLOCK = 200, 100, 25  # steps dropped from W and A, from the timing; block length (steps) of the errors


def command(run, nodes, campaign_dir, flows_dir, thermal, minutes, port):
    """job/bprod_scheduler.Scheduler.command for a new run, without --save-resume, --resume-dir and --export-cfgs,
    through main/diag_class_run.py."""
    algo, flow = bs.algorithm_flags(run)
    out = campaign_dir / run["name"]
    argv = [*bs.GEOMETRY, "--thermal-steps", str(thermal), *algo, *[f for f in bs.RUN_FLAGS if f != "--save-resume"],
            "--parameter-ladder", run["ladder"], "--protocol-patch-halfsize", str(run["h"]),
            "--steps", str(run["steps_target"]), "--max-run-minutes", f"{minutes:.1f}",
            "--main-dir", str(bs.ROOT), "--output-dir", str(out)]
    if flow is not None:
        argv += ["--neorex-load-flow", str(flows_dir / f"{run['method']}_K{run['K']}_neorex.pt"), "--neorex-eval-flow"]
    nproc = run["gpus_per_node"]
    node_list = " ".join(nodes)
    torchrun = (f"NODES={shlex.quote(node_list)}; i=0; for n in $NODES; do [ \"$n\" = \"$(hostname -s)\" ] && break; "
                f"i=$((i+1)); done; exec python -m torch.distributed.run --nnodes={len(nodes)} --node_rank=$i "
                f"--nproc_per_node={nproc} --rdzv_id={os.environ.get('SLURM_JOB_ID', 'x')}_{run['name']} "
                f"--rdzv_backend=c10d --rdzv_endpoint={nodes[0]}:{port} main/diag_class_run.py {shlex.join(argv)}")
    return ["srun", f"--nodes={len(nodes)}", f"--ntasks={len(nodes)}", "--ntasks-per-node=1",
            f"--nodelist={','.join(nodes)}", "--cpus-per-task=32", "--gpus-per-node=4", "--mem=0",
            "--kill-on-bad-exit=1", f"--job-name={run['name']}", "bash", "-c", torchrun], out


def blocked(values, block):
    """Mean and blocked standard error of rows of values (steps x samples): blocks of `block` rows."""
    nb = values.shape[0] // block
    if nb < 2:
        return float(values.mean()), float("nan")
    means = values[: nb * block].reshape(nb, -1).mean(axis=1)
    return float(values.mean()), float(means.std(ddof=1) / np.sqrt(nb))


def work_stats(npz_path, skip):
    """W and the acceptance estimate mean(min(1, exp(-W))) over the links, after the first `skip` rows (steps)."""
    data = np.load(npz_path)
    links = sorted((k for k in data.files if re.fullmatch(r"link_\d+", k)), key=lambda k: int(k.split("_")[1]))
    rows = min(data[k].shape[0] for k in links)
    W = np.concatenate([data[k][skip:rows] for k in links], axis=1)  # steps x (links * chains)
    A = np.minimum(1.0, np.exp(-W))
    w, w_err = blocked(W, BLOCK)
    a, a_err = blocked(A, BLOCK)
    per_link = [float(data[k][skip:rows].mean()) for k in links]
    return {"W": w, "W_err": w_err, "A_W": a, "A_W_err": a_err, "steps": int(W.shape[0]), "W_links": per_link}


def eager_counts(log_path):
    """Sum over the ranks of the final DIAG summaries: (inverse calls, eager), (forward calls, eager)."""
    inv, fwd = [0, 0], [0, 0]
    if not log_path.is_file():
        return inv, fwd
    pattern = re.compile(r"DIAG r\d+ final summary: forward calls (\d+) eager (\d+), inverse calls (\d+) eager (\d+)")
    for line in log_path.read_text(errors="replace").splitlines():
        m = pattern.search(line)
        if m:
            fc, fe, ic, ie = map(int, m.groups())
            fwd, inv = [fwd[0] + fc, fwd[1] + fe], [inv[0] + ic, inv[1] + ie]
    return inv, fwd


def timing(out_dir):
    """s/step over the whole run (measurement_seconds / steps) and after the first WARM steps (pt_metrics.csv)."""
    meta = json.loads((out_dir / "run_meta.json").read_text())
    steps = int(meta.get("steps_completed", 0))
    whole = meta["timing"]["measurement_seconds"] / steps if steps else float("nan")
    with open(out_dir / "pt_metrics.csv", newline="") as handle:  # quoted JSON fields: the csv module
        rows = [(float(r["step"]), float(r["elapsed_seconds"])) for r in csv.DictReader(handle)]
    late = [r for r in rows if r[0] >= WARM]
    warm = float("nan")
    if len(late) >= 2:
        warm = (late[-1][1] - late[0][1]) / (late[-1][0] - late[0][0])
    return meta, steps, whole, warm


def summarize(campaign_dir, plan, names, job):
    ref = plan.get("phase_c", {})
    lines = [f"# classfix validation, job {job}\n",
             f"W, A_W = mean(min(1, e^-W)): steps > {SKIP}, errors from blocks of {BLOCK} steps (16 chains x links per "
             f"step); A: accepted / proposed over the whole run (from the cold start). s/step: whole run "
             f"(measurement_seconds / steps) and after step {WARM} (pt_metrics). Phase C (job 65833576): run_meta, and "
             f"W, A_W after its 1000 equilibration steps.\n",
             "| run | steps | s/step whole | s/step >100 | phase C s/step | inverse eager / calls | forward eager / calls "
             "| W | phase C W | dW / err | A | A_W | phase C A | phase C A_W | W per link |",
             "|---|" + "---|" * 14]
    for name in names:
        out = campaign_dir / name
        base = name.replace("_fixedonly", "")
        rc = ref.get(base, {})
        try:
            meta, steps, whole, warm = timing(out)
            ws = work_stats(out / "link_work_values.npz", SKIP)
        except Exception as err:  # noqa: BLE001 - a missing output is reported in its row
            lines.append(f"| {name} | missing: {type(err).__name__}: {err} |" + " |" * 13)
            continue
        inv, fwd = eager_counts(campaign_dir / "logs" / f"{name}.out")
        a = meta.get("swap", {}).get("acceptance_mean", float("nan"))
        pc = Path(PHASE_C) / base / "link_work_values.npz"
        pws = work_stats(pc, 1000) if pc.is_file() else {}
        dw = (ws["W"] - pws["W"]) / np.hypot(ws["W_err"], pws["W_err"]) if pws else float("nan")
        lines.append(
            f"| {name} | {steps} | {whole:.3f} | {warm:.3f} | {rc.get('s_per_step', float('nan')):.3f} | "
            f"{inv[1]} / {inv[0]} ({inv[1] / max(inv[0], 1):.4f}) | {fwd[1]} / {fwd[0]} | "
            f"{ws['W']:.3f} +- {ws['W_err']:.3f} | "
            + (f"{pws['W']:.3f} +- {pws['W_err']:.3f}" if pws else f"{rc.get('W', float('nan')):.3f}")
            + f" | {dw:+.1f} | {a:.3f} | {ws['A_W']:.3f} +- {ws['A_W_err']:.3f} | {rc.get('A', float('nan')):.3f} | "
            + (f"{pws['A_W']:.3f} +- {pws['A_W_err']:.3f}" if pws else "n/a")
            + f" | {[round(w, 3) for w in ws['W_links']]} |")
    # [s0]->[s1]->[s1]->[s2]
    text = "\n".join(lines) + "\n"
    (campaign_dir / f"summary_{job}.md").write_text(text)
    print(text, flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default="plan/classfix_test_runs.json")
    parser.add_argument("--only", required=True, help="comma-separated run names, placed on the nodes in this order")
    parser.add_argument("--campaign", default="classfix_test")
    parser.add_argument("--flows", default=FLOWS, help="converted flows of the phase-C job (copied)")
    parser.add_argument("--thermal-steps", type=int, default=None)
    parser.add_argument("--margin-minutes", type=float, default=3.0, help="runs stop this long before the job end")
    parser.add_argument("--summarize", action="store_true", help="only the summary of existing outputs")
    args = parser.parse_args(argv)
    plan = json.loads((bs.ROOT / args.runs).read_text())
    campaign_dir = bs.ROOT / "reports" / args.campaign
    names = args.only.split(",")
    job = os.environ.get("SLURM_JOB_ID", "offline")
    if args.summarize:
        summarize(campaign_dir, plan, names, job)
        return 0
    by_name = {r["name"]: r for r in plan["runs"]}
    order = [by_name[name] for name in names]
    nodes = bs._job_nodes(False, 0)
    deadline = bs._job_deadline(args.margin_minutes, False, 0.5)
    thermal = int(args.thermal_steps if args.thermal_steps is not None else plan["thermal_steps"])
    flows_dir = campaign_dir / "flows"
    flows_dir.mkdir(parents=True, exist_ok=True)
    (campaign_dir / "logs").mkdir(parents=True, exist_ok=True)
    print(f"[{time.strftime('%H:%M:%S')}] nodes {' '.join(nodes)}; runs {', '.join(names)}", flush=True)
    procs, free, port = {}, list(nodes), 21000 + int(job) % 1000 if job.isdigit() else 21000
    for run in order:
        target = flows_dir / f"{run['method']}_K{run['K']}_neorex.pt"
        if not target.is_file():
            shutil.copy2(Path(args.flows) / target.name, target)
        if len(free) < run["nodes"]:
            raise SystemExit(f"{run['name']} needs {run['nodes']} nodes, {len(free)} left")
        mine, free = free[: run["nodes"]], free[run["nodes"]:]
        minutes = (deadline - time.time()) / 60
        port += 1
        cmd, out = command(run, mine, campaign_dir, flows_dir, thermal, minutes, port)
        out.mkdir(parents=True, exist_ok=True)
        log = campaign_dir / "logs" / f"{run['name']}.out"
        print(f"[{time.strftime('%H:%M:%S')}] start {run['name']} on {','.join(mine)} ({minutes:.1f} min)", flush=True)
        env = {**os.environ, **run.get("env", {})}  # CLASSFIX_FIXED_ONLY for the runs before the fix
        procs[run["name"]] = subprocess.Popen(cmd, cwd=bs.ROOT, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    codes = {name: proc.wait() for name, proc in procs.items()}
    print(f"[{time.strftime('%H:%M:%S')}] exit codes {codes}", flush=True)
    summarize(campaign_dir, plan, names, job)
    return max(codes.values()) if codes else 0


if __name__ == "__main__":
    sys.exit(main())
