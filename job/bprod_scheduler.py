"""Run the main_pt_obc.py runs of a large job in turns over its nodes (plan/phaseC_30x4_bprod.md).

It runs inside the allocation (job/bprod_phaseC.sh). Every run gets whole nodes: one `srun` step per run,
one torchrun rendezvous per run. When a run ends, its nodes take the pending run with the most node-hours
that fits (list scheduling, the order of plan/phaseC_30x4_bprod.py).

Topology: the first run on a set of nodes starts from cold links and equilibrates for `equil_first` steps
(`equil_first_rex` for REX); a later run starts from the configurations exported by the run that ended on
its nodes (--init-cfgs-from; any other export if those nodes have none, e.g. in a later job of the campaign)
and equilibrates for `equil_inherited` steps. Only exports of runs that went past their own equilibration
are used. The steps of a run are its equilibration plus its measured steps; the
equilibration is written to <run>/bprod_run.json for the analysis.

Nodes are paid for the whole job: once every run of the list has started, nodes that free up continue runs
that have completed (`<run>_ext<k>`: from the configurations the run ended with, no equilibration, new random
numbers, until the deadline; the measurements follow those of <run>). Priority where the error on tau_int
stays largest: REX first (the reference of every gain), then the lowest predicted acceptance (slowest transport,
longest tau).

Run lists with chains (plan/scaling_grid_30x4.py): a run with `chain` and `order` starts only after the run
before it in its chain has ended, on the nodes it freed, from its export (equil_inherited); the first run of a
chain starts from cold (equil_first) and never from another chain's export. A run may carry its own defect
(`geometry`) and NEO-REX field (`field`). `until_deadline` runs go on until the deadline: from an export of an
earlier campaign (`init_from`, relative to $SCRATCH/neoqcd_bprod), or as the resume of a stopped run of another
campaign (`resume_campaign`, in its own output directory; `fallback` if it has no resume checkpoint). Plan keys:
"priority": "hours" (longest first; for a run of a chain, the rest of its chain), "start_only_if_fits" (a run
starts only if its predicted time fits before the deadline), "extensions": false. A run that fails is tried
once more on other nodes (`<run>_r2`).

Jobs in sequence on one campaign (scaling grid: A, then B): a run of A in the list of B carries `leftover`;
B skips it if A completed it (or its retry `<run>_r2`), resumes it if A stopped it at the deadline, starts it
otherwise, and its chain goes on from the last export A left. A run whose `init_from` export is missing is not
started (its `fallback`, if any, instead). A dry run takes the leftovers as done.

Each run stops by itself before the end of the job (--max-run-minutes) and keeps a resume checkpoint
(--save-resume). Run again with the same --campaign: finished runs are skipped, stopped ones continue with
--resume, the others start as above. The resume checkpoint of a run that completed all its steps is removed
(its final configurations stay in its export).

Usage (inside the allocation):
  python job/bprod_scheduler.py [--runs plan/phaseC_30x4_bprod_runs.json] [--campaign phaseC_30x4]
      [--margin-minutes 40] [--only NAME,...] [--steps N] [--equil-first N] [--equil-inherited N]
      [--thermal-steps N] [--rehearsal] [--dry-run]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = "/leonardo/pub/userexternal/ecellini/neoqcd_fields/30x4_Ld3_b6p4"
FIELD = {"res": f"{FIELDS}/residual_pg65314649/cnf_checkpoint.pt", "class": f"{FIELDS}/class_pg65314647/cnf_checkpoint.pt"}
DEFECT = {"defect_size": 3, "time_slice": 15, "space_slice": 13}  # phase C; a run of the list may carry its own


def geometry(run: dict) -> list:
    g = {**DEFECT, **run.get("geometry", {})}
    return ["--D", "4", "--T", "30", "--L", "30", "--N", "3", "--beta", "6.4", "--defect-size", str(g["defect_size"]),
            "--time-slice", str(g["time_slice"]), "--space-slice", str(g["space_slice"]), "--parameter-min", "0",
            "--parameter-max", "1", "--batch-size", "16", "--orsteps", "4"]


def procs_per_node(n_rep: int, nodes: int) -> list:
    """One replica per GPU, spread evenly over the nodes: n3 -> [3], n6 -> [3, 3], n11 -> [4, 4, 3]."""
    base, extra = divmod(int(n_rep), int(nodes))
    return [base + (i < extra) for i in range(int(nodes))]
RUN_FLAGS = ["--fused-kernels", "--cuda-graphs", "--protocol-box", "--periodic-translation",
             "--protocol-symmetric-updates", "--save-link-work-values", "--topology-every", "10",
             "--cooling-steps", "60", "--topology-replicas", "top", "--no-cfg-cache", "--save-resume"]
FLOW_FLAGS = {
    "res": ["--nf-layer-type", "residual", "--hyper-hidden-dim", "16", "--hyper-depth", "2", "--residual-n-pt", "1",
            "--residual-mask-mod", "4", "--residual-mode", "class", "--residual-quadratic", "--residual-include-imag",
            "--residual-coeff-max", "0", "--residual-eta-mode", "hyper"],
    "class": ["--nf-layer-type", "smearing", "--use-hyper-smearing", "--hyper-smearing-mode", "class",
              "--hyper-hidden-dim", "16", "--hyper-depth", "2", "--hyper-scale-by-delta",
              "--hyper-no-normalize-by-nstep", "--hyper-rho-eps", "0", "--hyper-rho-max", "0"],
}
MIN_START_HOURS = 1.0   # a run that cannot finish starts only with at least this much time left


def algorithm_flags(run: dict) -> tuple[list, str | None]:
    """main_pt_obc flags of the method, and the flow it needs (res, class or None)."""
    method, K = run["method"], run["K"]
    if method == "rex":  # O-REX with one step: no interior point, the exact REX swap with the box-local action
        return ["--algorithm", "orex", "--orex-protocol-steps", "1", "--orex-mcmc-steps-per-step", "1"], None
    if method == "orex":
        return ["--algorithm", "orex", "--orex-protocol-steps", str(K), "--orex-mcmc-steps-per-step", "1"], None
    if method in FLOW_FLAGS:
        return (["--algorithm", "neorex", *FLOW_FLAGS[method], "--neorex-protocol-steps", str(K),
                 "--neorex-heatbath-steps-per-step", "1"], method)
    if method.startswith("trex-"):
        flow = method[len("trex-"):]
        return ["--algorithm", "trex", *FLOW_FLAGS[flow], "--neorex-protocol-steps", str(K)], flow
    raise ValueError(f"unknown method {method}")


def flow_path(campaign_dir: Path, run: dict) -> Path:
    ld = f"_Ld{run['geometry']['defect_size']}" if "geometry" in run else ""
    return campaign_dir / "flows" / f"{run['method']}{ld}_K{run['K']}_neorex.pt"


class Scheduler:
    def __init__(self, args, plan: dict, nodes: list, deadline: float):
        self.args, self.plan, self.deadline = args, plan, deadline
        self.campaign_dir = (ROOT / "reports" / args.campaign).resolve()
        scratch = Path(os.environ.get("SCRATCH", str(self.campaign_dir)))
        self.scratch_dir = scratch / "neoqcd_bprod" / args.campaign
        self.free = list(nodes)            # most recently freed last
        self.bad: set = set()
        self.failures: dict = {}           # node -> failed runs on it
        self.export_of: dict = {}          # node -> equilibrated export left by the last run on it
        self.pool: list = []               # every equilibrated export, oldest first (earlier jobs included)
        self.running: dict = {}            # name -> record
        self.extendable: list = []         # completed runs of the list (run, export), for extensions
        self.extensions: dict = {}         # run name -> extensions started in this job
        self.too_late: list = []           # runs of the list that had no time left to start
        self.records: dict = {}
        self.chain_runs: dict = {}         # chain -> its runs in order
        self.chain_export: dict = {}       # chain -> export of its last run past its equilibration
        self.chain_busy: set = set()       # chains with a run on nodes
        self.chain_started: set = set()    # chains whose first run has started: their next runs go first
        self.chain_nodes: dict = {}        # chain -> nodes of its last run
        self.retried: set = set()
        self.sim_now = 0.0
        self.port = 21000
        self.job = os.environ.get("SLURM_JOB_ID", "dry")
        only = set(args.only.split(",")) if args.only else None
        self.pending = [r for r in plan["runs"] if (only is None or r["name"] in only)
                        and not (args.dry_run and r.get("leftover"))]
        for i, r in enumerate(self.pending):
            if args.rehearsal:  # tests: no exports or resumes of other campaigns, no runs until the deadline
                r = {k: v for k, v in r.items() if k not in ("init_from", "resume_campaign", "until_deadline",
                                                             "fallback", "equil", "thermal")}
                self.pending[i] = r
            if args.steps:
                r["steps_target"] = int(args.steps)
        for r in self.pending:
            if r.get("chain"):
                self.chain_runs.setdefault(r["chain"], []).append(r)
        for runs in self.chain_runs.values():
            runs.sort(key=lambda r: r["order"])
        self.pending.sort(key=self.priority, reverse=True)
        if not args.dry_run:
            self.pool = self.earlier_exports()

    def earlier_exports(self) -> list:
        """Exports left by earlier jobs of the campaign by runs past their equilibration, oldest first."""
        found = []
        for done in self.scratch_dir.glob("exports/*/DONE"):
            out = self.campaign_dir / done.parent.name
            try:
                equil = json.loads((out / "bprod_run.json").read_text())["equil_steps"]
                steps = json.loads((out / "run_meta.json").read_text()).get("steps_completed", 0)
            except (OSError, ValueError, KeyError):
                continue
            if steps >= equil:
                found.append((done.stat().st_mtime, str(done.parent)))
        return [path for _, path in sorted(found)]

    # ------------------------------------------------------------------ helpers
    def now(self) -> float:
        return self.sim_now if self.args.dry_run else time.time()

    def log(self, message: str) -> None:
        stamp = dt.datetime.fromtimestamp(time.time()).strftime("%H:%M:%S")
        print(f"[{stamp}] {message}", flush=True)

    def priority(self, run: dict) -> float:
        """Order of the list: runs until the deadline first; then hours ("priority": "hours"; for a run of a chain,
        the rest of its chain) or node-hours (phase C)."""
        if run.get("until_deadline"):
            return math.inf
        later = [r for r in self.chain_runs[run["chain"]] if r["order"] >= run["order"]] if run.get("chain") else [run]
        hours = sum(self.hours(r, self.equil(r, None if r is later[0] and not self.inherits(r) else "export"))
                    for r in later)
        return hours if self.plan.get("priority") == "hours" else hours * run["nodes"]

    def inherits(self, run: dict) -> bool:
        return bool(run.get("chain")) and run is not self.chain_runs[run["chain"]][0]

    def eligible(self, run: dict) -> bool:
        """A run of a chain starts once every earlier run of its chain has ended (or was dropped)."""
        chain = run.get("chain")
        if not chain:
            return True
        return chain not in self.chain_busy and all(r["order"] >= run["order"] for r in self.pending
                                                    if r.get("chain") == chain)

    def external(self, path: str) -> str:
        """A directory of another campaign: absolute, or relative to $SCRATCH/neoqcd_bprod."""
        return path if os.path.isabs(path) else str(self.scratch_dir.parent / path)

    def equil(self, run: dict, init) -> int:
        if "equil" in run:
            return int(run["equil"])
        if init is not None:
            return int(self.args.equil_inherited if self.args.equil_inherited is not None else self.plan["equil_inherited"])
        if self.args.equil_first is not None:
            return int(self.args.equil_first)
        return int(self.plan["equil_first_rex"] if run["method"] == "rex" else self.plan["equil_first"])

    def hours(self, run: dict, equil: int) -> float:
        thermal = int(self.args.thermal_steps if self.args.thermal_steps is not None else self.plan["thermal_steps"])
        return ((equil + run["steps_target"]) * run["s_per_step"] + thermal * 0.8) / 3600

    def paths(self, run: dict) -> dict:
        name = run["name"]
        if run.get("resume_campaign"):  # a stopped run of another campaign continues in its own directories
            other = run["resume_campaign"]
            return {"out": self.campaign_dir.parent / other / name, "resume": self.scratch_dir.parent / other / "resume" / name,
                    "export": self.scratch_dir / "exports" / name, "log": self.campaign_dir / "logs" / f"{name}.out",
                    "meta": self.campaign_dir / name / "bprod_run.json"}
        return {"out": self.campaign_dir / name, "resume": self.scratch_dir / "resume" / name,
                "export": self.scratch_dir / "exports" / name, "log": self.campaign_dir / "logs" / f"{name}.out",
                "meta": self.campaign_dir / name / "bprod_run.json"}

    def status(self, run: dict) -> tuple[str, dict]:
        """done, stopped (resume checkpoint, steps left) or new; a run that an earlier job completed as its retry
        (<run>_r2) is done. For a done run, saved["export"] is the export it left."""
        state, saved = self.state_of(run)
        if state != "done" and not run.get("retry_of"):
            retry = dict(run, name=f"{run['name']}_r2", retry_of=run["name"])
            if self.state_of(retry)[0] == "done":
                return "done", {"export": str(self.paths(retry)["export"])}
        if state == "done":
            saved = {**saved, "export": str(self.paths(run)["export"])}
        return state, saved

    def state_of(self, run: dict) -> tuple[str, dict]:
        p = self.paths(run)
        saved = json.loads(p["meta"].read_text()) if p["meta"].is_file() else None
        if saved is None:
            return "new", {}
        meta = p["out"] / "run_meta.json"
        if meta.is_file():
            done = json.loads(meta.read_text()).get("steps_completed", 0)
            if done >= saved["steps_total"]:
                return "done", saved
        if (p["resume"] / "latest.json").is_file():
            return "stopped", saved
        return "new", {}

    # ------------------------------------------------------------------ launching
    def choose(self, run: dict) -> tuple[list, str | None]:
        """Nodes for the run (most recently freed first) and the export it starts from."""
        usable = [n for n in reversed(self.free) if n not in self.bad]
        if run.get("avoid"):  # a run tried again: the nodes it failed on last
            usable = [n for n in usable if n not in run["avoid"]] + [n for n in usable if n in run["avoid"]]
        elif run.get("chain") in self.chain_nodes:  # the next run of a chain: the nodes of the one before it
            last = self.chain_nodes[run["chain"]]
            usable = [n for n in usable if n in last] + [n for n in usable if n not in last]
        nodes = usable[: run["nodes"]]
        if run.get("chain"):  # the export of the run before it in the chain; the first run starts cold
            return nodes, (self.chain_export.get(run["chain"]) if self.inherits(run) else None)
        if run.get("init_from"):
            return nodes, self.external(run["init_from"])
        init = None
        for n in nodes:
            if n in self.export_of:
                init = self.export_of[n]
                break
        if init is None and self.pool:
            init = self.pool[-1]   # nodes without an export of their own (in a later job: every node at first)
        return nodes, init

    def command(self, run: dict, nodes: list, init, equil: int, resume: bool, minutes: float,
                extension: bool = False) -> list:
        p = self.paths(run)
        algo, flow = algorithm_flags(run)
        h = 1 if run["h"] is None else run["h"]
        thermal = int(self.args.thermal_steps if self.args.thermal_steps is not None else self.plan["thermal_steps"])
        thermal = int(run.get("thermal", thermal))
        if extension:  # the chains continue: no sweeps without swaps, no resume checkpoint, until the deadline
            thermal, flags, keep = 0, [f for f in RUN_FLAGS if f != "--save-resume"], []
        elif run.get("until_deadline") and not resume:  # no resume checkpoint (7.5 GB per rung): the export stays
            flags, keep = [f for f in RUN_FLAGS if f != "--save-resume"], []
        else:
            flags, keep = RUN_FLAGS, ["--resume-dir", str(p["resume"])]
        argv = [*geometry(run), "--thermal-steps", str(thermal), *algo, *flags,
                "--parameter-ladder", run["ladder"], "--protocol-patch-halfsize", str(h),
                "--steps", str(equil + run["steps_target"]), "--max-run-minutes", f"{minutes:.1f}",
                *keep, "--export-cfgs", str(p["export"]),
                "--main-dir", str(ROOT), "--output-dir", str(p["out"])]
        if flow is not None:
            argv += ["--neorex-load-flow", str(flow_path(self.campaign_dir, run)), "--neorex-eval-flow"]
        if resume:
            argv.append("--resume")
        elif init is not None:
            argv += ["--init-cfgs-from", str(init)]
        self.port += 1
        procs = " ".join(str(k) for k in procs_per_node(run["n_rep"], len(nodes)))
        node_list = " ".join(nodes)
        torchrun = (f"NODES={shlex.quote(node_list)}; i=0; for n in $NODES; do [ \"$n\" = \"$(hostname -s)\" ] && break; "
                    f"i=$((i+1)); done; set -- {procs}; shift $i; "
                    f"exec python -m torch.distributed.run --nnodes={len(nodes)} --node_rank=$i "
                    f"--nproc_per_node=$1 --rdzv_id={self.job}_{run['name']} --rdzv_backend=c10d "
                    f"--rdzv_endpoint={nodes[0]}:{self.port} main/main_pt_obc.py {shlex.join(argv)}")
        return ["srun", f"--nodes={len(nodes)}", f"--ntasks={len(nodes)}", "--ntasks-per-node=1",
                f"--nodelist={','.join(nodes)}", "--cpus-per-task=32", "--gpus-per-node=4", "--mem=0",
                "--kill-on-bad-exit=1", f"--job-name={run['name']}", "bash", "-c", torchrun]

    def convert_flows(self) -> None:
        """The finite layer of every NEO-REX/TREX (method, K), once per campaign."""
        jobs = {}
        for run in self.pending:
            algo, flow = algorithm_flags(run)
            target = flow_path(self.campaign_dir, run)
            if flow is None or target.is_file() or target in jobs:
                continue
            if not self.args.dry_run:
                target.parent.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, "main/convert_cnf_to_smearing_flow.py", "neorex", run.get("field") or FIELD[flow],
                   str(target), "--", *geometry(run), *algo]
            self.log(f"convert {target.name}")
            jobs[target] = None
            if not self.args.dry_run:
                jobs[target] = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        for target, proc in jobs.items():
            if proc is None:
                continue
            _, err = proc.communicate()
            if proc.returncode != 0:
                raise RuntimeError(f"conversion of {target.name} failed:\n{err.decode()[-2000:]}")

    def launch(self, run: dict) -> bool:
        if run.get("resume_campaign"):
            p = self.paths(run)
            if self.args.dry_run or (p["resume"] / "latest.json").is_file():
                return self.start(run, resume=True)
            fallback = {k: v for k, v in run.items() if k not in ("resume_campaign", "fallback")}
            fallback.update(run.get("fallback", {}))
            self.log(f"{run['name']}: no resume checkpoint in {p['resume']}, starts as {fallback['name']}")
            run = fallback
        if run.get("init_from") and not self.args.dry_run \
                and not (Path(self.external(run["init_from"])) / "DONE").is_file():
            self.log(f"{run['name']}: no export in {self.external(run['init_from'])}, not started")
            self.skipped = getattr(self, "skipped", []) + [run["name"]]
            return True   # handled: off the list
        return self.start(run)

    def start(self, run: dict, resume: bool = False) -> bool:
        state, saved = ("stopped", {"equil_steps": 0}) if resume else self.status(run)
        if state == "done":
            self.log(f"skip {run['name']}: done")
            if run.get("chain") and (Path(saved["export"]) / "DONE").is_file():
                self.chain_export[run["chain"]] = saved["export"]
                self.chain_started.add(run["chain"])
            return True
        nodes, init = self.choose(run)
        resume = state == "stopped"
        equil = saved["equil_steps"] if resume else self.equil(run, init)
        left_h = (self.deadline - self.now()) / 3600
        need_h = left_h if run.get("until_deadline") else self.hours(run, equil)
        fits = need_h <= left_h if self.plan.get("start_only_if_fits") else left_h >= min(need_h, MIN_START_HOURS)
        if not fits:
            self.too_late.append(run["name"])
            return False
        minutes = left_h * 60
        p = self.paths(run)
        if not self.args.dry_run:
            p["out"].mkdir(parents=True, exist_ok=True)
            p["log"].parent.mkdir(parents=True, exist_ok=True)
        if not self.args.dry_run:
            p["meta"].parent.mkdir(parents=True, exist_ok=True)
        if (not resume or run.get("resume_campaign")) and not self.args.dry_run:
            p["meta"].write_text(json.dumps({"equil_steps": equil, "steps_target": run["steps_target"],
                                              "steps_total": equil + run["steps_target"], "init_cfgs_from": init,
                                              "run": run}, indent=1) + "\n")
        cmd = self.command(run, nodes, init, equil, resume, minutes)
        record = {"run": run, "nodes": nodes, "start": self.now(), "init": init, "equil": equil, "resume": resume,
                  "cmd": cmd, "proc": None, "end_sim": self.now() + min(need_h, left_h) * 3600}
        if not self.args.dry_run:
            with open(p["log"], "a") as handle:
                handle.write(f"# {dt.datetime.now().isoformat(timespec='seconds')} job {self.job} nodes {nodes}\n")
                handle.flush()
                record["proc"] = subprocess.Popen(cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
        for n in nodes:
            self.free.remove(n)
        self.running[run["name"]] = record
        if run.get("chain"):
            self.chain_busy.add(run["chain"])
            self.chain_started.add(run["chain"])
            self.chain_nodes[run["chain"]] = list(nodes)
        how = "resume" if resume else (f"init from {Path(init).name}" if init else "cold")
        self.log(f"start {run['name']} on {','.join(nodes)} ({how}, equil {equil}, {minutes:.0f} min left, "
                 f"predicted {need_h:.1f} h)")
        return True

    def launch_extension(self) -> bool:
        """Continue a completed run that fits in the free nodes, until the deadline: REX first, then the lowest
        predicted acceptance."""
        left_h = (self.deadline - self.now()) / 3600
        if left_h < self.args.min_extension_hours:
            return False
        usable = [n for n in reversed(self.free) if n not in self.bad]
        self.extendable.sort(key=lambda item: (0 if item[0]["method"] == "rex" else 1, item[0]["A_pred"]))
        for i, (base, export) in enumerate(self.extendable):
            if base["nodes"] > len(usable):
                continue
            k = self.extensions.get(base["name"], 0) + 1
            while (self.campaign_dir / f"{base['name']}_ext{k}").exists() and not self.args.dry_run:
                k += 1  # extensions of earlier jobs keep their directories
            run = dict(base, name=f"{base['name']}_ext{k}", steps_target=10_000_000)
            nodes = usable[: run["nodes"]]
            p = self.paths(run)
            if not self.args.dry_run:
                p["out"].mkdir(parents=True, exist_ok=True)
                p["meta"].write_text(json.dumps({"equil_steps": 0, "steps_target": None, "extends": base["name"],
                                                  "init_cfgs_from": export, "run": run}, indent=1) + "\n")
            cmd = self.command(run, nodes, export, 0, False, left_h * 60, extension=True)
            record = {"run": run, "nodes": nodes, "start": self.now(), "init": export, "equil": 0, "resume": False,
                      "cmd": cmd, "proc": None, "end_sim": self.deadline, "extension": True}
            if not self.args.dry_run:
                with open(p["log"], "a") as handle:
                    handle.write(f"# {dt.datetime.now().isoformat(timespec='seconds')} job {self.job} nodes {nodes}\n")
                    handle.flush()
                    record["proc"] = subprocess.Popen(cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
            for n in nodes:
                self.free.remove(n)
            self.running[run["name"]] = record
            self.extensions[base["name"]] = k
            del self.extendable[i]
            self.log(f"extend {base['name']} as {run['name']} on {','.join(nodes)} ({left_h * 60:.0f} min left)")
            return True
        return False

    # ------------------------------------------------------------------ main loop
    def finished(self) -> list:
        out = []
        for name, rec in list(self.running.items()):
            if self.args.dry_run:
                if rec["end_sim"] <= self.sim_now + 1e-9:
                    out.append((name, 0))
            elif rec["proc"].poll() is not None:
                out.append((name, rec["proc"].returncode))
        return out

    def complete(self, name: str, code: int) -> None:
        rec = self.running.pop(name)
        run, p = rec["run"], self.paths(rec["run"])
        steps = 0
        meta = p["out"] / "run_meta.json"
        if meta.is_file():
            steps = int(json.loads(meta.read_text()).get("steps_completed", 0))
        if self.args.dry_run:
            steps = rec["equil"] + run["steps_target"]
        exported = self.args.dry_run or (p["export"] / "DONE").is_file()
        if code == 0 and exported and steps >= rec["equil"]:
            for n in rec["nodes"]:
                self.export_of[n] = str(p["export"])
            self.pool.append(str(p["export"]))
            if run.get("chain"):
                previous = self.chain_export.get(run["chain"])
                self.chain_export[run["chain"]] = str(p["export"])
                if previous and previous != str(p["export"]) and not self.args.dry_run \
                        and Path(previous).is_relative_to(self.scratch_dir):
                    # the chain goes on from this export: the one before it (n_rep x 7.5 GB) is not needed
                    # any more (all of them would take ~38 TB for the scaling grid, the last of each ~6 TB)
                    shutil.rmtree(previous, ignore_errors=True)
                    self.pool = [e for e in self.pool if e != previous]
                    self.export_of = {n: e for n, e in self.export_of.items() if e != previous}
        if run.get("chain"):
            self.chain_busy.discard(run["chain"])
        complete = code == 0 and exported and steps >= rec["equil"] + run["steps_target"]
        if complete and not rec.get("extension"):
            self.extendable.append((run, str(p["export"])))
        if complete and not self.args.dry_run and p["resume"].is_dir():
            # the final configurations are in the export too: the resume checkpoint (~7.5 GB per rung) goes
            shutil.rmtree(p["resume"], ignore_errors=True)
        if code != 0:
            for n in rec["nodes"]:
                self.failures[n] = self.failures.get(n, 0) + 1
                if self.failures[n] >= 2:
                    self.bad.add(n)
                    self.log(f"node {n} excluded after {self.failures[n]} failed runs")
            #    __
            # <(o )___   phase C lost res_n4_K5_h1 to a failing node: one more try elsewhere
            #  ( ._> /
            #   `---'
            base = run.get("retry_of", run["name"])
            if not rec.get("extension") and not run.get("resume_campaign") and base not in self.retried:
                # once more on other nodes (phase C lost res_n4_K5_h1 to a failing node), in its own directory
                self.retried.add(base)
                again = dict(run, name=f"{base}_r2", retry_of=base, avoid=list(rec["nodes"]))
                self.pending.append(again)
                if again.get("chain"):
                    self.chain_runs[again["chain"]] = [again if r is run else r for r in self.chain_runs[again["chain"]]]
                self.pending.sort(key=self.priority, reverse=True)
                self.log(f"{run['name']} failed: tried again as {again['name']}")
        self.free.extend(n for n in rec["nodes"] if n not in self.bad)
        elapsed = (self.now() - rec["start"]) / 3600
        self.log(f"end {name}: exit {code}, {steps} steps, {elapsed:.2f} h, export {'yes' if exported else 'no'}")
        self.records[name] = {"exit": code, "steps": steps, "hours": round(elapsed, 3), "nodes": rec["nodes"],
                              "init": rec["init"], "equil": rec["equil"], "resume": rec["resume"],
                              "extension": bool(rec.get("extension"))}

    def save_state(self) -> None:
        if self.args.dry_run:
            return
        state = {"job": self.job, "updated": dt.datetime.now().isoformat(timespec="seconds"),
                 "running": {k: {"nodes": v["nodes"], "init": v["init"], "equil": v["equil"]}
                             for k, v in self.running.items()},
                 "finished": self.records, "pending": [r["name"] for r in self.pending],
                 "free": self.free, "bad_nodes": sorted(self.bad)}
        path = self.campaign_dir / f"scheduler_state_{self.job}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1) + "\n")
        os.replace(tmp, path)

    def run(self) -> int:
        if not self.args.dry_run:
            self.campaign_dir.mkdir(parents=True, exist_ok=True)
        self.convert_flows()
        self.log(f"{len(self.pending)} runs, {len(self.free)} nodes, "
                 f"{(self.deadline - self.now()) / 3600:.2f} h to the deadline")
        while True:
            for name, code in self.finished():
                self.complete(name, code)
            started = True
            while started:
                started = False
                # runs of chains already under way first, on the nodes their last run freed (stable sort)
                for run in sorted(self.pending, key=lambda r: r.get("chain") not in self.chain_started):
                    usable = [n for n in self.free if n not in self.bad]
                    if not self.eligible(run):
                        continue
                    if run["nodes"] <= len(usable) and self.launch(run):
                        self.pending.remove(run)
                        started = True
                        break
            if self.too_late:
                self.log(f"no time left to start: {self.too_late}")
                self.skipped = getattr(self, "skipped", []) + self.too_late
                self.pending = [r for r in self.pending if r["name"] not in self.too_late]
                self.too_late = []
            while not self.pending and self.plan.get("extensions", True) and self.launch_extension():
                pass
            self.save_state()
            if not self.running:
                break
            if self.args.dry_run:
                self.sim_now = min(rec["end_sim"] for rec in self.running.values())
            else:
                time.sleep(20)
        failed = [k for k, v in self.records.items() if v["exit"] != 0]
        skipped = [r["name"] for r in self.pending] + getattr(self, "skipped", [])
        n_ext = sum(1 for v in self.records.values() if v.get("extension"))
        self.log(f"all done: {len(self.records) - n_ext} runs and {n_ext} extensions ended ({len(failed)} with "
                 f"errors: {failed}), {len(skipped)} not started: {skipped}")
        return 1 if failed else 0


#   [s0]->[s1]->[s1]->[s2]   each run starts where the one before it on its nodes stopped
def _job_deadline(margin_minutes: float, dry_run: bool, hours: float) -> float:
    if not dry_run and os.environ.get("SLURM_JOB_ID"):
        out = subprocess.run(["squeue", "-h", "-j", os.environ["SLURM_JOB_ID"], "-o", "%e"],
                             capture_output=True, text=True).stdout.strip()
        try:
            end = dt.datetime.fromisoformat(out).timestamp()
            return end - 60 * margin_minutes
        except ValueError:
            pass
    start = 0.0 if dry_run else time.time()
    return start + 3600 * hours - 60 * margin_minutes


def _job_nodes(dry_run: bool, count: int) -> list:
    if dry_run:
        return [f"node{i:03d}" for i in range(count)]
    out = subprocess.run(["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]],
                         capture_output=True, text=True, check=True).stdout
    return out.split()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default="plan/phaseC_30x4_bprod_runs.json")
    parser.add_argument("--campaign", default="phaseC_30x4", help="outputs in reports/<campaign>/<run>")
    parser.add_argument("--margin-minutes", type=float, default=40.0, help="runs stop this long before the job end")
    parser.add_argument("--only", default="", help="comma-separated run names (default: all)")
    parser.add_argument("--steps", type=int, default=None, help="measured steps of every run (tests)")
    parser.add_argument("--equil-first", type=int, default=None)
    parser.add_argument("--equil-inherited", type=int, default=None)
    parser.add_argument("--thermal-steps", type=int, default=None)
    parser.add_argument("--rehearsal", action="store_true",
                        help="tests: drop init_from, resume_campaign and until_deadline (cold runs of --steps)")
    parser.add_argument("--min-extension-hours", type=float, default=0.5,
                        help="once every run has started, free nodes continue completed runs if this much time is left")
    parser.add_argument("--dry-run", action="store_true", help="simulate the runs with their predicted times")
    parser.add_argument("--dry-run-nodes", type=int, default=None, help="nodes of a dry run (default: the plan's)")
    parser.add_argument("--dry-run-hours", type=float, default=None, help="default: job_hours of the run list")
    args = parser.parse_args(argv)
    plan = json.loads((ROOT / args.runs).read_text())
    nodes = _job_nodes(args.dry_run, args.dry_run_nodes or plan["nodes"])
    deadline = _job_deadline(args.margin_minutes, args.dry_run, args.dry_run_hours or plan.get("job_hours", 24.0))
    return Scheduler(args, plan, nodes, deadline).run()


if __name__ == "__main__":
    sys.exit(main())
