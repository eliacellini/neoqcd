"""Run list and budget of the 30^4 scaling grid (plan/scaling_grid_30x4_plan.md).

Per (L_d, method, n): the K list (1, 2, 4, ... up to the first K with A >= 0.9, or 512), the predicted W and A,
the chains and the common number of measured steps per point that ends the grid in the target hours on the
given nodes (longest chain pieces first, list scheduling as the bprod scheduler).

Model, calibrated on phase C (n4, h1):  W(K, n) = (Lambda_eff / (n - 1))^2 K^-alpha,  A = erfc(sqrt(W) / 2),
Lambda_eff(L_d) = Lambda_eff(3) * Lambda_ladder(L_d) / Lambda_ladder(3) (Lambda of the ladder files: REX for
O-REX, PINN class / residual for NEO-REX), alpha of L_d = 3 for every L_d (the grid measures it).
Time per step: phase-C fits at h1, L_d = 3, the same for every L_d (the PG trainings ran at the same s/epoch
for L_d = 2-5); --ld-volume scales the K term with the patch volume: at h1 the patch is (L_d + 4)^3 x 4 sites
((L_d + 2 + 2h)^3 (2h + 2), which gives the counted v of h0-h4 at L_d = 3), a factor ((L_d + 4) / 7)^3.

Two jobs of 65 nodes in sequence (--split, with --steps 1400 as the one-job plan): job A (24 h) runs the tau
chains on 12 nodes and the grid at L_d = 4, 5 on 53; job B (12 h, starts when A ends) continues the tau chains
from the exports of A, runs the grid at L_d = 2, 3 and whatever A left (runs marked `leftover`).

Usage: python plan/scaling_grid_30x4.py [--nodes 76] [--hours 22] [--ladders DIR] [--json OUT] [--ld-volume]
           [--steps N] [--split]
numpy only, seconds on the Mac. With --split, --json OUT writes OUT_a.json and OUT_b.json.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

LDS = (2, 3, 4, 5)
METHODS = ("orex", "class", "res")
N_CANDIDATES = {2: (3, 4, 6, 8, 12), 3: (3, 4, 6, 8, 12), 4: (3, 4, 6, 8, 12, 16, 24), 5: (3, 4, 6, 8, 12, 16, 24)}
LADDER_SUFFIX = {"orex": "", "class": "_pinn_class", "res": "_pinn_reseta"}
# phase-C fits at n4, h1: W = W_c (K_c / K)^alpha (3 / (n - 1))^2
FIT = {"orex": (1.328, 50, 0.948), "class": (1.357, 15, 0.923), "res": (1.381, 8, 0.944)}
# s/step = a + b K (phase C, 30^4, h1, Q every 10 steps); K = 1 measured: REX 1.00-1.03, TREX 1.03-1.08
TIME = {"orex": (1.10, 0.0042), "class": (1.12, 0.0144), "res": (1.09, 0.013)}
K_MAX, A_STOP, A_KEEP = 512, 0.9, 0.4
DROPPED = 200          # steps dropped at the start of every run (inherited configurations)
THERMAL = 2000         # steps of thermalization at the start of every chain piece (cold links)
STARTUP_S = 180.0      # flow conversion, kernel cache, graph capture, rendezvous
FIELDS = "/leonardo/pub/userexternal/ecellini/neoqcd_fields"
FIELD = {2: ("class_pg66255913", "residual_pg66255913"), 3: ("class_pg65314647", "residual_pg65314649"),
         4: ("class_pg66255914", "residual_pg66255914"), 5: ("class_pg66258520", "residual_pg66258520")}
SPACE_SLICE = {2: 14, 3: 13, 4: 13, 5: 12}
TIME_SLICE = 15
# job/bprod_scheduler.py: 88 nodes, 76 for the grid and 12 for the tau chains at A = 0.50, which go on until the
# deadline from the phase-C exports (relative to $SCRATCH/neoqcd_bprod of the phase-C job)
PLAN = {"job_hours": 24.0, "nodes": 88, "equil_first": THERMAL, "equil_first_rex": THERMAL, "equil_inherited": DROPPED,
        "thermal_steps": 220, "priority": "hours", "start_only_if_fits": True, "extensions": False}
TAU_RUNS = [
    {"name": "orex_n4_K77_h1_ext2", "method": "orex", "n_rep": 4, "K": 77, "h": 1, "nodes": 1,
     "ladder": "ladders/30x4_Ld3_n4.json", "init_from": "phaseC_30x4/exports/orex_n4_K77_h1_ext1", "equil": 0,
     "thermal": 0, "s_per_step": 1.47, "A_pred": 0.507},
    {"name": "class_n4_K24_h1_ext2", "method": "class", "n_rep": 4, "K": 24, "h": 1, "nodes": 1,
     "ladder": "ladders/30x4_Ld3_n4_pinn_class.json", "init_from": "phaseC_30x4/exports/class_n4_K24_h1_ext1",
     "equil": 0, "thermal": 0, "s_per_step": 1.51, "A_pred": 0.509},
    {"name": "res_n4_K13_h1_ext2", "method": "res", "n_rep": 4, "K": 13, "h": 1, "nodes": 1,
     "ladder": "ladders/30x4_Ld3_n4_pinn_reseta.json", "init_from": "phaseC_30x4/exports/res_n4_K13_h1_ext1",
     "equil": 0, "thermal": 0, "s_per_step": 1.32, "A_pred": 0.505},
    {"name": "rex_n24", "method": "rex", "n_rep": 24, "K": None, "h": None, "nodes": 6,
     "ladder": "ladders/30x4_Ld3_n24.json", "resume_campaign": "phaseC_30x4", "s_per_step": 1.0, "A_pred": 0.506,
     "fallback": {"name": "rex_n24_restart", "init_from": "phaseC_30x4/exports/rex_n20", "equil": 1000}},
    {"name": "trex-res_n11", "method": "trex-res", "n_rep": 11, "K": 1, "h": None, "nodes": 3,
     "ladder": "ladders/30x4_Ld3_n11_pinn_reseta.json", "init_from": "phaseC_30x4/exports/trex-res_n12",
     "equil": 1000, "s_per_step": 1.05, "A_pred": 0.51},
]
for _run in TAU_RUNS:
    _run.update(until_deadline=True, steps_target=10_000_000)
# Roberto's queue takes at most 65 nodes per job: two jobs, B after the end of A (sbatch --dependency=afterany)
CAMPAIGN = "scaling_30x4"
JOB_NODES, TAU_NODES = 65, 12
SPLIT = {"a": {"lds": (4, 5), "job_hours": 24.0}, "b": {"lds": (2, 3), "job_hours": 12.0}}


def tau_runs_b() -> list:
    """The tau chains in job B: each goes on from the export it left in job A (same campaign), without
    equilibration; rex_n24 resumes again from its checkpoint (kept: the run never completes), or continues the
    restart from rex_n20 if A had to start it that way."""
    out = []
    for run in TAU_RUNS:
        run = dict(run)
        if run.get("resume_campaign"):
            run["fallback"] = {"name": "rex_n24_restart_ext1", "init_from": f"{CAMPAIGN}/exports/rex_n24_restart",
                               "equil": 0, "thermal": 0}
        else:
            stem, _, k = run["name"].rpartition("_ext")
            name = f"{stem}_ext{int(k) + 1}" if stem else f"{run['name']}_ext1"
            run.update(name=name, init_from=f"{CAMPAIGN}/exports/{run['name']}", equil=0, thermal=0)
        out.append(run)
    return out


def acceptance(w: float) -> float:
    return math.erfc(math.sqrt(w) / 2.0)


def ladder_lambda(ladders: Path, ld: int, method: str, n: int) -> float | None:
    path = ladders / f"30x4_Ld{ld}_n{n}{LADDER_SUFFIX[method]}.json"
    return float(json.loads(path.read_text())["Lambda"]) if path.is_file() else None


def lambda_eff(ladders: Path) -> dict:
    """Lambda_eff[(ld, method)]: the phase-C fit at L_d = 3 scaled by the ladder Lambda of each L_d."""
    out = {}
    for m in METHODS:
        wc, kc, alpha = FIT[m]
        lam3 = 3.0 * math.sqrt(wc * kc ** alpha)
        ref = ladder_lambda(ladders, 3, m, 4)
        for ld in LDS:
            lam = next((v for n in N_CANDIDATES[ld] if (v := ladder_lambda(ladders, ld, m, n)) is not None), None)
            out[(ld, m)] = lam3 * lam / ref if lam is not None else None
    return out


def seconds_per_step(method: str, k: int, ld: int, ld_volume: bool) -> float:
    a, b = TIME[method]
    scale = ((ld + 4) / 7.0) ** 3 if ld_volume else 1.0
    return a + b * scale * k


def k_list(lam: float, method: str, n: int) -> list:
    """(K, W, A) from K = 1 doubling up to the first A >= A_STOP or K_MAX. The residual layer is not
    one-to-one at the TREX steps of n <= 4 (inverse diverges): those chains start at K = 2. The class flow
    in one step (TREX with the class flow) does not invert (debug 66306685, L_d = 5 n6: residual 4e-5 after
    100 iterations): class starts at K = 2."""
    alpha = FIT[method][2]
    out, k = [], 1
    while k <= K_MAX:
        w = (lam / (n - 1)) ** 2 * k ** (-alpha)
        if not (k == 1 and (method == "class" or (method == "res" and n <= 4))):
            out.append((k, w, acceptance(w)))
            if out[-1][2] >= A_STOP:
                break
        k *= 2
    return out


def algorithm_name(method: str, k: int) -> str:
    if k > 1:
        return method
    return {"orex": "rex", "class": "trex-class", "res": "trex-res"}[method]


def build(ladders: Path, ld_volume: bool) -> tuple[list, list]:
    """Chains (L_d, method, n) with their points; dropped (L_d, method, n) with the reason."""
    lam = lambda_eff(ladders)
    chains, dropped = [], []
    for ld in LDS:
        for m in METHODS:
            for n in N_CANDIDATES[ld]:
                if ladder_lambda(ladders, ld, m, n) is None:
                    dropped.append((ld, m, n, "no ladder"))
                    continue
                pts = k_list(lam[(ld, m)], m, n)
                if pts[-1][2] < A_KEEP:
                    dropped.append((ld, m, n, f"A(K={pts[-1][0]}) = {pts[-1][2]:.2f} < {A_KEEP}"))
                    continue
                chains.append({"ld": ld, "method": m, "n": n, "nodes": math.ceil(n / 4), "points": [
                    {"K": k, "W": w, "A": a, "s_step": seconds_per_step(m, k, ld, ld_volume)} for k, w, a in pts]})
    return chains, dropped


#   o---o---o
#   |   |   |   one chain per (L_d, method, n): the K list in order,
#   o---o---o   every run from the configurations of the one before it
def pieces(chains: list, steps: int, target_s: float) -> list:
    """Chain pieces: a chain longer than half the target is split in two at the K that balances the halves;
    each piece starts from cold with its own thermalization."""
    def duration(pts):
        return (THERMAL * pts[0]["s_step"]
                + sum((steps + DROPPED) * p["s_step"] + STARTUP_S for p in pts))
    out = []
    for c in chains:
        pts = c["points"]
        if duration(pts) > 0.5 * target_s and len(pts) > 1:
            cut = min(range(1, len(pts)), key=lambda i: max(duration(pts[:i]), duration(pts[i:])))
            parts = [pts[:cut], pts[cut:]]
        else:
            parts = [pts]
        for i, part in enumerate(parts):
            out.append({**c, "piece": i, "npieces": len(parts), "points": part, "seconds": duration(part)})
    return out


def makespan(items: list, nodes: int) -> tuple[float, float]:
    """List scheduling, longest piece first (ties: more nodes first), each piece on its own nodes; (end time,
    node-seconds used)."""
    pending = sorted(items, key=lambda p: (-p["seconds"], -p["nodes"]))
    free, t, running, used = nodes, 0.0, [], 0.0
    while pending or running:
        started = True
        while started:
            started = False
            for i, p in enumerate(pending):
                if p["nodes"] <= free:
                    running.append((t + p["seconds"], p["nodes"]))
                    free -= p["nodes"]
                    used += p["seconds"] * p["nodes"]
                    del pending[i]
                    started = True
                    break
        if not running:
            raise ValueError("a piece needs more nodes than the job has")
        running.sort()
        t, k = running.pop(0)
        free += k
    return t, used


def largest_steps(chains: list, nodes: int, target_s: float) -> tuple[int, list, float, float]:
    """The largest common number of measured steps (multiple of 100) whose schedule ends in target_s."""
    lo, hi = 100, 20000
    while hi - lo > 100:
        mid = (lo + hi) // 200 * 100
        end, _ = makespan(pieces(chains, mid, target_s), nodes)
        lo, hi = (mid, hi) if end <= target_s else (lo, mid)
    items = pieces(chains, lo, target_s)
    end, used = makespan(items, nodes)
    return lo, items, end, used


def grid_runs(items: list, steps: int) -> list:
    """The grid runs of job/bprod_scheduler.py, in chains."""
    runs = []
    for p in items:
        ld, m, n = p["ld"], p["method"], p["n"]
        chain = f"{m}_Ld{ld}_n{n}" + (f"_p{p['piece']}" if p["npieces"] > 1 else "")
        for j, q in enumerate(p["points"]):
            run = {"name": f"{algorithm_name(m, q['K'])}_Ld{ld}_n{n}_K{q['K']}", "method": algorithm_name(m, q["K"]),
                   "n_rep": n, "K": q["K"], "h": 1, "nodes": p["nodes"],
                   "ladder": f"ladders/30x4_Ld{ld}_n{n}{LADDER_SUFFIX[m]}.json", "steps_target": steps,
                   "s_per_step": round(q["s_step"], 3), "A_pred": round(q["A"], 4), "W_pred": round(q["W"], 4),
                   "chain": chain, "order": j,
                   "geometry": {"defect_size": ld, "time_slice": TIME_SLICE, "space_slice": SPACE_SLICE[ld]}}
            if m != "orex":
                run["field"] = f"{FIELDS}/30x4_Ld{ld}_b6p4/{FIELD[ld][m == 'res']}/cnf_checkpoint.pt"
            runs.append(run)
    return runs


def run_list(items: list, steps: int) -> dict:
    """The run list of the one-job plan: the grid in chains, then the tau chains."""
    return {**PLAN, "runs": grid_runs(items, steps) + [dict(r) for r in TAU_RUNS]}


def split_lists(items: list, steps: int) -> tuple[dict, dict]:
    """The run lists of jobs A and B. B carries the grid runs of A as `leftover`: the scheduler skips those
    that A completed and runs the others (not started, or stopped at the deadline: resumed)."""
    plans = {}
    for job, spec in SPLIT.items():
        own = grid_runs([p for p in items if p["ld"] in spec["lds"]], steps)
        plans[job] = {**PLAN, "nodes": JOB_NODES, "job_hours": spec["job_hours"], "runs": own}
    #   ,_,
    #  (O,O)   job B: what job A left, then its own chains
    #  (   )
    #  -"-"-
    leftover = [dict(r, leftover=True) for r in plans["a"]["runs"]]
    plans["a"]["runs"] = plans["a"]["runs"] + [dict(r) for r in TAU_RUNS]
    plans["b"]["runs"] = plans["b"]["runs"] + leftover + tau_runs_b()
    return plans["a"], plans["b"]


def split_summary(items: list) -> None:
    for job, spec in SPLIT.items():
        part = [p for p in items if p["ld"] in spec["lds"]]
        end, used = makespan(part, JOB_NODES - TAU_NODES)
        longest = max(part, key=lambda p: p["seconds"])
        print(f"job {job} ({JOB_NODES} nodes, {spec['job_hours']:.0f} h): tau chains on {TAU_NODES} nodes, grid L_d "
              f"{', '.join(map(str, spec['lds']))} on {JOB_NODES - TAU_NODES}: ends at {end / 3600:.1f} h, "
              f"{used / 3600:.0f} node-h, longest piece {longest['method']} L_d {longest['ld']} n{longest['n']} "
              f"({longest['seconds'] / 3600:.1f} h)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--nodes", type=int, default=76)
    ap.add_argument("--hours", type=float, default=22.0)
    ap.add_argument("--ladders", default=str(Path(__file__).resolve().parents[1] / "ladders"))
    ap.add_argument("--json", default=None, help="write the run list here")
    ap.add_argument("--ld-volume", action="store_true", help="K term of s/step scaled with the patch volume")
    ap.add_argument("--steps", type=int, default=None, help="measured steps per point (default: the largest that fits)")
    ap.add_argument("--split", action="store_true", help="two jobs of 65 nodes in sequence (A, then B)")
    args = ap.parse_args(argv)
    target = 3600.0 * args.hours
    chains, dropped = build(Path(args.ladders), args.ld_volume)
    if args.steps:
        steps, items = args.steps, pieces(chains, args.steps, target)
        end, used = makespan(items, args.nodes)
    else:
        steps, items, end, used = largest_steps(chains, args.nodes, target)

    lam = lambda_eff(Path(args.ladders))
    print("Lambda_eff (O-REX, class, residual):")
    for ld in LDS:
        print(f"  L_d {ld}: " + ", ".join(f"{lam[(ld, m)]:.2f}" for m in METHODS))
    for ld in LDS:
        print(f"\nL_d = {ld}")
        print("| method | " + " | ".join(f"n{n}" for n in N_CANDIDATES[ld]) + " |")
        print("|---|" + "---|" * len(N_CANDIDATES[ld]))
        for m in METHODS:
            cells = []
            for n in N_CANDIDATES[ld]:
                c = next((c for c in chains if (c["ld"], c["method"], c["n"]) == (ld, m, n)), None)
                if c is None:
                    cells.append("-")
                    continue
                p = c["points"]
                cells.append(f"K {p[0]['K']}..{p[-1]['K']}, A {p[0]['A']:.2f}..{p[-1]['A']:.2f}")
            print(f"| {m} | " + " | ".join(cells) + " |")
        npts = sum(len(c["points"]) for c in chains if c["ld"] == ld)
        nodeh = sum(p["seconds"] * p["nodes"] for p in items if p["ld"] == ld) / 3600
        print(f"{npts} points, {nodeh:.0f} node-h")
    print("\ndropped:", "; ".join(f"L_d {ld} {m} n{n}: {why}" for ld, m, n, why in dropped) or "none")
    npts = sum(len(c["points"]) for c in chains)
    longest = max(items, key=lambda p: p["seconds"])
    print(f"\n{npts} points in {len(chains)} chains ({len(items)} pieces); {steps} measured steps per point "
          f"(+{DROPPED} dropped, +{THERMAL} thermal per piece); schedule ends at {end / 3600:.1f} h on "
          f"{args.nodes} nodes; {used / 3600:.0f} node-h used of {args.nodes * end / 3600:.0f} "
          f"({100 * used / (args.nodes * end):.0f}%); longest piece {longest['method']} L_d {longest['ld']} "
          f"n{longest['n']} ({longest['seconds'] / 3600:.1f} h)")
    if args.split:
        split_summary(items)
    if args.json and args.split:
        out = Path(args.json)
        for job, plan in zip("ab", split_lists(items, steps)):
            path = out.with_name(f"{out.stem}_{job}{out.suffix}")
            path.write_text(json.dumps(plan, indent=1) + "\n")
            print(f"run list of job {job}: {path} ({len(plan['runs'])} runs)")
    elif args.json:
        Path(args.json).write_text(json.dumps(run_list(items, steps), indent=1) + "\n")
        print(f"run list: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
