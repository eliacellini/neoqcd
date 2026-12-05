"""Run list, predictions and node packing of the phase-C bprod job (plan/phaseC_30x4_bprod.md).

30^4, beta 6.4, L_d 3, batch 16 per GPU, one rung per GPU. Every O-REX and NEO-REX point runs at every
patch h = 0..4. Runs have a fixed number of steps and share the nodes of one 24-h job in turns (a list
scheduler: longest node-hours first, a run starts as soon as enough nodes are free).

The model constants below are the 30^4 measurements: O-REX pilots of 26/11, NEO-REX timing jobs of 1/12.

Usage: python plan/phaseC_30x4_bprod.py [--json runs.json]
"""
from __future__ import annotations

import argparse
import heapq
import json
import math

from scipy.special import erfc

# ---- cost per REX step, seconds (30^4, bs16, --fused-kernels --protocol-box --cuda-graphs, Q every 10)
# O-REX: base(h) + (K - 1) box(h). Pilots of 26/11 (K50, h0..h4) and O-REX K10 h4 of 1/12 (1.55 s): at h4 a
# fixed cost per swap of ~0.29 s appears (copy of the 12x15^3 box), taken proportional to the box volume.
BOX_SITES = {0: 4 * 7**3, 1: 6 * 9**3, 2: 8 * 11**3, 3: 10 * 13**3, 4: 12 * 15**3}
FIXED_BOX = {h: 0.29 * v / BOX_SITES[4] for h, v in BOX_SITES.items()}
T_K50 = {0: 1.28, 1: 1.35, 2: 1.77, 3: 2.35, 4: 3.48}
BASE = 0.83                                       # sweep 1 HB + 4 OR, bookkeeping, Q
BOX = {h: (T_K50[h] - BASE - FIXED_BOX[h]) / 49 for h in range(5)}
# NEO-REX: + F + f K over O-REX. Timing jobs of 1/12 (65812372 h1, 65812374 h4): residual K4/K16 h1 1.16/1.33,
# K10 h4 1.68; class K16 h1 1.34, K10 h4 1.81 (class K4 h1 1.94: unexplained, to check). Upper envelope of
# the points but class K4: never more than ~10% below a measurement.
NEO = {"res": (0.25, 0.006), "class": (0.25, 0.012)}
# Class at K < 15 is slower than this (rehearsal 65820159: K6 1.80, K15 1.36; timing: K4 1.94, K16 1.34; suspected
# eager fallback of the graphed inverse at large steps): + 0.065 s per K below 15.
CLASS_SMALL_K = 0.065
T_REX = 1.03                                      # rehearsal 65820159: REX n12 as O-REX K = 1

# ---- work model <W> = W0 (K0/K)^alpha (3/(n-1))^2 f_h, A = erfc(sqrt(W)/2); n4 on the pilots' n4 ladder
WORK = {                                          # (K0, W0 at n4 h1, alpha)
    "orex": (50, 1.34, 0.90),                     # pilot 65315366
    "res": (16, 0.784, 0.895),                    # 65812372: W 2.704 at K4, 0.784 at K16
    "class": (16, 1.309, 0.907),                  # 65812372: W 4.613 at K4, 1.309 at K16
}
H_FACTOR = {0: 2.70 / 1.34, 1: 1.0, 2: 1.26 / 1.34, 3: 1.27 / 1.34, 4: 1.28 / 1.34}  # pilots, O-REX K50
# NEO-REX: residual K3 h0 A 0.187 (probe 65814284) and K10 h4 W 1.12 (65812374) against the h1 model: ~1 and 0.93
H_FACTOR_NEO = {0: 1.0, 1: 1.0, 2: 0.94, 3: 0.95, 4: 0.93}
LAMBDA_REX = 21.48                                # REX swaps of the 30^4 PG trainings (ladders/30x4_Ld3_n*.json)
# TREX: NEO-REX with one flow layer and no stochastic update (--algorithm trex, K = 1); its acceptance is the
# flow transport alone, erfc(Lambda_NF / (2 (n - 1))), Lambda_NF from the PINN of the training (residual 8.52)
LAMBDA_NF = {"res": 8.52, "class": 11.02}
TREX_SCAN = {"res": [6, 8, 12]}                   # A = 0.23, 0.39, 0.58; no patch: the swap updates nothing

# n4 K for A = 20, 30, 40, 50% at h1; the centre (40%) also carries n3, n6, n8
K_GRID = {"orex": [18, 30, 50, 77], "res": [3, 5, 8, 13], "class": [6, 9, 15, 24]}
K_CENTRE = {"orex": 50, "res": 8, "class": 15}
N_SCAN = [3, 6, 8]
NODES = {3: 1, 4: 1, 6: 2, 8: 2, 12: 3, 16: 4, 20: 5, 24: 6}
STEPS, STEPS_CENTRE, STEPS_REX = 16_000, 60_000, 50_000   # measured steps, after the equilibration
# 16k (1/12): with the rehearsal costs every run finishes inside one 88-node job (19k left 31 runs unfinished)
# Topology equilibration (cold links + 220 sweeps leave the periodic replica at Q ~ 0; pilots: <Q^2> reaches its
# plateau after ~450 steps at A = 0.41). The first run on a set of nodes equilibrates from cold links; every later
# run on those nodes starts from the configurations the previous one exported (--init-cfgs-from) and needs only
# a short equilibration.
EQUIL_FIRST, EQUIL_FIRST_REX, EQUIL_INHERITED = 6_000, 10_000, 1_000
JOB_HOURS, MARGIN_HOURS, THERM_HOURS = 24.0, 0.7, 0.15
THERMAL_SWEEPS = 220                              # sweeps without swaps at the start of every run
LADDER = {"orex": "ladders/30x4_Ld3_n{n}.json", "rex": "ladders/30x4_Ld3_n{n}.json",
          "class": "ladders/30x4_Ld3_n{n}_pinn_class.json", "res": "ladders/30x4_Ld3_n{n}_pinn_reseta.json",
          "trex-res": "ladders/30x4_Ld3_n{n}_pinn_reseta.json", "trex-class": "ladders/30x4_Ld3_n{n}_pinn_class.json"}


def seconds_per_step(method: str, K: int, h: int) -> float:
    """Interior protocol: the patch is updated at the K - 1 interior points, the flow acts K times."""
    if method.startswith("trex-"):
        fixed, per_step = NEO[method[5:]]
        return BASE + fixed + per_step               # one flow layer, no patch update
    if method == "rex":
        # REX runs as O-REX with K = 1 (no interior point: the exact REX swap, with the box-local action);
        # --algorithm pt computes n_rep whole-lattice actions per step (4.3 s/step at n12, probe of 1/12)
        return T_REX
    t = BASE + FIXED_BOX[h] + (K - 1) * BOX[h]
    if method in NEO:
        fixed, per_step = NEO[method]
        t += fixed + per_step * K
    if method == "class":
        t += CLASS_SMALL_K * max(0, 15 - K)
    return t


def acceptance(method: str, n: int, K: int, h: int) -> float:
    if method == "rex":
        return float(erfc(LAMBDA_REX / (2 * (n - 1))))
    if method.startswith("trex-"):
        return float(erfc(LAMBDA_NF[method[5:]] / (2 * (n - 1))))
    K0, W0, alpha = WORK[method]
    work = W0 * (K0 / K) ** alpha * (3 / (n - 1)) ** 2 * (H_FACTOR if method == "orex" else H_FACTOR_NEO)[h]
    return float(erfc(math.sqrt(work) / 2))


def run_list() -> list[dict]:
    """The runs, without the equilibration (it depends on whether a run is the first on its nodes)."""
    runs = []

    def add(method, n, K, h, steps):
        runs.append(dict(name=f"{method}_n{n}" + (f"_K{K}_h{h}" if h is not None else ""), method=method,
                         n_rep=n, K=K, h=h, nodes=NODES[n], gpus_per_node=3 if n in (3, 6) else 4,
                         ladder=LADDER[method].format(n=n), steps_target=steps,
                         s_per_step=round(seconds_per_step(method, K, h), 3),
                         A_pred=round(acceptance(method, n, K, h), 3)))

    for method in ("orex", "res", "class"):
        for h in range(5):
            for K in K_GRID[method]:
                add(method, 4, K, h, STEPS_CENTRE if K == K_CENTRE[method] else STEPS)
            for n in N_SCAN:
                add(method, n, K_CENTRE[method], h, STEPS)
    for n in (12, 16, 20, 24):
        add("rex", n, None, None, STEPS_REX)
    for flow, ns in TREX_SCAN.items():
        for n in ns:
            add(f"trex-{flow}", n, 1, None, STEPS)
    return runs


def schedule(runs: list[dict], nodes: int) -> float:
    """List scheduling: the pending run with the most node-hours that fits starts when nodes free up. A run
    starting at time 0 equilibrates from cold links, a later one from the export of the run before it. Fills in
    start, equil_steps, hours and steps_expected of every run; returns the time the last run ends."""
    cap = JOB_HOURS - MARGIN_HOURS

    def hours(r, equil):
        return min(cap, (equil + r["steps_target"]) * r["s_per_step"] / 3600 + THERM_HOURS)

    pending = sorted(runs, key=lambda r: -hours(r, EQUIL_FIRST) * r["nodes"])
    free, now, events = nodes, 0.0, []
    while pending or events:
        started = True
        while started:
            started = False
            for i, r in enumerate(pending):
                if r["nodes"] <= free:
                    equil = (EQUIL_FIRST_REX if r["method"] == "rex" else EQUIL_FIRST) if now == 0 else EQUIL_INHERITED
                    r.update(start=round(now, 2), equil_steps=equil, hours=round(hours(r, equil), 2))
                    r["steps_expected"] = int((r["hours"] - THERM_HOURS) * 3600 / r["s_per_step"]) - equil
                    free -= r["nodes"]
                    heapq.heappush(events, (now + r["hours"], r["nodes"]))
                    pending.pop(i)
                    started = True
                    break
        if not events:
            return math.inf
        now, k = heapq.heappop(events)
        free += k
    return now


#   ,_,
#  (O,O)   the smallest allocation that ends inside the job
#  (   )
#  -"-"-
def min_nodes(runs: list[dict]) -> int:
    cap = JOB_HOURS - MARGIN_HOURS
    for nodes in range(max(r["nodes"] for r in runs), 257):
        if schedule(runs, nodes) <= cap + 1e-9:
            return nodes
    raise SystemExit("does not fit in 256 nodes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", help="write the run list here (input of the launcher)")
    parser.add_argument("--nodes", type=int, default=None, help="schedule on this many nodes (default: the fewest "
                        "that finish every run in one job)")
    args = parser.parse_args()
    runs = run_list()
    nodes = args.nodes or min_nodes(runs)
    end = schedule(runs, nodes)
    if end > JOB_HOURS - MARGIN_HOURS:
        late = [r for r in runs if r["start"] + r["hours"] > JOB_HOURS - MARGIN_HOURS + 1e-9]
        left = sum((r["start"] + r["hours"] - (JOB_HOURS - MARGIN_HOURS)) * r["nodes"] for r in late)
        print(f"{nodes} nodes: {len(late)} runs end after the deadline, {left:.0f} node-h left for a second job")
    used = sum(r["hours"] * r["nodes"] for r in runs)
    print(f"runs {len(runs)}  nodes {nodes} x {JOB_HOURS:.0f} h  node-h used {used:.0f} "
          f"of {nodes * JOB_HOURS:.0f} ({used / (nodes * JOB_HOURS):.0%})")
    print("| run | n_rep | K | h | nodes | A pred | s/step | start h | equil | steps | hours |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in runs:
        print(f"| {r['name']} | {r['n_rep']} | {r['K'] or '-'} | {'-' if r['h'] is None else r['h']} | {r['nodes']} "
              f"| {r['A_pred']:.2f} | {r['s_per_step']:.2f} | {r['start']:.1f} | {r['equil_steps']} "
              f"| {r['steps_expected']} | {r['hours']:.1f} |")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(dict(job_hours=JOB_HOURS, nodes=nodes, equil_first=EQUIL_FIRST, equil_first_rex=EQUIL_FIRST_REX,
                           equil_inherited=EQUIL_INHERITED, thermal_steps=THERMAL_SWEEPS, runs=runs), fh, indent=1)
        print(f"written {args.json}")


if __name__ == "__main__":
    main()
