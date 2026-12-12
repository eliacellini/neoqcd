"""Plaquette per rung of main_orex_fermions.py runs, following the replica that carries each rung (labels
of replica_history.npz), the c = 1 rung against a reference, pools of runs by group and the differences
between groups (doc/fermions.md 5j "Full ladder", the 16^4 c = 1 plaquette).

Per run and rung: the series y(t, ladder) of the plaquette of the slot carrying the rung after step t,
steps >= --cut. Error = the larger of (i) the Gamma method on y with the ladders as replicas and (ii) the
delete-one-block jackknife over --bins consecutive time blocks per ladder (_load.py).
Per group (--group label=RUN,RUN,...): inverse-variance pool of the runs per rung, chi^2 with n_runs - 1
degrees of freedom and the inflation factor max(1, sqrt(chi^2/dof)); --inflation all (default) takes chi^2
and dof summed over the rungs (one factor per group, as doc 5j "the per-rung values give chi^2/dof = 1.4"),
--inflation rung the factor of each rung's own chi^2. Differences between groups (each pair in the order
given, first minus second) per rung, in sigma without and with the inflated errors.

Usage: c1_plaquette.py RUN [RUN ...] [--group rex=RUN,RUN --group orex=RUN,RUN] [--cut 40] [--bins 8]
       [--reference 0.564898 0.000037] [--out PREFIX]   (writes PREFIX.txt and PREFIX.json)
"""

import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # _load next to this file, also under python -I

import numpy as np  # noqa: E402

from _load import (block_jackknife, default_prefix, fmt, gamma_method, load_history, load_meta, pool,  # noqa: E402
                   post_cut, rung_series, sigma, top_rung, write_outputs)

REFERENCE = (0.564898, 0.000037)  # plain HMC, trajectories 150-503 of the 16 continued chains (doc 5j)


def analyse_run(run, cut, bins):
    h = load_history(run)
    steps = post_cut(h["n_steps"], cut, run)
    labels, plaq = h["labels"][steps], h["plaquette"][steps]
    rungs = []
    #  o-->--o
    #  ^     |   one plaquette per rung, whichever
    #  |  P  v   walker sits there
    #  o--<--o
    for r in range(h["n_rungs"]):
        y = rung_series(labels, plaq, r)  # (steps, ladders)
        g = gamma_method(y)
        _, e_blk = block_jackknife(y, bins)
        rungs.append({"rung": r, "c": float(h["ladder"][r]), "value": g["value"],
                      "error": float(np.nanmax([g["error"], e_blk])), "error_gamma": g["error"], "error_blocks": e_blk,
                      "tau_int": g["tau_int"], "tau_int_error": g["tau_int_error"], "window": g["window"]})
    meta = load_meta(run).get("parameters", {})
    return {"run": str(run), "name": Path(run).name, "steps": [int(steps[0]), int(steps[-1])],
            "n_chains": h["n_chains"],
            "therm": h["therm"], "K": meta.get("orex_steps"), "option": meta.get("option"),
            "top": top_rung(h["ladder"]), "rungs": rungs}


def against(value, error, ref):
    d, e = value - ref[0], (error ** 2 + ref[1] ** 2) ** 0.5
    return {"diff": d, "error": e, "sigma": sigma(d, e)}


def pool_group(results, inflation):
    n_r = len(results[0]["rungs"])
    per = [pool([x["rungs"][r]["value"] for x in results], [x["rungs"][r]["error"] for x in results])
           for r in range(n_r)]
    chi2, dof = sum(p["chi2"] for p in per), sum(p["dof"] for p in per)
    factor_all = max(1.0, (chi2 / dof) ** 0.5) if dof else 1.0
    for p in per:
        p["inflation_used"] = factor_all if inflation == "all" else p["inflation"]
        p["error_inflated"] = p["error"] * p["inflation_used"]
    return {"runs": [x["name"] for x in results], "rungs": per, "chi2_all_rungs": chi2, "dof_all_rungs": dof,
            "inflation_all_rungs": factor_all}


def parse_groups(specs, runs):
    by_name = {Path(r).name: r for r in runs}
    groups = {}
    for spec in specs:
        label, _, members = spec.partition("=")
        if not members:
            raise SystemExit(f"--group {spec!r}: expected label=RUN,RUN")
        groups[label] = [m if Path(m).is_dir() or m not in by_name else by_name[m] for m in members.split(",") if m]
    return groups


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("runs", nargs="*", help="run folders (OUT/<run> of job/debug_orex_fermions.sh)")
    p.add_argument("--group", action="append", default=[], help="label=RUN,RUN,... (paths or names of RUNs)")
    p.add_argument("--cut", type=int, default=40, help="first step used, counted from the first therm step")
    p.add_argument("--bins", type=int, default=8, help="time blocks per ladder")
    p.add_argument("--reference", type=float, nargs=2, default=REFERENCE, metavar=("VALUE", "ERR"))
    p.add_argument("--inflation", choices=("all", "rung"), default="all")
    p.add_argument("--out", default=None, help="output prefix (default: <parent of the first run>/c1_plaquette)")
    args = p.parse_args(argv)
    groups = parse_groups(args.group, args.runs)
    runs = list(dict.fromkeys(list(args.runs) + [m for g in groups.values() for m in g]))
    if not runs:
        p.error("no runs")
    res = {r: analyse_run(r, args.cut, args.bins) for r in runs}
    ref = tuple(args.reference)

    lines = [f"c = 1 plaquette and plaquette per rung; cut {args.cut}, {args.bins} time blocks per ladder; "
             f"reference {fmt(*ref)}", ""]
    for x in res.values():
        t = x["top"]
        x["c1_vs_reference"] = against(x["rungs"][t]["value"], x["rungs"][t]["error"], ref)
        lines.append(f"run {x['name']} (K {x['K']}, option {x['option']}): steps {x['steps'][0]}-{x['steps'][1]}, "
                     f"{x['n_chains']} ladders")
        lines.append(f"  {'rung':>4} {'c':>6}  {'plaquette':>14}  {'err Gamma':>9}  {'err blocks':>10}  {'tau_int':>9}")
        for q in x["rungs"]:
            lines.append(f"  {q['rung']:4d} {q['c']:6.3f}  {fmt(q['value'], q['error']):>14}  {q['error_gamma']:9.2e}  "
                         f"{q['error_blocks']:10.2e}  {q['tau_int']:5.1f}({q['tau_int_error']:.1f})")
        a = x["c1_vs_reference"]
        lines.append(f"  c = 1 - reference: {fmt(a['diff'], a['error'], 1e6)} e-6, {a['sigma']:+.1f} sigma\n")

    pooled = {}
    for label, members in groups.items():
        g = pool_group([res[m] for m in members], args.inflation)
        t = res[members[0]]["top"]
        top = g["rungs"][t]
        g["c1_vs_reference"] = against(top["value"], top["error"], ref)
        g["c1_vs_reference_inflated"] = against(top["value"], top["error_inflated"], ref)
        pooled[label] = g
        lines.append(f"group {label} ({', '.join(g['runs'])}): chi2 {g['chi2_all_rungs']:.1f} / "
                     f"{g['dof_all_rungs']} over all rungs, inflation {g['inflation_all_rungs']:.2f}")
        lines.append(f"  {'rung':>4} {'c':>6}  {'pooled':>14}  {'chi2/dof':>9}  {'inflation':>9}")
        for r, q in enumerate(g["rungs"]):
            lines.append(f"  {r:4d} {res[members[0]]['rungs'][r]['c']:6.3f}  {fmt(q['value'], q['error']):>14}  "
                         f"{q['chi2']:5.2f}/{q['dof']:<3d}  {q['inflation']:9.2f}")
        a, b = g["c1_vs_reference"], g["c1_vs_reference_inflated"]
        lines.append(f"  c = 1 - reference: {fmt(a['diff'], a['error'], 1e6)} e-6, {a['sigma']:+.1f} sigma "
                     f"({b['sigma']:+.1f} sigma inflated x{top['inflation_used']:.2f})\n")

    diffs = {}
    for (la, ga), (lb, gb) in itertools.combinations(pooled.items(), 2):
        rows = []
        for r, (qa, qb) in enumerate(zip(ga["rungs"], gb["rungs"])):
            d = qa["value"] - qb["value"]
            e = (qa["error"] ** 2 + qb["error"] ** 2) ** 0.5
            ei = (qa["error_inflated"] ** 2 + qb["error_inflated"] ** 2) ** 0.5
            rows.append({"rung": r, "diff": d, "error": e, "sigma": sigma(d, e), "error_inflated": ei,
                         "sigma_inflated": sigma(d, ei)})
        t = res[groups[la][0]]["top"]
        chi2 = sum(q["sigma"] ** 2 for q in rows)
        diffs[f"{la}-{lb}"] = {"rungs": rows, "top": t, "chi2_vs_zero": chi2, "n": len(rows)}
        lines.append(f"{la} - {lb} per rung [1e-6]  (inflation: {args.inflation}); chi2 against 0 over the rungs "
                     f"{chi2:.1f} / {len(rows)}")
        for q in rows:
            mark = "   <- c = 1" if q["rung"] == t else ""
            lines.append(f"  {q['rung']:4d}  {fmt(q['diff'], q['error'], 1e6):>12}  {q['sigma']:+5.1f} sigma  inflated "
                         f"{fmt(q['diff'], q['error_inflated'], 1e6):>12}  {q['sigma_inflated']:+5.1f} sigma{mark}")
        lines.append("")

    payload = {"cut": args.cut, "bins": args.bins, "reference": ref, "inflation": args.inflation,
               "runs": list(res.values()), "groups": pooled, "differences": diffs}
    write_outputs(args.out or default_prefix(runs, "c1_plaquette"), "\n".join(lines).rstrip(), payload)
    return payload


if __name__ == "__main__":
    main()
