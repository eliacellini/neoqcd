"""Block-region plaquettes of main_orex_fermions.py runs with --region-plaquettes: core - outside and
margin - outside per rung, O-REX minus REX per pair of runs, pooled over rungs and over pairs, in time
windows, and at c = 1 alone (doc/fermions.md 5j "Full ladder", bullet "Regions").

Regions (main_orex_fermions.py): each plaquette counted at its base site; core = block sites of depth >=
margin, margin = the rest of the block, outside = the rest of the lattice. Per run and rung the series
D(t, ladder) = P_core - P_outside (and P_margin - P_outside) of the slot carrying the rung after step t,
steps >= --cut; its mean with the error of the delete-one-block jackknife over --bins consecutive time
blocks per ladder. "All rungs" is the mean over the slots at each step (= the mean over rungs), so the
correlation between rungs is in its error. Pairs: O-REX - REX, errors added in quadrature; pooled over
pairs by inverse variance (chi^2, dof = pairs - 1).
Windows: the post-cut steps cut into --windows equal parts, the all-rung difference in each (--window-bins
blocks per ladder, default max(2, bins // windows)), pooled over pairs; a weighted straight line through
the windows tests the hypothesis of a transient (a negative core difference that decays: slope > 0, last
window 0). c = 1: core - outside must be 0 in every run; chi^2 of the runs against 0 gives a factor
max(1, sqrt(chi^2/n)) that also corrects the pooled all-rung differences ("corrected").

Usage: region_plaquette.py REX_RUN:OREX_RUN [...] [--cut 40] [--bins 8] [--windows 4] [--window-bins N]
       [--out PREFIX]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # _load next to this file, also under python -I

import numpy as np  # noqa: E402

from _load import (block_jackknife, default_prefix, fmt, load_history, load_region, pool, post_cut,  # noqa: E402
                   rung_series, sigma, top_rung, write_outputs)

QUANTITIES = ("core", "margin")  # minus outside


def mean_err(y, bins):
    """Per quantity of y (steps, ladders, 2): (mean, block-jackknife error)."""
    return [block_jackknife(y[..., q], bins) for q in range(len(QUANTITIES))]


def analyse_run(run, cut, bins, windows, window_bins):
    h = load_history(run)
    reg = load_region(run, h["n_chains"])
    n = min(h["n_steps"], reg["plaquette"].shape[0])
    if reg["plaquette"].shape[0] != h["n_steps"]:  # a kill between the two writes of write_outputs
        print(f"WARNING: {run}: {reg['plaquette'].shape[0]} region rows, {h['n_steps']} history steps; using {n}")
    steps = post_cut(n, cut, run)
    P = reg["plaquette"][steps]  # (steps, slots, ladders, 3)
    #  o---o---o---o   core | margin | outside:
    #  |   |###|   |   the plaquettes counted at
    #  o---o---o---o   their base sites
    D = np.stack([P[..., 0] - P[..., 2], P[..., 1] - P[..., 2]], axis=-1)  # (steps, slots, ladders, 2)
    labels = h["labels"][steps]
    rungs = [mean_err(rung_series(labels, D, r), bins) for r in range(h["n_rungs"])]
    all_rungs = D.mean(axis=1)  # (steps, ladders, 2)
    parts = np.array_split(np.arange(steps.size), windows)
    win = [{"steps": [int(steps[i[0]]), int(steps[i[-1]])], "centre": float(steps[i].mean()),
            "values": mean_err(all_rungs[i], window_bins)} for i in parts]
    return {"run": str(run), "name": Path(run).name, "steps": [int(steps[0]), int(steps[-1])],
            "n_chains": h["n_chains"], "ladder": h["ladder"].tolist(), "top": top_rung(h["ladder"]),
            "sites": None if reg["sites"] is None else reg["sites"].tolist(), "rungs": rungs,
            "all_rungs": mean_err(all_rungs, bins), "windows": win}


def diff(a, b):
    """(value, error) of a - b, independent runs."""
    return a[0] - b[0], (a[1] ** 2 + b[1] ** 2) ** 0.5


def line_fit(x, y, e):
    """Weighted straight line y = a + b x: (b, error of b, chi^2 of the constant fit, dof)."""
    w = 1.0 / np.asarray(e) ** 2
    x, y = np.asarray(x), np.asarray(y)
    xm = (w * x).sum() / w.sum()
    b = (w * (x - xm) * y).sum() / (w * (x - xm) ** 2).sum()
    eb = 1.0 / np.sqrt((w * (x - xm) ** 2).sum())
    c = pool(y, e)
    return float(b), float(eb), c["chi2"], c["dof"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("pairs", nargs="+", help="REX_RUN:OREX_RUN")
    p.add_argument("--cut", type=int, default=40, help="first step used, counted from the first therm step")
    p.add_argument("--bins", type=int, default=8, help="time blocks per ladder")
    p.add_argument("--windows", type=int, default=4, help="equal time windows after the cut")
    p.add_argument("--window-bins", type=int, default=None, help="time blocks per ladder in a window "
                   "(default max(2, bins // windows))")
    p.add_argument("--out", default=None, help="output prefix (default: <parent of the first run>/region_plaquette)")
    args = p.parse_args(argv)
    pairs = []
    for spec in args.pairs:
        rex, sep, orex = spec.partition(":")
        if not sep or not rex or not orex:
            p.error(f"pair {spec!r}: expected REX_RUN:OREX_RUN")
        pairs.append((rex, orex))
    runs = list(dict.fromkeys(r for pr in pairs for r in pr))
    win_bins = args.window_bins or max(2, args.bins // args.windows)
    res = {r: analyse_run(r, args.cut, args.bins, args.windows, win_bins) for r in runs}
    ladder = res[runs[0]]["ladder"]
    top = res[runs[0]]["top"]
    S = 1e4  # tables in units of 1e-4

    # c = 1 alone: 0 expected in every run; the chi^2 against 0 gives the correction factor per quantity
    c1 = {r: [x["rungs"][x["top"]][q] for q in range(2)] for r, x in res.items()}
    chi2 = [float(sum((v[q][0] / v[q][1]) ** 2 for v in c1.values())) for q in range(2)]
    factor = [max(1.0, (c / len(c1)) ** 0.5) for c in chi2]

    out_pairs, lines = [], [f"region plaquettes, O-REX - REX; cut {args.cut}, {args.bins} time blocks per ladder, "
                            f"{args.windows} windows of {win_bins} blocks per ladder; values in 1e-4", ""]
    for rex, orex in pairs:
        a, b = res[rex], res[orex]
        rows = [[diff(b["rungs"][r][q], a["rungs"][r][q]) for q in range(2)] for r in range(len(ladder))]
        allr = [diff(b["all_rungs"][q], a["all_rungs"][q]) for q in range(2)]
        win = [[diff(wb["values"][q], wa["values"][q]) for q in range(2)] for wa, wb in zip(a["windows"], b["windows"])]
        out_pairs.append({"rex": a["name"], "orex": b["name"], "rungs": rows, "all_rungs": allr, "windows": win,
                          "window_steps": [w["steps"] for w in b["windows"]]})
        lines.append(f"pair {a['name']} (REX, steps {a['steps'][0]}-{a['steps'][1]}) : {b['name']} (O-REX, steps "
                     f"{b['steps'][0]}-{b['steps'][1]})")
        lines.append(f"  {'rung':>4} {'c':>6}  {'REX core':>11} {'O-REX core':>11} {'diff core':>11} {'sigma':>6}   "
                     f"{'REX margin':>11} {'O-REX margin':>12} {'diff margin':>11} {'sigma':>6}")
        for r in range(len(ladder)):
            cells = []
            for q in range(2):
                d = rows[r][q]
                cells.append(f"{fmt(*a['rungs'][r][q], S):>11} {fmt(*b['rungs'][r][q], S):>11} {fmt(*d, S):>11} "
                             f"{sigma(*d):+6.1f}")
            lines.append(f"  {r:4d} {ladder[r]:6.3f}  {cells[0]}   {cells[1]}")
        cells = [f"{fmt(*a['all_rungs'][q], S):>11} {fmt(*b['all_rungs'][q], S):>11} {fmt(*allr[q], S):>11} "
                 f"{sigma(*allr[q]):+6.1f}" for q in range(2)]
        lines.append(f"  {'all':>4} {'':6}  {cells[0]}   {cells[1]}\n")

    def pooled(get):
        return [pool([get(pr)[q][0] for pr in out_pairs], [get(pr)[q][1] for pr in out_pairs]) for q in range(2)]

    pool_all = pooled(lambda pr: pr["all_rungs"])
    pool_rungs = [pooled(lambda pr, r=r: pr["rungs"][r]) for r in range(len(ladder))]
    pool_win = [pooled(lambda pr, w=w: pr["windows"][w]) for w in range(args.windows)]
    centres = [float(np.mean([res[o]["windows"][w]["centre"] for _, o in pairs])) for w in range(args.windows)]

    lines.append(f"pooled over {len(pairs)} pair(s), O-REX - REX; corrected = error x the c = 1 factor (end)")
    lines.append(f"  {'rung':>4} {'c':>6}" + f"  {'core':>11} {'sigma':>6} {'chi2/dof':>9} " + f"  {'margin':>11} "
                 f"{'sigma':>6} {'chi2/dof':>9}")
    for r in range(len(ladder)):
        cells = [f"{fmt(q['value'], q['error'], S):>11} {sigma(q['value'], q['error']):+6.1f} "
                 f"{q['chi2']:5.2f}/{q['dof']:<3d}"
                 for q in pool_rungs[r]]
        lines.append(f"  {r:4d} {ladder[r]:6.3f}  {cells[0]}   {cells[1]}")
    for q, name in enumerate(QUANTITIES):
        x = pool_all[q]
        ec = x["error"] * factor[q]
        lines.append(f"  all rungs, {name} - outside: {fmt(x['value'], x['error'], S)}, "
                     f"{sigma(x['value'], x['error']):+.1f} sigma (chi2 {x['chi2']:.2f}/{x['dof']}); corrected "
                     f"x{factor[q]:.2f}: {fmt(x['value'], ec, S)}, {sigma(x['value'], ec):+.1f} sigma")

    trend = []
    lines.append("\ntime windows, all rungs, pooled over pairs (O-REX - REX)")
    lines.append(f"  {'window':>6} {'steps':>11}  {'core':>11} {'sigma':>6}   {'margin':>11} {'sigma':>6}")
    for w in range(args.windows):
        st = out_pairs[0]["window_steps"][w]
        cells = [f"{fmt(q['value'], q['error'], S):>11} {sigma(q['value'], q['error']):+6.1f}" for q in pool_win[w]]
        lines.append(f"  {w:6d} {st[0]:5d}-{st[1]:<5d}  {cells[0]}   {cells[1]}")
    for q, name in enumerate(QUANTITIES):
        v = [pool_win[w][q]["value"] for w in range(args.windows)]
        e = [pool_win[w][q]["error"] for w in range(args.windows)]
        slope, es, chi2c, dofc = line_fit(centres, v, e) if args.windows > 1 else (np.nan, np.nan, np.nan, 0)
        t = {"quantity": name, "slope_per_100_steps": 100 * slope, "slope_error": 100 * es,
             "slope_sigma": sigma(slope, es), "chi2_constant": chi2c, "dof_constant": dofc,
             "first_sigma": sigma(v[0], e[0]), "last_sigma": sigma(v[-1], e[-1])}
        trend.append(t)
        lines.append(f"  {name}: slope {fmt(t['slope_per_100_steps'], t['slope_error'], S)} e-4 per 100 steps "
                     f"({t['slope_sigma']:+.1f} sigma), constant chi2 {chi2c:.1f}/{dofc}, first window "
                     f"{t['first_sigma']:+.1f} sigma, last window {t['last_sigma']:+.1f} sigma")

    lines.append(f"\nc = 1 rung (c = {ladder[top]:g}) alone, every run, 0 expected")
    for r, v in c1.items():
        lines.append(f"  {res[r]['name']:>12}  core {fmt(*v[0], S):>11} {sigma(*v[0]):+5.1f} sigma   "
                     f"margin {fmt(*v[1], S):>11} {sigma(*v[1]):+5.1f} sigma")
    lines.append(f"  chi2 against 0: core {chi2[0]:.1f} / {len(c1)} (factor {factor[0]:.2f}), "
                 f"margin {chi2[1]:.1f} / {len(c1)} (factor {factor[1]:.2f})")

    payload = {"cut": args.cut, "bins": args.bins, "windows": args.windows, "window_bins": win_bins,
               "units": "plaquette (tables in 1e-4)",
               "quantities": ["core - outside", "margin - outside"], "ladder": ladder, "runs": list(res.values()),
               "pairs": out_pairs, "pooled_rungs": pool_rungs, "pooled_all_rungs": pool_all, "pooled_windows": pool_win,
               "window_centres": centres, "trend": trend,
               "c1": {"values": {res[r]["name"]: v for r, v in c1.items()}, "chi2": chi2, "n": len(c1),
                      "factor": factor}}
    write_outputs(args.out or default_prefix(runs, "region_plaquette"), "\n".join(lines).rstrip(), payload)
    return payload


if __name__ == "__main__":
    main()
