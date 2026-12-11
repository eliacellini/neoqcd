"""Swap acceptance, works, Jarzynski checks, HMC and block-HMC acceptance and cost of main_orex_fermions.py
runs, per run and protocol length K (attempts.npz, steps.csv, replica_history.npz; doc/fermions.md 5j and
plot/orex_fermions_K/notes_2026-12-08.md).

Rows: attempts.npz entries with step >= --cut and therm = 0, one per protocol replica; an attempt on edge
k (rungs c_k, c_k+1) has an up row (c_k -> c_k+1) and a down row, stored in the same order.
- Acceptance A_k: mean of the pair's decision over the attempts; error the larger of the jackknife over
  --bins time blocks per ladder and the spread of the per-ladder acceptances / sqrt(ladders).
- Works per replica: mean and Var of W_gauge and W_Schur over all post-cut rows of an edge and a direction,
  then averaged over the two directions; W_pair = W_up + W_down. Errors: delete-one-block jackknife, the
  variance recomputed on all rows of the remaining blocks (never averaged inside short blocks: biased low).
- Jarzynski: <exp(-W_up)> = Z_k+1/Z_k and <exp(-W_down)> = Z_k/Z_k+1, so their product and <exp(-W_pair)>
  are 1; <W_pair> - Var W_pair / 2 is 0 for Gaussian works.
- Block HMC (K > 1): accepted block trajectories / updates, and the mean of the per-replica rms of dH
  (the dH of each block trajectory is not stored, so <exp(-dH)> of the block HMC is not available).
- HMC: the step acceptance of steps.csv and <exp(-dH)> of the trajectories (replica_history exp_minus_dH),
  time-block jackknife. Cost from steps.csv: seconds per step, and per swap attempt (total, protocol).

Usage: acceptance_work.py RUN [RUN ...] [--cut 40] [--bins 4] [--out PREFIX]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # _load next to this file, also under python -I

import numpy as np  # noqa: E402

from _load import (block_jackknife, default_prefix, fmt, jackknife, load_attempts, load_history,  # noqa: E402
                   load_meta, load_steps, row_blocks, write_outputs)

EDGE_STATS = ("acceptance", "gauge_mean", "gauge_var", "schur_mean", "schur_var", "pair_mean", "pair_var",
              "exp_up", "exp_down", "exp_product", "exp_pair", "pair_mean_minus_half_var", "block_acceptance",
              "block_dH_rms")
MEAN_STATS = ("acceptance", "gauge_var", "schur_var", "pair_var")  # averaged over the edges


def edge_stats(a, mask, k):
    """EDGE_STATS of edge k over the rows in mask."""
    m = mask & (a["pair"] == k)
    u, d = m & a["up"], m & ~a["up"]
    if u.sum() < 2 or u.sum() != d.sum():
        return np.full(len(EDGE_STATS), np.nan)
    wu, wd = a["work"][u], a["work"][d]
    wp = wu + wd  # the up and down rows of an attempt are stored in the same order
    upd = a["n_updates"][m].sum()

    def two(x):  # per replica: mean of the two directions
        return 0.5 * (x[u].mean() + x[d].mean())

    def two_var(x):  # per replica: variance within a direction (opposite means), then averaged
        return 0.5 * (x[u].var(ddof=1) + x[d].var(ddof=1))

    eu, ed = np.exp(-wu).mean(), np.exp(-wd).mean()
    rms = a["block_dH_rms"][m]
    rms = rms[np.isfinite(rms)].mean() if np.isfinite(rms).any() else np.nan
    return np.array([a["accepted"][u].mean(), two(a["gauge"]), two_var(a["gauge"]), two(a["schur"]),
                     two_var(a["schur"]), wp.mean(), wp.var(ddof=1), eu, ed, eu * ed, np.exp(-wp).mean(),
                     wp.mean() - 0.5 * wp.var(ddof=1), a["block_accepted"][m].sum() / upd if upd > 0 else np.nan, rms])


def analyse_K(a, K, bins):
    b = {k: v[a["n_step"] == K] for k, v in a.items()}
    edges = np.unique(b["pair"])
    ids = row_blocks(b["step"], b["chain"], bins)
    n_e, n_s = len(edges), len(EDGE_STATS)
    cols = [EDGE_STATS.index(s) for s in MEAN_STATS]

    def stat(mask):
        per = np.array([edge_stats(b, mask, k) for k in edges])  # (edges, stats)
        return np.concatenate([per.reshape(-1), per[:, cols].mean(axis=0)])

    #   \       /
    #    >~~~~~<     the pair either swaps or it does not
    #   /       \
    val, err = jackknife(stat, ids)
    per_v, per_e = val[:n_e * n_s].reshape(n_e, n_s), err[:n_e * n_s].reshape(n_e, n_s)
    mean_v, mean_e = val[n_e * n_s:], err[n_e * n_s:].copy()
    # slow differences between ladders: the acceptance error is at least the spread of the ladder acceptances
    chains = np.unique(b["chain"])
    first_up = [(b["pair"] == k) & b["up"] for k in edges]
    if chains.size > 1:
        acc_c = np.array([[b["accepted"][f & (b["chain"] == c)].mean() for c in chains] for f in first_up])
        per_e[:, 0] = np.fmax(per_e[:, 0], acc_c.std(axis=1, ddof=1) / np.sqrt(chains.size))
        mean_e[0] = max(mean_e[0], acc_c.mean(axis=0).std(ddof=1) / np.sqrt(chains.size))
    return {"K": int(K), "rows": int(b["step"].size), "steps": [int(b["step"].min()), int(b["step"].max())],
            "ladders": int(chains.size), "edges": [int(k) for k in edges],
            "attempts_per_edge": [int(f.sum()) for f in first_up],
            "c_start": [float(b["c_start"][f][0]) for f in first_up],
            "c_target": [float(b["c_target"][f][0]) for f in first_up],
            "per_edge": {s: {"value": per_v[:, i].tolist(), "error": per_e[:, i].tolist()}
                         for i, s in enumerate(EDGE_STATS)},
            "mean_over_edges": {s: {"value": float(mean_v[i]), "error": float(mean_e[i])}
                                for i, s in enumerate(MEAN_STATS)}}


def hmc_and_cost(run, cut, bins, K):
    s = load_steps(run)
    keep = (s["step"] >= cut) & (s["therm"] == 0) & (s["n_step"] == K)
    if not keep.any():
        return {}
    c = {k: v[keep] for k, v in s.items()}
    out = {"steps": int(keep.sum()), "hmc_acceptance": block_jackknife(c["hmc_acceptance"], bins)}
    h = load_history(run)
    st = c["step"].astype(int)
    st = st[st < h["n_steps"]]  # steps.csv is written every step, the history every --save-every
    out["hmc_exp_minus_dH"] = block_jackknife(h["exp_minus_dH"][st].mean(axis=1), bins)  # mean over the slots
    att = c["swap_proposed"].sum()
    out.update({"seconds_per_step": float(c["wall_s"].mean()),
                "hmc_seconds_per_step": float((c["wall_s"] - c["protocol_s"]).mean()),
                "attempts_per_step": float(att / keep.sum()), "seconds_per_attempt": float(c["wall_s"].sum() / att)})
    for part in ("protocol", "block", "schur"):
        out[f"{part}_seconds_per_attempt"] = float(c[f"{part}_s"].sum() / att)
    for part in ("hmc_solves", "schur_replica_solves", "block_replica_solves"):
        out[f"{part}_per_step"] = float(c[part].mean())
    return out


def table(name, option, r):
    pe, me, c = r["per_edge"], r["mean_over_edges"], r["hmc_cost"]

    def cell(s, i):
        return fmt(pe[s]["value"][i], pe[s]["error"][i])

    def mean(s):
        return fmt(me[s]["value"], me[s]["error"])

    head = f"  {'edge':>4} {'c_k -> c_k+1':>14}"
    edge = [f"  {k:4d} {r['c_start'][i]:5.3f} -> {r['c_target'][i]:5.3f}" for i, k in enumerate(r["edges"])]
    out = [f"run {name}: option {option}, K {r['K']}, steps {r['steps'][0]}-{r['steps'][1]}, {r['ladders']} ladders, "
           f"{min(r['attempts_per_edge'])}-{max(r['attempts_per_edge'])} attempts per edge",
           head + "".join(f" {h:>11}" for h in ("A", "<W_gauge>", "Var W_gauge", "<W_Schur>", "Var W_Schur",
                                                 "Var W_pair"))]
    out += [edge[i] + "".join(f" {cell(s, i):>11}" for s in ("acceptance", "gauge_mean", "gauge_var", "schur_mean",
                                                            "schur_var", "pair_var")) for i in range(len(edge))]
    out.append(f"  mean over edges: A {mean('acceptance')}, Var W_gauge {mean('gauge_var')}, Var W_Schur "
               f"{mean('schur_var')}, Var W_pair {mean('pair_var')}")
    out.append(head + "".join(f" {h:>11}" for h in ("<e^-W> up", "down", "product", "<e^-W_pair>", "<W>-VarW/2",
                                                     "block acc", "block dH")))
    out += [edge[i] + "".join(f" {cell(s, i):>11}" for s in ("exp_up", "exp_down", "exp_product", "exp_pair",
                                                            "pair_mean_minus_half_var", "block_acceptance"))
            + f" {pe['block_dH_rms']['value'][i]:11.3f}" for i in range(len(edge))]
    if c:
        out.append(f"  HMC: acceptance {fmt(*c['hmc_acceptance'])}, <exp(-dH)> {fmt(*c['hmc_exp_minus_dH'])}; "
                   f"{c['seconds_per_step']:.2f} s/step (HMC {c['hmc_seconds_per_step']:.2f}), "
                   f"{c['attempts_per_step']:.1f} attempts/step")
        out.append(f"  cost per attempt: {c['seconds_per_attempt']:.3f} s, protocol "
                   f"{c['protocol_seconds_per_attempt']:.3f} s (block {c['block_seconds_per_attempt']:.3f}, "
                   f"Schur {c['schur_seconds_per_attempt']:.3f})")
    return out + [""]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("runs", nargs="+")
    p.add_argument("--cut", type=int, default=40, help="first step used, counted from the first therm step")
    p.add_argument("--bins", type=int, default=4, help="time blocks per ladder (8 Dec notes: 4)")
    p.add_argument("--out", default=None, help="output prefix (default: <parent of the first run>/acceptance_work)")
    args = p.parse_args(argv)
    lines = [f"swap acceptance, works per replica, Jarzynski, HMC and cost; cut {args.cut}, {args.bins} time blocks "
             f"per ladder; block dH = mean of the per-replica rms dH of the block trajectories", ""]
    results = []
    for run in args.runs:
        a = load_attempts(run)
        keep = (a["step"] >= args.cut) & (a["therm"] == 0)
        a = {k: v[keep] for k, v in a.items()}
        entry = {"run": str(run), "name": Path(run).name, "option": load_meta(run).get("parameters", {}).get("option"),
                 "per_K": []}
        for K in sorted(set(int(k) for k in a["n_step"])):
            r = analyse_K(a, K, args.bins)
            r["hmc_cost"] = hmc_and_cost(run, args.cut, args.bins, K)
            entry["per_K"].append(r)
            lines += table(entry["name"], entry["option"], r)
        results.append(entry)
    write_outputs(args.out or default_prefix(args.runs, "acceptance_work"), "\n".join(lines).rstrip(),
                  {"cut": args.cut, "bins": args.bins, "runs": results})
    return results


if __name__ == "__main__":
    main()
