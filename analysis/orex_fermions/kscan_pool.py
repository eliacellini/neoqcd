"""K-scan numbers of main_orex_fermions.py runs pooled over the seeds of one setting: swap acceptance,
works, Jarzynski checks, block-HMC acceptance and cost (doc/fermions.md 5j "Block-HMC tuning and K scan
(16^4, L_d = 3)"; plot/orex_fermions_K/ld3_kscan_2026-12-11.md).

Each LABEL=RUN,RUN,... is one setting (K, margin, block HMC); its runs are independent ladders (seeds, start
sets). The attempts of the runs (step >= --cut, therm = 0) are concatenated, with the ladder index of run i
shifted by 1000 i, and passed to acceptance_work.analyse_K. So:
- acceptance per edge and its mean over the edges, error = the larger of the delete-one-block jackknife over
  --bins time blocks per ladder and the spread of the per-ladder acceptances / sqrt(ladders) (with one ladder
  per run, the spread over the runs);
- Var W_gauge, Var W_Schur, Var W_pair per replica as in acceptance_work.py, averaged over the edges;
- Jarzynski summary: the mean over the edges of <e^-W_pair> and of <W_pair> - Var W_pair / 2, with the same
  time-block jackknife (at Var W_pair >~ 2 the tail of e^-W is undersampled and this error is too small);
- block-HMC acceptance = accepted block trajectories / updates, over all rows of the setting;
- cost from steps.csv (post-cut steps of that K): seconds per step and per swap attempt (global HMC included),
  protocol seconds per attempt (block, Schur).
Output: a text report per setting and edge on stdout; --json the full results; --markdown one row per
setting (A, edge 0 and last edge, Var W_gauge, Var W_Schur, block acc, s/attempt (protocol), post-cut steps
per run, Jarzynski summary).

Usage: kscan_pool.py LABEL=RUN,RUN,... [LABEL=...] [--cut 40] [--bins 4] [--json FILE] [--markdown FILE]

Commands of 11 December (L_d = 3; D = a local copy of ferm_runs/ld3_e/output/orex_fermions without *.pt,
R = a copy of ferm_runs/scal_e/output/orex_fermions/ladder_66483868; numpy only):
    PY="python3 -I"
    $PY analysis/orex_fermions/kscan_pool.py \
      k1=$R/a_rex,$D/ladder_66840632/rexc \
      m4k2=$D/ladder_66837824/m4k2a,$D/ladder_66839393/m4k2b \
      m4k4=$D/ladder_66837824/m4k4a,$D/ladder_66839393/m4k4b \
      m4k8=$D/ladder_66837824/m4k8a,$D/ladder_66839393/m4k8b \
      m4k16=$D/ladder_66837824/m4k16a,$D/ladder_66839393/m4k16b \
      m4k32=$D/ladder_66838020/m4k32a,$D/ladder_66839633/m4k32b,$D/ladder_66840632/m4k32c \
      m5k8=$D/ladder_66838020/m5k8a,$D/ladder_66839633/m5k8b \
      m5k16=$D/ladder_66838020/m5k16a,$D/ladder_66839633/m5k16b,$D/ladder_66840632/m5k16c \
      m5k32=$D/ladder_66838020/m5k32a,$D/ladder_66839633/m5k32b,$D/ladder_66840632/m5k32c \
      --json scan_all.json --markdown table_scan.md
    $PY analysis/orex_fermions/kscan_pool.py t3m5k3=$D/ladder_66841294/t3m5k3a,$D/ladder_66841294/t3m5k3b \
      t3m5k6=$D/ladder_66841294/t3m5k6a,$D/ladder_66841294/t3m5k6b --json scan_t3.json
A single run is a setting of its own (e.g. m5k16c=$D/ladder_66840632/m5k16c) for the per-run Jarzynski
numbers. The L_d = 2 comparison used the same script on ferm_runs/scal_e/output/orex_fermions (jobs of the
8 December notes).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # _load next to this file, also under python -I

import numpy as np  # noqa: E402

from _load import clean, fmt, jackknife, load_attempts, load_steps, row_blocks  # noqa: E402
from acceptance_work import analyse_K  # noqa: E402

COST_FIELDS = ("wall_s", "protocol_s", "block_s", "schur_s", "swap_proposed", "hmc_acceptance", "n_step", "step")


def load_setting(runs, cut):
    """Post-cut attempts of the runs concatenated (ladder of run i -> ladder + 1000 i), the post-cut
    steps.csv columns of each run and the number of post-cut steps per run."""
    parts, costs, steps_post = [], [], []
    #  o---o---o
    #  |   |   |   one ladder per run, laid side by side
    #  o---o---o
    for i, run in enumerate(runs):
        a = load_attempts(run)
        keep = (a["step"] >= cut) & (a["therm"] == 0)
        a = {k: v[keep] for k, v in a.items()}
        a["chain"] = a["chain"] + 1000 * i
        parts.append(a)
        s = load_steps(run)
        k = (s["step"] >= cut) & (s["therm"] == 0)
        steps_post.append(int(k.sum()))
        costs.append({c: s[c][k] for c in COST_FIELDS})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, costs, steps_post


def jarzynski_mean(b, bins):
    """Mean over the edges of <e^-W_pair> and of <W_pair> - Var W_pair / 2 (and the median over the edges of
    <e^-W_pair>), with the time-block jackknife of analyse_K."""
    ids = row_blocks(b["step"], b["chain"], bins)
    edges = np.unique(b["pair"])

    def stat(mask):
        ex, off = [], []
        for k in edges:
            m = mask & (b["pair"] == k)
            wp = b["work"][m & b["up"]] + b["work"][m & ~b["up"]]  # up and down rows in the same order
            ex.append(np.exp(-wp).mean())
            off.append(wp.mean() - 0.5 * wp.var(ddof=1))
        return np.array([np.mean(ex), np.mean(off), np.median(ex)])

    v, e = jackknife(stat, ids)
    return {"exp_pair": [float(v[0]), float(e[0])], "offset": [float(v[1]), float(e[1])],
            "median_exp_pair": float(v[2])}


def cost(costs, K):
    cs = [{c: v[x["n_step"] == K] for c, v in x.items()} for x in costs]
    wall = sum(c["wall_s"].sum() for c in cs)
    att = sum(c["swap_proposed"].sum() for c in cs)
    n = sum(c["wall_s"].size for c in cs)
    prot = sum(c["protocol_s"].sum() for c in cs)
    return {"s_per_step": wall / n, "s_per_attempt": wall / att, "protocol_s_per_attempt": prot / att,
            "block_s_per_attempt": sum(c["block_s"].sum() for c in cs) / att,
            "schur_s_per_attempt": sum(c["schur_s"].sum() for c in cs) / att,
            "hmc_s_per_step": (wall - prot) / n, "attempts_per_step": att / n, "steps": int(n),
            "hmc_acc": float(np.mean(np.concatenate([c["hmc_acceptance"] for c in cs])))}


def analyse_setting(runs, cut, bins):
    a, costs, steps_post = load_setting(runs, cut)
    out = {}
    for K in sorted(set(int(k) for k in a["n_step"])):
        r = analyse_K(a, K, bins)
        b = {k: v[a["n_step"] == K] for k, v in a.items()}
        r["jarzynski_mean"] = jarzynski_mean(b, bins)
        upd = b["n_updates"].sum()
        r["block_acc_all"] = float(b["block_accepted"].sum() / upd) if upd > 0 else float("nan")
        r["cost"] = cost(costs, K)
        out[K] = r
    return out, steps_post


def report(label, runs, steps_post, K, r):
    pe, me, c, jm = r["per_edge"], r["mean_over_edges"], r["cost"], r["jarzynski_mean"]
    lines = [f"== {label} K {K}: runs {[Path(x).name for x in runs]}, post-cut steps {steps_post}, "
             f"{min(r['attempts_per_edge'])}-{max(r['attempts_per_edge'])} attempts/edge, ladders {r['ladders']}",
             f"   mean A {fmt(me['acceptance']['value'], me['acceptance']['error'])}  Var W_gauge "
             f"{fmt(me['gauge_var']['value'], me['gauge_var']['error'])}  Var W_Schur "
             f"{fmt(me['schur_var']['value'], me['schur_var']['error'])}  Var W_pair "
             f"{fmt(me['pair_var']['value'], me['pair_var']['error'])}  block acc {r['block_acc_all']:.3f}",
             f"   cost: {c['s_per_step']:.2f} s/step (HMC {c['hmc_s_per_step']:.2f}), {c['s_per_attempt']:.3f} s/attempt, "
             f"protocol {c['protocol_s_per_attempt']:.3f} (block {c['block_s_per_attempt']:.3f}, Schur "
             f"{c['schur_s_per_attempt']:.3f}), {c['attempts_per_step']:.2f} att/step, HMC acc {c['hmc_acc']:.3f}",
             f"   Jarzynski over edges: mean <e^-W_pair> {fmt(*jm['exp_pair'])} (median {jm['median_exp_pair']:.3f}), "
             f"mean <W_pair>-Var/2 {fmt(*jm['offset'])}",
             f"   {'e':>3} {'c_k->c_k+1':>13} {'A':>10} {'VarWg':>10} {'VarWs':>10} {'<Wp>-V/2':>10} {'<e^-Wp>':>10} "
             f"{'blk':>6}"]
    for i, k in enumerate(r["edges"]):
        def cell(s):
            return fmt(pe[s]["value"][i], pe[s]["error"][i])
        lines.append(f"   {k:3d} {r['c_start'][i]:.3f}->{r['c_target'][i]:.3f} {cell('acceptance'):>10} "
                     f"{cell('gauge_var'):>10} {cell('schur_var'):>10} {cell('pair_mean_minus_half_var'):>10} "
                     f"{cell('exp_pair'):>10} {pe['block_acceptance']['value'][i]:6.3f}")
    return lines


def markdown_row(label, steps_post, r):
    pe, me, c, jm = r["per_edge"], r["mean_over_edges"], r["cost"], r["jarzynski_mean"]
    acc = pe["acceptance"]
    ba = r["block_acc_all"]
    return (f"| {label} | {fmt(me['acceptance']['value'], me['acceptance']['error'])} | "
            f"{fmt(acc['value'][0], acc['error'][0])} | {fmt(acc['value'][-1], acc['error'][-1])} | "
            f"{fmt(me['gauge_var']['value'], me['gauge_var']['error'])} | "
            f"{fmt(me['schur_var']['value'] or 0.0, me['schur_var']['error'] or 0.0)} | "
            f"{'-' if not np.isfinite(ba) else f'{ba:.3f}'} | {c['s_per_attempt']:.2f} ({c['protocol_s_per_attempt']:.2f}) | "
            f"{'+'.join(str(x) for x in steps_post)} | {fmt(*jm['exp_pair'])} | {fmt(*jm['offset'])} |")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("settings", nargs="+", help="LABEL=RUN,RUN,... (the runs of one setting)")
    p.add_argument("--cut", type=int, default=40, help="first step used, counted from the first therm step")
    p.add_argument("--bins", type=int, default=4, help="time blocks per ladder")
    p.add_argument("--json", default=None, help="write the full results here")
    p.add_argument("--markdown", default=None, help="write one table row per setting here")
    args = p.parse_args(argv)
    res, lines = {}, []
    rows = ["| setting | A | A edge 0 | A last edge | Var W_gauge | Var W_Schur | block acc | s/attempt (protocol) | "
            "post-cut steps | <e^-W_pair> | <W_pair> - Var/2 |", "|" + "---|" * 11]
    for spec in args.settings:
        label, _, members = spec.partition("=")
        if not members:
            p.error(f"{spec!r}: expected LABEL=RUN,RUN,...")
        runs = members.split(",")
        out, steps_post = analyse_setting(runs, args.cut, args.bins)
        res[label] = {"runs": runs, "steps_post_cut": steps_post, "per_K": out}
        for K, r in out.items():
            lines += report(label, runs, steps_post, K, r)
            rows.append(markdown_row(label if len(out) == 1 else f"{label} K {K}", steps_post, r))
    print("\n".join(lines))
    if args.json:
        Path(args.json).write_text(json.dumps(clean(res), indent=1) + "\n")
    if args.markdown:
        Path(args.markdown).write_text("\n".join(rows) + "\n")
        print("\n".join(rows))
    return res


if __name__ == "__main__":
    main()
