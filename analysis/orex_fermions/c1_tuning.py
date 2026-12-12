"""Block-HMC tuning test of main_orex_fermions.py: C(1) = 2 Var W_gauge(K=2) / Var W_gauge(K=1) - 1 per edge,
the correlation of the work increments of two successive block updates (doc/fermions.md 5j "Block-HMC tuning
and K scan", L_d = 2 and L_d = 3). The runs are the tuning runs of `MODE=ladder` with the top three rungs,
`--orex-steps 1,2` (K = 1 and 2 alternating) and several ladders per run; one job = one block-HMC setting,
its runs = seeds. A generalisation of plot/orex_fermions_K/hmc_tuning_scan.py (same estimator, the job
folders as arguments).

Per job (LABEL=JOBDIR, the run folders are JOBDIR/<run>/):
- C(1) per edge (two edges), Var W_gauge pooled over the post-cut rows of an edge, a K and a direction, then
  averaged over up and down. Errors: a bootstrap over the runs (500 resamples, seed 2, as the L_d = 2 script)
  and a delete-one-ladder jackknife over all ladders of all runs; quote the larger. Also their mean over the
  two edges;
- block-HMC acceptance at K = 2 (accepted trajectories / updates), per edge and per run;
- A, Var W_Schur, <e^-W_pair> and <W_pair> - Var/2 per K from acceptance_work.analyse_K (4 time blocks per
  ladder);
- cost per K from steps.csv (seconds per step, protocol seconds per attempt: block, Schur) and the "K 2 cost"
  line of each run log, if present.

Usage: c1_tuning.py LABEL=JOBDIR [LABEL=JOBDIR ...] [--cut 40]

Commands of 11 December (L_d = 3, margin 4; D = a local copy of ferm_runs/ld3_e/output/orex_fermions
without *.pt; S = the same of ferm_runs/scal_e/output/orex_fermions for the L_d = 2 check):
    python3 -I analysis/orex_fermions/c1_tuning.py t1n5=$D/ladder_66836276 t3n15=$D/ladder_66836283
    python3 -I analysis/orex_fermions/c1_tuning.py t3n12=$S/ladder_66634637 t1n3=$S/ladder_66634631
The second line reproduces the tau 3, 12 and tau 1, 3 rows of the L_d = 2 table (C(1) 0.22(5)/0.16(3) and
0.41(4)/0.57(5) with the bootstrap errors, block acceptance 0.95 and 0.88, A(K=2) 0.481 and 0.443).
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # _load next to this file, also under python -I

import numpy as np  # noqa: E402

from _load import fmt, load_attempts, load_steps  # noqa: E402
from acceptance_work import analyse_K  # noqa: E402

N_BOOT, BOOT_SEED = 500, 2


def load_job(job, cut):
    """Post-cut attempts of every run folder of the job; ladder of run i -> ladder + 1000 i."""
    runs = []
    for i, p in enumerate(sorted(q for q in Path(job).iterdir() if (q / "attempts.npz").exists())):
        a = load_attempts(p)
        keep = (a["step"] >= cut) & (a["therm"] == 0)
        a = {k: v[keep] for k, v in a.items()}
        a["chain"] = a["chain"] + 1000 * i
        a["_dir"] = p
        runs.append(a)
    return runs


def c1(runs, keep=None):
    """{edge: (C(1), Var W_gauge(K=1), Var W_gauge(K=2))} for edges 0 and 1; keep(run) -> row mask."""
    out = {}
    for e in (0, 1):
        v = {}
        for K in (1, 2):
            v[K] = np.mean([np.concatenate([r["gauge"][(r["pair"] == e) & (r["n_step"] == K) & (r["up"] == u)
                                                       & (keep(r) if keep else True)] for r in runs]).var()
                            for u in (True, False)])
        out[e] = (2 * v[2] / v[1] - 1, v[1], v[2])
    return out


def errors(runs):
    """Bootstrap over runs and delete-one-ladder jackknife of C(1): per edge and for the mean of the edges."""
    rng = np.random.default_rng(BOOT_SEED)
    # [:·:]  the bootstrap rolls the runs again, five hundred times
    bs = [c1([runs[i] for i in rng.integers(0, len(runs), len(runs))]) for _ in range(N_BOOT)]
    boot = [float(np.std([b[e][0] for b in bs])) for e in (0, 1)]
    boot_mean = float(np.std([0.5 * (b[0][0] + b[1][0]) for b in bs]))
    ladders = np.unique(np.concatenate([r["chain"] for r in runs]))
    jk = np.array([[c1(runs, lambda r, c=c: r["chain"] != c)[e][0] for e in (0, 1)] for c in ladders])
    n = ladders.size
    jack = np.sqrt((n - 1) / n * ((jk - jk.mean(axis=0)) ** 2).sum(axis=0))
    jack_mean = float(np.sqrt((n - 1) / n * ((jk.mean(axis=1) - jk.mean()) ** 2).sum()))
    return boot, boot_mean, [float(x) for x in jack], jack_mean, int(n)


def analyse_job(label, job, cut):
    runs = load_job(job, cut)
    if not runs:
        return [f"{label}: no runs in {job}"]
    est = c1(runs)
    boot, boot_mean, jack, jack_mean, n_lad = errors(runs)
    cat = {k: np.concatenate([r[k] for r in runs]) for k in runs[0] if k != "_dir"}
    k2 = cat["n_step"] == 2

    def bacc(mask):
        return float(cat["block_accepted"][mask].sum() / cat["n_updates"][mask].sum())

    lines = [f"== {label} ({job}): {len(runs)} runs, {n_lad} ladders, cut {cut}"]
    for e in (0, 1):
        lines.append(f"   edge {e}: C(1) {est[e][0]:.3f} (+-{boot[e]:.3f} bootstrap runs, +-{jack[e]:.3f} jackknife "
                     f"ladders)  Var W_gauge K1 {est[e][1]:.3f} K2 {est[e][2]:.3f}")
    lines.append(f"   mean of edges: C(1) {0.5 * (est[0][0] + est[1][0]):.3f} (+-{boot_mean:.3f} bootstrap, "
                 f"+-{jack_mean:.3f} jackknife)")
    per_run = [round(float(r["block_accepted"][r["n_step"] == 2].sum() / r["n_updates"][r["n_step"] == 2].sum()), 4)
               for r in runs]
    lines.append(f"   block acc (K=2) {bacc(k2):.4f}; per edge "
                 f"{[round(bacc(k2 & (cat['pair'] == e)), 4) for e in (0, 1)]}; per run {per_run}")
    for K in (1, 2):
        rk = analyse_K(cat, K, 4)
        me, pe = rk["mean_over_edges"], rk["per_edge"]

        def two(s):
            return ", ".join(fmt(pe[s]["value"][i], pe[s]["error"][i]) for i in range(2))

        lines.append(f"   K{K}: A {fmt(me['acceptance']['value'], me['acceptance']['error'])} (edges {two('acceptance')}); "
                     f"Var W_Schur {me['schur_var']['value']:.4f}; <e^-W_pair> {two('exp_pair')}; <W>-V/2 "
                     f"{two('pair_mean_minus_half_var')}; attempts/edge {rk['attempts_per_edge']}")
    for K in (1, 2):
        tot = dict.fromkeys(("wall_s", "swap_proposed", "protocol_s", "block_s", "schur_s"), 0.0)
        n = 0
        for r in runs:
            s = load_steps(r["_dir"])
            k = (s["step"] >= cut) & (s["therm"] == 0) & (s["n_step"] == K)
            for c in tot:
                tot[c] += s[c][k].sum()
            n += int(k.sum())
        att = tot["swap_proposed"]
        lines.append(f"   cost K{K}: {tot['wall_s'] / n:.2f} s/step, protocol {tot['protocol_s'] / att:.3f} s/attempt "
                     f"(block {tot['block_s'] / att:.3f}, Schur {tot['schur_s'] / att:.3f}), {att / n:.1f} attempts/step, "
                     f"{n} steps")
    for log in sorted(Path(job).glob("*.log")):
        m = re.search(r"K 2 cost: ([\d.]+) s/attempt.*?([\d.]+) block solves/attempt, ([\d.]+) s/step", log.read_text())
        if m:
            lines.append(f"   log {log.name}: K2 protocol {m.group(1)} s/attempt, {m.group(2)} block solves/attempt, "
                         f"{m.group(3)} s/step")
    return lines


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("jobs", nargs="+", help="LABEL=JOBDIR (one block-HMC setting per job)")
    p.add_argument("--cut", type=int, default=40, help="first step used, counted from the first therm step")
    args = p.parse_args(argv)
    for spec in args.jobs:
        label, _, job = spec.partition("=")
        if not job:
            p.error(f"{spec!r}: expected LABEL=JOBDIR")
        print("\n".join(analyse_job(label, job, args.cut)))


if __name__ == "__main__":
    main()
