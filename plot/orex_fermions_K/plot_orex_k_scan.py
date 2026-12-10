"""O-REX with N_f = 2 Wilson fermions, 16^4, L_d = 2, full 10-rung ladder c = 0 -> 1, option 1:
swap acceptance against the number of protocol steps K for block-HMC settings and margins.
Usage: python3 plot_orex_k_scan.py <data root> <out stem> [cut]; the data root holds the ladder_<job>/<run>
directories copied from output/orex_fermions (attempts.npz, run_meta.json and the run logs)."""
import json
import re
import sys
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

CUT, BLOCKS = 40, 4
IBM = ["#648FFF", "#785EF0", "#DC267F", "#FE6100", "#FFB000", "#009E73", "#7F7F7F", "#56B4E9"]
STYLE = dict(linestyle="None", linewidth=0.7, mfc="none", markeredgewidth=1.2, markersize=6, capsize=2,
             elinewidth=1, zorder=3)
REX = ["ladder_66483866/a_rex"]  # K = 1 is plain REX, shared by all groups
# group label -> {K: runs}; runs at the same K are pooled
GROUPS = {
    r"margin 4, block HMC $\tau = 1$, 3 steps": {
        2: ["ladder_66614874/e_o1k2"], 3: ["ladder_66614874/f_o1k3"],
        4: ["ladder_66483866/b_o1k4", "ladder_66614874/h_o1k4"], 6: ["ladder_66614874/g_o1k6"],
        8: ["ladder_66483866/c_o1k8"]},
    r"margin 5, block HMC $\tau = 1$, 3 steps": {
        4: ["ladder_66628467/m5a_k4", "ladder_66628467/m5b_k4"],
        8: ["ladder_66628467/m5c_k8", "ladder_66628467/m5d_k8"],
        2: ["ladder_66646270/m5k2", "ladder_66654561/m5k2b"], 3: ["ladder_66646270/m5k3", "ladder_66654561/m5k3b"],
        6: ["ladder_66646270/m5k6", "ladder_66654561/m5k6b"],
        16: ["ladder_66646270/m5k16", "ladder_66647646/m5k16b", "ladder_66647646/m5k16c"],
        32: ["ladder_66647646/m5k32a", "ladder_66647646/m5k32b", "ladder_66654561/m5k32c"],
        64: [f"ladder_66650157/m5k64{x}" for x in "abcd"], 128: [f"ladder_66656673/m5k128{x}" for x in "abcd"]},
    r"margin 5, block HMC $\tau = 3$, 12 steps": {
        2: ["ladder_66646157/t3k2", "ladder_66646271/t3k2b"], 3: ["ladder_66646157/t3k3", "ladder_66646271/t3k3b"],
        4: ["ladder_66646157/t3k4", "ladder_66646271/t3k4b"], 6: ["ladder_66646157/t3k6", "ladder_66646271/t3k6b"],
        8: ["ladder_66646158/t3k8a", "ladder_66646158/t3k8b", "ladder_66652563/t3k8c", "ladder_66652563/t3k8d"], 16: ["ladder_66646158/t3k16a", "ladder_66646158/t3k16b"] + [f"ladder_66650158/t3k16{x}" for x in "cdef"],
        32: [f"ladder_66647649/t3k32{x}" for x in "abcd"] + ["ladder_66652563/t3k32e", "ladder_66652563/t3k32f"]},
    r"margin 6, block HMC $\tau = 1$, 3 steps": {
        16: ["ladder_66652562/m6k16a", "ladder_66652562/m6k16b", "ladder_66656672/m6k16c", "ladder_66656672/m6k16d"],
        32: ["ladder_66652562/m6k32a", "ladder_66652562/m6k32b", "ladder_66656672/m6k32c", "ladder_66656672/m6k32d"],
        64: [f"ladder_66656567/m6k64{x}" for x in "abcd"]},
}


def rows_of(run, cut):
    """Post-cut rows of one run with a time-block label (BLOCKS per chain, unique across runs via the run name)."""
    d = np.load(run / "attempts.npz")
    m = d["step"] >= cut
    r = {k: d[k][m] for k in ("step", "chain", "pair", "up", "accepted", "gauge", "schur")}
    blk = np.zeros(m.sum(), dtype=int)
    for c in np.unique(r["chain"]):
        for i, b in enumerate(np.array_split(np.unique(r["step"][r["chain"] == c]), BLOCKS)):
            blk[(r["chain"] == c) & np.isin(r["step"], b)] = 100 * c + i
    r["block"] = np.array([f"{run}/{b}" for b in blk])
    r["chain_id"] = np.array([f"{run}/{c}" for c in r["chain"]])
    return r


def stats(r):
    """Acceptance (mean over edges) and per-replica Var W_gauge, Var W_Schur pooled over all rows of an edge and a
    direction (up, down), then averaged over edges and directions."""
    acc, vg, vs = [], [], []
    for e in np.unique(r["pair"]):
        k = r["pair"] == e
        acc.append(r["accepted"][k].mean())
        for u in (True, False):
            q = k & (r["up"] == u)
            vg.append(r["gauge"][q].var(ddof=1)); vs.append(r["schur"][q].var(ddof=1))
    return np.array([np.mean(acc), np.mean(vg), np.mean(vs)])


def step_cost(run):
    """Seconds per swap attempt (whole step, global HMC included) and protocol seconds per attempt, from the last
    cost line of the run's log; a step makes 4.5 attempts per chain (alternating parity on 9 edges)."""
    log = run.parent / f"{run.name}.log"
    hits = re.findall(r"K (\d+) cost: ([\d.]+) s/attempt.*?, ([\d.]+) s/step", log.read_text()) if log.exists() else []
    hits = [h for h in hits if h[0] != "1"]
    chains = json.loads((run / "run_meta.json").read_text())["parameters"]["n_chains"]
    return (float(hits[-1][2]) / (4.5 * chains), float(hits[-1][1])) if hits else (np.nan, np.nan)


def point(root, runs, cut):
    """Estimates and jackknife errors over the time blocks of all runs at one K."""
    runs = [r for r in runs if (root / r / "attempts.npz").exists()]  # runs not fetched yet are skipped
    parts = [rows_of(root / r, cut) for r in runs]
    r = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    est = stats(r)
    blocks = np.unique(r["block"])
    jk = np.array([stats({k: v[r["block"] != b] for k, v in r.items()}) for b in blocks])
    n = len(blocks)
    err = np.sqrt((n - 1) / n * ((jk - jk.mean(axis=0)) ** 2).sum(axis=0))
    # the time blocks miss slow chain-to-chain differences: the acceptance error is the larger of the block
    # jackknife and the spread of the per-chain acceptances
    per_chain = np.array([r["accepted"][r["chain_id"] == c].mean() for c in np.unique(r["chain_id"])])
    if len(per_chain) > 1:
        err[0] = max(err[0], per_chain.std(ddof=1) / np.sqrt(len(per_chain)))
    cost = np.nanmean([step_cost(root / x) for x in runs], axis=0)
    return est, err, len(r["step"]), cost


def main(root, out, cut=CUT):
    mpl.rcParams.update({"text.usetex": False, "font.family": "serif", "mathtext.fontset": "stix", "font.size": 11,
                         "axes.labelsize": 12, "legend.fontsize": 9, "axes.grid": True, "grid.alpha": 0.3,
                         "grid.linestyle": "--", "savefig.dpi": 300})
    rex = point(root, REX, cut)
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.errorbar([1], [rex[0][0]], [rex[1][0]], marker="D", color=IBM[6], markeredgecolor=IBM[6], label="K = 1 (REX)",
                **STYLE)
    print(f"REX: A {rex[0][0]:.3f}({1000*rex[1][0]:.0f})  Var Wg {rex[0][1]:.3f}  {rex[2]} rows")
    allk = {1}
    # [' .]  each group gets its own colour and marker, offsets keep the bars apart
    for i, (lab, runs) in enumerate(GROUPS.items()):
        ks = sorted(k for k in runs if any((root / r / "attempts.npz").exists() for r in runs[k]))
        if not ks:  # group not run or not fetched yet
            continue
        pts = [point(root, runs[k], cut) for k in ks]
        allk |= set(ks)
        c = [IBM[0], IBM[3], IBM[2], IBM[5]][i]
        ax.errorbar(np.array(ks) * (1 + 0.025 * (i - 1)), [p[0][0] for p in pts], [p[1][0] for p in pts],
                    marker="os^v"[i], color=c, markeredgecolor=c, label=lab, **STYLE)
        print(lab)
        for k, p in zip(ks, pts):
            print(f"  K={k:2d}: A {p[0][0]:.3f}({1000*p[1][0]:.0f})  Var Wg {p[0][1]:.3f}({1000*p[1][1]:.0f})"
                  f"  Var Wschur {p[0][2]:.3f}({1000*p[1][2]:.0f})  {p[2]} rows  {p[3][0]:.2f} s/attempt total"
                  f"  protocol {p[3][1]:.3f} s/attempt")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(allk))
    ax.set_xticklabels([str(k) for k in sorted(allk)])
    ax.set_xlabel(r"protocol steps $K$")
    ax.set_ylabel("mean swap acceptance")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else CUT)
