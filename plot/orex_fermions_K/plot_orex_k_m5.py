"""O-REX with N_f = 2 Wilson fermions, 16^4, L_d = 2, full 10-rung ladder, option 1: swap acceptance against K for
the production setting only (margin 5, block HMC tau = 1, 3 steps), with K = 1 (plain REX) as part of the same series.
Usage: python3 plot_orex_k_m5.py <data root> <out stem> [cut]; estimates and errors come from plot_orex_k_scan.py."""
import sys
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from plot_orex_k_scan import CUT, GROUPS, IBM, REX, STYLE, point

LABEL = r"margin 5, block HMC $\tau = 1$, 3 steps"


def main(root, out, cut=CUT):
    mpl.rcParams.update({"text.usetex": False, "font.family": "serif", "mathtext.fontset": "stix", "font.size": 11,
                         "axes.labelsize": 12, "legend.fontsize": 9, "axes.grid": True, "grid.alpha": 0.3,
                         "grid.linestyle": "--", "savefig.dpi": 300})
    runs = {1: REX, **GROUPS[LABEL]}
    ks = sorted(runs)
    pts = [point(root, runs[k], cut) for k in ks]
    for k, p in zip(ks, pts):
        print(f"K={k:3d}: A {p[0][0]:.3f}({1000*p[1][0]:.0f})  {p[2]} rows")
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    #  \o/
    ax.errorbar(ks, [p[0][0] for p in pts], [p[1][0] for p in pts], marker="s", color=IBM[3],
                markeredgecolor=IBM[3], label=LABEL, **STYLE)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel(r"protocol steps $K$")
    ax.set_ylabel("mean swap acceptance")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else CUT)
