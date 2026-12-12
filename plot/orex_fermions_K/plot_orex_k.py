"""O-REX with N_f = 2 Wilson fermions, 16^4, L_d = 2, full ladder c = 0 -> 1, option 1:
swap acceptance and per-replica work variances against the number of protocol steps K."""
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
# (K, tau, runs): runs at the same K and tau are pooled
RUNS = {
    (1, 1.0): ["ladder_66483866/a_rex"],
    (2, 1.0): ["ladder_66614874/e_o1k2"], (3, 1.0): ["ladder_66614874/f_o1k3"],
    (4, 1.0): ["ladder_66483866/b_o1k4", "ladder_66614874/h_o1k4"],
    (6, 1.0): ["ladder_66614874/g_o1k6"], (8, 1.0): ["ladder_66483866/c_o1k8"],
    (2, 2.0): ["ladder_66615174/k_o1k2t2"], (4, 2.0): ["ladder_66615174/j_o1k4t2"],
    (8, 2.0): ["ladder_66615174/i_o1k8t2", "ladder_66615174/l_o1k8t2b"],
}
EIGHT4 = {1: (0.3863, 0.0031), 4: (0.5343, 0.0039), 8: (0.5881, 0.0033)}  # doc 5j, 8^4 L_d = 2


def blocks_of(run):
    """Per time block (BLOCKS per chain): mean over edges of acceptance, Var W_gauge, Var W_Schur per replica."""
    d = np.load(run / "attempts.npz")
    m = d["step"] >= CUT
    st, ch, pr, up = d["step"][m], d["chain"][m], d["pair"][m], d["up"][m]
    acc, g, s = d["accepted"][m].astype(float), d["gauge"][m], d["schur"][m]
    edges = np.unique(pr)
    out = []
    for c in np.unique(ch):
        for b in np.array_split(np.unique(st[ch == c]), BLOCKS):
            sel = (ch == c) & np.isin(st, b)
            row = []
            for e in edges:
                k = sel & (pr == e)
                var = lambda x: 0.5 * (x[k & up].var() + x[k & ~up].var())  # up and down attempts apart
                row.append((acc[k].mean(), var(g), var(s)))
            out.append(np.mean(row, axis=0))
    return np.array(out)


def point(root, runs):
    b = np.concatenate([blocks_of(root / r) for r in runs])
    return b.mean(axis=0), b.std(axis=0, ddof=1) / np.sqrt(len(b))


def main(root, out):
    mpl.rcParams.update({"text.usetex": False, "font.family": "serif", "mathtext.fontset": "stix", "font.size": 11,
                         "axes.labelsize": 12, "legend.fontsize": 9, "axes.grid": True, "grid.alpha": 0.3,
                         "grid.linestyle": "--", "savefig.dpi": 300})
    pts = {key: point(root, runs) for key, runs in RUNS.items()}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
    for i, tau in enumerate((1.0, 2.0)):
        ks = sorted(k for k, t in pts if t == tau)
        m = np.array([pts[(k, tau)][0] for k in ks]); e = np.array([pts[(k, tau)][1] for k in ks])
        c = IBM[0] if tau == 1.0 else IBM[3]
        lab = rf"$16^4$, block trajectory $\tau = {tau:g}$" + (" (K = 1: REX)" if tau == 1.0 else "")
        a1.errorbar(np.array(ks) + 0.06 * i, m[:, 0], e[:, 0], marker="os"[i], color=c, markeredgecolor=c, label=lab, **STYLE)
        a2.errorbar(np.array(ks) + 0.06 * i, m[:, 1], e[:, 1], marker="os"[i], color=c, markeredgecolor=c,
                    label=rf"Var $W_{{\rm gauge}}$, $\tau = {tau:g}$", **STYLE)
        a2.errorbar(np.array(ks) + 0.06 * i, m[:, 2], e[:, 2], marker="^v"[i], color=IBM[2 + 3 * i],
                    markeredgecolor=IBM[2 + 3 * i], label=rf"Var $W_{{\rm Schur}}$, $\tau = {tau:g}$", **STYLE)
    k8 = sorted(EIGHT4)
    a1.errorbar(np.array(k8) - 0.06, [EIGHT4[k][0] for k in k8], [EIGHT4[k][1] for k in k8], marker=">",
                color=IBM[5], markeredgecolor=IBM[5], label=r"$8^4$, $\tau = 1$", **STYLE)
    #   (o<
    #   //\    the two panels share the K axis
    #   V_/_
    for ax in (a1, a2):
        ax.set_xlabel(r"protocol steps $K$")
        ax.set_xticks([1, 2, 3, 4, 6, 8])
    a1.set_ylabel("mean swap acceptance")
    a2.set_ylabel("variance per replica")
    a1.legend(frameon=False, loc="lower right")
    a2.legend(frameon=False, ncol=2)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight")
    for key in sorted(pts, key=lambda k: (k[1], k[0])):
        (a, vg, vs), (ea, evg, evs) = pts[key]
        print(f"K={key[0]} tau={key[1]:g}: A {a:.3f}({1000*ea:.0f})  Var Wg {vg:.3f}({1000*evg:.0f})  Var Wschur {vs:.3f}({1000*evs:.0f})")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
