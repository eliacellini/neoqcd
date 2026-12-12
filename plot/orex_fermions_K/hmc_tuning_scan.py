"""Block-HMC scan: C(1) = 2 Var W_gauge(K=2) / Var W_gauge(K=1) - 1 per edge (top rungs, K 1,2 alternating),
block acceptance and the cost of the K = 2 protocol, for each (tau, MD steps) job."""
import re, sys
import numpy as np
from pathlib import Path

CUT = 40
JOBS = {"tau 1, 3 steps": "ladder_66634631", "tau 1, 6 steps": "ladder_66634633",
        "tau 2, 8 steps": "ladder_66634635", "tau 3, 12 steps": "ladder_66634637",
        "tau 3, 8 steps": "ladder_66644241", "tau 5, 20 steps": "ladder_66644242"}


def load(job):
    runs = []
    for p in sorted(Path("ferm", job).glob("*")):
        if (p / "attempts.npz").exists():
            d = np.load(p / "attempts.npz"); m = d["step"] >= CUT
            runs.append({k: d[k][m] for k in ("pair", "n_step", "up", "gauge", "schur", "block_accepted", "n_updates", "accepted")})
    return runs


def c1(runs):
    out = {}
    for e in (0, 1):
        v = {K: np.mean([np.concatenate([r["gauge"][(r["pair"] == e) & (r["n_step"] == K) & (r["up"] == u)] for r in runs]).var()
                         for u in (True, False)]) for K in (1, 2)}
        out[e] = (2 * v[2] / v[1] - 1, v[1], v[2])
    return out


for lab, job in JOBS.items():
    if not Path("ferm", job).exists():
        continue
    runs = load(job)
    est = c1(runs)
    rng = np.random.default_rng(2)
    bs = [c1([runs[i] for i in rng.integers(0, len(runs), len(runs))]) for _ in range(500)]
    k2 = np.concatenate([(r["n_step"] == 2) for r in runs])
    bacc = np.concatenate([r["block_accepted"] for r in runs])[k2].mean() / max(1, np.concatenate([r["n_updates"] for r in runs])[k2].mean())
    cost = ""
    log = next(Path("ferm", job).glob("*a.log"), None)
    if log:
        m = re.search(r"K 2 cost: ([\d.]+) s/attempt.*?([\d.]+) block solves/attempt, ([\d.]+) s/step", log.read_text())
        cost = f"K2 protocol {m.group(1)} s/attempt, {m.group(2)} block solves, {m.group(3)} s/step" if m else ""
    print(f"{lab:16s} C(1) edge0 {est[0][0]:.3f}({1000*np.std([b[0][0] for b in bs]):.0f})  edge1 {est[1][0]:.3f}({1000*np.std([b[1][0] for b in bs]):.0f})"
          f"  VarWg K1/K2 e0 {est[0][1]:.2f}/{est[0][2]:.2f} e1 {est[1][1]:.2f}/{est[1][2]:.2f}  block acc {bacc:.3f}  {cost}")
    # acceptance and Schur variance per K, both edges, up and down rows separately
    cat = {k: np.concatenate([r[k] for r in runs]) for k in ("n_step", "up", "schur", "accepted", "pair")}
    for K in (1, 2):
        mK = cat["n_step"] == K
        vs = np.mean([cat["schur"][mK & (cat["up"] == u)].var() for u in (True, False)])
        print(f"{'':16s} K{K}: A {cat['accepted'][mK].mean():.3f}  Var W_schur {vs:.3f}  A edge0/1 "
              f"{cat['accepted'][mK & (cat['pair'] == 0)].mean():.3f}/{cat['accepted'][mK & (cat['pair'] == 1)].mean():.3f}")
