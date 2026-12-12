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

NEO-REX runs (--flow: attempts.npz with flow_gauge, lnJ, flow_pf; main_orex_fermions.py module doc and
neorex.py) get, in addition (runs without these fields give exactly the output of the O-REX version):
- Work parts per replica, per edge and direction (up, down) and averaged over the two: mean and Var of
  gauge (the jumps), flow_gauge, -lnJ, G = gauge + flow_gauge - lnJ, flow_pf, Schur and the total W;
  the covariances Cov(G, flow_pf), Cov(G, Schur), Cov(flow_pf, Schur) and their correlations (within a
  direction, then averaged); per pair <W_pair>, Var W_pair and Var(W_pair - Schur_pair). Means over the
  edges of the averaged values. Errors: the same time-block jackknife.
- Jarzynski with an honest error: <e^-X> for X = W_up, W_down, W_pair (and the up x down product) has
  the error max(jackknife, lognormal), lognormal = exp(-<X> + Var X/2) sqrt((e^{Var X} - 1) g / N), the
  error of N/g independent Gaussian works (g >= 1 the autocorrelation factor of <X>, from its jackknife
  error). The jackknife alone misses the lower tail that holds the average (selfcheck: 0.65(6) for a
  planted 1 at Var W_pair 3). Criterion of the warning: for Gaussian W_pair, half of <e^-W_pair> comes
  from attempts with W_pair < <W_pair> - Var W_pair, i.e. more than sqrt(Var W_pair) standard deviations
  below the mean; the expected number of such attempts is tail = N_eff Phi(-sqrt(Var W_pair)), N_eff =
  N / g. Below tail = 10 the edge's exponential averages are flagged as meaningless (WARNING line, and
  "meaningless" in the JSON); heavier than Gaussian tails make it worse.
- Cost: the seconds of the layers (flow_s: the maps and their pseudofermion solves together; the driver
  does not record the split) per attempt and as shares of the protocol and of the step time, and the
  block pseudofermion solves of the layers per attempt.

Usage: acceptance_work.py RUN [RUN ...] [--cut 40] [--bins 4] [--out PREFIX]
"""

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # _load next to this file, also under python -I

import numpy as np  # noqa: E402

from _load import (WORK_PARTS, block_jackknife, default_prefix, fmt, has_flow, jackknife,  # noqa: E402
                   load_attempts, load_history, load_meta, load_steps, row_blocks, work_parts, write_outputs)

EDGE_STATS = ("acceptance", "gauge_mean", "gauge_var", "schur_mean", "schur_var", "pair_mean", "pair_var",
              "exp_up", "exp_down", "exp_product", "exp_pair", "pair_mean_minus_half_var", "block_acceptance",
              "block_dH_rms")
MEAN_STATS = ("acceptance", "gauge_var", "schur_var", "pair_var")  # averaged over the edges
# NEO-REX (module doc): per edge, every part's mean and Var by direction and averaged, the covariances, the pair
COV_PAIRS = (("G", "flow_pf"), ("G", "schur"), ("flow_pf", "schur"))
NEO_EDGE = tuple([f"{p}:{s}" for p in WORK_PARTS for s in ("mean_up", "mean_down", "mean", "var_up", "var_down", "var")]
                 + [f"cov:{x}:{y}" for x, y in COV_PAIRS] + [f"corr:{x}:{y}" for x, y in COV_PAIRS]
                 + ["pair_mean", "pair_var", "pair_rest_var", "exp_up", "exp_down", "exp_product", "exp_pair"])
NEO_MEAN = tuple([f"{p}:{s}" for p in WORK_PARTS for s in ("mean", "var")] + [f"cov:{x}:{y}" for x, y in COV_PAIRS]
                 + ["pair_var", "pair_rest_var"])
PART_LABELS = {"gauge": "gauge", "flow_gauge": "flow_gauge", "minus_lnJ": "-lnJ", "G": "G", "flow_pf": "flow_pf",
               "schur": "Schur", "work": "W"}
JARZYNSKI_MIN_TAIL = 10.0  # attempts expected in the half of <e^-W_pair> below <W_pair> - Var W_pair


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
    out = {"K": int(K), "rows": int(b["step"].size), "steps": [int(b["step"].min()), int(b["step"].max())],
            "ladders": int(chains.size), "edges": [int(k) for k in edges],
            "attempts_per_edge": [int(f.sum()) for f in first_up],
            "c_start": [float(b["c_start"][f][0]) for f in first_up],
            "c_target": [float(b["c_target"][f][0]) for f in first_up],
            "per_edge": {s: {"value": per_v[:, i].tolist(), "error": per_e[:, i].tolist()}
                         for i, s in enumerate(EDGE_STATS)},
            "mean_over_edges": {s: {"value": float(mean_v[i]), "error": float(mean_e[i])}
                                for i, s in enumerate(MEAN_STATS)}}
    if has_flow(b):  # NEO-REX only: an O-REX run keeps exactly the keys above
        out["neorex"] = neorex_K(b, edges, ids)
    return out


# ---- NEO-REX ------------------------------------------------------------------------------------
def neo_edge_stats(a, parts, mask, k):
    """NEO_EDGE of edge k over the rows in mask (parts = work_parts(a))."""
    m = mask & (a["pair"] == k)
    u, d = m & a["up"], m & ~a["up"]
    if u.sum() < 2 or u.sum() != d.sum():
        return np.full(len(NEO_EDGE), np.nan)
    out = []
    for p in WORK_PARTS:
        x = parts[p]
        mu, md, vu, vd = x[u].mean(), x[d].mean(), x[u].var(ddof=1), x[d].var(ddof=1)
        out += [mu, md, 0.5 * (mu + md), vu, vd, 0.5 * (vu + vd)]
    cov, corr = [], []
    with np.errstate(invalid="ignore", divide="ignore"):
        for x, y in COV_PAIRS:
            cu, cd = np.cov(parts[x][u], parts[y][u]), np.cov(parts[x][d], parts[y][d])  # ddof 1
            cov.append(0.5 * (cu[0, 1] + cd[0, 1]))
            corr.append(0.5 * (cu[0, 1] / math.sqrt(cu[0, 0] * cu[1, 1]) + cd[0, 1] / math.sqrt(cd[0, 0] * cd[1, 1]))
                        if min(cu[0, 0], cu[1, 1], cd[0, 0], cd[1, 1]) > 0 else np.nan)
    w, rest = parts["work"], parts["work"] - parts["schur"]
    wp, rp = w[u] + w[d], rest[u] + rest[d]  # the up and down rows of an attempt are stored in the same order
    eu, ed = np.exp(-w[u]).mean(), np.exp(-w[d]).mean()
    return np.array(out + cov + corr + [wp.mean(), wp.var(ddof=1), rp.var(ddof=1), eu, ed, eu * ed,
                                        np.exp(-wp).mean()])


def lognormal_error(mean, var, g, n):
    """Model value exp(-mean + var/2) of <e^-X> for Gaussian X and the error of the mean of e^-X over
    n / g independent draws: relative error sqrt((e^var - 1) g / n)."""
    with np.errstate(over="ignore"):  # Var X of hundreds: an infinite error, honestly
        model = np.exp(-mean + 0.5 * var)
        return model, np.sqrt(np.expm1(var) * g / n)


def neorex_K(b, edges, ids):
    """The NEO-REX statistics of one K (module doc): rows b (post-cut, measured), blocks ids."""
    parts = work_parts(b)
    n_e, n_s = len(edges), len(NEO_EDGE)
    cols = [NEO_EDGE.index(s) for s in NEO_MEAN]

    def stat(mask):
        per = np.array([neo_edge_stats(b, parts, mask, k) for k in edges])
        return np.concatenate([per.reshape(-1), per[:, cols].mean(axis=0)])

    val, err = jackknife(stat, ids)
    pv, pe = val[:n_e * n_s].reshape(n_e, n_s), err[:n_e * n_s].reshape(n_e, n_s)
    mv, me = val[n_e * n_s:], err[n_e * n_s:]

    def col(s):
        i = NEO_EDGE.index(s)
        return pv[:, i], pe[:, i]

    # Jarzynski with the honest error (module doc)
    n = np.array([float(((b["pair"] == k) & b["up"]).sum()) for k in edges])
    jar, rel = {}, {}
    for name, mean_s, var_s in (("up", "work:mean_up", "work:var_up"), ("down", "work:mean_down", "work:var_down"),
                                ("pair", "pair_mean", "pair_var")):
        (m, m_err), (v, _) = col(mean_s), col(var_s)
        with np.errstate(invalid="ignore", divide="ignore"):
            g = np.fmax(1.0, m_err ** 2 * n / v)  # nan (no blocks, Var 0) -> 1
        model, rel[name] = lognormal_error(m, v, g, n)
        x, x_err = col("exp_" + name)
        jar["exp_" + name] = {"value": x, "error_jackknife": x_err, "error_lognormal": model * rel[name], "g": g}
    x, x_err = col("exp_product")
    model = np.exp(-col("work:mean_up")[0] - col("work:mean_down")[0]
                   + 0.5 * (col("work:var_up")[0] + col("work:var_down")[0]))
    jar["exp_product"] = {"value": x, "error_jackknife": x_err,
                          "error_lognormal": model * np.sqrt(rel["up"] ** 2 + rel["down"] ** 2)}
    for v in jar.values():
        v["error"] = np.fmax(v["error_jackknife"], v["error_lognormal"])
    n_eff = n / jar["exp_pair"]["g"]
    #    ,_,
    #   (O,O)   the owl watches the tail of e^-W_pair
    #   (   )
    #   -"-"-
    tail = n_eff * 0.5 * np.array([math.erfc(math.sqrt(max(v, 0.0) / 2.0)) for v in col("pair_var")[0]])
    meaningless = ~(tail >= JARZYNSKI_MIN_TAIL)
    per_edge = {s: {"value": pv[:, i].tolist(), "error": pe[:, i].tolist()} for i, s in enumerate(NEO_EDGE)}
    return {"parts": list(WORK_PARTS), "per_edge": per_edge,
            "mean_over_edges": {s: {"value": float(mv[i]), "error": float(me[i])} for i, s in enumerate(NEO_MEAN)},
            "jarzynski": {"attempts": n.tolist(), "n_eff": n_eff.tolist(), "tail": tail.tolist(),
                          "meaningless": meaningless.tolist(), "min_tail": JARZYNSKI_MIN_TAIL,
                          "criterion": "tail = N_eff Phi(-sqrt(Var W_pair)) < min_tail: the attempts expected below "
                                       "<W_pair> - Var W_pair, where half of <e^-W_pair> lies for Gaussian works",
                          **{s: {k: np.asarray(v).tolist() for k, v in d.items()} for s, d in jar.items()}}}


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
    if "flow_s" in c:  # NEO-REX: flow_s = map + pseudofermion seconds of the layers, inside protocol_s
        # (main_orex_fermions.py:501-504 and 562-564; neorex.py:350-354, timed within orex.py:401-415)
        out.update({"protocol_seconds_per_step": float(c["protocol_s"].mean()),
                    "flow_seconds_per_step": float(c["flow_s"].mean()),
                    "flow_seconds_per_attempt": float(c["flow_s"].sum() / att),
                    "flow_share_of_protocol": float(c["flow_s"].sum() / c["protocol_s"].sum()),
                    "flow_share_of_step": float(c["flow_s"].sum() / c["wall_s"].sum()),
                    "flow_solves_per_attempt": float(c["flow_solves"].sum() / att),
                    "flow_replica_solves_per_attempt": float(c["flow_replica_solves"].sum() / att)})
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
    if "neorex" in r:
        out[0] += " [NEO-REX]"
        out += neorex_table(r, edge)
    else:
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
        if "flow_seconds_per_attempt" in c:
            out.append(f"  layers: {c['flow_seconds_per_attempt']:.3f} s per attempt ({c['flow_seconds_per_step']:.2f} "
                       f"s/step), {100 * c['flow_share_of_protocol']:.1f} % of the protocol time and "
                       f"{100 * c['flow_share_of_step']:.1f} % of the step time; "
                       f"{c['flow_replica_solves_per_attempt']:.1f} block pseudofermion solves per attempt (per "
                       f"replica; maps and solves are one number, flow_s)")
    return out + [""]


def neorex_table(r, edge):
    """The NEO-REX lines of one K (module doc)."""
    nx, pe = r["neorex"], r["per_edge"]
    ne, nm, jz = nx["per_edge"], nx["mean_over_edges"], nx["jarzynski"]
    W = 12

    def cell(s, i):
        return fmt(ne[s]["value"][i], ne[s]["error"][i])

    def mean(s):
        return fmt(nm[s]["value"], nm[s]["error"])

    head = f"  {'edge':>4} {'dir':>4}" + "".join(f" {PART_LABELS[p]:>{W}}" for p in WORK_PARTS)
    out = []
    for what, label in (("mean", "<x>"), ("var", "Var x within a direction")):
        out.append(f"  work parts per replica, {label} (avg = mean of up and down); G = gauge + flow_gauge - lnJ, "
                   f"W = G + flow_pf + Schur:")
        out.append(head)
        for i, k in enumerate(r["edges"]):
            for d, suffix in (("up", "_up"), ("down", "_down"), ("avg", "")):
                out.append(f"  {k:4d} {d:>4}" + "".join(f" {cell(f'{p}:{what}{suffix}', i):>{W}}" for p in WORK_PARTS))
        out.append(f"  {'mean':>4} {'avg':>4}" + "".join(f" {mean(f'{p}:{what}'):>{W}}" for p in WORK_PARTS))
    cov = [f"cov:{x}:{y}" for x, y in COV_PAIRS]
    corr = [f"corr:{x}:{y}" for x, y in COV_PAIRS]
    out.append("  covariances per replica (within a direction, avg of up and down), correlations r, and the pair:")
    out.append(f"  {'edge':>4}" + "".join(f" {h:>{W}}" for h in ("Cov(G,pf)", "Cov(G,S)", "Cov(pf,S)")) + "".join(
        f" {h:>8}" for h in ("r(G,pf)", "r(G,S)", "r(pf,S)")) + "".join(
        f" {h:>{W}}" for h in ("<W_pair>", "Var W_pair", "Var(Wp-Sp)")))
    for i, k in enumerate(r["edges"]):
        out.append(f"  {k:4d}" + "".join(f" {cell(s, i):>{W}}" for s in cov)
                   + "".join(f" {ne[s]['value'][i]:8.3f}" for s in corr)
                   + "".join(f" {cell(s, i):>{W}}" for s in ("pair_mean", "pair_var", "pair_rest_var")))
    out.append(f"  {'mean':>4}" + "".join(f" {mean(s):>{W}}" for s in cov) + " " * 27
               + f" {'':>{W}}" + "".join(f" {mean(s):>{W}}" for s in ("pair_var", "pair_rest_var")))
    out.append(f"  Jarzynski (error = max of jackknife and lognormal; tail = N_eff Phi(-sqrt(Var W_pair)), "
               f"meaningless below {jz['min_tail']:g}):")
    out.append(f"  {'edge':>4}" + "".join(f" {h:>{W}}" for h in ("<e^-W> up", "down", "product", "<e^-W_pair>",
                                                                "<W>-VarW/2", "block acc"))
               + "".join(f" {h:>8}" for h in ("block dH", "N_eff", "tail")))
    flagged = []
    for i, k in enumerate(r["edges"]):
        out.append(f"  {k:4d}" + "".join(f" {fmt(jz[s]['value'][i], jz[s]['error'][i]):>{W}}"
                                         for s in ("exp_up", "exp_down", "exp_product", "exp_pair"))
                   + "".join(f" {fmt(pe[s]['value'][i], pe[s]['error'][i]):>{W}}"
                             for s in ("pair_mean_minus_half_var", "block_acceptance"))
                   + f" {pe['block_dH_rms']['value'][i]:8.3f} {jz['n_eff'][i]:8.0f} {jz['tail'][i]:8.2f}"
                   + ("  meaningless" if jz["meaningless"][i] else ""))
        if jz["meaningless"][i]:
            flagged.append(i)
    for i in flagged:
        out.append(f"  WARNING: K {r['K']} edge {r['edges'][i]}: Var W_pair = {ne['pair_var']['value'][i]:.3g}, so "
                   f"only {jz['tail'][i]:.2g} of the {jz['n_eff'][i]:.0f} effective attempts are expected below "
                   f"<W_pair> - Var W_pair, where half of <e^-W_pair> lies for Gaussian works (< {jz['min_tail']:g}): "
                   f"the exponential averages of this edge mean nothing")
    return out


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
        meta = load_meta(run)
        entry = {"run": str(run), "name": Path(run).name, "option": meta.get("parameters", {}).get("option"),
                 "per_K": []}
        if has_flow(a):  # NEO-REX: what the layer was (main_orex_fermions.py:479, neorex.describe_flow)
            entry["flow"] = meta.get("run", {}).get("flow")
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
