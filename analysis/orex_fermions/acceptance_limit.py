"""What limits the swap acceptance of O-REX / NEO-REX runs of main_orex_fermions.py: the work split into its
parts per attempt (pair) and the acceptance each part allows (doc/fermions.md 5j, "What caps the acceptance
at K = 16").

Groups LABEL=RUN,RUN,... (e.g. orex=o16,o16b neorex=qk,qkb); the first group is the reference of the
differences. Rows: the attempts (one up and one down replica of the same step, edge and ladder) with
step >= --cut, therm = 0 and step <= the last step that EVERY run given reached (the same steps for all
runs, as compare_runs.py). Per group, K and edge (rungs c_k, c_k+1), with W_pair = W_up + W_down and the
parts X_pair = X_up + X_down of WORK_PARTS (G = gauge + flow_gauge - lnJ, the work without its fermion
parts; G = gauge for O-REX):
- A: the mean of the pair decision; A_exp = <min(1, e^-W_pair)>, its expectation given the works (the
  decision is u < e^-W_pair), with less noise;
- <W_pair> = <W_up> + <W_down>, the dissipated work of the pair (Delta F cancels); Var W_pair;
- the per-replica variance of each part (within a direction, then averaged over up and down, as
  acceptance_work.py) and the pair variance of G, flow_pf, Schur and rest = W - G (flow_pf + Schur);
  2 Cov_pair(G, rest); the correlation of W_up and W_down of the same attempt (two independent chains:
  Var W_pair = Var W_up + Var W_down unless it is nonzero);
- the Gaussian predictions. For Gaussian W_pair that obeys Crooks (<W_pair> = Var W_pair / 2),
  <min(1, e^-W)> = 2 Phi(-sigma / 2) = erfc(sigma / (2 sqrt 2)), sigma^2 = Var W_pair: A_g(var) =
  erfc(sqrt(Var W_pair / 8)), and from the mean A_g(mean) = erfc(sqrt(<W_pair> / 4)). A_exp against A_g
  measures the non-Gaussian part; the shape of erfc alone gives dA/dVar ~ -1 / (4 sqrt(2 pi Var)) at small
  Var (a fixed relative cut of Var buys less acceptance as Var falls);
- counterfactuals on the same attempts: A_noG = <min(1, e^-(W_pair - G_pair + <G_pair>))> (G at its edge
  mean: no G noise, its dissipation kept), A_perfect = <min(1, e^-(W_pair - G_pair))> (G_pair = 0: a layer
  that makes the gauge part reversible; flow_pf and Schur as measured) and A_onlyG = <min(1, e^-G_pair)>;
  with their Gaussian versions erfc(sqrt(Var rest_pair / 8)) and erfc(sqrt(Var G_pair / 8));
- the edge means of all of these, and the moments of W_pair pooled over the edges (each edge's mean
  removed): skewness and excess kurtosis (0 for Gaussian works).
Errors: delete-one-block jackknife over (seed, ladder, --bins time blocks of the common steps); the blocks
are labelled by seed, not by run, so for groups whose runs share the seeds (o16 / qk at 16400, o16b / qkb
at 16401) the same blocks are deleted in both groups and the differences group - reference are paired
(compare_runs.py). Runs of one seed in one group fall into the same blocks.

Usage: acceptance_limit.py LABEL=RUN,RUN [LABEL=RUN,...] [--cut 40] [--bins 4] [--edges-k 16] [--out PREFIX]
"""

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # _load next to this file, also under python -I

import numpy as np  # noqa: E402

from _load import (WORK_PARTS, clean, default_prefix, fmt, jackknife, load_attempts, load_meta,  # noqa: E402
                   work_parts, write_outputs)

# pair statistics of every part (<X_pair>, Var X_pair), then per replica (Var within a direction, averaged)
PAIR = tuple(f"{p}_{s}" for p in WORK_PARTS for s in ("mean", "var"))
REPLICA = tuple(f"{p}_var_rep" for p in WORK_PARTS)
STATS = (("A", "A_exp", "A_g_var", "A_g_mean", "W_mean", "W_var") + PAIR + REPLICA
         + ("rest_var", "cov2_G_flow_pf", "cov2_G_schur", "cov2_flow_pf_schur", "cov2_G_rest", "corr_up_down",
            "A_noG", "A_perfect", "A_onlyG", "A_g_rest", "A_g_G", "n"))
SHOWN = ("A", "A_exp", "A_g_var", "A_g_mean", "W_mean", "W_var", "G_mean", "G_var", "flow_pf_var", "schur_var",
         "rest_var", "cov2_G_rest", "G_var_rep", "corr_up_down", "A_noG", "A_perfect", "A_g_rest", "A_onlyG", "A_g_G")
MOMENTS = ("skew", "kurt")


def gauss_acceptance(var):
    """erfc(sqrt(Var W_pair / 8)): <min(1, e^-W)> of Gaussian works with <W> = Var W / 2 (module doc)."""
    return math.erfc(math.sqrt(max(float(var), 0.0) / 8.0))


def pairs_of(run, cut, last):
    """The attempts of a run as pairs: per part X of WORK_PARTS the (up, down) values, and K, edge, step,
    chain and the decision, one entry per attempt (up and down matched by step, edge and ladder)."""
    a = load_attempts(run)
    parts = work_parts(a)
    keep = (a["therm"] == 0) & (a["step"] >= cut) & (a["step"] <= last)
    key = a["step"] * 100000 + a["pair"] * 100 + a["chain"]
    up = np.where(keep & a["up"])[0]
    dn = np.where(keep & ~a["up"])[0]
    up, dn = up[np.argsort(key[up], kind="stable")], dn[np.argsort(key[dn], kind="stable")]
    if not np.array_equal(key[up], key[dn]):
        raise SystemExit(f"{run}: the up and down rows do not pair one to one")
    if not np.array_equal(a["accepted"][up], a["accepted"][dn]):
        raise SystemExit(f"{run}: up and down rows of an attempt carry different decisions")
    out = {k: a[k][up] for k in ("n_step", "pair", "step", "chain")}
    out["acc"] = a["accepted"][up].astype(np.float64)
    for p in WORK_PARTS:
        out[p] = (parts[p][up], parts[p][dn])
    return out


def edge_stats(r, m):
    """STATS of the pairs r[m] (one edge and K)."""
    n = int(m.sum())
    if n < 3:
        return [math.nan] * (len(STATS) - 1) + [n]
    X = {p: (r[p][0][m], r[p][1][m]) for p in WORK_PARTS}
    S = {p: X[p][0] + X[p][1] for p in WORK_PARTS}
    W, G = S["work"], S["G"]
    rest = W - G

    def rep(p):  # per replica: within a direction, then averaged
        return 0.5 * (X[p][0].var(ddof=1) + X[p][1].var(ddof=1))

    def acc(w):
        return float(np.minimum(1.0, np.exp(-w)).mean())

    def cov2(x, y):
        return float(2 * np.cov(x, y)[0, 1])

    wu, wd = X["work"]
    corr = float(np.corrcoef(wu, wd)[0, 1]) if wu.std() > 0 and wd.std() > 0 else math.nan
    w_mean, w_var = float(W.mean()), float(W.var(ddof=1))
    pair = [f(S[p]) for p in WORK_PARTS for f in (np.mean, lambda x: x.var(ddof=1))]
    return ([float(r["acc"][m].mean()), acc(W), gauss_acceptance(w_var), math.erfc(math.sqrt(max(w_mean, 0.0) / 4.0)),
             w_mean, w_var] + [float(x) for x in pair] + [rep(p) for p in WORK_PARTS]
            + [float(rest.var(ddof=1)), cov2(G, S["flow_pf"]), cov2(G, S["schur"]), cov2(S["flow_pf"], S["schur"]),
               cov2(G, rest), corr, acc(W - G + G.mean()), acc(rest), acc(G), gauss_acceptance(rest.var(ddof=1)),
               gauss_acceptance(G.var(ddof=1)), n])


def group_stats(r, m, Ks, edges):
    """(K, edges + 1, STATS) with the edge mean last, and (K, MOMENTS) of W_pair pooled over the edges."""
    out = np.full((len(Ks), len(edges) + 1, len(STATS)), np.nan)
    mom = np.full((len(Ks), len(MOMENTS)), np.nan)
    for i, K in enumerate(Ks):
        z = []
        for j, e in enumerate(edges):
            me = m & (r["n_step"] == K) & (r["pair"] == e)
            out[i, j] = edge_stats(r, me)
            if me.sum() >= 3:
                w = r["work"][0][me] + r["work"][1][me]
                z.append((w - w.mean()) / w.std(ddof=1))
        out[i, -1] = np.nanmean(out[i, :-1], axis=0)
        out[i, -1, -1] = np.nansum(out[i, :-1, -1])
        if z:
            z = np.concatenate(z)
            mom[i] = (z ** 3).mean(), (z ** 4).mean() - 3.0
    return out, mom


def load_group(spec, cut, bins, last, seeds):
    """LABEL=RUN,RUN -> (label, pairs of all its runs concatenated, block ids, run names)."""
    label, _, runs = spec.partition("=")
    runs = [x for x in runs.split(",") if x]
    if not label or not runs:
        raise SystemExit(f"group {spec!r}: LABEL=RUN,RUN,...")
    parts, ids = [], []
    bounds = [b[0] for b in np.array_split(np.arange(cut, last + 1), bins) if b.size][1:]
    for run in runs:
        seed = load_meta(run).get("parameters", {}).get("seed")
        s = seeds.setdefault(seed, len(seeds))
        p = pairs_of(run, cut, last)
        ids.append((s * 1000 + p["chain"]) * bins + np.searchsorted(bounds, p["step"], side="right"))
        parts.append(p)
    r = {k: np.concatenate([p[k] for p in parts]) for k in ("n_step", "pair", "step", "chain", "acc")}
    for w in WORK_PARTS:
        r[w] = tuple(np.concatenate([p[w][i] for p in parts]) for i in (0, 1))
    return label, r, np.concatenate(ids), [Path(x).name for x in runs]


def last_step(run):
    a = load_attempts(run)
    return int(a["step"][a["therm"] == 0].max())


def table(result, Ks, edges, edges_k):
    lines = []
    labels = list(result["groups"])
    for i, K in enumerate(Ks):
        lines.append(f"\n== K = {K}: edge means (pairs: {', '.join(str(int(result['groups'][g]['value'][i][-1][-1])) for g in labels)})")
        lines.append("stat            " + "".join(f"{g:>18s}" for g in labels)
                     + "".join(f"{'d ' + g:>18s}" for g in labels[1:]))
        for s in SHOWN:
            j = STATS.index(s)
            row = f"{s:16s}"
            for g in labels:
                v, e = result["groups"][g]["value"][i][-1][j], result["groups"][g]["error"][i][-1][j]
                row += f"{fmt(v, e):>18s}"
            for g in labels[1:]:
                d = result["diff"][g]
                row += f"{fmt(d['value'][i][-1][j], d['error'][i][-1][j]):>18s}"
            lines.append(row)
        for k, s in enumerate(MOMENTS):
            lines.append(f"W_pair {s:9s}" + "".join(f"{fmt(result['groups'][g]['moments'][i][k], result['groups'][g]['moments_error'][i][k]):>18s}"
                                                    for g in labels))
    if edges_k in Ks:
        i = Ks.index(edges_k)
        cols = ("A", "A_exp", "A_g_var", "W_var", "G_var", "schur_var", "A_perfect")
        lines.append(f"\n== K = {edges_k} per edge (1 - A_exp is the loss of the edge)")
        lines.append("edge " + "".join(f"{g + ':' + c:>22s}" for g in labels for c in cols))
        for j, e in enumerate(edges):
            row = f"{e:4d} "
            for g in labels:
                for c in cols:
                    k = STATS.index(c)
                    row += f"{fmt(result['groups'][g]['value'][i][j][k], result['groups'][g]['error'][i][j][k]):>22s}"
            lines.append(row)
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("groups", nargs="+", help="LABEL=RUN,RUN,... (the first is the reference)")
    p.add_argument("--cut", type=int, default=40)
    p.add_argument("--bins", type=int, default=4)
    p.add_argument("--edges-k", type=int, default=16, help="K of the per-edge table")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    runs = [x for spec in args.groups for x in spec.partition("=")[2].split(",") if x]
    last = min(last_step(x) for x in runs)
    seeds = {}
    groups = [load_group(spec, args.cut, args.bins, last, seeds) for spec in args.groups]
    Ks = sorted(set(int(k) for _, r, _, _ in groups for k in np.unique(r["n_step"]) if k > 1))
    edges = sorted(set(int(e) for _, r, _, _ in groups for e in np.unique(r["pair"])))
    # all groups on one row axis, so that one block deleted is deleted in every group (paired differences)
    n_g = len(groups)
    ids = np.concatenate([g[2] for g in groups])
    offs = np.cumsum([0] + [g[2].size for g in groups])

    def stat(mask):
        vals, moms = [], []
        for i, (_, r, _, _) in enumerate(groups):
            v, mo = group_stats(r, mask[offs[i]:offs[i + 1]], Ks, edges)
            vals.append(v)
            moms.append(mo)
        vals, moms = np.stack(vals), np.stack(moms)
        diffs = vals[1:] - vals[:1]
        return np.concatenate([vals.ravel(), moms.ravel(), diffs.ravel()])

    full, err = jackknife(stat, ids)
    shape_v = (n_g, len(Ks), len(edges) + 1, len(STATS))
    shape_m = (n_g, len(Ks), len(MOMENTS))
    nv, nm = int(np.prod(shape_v)), int(np.prod(shape_m))

    def split(x):
        return (x[:nv].reshape(shape_v), x[nv:nv + nm].reshape(shape_m),
                x[nv + nm:].reshape((n_g - 1,) + shape_v[1:]))

    (v, mo, d), (ve, moe, de) = split(full), split(err)
    result = {"cut": args.cut, "bins": args.bins, "last_step": last, "Ks": Ks, "edges": edges, "stats": STATS,
              "groups": {g[0]: {"runs": g[3], "value": v[i], "error": ve[i], "moments": mo[i], "moments_error": moe[i]}
                         for i, g in enumerate(groups)},
              "diff": {g[0]: {"value": d[i - 1], "error": de[i - 1]} for i, g in enumerate(groups) if i > 0}}
    head = (f"acceptance_limit: steps {args.cut}..{last} of every run, {args.bins} time blocks x ladders x seeds; "
            + "; ".join(f"{g[0]} = {', '.join(g[3])}" for g in groups))
    text = head + table(result, Ks, edges, args.edges_k)
    prefix = args.out or default_prefix(runs, "acceptance_limit")
    write_outputs(prefix, text, clean(result))
    return result


if __name__ == "__main__":
    main()
