"""Paired comparison of main_orex_fermions.py runs made with the same seeds: O-REX against NEO-REX, or
the untrained against the trained field (MODE=neorex8 of job/debug_orex_fermions.sh runs every entry of
NRUNS with the same seed and start; doc/fermions.md 5j "NEO-REX with fermions").

Arguments REF:RUN. Differences are RUN - REF and ratios RUN / REF, per K, per edge and as the mean over
the edges, of the swap acceptance A and of Var G per replica (G = gauge + flow_gauge - lnJ, the work
without its fermion parts; G = W_gauge for an O-REX run; Var taken within a direction, then averaged over
up and down, as acceptance_work.py), and the gain per unit cost: (A_run / A_ref) / (t_run / t_ref), t
the seconds per swap attempt (wall: the whole step; protocol: the swap protocols only).

What is paired. At equal seeds the driver's streams (trajectories, swap uniforms, block updates, Schur
draws: rex.py / orex.py module docs) draw the same numbers in both runs, step by step, whatever the
configurations; NEO-REX only adds its own stream for the layers' pseudofermions (neorex.py, tag 5), and
builds its network inside fork_rng (main_orex_fermions.py:409-413). So:
- the attempts are matched one to one by (step, parity, edge, ladder, direction), on the measured steps
  (>= --cut) that both runs reached. A REF:RUN pair is "paired" when these keys and K, c_start and
  c_target agree row by row on those steps (same ladder, chains and K cycle);
- matched attempts share the swap uniform and the protocol and Schur draws, but their configurations
  are the same only until the first accepted K > 1 swap of the ladder in either run (or two different
  decisions): from then on the chains diverge and only the random numbers are common. The script prints
  that step per ladder (the first step whose plaquette or labels differ in replica_history.npz), and
  whether the --therm steps (plain REX, no layer) gave identical works;
- the error of a difference or ratio is the delete-one-block jackknife with the same blocks (--bins
  time blocks per ladder of the common steps) deleted in both runs at once: it keeps whatever correlation
  the pairing leaves and is valid without it. [indep] is the error the two runs would give as independent
  samples of the same rows (their own jackknife errors in quadrature): the ratio of the two shows what
  the pairing gains. Acceptances and their difference also take the floor of acceptance_work.py, the
  spread of the per-ladder values / sqrt(ladders); ratios and gains use the jackknife alone.
Not paired: the steps only one run reached (the longer run is cut to the common steps), and the
seconds, taken as exact (they also depend on what else ran on the GPU: with fewer GPUs than runs,
neorex8 puts two runs on one GPU). The last line of each K uses all measured steps of each run, unpaired
(errors in quadrature). Pairs that cannot be matched row by row (other seed, ladder, chains, K cycle)
get that unpaired comparison only.

Usage: compare_runs.py REF:RUN [REF:RUN ...] [--cut 40] [--bins 4] [--out PREFIX]
"""

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # _load next to this file, also under python -I

import numpy as np  # noqa: E402

from _load import (default_prefix, fmt, has_flow, jackknife, load_attempts, load_history, load_meta,  # noqa: E402
                   load_steps, row_blocks, work_parts, write_outputs)

ROW_KEYS = ("step", "parity", "n_step", "pair", "chain", "up", "c_start", "c_target")
# parameters that fix the random streams and the rows: a difference here breaks the pairing
STREAM_PARAMS = ("seed", "ladder_values", "n_chains", "therm", "orex_steps", "swap_parity", "start_config",
                 "start_repeat", "periodic_translation")
OTHER_PARAMS = ("option", "block_size", "margin", "beta", "kappa", "D", "T", "L", "defect_size", "defect_time_slice",
                "defect_space_slice", "time_slice", "space_slice", "tau", "n_steps", "block_tau", "block_md_steps",
                "block_gauge_substeps", "updates_per_step", "flow", "flow_flags", "flow_seed", "flow_k1", "flow_tol")
STATS = ("A_ref", "A_run", "dA", "A_ratio", "VG_ref", "VG_run", "dVG", "VG_ratio")


class Run:
    def __init__(self, path, cut):
        self.path, self.name = Path(path), Path(path).name
        self.a = load_attempts(path)
        self.G = work_parts(self.a)["G"]
        self.meta = load_meta(path)
        self.params = self.meta.get("parameters", {})
        self.steps = load_steps(path)
        self.flow = has_flow(self.a)
        self.measured = (self.a["step"] >= cut) & (self.a["therm"] == 0)

    def rows(self, mask):
        return {"a": {k: v[mask] for k, v in self.a.items()}, "G": self.G[mask]}

    def seconds(self, steps):
        """Seconds per swap attempt over the steps.csv rows of `steps`: wall, protocol, layers (NaN
        without --flow)."""
        s = self.steps
        keep = np.isin(s["step"], np.asarray(sorted(steps), dtype=np.float64)) & (s["therm"] == 0)
        att = s["swap_proposed"][keep].sum()
        if att <= 0:
            return {"wall": float("nan"), "protocol": float("nan"), "flow": float("nan"), "steps": 0}
        flow = float(s["flow_s"][keep].sum() / att) if "flow_s" in s else float("nan")
        return {"wall": float(s["wall_s"][keep].sum() / att), "protocol": float(s["protocol_s"][keep].sum() / att),
                "flow": flow, "steps": int(keep.sum())}


def edge_values(r, mask, edges):
    """(edges, 2): acceptance and Var G per replica (within a direction, then averaged) over the rows in
    mask of r = Run.rows(...)."""
    a, G = r["a"], r["G"]
    out = np.full((len(edges), 2), np.nan)
    for i, k in enumerate(edges):
        m = mask & (a["pair"] == k)
        u, d = m & a["up"], m & ~a["up"]
        if u.sum() >= 2 and u.sum() == d.sum():
            out[i] = a["accepted"][u].mean(), 0.5 * (G[u].var(ddof=1) + G[d].var(ddof=1))
    return out


def combine(f, r):
    """STATS from the (edges, 2) values of REF (f) and RUN (r); the mean over the edges appended as a
    last row (differences and ratios of the edge means)."""
    f = np.vstack([f, f.mean(axis=0)])
    r = np.vstack([r, r.mean(axis=0)])
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.stack([f[:, 0], r[:, 0], r[:, 0] - f[:, 0], r[:, 0] / f[:, 0],
                         f[:, 1], r[:, 1], r[:, 1] - f[:, 1], r[:, 1] / f[:, 1]], axis=1)  # (edges + 1, STATS)


def ladder_floor(rows, edges):
    """Per ladder the acceptance of every edge (ladders, edges + 1 with the edge mean), for the floor
    spread / sqrt(ladders)."""
    a = rows["a"]
    ladders = np.unique(a["chain"])
    acc = np.array([edge_values(rows, a["chain"] == c, edges)[:, 0] for c in ladders])
    return np.hstack([acc, acc.mean(axis=1, keepdims=True)]), ladders.size


def own_errors(rows, edges, bins):
    """Values and errors of (A, Var G) per edge and edge mean of one run on its own rows: time-block
    jackknife, acceptance floored by the ladder spread."""
    a = rows["a"]
    ids = row_blocks(a["step"], a["chain"], bins)

    def stat(mask):
        v = edge_values(rows, mask, edges)
        return np.vstack([v, v.mean(axis=0)]).reshape(-1)

    val, err = jackknife(stat, ids)
    val, err = val.reshape(-1, 2), err.reshape(-1, 2)
    acc, n = ladder_floor(rows, edges)
    if n > 1:
        err[:, 0] = np.fmax(err[:, 0], acc.std(axis=0, ddof=1) / math.sqrt(n))
    return val, err


def ratio_error(R, x, ex, y, ey):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.abs(R) * np.sqrt((ex / x) ** 2 + (ey / y) ** 2)


def unpaired_errors(vf, ef, vr, er):
    """Errors of STATS for independent REF and RUN values (edges + 1, 2): quadrature, ratios by the
    relative errors."""
    s = combine(vf[:-1], vr[:-1])
    e = np.empty_like(s)
    e[:, 0], e[:, 1], e[:, 4], e[:, 5] = ef[:, 0], er[:, 0], ef[:, 1], er[:, 1]
    e[:, 2] = np.hypot(ef[:, 0], er[:, 0])
    e[:, 6] = np.hypot(ef[:, 1], er[:, 1])
    e[:, 3] = ratio_error(s[:, 3], vr[:, 0], er[:, 0], vf[:, 0], ef[:, 0])
    e[:, 7] = ratio_error(s[:, 7], vr[:, 1], er[:, 1], vf[:, 1], ef[:, 1])
    return s, e


def compare_K(ref, run, K, bins, paired_steps):
    """One K: paired statistics on the common steps (when paired_steps is not None) and the unpaired
    ones on all measured steps of each run."""
    out = {"K": int(K)}
    sel_f = ref.measured & (ref.a["n_step"] == K)
    sel_r = run.measured & (run.a["n_step"] == K)
    edges = sorted(set(int(k) for k in ref.a["pair"][sel_f]) & set(int(k) for k in run.a["pair"][sel_r]))
    out["edges"] = edges
    if not edges:
        return out
    out["c_start"] = [float(ref.a["c_start"][sel_f & ref.a["up"] & (ref.a["pair"] == k)][0]) for k in edges]
    out["c_target"] = [float(ref.a["c_target"][sel_f & ref.a["up"] & (ref.a["pair"] == k)][0]) for k in edges]
    # unpaired: each run on all its measured steps of this K
    rf, rr = ref.rows(sel_f), run.rows(sel_r)
    vf, ef = own_errors(rf, edges, bins)
    vr, er = own_errors(rr, edges, bins)
    s, e = unpaired_errors(vf, ef, vr, er)
    t_f, t_r = ref.seconds(set(rf["a"]["step"].tolist())), run.seconds(set(rr["a"]["step"].tolist()))
    out["unpaired"] = block(s, e, None, t_f, t_r, edges)
    out["unpaired"]["steps"] = {"ref": [int(rf["a"]["step"].min()), int(rf["a"]["step"].max())],
                                "run": [int(rr["a"]["step"].min()), int(rr["a"]["step"].max())]}
    if paired_steps is None:
        return out
    # paired: the rows of the common steps, matched one to one (checked in main)
    mf = sel_f & np.isin(ref.a["step"], paired_steps)
    mr = sel_r & np.isin(run.a["step"], paired_steps)
    pf, pr = ref.rows(mf), run.rows(mr)
    ids = row_blocks(pf["a"]["step"], pf["a"]["chain"], bins)  # the same blocks in both runs

    #  ><(((('>  ><(((('>   two fish, one current: the same blocks leave both runs at once
    def stat(mask):
        return combine(edge_values(pf, mask, edges), edge_values(pr, mask, edges)).reshape(-1)

    val, err = jackknife(stat, ids)
    s, e = val.reshape(-1, len(STATS)), err.reshape(-1, len(STATS))
    # the floor of acceptance_work.py on A_ref, A_run and dA: spread of the per-ladder values
    acc_f, n = ladder_floor(pf, edges)
    acc_r, _ = ladder_floor(pr, edges)
    if n > 1:
        for j, x in ((0, acc_f), (1, acc_r), (2, acc_r - acc_f)):
            e[:, j] = np.fmax(e[:, j], x.std(axis=0, ddof=1) / math.sqrt(n))
    vf2, ef2 = own_errors(pf, edges, bins)
    vr2, er2 = own_errors(pr, edges, bins)
    _, e_ind = unpaired_errors(vf2, ef2, vr2, er2)
    steps = set(pf["a"]["step"].tolist())
    out["paired"] = block(s, e, e_ind, ref.seconds(steps), run.seconds(steps), edges)
    out["paired"]["steps"] = [int(min(steps)), int(max(steps))]
    out["paired"]["attempts_per_edge"] = [int(((pf["a"]["pair"] == k) & pf["a"]["up"]).sum()) for k in edges]
    return out


def block(s, e, e_ind, t_f, t_r, edges):
    """JSON block of STATS (rows: edges, then the mean) with the gains per unit cost."""
    out = {"per_edge": {n: {"value": s[:-1, j].tolist(), "error": e[:-1, j].tolist()} for j, n in enumerate(STATS)},
           "mean_over_edges": {n: {"value": float(s[-1, j]), "error": float(e[-1, j])} for j, n in enumerate(STATS)},
           "seconds_per_attempt": {"ref": t_f, "run": t_r}}
    if e_ind is not None:
        out["indep_error"] = {"per_edge": {n: e_ind[:-1, j].tolist() for j, n in enumerate(STATS)},
                              "mean_over_edges": {n: float(e_ind[-1, j]) for j, n in enumerate(STATS)}}
    gains = {}
    for kind in ("wall", "protocol"):
        tr = t_r[kind] / t_f[kind] if t_f[kind] > 0 else float("nan")
        gains[kind] = {"time_ratio": tr,
                       "per_edge": {"value": (s[:-1, 3] / tr).tolist(), "error": (e[:-1, 3] / tr).tolist()},
                       "mean_over_edges": {"value": float(s[-1, 3] / tr), "error": float(e[-1, 3] / tr)}}
    out["gain"] = gains
    return out


def pairing(ref, run):
    """The common measured steps when the rows match one to one there (module doc), else None; and the
    notes on the pairing."""
    notes = []
    diff = [k for k in STREAM_PARAMS if k in ref.params and k in run.params and ref.params[k] != run.params[k]]
    other = [k for k in OTHER_PARAMS if ref.params.get(k) != run.params.get(k) and (k in ref.params or k in run.params)]
    if diff:
        notes.append("stream parameters differ (no common random numbers): "
                     + ", ".join(f"{k} {ref.params[k]!r} / {run.params[k]!r}" for k in diff))
    if other:
        notes.append("other parameters that differ: " + ", ".join(f"{k} {ref.params.get(k)!r} / {run.params.get(k)!r}"
                                                                  for k in other))
    common = np.intersect1d(np.unique(ref.a["step"][ref.measured]), np.unique(run.a["step"][run.measured]))
    if common.size == 0:
        notes.append("no measured step in common")
        return None, notes
    mf = ref.measured & np.isin(ref.a["step"], common)
    mr = run.measured & np.isin(run.a["step"], common)
    if mf.sum() != mr.sum() or any(not np.array_equal(ref.a[k][mf], run.a[k][mr]) for k in ROW_KEYS):
        notes.append("the attempts of the common steps do not match row by row (step, parity, K, edge, ladder, "
                     "direction, couplings): unpaired comparison only")
        return None, notes
    if diff:
        notes.append("rows match one to one: the joint jackknife is used, but expect no gain from the pairing")
    return common, notes


def divergence(ref, run):
    """Therm swaps and the first step at which each ladder's configurations differ (module doc)."""
    out = {}
    tf, tr = ref.a["therm"] == 1, run.a["therm"] == 1
    if tf.any() and tf.sum() == tr.sum() and all(np.array_equal(ref.a[k][tf], run.a[k][tr]) for k in ROW_KEYS):
        out["therm_max_abs_work_difference"] = float(np.abs(ref.a["work"][tf] - run.a["work"][tr]).max())
        out["therm_same_decisions"] = bool(np.array_equal(ref.a["accepted"][tf], run.a["accepted"][tr]))
        out["therm_steps"] = [int(ref.a["step"][tf].min()), int(ref.a["step"][tf].max())]
    try:
        hf, hr = load_history(ref.path), load_history(run.path)
    except (OSError, KeyError, ValueError):
        return out
    if hf["labels"].shape[1:] != hr["labels"].shape[1:]:
        return out
    n = min(hf["n_steps"], hr["n_steps"])
    differ = ((hf["labels"][:n] != hr["labels"][:n])
              | (np.abs(hf["plaquette"][:n] - hr["plaquette"][:n]) > 1e-12)).any(axis=1)  # (steps, ladders)
    first = [int(np.argmax(differ[:, c])) if differ[:, c].any() else None for c in range(differ.shape[1])]
    out.update(history_steps=int(n), first_differing_step=first)
    return out


def table(ref, run, notes, paired, div, per_K):
    def algo(x):
        return "NEO-REX" if x.flow else "O-REX"

    out = [f"REF {ref.name} ({algo(ref)}) vs RUN {run.name} ({algo(run)}): "
           + ("paired, rows matched one to one on the common measured steps" if paired is not None
              else "NOT paired: all steps of each run, errors in quadrature")]
    out += [f"  {x}" for x in notes]
    if "therm_max_abs_work_difference" in div:
        out.append(f"  --therm swaps (steps {div['therm_steps'][0]}-{div['therm_steps'][1]}): max |W_run - W_ref| = "
                   f"{div['therm_max_abs_work_difference']:.3g}, decisions "
                   f"{'identical' if div['therm_same_decisions'] else 'DIFFERENT'}")
    if "first_differing_step" in div:
        first = div["first_differing_step"]
        out.append(f"  configurations identical until step (per ladder; '-' = through step {div['history_steps'] - 1}): "
                   + " ".join("-" if x is None else str(x) for x in first))
    for r in per_K:
        if not r.get("edges"):
            out.append(f"  K {r['K']}: no common edge")
            continue
        edge = [f"  {k:4d} {r['c_start'][i]:5.3f} -> {r['c_target'][i]:5.3f}" for i, k in enumerate(r["edges"])]
        main = r.get("paired") or r["unpaired"]
        what = (f"paired steps {main['steps'][0]}-{main['steps'][1]}, {min(main['attempts_per_edge'])}-"
                f"{max(main['attempts_per_edge'])} attempts per edge" if "paired" in r
                else f"unpaired, steps ref {main['steps']['ref'][0]}-{main['steps']['ref'][1]}, "
                     f"run {main['steps']['run'][0]}-{main['steps']['run'][1]}")
        out.append(f"  K {r['K']}: {what}; differences RUN - REF, ratios RUN / REF"
                   + ("; [indep] = error of independent runs on the same rows" if "paired" in r else ""))
        cols = [("A ref", "A_ref"), ("A run", "A_run"), ("dA", "dA"), ("Var G ref", "VG_ref"), ("Var G run", "VG_run"),
                ("dVar G", "dVG"), ("ratio VarG", "VG_ratio"), ("A run/ref", "A_ratio")]
        ind = main.get("indep_error")
        out.append(f"  {'edge':>4} {'c_k -> c_k+1':>14}" + "".join(
            f" {h:>11}" + (f" {'[indep]':>8}" if ind and s in ("dA", "dVG", "VG_ratio") else "") for h, s in cols)
            + f" {'gain wall':>11} {'gain prot':>11}")

        def row(get, gains, ind_get):
            cells = ""
            for _, s in cols:
                v, e = get(s)
                cells += f" {fmt(v, e):>11}"
                if ind and s in ("dA", "dVG", "VG_ratio"):
                    cells += f" {ind_get(s):8.2g}"
            return cells + "".join(f" {fmt(*g):>11}" for g in gains)

        pe, gw, gp = main["per_edge"], main["gain"]["wall"], main["gain"]["protocol"]
        for i in range(len(edge)):
            out.append(edge[i] + row(lambda s: (pe[s]["value"][i], pe[s]["error"][i]),
                                     [(g["per_edge"]["value"][i], g["per_edge"]["error"][i]) for g in (gw, gp)],
                                     lambda s: ind["per_edge"][s][i]))
        me = main["mean_over_edges"]
        out.append(f"  {'mean':>4} {'':>14}" + row(lambda s: (me[s]["value"], me[s]["error"]),
                                                    [(g["mean_over_edges"]["value"], g["mean_over_edges"]["error"])
                                                     for g in (gw, gp)], lambda s: ind["mean_over_edges"][s]))
        t = main["seconds_per_attempt"]
        layer = "" if math.isnan(t["run"]["flow"]) else f", layers {t['run']['flow']:.3f}"
        out.append(f"  seconds per attempt (taken as exact): ref {t['ref']['wall']:.3f} (protocol "
                   f"{t['ref']['protocol']:.3f}), run {t['run']['wall']:.3f} (protocol {t['run']['protocol']:.3f}{layer}); "
                   f"time ratio {gw['time_ratio']:.3f} (protocol {gp['time_ratio']:.3f}); "
                   "gain = (A_run / A_ref) / time ratio")
        if "paired" in r:
            u = r["unpaired"]
            um, ug = u["mean_over_edges"], u["gain"]["wall"]["mean_over_edges"]
            out.append(f"  all steps, unpaired (ref {u['steps']['ref'][0]}-{u['steps']['ref'][1]}, run "
                       f"{u['steps']['run'][0]}-{u['steps']['run'][1]}): mean dA "
                       f"{fmt(um['dA']['value'], um['dA']['error'])}, ratio Var G "
                       f"{fmt(um['VG_ratio']['value'], um['VG_ratio']['error'])}, gain wall {fmt(ug['value'], ug['error'])}")
    return out + [""]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("pairs", nargs="+", metavar="REF:RUN")
    p.add_argument("--cut", type=int, default=40, help="first step used, counted from the first therm step")
    p.add_argument("--bins", type=int, default=4, help="time blocks per ladder")
    p.add_argument("--out", default=None, help="output prefix (default: <parent of the first REF>/compare_runs)")
    args = p.parse_args(argv)
    specs = []
    for spec in args.pairs:
        if spec.count(":") != 1:
            raise SystemExit(f"{spec}: expected REF:RUN")
        specs.append(spec.split(":"))
    lines = [f"paired comparison of runs at equal seeds; cut {args.cut}, {args.bins} time blocks per ladder of the "
             f"common steps; G = gauge + flow_gauge - lnJ (= W_gauge for O-REX), Var G per replica", ""]
    results = []
    for f, r in specs:
        ref, run = Run(f, args.cut), Run(r, args.cut)
        common, notes = pairing(ref, run)
        div = divergence(ref, run)
        Ks = sorted(set(int(k) for k in ref.a["n_step"][ref.measured]) & set(int(k) for k in run.a["n_step"][run.measured]))
        per_K = [compare_K(ref, run, K, args.bins, common) for K in Ks]
        lines += table(ref, run, notes, common, div, per_K)
        results.append({"ref": str(f), "run": str(r), "ref_name": ref.name, "run_name": run.name,
                        "ref_neorex": ref.flow, "run_neorex": run.flow, "paired": common is not None,
                        "common_steps": [int(common.min()), int(common.max())] if common is not None else None,
                        "notes": notes, "divergence": div, "per_K": per_K})
    write_outputs(args.out or default_prefix([specs[0][0]], "compare_runs"), "\n".join(lines).rstrip(),
                  {"cut": args.cut, "bins": args.bins, "pairs": results})
    return results


if __name__ == "__main__":
    main()
