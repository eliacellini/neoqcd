"""Loaders of the run folders of main/main_orex_fermions.py and the error routines shared by the
scripts of analysis/orex_fermions/ (numpy only: nothing here imports torch or neoqcd).

Files of a run folder (main_orex_fermions.py, written together by write_outputs every --save-every
steps and at the end; steps.csv is appended every step):
    replica_history.npz   labels, plaquette, trajectory_labels, exp_minus_dH, defect_action, each
                          (steps, n_rungs, n_chains) = (step, slot, ladder); the --therm steps in
                          therm_<name>; ladder, thermal_steps (main_rex_fermions.save_history);
    region_plaquette.npz  plaquette (steps, B, 3): mean plaquette over the base sites of the block
                          core / margin / outside, B = slot * n_chains + chain, every step (therm too);
    attempts.npz          one entry per protocol replica of every swap round (ATTEMPT_KEYS);
    steps.csv             one row per step (STEP_FIELDS); run_meta.json  arguments and summary.
A NEO-REX run (--flow) also has FLOW_ATTEMPT_KEYS in attempts.npz and FLOW_STEP_FIELDS in steps.csv.
Steps are counted from 0 = the first thermalisation step everywhere (the `step` of attempts.npz and
steps.csv, the row of region_plaquette.npz, and the history once its therm_* arrays are put back in
front), so a cut is one number for all files.
"""

import csv
import json
import math
from pathlib import Path

import numpy as np

# main/main_orex_fermions.py STEP_FIELDS and ATTEMPT_KEYS (lines 71-75)
STEP_FIELDS = ("step", "therm", "n_step", "swap_accepted", "swap_proposed", "hmc_acceptance", "hmc_solves",
               "hmc_cg_iter", "schur_solves", "schur_cg_iter", "block_solves", "block_cg_iter", "protocol_replicas",
               "updates", "wall_s", "protocol_s", "block_s", "schur_s", "schur_replica_solves", "block_replica_solves")
ATTEMPT_KEYS = ("step", "therm", "n_step", "parity", "pair", "chain", "up", "c_start", "c_target", "work", "gauge",
                "schur", "schur_S0", "block_accepted", "schur_accepted", "n_updates", "block_dH_rms", "accepted")
HISTORY_NAMES = ("labels", "plaquette", "trajectory_labels", "exp_minus_dH", "defect_action")
REGIONS = ("core", "margin", "outside")
# NEO-REX (--flow) only: main_orex_fermions.py FLOW_ATTEMPT_KEYS and FLOW_STEP_FIELDS (lines 89-91). The
# attempt keys are in every record of a --flow run (record_arrays, line 247; neorex.py:332-340 adds them
# to every protocol, zero when no layer runs: the --therm steps and K = 1 without --flow-k1); the step
# fields follow STEP_FIELDS in the header of steps.csv (line 490; zero in the --therm rows).
FLOW_ATTEMPT_KEYS = ("flow_gauge", "lnJ", "flow_pf")
FLOW_STEP_FIELDS = ("flow_solves", "flow_cg_iter", "flow_s", "flow_replica_solves")
# the parts of the work per replica (neorex.py:340, work = gauge + flow_gauge - lnJ + flow_pf + schur):
# minus_lnJ = -lnJ, G = gauge + flow_gauge - lnJ (the work without its fermion parts, doc 5j), work = total
WORK_PARTS = ("gauge", "flow_gauge", "minus_lnJ", "G", "flow_pf", "schur", "work")


# ---- loaders ------------------------------------------------------------------------------------
def load_history(run):
    """replica_history.npz with the thermalisation steps put back in front: each array of
    HISTORY_NAMES as (steps, n_rungs, n_chains), row t = step t; plus ladder, therm, n_steps,
    n_rungs, n_chains. Files without therm_* arrays hold every step in the main arrays."""
    with np.load(Path(run) / "replica_history.npz") as h:
        out = {"ladder": np.asarray(h["ladder"], dtype=np.float64),
               "therm": int(h["thermal_steps"]) if "thermal_steps" in h.files else 0}
        for name in HISTORY_NAMES:
            if name not in h.files:
                continue
            front = [h["therm_" + name]] if "therm_" + name in h.files else []
            out[name] = np.concatenate(front + [h[name]], axis=0)
    out["n_steps"], out["n_rungs"], out["n_chains"] = out["labels"].shape
    return out


def load_region(run, n_chains):
    """region_plaquette.npz: plaquette as (steps, n_slots, n_chains, 3) (entry b = slot * n_chains +
    chain, rex.FermionREX layout), regions, sites (base sites per region)."""
    with np.load(Path(run) / "region_plaquette.npz") as z:
        p = np.asarray(z["plaquette"], dtype=np.float64)
        regions = [str(x) for x in z["regions"]] if "regions" in z.files else list(REGIONS)
        sites = np.asarray(z["sites"]) if "sites" in z.files else None
    if p.ndim != 3 or p.shape[1] % n_chains or p.shape[2] != 3:
        raise ValueError(f"{run}: region plaquette of shape {p.shape}, expected (steps, B, 3) with B % {n_chains} == 0")
    return {"plaquette": p.reshape(p.shape[0], p.shape[1] // n_chains, n_chains, 3), "regions": regions, "sites": sites}


def load_attempts(run):
    with np.load(Path(run) / "attempts.npz") as z:
        a = {k: np.asarray(z[k]) for k in z.files}
    for k in ("up", "accepted"):
        a[k] = a[k].astype(bool)
    return a


def has_flow(a):
    """Whether attempts `a` come from a NEO-REX run (--flow): the driver writes FLOW_ATTEMPT_KEYS then."""
    return all(k in a for k in FLOW_ATTEMPT_KEYS)


def work_parts(a):
    """WORK_PARTS per row of attempts `a`, float64. Without the flow keys (REX, O-REX) the layer parts
    are zero, so G = gauge (the work of the jumps)."""
    zero = np.zeros(a["work"].shape, dtype=np.float64)
    fg, lnj, pf = ((np.asarray(a[k], dtype=np.float64) for k in FLOW_ATTEMPT_KEYS) if has_flow(a)
                   else (zero, zero, zero))
    gauge = np.asarray(a["gauge"], dtype=np.float64)
    return {"gauge": gauge, "flow_gauge": fg, "minus_lnJ": -lnj, "G": gauge + fg - lnj, "flow_pf": pf,
            "schur": np.asarray(a["schur"], dtype=np.float64), "work": np.asarray(a["work"], dtype=np.float64)}


def load_steps(run):
    """steps.csv as float64 columns (empty field -> nan), as neoqcd.fermions.io.read_observables."""
    with open(Path(run) / "steps.csv", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        rows = [r for r in reader if len(r) == len(header)]  # a row cut by a kill is dropped
    return {name: np.array([float(r[j]) if r[j] != "" else np.nan for r in rows]) for j, name in enumerate(header)}


def load_meta(run):
    path = Path(run) / "run_meta.json"
    return json.loads(path.read_text()) if path.exists() else {}


def rung_series(labels, values, rung):
    """(steps, n_chains, ...) values of the slot carrying `rung` at each step and ladder; labels
    (steps, n_slots, n_chains), values (steps, n_slots, n_chains, ...) (replica_history's
    replica_observable_series, with trailing axes allowed)."""
    hits = labels == rung
    if not np.all(hits.sum(axis=1) == 1):
        raise ValueError(f"rung {rung} is not carried by exactly one slot per step and ladder")
    idx = hits.argmax(axis=1)[:, None, :]
    idx = idx.reshape(idx.shape + (1,) * (values.ndim - 3))
    idx = np.broadcast_to(idx, (values.shape[0], 1) + values.shape[2:])
    return np.take_along_axis(values, idx, axis=1)[:, 0]


def top_rung(ladder):
    """Index of the c = 1 rung (the top rung; main_orex_fermions.py needs bc = 1 there with
    --periodic-translation)."""
    if not math.isclose(float(ladder[-1]), 1.0):
        print(f"WARNING: top rung c = {ladder[-1]} != 1")
    return len(ladder) - 1


def post_cut(n_steps, cut, what):
    if cut >= n_steps:
        raise SystemExit(f"{what}: --cut {cut} leaves no step of {n_steps}")
    return np.arange(cut, n_steps)


# ---- errors -------------------------------------------------------------------------------------
def gamma_method(x, S=2.0):
    """Mean of x (N steps, R replicas = independent ladders of one ensemble) with the Gamma method
    (U. Wolff, hep-lat/0306017): deviations from the mean over all replicas,
        Gamma(t) = sum_r sum_i d_r(i) d_r(i + t) / (R (N - t)),   tau_int(W) = 1/2 + sum_{t=1..W} Gamma(t)/Gamma(0),
    window W = the first with exp(-W/tau) - tau/sqrt(W N R) < 0, tau = S / ln((2 tau_int + 1)/(2 tau_int - 1));
    tau_int bias-corrected by (1 + (2W + 1)/(N R)), error^2 = 2 tau_int Gamma(0) / (N R).
    (neoqcd.obs subtracts the mean of each replica instead, which drops the spread between ladders;
    with the global mean that spread raises Gamma(t) and so the error.)"""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    N, R = x.shape
    n_tot = N * R
    out = {"value": float(x.mean()), "error": float("nan"), "tau_int": float("nan"), "tau_int_error": float("nan"),
           "window": None, "n": int(n_tot)}
    if N < 8:
        return out
    d = x - x.mean()
    w_max = N // 2
    #  [s0]->[s1]->[s1]->[s2]   a Markov chain remembers: Gamma(t) says how long
    f = np.fft.rfft(d, n=2 * N, axis=0)
    gam = np.fft.irfft(np.abs(f) ** 2, n=2 * N, axis=0)[:w_max + 1].sum(axis=1) / (R * (N - np.arange(w_max + 1)))
    if gam[0] <= 0.0:
        out.update(error=0.0, tau_int=0.5, tau_int_error=0.0, window=0)
        return out
    tau_w = 0.5 + np.cumsum(gam[1:] / gam[0])  # tau_int(W), W = 1 .. w_max
    W = w_max
    for w in range(1, w_max + 1):
        t = tau_w[w - 1]
        tau = S / math.log((2 * t + 1) / (2 * t - 1)) if t > 0.5 else 1e-12
        if math.exp(-w / tau) - tau / math.sqrt(w * n_tot) < 0:
            W = w
            break
    tau_int = max(float(tau_w[W - 1]) * (1 + (2 * W + 1) / n_tot), 0.5)
    out.update(error=math.sqrt(2 * tau_int * gam[0] / n_tot), tau_int=tau_int, window=int(W),
               tau_int_error=2 * tau_int * math.sqrt(abs(W + 0.5 - tau_int) / n_tot))
    return out


def block_jackknife(x, bins):
    """Mean of x (N steps, C ladders) and its error from `bins` consecutive time blocks per ladder
    (bins x C blocks): delete-one-block jackknife, sqrt((n - 1)/n sum_b (mean_without_b - avg)^2);
    for equal blocks this is the standard error of the block means."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    parts = [idx for idx in np.array_split(np.arange(x.shape[0]), bins) if idx.size]
    sums = np.concatenate([x[idx].sum(axis=0) for idx in parts])
    counts = np.concatenate([np.full(x.shape[1], idx.size) for idx in parts]).astype(np.float64)
    total, n = sums.sum(), counts.sum()
    if sums.size < 2:
        return float(total / n), float("nan")
    loo = (total - sums) / (n - counts)
    return float(total / n), float(math.sqrt((loo.size - 1) / loo.size * ((loo - loo.mean()) ** 2).sum()))


def row_blocks(step, chain, bins):
    """Block label of each row (attempts.npz): the steps of each ladder cut into `bins` consecutive
    groups (as plot/orex_fermions_K/plot_orex_k_scan.py), label = chain * bins + group."""
    ids = np.zeros(step.size, dtype=np.int64)
    for c in np.unique(chain):
        sel = chain == c
        bounds = [b[0] for b in np.array_split(np.unique(step[sel]), bins) if b.size][1:]
        ids[sel] = int(c) * bins + np.searchsorted(bounds, step[sel], side="right")
    return ids


def jackknife(stat, ids):
    """stat(mask over rows) -> 1-d array; delete-one-block jackknife over the labels `ids`. Returns
    (stat of all rows, error). Statistics that are not plain means (variances, products of means)
    are computed on all rows of the remaining blocks: the 8 Dec notes found that averaging variances
    inside short time blocks is biased low."""
    full = np.asarray(stat(np.ones(ids.size, dtype=bool)), dtype=np.float64)
    labels = np.unique(ids)
    if labels.size < 2:
        return full, np.full(full.shape, np.nan)
    loo = np.array([stat(ids != b) for b in labels], dtype=np.float64)
    n = labels.size
    with np.errstate(invalid="ignore"):
        err = np.sqrt((n - 1) / n * ((loo - loo.mean(axis=0)) ** 2).sum(axis=0))
    return full, err


def pool(values, errors):
    """Inverse-variance mean of independent values: mean, error 1/sqrt(sum w), chi^2 = sum w (v - mean)^2
    with n - 1 degrees of freedom, and the inflation factor max(1, sqrt(chi^2 / dof))."""
    v, e = np.asarray(values, dtype=np.float64), np.asarray(errors, dtype=np.float64)
    w = 1.0 / e ** 2
    m = float((w * v).sum() / w.sum())
    chi2, dof = float((w * (v - m) ** 2).sum()), int(v.size - 1)
    return {"value": m, "error": float(1.0 / math.sqrt(w.sum())), "chi2": chi2, "dof": dof,
            "inflation": max(1.0, math.sqrt(chi2 / dof)) if dof > 0 else 1.0}


# ---- output -------------------------------------------------------------------------------------
def fmt(value, error, scale=1.0):
    """value(error) with two digits of the error, both multiplied by `scale`."""
    v, e = value * scale, error * scale
    if not (math.isfinite(v) and math.isfinite(e)) or e <= 0:
        return f"{v:.6g}({e:.2g})"
    dec = max(0, 1 - int(math.floor(math.log10(e))))
    if round(e * 10 ** dec) >= 100:
        dec = max(0, dec - 1)
    if dec == 0:
        return f"{v:.0f}({e:.0f})"
    return f"{v:.{dec}f}({round(e * 10 ** dec):d})"


def sigma(diff, error):
    return diff / error if error > 0 else float("nan")


def clean(x):
    """NaN/inf -> None, numpy -> python (strict JSON)."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, (np.integer, np.bool_)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(float(x)) else None
    return x


def write_outputs(prefix, table, payload):
    """The table to stdout and <prefix>.txt, the payload to <prefix>.json."""
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    print(table)
    prefix.with_suffix(".txt").write_text(table + "\n")
    prefix.with_suffix(".json").write_text(json.dumps(clean(payload), indent=1) + "\n")
    print(f"-> {prefix.with_suffix('.json')}")


def default_prefix(runs, stem):
    """<parent of the first run>/<stem>: the job output folder for runs OUT/<run>."""
    return Path(runs[0]).resolve().parent / stem
