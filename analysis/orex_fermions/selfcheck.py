"""Self-check of analysis/orex_fermions: builds synthetic run folders with the file names, keys, shapes
and dtypes that main/main_orex_fermions.py writes (the driver line each one mirrors is noted where it is
built), with planted values, runs the three scripts on them as the README says (subprocess, python -I)
and asserts that they recover the planted values within their errors. numpy only, a few seconds.

Planted: four runs as MODE=plaq16c (rex_c, orex_d, rex_d, orex_c; 10 rungs of the L_d = 2 ladder, 2
ladders, 20 therm steps + 420 measured, K = 1 against K = 8); plaquette per rung = known mean + AR(1)
noise of tau_int = 2 that follows the rung (so the labels must be used to recover it), with REX - O-REX =
+2e-4 at c = 1 only; region plaquettes with an O-REX core deficit -2e-3 exp(-t/60) and a constant margin
deficit -1.5e-4 below c = 1; Gaussian works with known variances and free energies, swaps accepted with
min(1, exp(-W_pair)) as the driver does; block HMC acceptance 0.88; HMC dH Gaussian with <exp(-dH)> = 1.

Usage: python -I analysis/orex_fermions/selfcheck.py [--dir DIR]   (exit status 1 if an assertion fails)
"""

import argparse
import csv
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # _load next to this file, also under python -I

import numpy as np  # noqa: E402

from _load import ATTEMPT_KEYS, STEP_FIELDS, block_jackknife, gamma_method, pool  # noqa: E402

HERE = Path(__file__).resolve().parent
LADDER = [0.0, 0.15502278884846185, 0.2904592188694153, 0.411543748676395, 0.5210685317571481,
          0.6195381147564702, 0.7117479450842094, 0.8032176435797718, 0.898691024923705, 1.0]  # doc 5j, L_d = 2
R, C, THERM, STEPS, CUT = len(LADDER), 2, 20, 420, 40
TOTAL = THERM + STEPS
RHO, SIG_P = 0.6, 4e-4  # AR(1): tau_int = (1 + rho) / (2 (1 - rho)) = 2
TAU = (1 + RHO) / (2 * (1 - RHO))
REF = 0.564898
MU = [0.5600 + 0.0005 * r for r in range(R - 1)]  # plaquette per rung below c = 1
GAP = 2e-4  # REX - O-REX at c = 1
SIG_REG = np.array([1e-3, 4e-4, 2e-4])  # core, margin, outside noise
A_CORE, T_CORE, D_MARGIN = 2e-3, 60.0, -1.5e-4
HMC_S2, BLOCK_ACC = 0.25, 0.88
WALL = {1: (7.13, 0.02), 8: (10.18, 3.05)}  # seconds per step, protocol seconds per step


def var_gauge(K, k):
    return 1.40 + 0.02 * k if K == 1 else 0.25 + 0.03 * k


def var_schur(K):
    return 0.0 if K == 1 else 0.10


def free_energy(k):
    return 0.2 - 0.05 * k


def ar1(rng, n, shape, sd):
    x = np.empty((n,) + shape)
    x[0] = rng.normal(size=shape) * sd
    for t in range(1, n):
        x[t] = RHO * x[t - 1] + math.sqrt(1 - RHO ** 2) * sd * rng.normal(size=shape)
    return x


def core_deficit(t):
    return -A_CORE * np.exp(-np.asarray(t, dtype=np.float64) / T_CORE)


def make_run(out, K, c1_offset, seed, region_rows_dropped=0):
    """One run folder as main_orex_fermions.py writes it with --region-plaquettes, option 1."""
    #  [:::]  one seed per run, as the job's SSEED + i
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True)
    labels = np.tile(np.arange(R)[:, None], (1, C))  # slot -> rung, rex.py:483 (slot-major start)
    noise_p = ar1(rng, TOTAL, (R, C), SIG_P)  # indexed by rung: follows the walker carrying the rung
    noise_r = ar1(rng, TOTAL, (R, C, 3), SIG_REG)
    mu = np.array(MU + [REF + c1_offset])
    hist = {n: [] for n in ("labels", "plaquette", "trajectory_labels", "exp_minus_dH", "defect_action")}
    region_rows, records, rows = [], [], []
    for t in range(TOTAL):
        therm = t < THERM
        K_t = 1 if therm else K  # main_orex_fermions.py:462, n_step=1 during --therm
        traj_labels = labels.copy()
        dH = rng.normal(HMC_S2 / 2, math.sqrt(HMC_S2), (R, C))
        hmc_acc = float((rng.random((R, C)) < np.exp(-dH)).mean())
        parity = t % 2  # --swap-parity alternating: rex.py:521
        pairs = list(range(parity, R - 1, 2))
        pos = np.argsort(labels, axis=0)  # (rungs, chains): slot carrying rung k, rex.py:512 _slot_of_rung
        up, down, decisions = [], [], []
        for k in pairs:
            vg, vs, dF = var_gauge(K_t, k), var_schur(K_t), free_energy(k)
            g = [rng.normal(vg / 2 + s * dF, math.sqrt(vg), C) for s in (1, -1)]
            sc = [rng.normal(vs / 2, math.sqrt(vs), C) if vs > 0 else np.zeros(C) for _ in (1, -1)]
            accept = np.log(rng.random(C)) < -(g[0] + sc[0] + g[1] + sc[1])  # orex.py:354-356
            lo, hi = pos[k].copy(), pos[k + 1].copy()
            labels[lo, np.arange(C)] = np.where(accept, k + 1, k)  # orex.py:357-359
            labels[hi, np.arange(C)] = np.where(accept, k, k + 1)
            up.append((k, g[0], sc[0]))
            down.append((k, g[1], sc[1]))
            decisions.append(accept)
        # one record per round, up replicas (pair-major, chain-minor) then down: orex.py:364-372, record_arrays
        # main_orex_fermions.py:203-212 (protocol record fields orex.py:427-436)
        n = 2 * len(pairs) * C
        gauge = np.concatenate([x[1] for x in up] + [x[1] for x in down])
        schur = np.concatenate([x[2] for x in up] + [x[2] for x in down])
        pr = np.repeat(np.array(pairs, dtype=np.int64), C)
        c_lo, c_hi = np.array(LADDER)[pr], np.array(LADDER)[pr + 1]
        nu = K_t - 1
        records.append({
            "step": np.full(n, t), "therm": np.full(n, int(therm)), "n_step": np.full(n, K_t),
            "parity": np.full(n, parity),
            "pair": np.tile(pr, 2), "chain": np.tile(np.arange(C, dtype=np.int64), 2 * len(pairs)),
            "up": np.concatenate([np.ones(n // 2, bool), np.zeros(n // 2, bool)]),
            "c_start": np.concatenate([c_lo, c_hi]), "c_target": np.concatenate([c_hi, c_lo]),
            "work": gauge + schur, "gauge": gauge, "schur": schur,
            "schur_S0": rng.chisquare(24, n).astype(np.float64) if K_t > 1 else np.full(n, np.nan),
            "block_accepted": rng.binomial(nu, BLOCK_ACC, n).astype(np.int64) if nu > 0 else np.zeros(n, np.int64),
            "schur_accepted": np.full(n, -1, dtype=np.int64), "n_updates": np.full(n, nu),
            "block_dH_rms": np.abs(rng.normal(0.5, 0.05, n)) if nu > 0 else np.full(n, np.nan),
            "accepted": np.tile(np.concatenate(decisions), 2)})
        # after the swaps: per-slot observables (rex.py:602-610) and the region rows (main_orex_fermions.py:427-431)
        rung = labels
        cc = np.arange(C)[None, :]
        plaq = mu[rung] + noise_p[t][rung, cc]
        reg = noise_r[t][rung, cc]  # (slots, chains, 3)
        outside = 0.5650 + 0.0004 * rung + reg[..., 2]
        below = rung < R - 1
        d_core = core_deficit(t) * below if K > 1 else 0.0
        d_margin = D_MARGIN * below if K > 1 else 0.0
        region_rows.append(np.stack([outside + d_core + reg[..., 0], outside + d_margin + reg[..., 1], outside],
                                    axis=-1).reshape(R * C, 3))  # entry b = slot * n_chains + chain (rex.py:463)
        for name, x in (("labels", labels.copy()), ("plaquette", plaq), ("trajectory_labels", traj_labels),
                        ("exp_minus_dH", np.exp(-dH)), ("defect_action", rng.normal(30, 3, (R, C)))):
            hist[name].append(x)
        wall, prot = WALL[K_t]
        att = len(pairs) * C
        w = rng.normal(wall, 0.2)
        rows.append({"step": t, "therm": int(therm), "n_step": K_t,
                     "swap_accepted": int(np.concatenate(decisions).sum()),
                     "swap_proposed": att, "hmc_acceptance": hmc_acc, "hmc_solves": 22, "hmc_cg_iter": 1940,
                     "schur_solves": 3 if K_t > 1 else 0, "schur_cg_iter": 600 if K_t > 1 else 0,
                     "block_solves": 56 if K_t > 1 else 0, "block_cg_iter": 5000 if K_t > 1 else 0,
                     "protocol_replicas": 2 * att, "updates": nu, "wall_s": w, "protocol_s": prot,
                     "block_s": 0.76 * prot if K_t > 1 else 0.0, "schur_s": 0.24 * prot if K_t > 1 else 0.0,
                     "schur_replica_solves": 54 if K_t > 1 else 0, "block_replica_solves": 1009 if K_t > 1 else 0})

    # steps.csv: header STEP_FIELDS, ints as ints, floats with repr (main_orex_fermions.py:410, io.py:156-212)
    with open(out / "steps.csv", "w", newline="") as handle:
        wr = csv.writer(handle)
        wr.writerow(STEP_FIELDS)
        for r in rows:
            wr.writerow([repr(float(r[f])) if isinstance(r[f], float) else str(int(r[f])) for f in STEP_FIELDS])
    # attempts.npz: ATTEMPT_KEYS concatenated over the records (main_orex_fermions.py:215-218, 435)
    np.savez(out / "attempts.npz", **{k: np.concatenate([rec[k] for rec in records]) for k in ATTEMPT_KEYS})
    # replica_history.npz: measured steps in <name>, --therm steps in therm_<name> (main_rex_fermions.py:372-388)
    arrays = {}
    for name, xs in hist.items():
        dtype = np.int64 if "labels" in name else np.float64
        arrays[name] = np.array(xs[THERM:], dtype=dtype)
        arrays["therm_" + name] = np.array(xs[:THERM], dtype=dtype)
    np.savez(out / "replica_history.npz", **arrays, ladder=np.array(LADDER), parameter_ladder=np.array(LADDER),
             swap_every=np.asarray(1), thermal_steps=np.asarray(THERM))
    # region_plaquette.npz (main_orex_fermions.py:437-438); 10^4 block at margin 4 on 16^4: 256 core sites
    keep = TOTAL - region_rows_dropped  # a run killed between two writes of write_outputs
    np.savez(out / "region_plaquette.npz", plaquette=np.asarray(region_rows[:keep]),
             regions=np.array(["core", "margin", "outside"]), sites=np.array([256, 10000 - 256, 16 ** 4 - 10000]))
    # run_meta.json (main_orex_fermions.py:444-447; parameters = a subset of vars(args))
    meta = {"algorithm": "orex_fermions_option1",
            "parameters": {"option": 1, "orex_steps": [K], "n_chains": C, "therm": THERM, "steps": 1000000,
                           "ladder_values": LADDER, "block_size": 10, "margin": 4, "seed": seed,
                           "region_plaquettes": True},
            "run": {"lattice": [16, 16, 16, 16], "B": R * C, "n_rungs": R}, "steps_done": TOTAL, "finished": False,
            "elapsed_seconds": 1600.0, "summary": {}}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


# ---- checks -------------------------------------------------------------------------------------
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f": {detail}" if detail else ""))


def within(value, error, target, n_sigma):
    return abs(value - target) < n_sigma * error


def sweep(name, z, max_z=5.0):
    """Many values against their planted targets, z = (value - target) / error: no |z| above max_z and a
    mean z^2 within 1 +- 4 sqrt(2/n), which also fails when the errors are too large."""
    z = np.asarray(z, dtype=np.float64)
    q, band = float((z ** 2).mean()), 4 * math.sqrt(2 / z.size)
    check(f"{name} [{z.size} values: max |z| < {max_z:g}, mean z^2 in 1 +- {band:.2f}]",
          np.all(np.isfinite(z)) and np.abs(z).max() < max_z and abs(q - 1) < band,
          f"max |z| {np.abs(z).max():.2f}, mean z^2 {q:.2f}")


def run_script(script, args, out):
    cmd = [sys.executable, "-I", str(HERE / script)] + [str(a) for a in args] + ["--out", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout, proc.stderr)
        raise SystemExit(f"{script} failed")
    return json.loads(Path(str(out) + ".json").read_text())


def unit_checks(rng):
    x = np.zeros((20000, 4))
    x[0] = rng.normal(size=4)
    eps = rng.normal(size=x.shape) * math.sqrt(1 - RHO ** 2)
    for t in range(1, x.shape[0]):
        x[t] = RHO * x[t - 1] + eps[t]
    g = gamma_method(x)
    exact = math.sqrt(2 * TAU / x.size)
    check("gamma: tau_int of AR(1) (planted 2)", within(g["tau_int"], g["tau_int_error"], TAU, 3),
          f"{g['tau_int']:.3f}({g['tau_int_error']:.3f})")
    check("gamma: error of AR(1) mean vs exact", abs(g["error"] / exact - 1) < 0.15, f"ratio {g['error'] / exact:.3f}")
    y = rng.normal(size=(64, 2))
    m, e = block_jackknife(y, 8)
    bm = y.reshape(8, 8, 2).mean(axis=1).reshape(-1)
    check("block jackknife = standard error of the block means", abs(e - bm.std(ddof=1) / 4) < 1e-12)
    p = pool([1.0, 3.0], [1.0, 1.0])
    check("pool: mean 2, error 1/sqrt2, chi2 2, inflation sqrt2",
          abs(p["value"] - 2) < 1e-12 and abs(p["error"] - 0.5 ** 0.5) < 1e-12 and abs(p["chi2"] - 2) < 1e-12
          and abs(p["inflation"] - 2 ** 0.5) < 1e-12)


def ar1_mean_error(n_steps, n_chains, sd):
    """Exact error of the mean of n_chains independent stationary AR(1) series of n_steps."""
    n = n_steps
    f = (1 + RHO) / (1 - RHO) - 2 * RHO * (1 - RHO ** n) / (n * (1 - RHO) ** 2)
    return sd * math.sqrt(f / (n * n_chains))


def main(argv=None):
    p = argparse.ArgumentParser(description="Self-check of analysis/orex_fermions on synthetic runs.")
    p.add_argument("--dir", default=None, help="build the runs here and keep them (default: a temporary folder)")
    args = p.parse_args(argv)
    t0 = time.time()
    unit_checks(np.random.default_rng(7))
    tmp = None if args.dir else tempfile.TemporaryDirectory()
    root = Path(args.dir or tmp.name) / "plaq16c_test"
    runs = {"rex_c": (1, GAP, 16231, 0), "orex_d": (8, 0.0, 16232, 0), "rex_d": (1, GAP, 16233, 0),
            "orex_c": (8, 0.0, 16234, 5)}
    for name, (K, off, seed, drop) in runs.items():
        make_run(root / name, K, off, seed, drop)
    d = {n: root / n for n in runs}
    built = time.time()

    # 1. c1_plaquette
    groups = ["--group", f"rex={d['rex_c']},{d['rex_d']}", "--group", f"orex={d['orex_c']},{d['orex_d']}"]
    c1 = run_script("c1_plaquette.py", [d["rex_c"], d["rex_d"], d["orex_c"], d["orex_d"]] + groups,
                    root / "c1_plaquette")
    z = []
    for x in c1["runs"]:
        planted = MU + [REF + (GAP if x["name"].startswith("rex") else 0.0)]
        z += [(q["value"] - planted[q["rung"]]) / q["error"] for q in x["rungs"]]
    sweep("c1: plaquette per rung = planted (labels followed), 4 runs x 10 rungs", z)
    exact = ar1_mean_error(TOTAL - CUT, C, SIG_P)
    ratios = [x["rungs"][-1]["error"] / exact for x in c1["runs"]]
    check("c1: c = 1 error / exact AR(1) error in [0.6, 1.6]", all(0.6 < r < 1.6 for r in ratios),
          " ".join(f"{r:.2f}" for r in ratios))
    sweep("c1: tau_int at c = 1 = 2", [(x["rungs"][-1]["tau_int"] - TAU) / x["rungs"][-1]["tau_int_error"]
                                       for x in c1["runs"]], 3.5)
    dd = c1["differences"]["rex-orex"]
    top = dd["rungs"][dd["top"]]
    check("c1: rex - orex at c = 1 = planted +2e-4 (3 sigma)", within(top["diff"], top["error"], GAP, 3),
          f"{top['diff'] * 1e6:.1f}({top['error'] * 1e6:.1f})e-6, {top['sigma']:.1f} sigma")
    check("c1: the c = 1 gap is detected (> 4 sigma)", top["sigma"] > 4)
    sweep("c1: rex - orex = 0 on rungs 0-8", [q["sigma"] for q in dd["rungs"][:-1]], 4)
    o = c1["groups"]["orex"]["c1_vs_reference"]
    check("c1: pooled orex at c = 1 = reference (3 sigma)", abs(o["sigma"]) < 3, f"{o['sigma']:+.2f} sigma")
    check("c1: inflation >= 1 and inflated errors >= errors",
          all(g["inflation_all_rungs"] >= 1 and all(q["error_inflated"] >= q["error"] for q in g["rungs"])
              for g in c1["groups"].values()))

    # 2., 3. with the default blocks (4-8 per ladder: errors with few degrees of freedom, |t_7| > 4 in 0.5 %
    # of the values) as a smoke test; the assertions below use more blocks, the same estimators
    pairs = [f"{d['rex_c']}:{d['orex_d']}", f"{d['rex_d']}:{d['orex_c']}"]  # as the job: subsets swapped
    all_runs = [d["rex_c"], d["orex_d"], d["rex_d"], d["orex_c"]]
    smoke = [run_script("region_plaquette.py", pairs, root / "region_plaquette"),
             run_script("acceptance_work.py", all_runs, root / "acceptance_work")]
    check("region_plaquette and acceptance_work run with the default options", all(smoke))

    # 2. region_plaquette
    rg = run_script("region_plaquette.py", pairs + ["--bins", 16, "--window-bins", 5], root / "region_plaquette_b16")
    expect = []
    for w in range(len(rg["pooled_windows"])):
        a, b = rg["pairs"][0]["window_steps"][w]
        expect.append((R - 1) / R * core_deficit(np.arange(a, b + 1)).mean())
    win = [x[0] for x in rg["pooled_windows"]]
    sweep("region: core diff per window = planted transient",
          [(x["value"] - e) / x["error"] for x, e in zip(win, expect)], 3.5)
    print("      windows [1e-4], found / planted: " + "  ".join(f"{x['value'] * 1e4:.2f}({x['error'] * 1e4:.2f}) / "
                                                            f"{e * 1e4:.2f}" for x, e in zip(win, expect)))
    check("region: first window core diff < 0 (> 3 sigma)", win[0]["value"] / win[0]["error"] < -3,
          f"{win[0]['value'] / win[0]['error']:.1f} sigma")
    check("region: last window core diff = 0 (3 sigma)", abs(win[-1]["value"] / win[-1]["error"]) < 3,
          f"{win[-1]['value'] / win[-1]['error']:.1f} sigma")
    tr = rg["trend"][0]
    check("region: core slope > 0 (> 2 sigma)", tr["slope_sigma"] > 2, f"{tr['slope_sigma']:.1f} sigma")
    m = rg["pooled_all_rungs"][1]
    check("region: margin diff, all rungs = -1.35e-4 (3 sigma)",
          within(m["value"], m["error"], (R - 1) / R * D_MARGIN, 3),
          f"{m['value'] * 1e4:.2f}({m['error'] * 1e4:.2f})e-4")
    full = core_deficit(np.arange(CUT, TOTAL)).mean()
    per = [x[0] for x in rg["pooled_rungs"]]
    sweep("region: core diff per rung = planted", [(per[r]["value"] - (full if r < R - 1 else 0.0)) / per[r]["error"]
                                                   for r in range(R)], 4)
    c1v = rg["c1"]["values"]
    for q, name in enumerate(("core", "margin")):
        sweep(f"region: c = 1 {name} - outside = 0 in every run", [v[q][0] / v[q][1] for v in c1v.values()], 3.5)

    # 3. acceptance_work
    aw = run_script("acceptance_work.py", all_runs + ["--bins", 20], root / "acceptance_work_b20")["runs"]
    z = {k: [] for k in ("acc", "mean", "vg", "vs", "jar", "jar_pair", "block", "hmc", "hmc_acc")}
    exact_jar, no_block, cost = [], [], []
    for run in aw:
        for r in run["per_K"]:
            K, pe = r["K"], r["per_edge"]
            exp_acc = [math.erfc(math.sqrt(var_gauge(K, k) + var_schur(K)) / 2) for k in r["edges"]]
            att = np.load(root / run["name"] / "attempts.npz")
            for i, k in enumerate(r["edges"]):
                def zz(s, target):
                    return (pe[s]["value"][i] - target) / pe[s]["error"][i]
                z["acc"].append(zz("acceptance", exp_acc[i]))
                z["vg"].append(zz("gauge_var", var_gauge(K, k)))
                if K > 1:
                    z["vs"].append(zz("schur_var", var_schur(K)))
                    z["block"].append(zz("block_acceptance", BLOCK_ACC))
                elif pe["block_acceptance"]["value"][i] is not None:
                    no_block.append((run["name"], k))
                # exponential averages: against the planted values where Var W_pair <~ 1 (O-REX); for plain REX
                # (Var W_pair ~ 3) a few hundred attempts miss the tail that holds <e^-W_pair> = 1, so there the
                # check is that the script computes them exactly (direct recomputation from attempts.npz)
                dF = free_energy(k)
                if K > 1:
                    z["jar"] += [zz("exp_up", math.exp(-dF)), zz("exp_down", math.exp(dF))]
                    z["jar_pair"].append(zz("exp_pair", 1.0))
                m = (att["step"] >= CUT) & (att["therm"] == 0) & (att["pair"] == k)
                wu, wd = att["work"][m & att["up"]], att["work"][m & ~att["up"]]
                direct = {"exp_up": np.exp(-wu).mean(), "exp_down": np.exp(-wd).mean(),
                          "exp_pair": np.exp(-wu - wd).mean()}
                exact_jar += [(run["name"], k, s) for s, v in direct.items() if abs(pe[s]["value"][i] - v) > 1e-12 * v]
            me = r["mean_over_edges"]["acceptance"]
            z["mean"].append((me["value"] - float(np.mean(exp_acc))) / me["error"])
            hc = r["hmc_cost"]
            z["hmc"].append((hc["hmc_exp_minus_dH"][0] - 1) / hc["hmc_exp_minus_dH"][1])
            z["hmc_acc"].append((hc["hmc_acceptance"][0] - math.erfc(math.sqrt(HMC_S2 / 8))) / hc["hmc_acceptance"][1])
            cost.append(hc["seconds_per_attempt"] / (WALL[K][0] / (4.5 * C)) - 1)
    sweep("acceptance per edge = erfc(sqrt(Var W)/2), 4 runs x 9 edges", z["acc"])
    sweep("acceptance, mean over edges = planted", z["mean"], 3.5)
    sweep("works: Var W_gauge per edge = planted", z["vg"])
    sweep("works: Var W_Schur per edge = 0.10 for O-REX", z["vs"])
    sweep("Jarzynski, O-REX: <e^-W> up / down = e^-+dF", z["jar"])
    sweep("Jarzynski, O-REX: <e^-W_pair> = 1", z["jar_pair"])
    check("Jarzynski, all runs: equal to a direct recomputation from attempts.npz", not exact_jar, f"off: {exact_jar}")
    sweep("block HMC acceptance = 0.88 for O-REX", z["block"])
    check("block HMC acceptance absent for REX (K = 1)", not no_block, f"off: {no_block}")
    sweep("HMC: <exp(-dH)> = 1", z["hmc"], 3.5)
    sweep("HMC: acceptance = erfc(sqrt(Var dH / 8))", z["hmc_acc"], 3.5)
    check("cost: seconds per attempt = wall / 9 attempts per step (2 %)", max(abs(c) for c in cost) < 0.02,
          " ".join(f"{c:+.3f}" for c in cost))

    n_fail = RESULTS.count(False)
    print(f"\n{len(RESULTS) - n_fail} of {len(RESULTS)} checks passed; runs built in {built - t0:.1f} s, "
          f"total {time.time() - t0:.1f} s" + (f"; outputs kept in {root}" if args.dir else ""))
    if tmp is not None:
        tmp.cleanup()
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
