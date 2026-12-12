"""Self-check of analysis/orex_fermions: builds synthetic run folders with the file names, keys, shapes
and dtypes that main/main_orex_fermions.py writes (the driver line each one mirrors is noted where it is
built), with planted values, runs the scripts on them as the README says (subprocess, python -I)
and asserts that they recover the planted values within their errors. numpy only, a few seconds.

Planted: four runs as MODE=plaq16c (rex_c, orex_d, rex_d, orex_c; 10 rungs of the L_d = 2 ladder, 2
ladders, 20 therm steps + 420 measured, K = 1 against K = 8); plaquette per rung = known mean + AR(1)
noise of tau_int = 2 that follows the rung (so the labels must be used to recover it), with REX - O-REX =
+2e-4 at c = 1 only; region plaquettes with an O-REX core deficit -2e-3 exp(-t/60) and a constant margin
deficit -1.5e-4 below c = 1; Gaussian works with known variances and free energies, swaps accepted with
min(1, exp(-W_pair)) as the driver does; block HMC acceptance 0.88; HMC dH Gaussian with <exp(-dH)> = 1.

NEO-REX (acceptance_work.py on --flow runs, compare_runs.py): five runs as MODE=neorex8 (5 rungs of
LADDER8, 8 ladders, 30 therm steps + 370, K cycle 4,8, option 1, margin 2): n8_orex (O-REX, no flow
fields), n8_joint (a trained layer: G = gauge + flow_gauge - lnJ with a small variance), n8_init (an
untrained one, and a wide Schur term on edge 3 so that the Jarzynski warning must fire there only) and
n8_qb, all with seed 8400, plus n8_s2 (seed 8401, K cycle 8,4: not pairable). The five work parts are
Gaussian with planted means per direction and a planted covariance (loading matrix per run and edge),
<e^-W_up> = e^-dF exactly; runs of one seed share the swap uniforms, the --therm works, and half of the
work noise of matched attempts; their histories are identical until the first accepted K > 1 swap of a
ladder in either run, as the driver's are.

acceptance_limit.py: on n8_orex, n8_qb and n8_joint (seed 8400), the pair variances of W, G and
flow_pf + Schur per edge and K, <min(1, e^-W_pair)> and the Gaussian prediction against the planted
acceptance erfc(sqrt(Var W_pair / 8)), zero skewness and excess kurtosis, the variance identity and the
differences.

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

from _load import (ATTEMPT_KEYS, FLOW_ATTEMPT_KEYS, FLOW_STEP_FIELDS, STEP_FIELDS, WORK_PARTS,  # noqa: E402
                   block_jackknife, gamma_method, pool)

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


# ---- NEO-REX runs as MODE=neorex8 (job/debug_orex_fermions.sh:295-317) --------------------------
LADDER8 = [0.6195381147564702, 0.7117479450842094, 0.8032176435797718, 0.898691024923705, 1.0]  # LADDER8
R8, C8, THERM8, STEPS8 = len(LADDER8), 8, 30, 370  # CHAINS8, THERM8
TOTAL8 = THERM8 + STEPS8
# share of the work noise common to matched attempts of runs with one seed: small, so that the values of
# different runs are nearly independent (the shared swap uniforms make the pairing of compare_runs work)
RHO_SHARED = 0.25
SIG_SCHUR, SIG_SCHUR_WIDE = 0.4, 2.0
BLOCK_ACC8 = 0.91
# seconds per step: (wall, protocol, layers) by kind and K (doc 5j pilot: +0.64 s per K = 4 step, +1.28 s per K = 8)
WALL8 = {False: {1: (7.0, 0.05, 0.0), 4: (8.47, 4.42, 0.0), 8: (14.10, 10.07, 0.0)},
         True: {1: (7.0, 0.05, 0.0), 4: (9.11, 5.06, 0.64), 8: (15.46, 11.35, 1.28)}}
PART_ROWS = ("gauge", "flow_gauge", "minus_lnJ", "flow_pf", "schur")  # rows of the loading matrix


def loadings(kind, k, K):
    """Loading matrix L (parts x noises) of edge k at K: parts = mean + L z, z standard normal (5)."""
    a = 0.95 - 0.05 * k - (0.25 if K == 8 else 0.0)  # the jumps
    s = SIG_SCHUR_WIDE if (kind == "init" and k == 3) else SIG_SCHUR
    L = np.zeros((5, 5))
    L[0, 0], L[4, 4] = a, s
    if kind in ("joint", "qb"):  # a trained layer cancels most of the jump noise in G
        f = 0.55 if kind == "joint" else 0.65
        L[1, :2] = -f * a, 0.20
        L[2, 0], L[2, 2] = -0.25 * a, 0.25
        L[3, 0], L[3, 3] = 0.04, 0.08
        L[4, 0], L[4, 3] = 0.10, 0.10
    elif kind == "init":  # the untrained field: layer noise that does not cancel the jumps
        L[1, 1], L[2, 2], L[3, 3] = 0.15, 0.20, 0.01
    return L


def neo_planted(kind, k, K):
    """Planted per-replica values of edge k at K (module doc): var and covariances of WORK_PARTS from L,
    means per direction, acceptance, Var W_pair."""
    L = loadings(kind, k, K)
    vec = {"gauge": L[0], "flow_gauge": L[1], "minus_lnJ": L[2], "G": L[0] + L[1] + L[2], "flow_pf": L[3],
           "schur": L[4], "work": L.sum(axis=0)}
    var = {p: float(v @ v) for p, v in vec.items()}
    dF, flow = free_energy(k), kind != "orex"
    mean = {}
    for d, sgn in (("up", 1.0), ("down", -1.0)):
        m = {"flow_gauge": 0.05 * sgn if flow else 0.0, "minus_lnJ": -0.03 * sgn if flow else 0.0,
             "flow_pf": (-0.16 * sgn if kind in ("joint", "qb") else 0.0) + 0.5 * var["flow_pf"],
             "schur": 0.5 * var["schur"]}
        m["gauge"] = sgn * dF + 0.5 * var["work"] - sum(m.values())  # <e^-W_up> = e^-dF, <e^-W_down> = e^dF
        m["G"] = m["gauge"] + m["flow_gauge"] + m["minus_lnJ"]
        m["work"] = m["G"] + m["flow_pf"] + m["schur"]
        mean[d] = m
    cov = {f"cov:{x}:{y}": float(vec[x] @ vec[y]) for x, y in (("G", "flow_pf"), ("G", "schur"), ("flow_pf", "schur"))}
    rest = vec["G"] + vec["flow_pf"]
    return {"L": L, "var": var, "mean": mean, "cov": cov, "acceptance": math.erfc(math.sqrt(var["work"]) / 2),
            "pair_var": 2 * var["work"], "pair_rest_var": 2 * float(rest @ rest)}


def k_of(step, cycle):
    """K of a measured step: orex.n_step_of with --swap-parity alternating (orex.py:293-300)."""
    return cycle[(step // 2) % len(cycle)]


def make_neorex_group(root, specs, seed):
    """Runs of one seed (one MODE=neorex8 job: --seed NSEED for every entry of NRUNS). specs: name ->
    (kind, K cycle). Returns per run the first step at which each ladder's configuration leaves the common
    path (its first accepted K > 1 swap; None if never)."""
    #  [: :]  one seed for the whole job: the shared draws below are the driver's common streams
    shared = np.random.default_rng(seed)
    own = {name: np.random.default_rng([seed, i + 1]) for i, name in enumerate(specs)}
    st = {name: {"labels": np.tile(np.arange(R8)[:, None], (1, C8)), "records": [], "rows": [],
                 "hist": {n: [] for n in ("labels", "plaquette", "trajectory_labels", "exp_minus_dH", "defect_action")},
                 "leave": [None] * C8} for name in specs}
    mu = 0.556 + 0.0025 * np.arange(R8)
    for t in range(TOTAL8):
        therm = t < THERM8
        parity = t % 2  # rex.py:521
        pairs = list(range(parity, R8 - 1, 2))
        P = len(pairs)
        u = shared.random((P, C8))  # swap uniforms: one draw of n_chains per pair, k ascending (orex.py:353-356)
        z_s = shared.normal(size=(P, 2, C8, 5))
        g_therm = shared.normal(size=(P, 2, C8))
        noise_s = shared.normal(size=(R8, C8)) * 4e-4
        for name, (kind, cycle) in specs.items():
            rng, S = own[name], st[name]
            neo = kind != "orex"
            K = 1 if therm else k_of(t, cycle)  # main_orex_fermions.py:551, n_step = 1 during --therm
            labels = S["labels"]
            traj_labels = labels.copy()
            pos = np.argsort(labels, axis=0)
            z = math.sqrt(RHO_SHARED) * z_s + math.sqrt(1 - RHO_SHARED) * rng.normal(size=(P, 2, C8, 5))
            parts = {p: np.zeros((P, 2, C8)) for p in PART_ROWS}
            decisions = []
            for i, k in enumerate(pairs):
                if therm:  # plain REX: the jump only, identical in every run of the seed (no layer, no Schur)
                    v = var_gauge(1, k)
                    for j, sgn in enumerate((1.0, -1.0)):
                        parts["gauge"][i, j] = sgn * free_energy(k) + v / 2 + math.sqrt(v) * g_therm[i, j]
                else:
                    pl = neo_planted(kind, k, K)
                    for j, d in enumerate(("up", "down")):
                        x = z[i, j] @ pl["L"].T  # (C, 5)
                        for q, p in enumerate(PART_ROWS):
                            parts[p][i, j] = pl["mean"][d][p] + x[:, q]
            # work in the driver's order: (gauge + schur) (orex.py:427), then + flow_gauge - lnJ + flow_pf (neorex.py:340)
            lnJ = -parts["minus_lnJ"]
            work = parts["gauge"] + parts["schur"] + parts["flow_gauge"] - lnJ + parts["flow_pf"]
            for i, k in enumerate(pairs):
                accept = np.log(u[i]) < -(work[i, 0] + work[i, 1])  # orex.py:354-356
                lo, hi = pos[k].copy(), pos[k + 1].copy()
                labels[lo, np.arange(C8)] = np.where(accept, k + 1, k)  # orex.py:357-359
                labels[hi, np.arange(C8)] = np.where(accept, k, k + 1)
                decisions.append(accept)
                if not therm:
                    for c in np.nonzero(accept)[0]:
                        if S["leave"][c] is None:
                            S["leave"][c] = t
            # one record per round (orex_round, orex.py:364-372): up replicas pair-major, chain-minor, then down;
            # record_arrays (main_orex_fermions.py:240-249): ATTEMPT_KEYS, then FLOW_ATTEMPT_KEYS with --flow
            n = 2 * P * C8

            def flat(x):  # (P, 2, C) -> up rows then down rows
                return np.concatenate([x[:, 0].reshape(-1), x[:, 1].reshape(-1)])

            pr = np.repeat(np.array(pairs, dtype=np.int64), C8)
            c_lo, c_hi = np.array(LADDER8)[pr], np.array(LADDER8)[pr + 1]
            nu = K - 1
            rec = {"step": np.full(n, t), "therm": np.full(n, int(therm)), "n_step": np.full(n, K),
                   "parity": np.full(n, parity), "pair": np.tile(pr, 2),
                   "chain": np.tile(np.arange(C8, dtype=np.int64), 2 * P),
                   "up": np.concatenate([np.ones(n // 2, bool), np.zeros(n // 2, bool)]),
                   "c_start": np.concatenate([c_lo, c_hi]), "c_target": np.concatenate([c_hi, c_lo]),
                   "work": flat(work), "gauge": flat(parts["gauge"]), "schur": flat(parts["schur"]),
                   "schur_S0": rng.chisquare(24, n) if K > 1 else np.full(n, np.nan),
                   "block_accepted": rng.binomial(nu, BLOCK_ACC8, n).astype(np.int64) if nu else np.zeros(n, np.int64),
                   "schur_accepted": np.full(n, -1, dtype=np.int64), "n_updates": np.full(n, nu),
                   "block_dH_rms": np.abs(rng.normal(0.4, 0.05, n)) if nu else np.full(n, np.nan),
                   "accepted": np.tile(np.concatenate(decisions), 2)}
            if neo:  # neorex.py:332-340: in every record, zero where no layer ran (therm, K = 1 without --flow-k1)
                rec.update(flow_gauge=flat(parts["flow_gauge"]), lnJ=flat(lnJ), flow_pf=flat(parts["flow_pf"]))
            S["records"].append(rec)
            # history after the swaps (rex.py:602-610): the common path until the ladder's first accepted K > 1 swap
            noise = np.where(np.array([c is not None and t >= c for c in S["leave"]])[None, :],
                             rng.normal(size=(R8, C8)) * 4e-4, noise_s)
            for hname, x in (("labels", labels.copy()), ("plaquette", mu[labels] + noise),
                             ("trajectory_labels", traj_labels), ("exp_minus_dH", np.exp(-rng.normal(0.1, 0.45, (R8, C8)))),
                             ("defect_action", rng.normal(30, 3, (R8, C8)))):
                S["hist"][hname].append(x)
            wall, prot, flow_s = WALL8[neo][K]
            att = P * C8
            row = {"step": t, "therm": int(therm), "n_step": K, "swap_accepted": int(np.concatenate(decisions).sum()),
                   "swap_proposed": att, "hmc_acceptance": float(rng.uniform(0.8, 0.95)), "hmc_solves": 20,
                   "hmc_cg_iter": 1500, "schur_solves": 3 if K > 1 else 0, "schur_cg_iter": 500 if K > 1 else 0,
                   "block_solves": 28 * nu, "block_cg_iter": 900 * nu, "protocol_replicas": 2 * att, "updates": nu * 2 * att,
                   "wall_s": float(rng.normal(wall, 0.1)), "protocol_s": prot, "block_s": 0.7 * (prot - flow_s),
                   "schur_s": 0.25 * (prot - flow_s), "schur_replica_solves": 3 * 2 * att if K > 1 else 0,
                   "block_replica_solves": 28 * nu * 2 * att}
            if neo:  # main_orex_fermions.py:562-564: one batched Lambda solve per layer (doc 5j tests)
                ls = K if K > 1 else 0
                row.update(flow_solves=ls, flow_cg_iter=150 * ls, flow_s=flow_s, flow_replica_solves=ls * 2 * att)
            S["rows"].append(row)

    for name, (kind, cycle) in specs.items():
        S, out, neo = st[name], root / name, kind != "orex"
        out.mkdir(parents=True)
        fields = STEP_FIELDS + (FLOW_STEP_FIELDS if neo else ())  # main_orex_fermions.py:490
        with open(out / "steps.csv", "w", newline="") as handle:
            wr = csv.writer(handle)
            wr.writerow(fields)
            for r in S["rows"]:
                wr.writerow([repr(float(r[f])) if isinstance(r[f], float) else str(int(r[f])) for f in fields])
        keys = ATTEMPT_KEYS + (FLOW_ATTEMPT_KEYS if neo else ())
        np.savez(out / "attempts.npz", **{k: np.concatenate([rec[k] for rec in S["records"]]) for k in keys})
        arrays = {}
        for hname, xs in S["hist"].items():
            dtype = np.int64 if "labels" in hname else np.float64
            arrays[hname] = np.array(xs[THERM8:], dtype=dtype)
            arrays["therm_" + hname] = np.array(xs[:THERM8], dtype=dtype)
        np.savez(out / "replica_history.npz", **arrays, ladder=np.array(LADDER8), parameter_ladder=np.array(LADDER8),
                 swap_every=np.asarray(1), thermal_steps=np.asarray(THERM8))
        # run_meta.json (main_orex_fermions.py:474-479, 529-533): vars(args) with the --flow options, run.flow
        ckpt = {"joint": "pg/pilot8/joint/cnf_checkpoint.pt", "qb": "pg/pilot8/quenched_b/cnf_checkpoint.pt",
                "init": "pg/pilot8/joint/cnf_initial.pt"}.get(kind)
        params = {"option": 1, "orex_steps": list(cycle), "n_chains": C8, "therm": THERM8, "steps": 1000000,
                  "ladder_values": LADDER8, "block_size": 6, "margin": 2, "seed": seed, "swap_parity": "alternating",
                  "start_config": "plaq_e/fast/a/checkpoint", "start_repeat": True, "periodic_translation": True,
                  "beta": 5.6, "kappa": 0.153, "T": 8, "L": 8, "defect_size": 2, "flow": ckpt,
                  "flow_flags": "--nf-layer-type smearing --use-hyper-smearing --hyper-smearing-mode class",
                  "flow_tol": 1e-12, "flow_seed": None, "flow_k1": False}
        run = {"lattice": [8, 8, 8, 8], "B": R8 * C8, "n_rungs": R8, "block": {"block_size": 6, "margin": 2}}
        if neo:  # neorex.FermionNEOREX.describe_flow (neorex.py:393-398) and DefectPatchFlow.describe (237-242)
            run["block"].update(flow_moved_links=226, flow_moved_c_dependent=104)
            run["flow"] = {"moved_links": 226, "flow_tol": 1e-12, "flow_at_k1": False, "flow_seed": 123, "stream": 5,
                           "flow": {"kind": "smearing", "source": {"kind": "cnf", "path": ckpt, "epoch": 215},
                                    "moved_links": 226, "patch_buffer": 2, "hyper_smearing_mode": "class",
                                    "defect": {"size": 2, "time_slice": 4, "space_slice": 3}}}
        meta = {"algorithm": f"{'neorex' if neo else 'orex'}_fermions_option1", "parameters": params, "run": run,
                "steps_done": TOTAL8, "finished": False, "elapsed_seconds": 1190.0, "summary": {}}
        (out / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return {name: st[name]["leave"] for name in specs}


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


def sections(text):
    """The per-run, per-K sections of an acceptance_work table: (run name, lines)."""
    out = []
    for line in text.splitlines():
        if line.startswith("run "):
            out.append((line.split()[1].rstrip(":"), []))
        elif out:
            out[-1][1].append(line)
    return out


def sweeps(name, groups, max_z=5.0):
    """`sweep` on each group (values independent inside a group, correlated between groups, e.g. the parts
    of one attempt); passes if every group passes; the detail lists mean z^2 per group."""
    ok, detail = True, []
    for label, z in groups.items():
        z = np.asarray(z, dtype=np.float64)
        q, band = float((z ** 2).mean()), 4 * math.sqrt(2 / z.size)
        good = bool(np.all(np.isfinite(z)) and np.abs(z).max() < max_z and abs(q - 1) < band)
        ok &= good
        detail.append(f"{label} {q:.2f}" + ("" if good else f" FAIL (max |z| {np.abs(z).max():.2f})"))
    n = sorted(set(len(z) for z in groups.values()))
    check(f"{name} [{len(groups)} sweeps of {'/'.join(map(str, n))} values: max |z| < {max_z:g}, mean z^2 in "
          f"1 +- 4 sqrt(2/n)]", ok, "mean z^2: " + ", ".join(detail))


def direct_neorex(att, K, k):
    """Some NEO_EDGE statistics recomputed from attempts.npz (cut, therm 0, K, edge k)."""
    m = (att["step"] >= CUT) & (att["therm"] == 0) & (att["n_step"] == K) & (att["pair"] == k)
    u, d = m & att["up"], m & ~att["up"]
    G = att["gauge"] + att["flow_gauge"] - att["lnJ"]
    w, rest = att["work"], att["work"] - att["schur"]

    def cov(x, y):
        return 0.5 * (np.cov(x[u], y[u])[0, 1] + np.cov(x[d], y[d])[0, 1])
    return {"G:mean_up": G[u].mean(), "G:var": 0.5 * (G[u].var(ddof=1) + G[d].var(ddof=1)),
            "minus_lnJ:mean_down": -att["lnJ"][d].mean(), "flow_pf:var_up": att["flow_pf"][u].var(ddof=1),
            "work:var_down": w[d].var(ddof=1), "cov:G:flow_pf": cov(G, att["flow_pf"]), "cov:G:schur": cov(G, att["schur"]),
            "cov:flow_pf:schur": cov(att["flow_pf"], att["schur"]), "pair_var": (w[u] + w[d]).var(ddof=1),
            "pair_rest_var": (rest[u] + rest[d]).var(ddof=1), "exp_pair": np.exp(-w[u] - w[d]).mean()}


def neorex_checks(root, specs, leave):
    """acceptance_work.py and compare_runs.py on the MODE=neorex8 runs (module doc)."""
    d = {n: root / n for n in leave}
    names = ("n8_orex", "n8_joint", "n8_qb", "n8_init")
    smoke = run_script("acceptance_work.py", [d[n] for n in names], root / "acceptance_work")  # default --bins 4
    secs = sections((root / "acceptance_work.txt").read_text())
    by = {x["name"]: x for x in smoke["runs"]}
    check("NEO-REX: the O-REX run keeps the O-REX output (no NEO-REX keys or lines)",
          "flow" not in by["n8_orex"] and all("neorex" not in r and "flow_seconds_per_attempt" not in r["hmc_cost"]
                                              for r in by["n8_orex"]["per_K"])
          and all(any("<e^-W> up" in x for x in ls) and not any("work parts" in x for x in ls)
                  for n, ls in secs if n == "n8_orex"))
    check("NEO-REX: the NEO-REX runs get the parts, covariance and Jarzynski tables",
          all(sum(any(h in x for x in ls) for h in ("work parts per replica, <x>", "Var x within", "covariances",
                                                    "Jarzynski (error")) == 4 for n, ls in secs if n != "n8_orex"))
    # the assertions with more blocks (as the O-REX ones above): the same estimators, less noisy errors
    by = {x["name"]: x for x in run_script("acceptance_work.py", [d[n] for n in names] + ["--bins", 20],
                                           root / "acceptance_work_b20")["runs"]}
    # one sweep per quantity, over the 3 runs x 2 K x 4 edges (x 2 directions): the values of one sweep come
    # from different rows; different quantities of one attempt (gauge, G, W, ...) are correlated, so they
    # get their own sweeps
    z = {}

    def add(group, value):
        z.setdefault(group, []).append(value)

    flagged, ln_dominates, cost, off = [], [], [], []
    for name in names[1:]:
        kind = specs[name][0]
        att = np.load(d[name] / "attempts.npz")
        for r in by[name]["per_K"]:
            K, pe, nx = r["K"], r["per_edge"], r["neorex"]
            ne, jz = nx["per_edge"], nx["jarzynski"]
            for i, k in enumerate(r["edges"]):
                pl = neo_planted(kind, k, K)

                def zz(s, target):
                    return (ne[s]["value"][i] - target) / ne[s]["error"][i]
                add("A", (pe["acceptance"]["value"][i] - pl["acceptance"]) / pe["acceptance"]["error"][i])
                add("block", (pe["block_acceptance"]["value"][i] - BLOCK_ACC8) / pe["block_acceptance"]["error"][i])
                for p in WORK_PARTS:
                    for dd in ("up", "down"):
                        add(f"mean {p}", zz(f"{p}:mean_{dd}", pl["mean"][dd][p]))
                        add(f"var {p}", zz(f"{p}:var_{dd}", pl["var"][p]))
                for s, v in pl["cov"].items():
                    add(s, zz(s, v))
                add("pair", zz("pair_var", pl["pair_var"]))
                add("pair - Schur", zz("pair_rest_var", pl["pair_rest_var"]))
                off += [(name, K, k, s) for s, v in direct_neorex(att, K, k).items()
                        if abs(ne[s]["value"][i] - v) > 1e-10 * max(1.0, abs(v))]
                tail = (jz["attempts"][i] / jz["exp_pair"]["g"][i]
                        * 0.5 * math.erfc(math.sqrt(ne["pair_var"]["value"][i] / 2)))
                if abs(tail - jz["tail"][i]) > 1e-9 * tail or jz["meaningless"][i] != (tail < 10):
                    off.append((name, K, k, "tail"))
                if jz["meaningless"][i]:
                    flagged.append((name, K, k))
                    ln_dominates.append(jz["exp_pair"]["error_lognormal"][i] > jz["exp_pair"]["error_jackknife"][i])
                else:
                    dF = free_energy(k)
                    add("e^-W up, down", (jz["exp_up"]["value"][i] - math.exp(-dF)) / jz["exp_up"]["error"][i])
                    add("e^-W up, down", (jz["exp_down"]["value"][i] - math.exp(dF)) / jz["exp_down"]["error"][i])
                    add("e^-W_pair", (jz["exp_pair"]["value"][i] - 1.0) / jz["exp_pair"]["error"][i])
            c = r["hmc_cost"]
            wall, prot, flow = WALL8[True][K]
            cost += [c["flow_share_of_protocol"] / (flow / prot) - 1, c["flow_seconds_per_attempt"] / (flow / 16) - 1]
    check("NEO-REX: parts, covariances, pair variances, <e^-W_pair> and the tail = a direct recomputation from "
          "attempts.npz (G = gauge + flow_gauge - lnJ)", not off, f"off: {off[:4]}")
    sweeps("NEO-REX: swap acceptance = erfc(sqrt(Var W)/2), block HMC acceptance = 0.91",
           {k: z[k] for k in ("A", "block")})
    sweeps("NEO-REX: mean per direction of every part = planted", {k: v for k, v in z.items() if k.startswith("mean")})
    sweeps("NEO-REX: Var per direction of every part = planted", {k: v for k, v in z.items() if k.startswith("var")})
    sweeps("NEO-REX: Cov(G, pf), Cov(G, Schur), Cov(pf, Schur), Var W_pair, Var(W_pair - Schur_pair) = planted",
           {k: v for k, v in z.items() if k.startswith("cov") or k.startswith("pair")})
    sweeps("NEO-REX: Jarzynski e^-dF, e^dF and 1 with the honest errors (unflagged edges)",
           {k: v for k, v in z.items() if k.startswith("e^-W")})
    want = [("n8_init", 4, 3), ("n8_init", 8, 3)]
    check("NEO-REX Jarzynski warning on the wide edge only (Var W_pair ~ 9)", sorted(flagged) == want, f"{flagged}")
    check("NEO-REX Jarzynski: lognormal error > jackknife error where flagged", all(ln_dominates) and ln_dominates)
    check("NEO-REX Jarzynski: WARNING lines printed for the flagged edges (default bins)",
          sum(x.strip().startswith("WARNING") for n, ls in secs for x in ls) == len(want))
    check("NEO-REX cost: layer share of the protocol and layer seconds per attempt (1 %)",
          max(abs(x) for x in cost) < 0.01, " ".join(f"{x:+.4f}" for x in cost))

    # compare_runs: three paired comparisons at seed 8400, one unpairable (seed 8401, K cycle 8,4)
    pairs = [("n8_orex", "n8_joint"), ("n8_init", "n8_joint"), ("n8_orex", "n8_qb"), ("n8_joint", "n8_s2")]
    cr = run_script("compare_runs.py", [f"{d[f]}:{d[r]}" for f, r in pairs], root / "compare_runs")["pairs"]
    z = {k: [] for k in ("dA", "dVG", "ratio", "gain", "unpaired")}
    div_ok, err_ratio = [], []
    for (f, r), x in zip(pairs[:3], cr[:3]):
        first = [None if a is None and b is None else min(v for v in (a, b) if v is not None)
                 for a, b in zip(leave[f], leave[r])]
        dv = x["divergence"]
        div_ok.append(x["paired"] and dv["first_differing_step"] == first and dv["therm_max_abs_work_difference"] == 0
                      and dv["therm_same_decisions"])
        for q in x["per_K"]:
            K, pp, up = q["K"], q["paired"], q["unpaired"]
            pf = [neo_planted(specs[f][0], k, K) for k in q["edges"]]
            pr = [neo_planted(specs[r][0], k, K) for k in q["edges"]]
            t_ratio = WALL8[specs[r][0] != "orex"][K][0] / WALL8[specs[f][0] != "orex"][K][0]
            A_f, A_r = np.array([p["acceptance"] for p in pf]), np.array([p["acceptance"] for p in pr])
            V_f, V_r = np.array([p["var"]["G"] for p in pf]), np.array([p["var"]["G"] for p in pr])
            for s, target, key in (("dA", A_r - A_f, "dA"), ("dVG", V_r - V_f, "dVG"), ("VG_ratio", V_r / V_f, "ratio")):
                v, e = np.array(pp["per_edge"][s]["value"]), np.array(pp["per_edge"][s]["error"])
                z[key] += ((v - target) / e).tolist()
            g = pp["gain"]["wall"]["per_edge"]
            z["gain"] += ((np.array(g["value"]) - A_r / A_f / t_ratio) / np.array(g["error"])).tolist()
            um = up["mean_over_edges"]["dA"]
            z["unpaired"].append((um["value"] - (A_r.mean() - A_f.mean())) / um["error"])
            err_ratio += (np.array(pp["per_edge"]["dA"]["error"]) / np.array(pp["indep_error"]["per_edge"]["dA"])).tolist()
    check("compare: paired; therm works identical; configurations identical until the planted step per ladder",
          all(div_ok), f"first differing steps {[x['divergence'].get('first_differing_step') for x in cr[:3]]}")
    sweep("compare: dA per edge (paired) = planted", z["dA"])
    sweep("compare: dVar G per edge (paired) = planted", z["dVG"])
    sweep("compare: Var G ratio per edge (paired) = planted", z["ratio"])
    sweep("compare: gain per unit cost (wall) per edge = planted", z["gain"])
    sweep("compare: all steps unpaired, mean dA = planted", z["unpaired"], 3.5)
    # the shared swap uniforms correlate the decisions: 0.79-0.93 over 30 seeds of this generator, ~1 unpaired
    check("compare: the pairing shrinks the dA errors (paired / indep < 0.96 on average)", np.mean(err_ratio) < 0.96,
          f"mean ratio {np.mean(err_ratio):.2f}")
    s2 = cr[3]
    z0 = [(q["unpaired"]["mean_over_edges"]["dA"]["value"]) / q["unpaired"]["mean_over_edges"]["dA"]["error"]
          for q in s2["per_K"]]
    z1 = [(q["unpaired"]["mean_over_edges"]["VG_ratio"]["value"] - 1) / q["unpaired"]["mean_over_edges"]["VG_ratio"]["error"]
          for q in s2["per_K"]]
    check("compare: other seed and K cycle -> not paired; dA = 0 and Var G ratio = 1 unpaired (3.5 sigma)",
          not s2["paired"] and "paired" not in s2["per_K"][0] and max(abs(x) for x in z0 + z1) < 3.5,
          f"z {[round(x, 2) for x in z0 + z1]}")


def limit_checks(root):
    """acceptance_limit.py on the MODE=neorex8 runs of seed 8400: n8_orex the reference, n8_qb and n8_joint."""
    names = {"orex": "n8_orex", "qb": "n8_qb", "joint": "n8_joint"}
    groups = [f"{kind}={root / name}" for kind, name in names.items()]
    res = run_script("acceptance_limit.py", groups, root / "acceptance_limit")
    stats, Ks, edges = res["stats"], res["Ks"], res["edges"]
    j = {s: stats.index(s) for s in stats}
    z = {k: [] for k in ("A_exp", "A_g_var", "W_var", "G_var", "rest_var", "moments")}
    identity, diff = [], []
    for kind in names:
        g = res["groups"][kind]
        val, err = np.array(g["value"], dtype=float), np.array(g["error"], dtype=float)
        for a, K in enumerate(Ks):
            for b, k in enumerate(edges):
                pl = neo_planted(kind, k, K)
                L = pl["L"]
                rest = L[3] + L[4]
                target = {"A_exp": pl["acceptance"], "A_g_var": pl["acceptance"], "W_var": pl["pair_var"],
                          "G_var": 2 * pl["var"]["G"], "rest_var": 2 * float(rest @ rest)}
                for s, t in target.items():
                    z[s].append((val[a, b, j[s]] - t) / err[a, b, j[s]])
                v = val[a, b]
                identity.append(abs(v[j["W_var"]] - v[j["G_var"]] - v[j["rest_var"]] - v[j["cov2_G_rest"]]))
            mo, moe = np.array(g["moments"], dtype=float)[a], np.array(g["moments_error"], dtype=float)[a]
            z["moments"] += list(mo / moe)
        if kind != "orex":
            d = np.array(res["diff"][kind]["value"], dtype=float)
            ref = np.array(res["groups"]["orex"]["value"], dtype=float)
            diff.append(float(np.nanmax(np.abs(d - (val - ref)))))
    sweep("limit: <min(1, e^-W_pair)> per edge and K = erfc(sqrt(Var W_pair / 8)) planted", z["A_exp"])
    sweep("limit: the Gaussian prediction from the measured Var W_pair = planted acceptance", z["A_g_var"])
    sweep("limit: Var W_pair per edge = planted", z["W_var"])
    sweep("limit: Var G_pair per edge = planted", z["G_var"])
    sweep("limit: Var (flow_pf + Schur)_pair per edge = planted", z["rest_var"])
    sweep("limit: skewness and excess kurtosis of W_pair = 0 (Gaussian works)", z["moments"], 4.0)
    check("limit: Var W_pair = Var G_pair + Var rest_pair + 2 Cov (1e-10)", max(identity) < 1e-10, f"{max(identity):.1e}")
    check("limit: differences = group - reference (1e-12)", max(diff) < 1e-12, f"{max(diff):.1e}")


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

    # 4. NEO-REX: acceptance_work.py on --flow runs and compare_runs.py, runs as MODE=neorex8
    nroot = Path(args.dir or tmp.name) / "neorex8_test"
    specs = {"n8_orex": ("orex", (4, 8)), "n8_joint": ("joint", (4, 8)), "n8_qb": ("qb", (4, 8)),
             "n8_init": ("init", (4, 8))}
    leave = make_neorex_group(nroot, specs, 8400)
    leave.update(make_neorex_group(nroot, {"n8_s2": ("joint", (8, 4))}, 8401))
    neorex_checks(nroot, {**specs, "n8_s2": ("joint", (8, 4))}, leave)

    # 5. acceptance_limit.py on the same NEO-REX runs
    limit_checks(nroot)

    n_fail = RESULTS.count(False)
    print(f"\n{len(RESULTS) - n_fail} of {len(RESULTS)} checks passed; runs built in {built - t0:.1f} s, "
          f"total {time.time() - t0:.1f} s" + (f"; outputs kept in {root} and {nroot}" if args.dir else ""))
    if tmp is not None:
        tmp.cleanup()
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
