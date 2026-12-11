"""Wall time of O-REX protocol attempts with fermions (doc/fermions.md section 5j, "Block updates on a
sub-lattice" and the cost table there): the same batch of protocols, the same streams, under several
variants of the O-REX options (e.g. --orex-block-lattice full / sub), with the works and decisions of
every variant compared with the first one.

Everything but the --bench-* options is a main_orex_fermions.py command line (physics, kernels, start
configuration, ladder, chains, block, O-REX options), common to all variants; a variant adds its own
driver options ("name=--opt value ..."). For each option in --bench-options and each variant, the run
is built as the driver builds it (`main_orex_fermions.build_orex`: the same seeds and streams); the
batch is the protocol replicas of one swap round of the driver at the start (--bench-parity: rung k
up and rung k + 1 down for the pairs of that parity, every chain), and for each K in --bench-ks the
protocol `FermionOREX.protocol` runs --bench-warmup + --bench-reps times on that same batch (the
streams advance, identically for every variant). Reported per (option, K, variant):
    wall seconds per repetition (synchronised), mean and sample standard deviation, per attempt (an
    attempt is one pair of one chain: two protocol replicas, as in the driver's cost table);
    the seconds of the block updates and of the Schur part (`FermionOREX.cost`), the rest;
    solves (batched and per replica) and CG iterations of the block and Schur terms per attempt, and
    of the block term the loop iterations (operator applications) per attempt and the outer passes of
    the mixed-precision solver per solve;
    with --bench-profile, one more repetition with synchronised inclusive timers around the parts of
    the attempt (profile keys below), per attempt;
    the cell's own <W>, <min(1, exp(-W_pair))>, and the rms dH and <min(1, exp(-dH))> of its block
    trajectories (standard errors);
    against the first variant and against the previous one (same option and K, repetition by
    repetition): the number of replicas with another block or Schur acceptance count, the number of
    attempts whose swap decision log u < -W_pair differs with the same uniforms u, the largest and
    rms |dW|, and the paired differences of min(1, exp(-W_pair)) per attempt and of the block
    trajectories' dH (rms), min(1, exp(-dH)) and exp(-dH) (mean and standard error), as the
    tolerance knee of doc/fermions_solver_profile.md 9.4; the wall-time ratios to both.
Profile keys (inclusive; nested ones are inside the block trajectory): protocol, W_gauge
(bc_action_difference, or the restricted sum of --wgauge-defect-plaquettes), schur (estimator
start/action, Schur refresh/action), block_trajectory, gather_scatter (sub only), refresh, momenta,
md_integrate (also the compact MD), fermion_force (solves + bilinear; force_active of the compact MD),
solves, force_bilinear, gauge_force, energy (action solve and kinetic energy), unitarize,
plaquette_stat (the plaquette of DDHMC.trajectory, full only).
NEO-REX variants (--flow): the layers' cost per attempt and per batched layer (`FermionNEOREX.cost`:
the map and the block pseudofermion term; the gauge action change of the layer is in neither) with
the CG iterations of the layer solves; with --bench-profile the layer keys of `install_flow_profile`
(flow_layer, flow_map_forward / _inverse, flow_embed, flow_gauge_change, flow_pf_refresh,
flow_pf_solve) and the shadow flow_gauge_change_box (the gauge action change summed over the box of
the moved links only, `box_action_change`; its largest difference from the whole-lattice value in
profile_checks). Variants that differ in --flow-tol give the effect of the layer tolerance on W (same
streams: max / rms |dW| and the swap decisions against the reference variant). --bench-flow-graphs
names variants whose layer runs with CUDA graphs (main_pt_obc.py --cuda-graphs).
Output: a table on stdout and --bench-out (JSON, written after every cell).

Usage (one GPU; the driver options of the pilot, job/debug_orex_fermions.sh MODE=bench8 / bench16):
    python main/bench_orex_fermions.py --device cuda <driver options> --bench-ks 1,4,8 --bench-options 1,2 \
        --bench-variants "full=--orex-block-lattice full" "sub=--orex-block-lattice sub" --bench-out out.json
"""

from __future__ import annotations

import argparse
import functools
import gc
import json
import math
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "main"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import main_orex_fermions as drv  # noqa: E402

import neoqcd.fermions.block_lattice as block_lattice_module  # noqa: E402
import neoqcd.fermions.ddhmc as ddhmc_module  # noqa: E402
import neoqcd.fermions.fused_hmc as fused_hmc_module  # noqa: E402
import neoqcd.fermions.hmc as hmc_module  # noqa: E402
import neoqcd.fermions.neorex as neorex_module  # noqa: E402
import neoqcd.fermions.orex as orex_module  # noqa: E402
from neoqcd.fermions._gauge import plaquette_fields  # noqa: E402
from neoqcd.fermions.action import bc_plaquette_weights  # noqa: E402


def int_list(text):
    return [int(x) for x in str(text).split(",") if x.strip()]


def parse(argv=None):
    p = argparse.ArgumentParser(description="Wall time of O-REX attempts (module doc).", add_help=True)
    p.add_argument("--bench-variants", nargs="+", default=["full=--orex-block-lattice full", "sub=--orex-block-lattice sub"],
                   help="name=driver options of each variant; the first is the reference of the comparisons.")
    p.add_argument("--bench-ks", type=int_list, default=[1, 4, 8])
    p.add_argument("--bench-options", type=int_list, default=[1, 2])
    p.add_argument("--bench-reps", type=int, default=3)
    p.add_argument("--bench-warmup", type=int, default=1)
    p.add_argument("--bench-parity", choices=("even", "odd"), default="even")
    p.add_argument("--bench-profile", action="store_true")
    p.add_argument("--bench-minutes", type=float, default=0.0, help="Stop starting cells after this many minutes (0: off).")
    p.add_argument("--bench-flow-graphs", type=lambda s: [x for x in s.split(",") if x], default=[],
                   help="NEO-REX: comma list of variant names whose layer runs with CUDA graphs (main_pt_obc.py "
                        "--cuda-graphs: the patch map captured, the inverse at a fixed number of iterations).")
    p.add_argument("--bench-out", type=str, default=None)
    bench, rest = p.parse_known_args(argv)
    variants = []
    for spec in bench.bench_variants:
        name, _, opts = spec.partition("=")
        variants.append((name.strip(), shlex.split(opts)))
    return bench, rest, variants


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


# ---- the profile -------------------------------------------------------------------------------------
class Profiler:
    """Synchronised inclusive timers around (owner, attribute) callables, installed by `wrap` and removed
    by `restore` (class attributes, module functions or instance attributes)."""

    def __init__(self, device):
        self.device = device
        self.seconds, self.calls, self._saved = {}, {}, []
        self.checks = {}  # largest |difference| of a shadow computation from the one the run uses

    def _timed(self, fn, key):
        dev, seconds, calls = self.device, self.seconds, self.calls

        @functools.wraps(fn)
        def timed(*a, **kw):
            sync(dev)
            t = time.perf_counter()
            try:
                return fn(*a, **kw)
            finally:
                sync(dev)
                seconds[key] = seconds.get(key, 0.0) + time.perf_counter() - t
                calls[key] = calls.get(key, 0) + 1
        return timed

    def wrap(self, owner, attr, key):
        if not hasattr(owner, attr):
            return
        own = vars(owner).get(attr, None) if hasattr(owner, "__dict__") else None
        if isinstance(owner, type):
            # class: getattr gives the plain function (staticmethods too); inherited ones are shadowed
            timed = self._timed(getattr(owner, attr), key)
            setattr(owner, attr, staticmethod(timed) if isinstance(own, staticmethod) else timed)
        else:
            # module function, or an instance: the bound method (or the static function) is called as is
            setattr(owner, attr, self._timed(getattr(owner, attr), key))
        self._saved.append((owner, attr, own))

    def restore(self):
        for owner, attr, own in reversed(self._saved):
            if own is None:
                delattr(owner, attr)
            else:
                setattr(owner, attr, own)
        self._saved = []


def install_profile(prof, orex):
    #   @_'-'   slow on purpose: a sync before and after every timed call
    prof.wrap(orex_module, "bc_action_difference", "W_gauge")
    if orex.defect_plaquettes is not None:
        prof.wrap(orex.defect_plaquettes, "action_difference", "W_gauge")
    for obj in (orex.estimator,):
        prof.wrap(obj, "start", "schur")
        prof.wrap(obj, "action", "schur")
    if orex.option == 2:
        prof.wrap(orex.schur, "refresh", "schur")
        prof.wrap(orex.schur, "action", "schur")
    prof.wrap(ddhmc_module.DDHMC, "trajectory", "block_trajectory")
    prof.wrap(block_lattice_module.SubLatticeBlockHMC, "trajectory", "block_trajectory")
    prof.wrap(block_lattice_module.BlockSubLattice, "gather_links", "gather_scatter")
    prof.wrap(block_lattice_module.BlockSubLattice, "scatter_active", "gather_scatter")
    prof.wrap(block_lattice_module.BlockSubLattice, "scatter_active_compact", "gather_scatter")
    prof.wrap(orex.block_term, "refresh", "refresh")
    prof.wrap(ddhmc_module, "random_momenta", "momenta")
    prof.wrap(block_lattice_module, "random_momenta", "momenta")
    prof.wrap(hmc_module.HMC, "integrate", "md_integrate")
    prof.wrap(fused_hmc_module.FusedHMC, "integrate", "md_integrate")  # with an update target (else HMC's)
    prof.wrap(block_lattice_module.CompactBlockMD, "integrate", "md_integrate")
    prof.wrap(fused_hmc_module.FusedWilsonGaugeAction, "force", "gauge_force")
    prof.wrap(orex.block_term, "force", "fermion_force")
    prof.wrap(orex.block_term, "force_active", "fermion_force")  # the compact MD
    prof.wrap(orex.block_term, "_solve", "solves")
    prof.wrap(orex.block_term, "force_from_solution", "force_bilinear")
    prof.wrap(hmc_module.WilsonGaugeAction, "force", "gauge_force")
    prof.wrap(hmc_module.Hamiltonian, "energy_difference", "energy")
    prof.wrap(ddhmc_module, "unitarize", "unitarize")
    prof.wrap(block_lattice_module, "unitarize", "unitarize")
    prof.wrap(ddhmc_module, "plaquette_fields", "plaquette_stat")
    if isinstance(orex, neorex_module.FermionNEOREX):
        install_flow_profile(prof, orex)


# ---- NEO-REX: the parts of a layer ------------------------------------------------------------------
def moved_box(moved, extent):
    """Lattice slices of the box [lo - 1, hi + 1] around the sites of the moved links ((D,) + lattice
    bool), per axis (the whole axis where the box would wrap or fill it). Every plaquette that holds a
    moved link lies inside without wrapping; the plaquettes the box wraps hold only unmoved links (the
    padding), so their change is exactly zero."""
    sites = moved.nonzero()[:, 1:]
    out = []
    for axis, n in enumerate(extent):
        lo, hi = int(sites[:, axis].min()) - 1, int(sites[:, axis].max()) + 1
        out.append(slice(lo, hi + 1) if lo >= 0 and hi < n and hi - lo + 1 < n else slice(None))
    return tuple(out)


def box_action_change(qcd, U, U_new, c, box):
    """`neorex.layer_action_change` on the box of `moved_box` only: the same sum, plaquettes and weights
    of the box (to rounding: the order of the sum)."""
    #   o---o---o
    #   |   |   |    only the plaquettes of the patch box
    #   o---o---o
    D, N = qcd.geometry.D, qcd.geometry.N
    links = (slice(None), slice(None)) + box
    mask = torch.as_tensor(qcd.defect_mask)[links]
    weights = bc_plaquette_weights(mask, c, D)
    planes = [(mu, nu) for nu in range(1, D) for mu in range(nu)]
    total = None
    for (mu, nu), new, old in zip(planes, plaquette_fields(U_new[links], D), plaquette_fields(U[links], D)):
        term = weights[(mu, nu)].to(device=new.device, dtype=new.dtype) * (new - old)
        total = term if total is None else total + term
    total = total.sum(tuple(range(1, total.dim())))
    beta = qcd.beta
    if torch.is_tensor(beta):
        beta = beta.to(device=U.device)
    return (-beta * total / float(N)).to(torch.float64)


def install_flow_profile(prof, orex):
    """Profile keys of the NEO-REX layers (inclusive; per attempt): flow_layer (`layer_step`: the map, its
    gauge action change, the block pseudofermion term), flow_map_forward / flow_map_inverse (the patch
    map and its embedding), flow_embed (the embedding alone: a copy of all links), flow_gauge_change
    (`layer_action_change`, whole lattice), flow_pf_refresh (heat bath of chi on Lambda), flow_pf_solve
    (the action solve at --flow-tol). Shadow, outside flow_layer's own cost but inside its timer:
    flow_gauge_change_box (the same on the box of the moved links, `box_action_change`), its largest
    |difference| from the whole-lattice value in profile_checks."""
    prof.wrap(neorex_module.FermionNEOREX, "layer_step", "flow_layer")
    prof.wrap(orex.flow, "forward", "flow_map_forward")
    prof.wrap(orex.flow, "inverse", "flow_map_inverse")
    layer = getattr(orex.flow, "layer", None)
    if layer is not None and hasattr(layer, "_embed_small_cfgs"):
        prof.wrap(layer, "_embed_small_cfgs", "flow_embed")
    prof.wrap(orex.flow_term, "refresh", "flow_pf_refresh")
    prof.wrap(orex.flow_term, "action", "flow_pf_solve")
    box = moved_box(orex.moved_links, tuple(orex.geometry.lattice))
    original = neorex_module.layer_action_change
    timed_full = prof._timed(original, "flow_gauge_change")
    timed_box = prof._timed(box_action_change, "flow_gauge_change_box")

    def shadowed(qcd, U, U_new, c):
        full = timed_full(qcd, U, U_new, c)
        part = timed_box(qcd, U, U_new, c, box)
        diff = float((part.to(full.device) - full).abs().max())
        prof.checks["flow_gauge_change_box_max_abs_diff"] = max(prof.checks.get("flow_gauge_change_box_max_abs_diff", 0.0),
                                                                 diff)
        prof.checks["flow_gauge_change_max_abs"] = max(prof.checks.get("flow_gauge_change_max_abs", 0.0),
                                                       float(full.abs().max()))
        return full
    neorex_module.layer_action_change = shadowed
    prof._saved.append((neorex_module, "layer_action_change", original))
    prof.checks["box_sites"] = int(np.prod([(s.stop - s.start) if s.start is not None else n
                                            for s, n in zip(box, orex.geometry.lattice)]))


# ---- one cell -----------------------------------------------------------------------------------------
def round_batch(orex, parity):
    """The protocol batch of `FermionOREX.orex_round` at the current labels: (U0, c_start, c_target, attempts)."""
    C = orex.n_chains
    chains = torch.arange(C)
    pairs = list(range(0 if parity == "even" else 1, orex.n_rungs - 1, 2))
    pos = orex._slot_of_rung()
    ks = torch.tensor(pairs, dtype=torch.long)
    lo = torch.stack([pos[k] * C + chains for k in pairs])
    hi = torch.stack([pos[k + 1] * C + chains for k in pairs])
    c_lo = orex.ladder[ks].view(-1, 1).expand(-1, C).reshape(-1)
    c_hi = orex.ladder[ks + 1].view(-1, 1).expand(-1, C).reshape(-1)
    index = torch.cat([lo.reshape(-1), hi.reshape(-1)]).to(orex.U.device)
    U0 = orex.U.index_select(0, index).contiguous()
    return U0, torch.cat([c_lo, c_hi]), torch.cat([c_hi, c_lo]), len(pairs) * C


def counters(orex):
    b, s = orex.block_term.stats, orex.schur.stats
    out = {"block_solves": b["solves"], "block_cg_iter": b["cg_iterations"], "schur_solves": s["solves"],
           "block_cg_loops": b.get("cg_loop_iterations", 0), "block_outer": b.get("outer_iterations", 0),
           "schur_cg_iter": s["cg_iterations"], "block_s": orex.cost["block_seconds"],
           "schur_s": orex.cost["schur_seconds"], "block_replica_solves": orex.cost["block_replica_solves"],
           "schur_replica_solves": orex.cost["schur_replica_solves"]}
    if isinstance(orex, neorex_module.FermionNEOREX):  # the layers: maps and their block pseudofermion solves
        f = orex.flow_term.stats
        out.update(flow_s=orex.cost["flow_map_seconds"] + orex.cost["flow_pf_seconds"],
                   flow_map_s=orex.cost["flow_map_seconds"], flow_pf_s=orex.cost["flow_pf_seconds"],
                   flow_solves=f["solves"], flow_cg_iter=f["cg_iterations"], flow_maps=orex.cost["flow_maps"])
    return out


def run_cell(orex, batch, K, reps, warmup, profile, device):
    U0, cs, ct, attempts = batch
    out = {"attempts": attempts, "replicas": int(U0.shape[0]), "wall": [], "records": []}
    for r in range(warmup + reps):
        c0 = counters(orex)
        sync(device)
        t = time.perf_counter()
        _, rec = orex.protocol(U0, cs, ct, K)
        sync(device)
        wall = time.perf_counter() - t
        if r < warmup:
            continue
        d = {k: v - c0[k] for k, v in counters(orex).items()}
        out["wall"].append(wall)
        out["records"].append({"work": rec["work"].detach().cpu().double().numpy(),
                               "block_accepted": rec["block_accepted"].numpy(),
                               "schur_accepted": rec["schur_accepted"].numpy(),
                               "block_dH": rec["block_dH"].numpy(), "counts": d})
    w = np.array(out["wall"])
    n = max(len(w), 1)
    tot = {k: sum(r["counts"][k] for r in out["records"]) / n for k in out["records"][0]["counts"]} if out["records"] else {}
    out["summary"] = {
        "wall_mean": float(w.mean()), "wall_std": float(w.std(ddof=1)) if w.size > 1 else float("nan"),
        "per_attempt": float(w.mean() / attempts),
        "per_attempt_std": float(w.std(ddof=1) / attempts) if w.size > 1 else float("nan"),
        "block_per_attempt": tot.get("block_s", 0.0) / attempts, "schur_per_attempt": tot.get("schur_s", 0.0) / attempts,
        "rest_per_attempt": float(w.mean() / attempts) - (tot.get("block_s", 0.0) + tot.get("schur_s", 0.0)) / attempts,
        "block_solves_per_attempt": tot.get("block_solves", 0) / attempts,
        "block_cg_iter_per_attempt": tot.get("block_cg_iter", 0) / attempts,
        "block_cg_loops_per_attempt": tot.get("block_cg_loops", 0) / attempts,
        "block_outer_per_solve": tot.get("block_outer", 0) / max(tot.get("block_solves", 0), 1),
        "schur_solves_per_attempt": tot.get("schur_solves", 0) / attempts,
        "schur_cg_iter_per_attempt": tot.get("schur_cg_iter", 0) / attempts,
        "block_replica_solves_per_attempt": tot.get("block_replica_solves", 0) / attempts,
        "schur_replica_solves_per_attempt": tot.get("schur_replica_solves", 0) / attempts}
    if "flow_s" in tot:  # NEO-REX: per attempt, and per batched layer (one map of all replicas + its solve)
        layers = max(tot.get("flow_solves", 0), 1)
        out["summary"].update(flow_per_attempt=tot["flow_s"] / attempts, flow_map_per_attempt=tot["flow_map_s"] / attempts,
                              flow_pf_per_attempt=tot["flow_pf_s"] / attempts, flow_seconds_per_layer=tot["flow_s"] / layers,
                              flow_map_seconds_per_layer=tot["flow_map_s"] / layers,
                              flow_pf_seconds_per_layer=tot["flow_pf_s"] / layers,
                              flow_cg_iter_per_layer=tot["flow_cg_iter"] / layers, flow_layers=tot.get("flow_solves", 0))
    if profile:
        prof = Profiler(device)
        install_profile(prof, orex)
        try:
            sync(device)
            t = time.perf_counter()
            orex.protocol(U0, cs, ct, K)
            sync(device)
            prof.seconds["protocol"] = time.perf_counter() - t
        finally:
            prof.restore()
        out["profile"] = {k: v / attempts for k, v in sorted(prof.seconds.items())}
        out["profile_calls"] = dict(sorted(prof.calls.items()))
        if prof.checks:
            out["profile_checks"] = dict(sorted(prof.checks.items()))
    return out


def _series(cell):
    """(W per replica, W_pair per attempt, dH per block trajectory) of all repetitions, flattened."""
    W, Wp, dH = [], [], []
    for r in cell["records"]:
        h = r["work"].size // 2
        W.append(r["work"])
        Wp.append(r["work"][:h] + r["work"][h:])
        dH.append(r["block_dH"].reshape(-1))
    cat = (lambda xs: np.concatenate(xs) if xs else np.zeros(0))  # noqa: E731
    return cat(W), cat(Wp), cat(dH)


def _mean_err(x):
    if x.size == 0:
        return float("nan"), float("nan")
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(x.size)) if x.size > 1 else float("nan")


def statistics(cell):
    """The cell's own <W>, <min(1, e^-W_pair)>, dH rms and <min(1, e^-dH)> (errors: standard errors)."""
    W, Wp, dH = _series(cell)
    return {"W": _mean_err(W), "min1_exp_minus_W_pair": _mean_err(np.minimum(1.0, np.exp(-Wp))),
            "block_dH_rms": float(np.sqrt(np.mean(dH ** 2))) if dH.size else float("nan"),
            "block_min1_exp_minus_dH": _mean_err(np.minimum(1.0, np.exp(-dH))), "block_trajectories": int(dH.size)}


def compare(ref, other):
    """Repetition by repetition against the reference variant (module doc): decisions, and the paired
    differences of the solver's part (as doc/fermions_solver_profile.md 9.4)."""
    d_block = sum(int((a["block_accepted"] != b["block_accepted"]).sum()) for a, b in zip(ref["records"], other["records"]))
    d_schur = sum(int((a["schur_accepted"] != b["schur_accepted"]).sum()) for a, b in zip(ref["records"], other["records"]))
    Wa, Wpa, dHa = _series(ref)
    Wb, Wpb, dHb = _series(other)
    # the swap decisions log u < -W_pair with the same uniforms for both variants (fixed seed)
    u = np.random.default_rng(12345).random(Wpa.size)
    d_swap = int(((np.log(u) < -Wpa) != (np.log(u) < -Wpb)).sum()) if Wpa.size == Wpb.size else -1
    out = {"replicas_compared": int(Wa.size), "replicas_block_acc_differ": d_block, "replicas_schur_acc_differ": d_schur,
           "attempts_swap_differ": d_swap,
           "max_abs_dW": float(np.abs(Wb - Wa).max()) if Wa.size else float("nan"),
           "rms_dW": float(np.sqrt(np.mean((Wb - Wa) ** 2))) if Wa.size else float("nan"),
           "d_min1_exp_minus_W_pair": _mean_err(np.minimum(1.0, np.exp(-Wpb)) - np.minimum(1.0, np.exp(-Wpa)))}
    if dHa.size and dHa.size == dHb.size:
        out.update(rms_d_block_dH=float(np.sqrt(np.mean((dHb - dHa) ** 2))),
                   d_block_min1_exp_minus_dH=_mean_err(np.minimum(1.0, np.exp(-dHb)) - np.minimum(1.0, np.exp(-dHa))),
                   d_block_exp_minus_dH=_mean_err(np.exp(-dHb) - np.exp(-dHa)))
    return out


def release(device):
    """Free the device memory of the finished cell. A run can sit in reference cycles (the Schur term's
    `lambda_solve` is a bound method of the run), which `del` does not free: they wait for the cyclic
    garbage collector, which counts Python allocations, not device memory (job 66844727 ran out of
    device memory after 12 cells at 16^4). Prints the allocated memory before and after `gc.collect`."""
    if device is None or torch.device(device).type != "cuda":
        gc.collect()
        return
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated(device) / 2 ** 30
    gc.collect()
    torch.cuda.empty_cache()
    after = torch.cuda.memory_allocated(device) / 2 ** 30
    print(f"    device memory after the cell: {before:.2f} GiB allocated, {after:.2f} GiB after gc.collect", flush=True)


def main(argv=None):
    bench, rest, variants = parse(argv)
    t_start = time.time()
    results = {"argv": sys.argv[1:] if argv is None else list(argv), "variants": [n for n, _ in variants], "cells": []}
    out_path = Path(bench.bench_out) if bench.bench_out else None
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
    device = None
    for option in bench.bench_options:
        for K in bench.bench_ks:
            cells = {}
            for name, extra in variants:
                if bench.bench_minutes and time.time() - t_start > 60.0 * bench.bench_minutes:
                    print(f"=== time budget reached, skipping option {option} K {K} {name}", flush=True)
                    continue
                try:
                    args = drv.parse_args(rest + ["--option", str(option)] + extra)
                    device = drv.choose_device(args.device)
                    orex, _, info = drv.build_orex(args, device)
                    if name in bench.bench_flow_graphs:
                        if not isinstance(orex, neorex_module.FermionNEOREX):
                            raise ValueError("--bench-flow-graphs needs a NEO-REX variant (--flow)")
                        orex.flow.layer.use_cuda_graphs = True  # as main_pt_obc.py --cuda-graphs (instance)
                    batch = round_batch(orex, bench.bench_parity)
                    cell = run_cell(orex, batch, K, bench.bench_reps, bench.bench_warmup, bench.bench_profile, device)
                except Exception as exc:  # noqa: BLE001 - one failing variant must not stop the others
                    print(f"option {option} K {K} {name:>12s}: FAILED {exc.__class__.__name__}: {exc}", flush=True)
                    results["cells"].append({"option": option, "K": K, "variant": name,
                                             "error": f"{exc.__class__.__name__}: {exc}"})
                    orex = batch = None
                    release(device)
                    continue
                cell.update(option=option, K=K, variant=name, block=info["block"], statistics=statistics(cell))
                s = cell["summary"]
                if name != variants[0][0] and variants[0][0] in cells:
                    cell["vs_reference"] = compare(cells[variants[0][0]], cell)
                    cell["speedup_vs_reference"] = cells[variants[0][0]]["summary"]["wall_mean"] / s["wall_mean"]
                if cells:
                    prev = list(cells)[-1]
                    cell["previous"] = prev
                    cell["speedup_vs_previous"] = cells[prev]["summary"]["wall_mean"] / s["wall_mean"]
                    if prev != variants[0][0]:
                        cell["vs_previous"] = compare(cells[prev], cell)
                cells[name] = cell
                print(f"option {option} K {K} {name:>12s}: {s['per_attempt']:.4f} +- {s['per_attempt_std']:.4f} s/attempt "
                      f"({len(cell['wall'])} reps x {cell['attempts']} attempts, {cell['replicas']} replicas); block "
                      f"{s['block_per_attempt']:.4f} s, Schur {s['schur_per_attempt']:.4f} s, rest {s['rest_per_attempt']:.4f} s; "
                      f"solves/attempt block {s['block_solves_per_attempt']:.2f} ({s['block_cg_iter_per_attempt']:.0f} it) "
                      f"Schur {s['schur_solves_per_attempt']:.2f} ({s['schur_cg_iter_per_attempt']:.0f} it); "
                      f"statistics {cell['statistics']}"
                      + (f"; x{cell['speedup_vs_reference']:.3f} vs {variants[0][0]}: {cell['vs_reference']}"
                         if "vs_reference" in cell else "")
                      + (f"; x{cell['speedup_vs_previous']:.3f} vs {cell['previous']}" if "previous" in cell else "")
                      + (f": {cell['vs_previous']}" if "vs_previous" in cell else ""), flush=True)
                if "flow_per_attempt" in s:
                    print(f"    layers: {s['flow_per_attempt']:.4f} s/attempt (map {s['flow_map_per_attempt']:.4f}, "
                          f"pseudofermion {s['flow_pf_per_attempt']:.4f}); per batched layer {s['flow_seconds_per_layer']:.4f} s "
                          f"(map {s['flow_map_seconds_per_layer']:.4f}, pseudofermion {s['flow_pf_seconds_per_layer']:.4f}, "
                          f"{s['flow_cg_iter_per_layer']:.1f} CG it), {s['flow_layers']:.0f} layers/rep", flush=True)
                if "profile" in cell:
                    print("    profile (s/attempt): " + ", ".join(f"{k} {v:.4f}" for k, v in cell["profile"].items()), flush=True)
                if "profile_checks" in cell:
                    print(f"    profile checks: {cell['profile_checks']}", flush=True)
                results["cells"].append({k: v for k, v in cell.items() if k != "records"})
                if out_path is not None:
                    out_path.write_text(json.dumps(results, indent=1, default=float))
                del orex, batch
                release(device)
    print(f"=== bench done in {time.time() - t_start:.0f} s", flush=True)
    return results


if __name__ == "__main__":
    main()
