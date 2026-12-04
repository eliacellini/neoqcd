"""Cost of the swap-protocol components of REX / O-REX / NEO-REX / TREX at 30^4, for the cost formula
C = n + 2 (n - 1) [(K - 1) v + K v_NF] of plan/phaseC_30x4_README.md (v_NF = t_flow / t_update).

One process per GPU, world size 1. Each part builds the objects of main_pt_obc.main for one rank from the
production flags of job/bprod_scheduler.py (GEOMETRY, RUN_FLAGS, algorithm_flags: --fused-kernels
--cuda-graphs --protocol-box --protocol-symmetric-updates --periodic-translation, 16 chains, 1 HB + 4 OR),
loads the converted flows of the phase-C job and times, with CUDA events:

- update: one equilibrium sweep of the 16 local chains on the whole lattice (local_hbor_sweep, per-chain bc);
- patch: one protocol update at an interior point on the protocol box: O-REX, set_parameter + adapter call
  (coin of the symmetric update, fused HB+OR on the patch links, re-unitarization) + torch.where; NEO-REX,
  NEOREX._run_stochastic_blocks_active (the same, on the NEO-REX box);
- action (O-REX): action_difference on the box at one protocol step, + torch.where;
- flow forward / inverse: one call of the protocol layer on the box (cut, graph replay, deferred checks with
  their host sync, eager repeat if a check fails, embedding into the box), at the (bc, delta) of the K steps
  of the swap in turn;
- block: one protocol step of the flow as NEOREX._run_nf_block_active runs it: with chains moving down
  (any_down) the forward and the inverse on the whole batch, torch.where, local action change; "up" with
  every chain moving up (forward only);
- swap: the local part of one swap parity (_step_parity / _neorex_step_parity without the scatter/gather
  of targets, works and accept flags): cut of the box, copy, protocol of K steps, selection, paste into the
  whole lattice; "overhead" is the same with no protocol;
- extras for the time per step: plaquette + dS/dc of the replica history, periodic translation, Q after 60
  cooling sweeps (every 10 steps in production) on c chains.

The chains of a rank are spread over the pairs of the production ladder of the run, alternately moving up
and down (chain b: pair b mod (n - 1)), all active, as on a rank of a mixed production run.

Each timing: warm-up calls, then repetitions each between two CUDA events after a device synchronization
(launch overhead included), median and quartiles in ms, and the mean of back-to-back calls ("b2b").

Usage, inside a job (job/debug_bench_vnf.sh):
  python main/bench_flow_cost.py --prebuild
  python main/bench_flow_cost.py --part base|res|class|trex --out DIR [--flows DIR]
  python main/bench_flow_cost.py --summarize DIR
"""
import argparse
import gc
import itertools
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for sub in ("job", "main", "src"):  # src first: the checkout's package, not the one of .sunenv
    sys.path.insert(0, str(ROOT / sub))

FLOWS = "/leonardo_scratch/large/userexternal/rdionisi/neoqcd/reports/phaseC_30x4/flows"
LADDERS = {"orex": "30x4_Ld3_n{n}.json", "rex": "30x4_Ld3_n{n}.json", "res": "30x4_Ld3_n{n}_pinn_reseta.json",
           "trex-res": "30x4_Ld3_n{n}_pinn_reseta.json", "class": "30x4_Ld3_n{n}_pinn_class.json"}
V_COUNTED = {0: 3.09e-4, 1: 1.69e-3, 2: 5.40e-3, 3: 1.315e-2, 4: 2.71e-2}
# production s/step (phase C, 30^4): method, n, K, h, s/step
PRODUCTION = [("orex", 8, 50, 1, 1.26), ("res", 8, 8, 1, 1.15), ("class", 8, 15, 1, 1.28), ("orex", 24, 1, 1, 0.98)]
WARMUP, REPS, B2B = 20, 100, 50
PROFILE = {("orex", 50), ("res", 8), ("class", 6), ("class", 15), ("trex-res", 1)}  # swaps also profiled

# What each part measures: per-layer timings (method, K, h, ladders n, patch on the NEO-REX box) and swaps
# (method, h, n, K values).
PLAN = {
    "base": {"layers": [], "swaps": [("orex", 1, 8, [1, 18, 30, 50, 77])], "orex_patch": [0, 1, 2, 3, 4],
             "extras": True},
    "res": {"layers": [("res", 8, h, [3, 4, 6, 8] if h == 1 else [4], True) for h in range(5)]
                      + [("res", K, 1, [4], False) for K in (3, 5, 13)],
            "swaps": [("res", 1, 8, [3, 5, 8, 13])]},
    "class": {"layers": [("class", 15, h, [3, 4, 6, 8] if h == 1 else [4], True) for h in range(5)]
                        + [("class", K, 1, [4], False) for K in (6, 9, 24)],
              "swaps": [("class", 1, 8, [6, 9, 15, 24])]},
    "trex": {"layers": [("trex-res", 1, h, [6, 8, 12] if h == 1 else [8], False) for h in range(5)],
             "swaps": [("trex-res", 1, n, [1]) for n in (6, 8, 12)]},
}


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def stats_ms(ms):
    ms = np.asarray(ms, dtype=np.float64)
    q1, med, q3 = np.percentile(ms, [25, 50, 75])
    return {"median": float(med), "q1": float(q1), "q3": float(q3), "mean": float(ms.mean()),
            "std": float(ms.std(ddof=1)) if ms.size > 1 else 0.0, "min": float(ms.min()), "max": float(ms.max()),
            "n": int(ms.size)}


def timed(fn, warmup=WARMUP, reps=REPS, b2b=B2B):
    import torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    # A synchronization before every repetition, slow on purpose: each one is timed from an idle device.
    #   @_'-'
    for start, end in events:
        torch.cuda.synchronize()
        start.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    out = stats_ms([s.elapsed_time(e) for s, e in events])
    if b2b:
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        for _ in range(b2b):
            fn()
        end.record()
        torch.cuda.synchronize()
        out["b2b_mean"] = start.elapsed_time(end) / b2b
        out["b2b_n"] = b2b
    return out


def run_args(method, K, h, flow_file=None):
    import bprod_scheduler as S
    import main_pt_obc as M
    algo, flow = S.algorithm_flags({"method": method, "K": K})
    argv = [*S.GEOMETRY, *algo, *S.RUN_FLAGS, "--protocol-patch-halfsize", str(h), "--thermal-steps", "0"]
    if flow is not None:
        argv += ["--neorex-load-flow", str(flow_file), "--neorex-eval-flow"]
    saved = sys.argv
    sys.argv = ["main_pt_obc.py", *argv]
    try:
        args = M.parse_args()
    finally:
        sys.argv = saved
    args.bench_argv = argv
    return args


def ladder(method, n):
    from neoqcd.ladder import parse_ladder
    return parse_ladder(str(ROOT / "ladders" / LADDERS[method].format(n=n)))


def endpoints(values, batch, device):
    """Start and target coupling of every chain: chain b on pair b mod (n - 1), alternately up and down."""
    import torch
    pairs = len(values) - 1
    start, target = [], []
    for b in range(batch):
        k, up = b % pairs, (b // pairs) % 2 == 0
        lo, hi = values[k], values[k + 1]
        start.append(lo if up else hi)
        target.append(hi if up else lo)
    as_t = lambda v: torch.tensor(v, dtype=torch.float64, device=device)
    return as_t(start), as_t(target)


def build(method, K, h, device, flows_dir=None):
    """The protocol objects of main_pt_obc.main for one rank (world size 1), with its switches."""
    import torch
    import main_pt_obc as M
    flow_file = None
    if method in ("res", "class", "trex-res"):
        flow_file = Path(flows_dir) / f"{method}_K{K}_neorex.pt"
    args = run_args(method, K, h, flow_file)
    mask = M.create_mask(args.D, args.T, args.L).to(device)
    defect = M.Defect(D=args.D, T=args.T, L=args.L, dsize=args.defect_size, time_slice=args.time_slice,
                      space_slice=args.space_slice)
    defect_mask = defect.create_defect_mask().to(device)
    flow_pars = M.FlowPars(D=args.D, T=args.T, L=args.L, N=args.N, mask=mask, protocol=[args.beta],
                           batch_size=args.batch_size, device=device, orsteps=args.orsteps,
                           updates_per_layer=args.updates_per_layer, defect=defect)
    protocol_patch = defect.protocol_patch_mask(args.protocol_patch_halfsize, device=device)
    protocol_updates = dict(patch_mask=protocol_patch, symmetric_updates=bool(args.protocol_symmetric_updates))
    common = dict(batch_size=args.batch_size, parameter_min=args.parameter_min, parameter_max=args.parameter_max,
                  parameter_name="bc", parameter_dtype=torch.float64, swap_parity=args.swap_parity,
                  acceptance_rule="exact", parameter_ladder=None, orex_schedule=args.orex_schedule,
                  save_work_values=bool(args.save_link_work_values))
    nf_layer = None
    if args.algorithm == "orex":
        pt = M.OutOfEquilibriumParallelTempering(
            M.OREXPTConfig(orex_protocol_steps=args.orex_protocol_steps,
                           orex_mcmc_steps_per_step=args.orex_mcmc_steps_per_step, **common), 0, 1, device)
        whole = M.DefectMCMCAdapter(flow_pars=flow_pars, beta=args.beta, defect_mask=defect_mask,
                                    batch_size=args.batch_size, parameter_name="bc", **protocol_updates)
        box = M._protocol_box(args, defect, protocol_patch, None, device, 0)
        protocol_mcmc = whole if box is None else whole.on_box(box)
        pt.protocol_box = box
    else:
        kind = str(args.nf_layer_type).lower()
        neorex_flow_pars = M._build_neorex_flow_pars(args, device, mask, defect)
        nf_layer = (M.ResidualDefectSNFProtocolLayer if kind == "residual" else M.DefectSNFProtocolLayer)(
            neorex_flow_pars)
        whole = M.DefectMCMCAdapter(flow_pars=flow_pars, beta=args.beta, defect_mask=defect_mask,
                                    batch_size=args.batch_size, parameter_name="bc",
                                    default_parameter=args.parameter_min, **protocol_updates)
        box = M._protocol_box(args, defect, protocol_patch, neorex_flow_pars.patch_buffer, device, 0)
        protocol_mcmc = whole
        if box is not None:
            protocol_mcmc = whole.on_box(box)
            nf_layer.set_frame(box.defect)
        hb = int(args.neorex_heatbath_steps_per_step)
        flow = M.NEOREXProtocolWrapper(nf_layer=nf_layer, theory=protocol_mcmc,
                                       n_protocol_steps=args.neorex_protocol_steps, work_mode=args.neorex_work_mode,
                                       stochastic_update=protocol_mcmc if hb > 0 else None,
                                       stochastic_steps_per_step=hb, parameter_name="bc")
        pt = M.NEOREX(flow=flow, config=M.NEOREXConfig(
            orex_protocol_steps=args.neorex_protocol_steps, orex_mcmc_steps_per_step=hb, flow_lr=args.neorex_flow_lr,
            flow_train=True, grad_clip_norm=args.neorex_grad_clip_norm,
            max_consecutive_nan_grad_updates=args.neorex_max_consecutive_nan_grad_updates, **common),
            rank=0, world_size=1, device=device)
        pt.load_flow(str(flow_file))
        pt.protocol_box = box
    # the switches of main_pt_obc.main
    for adapter in (whole, protocol_mcmc):
        adapter._batch_hbor.use_cuda_graphs = bool(args.cuda_graphs)
    if type(nf_layer) is M.DefectSNFProtocolLayer:
        nf_layer.use_cuda_graphs = bool(args.cuda_graphs)
        nf_layer.graph_logdet = str(args.graph_logdet)
    if type(nf_layer) is M.ResidualDefectSNFProtocolLayer:
        nf_layer.use_cuda_graphs = bool(args.cuda_graphs) and bool(args.fused_kernels)
    return SimpleNamespace(args=args, pt=pt, box=box, whole=whole, mcmc=protocol_mcmc, nf_layer=nf_layer,
                           flow_pars=flow_pars, mask=mask, defect_mask=defect_mask, flow_file=flow_file)


def count_graph_fallbacks(layer):
    """Count the graph replays of the layer and those whose deferred checks failed (eager repeat)."""
    counts = {"forward_calls": 0, "forward_eager": 0, "inverse_calls": 0, "inverse_eager": 0}
    original = layer._graphed

    def wrapped(kind, *a, **k):
        out = original(kind, *a, **k)
        counts[f"{kind}_calls"] += 1
        counts[f"{kind}_eager"] += int(out is None)
        return out
    layer._graphed = wrapped
    return counts


def swap_local(obj, cfgs, start, target, active, accept, K_override=None):
    """_step_parity / _neorex_step_parity without communication; K_override=0: cut, copy, selection, paste only."""
    import torch
    pt = obj.pt
    x = pt._cut_protocol_box(cfgs)
    x_old = x.detach().clone()
    if K_override == 0:
        x_proposed = x
    elif obj.nf_layer is None:
        x_proposed, work = pt._run_orex_protocol(x=x, mcmc=obj.mcmc, start_parameters=start,
                                                 target_parameters=target, active=active)
    else:
        with torch.no_grad():
            x_proposed, work = pt._eval_flow_local_protocol(x, start, target, active)
        x_proposed = torch.where(pt._sample_mask_view(active, x), x_proposed.detach(), x_old)
        work = torch.where(active, work.detach().to(dtype=pt.param_dtype), torch.zeros_like(work.detach()))
    x_out = pt._paste_protocol_box(cfgs, torch.where(pt._sample_mask_view(accept, x), x_proposed, x_old))
    if obj.nf_layer is None:
        pt.set_parameter(obj.mcmc, start)
    return x_out


def profile(fn, path, calls=3):
    """torch.profiler tables (by CUDA and by CPU time) of `calls` calls after one warm-up, written to path."""
    import torch
    fn()
    torch.cuda.synchronize()
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as prof:
        for _ in range(calls):
            fn()
        torch.cuda.synchronize()
    averages = prof.key_averages()
    path.write_text(f"{calls} calls\n\n" + averages.table(sort_by="cuda_time_total", row_limit=40) + "\n\n"
                    + averages.table(sort_by="cpu_time_total", row_limit=40))
    return str(path)


def guarded(results, key, fn):
    try:
        results[key] = fn()
        r = results[key]
        if isinstance(r, dict) and "median" in r:
            log(f"{key}: median {r['median']:.3f} ms [{r['q1']:.3f}, {r['q3']:.3f}] mean {r['mean']:.3f}"
                + (f" b2b {r['b2b_mean']:.3f}" if "b2b_mean" in r else ""))
    except Exception as err:  # noqa: BLE001 - a failed measurement is recorded, the others go on
        results[key] = {"error": f"{type(err).__name__}: {err}", "traceback": traceback.format_exc()}
        log(f"{key}: FAILED {type(err).__name__}: {err}")


def run_part(part, out_dir, flows_dir):
    import torch
    import main_pt_obc as M
    import neoqcd
    import neoqcd.fused as fused
    import neoqcd.topology as topology
    from neoqcd.distributedPT import _protocol_points
    from neoqcd.mcmc import HBOR
    from neoqcd.smearing import ResidualNormalizingFlows, Smearing
    from neoqcd.utils import translate_periodic_replica

    plan = PLAN[part]
    os.environ.setdefault("LOCAL_RANK", "0")
    base_args = run_args("orex", 2, 1)
    state = M.setup_runtime(base_args)  # world size 1 (file rendezvous), seed 0
    device = state.device
    HBOR.use_fused_kernels = Smearing.use_fused_kernels = ResidualNormalizingFlows.use_fused_kernels = True
    status = {name: mod.backend_status("cuda", device) for name, mod in
              (("hbor", fused), ("smearing", M.fused_smearing), ("residual", M.fused_residual))}
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    results = {"part": part, "gpu": torch.cuda.get_device_name(device), "torch": torch.__version__,
               "neoqcd": neoqcd.__file__, "commit": commit, "kernels": {k: list(map(str, v)) for k, v in status.items()},
               "warmup": WARMUP, "reps": REPS, "b2b": B2B, "flows": str(flows_dir), "t": {}, "info": {}}
    T, info = results["t"], results["info"]
    log(f"part {part} on {results['gpu']}  neoqcd={neoqcd.__file__}  commit={commit}  kernels={status}")
    out_path = Path(out_dir) / f"results_{part}.json"

    def save():
        out_path.write_text(json.dumps(results, indent=1))

    # Whole lattice: cold start; the timed sweeps thermalize the chains (20 + 100 + 50 sweeps at beta 6.4).
    base = build("orex", 2, 1, device)
    a = base.args
    B = int(a.batch_size)
    start8, _ = endpoints(ladder("orex", 8), B, device)
    cfgs = torch.eye(a.N, dtype=torch.cdouble, device=device).view(1, 1, 1, 1, 1, a.N, a.N).repeat(
        B, a.D, a.T, a.L, a.L, a.L, 1, 1)
    hbor_batched = HBOR(base.flow_pars, beta=a.beta, defect_par=float(a.parameter_min))
    hbor_batched.use_cuda_graphs = bool(a.cuda_graphs)
    holder = {"cfgs": cfgs}
    del cfgs

    def update():
        holder["cfgs"] = M.local_hbor_sweep(cfgs=holder["cfgs"], local_parameters=start8, parameter_ladder=None,
                                            hbor_by_idx=None, mask=base.mask, defect_mask=base.defect_mask,
                                            hbor=hbor_batched)
    guarded(T, "update", lambda: timed(update, b2b=20))
    info["hbor_fused_used"] = str(hbor_batched.fused_used)
    plaq = fused.plaquette(holder["cfgs"], a.N)
    info["plaquette_after_sweeps"] = None if plaq is None else plaq.tolist()
    save()
    cfgs = holder["cfgs"]

    if plan.get("extras"):
        probe = base.whole  # main_pt_obc: defect_probe = orex_mcmc, the whole-lattice adapter
        guarded(T, "book", lambda: timed(lambda: (fused.plaquette(cfgs, a.N), probe.defect_action(cfgs, start8))))
        for c in (1, 2, 4):
            par = start8.clone()
            par[:c] = 1.0
            guarded(T, f"translate_c{c}", lambda: timed(lambda: translate_periodic_replica(cfgs, par, 1.0, a.D)))
            chosen = torch.arange(c, device=device)
            guarded(T, f"Q_c{c}", lambda: timed(
                lambda: topology.topological_charge(cfgs.index_select(0, chosen), int(a.cooling_steps),
                                                    use_kernels=True), warmup=3, reps=20, b2b=0))
        save()

    active = torch.ones(B, dtype=torch.bool, device=device)
    accept = torch.arange(B, device=device) % 2 == 0

    for h in plan.get("orex_patch", []):
        obj = build("orex", 2, h, device)
        x = obj.pt._cut_protocol_box(cfgs)
        info[f"box_orex_h{h}"] = obj.box.describe() if obj.box is not None else "lattice"
        s, t = endpoints(ladder("orex", 8), B, device)
        p0, p1 = s, s + 0.5 * (t - s)
        av = obj.pt._sample_mask_view(active, x)

        def patch():
            obj.pt.set_parameter(obj.mcmc, p1)
            return torch.where(av, obj.mcmc(x, nsteps=1, ensembles=False, use_tqdm=False), x)
        guarded(T, f"patch_orex_h{h}", lambda: timed(patch))
        guarded(T, f"action_orex_h{h}", lambda: timed(
            lambda: torch.where(active, obj.pt.action_difference(obj.mcmc, x, p0, p1), 0.0)))
        guarded(T, f"swapoverhead_orex_h{h}", lambda: timed(lambda: swap_local(obj, cfgs, s, t, active, accept, 0)))
        del obj, x
        torch.cuda.empty_cache()
        save()

    for method, K, h, ns, with_patch in plan["layers"]:
        tag = f"{method}_K{K}_h{h}"
        try:
            obj = build(method, K, h, device, flows_dir)
        except Exception as err:  # noqa: BLE001
            T[f"build_{tag}"] = {"error": f"{type(err).__name__}: {err}", "traceback": traceback.format_exc()}
            log(f"build {tag}: FAILED {err}")
            continue
        pt, layer = obj.pt, obj.nf_layer
        module = pt.ddp_flow.module
        x = pt._cut_protocol_box(cfgs)
        info[f"box_{tag}"] = obj.box.describe() if obj.box is not None else "lattice"
        info[f"patch_buffer_{tag}"] = int(obj.nf_layer.flow_pars.patch_buffer)
        counts = count_graph_fallbacks(layer)
        for n in ns:
            key = f"{tag}_n{n}"
            s, t = endpoints(ladder(method, n), B, device)
            points = _protocol_points(s, t, K)
            low = [torch.minimum(points[i], points[i + 1]) for i in range(K)]
            step = [(points[i + 1] - points[i]).abs() for i in range(K)]
            cyc = {"fwd": itertools.cycle(range(K)), "inv": itertools.cycle(range(K)),
                   "blk": itertools.cycle(range(K)), "up": itertools.cycle(range(K)), "hb": itertools.cycle(range(K))}
            before = dict(counts)

            def fwd():
                i = next(cyc["fwd"])
                with torch.no_grad():
                    return layer(x, low[i], step[i])

            def inv():
                i = next(cyc["inv"])
                with torch.no_grad():
                    return layer.inverse(x, low[i], step[i])

            def block():
                i = next(cyc["blk"])
                with torch.no_grad():
                    return pt._run_nf_block_active(x, points[i], points[i + 1], active, True)

            def block_up():
                i = next(cyc["up"])
                with torch.no_grad():
                    return pt._run_nf_block_active(x, low[i], low[i] + step[i], active, False)

            guarded(T, f"fwd_{key}", lambda: timed(fwd))
            guarded(T, f"inv_{key}", lambda: timed(inv))
            guarded(T, f"block_{key}", lambda: timed(block))
            guarded(T, f"blockup_{key}", lambda: timed(block_up))
            info[f"graph_counts_{key}"] = {k: counts[k] - before[k] for k in counts}
            info[f"graphs_on_{key}"] = bool(layer.use_cuda_graphs)
            info[f"delta_{key}"] = [float(step[0].min()), float(step[0].max())]
            if hasattr(layer.layer, "fused_used"):
                info[f"fused_used_{key}"] = str(layer.layer.fused_used)
            log(f"{key}: graph counts {info[f'graph_counts_{key}']}  delta range {info[f'delta_{key}']}")
            if with_patch and n == ns[0] and module.has_stochastic_blocks:
                active_idx = torch.nonzero(active, as_tuple=False).squeeze(-1)

                def hb():
                    i = next(cyc["hb"])
                    return pt._run_stochastic_blocks_active(module, x, points[i + 1], active_idx)
                guarded(T, f"patch_{method}_h{h}", lambda: timed(hb))
                guarded(T, f"swapoverhead_{method}_h{h}", lambda: timed(
                    lambda: swap_local(obj, cfgs, s, t, active, accept, 0)))
            save()
        del obj, pt, layer, module, x
        gc.collect()  # the counting wrapper makes a reference cycle through the layer and its graphs
        torch.cuda.empty_cache()

    for method, h, n, Ks in plan["swaps"]:
        s, t = endpoints(ladder(method, n), B, device)
        for K in Ks:
            key = f"swap_{method}_h{h}_n{n}_K{K}"
            try:
                obj = build(method, K, h, device, flows_dir)
            except Exception as err:  # noqa: BLE001
                T[key] = {"error": f"{type(err).__name__}: {err}", "traceback": traceback.format_exc()}
                log(f"build {key}: FAILED {err}")
                continue
            guarded(T, key, lambda: timed(lambda: swap_local(obj, cfgs, s, t, active, accept), b2b=0))
            if (method, K) in PROFILE:
                guarded(info, f"profile_{key}", lambda: profile(lambda: swap_local(obj, cfgs, s, t, active, accept),
                                                                Path(out_dir) / f"profile_{key}.txt"))
            del obj
            torch.cuda.empty_cache()
            save()
    info["max_memory_allocated_gb"] = torch.cuda.max_memory_allocated(device) / 2**30
    save()
    log(f"part {part} done: {out_path}")


# ---------------------------------------------------------------------------------------------- summary
def summarize(out_dir):
    parts = {}
    for path in sorted(Path(out_dir).glob("results_*.json")):
        r = json.loads(path.read_text())
        parts[r["part"]] = r
    lines = []
    w = lines.append

    def get(part, key):
        r = parts.get(part, {}).get("t", {}).get(key)
        return r if isinstance(r, dict) and "median" in r else None

    def fmt(r, field="median"):
        if r is None:
            return "n/a"
        return f"{r[field]:.2f} [{r['q1']:.2f}, {r['q3']:.2f}]"

    def upd(part):
        r = get(part, "update")
        return r["mean"] if r else float("nan")

    w(f"# bench_flow_cost: {out_dir}\n")
    for p, r in parts.items():
        w(f"- part {p}: {r['gpu']}, torch {r['torch']}, commit {r['commit'][:7]}, neoqcd {r['neoqcd']}")
    w("\nAll times in ms: median [q1, q3] of isolated calls (sync before each); mean and b2b (back-to-back) where "
      "given. Ratios use means, with t_update of the same GPU.\n")
    w("## t_update (16 chains, whole lattice, 1 HB + 4 OR)\n")
    w("| GPU part | median [IQR] | mean | b2b mean |")
    w("|---|---|---|---|")
    for p in parts:
        r = get(p, "update")
        if r:
            w(f"| {p} | {fmt(r)} | {r['mean']:.2f} | {r.get('b2b_mean', float('nan')):.2f} |")

    w("\n## t_patch(h): one interior-point protocol update on the box\n")
    w("| h | v counted | O-REX patch | /t_upd | O-REX action | res-box patch | /t_upd | class-box patch | /t_upd |"
      " swap overhead O-REX / res / class |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for h in range(5):
        po, ac = get("base", f"patch_orex_h{h}"), get("base", f"action_orex_h{h}")
        pr, pc = get("res", f"patch_res_h{h}"), get("class", f"patch_class_h{h}")
        ov = [get("base", f"swapoverhead_orex_h{h}"), get("res", f"swapoverhead_res_h{h}"),
              get("class", f"swapoverhead_class_h{h}")]
        ratio = lambda r, p: f"{r['mean'] / upd(p):.2e}" if r else "n/a"
        overheads = " / ".join("%.2f" % o["mean"] if o else "n/a" for o in ov)
        w(f"| {h} | {V_COUNTED[h]:.2e} | {fmt(po)} | {ratio(po, 'base')} | {fmt(ac)} | {fmt(pr)} | {ratio(pr, 'res')} | "
          f"{fmt(pc)} | {ratio(pc, 'class')} | {overheads} |")

    w("\n## t_flow: one layer on one replica (16 chains) per protocol step\n")
    w("fwd, inv: the layer alone; mean(f,i) = (fwd + inv) / 2; block: the production step with chains moving "
      "down (fwd + inv on the whole batch + selection + local action change); up: every chain up (fwd + action).\n")
    w("| flow | h | n | fwd | inv | mean(f,i) | v_NF = mean(f,i)/t_upd | block | block/t_upd | up | eager repeats f/i |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for p, r in parts.items():
        keys = sorted({k[len("fwd_"):] for k in r["t"] if k.startswith("fwd_")},
                      key=lambda k: (k.split("_")[0], int(k.split("_K")[1].split("_")[0]), k))
        for key in keys:
            f, i, b, u = (get(p, f"{x}_{key}") for x in ("fwd", "inv", "block", "blockup"))
            name, rest = key.split("_h")
            h, n = rest.split("_n")
            mean = (f["mean"] + i["mean"]) / 2 if f and i else float("nan")
            gc = r["info"].get(f"graph_counts_{key}", {})
            err = r["t"].get(f"inv_{key}", {}).get("error", "")
            w(f"| {name} | {h} | {n} | {fmt(f)} | {fmt(i)}{' ERR ' + err[:60] if err else ''} | {mean:.2f} | "
              f"{mean / upd(p):.2e} | {fmt(b)} | {((b['mean'] / upd(p)) if b else float('nan')):.2e} | {fmt(u)} | "
              f"{gc.get('forward_eager', '?')}/{gc.get('forward_calls', '?')}, "
              f"{gc.get('inverse_eager', '?')}/{gc.get('inverse_calls', '?')} |")

    w("\n## Swap parity (local part, no communication) against K, h = 1\n")
    w("| method | n | K | swap median [IQR] | mean |")
    w("|---|---|---|---|---|")
    fits = {}
    for p, r in parts.items():
        rows = []
        for key, val in r["t"].items():
            if key.startswith("swap_") and isinstance(val, dict):
                _, method, h, n, K = key.split("_")
                if "median" in val:
                    rows.append((method, int(n[1:]), int(K[1:]), val))
                    w(f"| {method} | {n[1:]} | {K[1:]} | {fmt(val)} | {val['mean']:.2f} |")
                else:
                    w(f"| {method} | {n[1:]} | {K[1:]} | ERROR {val.get('error', '')[:80]} | |")
        by = {}
        for method, n, K, val in rows:
            by.setdefault((method, n), []).append((K, val["mean"]))
        for (method, n), pts in by.items():
            if len(pts) >= 2:
                Ks, ts = np.array([q[0] for q in pts], float), np.array([q[1] for q in pts], float)
                slope, icpt = np.polyfit(Ks, ts, 1)
                fits[(method, n)] = (slope, icpt, dict(pts), p)
    w("\n| method | n | slope ms/K | intercept ms | expected slope (components) |")
    w("|---|---|---|---|---|")
    for (method, n), (slope, icpt, _, p) in fits.items():
        if method == "orex":
            pa, ac = get("base", "patch_orex_h1"), get("base", "action_orex_h1")
            exp = f"patch {pa['mean']:.2f} + action {ac['mean']:.2f} = {pa['mean'] + ac['mean']:.2f}" if pa and ac else "n/a"
        else:
            pa = get(p, f"patch_{method}_h1")
            Kmain = {"res": 8, "class": 15}.get(method)
            bl = get(p, f"block_{method}_K{Kmain}_h1_n{n}") if Kmain else None
            exp = (f"patch {pa['mean']:.2f} + block {bl['mean']:.2f} = {pa['mean'] + bl['mean']:.2f} "
                   f"(minus patch/K: the last step has no update)" if pa and bl else "n/a")
        w(f"| {method} | {n} | {slope:.2f} | {icpt:.2f} | {exp} |")

    w("\n## Time per step against production (h = 1)\n")
    w("model = t_update + 2 x t_swap(K) (even and odd parity) + book (plaquette + dS/dc) + translate (c = 2) "
      "+ Q(c)/10; not included: the scatter/gather of targets, works and accept flags and the rank-0 accept loop.\n")
    w("| run | t_update | 2 x t_swap | book | translate | Q/10 (c) | model s/step | production | rest |")
    w("|---|---|---|---|---|---|---|---|---|")
    book, tr = get("base", "book"), get("base", "translate_c2")
    for method, n, K, h, prod in PRODUCTION:
        part = {"orex": "base", "res": "res", "class": "class"}[method]
        sw = get(part, f"swap_{method}_h{h}_n{8}_K{K}")
        c = max(1, round(16 / n))
        q = get("base", f"Q_c{min(c, 4)}")
        if not (sw and book and tr and q):
            w(f"| {method} n{n} K{K} | missing |")
            continue
        tu = get("base", "update")["mean"]
        model = tu + 2 * sw["mean"] + book["mean"] + tr["mean"] + q["mean"] / 10
        w(f"| {method} n{n} K{K} h{h} | {tu:.1f} | {2 * sw['mean']:.1f} | {book['mean']:.1f} | {tr['mean']:.1f} | "
          f"{q['mean'] / 10:.1f} ({c}) | {model / 1000:.3f} | {prod:.3f} | {prod - model / 1000:+.3f} |")
    w("\n## Extras (base)\n")
    for key in ("book", "translate_c1", "translate_c2", "translate_c4", "Q_c1", "Q_c2", "Q_c4"):
        r = get("base", key)
        w(f"- {key}: {fmt(r)}, mean {(r['mean'] if r else float('nan')):.2f}")
    for p, r in parts.items():
        errors = {k: v["error"] for k, v in r["t"].items() if isinstance(v, dict) and "error" in v}
        if errors:
            w(f"\n## Errors in part {p}\n")
            for k, e in errors.items():
                w(f"- {k}: {e}")
        w(f"\n## Info {p}\n")
        for k, v in r["info"].items():
            w(f"- {k}: {v}")
    print("\n".join(lines))


def prebuild():
    import torch
    import neoqcd.fused as fused
    import neoqcd.fused_residual as fused_residual
    import neoqcd.fused_smearing as fused_smearing
    device = torch.device("cuda:0")
    for mod in (fused, fused_smearing, fused_residual):
        log(f"{mod.__name__}: {mod.backend_status('cuda', device)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--part", choices=sorted(PLAN))
    parser.add_argument("--out", default=".")
    parser.add_argument("--flows", default=FLOWS)
    parser.add_argument("--summarize", metavar="DIR")
    parser.add_argument("--prebuild", action="store_true")
    opts = parser.parse_args()
    if opts.summarize:
        summarize(opts.summarize)
    elif opts.prebuild:
        prebuild()
    elif opts.part:
        Path(opts.out).mkdir(parents=True, exist_ok=True)
        run_part(opts.part, opts.out, opts.flows)
    else:
        parser.error("give --part, --summarize or --prebuild")


if __name__ == "__main__":
    main()
