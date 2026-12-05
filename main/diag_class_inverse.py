"""Instrumented inverse of the NEO-REX class flow (main_pt_obc.DefectSNFProtocolLayer) at phase-C points: which
deferred check of the CUDA-graph inverse fails at large protocol steps, and what the layer costs (branch
class-inverse-fix).

For each case (K, n) at h = 1 the layer is built as main_pt_obc.py builds it for phase C (bench_flow_cost.build:
--fused-kernels --cuda-graphs, the protocol box, the converted flow of the phase-C job) and applied to thermalized
chains (cold start, HB+OR sweeps at the couplings of the ladder, chain b on pair b mod (n - 1), alternately up and
down) at the (bc, delta) of every protocol step, for a few rounds of configurations:
- graph: one replay of the captured inverse and forward, then the deferred checks as _graphed reads them:
  series_valid (every c1 below C1_SERIES; only the torch step records c1, the fused kernels choose link by link)
  and the largest inverse residual against the tolerance 1e-12;
- links: the same inverse, block by block in torch, each link iterated on its own until its residual
  max_ij |X(U) U - U'| <= 1e-12 (at most LINK_CAP iterations): per-link iteration counts, the largest residual
  after the fixed count of the graph (DefectSNFProtocolLayer.inverse_fixed_iterations), the contraction rate of
  the slowest link, the largest c1 and |rho|;
- calls: layer.inverse / layer() as production calls them, counting the replays whose checks failed (eager
  repeat), and their times (CUDA events, sync before each) against one HB+OR sweep of the 16 chains (v_NF).

Usage, inside a job (job/debug_classfix.sh), one process per GPU:
  python main/diag_class_inverse.py --cases K6n4,K9n4 --out DIR [--flows DIR] [--rounds 3]
  python main/diag_class_inverse.py --summarize DIR
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for sub in ("job", "main", "src"):  # src first: the checkout's package
    sys.path.insert(0, str(ROOT / sub))

import bench_flow_cost as B  # noqa: E402

TOL = 1e-12
LINK_CAP = 200
SWEEPS, SWEEPS_BETWEEN = 150, 10


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def parse_case(text):
    K, n = text.lstrip("K").split("n")
    return int(K), int(n)


def graph_check(layer, kind, x, bc, delta):
    """One replay of the captured map `kind` on (x, bc, delta) and its deferred checks, as _graphed reads them:
    (series_valid, largest residual, largest c1 recorded or None)."""
    import torch
    key = (kind, tuple(x.shape), str(x.dtype))
    if key not in layer._graphs:
        with torch.no_grad():
            (layer if kind == "forward" else layer.inverse)(x, bc, delta)  # captures both maps
    graph, static_small, static_bc, static_delta, _, _, checks = layer._graphs[key]
    static_small.copy_(layer._frame().defect.cut_defect(x, buffer=layer.flow_pars.patch_buffer))
    static_bc.copy_(bc)
    static_delta.copy_(delta)
    graph.replay()
    series_valid, residual = checks.resolve()
    c1 = None if checks.c1_max is None else float(checks.c1_max)
    return bool(series_valid), float(residual), c1


def link_analysis(layer, x, bc, delta, fixed):
    """The inverse of the layer block by block in torch, every link iterated until its own residual <= TOL:
    one record per block (links, iteration counts, residual after `fixed` iterations, contraction rate, c1)."""
    import torch
    import neoqcd.sun_utils as sun
    from neoqcd.smearing_jacobian import StepQuantities
    smearing = layer.layer.smearing
    fp = layer.flow_pars
    small = layer._frame().defect.cut_defect(x, buffer=fp.patch_buffer).clone()
    old = layer._set_local_jac_shape(int(x.shape[0]))
    records = []
    try:
        rho_runtime, batched = smearing._runtime_rho(small, layer.layer._rho(None), bc, delta)
        links = smearing._links_for_smearing_mask(fp.small_mask[-1], fp.smeared_defect_mask[-1])
        flat = sun.flat_links(small, smearing.D)
        shape = tuple(small.shape)
        for sm in reversed(range(smearing.smearing_steps_per_layer)):
            for m in reversed(range(2 * smearing.D)):
                if links.sites[m].numel() == 0:
                    continue
                rho = smearing._mask_rho(rho_runtime, batched, sm, m)
                C = smearing._selected_stout_staples(flat, shape, links, m, rho)
                Up = flat.index_select(1, links.links[m])
                U = Up
                its = torch.full(Up.shape[:-2], -1, dtype=torch.int64, device=Up.device)
                history, r_fixed = [], float("nan")
                #  ,_,
                # (O,O)
                # (   )
                # -"-"-
                for k in range(LINK_CAP + 1):
                    X = StepQuantities(U, C).X
                    r = (sun.SUN_mul(X, U) - Up).abs().amax((-2, -1))
                    history.append(float(r.max()))
                    if k == fixed:
                        r_fixed = history[-1]
                    its = torch.where((its < 0) & (r <= TOL), torch.full_like(its, k), its)
                    if bool((its >= 0).all()) and k >= fixed:
                        break
                    # converged links stay where they stopped, the others take one more step
                    U = torch.where((its < 0)[..., None, None], sun.SUN_mul(sun.SUN_dagger(X), Up), U)
                q = float("nan")
                tail = [v for v in history if v > TOL]
                if len(tail) >= 4:  # geometric rate of the largest residual over the last iterations above TOL
                    q = (tail[-1] / tail[-4]) ** (1 / 3)
                done = its[its >= 0].to(torch.float64)
                c1 = StepQuantities(U, C).c1
                records.append({
                    "sm": sm, "m": m, "links": int(its.numel()),
                    "unconverged": int((its < 0).sum()),
                    "its_max": int(its.max()) if bool((its >= 0).all()) else -1,
                    "its_p50": float(done.quantile(0.5)) if done.numel() else float("nan"),
                    "its_p90": float(done.quantile(0.9)) if done.numel() else float("nan"),
                    "frac_over_fixed": float((its > fixed).to(torch.float64).mean()),
                    "r_fixed": r_fixed, "r0": history[0], "q_slowest": q,
                    "c1_max": float(c1.max()), "rho_abs_max": float(rho.abs().max()),
                })
                flat = flat.index_copy(1, links.links[m], U)
    finally:
        layer._restore_local_jac_shape(old)
    return records


def run_cases(cases, out_dir, flows_dir, rounds):
    import itertools
    import torch
    import main_pt_obc as M
    import neoqcd.fused as fused
    from neoqcd.distributedPT import _protocol_points
    from neoqcd.mcmc import HBOR
    from neoqcd.smearing import ResidualNormalizingFlows, Smearing

    os.environ.setdefault("LOCAL_RANK", "0")
    base_args = B.run_args("orex", 2, 1)
    state = M.setup_runtime(base_args)
    device = state.device
    HBOR.use_fused_kernels = Smearing.use_fused_kernels = ResidualNormalizingFlows.use_fused_kernels = True
    log(f"cases {cases} on {torch.cuda.get_device_name(device)}; smearing kernels "
        f"{M.fused_smearing.backend_status('cuda', device)}")

    # thermalized chains: cold start, SWEEPS sweeps at the starting couplings of the first case's ladder
    base = B.build("orex", 2, 1, device)
    a = base.args
    nb = int(a.batch_size)
    hbor = HBOR(base.flow_pars, beta=a.beta, defect_par=float(a.parameter_min))
    hbor.use_cuda_graphs = bool(a.cuda_graphs)
    start_n, _ = B.endpoints(B.ladder("class", cases[0][1]), nb, device)
    cfgs = torch.eye(a.N, dtype=torch.cdouble, device=device).view(1, 1, 1, 1, 1, a.N, a.N).repeat(
        nb, a.D, a.T, a.L, a.L, a.L, 1, 1)

    def sweep(c, k):
        for _ in range(k):
            c = M.local_hbor_sweep(cfgs=c, local_parameters=start_n, parameter_ladder=None, hbor_by_idx=None,
                                   mask=base.mask, defect_mask=base.defect_mask, hbor=hbor)
        return c
    t0 = time.time()
    cfgs = sweep(cfgs, SWEEPS)
    torch.cuda.synchronize()
    plaq = fused.plaquette(cfgs, a.N)
    log(f"{SWEEPS} sweeps in {time.time() - t0:.0f} s, plaquette {float('nan') if plaq is None else plaq.mean().item():.5f}")

    # one sweep of the 16 chains: the unit of v_NF
    t_update = B.timed(lambda: sweep(cfgs, 1), warmup=2, reps=10, b2b=0)
    log(f"t_update {t_update['mean']:.1f} ms")

    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    results = {"cases": {}, "t_update": t_update, "commit": commit.strip(), "gpu": torch.cuda.get_device_name(device),
               "plaquette": None if plaq is None else plaq.tolist()}
    tag = "_".join(f"K{K}n{n}" for K, n in cases)
    out_path = Path(out_dir) / f"diag_{tag}.json"

    for K, n in cases:
        name = f"class_K{K}_h1_n{n}"
        try:
            obj = B.build("class", K, 1, device, flows_dir)
            layer, pt = obj.nf_layer, obj.pt
            fixed = int(layer.inverse_fixed_iterations)
            s, t = B.endpoints(B.ladder("class", n), nb, device)
            points = _protocol_points(s, t, K)
            low = [torch.minimum(points[i], points[i + 1]) for i in range(K)]
            step = [(points[i + 1] - points[i]).abs() for i in range(K)]
            calls = []
            c = cfgs
            for r in range(rounds):
                if r:
                    c = sweep(c, SWEEPS_BETWEEN)
                x = pt._cut_protocol_box(c)
                for i in range(K):
                    with torch.no_grad():
                        inv = graph_check(layer, "inverse", x, low[i], step[i])
                        fwd = graph_check(layer, "forward", x, low[i], step[i])
                        blocks = link_analysis(layer, x, low[i], step[i], fixed)
                    calls.append({
                        "round": r, "step": i, "delta": [float(step[i].min()), float(step[i].max())],
                        "inverse_series_valid": inv[0], "inverse_residual": inv[1], "inverse_c1_recorded": inv[2],
                        "inverse_fails": (not inv[0]) or not (inv[1] <= TOL),
                        "forward_series_valid": fwd[0], "forward_c1_recorded": fwd[2],
                        "blocks": blocks,
                    })
                    b = calls[-1]
                    log(f"{name} round {r} step {i}: delta [{b['delta'][0]:.4f}, {b['delta'][1]:.4f}] "
                        f"graph inverse series_valid {inv[0]} residual {inv[1]:.2e} -> "
                        f"{'FAIL' if b['inverse_fails'] else 'ok'}; forward series_valid {fwd[0]}; links its max "
                        f"{max(x['its_max'] for x in blocks)}, frac>{fixed} "
                        f"{max(x['frac_over_fixed'] for x in blocks):.3f}, r_{fixed} max "
                        f"{max(x['r_fixed'] for x in blocks):.2e}, q {max(x['q_slowest'] for x in blocks):.3f}, "
                        f"c1 max {max(x['c1_max'] for x in blocks):.3g}")
            # production calls: eager repeats and times
            x = pt._cut_protocol_box(c)
            counts = B.count_graph_fallbacks(layer)
            cyc = {"fwd": itertools.cycle(range(K)), "inv": itertools.cycle(range(K))}

            def fwd_call():
                i = next(cyc["fwd"])
                with torch.no_grad():
                    return layer(x, low[i], step[i])

            def inv_call():
                i = next(cyc["inv"])
                with torch.no_grad():
                    return layer.inverse(x, low[i], step[i])
            t_fwd = B.timed(fwd_call, warmup=K, reps=6 * K, b2b=0)
            t_inv = B.timed(inv_call, warmup=K, reps=6 * K, b2b=0)
            results["cases"][name] = {
                "K": K, "n": n, "fixed_iterations": fixed, "calls": calls, "graph_counts": dict(counts),
                "t_fwd": t_fwd, "t_inv": t_inv,
                "v_nf_fwd": t_fwd["mean"] / t_update["mean"], "v_nf_inv": t_inv["mean"] / t_update["mean"],
                "v_nf": 0.5 * (t_fwd["mean"] + t_inv["mean"]) / t_update["mean"],
                "fused_used": str(layer.layer.smearing.fused_used), "graphs_on": bool(layer.use_cuda_graphs),
            }
            log(f"{name}: graph counts {dict(counts)}; fwd {t_fwd['mean']:.2f} ms, inv {t_inv['mean']:.2f} ms, "
                f"v_NF {results['cases'][name]['v_nf']:.2e}")
            del obj, layer, pt
        except Exception as err:  # noqa: BLE001 - recorded, the next case goes on
            results["cases"][name] = {"error": f"{type(err).__name__}: {err}", "traceback": traceback.format_exc()}
            log(f"{name}: FAILED {err}")
        out_path.write_text(json.dumps(results, indent=1))
        torch.cuda.empty_cache()
    log(f"done: {out_path}")


# ---------------------------------------------------------------------------------------------- summary
def summarize(out_dir):
    lines = []
    w = lines.append
    w(f"# diag_class_inverse: {out_dir}\n")
    w("Per call: one graph replay of the inverse at the (bc, delta) of a protocol step, its deferred checks "
      f"(c1 series validity, largest residual against {TOL:g}). Links: the same inverse in torch with per-link "
      "convergence; its = iterations a link needs to reach the tolerance; r_fix = largest residual after the "
      "graph's fixed count; q = contraction rate of the slowest link.\n")
    w("| case | calls | inverse fails | of which c1 (series) | of which residual | forward c1 fails | delta max | "
      "its max | its p90 (max over blocks) | links > fixed | r_fix max | q max | c1 max | |rho| max | "
      "eager f/i | fwd ms | inv ms | v_NF fwd / inv / mean |")
    w("|---|" + "---|" * 18)
    for path in sorted(Path(out_dir).glob("diag_*.json")):
        r = json.loads(path.read_text())
        tu = r["t_update"]["mean"]
        for name, c in r["cases"].items():
            if "error" in c:
                w(f"| {name} | ERROR {c['error'][:80]} |" + " |" * 17)
                continue
            calls = c["calls"]
            fails = [x for x in calls if x["inverse_fails"]]
            c1f = sum(1 for x in fails if not x["inverse_series_valid"])
            resf = sum(1 for x in fails if not (x["inverse_residual"] <= TOL))
            ff = sum(1 for x in calls if not x["forward_series_valid"])
            blocks = [b for x in calls for b in x["blocks"]]
            links = sum(b["links"] for b in blocks)
            over = sum(b["frac_over_fixed"] * b["links"] for b in blocks)
            gc = c["graph_counts"]
            w(f"| {name} | {len(calls)} | {len(fails)} | {c1f} | {resf} | {ff} | "
              f"{max(x['delta'][1] for x in calls):.4f} | {max(b['its_max'] for b in blocks)} | "
              f"{max(b['its_p90'] for b in blocks):.0f} | {over / links:.2e} | "
              f"{max(b['r_fixed'] for b in blocks):.1e} | {max(b['q_slowest'] for b in blocks if not math.isnan(b['q_slowest'])) if any(not math.isnan(b['q_slowest']) for b in blocks) else float('nan'):.3f} | "
              f"{max(b['c1_max'] for b in blocks):.3g} | {max(b['rho_abs_max'] for b in blocks):.3g} | "
              f"{gc['forward_eager']}/{gc['forward_calls']}, {gc['inverse_eager']}/{gc['inverse_calls']} | "
              f"{c['t_fwd']['mean']:.2f} | {c['t_inv']['mean']:.2f} | "
              f"{c['v_nf_fwd']:.2e} / {c['v_nf_inv']:.2e} / {c['v_nf']:.2e} |")
    w("")
    for path in sorted(Path(out_dir).glob("diag_*.json")):
        r = json.loads(path.read_text())
        w(f"- {path.name}: commit {r['commit'][:7]}, {r['gpu']}, t_update {r['t_update']['mean']:.1f} ms")
        for name, c in r["cases"].items():
            if "error" in c:
                continue
            w(f"\n## {name}: per protocol step (all rounds)\n")
            w("| step | delta max | fails / rounds | graph residual max | its max | r_fix max | q max | c1 max |")
            w("|---|---|---|---|---|---|---|---|")
            for i in range(c["K"]):
                xs = [x for x in c["calls"] if x["step"] == i]
                bl = [b for x in xs for b in x["blocks"]]
                qs = [b["q_slowest"] for b in bl if not math.isnan(b["q_slowest"])]
                w(f"| {i} | {max(x['delta'][1] for x in xs):.4f} | {sum(x['inverse_fails'] for x in xs)}/{len(xs)} | "
                  f"{max(x['inverse_residual'] for x in xs):.1e} | {max(b['its_max'] for b in bl)} | "
                  f"{max(b['r_fixed'] for b in bl):.1e} | {max(qs) if qs else float('nan'):.3f} | "
                  f"{max(b['c1_max'] for b in bl):.3g} |")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cases", help="comma-separated K<K>n<n>, e.g. K6n4,K9n4")
    parser.add_argument("--out", default=".")
    parser.add_argument("--flows", default=B.FLOWS)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--summarize", metavar="DIR")
    opts = parser.parse_args()
    if opts.summarize:
        summarize(opts.summarize)
    elif opts.cases:
        Path(opts.out).mkdir(parents=True, exist_ok=True)
        run_cases([parse_case(c) for c in opts.cases.split(",")], opts.out, opts.flows, opts.rounds)
    else:
        parser.error("give --cases or --summarize")


if __name__ == "__main__":
    main()
