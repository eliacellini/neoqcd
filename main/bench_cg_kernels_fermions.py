"""Cost of one CG iteration of the N_f = 2 Wilson solves: the hop kernel and the linear algebra.

Measurement script behind doc/fermions_solver_profile.md section 8 ("Cost of one CG iteration").
It times the pieces of one iteration of `fast.lean_cg` on the fused path (the even-odd hop of
`fused.FusedHalfLatticeWilson`, the normal operator D_hat^dag D_hat = four hops, the CG linear
algebra) and the candidate kernels of `fused_cg` (one call per iteration, fused linear algebra,
12-real links), and the production trajectory with each CG kernel.

Two times are given for every piece:
  wall   seconds per call of back-to-back calls, synchronised at the end (what a solve pays,
         host overhead included: when the host is slower than the GPU this is the host time);
  gpu    seconds per call of the GPU alone: the calls are enqueued behind torch.cuda._sleep, so the
         GPU runs them back to back without waiting for the host (the enqueue time is checked to
         be shorter than the sleep; otherwise the row says "host-limited enqueue").
Bandwidth: the minimal DRAM traffic of a hop (per output site: 2D links, one source spinor, the
output and the `add` field; each neighbour spinor counted once, i.e. perfect reuse through the
caches) divided by the GPU time, against the bandwidth of a plain copy and axpy measured in the
same job (section bandwidth).

Sections (--sections, default all; results in <out>/results.json, rewritten after every section):
  bandwidth   copy, axpy and a sum on 1 GiB complex tensors: GB/s (1e9 bytes/s);
  hop         per lattice x batch x dtype: hop and normal operator (wall, gpu), sites/s, GB/s of the
              minimal traffic, for the hop variants --hop-variants (soa = production; soa12 = the
              12-real links of fused_cg);
  iteration   per lattice x batch x dtype x CG variant (--variants): wall seconds per iteration of
              lean_cg at tol 0 (--iters iterations, check every 10 and every --iters: the cost of the
              host convergence check), gpu seconds per iteration of the step alone, kernel launches
              per iteration (torch.profiler) and host synchronisations per iteration (sync debug mode);
  trajectory  seconds per trajectory of the production path (FusedMDHamiltonian, --md-kernels all,
              --force-guess zero --force-tol 1e-7 --precision mixed, tau 1, 10 x 4 omelyan) from the
              configuration, for each cell of --traj-variants (a CG kernel, optionally with its own
              force tolerance and solver: KERNEL[:FORCE_TOL[:SOLVER]], SOLVER cg or rucg): one warm-up
              trajectory, then --traj-repeats timed ones, the whole sequence of cells repeated
              --traj-rounds times (interleaved; both options take one value per lattice): mean,
              spread, CG loops, acceptance and dH per trajectory, and |dH| differences and differing
              accept decisions against the cell (step, same force tolerance, cg), else the first.
Configurations: --config8 and --config16 (main_hmc checkpoints; the first B replicas, repeated for
B larger than the stored batch); without them Gaussian links (hop timing only: the cost of the
kernels does not depend on the values; 12-real links and the trajectories need SU(3) links).

Usage (Leonardo, debug QOS: job/debug_cg_kernels_fermions.sh):
    python main/bench_cg_kernels_fermions.py --config8 CKPT8 --config16 CKPT16 --out output/cg_kernels/run
"""

import argparse
import json
import platform
import statistics
import sys
import time
import traceback
import warnings
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neoqcd.fermions import fused_hmc  # noqa: E402
from neoqcd.fermions.fast import lean_cg  # noqa: E402
from neoqcd.fermions.fused import FusedHalfLatticeWilson  # noqa: E402
from neoqcd.fermions.io import load_state  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402
from neoqcd.fermions.solver import _norm2  # noqa: E402

SECTIONS = ("bandwidth", "hop", "iteration", "trajectory")
VARIANTS = ("torch", "step", "iter", "fused", "iter12", "fused12", "fused_c3", "fused12_c3", "iter12_c3")
DTYPES = {"complex128": torch.complex128, "complex64": torch.complex64}


def log(*parts):
    print(*parts, flush=True)


def sync():
    torch.cuda.synchronize()


# ---- timing ----------------------------------------------------------------------------------------
def wall_time(fn, n, trials=3):
    """Median seconds per call of n back-to-back calls (synchronised before and after)."""
    fn()
    sync()
    per = []
    for _ in range(trials):
        sync()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        sync()
        per.append((time.perf_counter() - t0) / n)
    return statistics.median(per)


_CYCLES = {}


def cycles_per_second():
    """Clock of torch.cuda._sleep, calibrated once with CUDA events."""
    if "c" not in _CYCLES:
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda._sleep(1000)
        sync()
        vals = []
        for _ in range(3):
            start.record()
            torch.cuda._sleep(50_000_000)
            end.record()
            end.synchronize()
            vals.append(50_000_000 / (start.elapsed_time(end) / 1e3))
        _CYCLES["c"] = statistics.median(vals)
    return _CYCLES["c"]


def gpu_time(fn, n, host_per_call, trials=3):
    """(median GPU seconds per call, enqueue ok): n calls enqueued behind a sleep long enough to
    cover their host-side enqueue, timed between two events (module docstring)."""
    fn()
    sync()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    per, ok = [], True
    sleep_s = 2.0 * n * host_per_call + 2e-3
    #   @_'-'   the GPU naps while the host queues the calls
    for _ in range(trials):
        sync()
        torch.cuda._sleep(int(sleep_s * cycles_per_second()))
        start.record()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        enqueue = time.perf_counter() - t0
        end.record()
        end.synchronize()
        if enqueue > 0.8 * sleep_s:
            ok = False
        per.append(start.elapsed_time(end) / 1e3 / n)
    return statistics.median(per), ok


def count_launches(fn, calls=4):
    """(CUDA kernels per call, {kernel name: count per call}) via torch.profiler (None if unavailable)."""
    try:
        from torch.profiler import ProfilerActivity, profile
        fn()
        sync()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(calls):
                fn()
            sync()
        names = {}
        for e in prof.events():
            if getattr(e, "device_type", None) == torch.autograd.DeviceType.CUDA:
                key = e.name[:60]
                names[key] = names.get(key, 0) + 1
        total = sum(names.values())
        return total / calls, {k: v / calls for k, v in sorted(names.items(), key=lambda kv: -kv[1])}
    except Exception as exc:  # noqa: BLE001 - the profiler is optional here
        return None, {"error": f"{type(exc).__name__}: {exc}"}


def count_syncs(fn):
    """Host synchronisations during fn() (torch.cuda.set_sync_debug_mode warnings; torch ops only)."""
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            torch.cuda.set_sync_debug_mode(1)
            try:
                fn()
            finally:
                torch.cuda.set_sync_debug_mode(0)
        return sum(1 for w in caught if "synchroniz" in str(w.message))
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"


# ---- configurations ----------------------------------------------------------------------------------
_LINKS = {}


def links(args, L, B):
    """(U on the GPU, geometry, origin): replicas of the L^4 checkpoint (repeated up to B), or
    Gaussian links without one."""
    key = (L, B)
    if key in _LINKS:
        return _LINKS[key]
    _LINKS.clear()
    torch.cuda.empty_cache()
    path = {8: args.config8, 16: args.config16}.get(L)
    if path:
        p = Path(path)
        p = p / "checkpoint" if p.is_dir() else p
        U, meta, _ = load_state(p, device="cpu")
        g = meta["geometry"]
        geo = Geometry(g["D"], g["T"], g["L"], g["N"])
        if geo.lattice != (L,) * 4:
            raise SystemExit(f"{path}: lattice {geo.lattice}, expected {L}^4")
        reps = -(-B // U.shape[0])
        U = U.repeat((reps,) + (1,) * (U.dim() - 1))[:B]
        origin = {"config": str(path), "trajectory": meta.get("trajectory"), "stored_batch": meta["batch"]}
    else:
        geo = Geometry(4, L, L, 3)
        U = torch.randn(geo.link_shape(B), dtype=torch.complex128, generator=torch.Generator().manual_seed(L * 100 + B))
        origin = {"config": None, "gaussian": True}
    _LINKS[key] = (U.cuda().contiguous(), geo, origin)
    return _LINKS[key]


def field_bytes(geo, B, dtype):
    return B * (geo.volume // 2) * geo.spin * geo.N * (16 if dtype == torch.complex128 else 8)


def hop_bytes(geo, B, dtype, link_reals=None, add=False):
    """Minimal DRAM traffic of one hop (module docstring)."""
    elt = 16 if dtype == torch.complex128 else 8
    real = elt // 2
    N, D = geo.N, geo.D
    link = 2 * D * (N * N * 2 if link_reals is None else link_reals) * real
    spinor = geo.spin * N * elt
    per_site = link + spinor * (3 if add else 2)
    return B * (geo.volume // 2) * per_site


# ---- sections ----------------------------------------------------------------------------------------
def section_bandwidth(args):
    out = []
    for name, dtype in DTYPES.items():
        n = (1 << 30) // (16 if dtype == torch.complex128 else 8)
        x = torch.randn(n, dtype=dtype, device="cuda")
        y = torch.randn(n, dtype=dtype, device="cuda")
        size = x.numel() * x.element_size()
        tests = {
            "copy": (lambda: y.copy_(x), 2 * size),
            "axpy": (lambda: y.add_(x, alpha=0.5), 3 * size),
            "sum": (lambda: torch.view_as_real(x).sum(), size),
            "scale_inplace": (lambda: y.mul_(0.999), 2 * size),
        }
        for test, (fn, nbytes) in tests.items():
            t = wall_time(fn, 20)
            row = {"dtype": name, "test": test, "seconds": t, "bytes": nbytes, "GBps": nbytes / t / 1e9}
            out.append(row)
            log(f"  {name:<10s} {test:<14s} {t * 1e3:8.3f} ms  {row['GBps']:8.1f} GB/s")
        del x, y
        torch.cuda.empty_cache()
    return {"rows": out, "best_GBps": max(r["GBps"] for r in out if r["test"] in ("copy", "axpy", "scale_inplace"))}


def make_op(U, geo, kappa, dtype):
    op = FusedHalfLatticeWilson(U, kappa, geo, kernel="cuda", strict=True, link_layout="soa")
    return op if dtype == torch.complex128 else op.to(dtype)


def section_hop(args, results):
    bw = (results.get("bandwidth") or {}).get("best_GBps")
    rows = []
    for L in args.lattices:
        for B in args.batches:
            U, geo, origin = links(args, L, B)
            for dname in args.dtypes:
                dtype = DTYPES[dname]
                op = make_op(U, geo, args.kappa, dtype)
                x = torch.randn(op.field_shape, dtype=dtype, device="cuda")
                for hv in args.hop_variants:
                    row = {"lattice": f"{L}^4", "batch": B, "dtype": dname, "hop_variant": hv, "origin": origin}
                    try:
                        if hv == "soa":
                            hop = lambda: op.hop(x, 1)  # noqa: E731
                            normal = lambda: op.normal(x)  # noqa: E731
                            reals = None
                        else:
                            from neoqcd.fermions import fused_cg
                            hop, normal, reals = fused_cg.bench_hop_variant(hv, op, x)
                        n = max(5, min(200, int(0.05 / max(1e-6, 1e-4 * B * (L / 8) ** 4))))
                        hw = wall_time(hop, n)
                        hg, hok = gpu_time(hop, min(n, 100), hw)
                        nw = wall_time(normal, max(3, n // 4))
                        ng, nok = gpu_time(normal, min(max(3, n // 4), 50), nw)
                        nbytes = hop_bytes(geo, B, dtype, reals)
                        sites = B * geo.volume // 2
                        row.update(hop_wall_s=hw, hop_gpu_s=hg, normal_wall_s=nw, normal_gpu_s=ng,
                                   enqueue_ok=hok and nok, hop_min_bytes=nbytes, hop_sites_per_s_gpu=sites / hg,
                                   hop_GBps_gpu=nbytes / hg / 1e9,
                                   hop_fraction_of_bandwidth=(nbytes / hg / 1e9 / bw) if bw else None,
                                   host_bound=hw > 1.15 * hg)
                        log(f"  {L:>2d}^4 B={B:<3d} {dname:<10s} {hv:<6s} hop wall {hw * 1e6:8.1f} gpu {hg * 1e6:8.1f} us"
                            f"  normal wall {nw * 1e6:8.1f} gpu {ng * 1e6:8.1f} us  {sites / hg:.3e} site/s"
                            f"  {row['hop_GBps_gpu']:7.1f} GB/s min-traffic"
                            + (f" ({row['hop_fraction_of_bandwidth']:.2f} of copy/axpy)" if bw else "")
                            + ("" if hok and nok else "  [host-limited enqueue]"))
                    except Exception as exc:  # noqa: BLE001
                        row["error"] = f"{type(exc).__name__}: {exc}"
                        log(f"  {L}^4 B={B} {dname} {hv}: ERROR {row['error']}")
                        traceback.print_exc()
                    rows.append(row)
                del op, x
                torch.cuda.empty_cache()
    return {"rows": rows}


def make_step(variant):
    if variant == "torch":
        return None
    if variant == "step":
        return fused_hmc.FusedCGStep(fused_hmc.load_md_backend("cuda"), torch.device("cuda"))
    from neoqcd.fermions import fused_cg
    return fused_cg.make_cg_step(variant, "cuda")


def la_passes(variant):
    """Field passes (reads + writes of a whole field) of the linear algebra of one iteration."""
    return {"torch": None, "step": 11, "iter": 11, "iter12": 11, "fused": 6, "fused12": 6, "fused_c3": 6,
            "fused12_c3": 6, "iter12_c3": 11}.get(variant)


def section_iteration(args, results):
    bw = (results.get("bandwidth") or {}).get("best_GBps")
    rows = []
    n = args.iters
    for L in args.lattices:
        for B in args.batches:
            U, geo, origin = links(args, L, B)
            for dname in args.dtypes:
                dtype = DTYPES[dname]
                op = make_op(U, geo, args.kappa, dtype)
                b = torch.randn(op.field_shape, dtype=dtype, device="cuda",
                                generator=torch.Generator(device="cuda").manual_seed(5))
                normal_w = wall_time(lambda: op.normal(b), 5)
                for variant in args.variants:
                    row = {"lattice": f"{L}^4", "batch": B, "dtype": dname, "variant": variant}
                    try:
                        step = make_step(variant)
                        if "12" in variant and not getattr(step, "uses_12_real_links", lambda o: True)(op):
                            row["note"] = "12-real links refused for these links (not SU(3)): full links used"

                        def solve(check):
                            return lean_cg(op.normal, b, tol=0.0, max_iter=n, check_every=check, step=step)

                        t10 = wall_time(lambda: solve(10), 1, trials=3)
                        tall = wall_time(lambda: solve(n), 1, trials=3)
                        res = solve(10)
                        row.update(wall_per_iter_check10_s=(t10 - normal_w) / n, wall_per_iter_check_once_s=(tall - normal_w) / n,
                                   final_true_residual_max=res.residual.max().item())
                        x = torch.zeros_like(b)
                        r, p = b.clone(), b.clone()
                        target = torch.zeros(B, dtype=_norm2(r).dtype, device="cuda")
                        its = torch.zeros(B, dtype=torch.long, device="cuda")
                        # a real CG sequence: |r|^2 and the flags carried from one call to the next
                        state = {"rr": _norm2(r), "conv": torch.zeros(B, dtype=torch.bool, device="cuda")}
                        if step is not None:
                            def one():
                                out = step(op.normal, x, r, p, state["rr"], target, state["conv"], its)
                                if out is None:
                                    raise RuntimeError(f"step {variant} declined the iteration")
                                state["rr"], state["conv"] = out

                            sw = wall_time(one, 20)
                            sg, ok = gpu_time(one, 20, sw)
                            row.update(step_wall_s=sw, step_gpu_s=sg, enqueue_ok=ok)
                            launches, names = count_launches(one)
                            row.update(launches_per_iter=launches, kernels=names)
                        syncs = count_syncs(lambda: solve(10))
                        row["syncs_per_solve"] = syncs
                        row["syncs_per_iter"] = syncs / n if isinstance(syncs, int) else syncs
                        passes = la_passes(variant)
                        if passes and "step_gpu_s" in row:
                            fb = field_bytes(geo, B, dtype)
                            row["la_field_passes"] = passes
                            row["field_bytes"] = fb
                        log(f"  {L:>2d}^4 B={B:<3d} {dname:<10s} {variant:<8s} iteration wall {row['wall_per_iter_check10_s'] * 1e6:8.1f} us"
                            f" (check once {row['wall_per_iter_check_once_s'] * 1e6:8.1f})"
                            + (f"  step wall {row['step_wall_s'] * 1e6:8.1f} gpu {row['step_gpu_s'] * 1e6:8.1f} us"
                               f"  launches {row.get('launches_per_iter')}" if "step_wall_s" in row else "")
                            + f"  syncs/iter {row['syncs_per_iter']}  res {row['final_true_residual_max']:.1e}")
                        del x, r, p
                    except Exception as exc:  # noqa: BLE001
                        row["error"] = f"{type(exc).__name__}: {exc}"
                        log(f"  {L}^4 B={B} {dname} {variant}: ERROR {row['error']}")
                        traceback.print_exc()
                    rows.append(row)
                del op, b
                torch.cuda.empty_cache()
    return {"rows": rows, "bandwidth_GBps": bw}


def parse_cell(args, cell):
    """A --traj-variants cell KERNEL[:FORCE_TOL[:SOLVER]] -> (kernel, force_tol, solver); the force
    tolerance defaults to --traj-force-tol, the solver to "cg" (main_hmc --solver: cg or rucg)."""
    parts = cell.split(":")
    if len(parts) > 3 or parts[0] not in VARIANTS[1:] or (len(parts) == 3 and parts[2] not in ("cg", "rucg")):
        raise SystemExit(f"--traj-variants: bad cell {cell!r} (KERNEL[:FORCE_TOL[:SOLVER]], kernel in "
                         f"{VARIANTS[1:]}, solver cg or rucg)")
    tol = float(parts[1]) if len(parts) > 1 and parts[1] else args.traj_force_tol
    return parts[0], tol, parts[2] if len(parts) == 3 else "cg"


def production(args, geo, cell):
    cg_kernel, force_tol, solver = parse_cell(args, cell)
    kw = {} if cg_kernel == "step" else {"cg_kernel": cg_kernel}
    if solver != "cg":
        kw["solver"] = solver
    ham = fused_hmc.FusedMDHamiltonian(
        args.beta, args.kappa, geo, n_gauge_substeps=4, md_kernels="all", md_target="cuda", md_strict=True,
        kernel="cuda", strict=True, link_layout="soa", solver_tol=1e-10, action_tol=1e-12, max_iter=5000,
        check_every=10, precision=args.traj_precision, inner_tol=1e-6, max_outer=30, on_unconverged="warn",
        force_guess="zero", force_tol=force_tol, **kw)
    hmc = fused_hmc.FusedHMC(geo, ham, tau=1.0, n_steps=10, target=ham.md_hmc_target(), strict=True)
    return ham, hmc


def per_lattice(values, i):
    """One value of --traj-repeats / --traj-rounds for the i-th lattice (one value: every lattice)."""
    return values[i] if len(values) > 1 else values[0]


def section_trajectory(args, results):
    out = []
    for i, L in enumerate(args.traj_lattices):
        U0, geo, origin = links(args, L, args.traj_batch)
        if origin.get("gaussian"):
            log(f"  {L}^4: no configuration, skipped")
            continue
        rounds, repeats = per_lattice(args.traj_rounds, i), per_lattice(args.traj_repeats, i)
        variants = {v: production(args, geo, v) for v in args.traj_variants}
        recs = {v: {"seconds": [], "loops": [], "dH": [], "acc": []} for v in variants}
        for rnd in range(rounds):
            for v, (ham, hmc) in variants.items():
                gen = torch.Generator(device="cuda").manual_seed(args.seed)
                U = U0.clone()
                U, _, _, _ = hmc.trajectory(U, gen)  # warm-up (same start and seed every round)
                for _ in range(repeats):
                    l0 = ham.fermion.stats["cg_loop_iterations"]
                    sync()
                    t0 = time.perf_counter()
                    U, acc, dH, _ = hmc.trajectory(U, gen)
                    sync()
                    recs[v]["seconds"].append(time.perf_counter() - t0)
                    recs[v]["loops"].append(ham.fermion.stats["cg_loop_iterations"] - l0)
                    recs[v]["dH"].append(dH.tolist())
                    recs[v]["acc"].append([bool(a) for a in acc.tolist()])
                log(f"  {L}^4 B={args.traj_batch} round {rnd} {v:<20s} s/traj "
                    + " ".join(f"{s:.3f}" for s in recs[v]["seconds"][-repeats:])
                    + f"  loops {recs[v]['loops'][-1]}")
        base = None
        rows = {}
        for v, rec in recs.items():
            s = rec["seconds"]
            kernel, tol, solver = parse_cell(args, v)
            dH = [d for traj in rec["dH"] for d in traj]
            acc = [a for traj in rec["acc"] for a in traj]
            steps = list(variants[v][0].fermion._cg_steps.values())
            row = {"lattice": f"{L}^4", "batch": args.traj_batch, "variant": v, "cg_kernel": kernel,
                   "force_tol": tol, "solver": solver, "origin": origin,
                   "seconds": s, "mean_s": statistics.mean(s), "std_s": statistics.pstdev(s), "min_s": min(s),
                   "max_s": max(s), "n": len(s), "loops_mean": statistics.mean(rec["loops"]), "dH": rec["dH"],
                   "accepted": rec["acc"], "acceptance": sum(acc) / len(acc),
                   "rms_dH": (sum(d * d for d in dH) / len(dH)) ** 0.5,
                   "kernel_own_calls": sum(getattr(st, "own_calls", st.calls) for st in steps)}
            if base is None:
                base = row
            # the reference at equal tolerance: the default kernel and solver at this force tolerance
            ref = next((r for r in rows.values() if r["cg_kernel"] == "step" and r["solver"] == "cg"
                        and r["force_tol"] == tol), base)
            pairs = [(a, b) for ta, tb in zip(rec["dH"], ref["dH"]) for a, b in zip(ta, tb)]
            flips = [a != b for ta, tb in zip(rec["acc"], ref["accepted"]) for a, b in zip(ta, tb)]
            row.update(speedup_vs_first=base["mean_s"] / row["mean_s"], reference=ref["variant"],
                       max_dH_diff_vs_ref=max(abs(a - b) for a, b in pairs),
                       median_dH_diff_vs_ref=statistics.median(abs(a - b) for a, b in pairs),
                       decisions_differing_vs_ref=sum(flips), decisions=len(flips))
            rows[v] = row
            out.append(row)
            log(f"  {L}^4 {v:<20s} {row['mean_s']:.3f} +- {row['std_s']:.3f} s/traj (min {row['min_s']:.3f}, max "
                f"{row['max_s']:.3f}, n {row['n']})  x{row['speedup_vs_first']:.3f}  loops {row['loops_mean']:.0f}"
                f"  acc {row['acceptance']:.3f} rms dH {row['rms_dH']:.3f}  vs {ref['variant']}: |ddH| max "
                f"{row['max_dH_diff_vs_ref']:.1e} median {row['median_dH_diff_vs_ref']:.1e}, decisions differing "
                f"{row['decisions_differing_vs_ref']}/{row['decisions']}  kernel calls {row['kernel_own_calls']}")
        del variants
        torch.cuda.empty_cache()
    return {"rows": out}


# ---- main ------------------------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config8", default=None, help="8^4 checkpoint (main_hmc run directory or prefix)")
    p.add_argument("--config16", default=None, help="16^4 checkpoint")
    p.add_argument("--out", required=True)
    p.add_argument("--sections", nargs="+", default=list(SECTIONS), choices=SECTIONS)
    p.add_argument("--lattices", nargs="+", type=int, default=[8, 16])
    p.add_argument("--batches", nargs="+", type=int, default=[1, 4, 16, 64])
    p.add_argument("--dtypes", nargs="+", default=["complex128", "complex64"], choices=list(DTYPES))
    p.add_argument("--hop-variants", nargs="+", default=["soa"])
    p.add_argument("--variants", nargs="+", default=["torch", "step"], choices=VARIANTS)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--kappa", type=float, default=0.153)
    p.add_argument("--beta", type=float, default=5.6)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--traj-lattices", nargs="+", type=int, default=[8, 16])
    p.add_argument("--traj-batch", type=int, default=16)
    p.add_argument("--traj-variants", nargs="+", default=["step"],
                   help="cells KERNEL[:FORCE_TOL[:SOLVER]], e.g. step iter12_c3:1e-5:rucg")
    p.add_argument("--traj-repeats", nargs="+", type=int, default=[3], help="one value, or one per --traj-lattices")
    p.add_argument("--traj-rounds", nargs="+", type=int, default=[2], help="one value, or one per --traj-lattices")
    p.add_argument("--traj-precision", default="mixed", choices=["double", "mixed"])
    p.add_argument("--traj-force-tol", type=float, default=1e-7)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    props = torch.cuda.get_device_properties(0)
    results = {"argv": sys.argv, "host": platform.node(), "torch": torch.__version__,
               "gpu": {"name": props.name, "memory_GB": props.total_memory / 1e9, "sms": props.multi_processor_count}}
    log(f"=== {props.name}, {props.multi_processor_count} SMs, {props.total_memory / 1e9:.1f} GB; torch {torch.__version__}")
    for name in args.sections:
        log(f"=== section {name} {time.strftime('%H:%M:%S')}")
        t0 = time.perf_counter()
        try:
            fn = {"bandwidth": lambda: section_bandwidth(args), "hop": lambda: section_hop(args, results),
                  "iteration": lambda: section_iteration(args, results),
                  "trajectory": lambda: section_trajectory(args, results)}[name]
            results[name] = fn()
        except Exception as exc:  # noqa: BLE001
            results[name] = {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
            log(f"=== section {name} FAILED: {results[name]['error']}")
            traceback.print_exc()
        results.setdefault("seconds", {})[name] = time.perf_counter() - t0
        with open(out / "results.json", "w") as handle:
            json.dump(results, handle, indent=1, default=str)
    log(f"=== done; results in {out / 'results.json'}")


if __name__ == "__main__":
    main()
