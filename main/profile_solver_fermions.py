"""Where the time of the N_f = 2 Wilson solves goes, and what each standard speed-up would buy.

Measurement script behind doc/fermions_solver_profile.md. It changes nothing in the package: the
production path (FusedHalfLatticeWilson with the CUDA hop, lean_cg with the fused CG step,
FusedMDHamiltonian / FusedHMC with --md-kernels all) is used as it is, and every alternative
(initial guesses, Hasenbusch with fused operators, Lanczos, deflation, Schwarz preconditioning) is
built here from the package's public pieces. The timing helper, the per-part trajectory
breakdown and the rough start come from main/bench_fermions.py.

Configuration: --config (a checkpoint of main_hmc.py, e.g. the thermalised w8f ensemble) with
--batch (the first B replicas) or --replicas, optionally tiled --tile times per direction (a
periodic repeat of the link tensor: 8^4 -> 16^4 with --tile 2); without --config the rough start
of bench_fermions on an L^4 lattice (--lattice).

Sections (--sections, default all; results in <out>/results.json, rewritten after every section;
a failing section is recorded with its traceback and the next one runs):
  hop        time of one fused hop and of the normal operator vs lattice and batch (rough links,
             --hop-lattices x --hop-batches, complex128 and complex64): output sites per second,
             effective bandwidth, and the launch floor (an in-place add on a one-element tensor);
  solve      one solve of M x = phi (phi = D_hat^dag eta, the heat-bath right-hand side) from zero
             at the force and the action tolerance: iterations, time; time per CG iteration
             (--fixed-iters iterations at tol 0, fused and torch linear algebra), per normal
             apply, per hop, and per fused CG linear-algebra step (A p given);
  traj       bench_fermions' trajectory breakdown (md all, double precision) from the
             configuration, then one instrumented trajectory: every solve (kind, iterations, time);
  chrono     one production trajectory in which every solve is preceded by probe solves from the
             initial guesses --guesses (zero; last = production; polyK = polynomial extrapolation
             through the last K solutions; mreK = minimal-residual extrapolation over the last K);
  tol        reversibility: for --rev-guesses x --tols (force-solve tolerance; action tolerance
             fixed), forward MD over tau, then backward from (U1, -P1) with the same phi: force
             iterations, dH, |dH - dH(ref)| (ref: first guess, first tolerance), max |U2 - U0|,
             max |P2 + P0|, H(U2, P2) - H(U0, P0);
  mixed      solves from zero, double vs mixed precision (--inner-tols) to the same tolerance, and
             the bench trajectory breakdown with --precision mixed (same start and seed);
  combo      the bench trajectory breakdown (same start and seed) for the production solver and for
             force solves from a zero guess at --combo-tols (double) and --combo-mixed-tols (mixed
             precision), plus mixed precision with the production guess: seconds and CG loop
             iterations per trajectory, dH difference to the production trajectory (--combo-native:
             the zero-guess variants through the term's force_guess / force_tol, with the freeze);
  hasenbusch force norms and zero-guess iterations for --kappa-heavy, then Hasenbusch HMC
             trajectories (FastHasenbuschHamiltonian with the fused hop, fused gauge force and
             update; nested levels, step counts from h_i |F_i| = h_0 |F_0| times --hb-ratio-scale)
             against the production integrator: dH and CG loop iterations per trajectory;
  hbfused    (not in the default list) fused Hasenbusch against the production trajectory in time:
             FusedMDHasenbuschHamiltonian with the fused hop and every MD kernel (fused CG step and
             force kernel for the ratio and heavy terms) at the explicit settings --hb-steps
             (kappa':ratio x heavy substeps x gauge substeps), and the production integrator, each
             from the configuration with the same seed: --hb-warmup untimed trajectories, then
             --hb-traj timed ones: seconds and CG loop iterations per trajectory, dH rms (error
             rms / sqrt(2N)), acceptance, and the time and loop gain at equal dH rms (dH rms ~ h^2:
             cost x sqrt(dH rms / dH rms of production)); with --hb-exact-traj > 0 also that many
             trajectories of the fused Hasenbusch (every kernel) and of the same Hamiltonian with
             the torch molecular dynamics (fused hop only) from the same start and seed, force
             solves from zero at --hb-exact-tol: max |dH difference|;
  deflation  Lanczos with full reorthogonalisation on M (--lanczos-steps), lowest Ritz values,
             condition number, CG bound and measured iterations with k Ritz vectors deflated
             (--deflation-k; Galerkin initial guess, and projected right-hand side);
  schwarz    flexible GCR on D_hat (and D_hat^dag) right-preconditioned by Schwarz cycles on
             Dirichlet blocks (--block, --sap-cycles, --sap-mr: multiplicative over the two block
             colours, minimal-residual block solves), the normal solve as two such solves, against
             CG: outer iterations, operator applications, final true residual of M x = phi.

Usage (Leonardo, debug QOS: job/debug_profile_solver_fermions.sh):
    python main/profile_solver_fermions.py --config CKPT --batch 16 --out output/profile/b16
    python main/profile_solver_fermions.py --config CKPT --batch 1 --tile 2 --out output/profile/t16
"""

import argparse
import csv
import json
import math
import platform
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "main"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import bench_fermions as bf  # noqa: E402
from neoqcd.fermions import fused_hmc  # noqa: E402
from neoqcd.fermions.algebra import unitarize  # noqa: E402
from neoqcd.fermions.fast import lean_cg, mixed_precision_cg, site_tables  # noqa: E402
from neoqcd.fermions.fast_terms import FastHasenbuschHamiltonian  # noqa: E402
from neoqcd.fermions.fused import FusedHalfLatticeWilson, FusedTwoFlavourWilson  # noqa: E402
from neoqcd.fermions.fused_hasenbusch import FusedMDHasenbuschHamiltonian  # noqa: E402
from neoqcd.fermions.hmc import Hamiltonian, random_momenta  # noqa: E402
from neoqcd.fermions.io import load_state  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402
from neoqcd.fermions.solver import _dot, _norm2  # noqa: E402

SECTIONS = ("hop", "solve", "traj", "chrono", "tol", "mixed", "combo", "hasenbusch", "deflation", "schwarz")
EXTRA_SECTIONS = ("hbfused",)  # run only when named in --sections


def log(*parts):
    print(*parts, flush=True)


def now(device):
    bf.synchronize(device)
    return time.perf_counter()


def stats_of(t):
    """mean / max / min of a (B,) tensor as floats."""
    t = t.detach().double()
    return {"mean": t.mean().item(), "max": t.max().item(), "min": t.min().item()}


def max_absdiff(a, b):
    """max |a - b| of two lists of floats, in double precision (torch.tensor(list) is float32)."""
    return (torch.tensor(a, dtype=torch.float64) - torch.tensor(b, dtype=torch.float64)).abs().max().item()


def bview(c, field):
    return c.view((-1,) + (1,) * (field.dim() - 1))


# ---- configuration -------------------------------------------------------------------------------
def load_links(args, device):
    """(U on device, geometry, origin dict): checkpoint replicas or a rough start, tiled --tile times."""
    if args.config:
        config = Path(args.config)
        if config.is_dir():  # a run directory holds <dir>/checkpoint.{pt,json} (as main_hmc --start-config)
            config = config / "checkpoint"
        U, meta, _ = load_state(config, device="cpu")
        g = meta["geometry"]
        geo = Geometry(g["D"], g["T"], g["L"], g["N"])
        replicas = ([int(x) for x in args.replicas.split(",")] if args.replicas
                    else list(range(args.batch)))
        if max(replicas) >= U.shape[0]:
            raise SystemExit(f"replicas {replicas} out of range for the checkpoint batch {U.shape[0]}")
        U = U[torch.tensor(replicas)]
        origin = {"config": str(args.config), "trajectory": meta.get("trajectory"), "replicas": replicas,
                  "beta": meta.get("beta"), "kappa": meta.get("kappa")}
        if meta.get("beta") != args.beta or meta.get("kappa") != args.kappa:
            log(f"NOTE: the configuration was generated at beta {meta.get('beta')}, kappa {meta.get('kappa')}; "
                f"profiling at beta {args.beta}, kappa {args.kappa}")
    else:
        geo = Geometry(4, args.lattice, args.lattice, 3)
        U = bf.rough_links(geo, args.batch, torch.Generator().manual_seed(args.seed), "cpu")
        origin = {"config": None, "rough_start": True, "lattice": args.lattice, "batch": args.batch}
    t = int(args.tile)
    if t > 1:
        # periodic repeat of the link tensor: a tiled configuration, exact for a profile (doc)
        U = U.repeat((1, 1) + (t,) * geo.D + (1, 1))
        geo = Geometry(geo.D, geo.T * t, geo.L * t, geo.N)
        origin["tile"] = t
    return U.to(device).contiguous(), geo, origin


def fused_op(U, kappa, geo, kernel):
    return FusedHalfLatticeWilson(U, kappa, geo, kernel=kernel, strict=True, link_layout="soa")


class Ctx:
    """Links, geometry, the production operator, the fused CG step and the right-hand side."""

    def __init__(self, args, device):
        self.args = args
        self.device = device
        self.U, self.geo, self.origin = load_links(args, device)
        self.B = self.U.shape[0]
        self.kernel = "cuda" if device.type == "cuda" else "cpu"
        self.op = fused_op(self.U, args.kappa, self.geo, self.kernel)
        self.step = fused_hmc.FusedCGStep(fused_hmc.load_md_backend(self.kernel, device), device)
        gen = torch.Generator(device=device).manual_seed(args.seed)
        eta = torch.randn(self.op.field_shape, dtype=torch.complex128, generator=gen, device=device)
        self.phi = self.op.apply_dagger(eta)

    def timed(self, fn, warmup=None, min_repeats=None):
        """(median, min) seconds per call (bench_fermions.time_calls: synchronised trials)."""
        t, t_min, _ = bf.time_calls(fn, self.device, self.args, warmup=warmup, min_repeats=min_repeats)
        return t, t_min

    def solve(self, b, tol, x0=None, op=None, step="default", info=None):
        step = self.step if step == "default" else step
        op = self.op if op is None else op
        return lean_cg(op.normal, b, x0=x0, tol=tol, max_iter=self.args.max_iter,
                       check_every=self.args.check_every, info=info, step=step)

    def free(self):
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def production(ctx, solver_tol=None, action_tol=None, precision="double", **force_options):
    """The production Hamiltonian and integrator (w8f settings, --md-kernels all); `force_options`
    (force_guess, force_tol, freeze) go to the fermion term."""
    a = ctx.args
    ham = fused_hmc.FusedMDHamiltonian(
        a.beta, a.kappa, ctx.geo, n_gauge_substeps=a.n_gauge_substeps, md_kernels="all", md_target=ctx.kernel,
        md_strict=True, kernel=ctx.kernel, strict=True,
        solver_tol=a.solver_tol if solver_tol is None else solver_tol,
        action_tol=a.action_tol if action_tol is None else action_tol,
        max_iter=a.max_iter, check_every=a.check_every, precision=precision, on_unconverged="warn", **force_options)
    hmc = fused_hmc.FusedHMC(ctx.geo, ham, tau=a.tau, n_steps=a.n_steps, target=ham.md_hmc_target(), strict=True)
    return ham, hmc


# ---- initial guesses -----------------------------------------------------------------------------
def mre_guess(op, b, basis):
    """Minimal-residual extrapolation (Brower et al., hep-lat/9509012): the x0 in span(basis) that
    minimises the M-norm of the error, from an orthonormalised basis (len(basis) applications of M)."""
    B = b.shape[0]
    V = torch.stack([v.reshape(B, -1) for v in basis], dim=-1)  # (B, n, k)
    Q, _ = torch.linalg.qr(V)
    k = Q.shape[-1]
    AQ = torch.stack([op.normal(Q[..., i].reshape(b.shape).contiguous()).reshape(B, -1) for i in range(k)], dim=-1)
    QH = Q.conj().transpose(1, 2)
    G = QH @ AQ
    G = 0.5 * (G + G.conj().transpose(1, 2))
    c = torch.linalg.solve(G, QH @ b.reshape(B, -1, 1))
    return (Q @ c).reshape(b.shape)


def make_guess(name, op, b, hist):
    """(x0 or None, applications of M spent on it) from the previous solutions `hist` (oldest first)."""
    if name == "zero" or not hist:
        return None, 0
    if name == "last":
        return hist[-1], 0
    if name.startswith("poly"):
        k = min(int(name[4:]), len(hist))
        x = torch.zeros_like(b)
        for i in range(1, k + 1):  # degree k - 1 through equally spaced points
            x.add_(hist[-i], alpha=float((-1) ** (i + 1) * math.comb(k, i)))
        return x, 0
    if name.startswith("mre"):
        k = min(int(name[3:]), len(hist))
        return mre_guess(op, b, hist[-k:]), k
    raise ValueError(f"unknown guess {name!r}")


class SolveRecorder:
    """Instance-level wrapper of a fermion term's `_solve` and `refresh` (restored by `restore`):
    records every solve, optionally replaces the initial guess of the solves of `kinds` (`strategy`;
    "last" leaves the production guess; the action solve keeps it by default) and runs probe solves
    from other guesses first (`probes`, not counted in the term's stats). The history of solutions
    is cleared at every refresh."""

    def __init__(self, term, ctx, strategy="last", probes=(), keep=8, kinds=("force",)):
        self.term, self.ctx, self.kinds = term, ctx, tuple(kinds)
        self.strategy, self.probes, self.keep = strategy, tuple(probes), keep
        self.history, self.records = [], []
        self._solve0, self._refresh0 = term._solve, term.refresh
        term._solve = self._solve
        term.refresh = self._refresh

    def restore(self):
        for name in ("_solve", "refresh"):
            self.term.__dict__.pop(name, None)

    def _refresh(self, U, generator=None):
        self.history = []
        return self._refresh0(U, generator)

    def _solve(self, op, tol):
        term, ctx = self.term, self.ctx
        kind = term._solve_kind or "solve"
        phi = term._phi_h
        probes = {}
        for name in self.probes:
            x0, applies = make_guess(name, op, phi, self.history)
            res = ctx.solve(phi, tol, x0=x0, op=op)
            probes[name] = dict(stats_of(res.iterations), guess_applies=applies)
        applies = 0
        if self.strategy != "last" and kind in self.kinds:
            x0, applies = make_guess(self.strategy, op, phi, self.history)
            term._X_h = x0
        loops0 = term.stats["cg_loop_iterations"]
        t0 = now(ctx.device)
        x = self._solve0(op, tol)
        t1 = now(ctx.device)
        self.records.append({"kind": kind, "tol": tol, "seconds": t1 - t0,
                             "loops": term.stats["cg_loop_iterations"] - loops0,
                             "iterations": stats_of(term.stats["last_iterations"]),
                             "residual": term.stats["last_residual"].max().item(),
                             "guess_applies": applies, "probes": probes})
        self.history.append(x)
        del self.history[:-self.keep]
        return x


# ---- sections ------------------------------------------------------------------------------------
def section_hop(ctx):
    a, dev = ctx.args, ctx.device
    tiny = torch.zeros(1, device=dev)
    floor, _ = ctx.timed(lambda: tiny.add_(1.0))
    out = {"launch_floor_s": floor, "rows": []}
    log(f"  launch floor {floor * 1e6:.1f} us")
    for lat in a.hop_lattices:
        geo = bf.parse_lattice(lat)
        for B in a.hop_batches:
            # Gaussian links: the hop does not use unitarity, and its cost does not depend on the values
            U = torch.randn(geo.link_shape(B), dtype=torch.complex128, device=dev)
            op = fused_op(U, a.kappa, geo, ctx.kernel)
            for dtype in (torch.complex128, torch.complex64):
                o = op if dtype == torch.complex128 else op.to(dtype)
                x = torch.randn(o.field_shape, dtype=dtype, device=dev)
                th, _ = ctx.timed(lambda: o.hop(x, 1))
                tn, _ = ctx.timed(lambda: o.normal(x))
                elt = 16 if dtype == torch.complex128 else 8
                S, N, D = geo.spin, geo.N, geo.D
                bytes_site = (2 * D * S * N + 2 * D * N * N + S * N) * elt  # neighbours, links, output
                half = geo.volume // 2 * B
                row = {"lattice": lat, "batch": B, "dtype": str(dtype).replace("torch.", ""), "hop_s": th,
                       "normal_s": tn, "hop_sites_per_s": half / th, "normal_site_updates_per_s": geo.volume * B / tn,
                       "hop_effective_GBps": bytes_site * half / th / 1e9, "hop_over_floor": th / floor}
                out["rows"].append(row)
                log(f"  {lat:>5s} B={B:<3d} {row['dtype']:<10s} hop {th * 1e6:9.1f} us  normal {tn * 1e6:9.1f} us  "
                    f"{row['hop_sites_per_s']:.3e} site/s  {row['hop_effective_GBps']:7.1f} GB/s")
                del o, x
            del op, U
            ctx.free()
    return out


def section_solve(ctx):
    a, op, phi, step = ctx.args, ctx.op, ctx.phi, ctx.step
    out = {}
    tn, _ = ctx.timed(lambda: op.normal(phi))
    ta, _ = ctx.timed(lambda: op.apply(phi))
    th, _ = ctx.timed(lambda: op.hop(phi, 1))
    out.update(normal_s=tn, apply_s=ta, hop_s=th)
    # the fused linear algebra of one CG iteration, with A p given (no operator)
    x, r, p = torch.zeros_like(phi), phi.clone(), phi.clone()
    Ap = op.normal(p)
    rr = _norm2(r)
    target = torch.zeros_like(rr)
    conv = torch.zeros(ctx.B, dtype=torch.bool, device=ctx.device)
    its = torch.zeros(ctx.B, dtype=torch.long, device=ctx.device)
    out["fused_la_step_s"], _ = ctx.timed(lambda: step(lambda q: Ap, x, r, p, rr, target, conv, its))
    del x, r, p, Ap
    n = a.fixed_iters
    for name, st in (("fused", step), ("torch_la", None)):
        t, _ = ctx.timed(lambda st=st: lean_cg(op.normal, phi, tol=0.0, max_iter=n, check_every=a.check_every,
                                               step=st), warmup=1, min_repeats=1)
        out[f"iteration_{name}_s"] = (t - tn) / n  # minus the final true-residual apply
    out["la_share_of_iteration"] = 1.0 - tn / out["iteration_fused_s"]
    for kind, tol in (("force", a.solver_tol), ("action", a.action_tol)):
        info = {}
        res = ctx.solve(phi, tol, info=info)
        t, t_min = ctx.timed(lambda tol=tol: ctx.solve(phi, tol), warmup=1, min_repeats=1)
        out[f"solve_{kind}"] = {"tol": tol, "seconds": t, "seconds_min": t_min, "loops": info["loop_iterations"],
                                "iterations": stats_of(res.iterations), "residual_max": res.residual.max().item()}
    sf = out["solve_force"]
    log(f"  normal {tn * 1e3:.3f} ms, apply {ta * 1e3:.3f} ms, hop {th * 1e3:.3f} ms; fused LA step "
        f"{out['fused_la_step_s'] * 1e3:.3f} ms; iteration fused {out['iteration_fused_s'] * 1e3:.3f} ms "
        f"(LA share {out['la_share_of_iteration']:.2f}), torch LA {out['iteration_torch_la_s'] * 1e3:.3f} ms")
    log(f"  force solve tol {sf['tol']:g}: {sf['loops']} loops, iterations {sf['iterations']}, {sf['seconds'] * 1e3:.1f} ms; "
        f"action tol {out['solve_action']['tol']:g}: {out['solve_action']['loops']} loops, "
        f"{out['solve_action']['seconds'] * 1e3:.1f} ms")
    return out


def bench_trajectory(ctx, variant, ham, hmc):
    """bench_fermions' trajectory rows (timed, then instrumented by parts) from ctx.U."""
    a = ctx.args
    bargs = SimpleNamespace(trajectory_repeats=a.traj_repeats, trajectory_warmup=1, seed=a.seed,
                            trajectory_tau=a.tau, trajectory_steps=a.n_steps,
                            trajectory_gauge_substeps=a.n_gauge_substeps, trials=a.trials, quiet=False)
    path = Path(a.out) / f"trajectory_{variant}.csv"
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=bf.CSV_FIELDS)
        writer.writeheader()
        bench = bf.Bench(bargs, ctx.device, writer, handle)
        ret = bench._trajectory_rows((ctx.geo, ctx.B, "complex128"), variant, ham, hmc, ctx.U, None)
    rows = [{k: r[k] for k in ("measurement", "variant", "seconds_per_call", "iterations", "notes")}
            for r in bench.rows]
    return {"seconds_per_traj": ret["total"], "dH_last": ret["dH"].tolist(), "rows": rows}


def run_instrumented(ctx, ham, hmc, strategy="last", probes=(), seed_offset=7):
    """One trajectory from ctx.U with every solve recorded (and probed)."""
    rec = SolveRecorder(ham.fermion, ctx, strategy=strategy, probes=probes)
    try:
        gen = torch.Generator(device=ctx.device).manual_seed(ctx.args.seed + seed_offset)
        t0 = now(ctx.device)
        _, _, dH, st = hmc.trajectory(ctx.U, gen)
        t1 = now(ctx.device)
    finally:
        rec.restore()
    return {"seconds": t1 - t0, "dH": dH.tolist(), "force_evals": st["force_evals"], "solves": rec.records}


def summarise_solves(records):
    force = [r for r in records if r["kind"] == "force"]
    action = [r for r in records if r["kind"] == "action"]
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")  # noqa: E731
    return {"n_force": len(force), "n_action": len(action),
            "force_loops_mean": mean([r["loops"] for r in force]),
            "force_loops_first": force[0]["loops"] if force else None,
            "force_loops_rest_mean": mean([r["loops"] for r in force[1:]]),
            "force_iterations_mean": mean([r["iterations"]["mean"] for r in force]),
            "action_loops": [r["loops"] for r in action],
            "loops_total": sum(r["loops"] for r in records),
            "solve_seconds_total": sum(r["seconds"] for r in records)}


def section_traj(ctx):
    ham, hmc = production(ctx)
    out = {"bench": bench_trajectory(ctx, "md_all", ham, hmc)}
    inst = run_instrumented(ctx, ham, hmc)
    inst["summary"] = summarise_solves(inst["solves"])
    inst["summary"]["solve_share"] = inst["summary"]["solve_seconds_total"] / inst["seconds"]
    out["instrumented"] = inst
    s = inst["summary"]
    log(f"  bench: {out['bench']['seconds_per_traj']:.3f} s/traj; instrumented {inst['seconds']:.3f} s, "
        f"{s['n_force']} force + {s['n_action']} action solves, force loops mean {s['force_loops_mean']:.1f} "
        f"(first {s['force_loops_first']}, rest {s['force_loops_rest_mean']:.1f}), action loops {s['action_loops']}, "
        f"solve share {s['solve_share']:.3f}")
    return out


def section_chrono(ctx):
    ham, hmc = production(ctx)
    inst = run_instrumented(ctx, ham, hmc, probes=ctx.args.guesses, seed_offset=7)
    force = [r for r in inst["solves"] if r["kind"] == "force"]
    table = {}
    for name in ctx.args.guesses:
        later = [r["probes"][name]["mean"] for r in force[1:]]
        mx = [r["probes"][name]["max"] for r in force[1:]]
        table[name] = {"force_iterations_mean": sum(later) / max(len(later), 1),
                       "force_iterations_max_mean": sum(mx) / max(len(mx), 1),
                       "guess_applies": force[-1]["probes"][name]["guess_applies"] if force else 0,
                       "per_solve": [r["probes"][name]["mean"] for r in force]}
    ref = table.get("zero", {}).get("force_iterations_mean")
    for name, row in table.items():
        row["reduction_vs_zero"] = (ref / row["force_iterations_mean"]) if ref and row["force_iterations_mean"] else None
        log(f"  guess {name:<6s} force iterations (solves 2..) {row['force_iterations_mean']:7.1f} "
            f"(max over batch {row['force_iterations_max_mean']:7.1f}), +{row['guess_applies']} applies, "
            f"reduction vs zero {row['reduction_vs_zero'] or float('nan'):.2f}")
    action = [r for r in inst["solves"] if r["kind"] == "action"]
    return {"table": table, "n_force": len(force), "action_probes": [r["probes"] for r in action],
            "dH": inst["dH"], "summary": summarise_solves(inst["solves"])}


#  [s0]->[s1]->[s1]->[s2]
#  the same chain, run backwards: does it come home?
def reversibility(ctx, guess, tol, seed):
    """Forward MD from (U0, P0), backward from (U1, -P1), same phi; numbers in the module doc."""
    a, dev, U0 = ctx.args, ctx.device, ctx.U
    ham, hmc = production(ctx, solver_tol=tol, action_tol=a.action_tol)
    rec = SolveRecorder(ham.fermion, ctx, strategy=guess)
    try:
        gen = torch.Generator(device=dev).manual_seed(seed)
        ham.refresh(U0, gen)
        P0 = random_momenta(U0.shape, generator=gen, dtype=U0.dtype, device=dev)
        t0 = now(dev)
        U1, P1, _ = hmc.integrate(U0, P0)
        t1 = now(dev)
        fwd = list(rec.records)
        dH = ham.energy_difference(U0, P0, unitarize(U1), P1)
        U2, P2, _ = hmc.integrate(U1, -P1)
        dU = (U2 - U0).abs().flatten(1).amax(1)
        dP = (P2 + P0).abs().flatten(1).amax(1)
        dH_rev = ham.energy_difference(U0, P0, U2, P2)
    finally:
        rec.restore()
    force = [r for r in fwd if r["kind"] == "force"]
    return {"guess": guess, "tol": tol, "md_seconds": t1 - t0, "force_solves": len(force),
            "force_loops": sum(r["loops"] for r in force),
            "force_iterations_mean": sum(r["iterations"]["mean"] for r in force) / max(len(force), 1),
            "guess_applies": sum(r["guess_applies"] for r in force),
            "dH": dH.tolist(), "dU_max": dU.max().item(), "dP_max": dP.max().item(),
            "dH_rev_absmax": dH_rev.abs().max().item(), "dH_rev": dH_rev.tolist()}


def section_tol(ctx):
    a = ctx.args
    rows, ref = [], None
    for guess in a.rev_guesses:
        for tol in a.tols:
            row = reversibility(ctx, guess, tol, a.seed + 3)
            dH = torch.tensor(row["dH"], dtype=torch.float64)
            if ref is None:
                ref = dH
                row["reference"] = True
            diff = (dH - ref).abs()
            row["dH_minus_ref_absmax"] = diff.max().item()
            row["dH_minus_ref_rms"] = diff.pow(2).mean().sqrt().item()
            rows.append(row)
            log(f"  guess {guess:<5s} tol {tol:7.0e}: force loops {row['force_loops']:6d} "
                f"(it/solve {row['force_iterations_mean']:6.1f}, +{row['guess_applies']} applies), "
                f"dH rms {dH.pow(2).mean().sqrt().item():.3e}, |dH-ref| max {row['dH_minus_ref_absmax']:.2e}, "
                f"max|U2-U0| {row['dU_max']:.2e}, max|dH_rev| {row['dH_rev_absmax']:.2e}")
            ctx.free()
    return {"rows": rows, "reference": {"guess": a.rev_guesses[0], "tol": a.tols[0]}}


def section_mixed(ctx):
    a, op, phi = ctx.args, ctx.op, ctx.phi
    op64 = op.to(torch.complex64)
    out = {"solves": []}
    for kind, tol in (("force", a.solver_tol), ("action", a.action_tol)):
        info = {}
        dbl = ctx.solve(phi, tol, info=info)
        t, _ = ctx.timed(lambda tol=tol: ctx.solve(phi, tol), warmup=1, min_repeats=1)
        row = {"kind": kind, "tol": tol, "variant": "double", "seconds": t, "loops": info["loop_iterations"],
               "residual_max": dbl.residual.max().item()}
        out["solves"].append(row)
        log(f"  {kind} tol {tol:g} double: {row['loops']} loops, {t * 1e3:.1f} ms, residual {row['residual_max']:.1e}")
        for itol in a.inner_tols:
            def mixed(tol=tol, itol=itol, info=None):
                return mixed_precision_cg(op, op64, phi, tol=tol, inner_tol=itol, max_iter=a.max_iter,
                                          check_every=a.check_every, info=info, step=ctx.step)
            info = {}
            mix = mixed(info=info)
            t, _ = ctx.timed(mixed, warmup=1, min_repeats=1)
            diff = ((mix.x - dbl.x).abs().max() / dbl.x.abs().max()).item()
            row = {"kind": kind, "tol": tol, "variant": f"mixed_inner{itol:g}", "inner_tol": itol, "seconds": t,
                   "loops_c64": info["loop_iterations"], "outer": info["outer"],
                   "double_applications": info["double_applications"], "residual_max": mix.residual.max().item(),
                   "rel_diff_vs_double": diff}
            out["solves"].append(row)
            log(f"  {kind} tol {tol:g} mixed inner {itol:g}: {row['loops_c64']} c64 loops, {row['outer']} outer, "
                f"{t * 1e3:.1f} ms, residual {row['residual_max']:.1e}, rel diff {diff:.1e}")
    ham_d, hmc_d = production(ctx)
    ham_m, hmc_m = production(ctx, precision="mixed")
    d = bench_trajectory(ctx, "md_all_double", ham_d, hmc_d)
    m = bench_trajectory(ctx, "md_all_mixed", ham_m, hmc_m)
    diff = max_absdiff(m["dH_last"], d["dH_last"])
    out["trajectory"] = {"double": d, "mixed": m, "dH_absdiff_max": diff}
    log(f"  trajectory double {d['seconds_per_traj']:.3f} s, mixed {m['seconds_per_traj']:.3f} s, "
        f"max |dH_mixed - dH_double| {diff:.1e}")
    return out


def section_combo(ctx):
    a = ctx.args
    variants = ([("double", a.solver_tol, "last")] + [("double", t, "zero") for t in a.combo_tols]
                + [("mixed", a.solver_tol, "last")] + [("mixed", t, "zero") for t in a.combo_mixed_tols])
    n_traj = 2 * (1 + a.traj_repeats)  # bench_fermions runs (1 warm-up + repeats) twice: timed, then by parts
    rows, base = [], None
    for prec, tol, guess in variants:
        native = a.combo_native and guess == "zero"
        if native:  # the term's own options (fermions.fast: force_guess, force_tol and the freeze)
            ham, hmc = production(ctx, precision=prec, force_guess="zero", force_tol=tol)
            rec = SolveRecorder(ham.fermion, ctx, strategy="last")  # records only
        else:
            ham, hmc = production(ctx, solver_tol=tol, precision=prec)
            rec = SolveRecorder(ham.fermion, ctx, strategy=guess)
        try:
            b = bench_trajectory(ctx, f"{prec}_{guess}_{tol:g}", ham, hmc)
        finally:
            rec.restore()
        share = [r for r in b["rows"] if r["variant"].endswith(":solve")]
        row = {"precision": prec, "tol": tol, "guess": guess, "native": native, "seconds_per_traj": b["seconds_per_traj"],
               "solve_note": share[0]["notes"] if share else None, "dH_last": b["dH_last"],
               "loops_per_traj": sum(r["loops"] for r in rec.records) / n_traj,
               "force_loops_per_traj": sum(r["loops"] for r in rec.records if r["kind"] == "force") / n_traj,
               "action_loops_per_traj": sum(r["loops"] for r in rec.records if r["kind"] == "action") / n_traj}
        if base is None:
            base = row
        row["speedup_vs_production"] = base["seconds_per_traj"] / row["seconds_per_traj"]
        row["dH_absdiff_vs_production"] = max_absdiff(row["dH_last"], base["dH_last"])
        rows.append(row)
        log(f"  {prec:<6s} {guess:<4s} tol {tol:7.0e}: {row['seconds_per_traj']:.3f} s/traj (x{row['speedup_vs_production']:.2f}), "
            f"loops/traj force {row['force_loops_per_traj']:.0f} + action {row['action_loops_per_traj']:.0f}, "
            f"max|dH - dH(production)| {row['dH_absdiff_vs_production']:.1e}")
        del ham, hmc
        ctx.free()
    return {"rows": rows}


def use_fused_operator(term, kernel):
    """Make a fast Hasenbusch term build FusedHalfLatticeWilson operators (instance attribute; the
    heavy operator is derived from it by `fast_terms._with_kappa`, the heavy term shares it)."""
    def operator(U):
        c = term._op_cache
        key = term._operator_key()
        if c is not None and c[0] is U and c[1] == U._version and term._same_key(c[2], key):
            return c[3]
        op = FusedHalfLatticeWilson(U, term.kappa, term.geometry, term.time_sign, kernel=kernel, strict=True,
                                    link_layout="soa")
        op._low = None
        term._op_cache = (U, U._version, key, op)
        return op
    term.operator = operator


def hasenbusch(ctx, kappa_heavy, n_ratio, n_heavy_sub, n_gauge_sub):
    a = ctx.args
    ham = FastHasenbuschHamiltonian(a.beta, a.kappa, kappa_heavy, ctx.geo, n_ratio_substeps=1,
                                    n_heavy_substeps=n_heavy_sub, n_gauge_substeps=n_gauge_sub, layout="nested",
                                    solver_tol=a.solver_tol, action_tol=a.action_tol, max_iter=a.max_iter,
                                    check_every=a.check_every, on_unconverged="warn")
    use_fused_operator(ham.ratio, ctx.kernel)
    gauge = fused_hmc.FusedWilsonGaugeAction(a.beta, ctx.geo, target=ctx.kernel, strict=True)
    ham.gauge = gauge
    terms = {"ratio": ham.ratio, "heavy": ham.heavy, "gauge": gauge}
    Hamiltonian.__init__(ham, [([terms[n] for n in names], s) for names, s in ham.layout])
    hmc = fused_hmc.FusedHMC(ctx.geo, ham, tau=a.tau, n_steps=n_ratio, target=ctx.kernel, strict=True)
    return ham, hmc


def force_norm(F):
    """(rms over links, mean over the batch of the max over links) of |F| = sqrt(tr F^2)."""
    per = F.abs().pow(2).sum(dim=(-1, -2)).sqrt().flatten(1)
    return per.pow(2).mean(1).sqrt().mean().item(), per.amax(1).mean().item()


def run_hmc(ctx, ham, hmc, terms, n_traj, seed):
    gen = torch.Generator(device=ctx.device).manual_seed(seed)
    for t in terms.values():
        t.reset_stats()
    U, dHs = ctx.U, []
    t0 = now(ctx.device)
    for _ in range(n_traj):
        U, _, dH, _ = hmc.trajectory(U, gen)
        dHs.append(dH)
    t1 = now(ctx.device)
    dH = torch.cat(dHs).double()
    loops = {k: t.stats["cg_loop_iterations"] / n_traj for k, t in terms.items()}
    return {"n_traj": n_traj, "seconds_per_traj": (t1 - t0) / n_traj, "dH_rms": dH.pow(2).mean().sqrt().item(),
            "exp_minus_dH": torch.exp(-dH).mean().item(),
            "acceptance": torch.clamp(torch.exp(-dH), max=1.0).mean().item(),
            "loops_per_traj": loops, "loops_total_per_traj": sum(loops.values()),
            "solves_per_traj": {k: t.stats["solves"] / n_traj for k, t in terms.items()}, "dH": dH.tolist()}


def section_hasenbusch(ctx):
    a, dev, U = ctx.args, ctx.device, ctx.U
    out = {"kappa_heavy": {}}
    # single-term reference: force norm and zero-guess iterations at kappa
    single = FusedTwoFlavourWilson(a.kappa, ctx.geo, kernel=ctx.kernel, strict=True, solver_tol=a.solver_tol,
                                   action_tol=a.action_tol, max_iter=a.max_iter, check_every=a.check_every)
    gen = torch.Generator(device=dev).manual_seed(a.seed + 11)
    single.refresh(U, gen)
    F0 = single.force(U)
    f0_rms, f0_max = force_norm(F0)
    gauge = fused_hmc.FusedWilsonGaugeAction(a.beta, ctx.geo, target=ctx.kernel, strict=True)
    fg_rms, fg_max = force_norm(gauge.force(U))
    out["single"] = {"force_rms": f0_rms, "force_max": f0_max, "iterations": stats_of(single.stats["last_iterations"]),
                     "loops": single.stats["cg_loop_iterations"]}
    out["gauge"] = {"force_rms": fg_rms, "force_max": fg_max}
    log(f"  single kappa {a.kappa}: |F| rms {f0_rms:.4f} max {f0_max:.4f}, zero-guess iterations "
        f"{out['single']['iterations']['mean']:.1f}; gauge |F| rms {fg_rms:.4f} max {fg_max:.4f}")
    del F0, single
    for kh in a.kappa_heavy:
        ham, _ = hasenbusch(ctx, kh, 1, 1, 1)
        gen = torch.Generator(device=dev).manual_seed(a.seed + 11)
        ham.refresh(U, gen)
        refresh_it = stats_of(ham.ratio.stats["last_iterations"])
        fr = force_norm(ham.ratio.force(U))
        ratio_it = stats_of(ham.ratio.stats["last_iterations"])
        fh = force_norm(ham.heavy.force(U))
        heavy_it = stats_of(ham.heavy.stats["last_iterations"])
        row = {"ratio_force_rms": fr[0], "ratio_force_max": fr[1], "heavy_force_rms": fh[0], "heavy_force_max": fh[1],
               "ratio_iterations": ratio_it, "heavy_iterations": heavy_it, "refresh_heavy_iterations": refresh_it,
               "hmc": []}
        log(f"  kappa' {kh}: |F_ratio| rms {fr[0]:.4f} max {fr[1]:.4f}, |F_heavy| rms {fh[0]:.4f} max {fh[1]:.4f}; "
            f"iterations ratio {ratio_it['mean']:.1f}, heavy {heavy_it['mean']:.1f}, heavy refresh {refresh_it['mean']:.1f}")
        del ham
        for scale in (a.hb_ratio_scale if a.hb_traj > 0 else []):
            n_r = max(1, math.ceil(scale * a.n_steps * fr[0] / f0_rms))
            n_h_total = max(n_r, math.ceil(a.n_steps * fh[0] / f0_rms))
            n_hs = math.ceil(n_h_total / n_r)
            n_gs = max(1, math.ceil(a.n_steps * a.n_gauge_substeps / (n_r * n_hs)))
            ham, hmc = hasenbusch(ctx, kh, n_r, n_hs, n_gs)
            res = run_hmc(ctx, ham, hmc, {"ratio": ham.ratio, "heavy": ham.heavy}, a.hb_traj, a.seed + 13)
            res.update(scale=scale, n_ratio=n_r, n_heavy_substeps=n_hs, n_gauge_substeps=n_gs)
            row["hmc"].append(res)
            log(f"    steps ratio {n_r} x heavy {n_hs} x gauge {n_gs}: dH rms {res['dH_rms']:.3f}, "
                f"<e^-dH> {res['exp_minus_dH']:.3f}, loops/traj ratio {res['loops_per_traj']['ratio']:.0f} + heavy "
                f"{res['loops_per_traj']['heavy']:.0f} = {res['loops_total_per_traj']:.0f}, {res['seconds_per_traj']:.2f} s/traj")
            del ham, hmc
            ctx.free()
        out["kappa_heavy"][str(kh)] = row
    if a.hb_traj > 0:
        ham, hmc = production(ctx)
        res = run_hmc(ctx, ham, hmc, {"light": ham.fermion}, a.hb_traj, a.seed + 13)
        res.update(n_steps=a.n_steps, n_gauge_substeps=a.n_gauge_substeps)
        out["production_hmc"] = res
        log(f"  production {a.n_steps} x {a.n_gauge_substeps}: dH rms {res['dH_rms']:.3f}, <e^-dH> "
            f"{res['exp_minus_dH']:.3f}, loops/traj {res['loops_total_per_traj']:.0f}, {res['seconds_per_traj']:.2f} s/traj")
    return out


def parse_hb_steps(specs):
    """--hb-steps entries "kappa':R x H x G" (e.g. "0.14:4x2x5") -> [(kappa', R, H, G)]."""
    out = []
    for spec in specs:
        try:
            kh, steps = spec.split(":")
            n_r, n_h, n_g = (int(x) for x in steps.lower().split("x"))
            out.append((float(kh), n_r, n_h, n_g))
        except ValueError:
            raise ValueError(f"--hb-steps entry {spec!r}: expected kappa':RxHxG, e.g. 0.14:4x2x5") from None
        if min(n_r, n_h, n_g) < 1 or not 0 < out[-1][0] < 1:
            raise ValueError(f"--hb-steps entry {spec!r}: step counts >= 1 and 0 < kappa' < 1")
    return out


def fused_hasenbusch(ctx, kappa_heavy, n_ratio, n_heavy_sub, n_gauge_sub, md_kernels="all", **solver):
    """FusedMDHasenbuschHamiltonian (nested levels, fused hop, the MD kernels `md_kernels`) and its
    FusedHMC: the fused counterpart of `hasenbusch` (same levels and step counts)."""
    a = ctx.args
    kw = dict(solver_tol=a.solver_tol, action_tol=a.action_tol, max_iter=a.max_iter, check_every=a.check_every,
              on_unconverged="warn")
    kw.update(solver)
    ham = FusedMDHasenbuschHamiltonian(a.beta, a.kappa, kappa_heavy, ctx.geo, n_ratio_substeps=1,
                                       n_heavy_substeps=n_heavy_sub, n_gauge_substeps=n_gauge_sub, layout="nested",
                                       md_kernels=md_kernels, md_target=ctx.kernel, md_strict=True, kernel=ctx.kernel,
                                       strict=True, link_layout="soa", **kw)
    target = ham.md_hmc_target()
    hmc = fused_hmc.FusedHMC(ctx.geo, ham, tau=a.tau, n_steps=n_ratio, target=target, strict=target is not None)
    return ham, hmc


def equal_dh_gain(ref, row):
    """(time gain, loop gain, error of either) of `row` against `ref` at the dH rms of `ref`:
    cost x sqrt(dH_rms / dH_rms_ref) (dH rms ~ h^2), error from the dH rms errors only."""
    scale = math.sqrt(row["dH_rms"] / ref["dH_rms"])
    rel = 0.5 * math.hypot(row["dH_rms_err"] / row["dH_rms"], ref["dH_rms_err"] / ref["dH_rms"])
    t_gain = ref["seconds_per_traj"] / (row["seconds_per_traj"] * scale)
    l_gain = ref["loops_total_per_traj"] / (row["loops_total_per_traj"] * scale)
    return t_gain, l_gain, rel * t_gain, rel * l_gain


def section_hbfused(ctx):
    a = ctx.args
    out = {"n_traj": a.hb_traj, "warmup": a.hb_warmup, "rows": []}

    def measure(label, ham, hmc, terms, extra):
        if a.hb_warmup > 0:  # kernel loads, allocator growth: not timed
            run_hmc(ctx, ham, hmc, terms, a.hb_warmup, a.seed + 29)
        res = run_hmc(ctx, ham, hmc, terms, a.hb_traj, a.seed + 13)
        n = len(res["dH"])
        acc = [min(1.0, math.exp(-d)) for d in res["dH"]]
        acc_mean = sum(acc) / n
        res.update(extra, label=label, dH_rms_err=res["dH_rms"] / math.sqrt(2 * n), n_samples=n,
                   acceptance_err=math.sqrt(sum((x - acc_mean) ** 2 for x in acc) / max(1, n - 1) / n),
                   ms_per_loop=1e3 * res["seconds_per_traj"] / max(1.0, res["loops_total_per_traj"]),
                   kicks=dict(hmc.last_counts or {}))
        return res

    ham, hmc = production(ctx)
    prod = measure("production", ham, hmc, {"light": ham.fermion},
                   {"kappa_heavy": None, "steps": f"{a.n_steps}x{a.n_gauge_substeps}"})
    out["rows"].append(prod)
    log(f"  production {a.n_steps} x {a.n_gauge_substeps}: {prod['seconds_per_traj']:.3f} s/traj, "
        f"{prod['loops_total_per_traj']:.0f} loops/traj ({prod['ms_per_loop']:.3f} ms/loop), dH rms "
        f"{prod['dH_rms']:.3f}({prod['dH_rms_err']:.3f}), acceptance {prod['acceptance']:.3f}({prod['acceptance_err']:.3f})")
    del ham, hmc
    ctx.free()
    #    (o<
    #    //\     same start, same seed: one waddle per setting
    #    V_/_
    for kh, n_r, n_h, n_g in parse_hb_steps(a.hb_steps):
        ham, hmc = fused_hasenbusch(ctx, kh, n_r, n_h, n_g)
        row = measure("fused_hasenbusch", ham, hmc, {"ratio": ham.ratio, "heavy": ham.heavy},
                      {"kappa_heavy": kh, "steps": f"{n_r}x{n_h}x{n_g}"})
        # read after the run: the paths of the last calls, and the iterations through FusedCGStep
        # (cg_kernel_used alone says "torch" when the last solve converged before its first iteration)
        row["paths"] = {"ratio_force": ham.ratio.force_kernel_used, "heavy_force": ham.heavy.force_kernel_used,
                        "gauge_force": ham.gauge.kernel_used, "update": hmc.kernel_used,
                        "ratio_cg_step_calls": sum(s.calls for s in ham.ratio._cg_steps.values()),
                        "heavy_cg_step_calls": sum(s.calls for s in ham.heavy._cg_steps.values())}
        t_gain, l_gain, t_err, l_err = equal_dh_gain(prod, row)
        row.update(time_gain_equal_dH=t_gain, time_gain_equal_dH_err=t_err, loop_gain_equal_dH=l_gain,
                   loop_gain_equal_dH_err=l_err, raw_time_ratio=prod["seconds_per_traj"] / row["seconds_per_traj"])
        out["rows"].append(row)
        log(f"  fused Hasenbusch kappa' {kh}, {n_r} x {n_h} x {n_g}: {row['seconds_per_traj']:.3f} s/traj, loops/traj "
            f"ratio {row['loops_per_traj']['ratio']:.0f} + heavy {row['loops_per_traj']['heavy']:.0f} = "
            f"{row['loops_total_per_traj']:.0f} ({row['ms_per_loop']:.3f} ms/loop), dH rms {row['dH_rms']:.3f}"
            f"({row['dH_rms_err']:.3f}), acceptance {row['acceptance']:.3f}({row['acceptance_err']:.3f}); at equal dH: "
            f"time x{t_gain:.2f}({t_err:.2f}), loops x{l_gain:.2f}({l_err:.2f}); paths {row['paths']}")
        del ham, hmc
        ctx.free()
    if a.hb_exact_traj > 0:
        kh, n_r, n_h, n_g = parse_hb_steps(a.hb_steps)[0]
        tol = dict(solver_tol=a.hb_exact_tol, action_tol=a.hb_exact_tol, reuse_guess=False)
        dHs = {}
        for md in ("all", "none"):
            ham, hmc = fused_hasenbusch(ctx, kh, n_r, n_h, n_g, md_kernels=md, **tol)
            dHs[md] = run_hmc(ctx, ham, hmc, {"ratio": ham.ratio, "heavy": ham.heavy}, a.hb_exact_traj,
                              a.seed + 31)["dH"]
            del ham, hmc
            ctx.free()
        out["exactness"] = {"kappa_heavy": kh, "steps": f"{n_r}x{n_h}x{n_g}", "tol": a.hb_exact_tol,
                            "n_traj": a.hb_exact_traj, "dH_all": dHs["all"], "dH_none": dHs["none"],
                            "max_abs_dH_diff": max_absdiff(dHs["all"], dHs["none"])}
        log(f"  exactness kappa' {kh}: max |dH(all kernels) - dH(torch MD)| = {out['exactness']['max_abs_dH_diff']:.1e} "
            f"over {len(dHs['all'])} samples (force and action tol {a.hb_exact_tol:g}, zero guess)")
    return out


#   @_'-'   Lanczos with full reorthogonalisation:
#           O(m^2 n) on purpose, every vector kept
def lanczos(apply, shape, m, gen, device):
    """m Lanczos steps on the hermitian operator `apply` (batched, full reorthogonalisation, twice):
    Ritz values (B, m) ascending, Ritz coefficients (B, m, m), basis (B, m, n), residual estimates
    |beta_m s_{m, i}| (B, m)."""
    B = shape[0]
    n = math.prod(shape[1:])
    Q = torch.empty((B, m + 1, n), dtype=torch.complex128, device=device)
    q = torch.randn((B, n), dtype=torch.complex128, generator=gen, device=device)
    Q[:, 0] = q / _norm2(q).sqrt().unsqueeze(1)
    alpha = torch.zeros((B, m), dtype=torch.float64, device=device)
    beta = torch.zeros((B, m), dtype=torch.float64, device=device)
    for j in range(m):
        w = apply(Q[:, j].reshape(shape)).reshape(B, n)
        a = (Q[:, j].conj() * w).real.sum(1)
        w = w - a.unsqueeze(1) * Q[:, j]
        if j > 0:
            w = w - beta[:, j - 1].unsqueeze(1) * Q[:, j - 1]
        Qj = Q[:, :j + 1]
        for _ in range(2):
            c = torch.einsum("bjn,bn->bj", Qj, w.conj()).conj()
            w = w - torch.einsum("bj,bjn->bn", c, Qj)
        nb = _norm2(w).sqrt()
        alpha[:, j], beta[:, j] = a, nb
        Q[:, j + 1] = w / nb.unsqueeze(1)
    T = torch.diag_embed(alpha) + torch.diag_embed(beta[:, :m - 1], 1) + torch.diag_embed(beta[:, :m - 1], -1)
    theta, S = torch.linalg.eigh(T)
    resid = (beta[:, m - 1].unsqueeze(1) * S[:, m - 1, :]).abs()
    return theta, S, Q[:, :m], resid


def cg_bound(kappa, tol):
    """CG iterations from the bound 2 ((sqrt k - 1) / (sqrt k + 1))^n <= tol: ~ sqrt(k)/2 ln(2/tol)."""
    s = math.sqrt(kappa)
    return math.log(tol / 2.0) / math.log((s - 1.0) / (s + 1.0))


def section_deflation(ctx):
    a, op, phi, dev = ctx.args, ctx.op, ctx.phi, ctx.device
    m = a.lanczos_steps
    gen = torch.Generator(device=dev).manual_seed(a.seed + 17)
    t0 = now(dev)
    theta, S, Qm, resid = lanczos(op.normal, phi.shape, m, gen, dev)
    t1 = now(dev)
    kmax = max([k for k in a.deflation_k if k <= m // 4] + [0])
    nlow = max(kmax + 1, 20)
    rel = resid / theta.abs()
    out = {"lanczos_steps": m, "lanczos_seconds": t1 - t0,
           "lowest": theta[:, :nlow].mean(0).tolist(), "lowest_per_sample": theta[:, :nlow].tolist(),
           "lowest_rel_residual_max": rel[:, :nlow].amax(0).tolist(),
           "lambda_max": theta[:, -1].mean().item(), "lambda_min": theta[:, 0].mean().item(),
           "converged_1e-4": int((rel[:, :nlow] < 1e-4).all(0).sum().item())}
    out["condition"] = (theta[:, -1] / theta[:, 0]).mean().item()
    log(f"  Lanczos {m} steps {t1 - t0:.1f} s: lambda_min {out['lambda_min']:.4e}, lambda_max {out['lambda_max']:.4f}, "
        f"condition {out['condition']:.0f}; lowest {', '.join(f'{x:.3e}' for x in out['lowest'][:8])} ...; "
        f"{out['converged_1e-4']} of {nlow} with rel. residual < 1e-4")
    Y = torch.einsum("bjn,bjk->bkn", Qm, S[:, :, :kmax].to(torch.complex128)) if kmax > 0 else None
    del Qm, S
    ctx.free()
    B = phi.shape[0]
    b = phi.reshape(B, -1)
    if Y is not None:  # self-check: true residuals |M y - theta y| / theta of the lowest Ritz pairs
        chk = []
        for i in range(min(kmax, 8)):
            y = Y[:, i]
            r = op.normal(y.reshape(phi.shape)).reshape(B, -1) - theta[:, i].unsqueeze(1).to(y.dtype) * y
            chk.append((_norm2(r).sqrt() / theta[:, i]).max().item())
        out["true_rel_residual_lowest"] = chk
        log(f"  true relative residuals of the lowest Ritz pairs: {', '.join(f'{x:.1e}' for x in chk)}")
    rows = []
    base = None
    for k in sorted(set(a.deflation_k)):
        if k > kmax:
            continue
        kappa_k = (theta[:, -1] / theta[:, k]).mean().item()
        row = {"k": k, "lambda_k+1": theta[:, k].mean().item(), "condition": kappa_k,
               "cg_bound": cg_bound(kappa_k, a.solver_tol)}
        if k == 0:
            res = ctx.solve(phi, a.solver_tol)
            row["measured_zero_guess"] = stats_of(res.iterations)
            base = row
        else:
            Yk = Y[:, :k]
            proj = torch.einsum("bkn,bn->bk", Yk.conj(), b)
            x0 = torch.einsum("bk,bkn->bn", proj / theta[:, :k].to(torch.complex128), Yk).reshape(phi.shape)
            row["measured_galerkin_guess"] = stats_of(ctx.solve(phi, a.solver_tol, x0=x0).iterations)
            bp = (b - torch.einsum("bk,bkn->bn", proj, Yk)).reshape(phi.shape)
            row["measured_projected_rhs"] = stats_of(ctx.solve(bp, a.solver_tol).iterations)
        if base is not None:
            row["predicted_from_bound_ratio"] = (base["measured_zero_guess"]["mean"]
                                                 * math.sqrt(theta[:, 0].mean().item() / row["lambda_k+1"]))
        rows.append(row)
        log(f"  k={k:3d}: lambda_k+1 {row['lambda_k+1']:.3e}, condition {kappa_k:8.0f}, CG bound {row['cg_bound']:7.0f}, "
            f"predicted {row.get('predicted_from_bound_ratio', float('nan')):6.1f}, measured "
            + (f"{row['measured_zero_guess']['mean']:.1f}" if k == 0 else
               f"Galerkin {row['measured_galerkin_guess']['mean']:.1f}, projected {row['measured_projected_rhs']['mean']:.1f}"))
    out["rows"] = rows
    return out


# ---- Schwarz (Dirichlet blocks) ------------------------------------------------------------------
def block_setup(ctx, block):
    """Operator with the links that leave a block of extent `block` set to zero (Dirichlet blocks),
    block index of every even site, number of blocks, and the masks of the two block colours."""
    geo, U, dev = ctx.geo, ctx.U, ctx.device
    D = geo.D
    if any(n % (2 * block) for n in geo.lattice):
        raise ValueError(f"lattice {geo.lattice} not divisible into an even number of blocks of {block}")
    coords = torch.stack(torch.meshgrid(*[torch.arange(n) for n in geo.lattice], indexing="ij"), -1).reshape(-1, D)
    Ub = U.clone()
    for mu in range(D):
        keep = (coords[:, mu] % block != block - 1).to(torch.float64).reshape(geo.lattice)
        Ub[:, mu] *= keep.to(dev).view(geo.lattice + (1, 1))
    opb = fused_op(Ub, ctx.args.kappa, geo, ctx.kernel)
    c = coords[site_tables(geo)["sites"][0]] // block  # block coordinates of the even sites
    nper = [n // block for n in geo.lattice]
    bid = torch.zeros(c.shape[0], dtype=torch.long)
    for mu in range(D):
        bid = bid * nper[mu] + c[:, mu]
    colour = c.sum(1) % 2
    masks = [(colour == k).to(torch.float64).view(1, -1, 1, 1).to(dev) for k in (0, 1)]
    return opb, bid.to(dev), math.prod(nper), masks


def block_sum(s, bid, nb):
    return torch.zeros((s.shape[0], nb), dtype=s.dtype, device=s.device).index_add_(1, bid, s)


def mr_blocks(apply_b, r, nmr, bid, nb):
    """nmr minimal-residual steps on every block at once (per-block coefficients)."""
    B, V2 = r.shape[:2]
    x = torch.zeros_like(r)
    for _ in range(nmr):
        Ar = apply_b(r)
        num = block_sum((Ar.conj() * r).sum((2, 3)), bid, nb)
        den = block_sum((Ar.conj() * Ar).real.sum((2, 3)), bid, nb)
        ok = den > 0
        om = torch.where(ok, num / torch.where(ok, den, torch.ones_like(den)), torch.zeros_like(num))
        w = om[:, bid].view(B, V2, 1, 1)
        x = x + w * r
        r = r - w * Ar
    return x


def fgcr(apply, precond, b, tol, max_iter, nkv):
    """Flexible GCR for apply(x) = b (per-sample coefficients, restart after nkv directions)."""
    x, r = torch.zeros_like(b), b.clone()
    target = tol ** 2 * _norm2(b)
    Z, W, WW = [], [], []
    n = 0
    while n < max_iter:
        z = precond(r)
        w = apply(z)
        for zj, wj, wwj in zip(Z, W, WW):
            beta = _dot(wj, w) / wwj
            z = z - bview(beta, z) * zj
            w = w - bview(beta, w) * wj
        ww = _norm2(w)
        ww = torch.where(ww > 0, ww, torch.ones_like(ww)).to(b.dtype)
        alpha = _dot(w, r) / ww
        x = x + bview(alpha, x) * z
        r = r - bview(alpha, r) * w
        Z.append(z)
        W.append(w)
        WW.append(ww)
        n += 1
        if bool((_norm2(r) <= target).all()):
            break
        if len(Z) >= nkv:
            r = b - apply(x)
            Z, W, WW = [], [], []
    return x, n


def section_schwarz(ctx):
    a, op, phi, dev = ctx.args, ctx.op, ctx.phi, ctx.device
    opb, bid, nb, masks = block_setup(ctx, a.block)
    out = {"block": a.block, "n_blocks": nb, "rows": []}
    info = {}
    ref = ctx.solve(phi, a.solver_tol, info=info)
    out["cg"] = {"loops": info["loop_iterations"], "iterations": stats_of(ref.iterations),
                 "D_hat_applications": 2 * info["loop_iterations"]}
    for ncy in a.sap_cycles:
        count = {"full": 0, "block": 0}

        def full(v, dagger):
            count["full"] += 1
            return op.apply(v, dagger)

        def blk(v, dagger):
            count["block"] += 1
            return opb.apply(v, dagger)

        def sap(r, dagger):
            x = torch.zeros_like(r)
            res = r
            for cy in range(ncy):
                for ic, mask in enumerate(masks):
                    x = x + mr_blocks(lambda v: blk(v, dagger), res * mask, a.sap_mr, bid, nb)
                    if not (cy == ncy - 1 and ic == len(masks) - 1):
                        res = r - full(x, dagger)
            return x

        t0 = now(dev)
        y, n1 = fgcr(lambda v: full(v, True), lambda r: sap(r, True), phi, a.solver_tol / 10, a.gcr_max_iter,
                     a.gcr_nkv)
        x, n2 = fgcr(lambda v: full(v, False), lambda r: sap(r, False), y, a.solver_tol / 10, a.gcr_max_iter,
                     a.gcr_nkv)
        t1 = now(dev)
        r = phi - op.normal(x)
        resid = (_norm2(r) / _norm2(phi)).sqrt()
        diff = ((x - ref.x).abs().max() / ref.x.abs().max()).item()
        row = {"sap_cycles": ncy, "sap_mr": a.sap_mr, "outer_dagger": n1, "outer": n2, "full_applications": count["full"],
               "block_applications": count["block"], "seconds": t1 - t0, "residual_max": resid.max().item(),
               "rel_diff_vs_cg": diff}
        out["rows"].append(row)
        log(f"  SAP {ncy} cycles x {a.sap_mr} MR, blocks {a.block}^4: FGCR outer {n1} + {n2}, D_hat applications "
            f"{count['full']} full + {count['block']} block (CG: {out['cg']['D_hat_applications']}), "
            f"{t1 - t0:.2f} s, residual {row['residual_max']:.1e}")
        ctx.free()
    return out


SECTION_FUNCS = {"hop": section_hop, "solve": section_solve, "traj": section_traj, "chrono": section_chrono,
                 "tol": section_tol, "mixed": section_mixed, "combo": section_combo, "hasenbusch": section_hasenbusch,
                 "hbfused": section_hbfused,
                 "deflation": section_deflation, "schwarz": section_schwarz}


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", default=None, help="checkpoint (directory, prefix, .pt or .json) of main_hmc.py")
    p.add_argument("--batch", type=int, default=16, help="the first B replicas (or the rough-start batch)")
    p.add_argument("--replicas", default=None, help="comma-separated replica indices (overrides --batch)")
    p.add_argument("--tile", type=int, default=1, help="periodic repeat of the links per direction")
    p.add_argument("--lattice", type=int, default=8, help="L of the rough start without --config")
    p.add_argument("--beta", type=float, default=5.6)
    p.add_argument("--kappa", type=float, default=0.153)
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--n-steps", type=int, default=10)
    p.add_argument("--n-gauge-substeps", type=int, default=4)
    p.add_argument("--solver-tol", type=float, default=1e-10, help="force-solve tolerance (production)")
    p.add_argument("--action-tol", type=float, default=1e-12, help="action-solve tolerance (production)")
    p.add_argument("--max-iter", type=int, default=5000)
    p.add_argument("--check-every", type=int, default=10)
    p.add_argument("--sections", nargs="+", default=list(SECTIONS), choices=SECTIONS + EXTRA_SECTIONS)
    p.add_argument("--hop-lattices", nargs="+", default=["4^4", "8^4", "16^4"])
    p.add_argument("--hop-batches", type=int, nargs="+", default=[1, 4, 16])
    p.add_argument("--fixed-iters", type=int, default=100, help="CG iterations of the per-iteration timing")
    p.add_argument("--traj-repeats", type=int, default=2, help="timed trajectories of the bench breakdown")
    p.add_argument("--guesses", nargs="+", default=["zero", "last", "poly2", "poly3", "mre2", "mre3", "mre4", "mre6"])
    p.add_argument("--rev-guesses", nargs="+", default=["zero", "last", "mre4"])
    p.add_argument("--tols", type=float, nargs="+", default=[1e-12, 1e-10, 1e-8, 1e-6, 1e-4])
    p.add_argument("--inner-tols", type=float, nargs="+", default=[1e-4, 1e-6])
    p.add_argument("--combo-tols", type=float, nargs="+", default=[1e-8, 1e-7, 1e-6])
    p.add_argument("--combo-mixed-tols", type=float, nargs="+", default=[1e-7])
    p.add_argument("--combo-native", action="store_true",
                   help="combo: run the zero-guess variants with the term's force_guess / force_tol (freeze "
                        "included) instead of replacing the guess from outside")
    p.add_argument("--kappa-heavy", type=float, nargs="+", default=[0.13, 0.14, 0.145])
    p.add_argument("--hb-traj", type=int, default=2, help="trajectories per Hasenbusch setting (0: norms only)")
    p.add_argument("--hb-ratio-scale", type=float, nargs="+", default=[1.0, 2.0])
    p.add_argument("--hb-steps", nargs="+", default=["0.14:4x2x5", "0.13:6x2x4"],
                   help="hbfused: settings kappa':RxHxG (ratio steps x heavy substeps x gauge substeps)")
    p.add_argument("--hb-warmup", type=int, default=1, help="hbfused: untimed trajectories before each timed run")
    p.add_argument("--hb-exact-traj", type=int, default=1,
                   help="hbfused: trajectories of the exactness check (all kernels vs torch MD; 0: skip)")
    p.add_argument("--hb-exact-tol", type=float, default=1e-12, help="hbfused: solver tolerances of the exactness check")
    p.add_argument("--lanczos-steps", type=int, default=800)
    p.add_argument("--deflation-k", type=int, nargs="+", default=[0, 4, 8, 16, 32, 64])
    p.add_argument("--block", type=int, default=4)
    p.add_argument("--sap-cycles", type=int, nargs="+", default=[1, 2])
    p.add_argument("--sap-mr", type=int, default=4)
    p.add_argument("--gcr-nkv", type=int, default=16)
    p.add_argument("--gcr-max-iter", type=int, default=400, help="outer FGCR iterations per solve (cap)")
    p.add_argument("--target-time", type=float, default=0.2, help="seconds per timing trial")
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--min-repeats", type=int, default=3)
    p.add_argument("--max-repeats", type=int, default=200)
    p.add_argument("--time-budget", type=float, default=None, help="seconds; later sections are skipped")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default="output/profile_solver_fermions")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    start = time.perf_counter()
    device = torch.device(args.device)
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = Ctx(args, device)
    results = {"meta": {"script": "main/profile_solver_fermions.py", "argv": list(sys.argv[1:] if argv is None else argv),
                        "args": vars(args), "device": str(device),
                        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
                        "torch": torch.__version__, "lattice": list(ctx.geo.lattice), "volume": ctx.geo.volume,
                        "batch": ctx.B, "origin": ctx.origin, "started": time.strftime("%Y-%m-%dT%H:%M:%S")},
               "sections": {}}
    results["meta"].update(bf.git_info())
    path = out_dir / "results.json"
    log(f"=== profile_solver_fermions: lattice {ctx.geo.lattice} batch {ctx.B} on {results['meta']['device_name']} "
        f"(origin {ctx.origin})")
    for name in args.sections:
        if args.time_budget is not None and time.perf_counter() - start > args.time_budget:
            results["sections"][name] = {"skipped": "time budget"}
            log(f"=== {name}: skipped (time budget)")
            continue
        log(f"=== {name} {time.perf_counter() - start:.0f} s")
        t0 = time.perf_counter()
        try:
            res = SECTION_FUNCS[name](ctx)
        except Exception as exc:  # noqa: BLE001 - one failing section must not lose the others
            res = {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
            log(f"=== {name} FAILED: {res['error']}\n{res['traceback']}")
        res["wall_s"] = time.perf_counter() - t0
        results["sections"][name] = res
        ctx.free()
        with open(path, "w") as handle:
            json.dump(results, handle, indent=1, default=str)
    failed = [k for k, v in results["sections"].items() if "error" in v]
    log(f"=== done in {time.perf_counter() - start:.0f} s -> {path}; failed sections: {failed or 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
