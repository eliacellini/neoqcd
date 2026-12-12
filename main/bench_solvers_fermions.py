"""Wall-time benchmark of the Krylov solvers of the N_f = 2 Wilson HMC on the fast path, on thermalised
configurations (doc/fermions_solver_profile.md, section 9; job/debug_bench_solvers_fermions.sh).

The operator is the production one (`FusedHalfLatticeWilson`, CUDA hop, `soa` links), the CG steps run
through `fused_hmc.FusedCGStep`, the trajectories through `FusedMDHamiltonian` + `FusedHMC` with every MD
kernel. Configurations: --config (a main_hmc.py checkpoint or run directory), the first --batch
replicas; --kappas are the valence kappas (a kappa other than the ensemble's is a valence kappa on the
ensemble's configurations, said in the log).

Sections (--sections; results in <out>/results.json, rewritten after every section; a failing section is
recorded with its traceback and the next one runs):
  spectrum  CG on M = D_hat^dag D_hat from phi = D_hat^dag eta to 1e-12 recording alpha, beta, |r|: the
            extreme Ritz values of the CG-Lanczos matrix per sample (lambda_min, lambda_max, condition
            number), the iterations to reach 1e-4 ... 1e-12, the asymptotic convergence rate and the
            history |r_k| / |b| (log10, every iteration);
  solves    one solve of M x = phi per method (--methods), per case (force: --force-tol from zero; action:
            --action-tol from zero; action_warm: --action-tol from the force solution, the HMC action
            solve; only for methods that take a guess): D_hat applications in complex128 and complex64,
            loops, seconds (one untimed run, then --repeats timed ones: median, min, max), the true
            relative residual recomputed in complex128 and |x - x_ref| / |x_ref| (x_ref: CG to 1e-12);
  traj      HMC trajectories for --traj-variants (name or name@force_tol): each trajectory from the same
            configurations with the seed of its index (common to the variants), one untimed, then
            --traj-repeats timed: seconds per trajectory (mean, std, min, max), solves, complex64/complex128
            loops, dH;
  knee      the force tolerance scan (--knee-tols, zero guess, --knee-variant, kappa = the first of
            --kappas): per tolerance dH, the acceptance probability min(1, e^-dH), e^-dH, and their
            paired differences against the tightest tolerance (same seeds and start), seconds;
  rev       reversibility per --rev-variants spec (kappa = the first of --kappas): MD forward, then
            backward from (U1, -P1): max |U2 - U0|, max |P2 + P0|, |H(U2) - H(U0)|.

Methods (`neoqcd.fermions.krylov`; all with the per-sample freeze):
  cg        fast.lean_cg in complex128 (the double fast path);
  dc        fast.mixed_precision_cg, inner tolerance 1e-6 (the present mixed path, --precision mixed);
  rucg      krylov.reliable_cg with delta --rucg-delta (complex64 CG, complex128 reliable updates);
            rucg:D sets delta = D;
  cr        conjugate residual on M, complex128, torch linear algebra;
  bicgstab  two BiCGStab solves (D_hat^dag, then D_hat), complex128, torch linear algebra;
  gcr       two GCR(16) solves, complex128;
  sap:b:c:m two FGCR(16) solves right-preconditioned by SAP on b^4 Dirichlet blocks, c cycles, m minimal-
            residual steps per block solve in complex64.
"""

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neoqcd.fermions import fused_hmc  # noqa: E402
from neoqcd.fermions.fast import lean_cg, mixed_precision_cg  # noqa: E402
from neoqcd.fermions.fused import FusedHalfLatticeWilson  # noqa: E402
from neoqcd.fermions.hmc import random_momenta  # noqa: E402
from neoqcd.fermions.io import load_state  # noqa: E402
from neoqcd.fermions.krylov import (  # noqa: E402
    SchwarzPreconditioner,
    bicgstab,
    cg_spectrum,
    cr,
    fgcr,
    lanczos_ritz,
    normal_solve,
    reliable_cg,
)
from neoqcd.fermions.lattice import Geometry  # noqa: E402
from neoqcd.fermions.solver import _norm2  # noqa: E402

SECTIONS = ("spectrum", "solves", "traj", "knee", "rev")
C128, C64 = torch.complex128, torch.complex64


def log(*parts):
    print(*parts, flush=True)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def spread(values):
    v = sorted(values)
    n = len(v)
    mean = sum(v) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in v) / (n - 1)) if n > 1 else 0.0
    return {"n": n, "median": v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2]), "mean": mean, "std": std,
            "min": v[0], "max": v[-1]}


def load_links(args, device):
    config = Path(args.config)
    if config.is_dir():
        config = config / "checkpoint"
    U, meta, _ = load_state(config, device="cpu")
    g = meta["geometry"]
    geo = Geometry(g["D"], g["T"], g["L"], g["N"])
    U = U[: args.batch].to(device).contiguous()
    origin = {"config": str(args.config), "trajectory": meta.get("trajectory"), "batch": U.shape[0],
              "beta": meta.get("beta"), "kappa": meta.get("kappa")}
    return U, geo, origin


class Counted:
    """D_hat with its applications counted (normal = 2) under counts[key]."""

    def __init__(self, op, counts, key):
        self.op, self.counts, self.key = op, counts, key
        self.geometry, self.device = op.geometry, op.device

    def apply(self, x, dagger=False):
        self.counts[self.key] += 1
        return self.op.apply(x, dagger)

    def apply_dagger(self, x):
        return self.apply(x, True)

    def normal(self, x):
        self.counts[self.key] += 2
        return self.op.normal(x)


class Point:
    """Operators, CG step and right-hand side at one valence kappa."""

    def __init__(self, args, U, geo, kappa, device):
        self.args, self.U, self.geo, self.kappa, self.device = args, U, geo, kappa, device
        self.op = FusedHalfLatticeWilson(U, kappa, geo, kernel="cuda" if device.type == "cuda" else "cpu",
                                         strict=True, link_layout="soa")
        self.op64 = self.op.to(C64)
        self.counts = {"c128": 0, "c64": 0}
        self.w128 = Counted(self.op, self.counts, "c128")
        self.w64 = Counted(self.op64, self.counts, "c64")
        target = "cuda" if device.type == "cuda" else "cpu"
        self.step = fused_hmc.FusedCGStep(fused_hmc.load_md_backend(target, device), device)
        gen = torch.Generator(device=device).manual_seed(args.seed)
        eta = torch.randn(self.op.field_shape, dtype=C128, generator=gen, device=device)
        self.phi = self.op.apply_dagger(eta)
        self.saps = {}
        self.x_ref = None

    def sap(self, spec):
        if spec not in self.saps:
            block, ncy, nmr = (int(v) for v in spec.split(":")[1:])
            self.saps[spec] = SchwarzPreconditioner(self.op, block, ncycles=ncy, nmr=nmr)
        return self.saps[spec]


# ---- methods ------------------------------------------------------------------------------------------
def run_method(p, name, b, tol, x0):
    """(SolverResult, info, extra counts) of one solve; None if the method takes no guess and x0 is set."""
    a = p.args
    info = {}
    extra = {}
    if name == "cg":
        res = lean_cg(p.w128.normal, b, x0=x0, tol=tol, max_iter=a.max_iter, check_every=a.check_every, info=info,
                      step=p.step, freeze=True)
    elif name == "dc":
        res = mixed_precision_cg(p.w128, p.w64, b, x0=x0, tol=tol, inner_tol=1e-6, max_outer=30, max_iter=a.max_iter,
                                 check_every=a.check_every, info=info, step=p.step, freeze=True)
    elif name.startswith("rucg"):
        delta = float(name.split(":")[1]) if ":" in name else a.rucg_delta
        res = reliable_cg(p.w128.normal, p.w64.normal, b, x0=x0, tol=tol, max_iter=a.max_iter,
                          check_every=a.check_every, delta=delta, info=info, step=p.step)
    elif x0 is not None:
        return None
    elif name == "cr":
        res = cr(p.w128.normal, b, tol=tol, max_iter=a.max_iter, check_every=a.check_every, info=info)
    elif name in ("bicgstab", "gcr") or name.startswith("sap"):
        if name == "bicgstab":
            def square(A, rhs, t, mi, o):
                return bicgstab(A, rhs, tol=t, max_iter=mi, check_every=a.check_every, info=o)
        else:
            pre = p.sap(name) if name.startswith("sap") else None
            if pre is not None:
                c0 = dict(pre.counts)

            def square(A, rhs, t, mi, o, pre=pre):
                prec = None if pre is None else (lambda r: pre(r, dagger=A == p.w128.apply_dagger))
                return fgcr(A, rhs, tol=t, max_iter=mi, nkv=a.gcr_nkv, precond=prec, check_every=a.gcr_check_every,
                            info=o)
        res = normal_solve(square, p.w128, b, tol=tol, max_iter=a.max_iter, info=info)
        if name.startswith("sap"):
            extra = {"sap_block_applications": pre.counts["block"] - c0["block"],
                     "sap_full_applications": pre.counts["full"] - c0["full"]}
    else:
        raise ValueError(f"unknown method {name!r}")
    return res, info, extra


def section_spectrum(points):
    out = {}
    for p in points:
        a = p.args
        t0 = time.perf_counter()
        sp = cg_spectrum(p.op.normal, p.phi, tol=1e-12, max_iter=a.max_iter)
        sync(p.device)
        secs = time.perf_counter() - t0
        p.x_ref = sp.pop("x")
        B = p.phi.shape[0]
        lows, highs, rates = [], [], []
        for s in range(B):
            m = int(sp["iterations"][s])
            ritz = lanczos_ritz(sp["alpha"][s], sp["beta"][s], m)
            lows.append(ritz[:6].tolist())
            highs.append(ritz[-1].item())
            h = sp["rr"][s, : m + 1].sqrt()
            k1 = int((h <= 1e-4).double().argmax())
            k2 = int((h <= 1e-10).double().argmax()) if bool((h <= 1e-10).any()) else m
            rates.append((h[k2] / h[k1]).item() ** (1.0 / max(k2 - k1, 1)))
        hist = sp["rr"].sqrt().clamp(min=1e-30).log10()
        reach = {}
        for t in (1e-4, 1e-6, 1e-7, 1e-8, 1e-10, 1e-12):
            hit = hist <= math.log10(t)
            its = torch.where(hit.any(1), hit.double().argmax(1), torch.full((B,), hist.shape[1] - 1)).double()
            reach[f"{t:g}"] = {"mean": its.mean().item(), "min": its.min().item(), "max": its.max().item()}
        lmin = torch.tensor([lo[0] for lo in lows], dtype=torch.float64)
        lmax = torch.tensor(highs, dtype=torch.float64)
        cond = lmax / lmin
        rate = torch.tensor(rates, dtype=torch.float64)
        # effective condition number of the measured asymptotic rate, rho = (sqrt(k) - 1) / (sqrt(k) + 1)
        keff = ((1 + rate) / (1 - rate)) ** 2
        row = {"kappa": p.kappa, "seconds": secs, "lambda_min": lmin.tolist(), "lambda_max": lmax.tolist(),
               "condition": cond.tolist(), "lowest_ritz": lows, "rate": rate.tolist(), "condition_from_rate": keff.tolist(),
               "reach": reach, "history_log10": [[round(v, 3) for v in row] for row in hist.tolist()]}
        out[f"{p.kappa:g}"] = row
        lo_mean = torch.tensor(lows, dtype=torch.float64).mean(0).tolist()
        log(f"  kappa {p.kappa:g}: lambda_min mean {lmin.mean():.3e} (min {lmin.min():.3e}, max {lmin.max():.3e}), "
            f"lambda_max {lmax.mean():.4f}, condition mean {cond.mean():.0f} (max {cond.max():.0f}); "
            f"rate {rate.mean():.4f}/it -> condition {keff.mean():.0f}; lowest Ritz (mean) "
            f"{', '.join(f'{x:.3e}' for x in lo_mean)}")
        log("    iterations to |r|/|b| <= " + "; ".join(
            f"{k}: {v['mean']:.1f} ({v['min']:.0f}-{v['max']:.0f})" for k, v in reach.items()) + f"  [{secs:.1f} s]")
    return out


def section_solves(points):
    out = {}
    for p in points:
        a = p.args
        if p.x_ref is None:
            p.x_ref = lean_cg(p.op.normal, p.phi, tol=1e-12, max_iter=a.max_iter, step=p.step).x
        rows = []
        guesses = {}
        for case, tol in (("force", a.force_tol), ("action", a.action_tol), ("action_warm", a.action_tol)):
            for name in a.methods:
                x0 = None
                if case == "action_warm":
                    x0 = guesses.get(name)
                    if x0 is None:
                        continue
                for k in p.counts:
                    p.counts[k] = 0
                sync(p.device)
                t0 = time.perf_counter()
                try:
                    got = run_method(p, name, p.phi, tol, x0)
                except Exception as exc:  # noqa: BLE001 - one method must not lose the others
                    log(f"  {name} {case}: FAILED {type(exc).__name__}: {exc}")
                    rows.append({"method": name, "case": case, "error": f"{type(exc).__name__}: {exc}",
                                 "traceback": traceback.format_exc()})
                    continue
                sync(p.device)
                first = time.perf_counter() - t0
                if got is None:
                    continue
                res, info, extra = got
                counts = dict(p.counts)
                if case == "force":
                    guesses[name] = res.x
                times = []
                for _ in range(a.repeats):
                    sync(p.device)
                    t0 = time.perf_counter()
                    run_method(p, name, p.phi, tol, x0)
                    sync(p.device)
                    times.append(time.perf_counter() - t0)
                true = torch.sqrt(_norm2(p.phi - p.op.normal(res.x)) / _norm2(p.phi))
                err = ((res.x - p.x_ref).abs().max() / p.x_ref.abs().max()).item()
                row = {"method": name, "case": case, "tol": tol, "dhat_c128": counts["c128"], "dhat_c64": counts["c64"],
                       "loops": info.get("loop_iterations"), "double_applications": info.get("double_applications"),
                       "updates": info.get("updates", info.get("outer", info.get("passes"))),
                       "iterations_mean": res.iterations.double().mean().item(),
                       "iterations_max": int(res.iterations.max().item()),
                       "converged": bool(info["converged"].all()) if "converged" in info else None,
                       "true_residual_max": true.max().item(), "reported_residual_max": res.residual.max().item(),
                       "error_vs_ref": err, "seconds_first": first, "seconds": spread(times), **extra}
                rows.append(row)
                log(f"  kappa {p.kappa:g} {case:<11s} {name:<12s} D_hat c128 {counts['c128']:5d} c64 {counts['c64']:5d} "
                    f"loops {row['loops']} it max {row['iterations_max']:4d} | {row['seconds']['median'] * 1e3:8.1f} ms "
                    f"[{row['seconds']['min'] * 1e3:.1f}-{row['seconds']['max'] * 1e3:.1f}] | true res "
                    f"{row['true_residual_max']:.2e} err {err:.1e}" + (f" | {extra}" if extra else ""))
        out[f"{p.kappa:g}"] = rows
        p.saps.clear()
        if p.device.type == "cuda":
            torch.cuda.empty_cache()
    return out


# ---- trajectories ---------------------------------------------------------------------------------------
VARIANTS = {
    # name: FastTwoFlavourWilson options (force solves from zero at --force-tol unless overridden)
    "production": dict(precision="double"),  # last guess, solver tol 1e-10, double (the default settings)
    "double": dict(precision="double", force_guess="zero"),
    "present": dict(precision="mixed", force_guess="zero"),  # the reference fast path (0.967 s at 8^4)
    "rucg": dict(precision="mixed", force_guess="zero", solver="rucg"),
}


def parse_variant(spec, force_tol):
    """'name' or 'name@tol' (a force tolerance of its own) -> (name, tol)."""
    name, _, tol = spec.partition("@")
    if name not in VARIANTS:
        raise ValueError(f"unknown variant {name!r} (known: {', '.join(VARIANTS)})")
    return name, float(tol) if tol else force_tol


def build(p, variant, force_tol):
    a = p.args
    variant, force_tol = parse_variant(variant, force_tol)
    opts = dict(VARIANTS[variant])
    if opts.get("force_guess") == "zero":
        opts["force_tol"] = force_tol
    target = "cuda" if p.device.type == "cuda" else "cpu"
    ham = fused_hmc.FusedMDHamiltonian(
        a.beta, p.kappa, p.geo, n_gauge_substeps=a.n_gauge_substeps, md_kernels="all", md_target=target,
        md_strict=True, kernel=target, strict=True, solver_tol=1e-10, action_tol=a.action_tol, max_iter=a.max_iter,
        check_every=a.check_every, on_unconverged="warn", **opts)
    hmc = fused_hmc.FusedHMC(p.geo, ham, tau=a.tau, n_steps=a.n_steps, target=ham.md_hmc_target(), strict=True)
    return ham, hmc


def run_trajectories(p, ham, hmc, n, seed0, warmup=1):
    """n timed trajectories from p.U (seed seed0 + 1000 t), after `warmup` untimed ones."""
    f = ham.fermion
    for w in range(warmup):
        hmc.trajectory(p.U, torch.Generator(device=p.device).manual_seed(seed0 + 99991 + w))
    rows = []
    for t in range(n):
        gen = torch.Generator(device=p.device).manual_seed(seed0 + 1000 * t)
        s0 = {k: f.stats.get(k, 0) for k in ("solves", "cg_loop_iterations", "double_applications")}
        sync(p.device)
        t0 = time.perf_counter()
        _, _, dH, _ = hmc.trajectory(p.U, gen)
        sync(p.device)
        dt = time.perf_counter() - t0
        rows.append({"seconds": dt, "dH": dH.tolist(),
                     **{k: f.stats.get(k, 0) - s0[k] for k in s0}})
    return rows


def summary(rows):
    secs = spread([r["seconds"] for r in rows])
    dH = torch.tensor([r["dH"] for r in rows], dtype=torch.float64).reshape(-1)
    acc = torch.clamp(torch.exp(-dH), max=1.0)
    n = dH.numel()
    return {"seconds": secs, "samples": n, "solves": rows[0]["solves"],
            "loops_mean": sum(r["cg_loop_iterations"] for r in rows) / len(rows),
            "double_applications_mean": sum(r["double_applications"] for r in rows) / len(rows),
            "dH_rms": dH.pow(2).mean().sqrt().item(), "acceptance_prob": acc.mean().item(),
            "acceptance_prob_err": (acc.std() / math.sqrt(n)).item() if n > 1 else None,
            "exp_mdH": torch.exp(-dH).mean().item(),
            "exp_mdH_err": (torch.exp(-dH).std() / math.sqrt(n)).item() if n > 1 else None}


def section_traj(points):
    a = points[0].args
    out = {}
    for p in points:
        res = {}
        for variant in a.traj_variants:
            ham, hmc = build(p, variant, a.force_tol)
            rows = run_trajectories(p, ham, hmc, a.traj_repeats, a.seed + 17)
            s = summary(rows)
            res[variant] = {"summary": s, "rows": rows}
            log(f"  kappa {p.kappa:g} {variant:<10s} {s['seconds']['mean']:.3f} s/traj (std {s['seconds']['std']:.3f}, "
                f"{s['seconds']['min']:.3f}-{s['seconds']['max']:.3f}, n {s['seconds']['n']}); solves {s['solves']}, "
                f"loops {s['loops_mean']:.0f} + {s['double_applications_mean']:.0f} c128; dH rms {s['dH_rms']:.3f}")
            del ham, hmc
            if p.device.type == "cuda":
                torch.cuda.empty_cache()
        base = res.get(a.traj_variants[0])
        if base is not None:
            for variant, r in res.items():
                r["speedup_vs_" + a.traj_variants[0]] = base["summary"]["seconds"]["mean"] / r["summary"]["seconds"]["mean"]
                d = torch.tensor([x["dH"] for x in r["rows"]]) - torch.tensor([x["dH"] for x in base["rows"]])
                r["dH_diff_absmax"] = d.abs().max().item()
            log("  speed-up vs " + a.traj_variants[0] + ": " + ", ".join(
                f"{v} {r['speedup_vs_' + a.traj_variants[0]]:.3f} (|ddH| {r['dH_diff_absmax']:.1e})" for v, r in res.items()))
        out[f"{p.kappa:g}"] = res
    return out


def section_knee(points):
    p = points[0]
    a = p.args
    tols = sorted(a.knee_tols)
    out = {"kappa": p.kappa, "variant": a.knee_variant, "rows": {}}
    ref = None
    for tol in tols:
        ham, hmc = build(p, a.knee_variant, tol)
        rows = run_trajectories(p, ham, hmc, a.knee_repeats, a.seed + 29)
        s = summary(rows)
        dH = torch.tensor([r["dH"] for r in rows], dtype=torch.float64).reshape(-1)
        if ref is None:
            ref = dH
        d = dH - ref
        acc_d = torch.clamp(torch.exp(-dH), max=1.0) - torch.clamp(torch.exp(-ref), max=1.0)
        exp_d = torch.exp(-dH) - torch.exp(-ref)
        n = dH.numel()
        s.update(dH_diff_absmax=d.abs().max().item(), dH_diff_rms=d.pow(2).mean().sqrt().item(),
                 dH_diff_mean=d.mean().item(), acceptance_diff=acc_d.mean().item(),
                 acceptance_diff_err=(acc_d.std() / math.sqrt(n)).item(), exp_mdH_diff=exp_d.mean().item(),
                 exp_mdH_diff_err=(exp_d.std() / math.sqrt(n)).item())
        out["rows"][f"{tol:g}"] = {"summary": s, "rows": rows}
        log(f"  force tol {tol:7.0e}: {s['seconds']['mean']:.3f} s/traj, loops {s['loops_mean']:.0f}, dH rms "
            f"{s['dH_rms']:.4f}, <min(1,e^-dH)> {s['acceptance_prob']:.4f}({s['acceptance_prob_err'] * 1e4:.0f}), "
            f"<e^-dH> {s['exp_mdH']:.4f}({s['exp_mdH_err'] * 1e4:.0f}); vs {tols[0]:g}: |ddH| max {s['dH_diff_absmax']:.2e} "
            f"rms {s['dH_diff_rms']:.2e} mean {s['dH_diff_mean']:+.2e}, dacc {s['acceptance_diff']:+.2e}"
            f"({s['acceptance_diff_err']:.1e}), d<e^-dH> {s['exp_mdH_diff']:+.2e}({s['exp_mdH_diff_err']:.1e})")
        del ham, hmc
        if p.device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def section_rev(points):
    """Reversibility (kappa = the first of --kappas): per --rev-variants spec, the same refresh and momenta,
    MD forward then backward (P -> -P): max |U2 - U0|, max |P2 + P0| and |H(U2, -P2) - H(U0, P0)| per sample."""
    p = points[0]
    a = p.args
    out = {"kappa": p.kappa, "rows": {}}
    for spec in a.rev_variants:
        ham, hmc = build(p, spec, a.force_tol)
        gen = torch.Generator(device=p.device).manual_seed(a.seed + 41)
        ham.refresh(p.U, gen)
        P0 = random_momenta(p.U.shape, generator=gen, dtype=p.U.dtype, device=p.U.device)
        U1, P1, _ = hmc.integrate(p.U, P0)
        U2, P2, _ = hmc.integrate(U1, -P1)
        dH = ham.energy_difference(p.U, P0, U2, -P2)
        row = {"dU_max": (U2 - p.U).abs().max().item(), "dP_max": (P2 + P0).abs().max().item(),
               "dH_abs": dH.abs().tolist(), "dH_abs_max": dH.abs().max().item()}
        out["rows"][spec] = row
        log(f"  {spec:<14s} max|U2 - U0| {row['dU_max']:.1e}, max|P2 + P0| {row['dP_max']:.1e}, "
            f"max|H(U2) - H(U0)| {row['dH_abs_max']:.1e}")
        del ham, hmc, U1, P1, U2, P2
        if p.device.type == "cuda":
            torch.cuda.empty_cache()
    return out


FUNCS = {"spectrum": section_spectrum, "solves": section_solves, "traj": section_traj, "knee": section_knee,
         "rev": section_rev}


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", required=True, help="main_hmc.py checkpoint (directory or prefix)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--kappas", type=float, nargs="+", default=[0.153, 0.1545])
    p.add_argument("--beta", type=float, default=5.6)
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--n-steps", type=int, default=10)
    p.add_argument("--n-gauge-substeps", type=int, default=4)
    p.add_argument("--force-tol", type=float, default=1e-7)
    p.add_argument("--action-tol", type=float, default=1e-12)
    p.add_argument("--max-iter", type=int, default=5000)
    p.add_argument("--check-every", type=int, default=10)
    p.add_argument("--sections", nargs="+", default=list(SECTIONS), choices=SECTIONS)
    p.add_argument("--methods", nargs="+",
                   default=["cg", "dc", "rucg", "rucg:0.1", "cr", "bicgstab", "gcr", "sap:4:1:4", "sap:4:2:4"])
    p.add_argument("--rucg-delta", type=float, default=0.01)
    p.add_argument("--gcr-nkv", type=int, default=16)
    p.add_argument("--gcr-check-every", type=int, default=2)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--traj-variants", nargs="+", default=["present", "rucg"],
                   help=f"variant or variant@force_tol; variants {', '.join(VARIANTS)}")
    p.add_argument("--traj-repeats", type=int, default=4)
    p.add_argument("--knee-variant", default="rucg", choices=tuple(VARIANTS))
    p.add_argument("--rev-variants", nargs="+", default=["present", "rucg", "rucg@1e-5"])
    p.add_argument("--knee-tols", type=float, nargs="+", default=[1e-10, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4])
    p.add_argument("--knee-repeats", type=int, default=6)
    p.add_argument("--time-budget", type=float, default=None, help="seconds; later sections are skipped")
    p.add_argument("--seed", type=int, default=4321)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    return p


#   [' .]  seeds: phi from --seed, trajectory t from seed + 1000 t,
#          the same for every variant and tolerance (paired dH)
def main(argv=None):
    args = build_parser().parse_args(argv)
    start = time.perf_counter()
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        torch.cuda.set_device(device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    U, geo, origin = load_links(args, device)
    for k in args.kappas:
        if origin.get("kappa") is not None and abs(float(origin["kappa"]) - k) > 1e-12:
            log(f"NOTE: kappa {k:g} is a valence kappa on configurations generated at kappa {origin['kappa']}")
    points = [Point(args, U, geo, k, device) for k in args.kappas]
    results = {"meta": {"argv": list(sys.argv[1:] if argv is None else argv), "args": vars(args), "origin": origin,
                        "lattice": list(geo.lattice), "device_name": torch.cuda.get_device_name(device)
                        if device.type == "cuda" else "cpu", "torch": torch.__version__,
                        "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, "sections": {}}
    path = out_dir / "results.json"
    log(f"=== bench_solvers_fermions: lattice {geo.lattice} batch {U.shape[0]} kappas {args.kappas} ({origin})")
    for name in args.sections:
        if args.time_budget is not None and time.perf_counter() - start > args.time_budget:
            results["sections"][name] = {"skipped": "time budget"}
            log(f"=== {name}: skipped (time budget)")
            continue
        log(f"=== {name} {time.perf_counter() - start:.0f} s")
        t0 = time.perf_counter()
        try:
            res = FUNCS[name](points)
        except Exception as exc:  # noqa: BLE001
            res = {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
            log(f"=== {name} FAILED: {res['error']}\n{res['traceback']}")
        res["wall_s"] = time.perf_counter() - t0
        results["sections"][name] = res
        with open(path, "w") as handle:
            json.dump(results, handle, indent=1, default=str)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    failed = [k for k, v in results["sections"].items() if "error" in v]
    log(f"=== done in {time.perf_counter() - start:.0f} s -> {path}; failed sections: {failed or 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
