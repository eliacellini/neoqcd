#!/bin/bash
#SBATCH --account=INF26_sft
#SBATCH --job-name=neoqcd-rhmc-validation
#SBATCH -e reports/errors_%x_%j
#SBATCH -o reports/output_%x_%j
#SBATCH --gpus-per-node=4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --chdir=/leonardo_work/INF26_sft/ecellini/neoqcd_test

# Runs in a test worktree (override with sbatch --chdir=<worktree>); never in the production
# checkout. reports/ must exist there before sbatch.
#
# GPU validation of the N_f = 2 rooted staggered RHMC (neoqcd.fermions.rhmc, built through
# main/main_hmc.py --staggered-flavours 2) against an exact-determinant HMC of det(M_ee)^(1/2)
# (doc/fermions.md, section 5g; the N_f = 4 analogue is job/debug_staggered_validation_fermions.sh,
# whose exact HMC, observables and analysis are reused here). Measurement only.
# PARTS selects what runs (several lanes, lane k on GPU k mod the number of GPUs):
#   A     (first job) lane 0: exact4 at MASS_A (exact-determinant HMC of det^(1/2), batch 128, cold,
#         EXACT_SECONDS) then a quenched HMC (QUENCHED_SECONDS); lane 1: RHMC at MASS_A (cold,
#         RHMC_SECONDS, N_STEPS_A); lane 2: exact4 at MASS_B; lane 3: RHMC at MASS_B (N_STEPS_B).
#   B     (second job) lane 0: md at MASS_A (dH at three step sizes for Omelyan and leapfrog,
#         reversibility) from the RHMC links of A, then time4 and time8 (seconds per trajectory of the
#         RHMC against the N_f = 4 reference and fast HMC from the same links at 4^4 and 8^4) and the 8^4
#         driver run (main_hmc.py --staggered-flavours 2, with a resume); lanes 1 / 3: the cold RHMC
#         chains of A continued (files *_cont); lane 2: RHMC at MASS_B from the final exact links of A
#         (files *_from_exact).
#   C     (third job) lane 0: md at MASS_B, then RHMC with loose approximations (LOOSE_ARGS) from the
#         exact links at MASS_B (files *_loose); lane 1: the same at MASS_A; lane 2: RHMC at MASS_A from
#         the exact links; lane 3: the cold RHMC chain at MASS_B continued again (files *_cont2).
#   D     (fourth job) lanes 0-2: the cold, from-exact and loose RHMC chains at MASS_B continued (files
#         *_cont3, *_from_exact_cont, *_loose_cont); lane 3: the exact chain at MASS_B continued for
#         EXACT_D_SECONDS (file exact4_*_exact_cont), then an RHMC chain from its last links
#         (*_from_exact2), independent of the other starts.
#   E     (further jobs) more statistics at MASS_B: each chain group named in E_LANES continued from its
#         latest links into the next free file of its chain (<stem>, <stem>_cont, <stem>_cont2, ...), with
#         a new seed (SEED_E + 100 k + group index, k = files already in the chain). Groups: cold,
#         from_exact, from_exact2, loose (LOOSE_ARGS), exact (exact4_*_exact_cont<k>, EXACT_E_SECONDS), and
#         warm and from_exact3 (RHMC chains with the default approximations started from the last links
#         of the loose and of the exact chain, then continued). E_LANES lists group:gpu pairs; groups may
#         share a GPU; RHMC groups joined by + (cold+from_exact:2) run as one batch in one process, which
#         costs about as much as one group (the 4^4 RHMC is launch-bound), and are saved per group.
#         E_FROM (optional, read only): a directory of earlier outputs whose MASS_B files are copied into
#         OUT first (existing files are kept).
# UNITS (default: the RHMC tests and every test file that loads main_hmc.py; "none": no test) run
# in the background through job/debug_tests_fermions.sh while the lanes run; their summary is
# printed at the end. Then compare4 for both masses (Gamma method; a cold start and its continuations
# form one chain, cut at 100 and, as a check, at 60 trajectories (the exact chain at am = 0.05
# reaches its plateau only after about 80); runs started from thermalised links of the exact chain
# are cut at 10).
#
# Environment (defaults): PARTS (A), BETA (5.2), MASS_A (0.1), MASS_B (0.05), N_STEPS_A (12),
# N_STEPS_B (16), N_STEPS_EXACT (8), EXACT_SECONDS (1080), QUENCHED_SECONDS (90), RHMC_SECONDS (1320),
# MD_SECONDS (300), EXACT_D_SECONDS (260), LOOSE_ARGS (--action-approx-tol 1e-6 --force-approx-tol 1e-4), TOTAL_SECONDS
# (1560), OUT (output/rhmc_validation), START8 (the 8^4 N_f = 4 checkpoint of the staggered
# validation, read only), E_LANES ("exact:0 cold+from_exact:2
# from_exact2+warm+from_exact3:3", GPU 1 left to the clover run4 of the packed jobs), E_FROM (none),
# EXACT_E_SECONDS (RHMC_SECONDS), SEED_E (5000).
# Usage: sbatch --chdir=$PWD -J ferm-rhmc-valA job/debug_rhmc_validation_fermions.sh
#        PARTS=B UNITS=none sbatch --chdir=$PWD -J ferm-rhmc-valB job/debug_rhmc_validation_fermions.sh
#        PARTS=C UNITS=none sbatch --chdir=$PWD -J ferm-rhmc-valC job/debug_rhmc_validation_fermions.sh
#        (parts B-D in a second worktree: OUT=<first worktree>/output/rhmc_validation)
#        PARTS=E UNITS=none E_FROM=<earlier OUT> sbatch --chdir=$PWD -J ferm-rhmc-valE job/debug_rhmc_validation_fermions.sh

set -uo pipefail

module load profile/deeplrn
module load cineca-ai/
source /leonardo_work/INF26_sft/ecellini/neoqcd/.sunenv/bin/activate
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
mkdir -p reports
export OMP_NUM_THREADS=2

JOB="${SLURM_JOB_ID:-manual}"
PARTS=" ${PARTS:-A} "
BETA="${BETA:-5.2}"; MASS_A="${MASS_A:-0.1}"; MASS_B="${MASS_B:-0.05}"
N_STEPS_A="${N_STEPS_A:-12}"; N_STEPS_B="${N_STEPS_B:-16}"; N_STEPS_EXACT="${N_STEPS_EXACT:-8}"
EXACT_SECONDS="${EXACT_SECONDS:-1080}"; QUENCHED_SECONDS="${QUENCHED_SECONDS:-90}"
RHMC_SECONDS="${RHMC_SECONDS:-1320}"; MD_SECONDS="${MD_SECONDS:-300}"; EXACT_D_SECONDS="${EXACT_D_SECONDS:-260}"
LOOSE_ARGS="${LOOSE_ARGS:---action-approx-tol 1e-6 --force-approx-tol 1e-4}"
TOTAL_SECONDS="${TOTAL_SECONDS:-1560}"
OUT="${OUT:-output/rhmc_validation}"
START8="${START8:-/leonardo_work/INF26_sft/ecellini/ferm_runs/stag_d5/output/staggered_validation/s8_b5.2_m0.1_cold/checkpoint}"
E_LANES="${E_LANES:-exact:0 cold+from_exact:2 from_exact2+warm+from_exact3:3}"; E_FROM="${E_FROM:-}"
EXACT_E_SECONDS="${EXACT_E_SECONDS:-$RHMC_SECONDS}"; SEED_E="${SEED_E:-5000}"
UNITS="${UNITS:-test_fermions_rhmc test_fermions_main_hmc_rhmc test_fermions_main_hmc test_fermions_main_hmc_dd test_fermions_main_hmc_start test_fermions_fused_hmc_main test_fermions_force_solve_options test_fermions_fused_hasenbusch test_fermions_fast test_fermions_ddhmc_fast test_fermions_ddhmc test_fermions_staggered_hmc}"
mkdir -p "$OUT"
TAG_A="b${BETA}_m${MASS_A}"; TAG_B="b${BETA}_m${MASS_B}"

echo "=== worktree $PWD commit $(git rev-parse HEAD) ($(git status --porcelain --untracked-files=no | wc -l) modified tracked files)"
echo "=== node $(hostname) job $JOB parts:${PARTS}$(date -Is)"
echo "=== beta $BETA masses $MASS_A (RHMC n_steps $N_STEPS_A) and $MASS_B (RHMC n_steps $N_STEPS_B), exact HMC n_steps $N_STEPS_EXACT"
NGPU=$(python -c 'import torch; print(max(torch.cuda.device_count(), 1))')
echo "=== python $(python -c 'import sys, torch, scipy, mpmath; print(sys.version.split()[0], "torch", torch.__version__, "scipy", scipy.__version__, "mpmath", mpmath.__version__)') GPUs $NGPU"
nvidia-smi -L || true

has() { [[ "$PARTS" == *" $1 "* ]]; }
gpu() { echo $(( $1 % NGPU )); }
left() { local r=$(( TOTAL_SECONDS - SECONDS )); (( r < 10 )) && r=10; echo "$r"; }
note_rc() { echo "=== $2 rc $1 $(date -Is)"; }

PY="$OUT/validate_rhmc_${JOB}.py"
cat > "$PY" <<'PYEOF'
"""GPU validation of the N_f = 2 rooted staggered RHMC (written by job/debug_rhmc_validation_fermions.sh).

Parts (first argument): exact4, rhmc4, md, time, compare4. Conventions: neoqcd.fermions.staggered
(D = m + K, eta phases, antiperiodic in time), neoqcd.fermions.rhmc (weight det(M_ee)^gamma, gamma =
N_f / 4 in 4D; RootedStaggeredHamiltonian built by main_hmc.build_hamiltonian from the driver's
options). Observables per configuration, as in the N_f = 4 validation:
    plaquette  <Re tr U_p / N> over all plaquettes;
    logdet     log det M_ee (dense Cholesky M_ee = L L^dagger: 2 sum log L_ii; not times gamma);
    pbp        Tr D^-1 / V = 2 m Tr M_ee^-1 / V (one staggered field, colour traced, per site).
"""

import argparse
import json
import math
import re
import sys
import time
import traceback
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

ROOT = Path.cwd()
for _sub in ("src", "main"):
    if str(ROOT / _sub) not in sys.path:
        sys.path.insert(0, str(ROOT / _sub))

import main_hmc  # noqa: E402
from neoqcd.fermions._gauge import SUN_dagger, SUN_identity, SUN_mul, mean_plaquette, plaquette_fields  # noqa: E402
from neoqcd.fermions.algebra import expi, project_hermitian_traceless, random_algebra, trace_product, unitarize  # noqa: E402
from neoqcd.fermions.exact import _site_tables  # noqa: E402
from neoqcd.fermions.fast_terms import FastStaggeredHamiltonian  # noqa: E402
from neoqcd.fermions.hmc import (  # noqa: E402
    HMC,
    ActionTerm,
    Hamiltonian,
    WilsonGaugeAction,
    WilsonGaugeHamiltonian,
    link_sum,
    random_momenta,
)
from neoqcd.fermions.io import load_state  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402
from neoqcd.fermions.staggered_exact import assemble_staggered_hopping, log_det_staggered  # noqa: E402
from neoqcd.fermions.staggered_pseudofermion import StaggeredHamiltonian  # noqa: E402

C = torch.complex128
OBS = ("plaquette", "logdet", "pbp", "accepted", "dH", "exp_mdH")
# N_f = 4 exact-determinant HMC of the staggered validation (doc/fermions.md 5e, jobs 66244589,
# 66247884, 66251556): plaquette value and error at beta 5.2 per mass; quenched 0.43153(11)
NF4_PLAQUETTE = {0.1: (0.53345, 0.00014), 0.05: (0.53763, 0.00006)}
QUENCHED_5E = (0.43153, 0.00011)


# ---- helpers ------------------------------------------------------------------------------------
def now(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def cold_links(geo, B, device):
    return SUN_identity(geo.link_shape(B)[:-1], dtype=C, device=device)


def dense_M(U, mass, geo):
    """Dense M_ee = m^2 + K_eo K_eo^dagger, batched, differentiable in U (as in the N_f = 4 script)."""
    _, _, par = _site_tables(geo, U.device)
    even = (par == 0).nonzero().squeeze(-1)
    odd = (par == 1).nonzero().squeeze(-1)
    K_eo = assemble_staggered_hopping(U, geo, even, odd)
    eye = torch.eye(K_eo.shape[-2], dtype=U.dtype, device=U.device)
    return float(mass) ** 2 * eye + torch.matmul(K_eo, K_eo.conj().transpose(-1, -2))


def exact_observables(U, mass, geo, chunk=64):
    """(log det M_ee, Tr M_ee^-1) per configuration from the dense M_ee."""
    lds, trs = [], []
    with torch.no_grad():
        for s in range(0, U.shape[0], chunk):
            L = torch.linalg.cholesky(dense_M(U[s:s + chunk], mass, geo))
            lds.append(2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1).real).sum(-1))
            eye = torch.eye(L.shape[-1], dtype=L.dtype, device=L.device).expand_as(L)
            trs.append(torch.linalg.solve_triangular(L, eye, upper=False).abs().pow(2).sum((-2, -1)))
    return torch.cat(lds), torch.cat(trs)


def pbp_of(tr, mass, geo):
    return 2.0 * float(mass) * tr / geo.volume


class ExactDetTerm(ActionTerm):
    """S_det = -gamma log det M_ee from the dense matrix, with its exact force (autograd through the
    Cholesky factor; F = project_hermitian_traceless(i U G^dagger), G = dS/dRe U + i dS/dIm U): no
    pseudofermion, no rational approximation, no CG. gamma = 1 is the N_f = 4 term of the staggered
    validation; gamma = 1/2 the N_f = 2 weight det(M_ee)^(1/2)."""

    def __init__(self, mass, geo, exponent=Fraction(1, 2), chunk=64):
        self.mass = mass
        self.geo = geo
        self.gamma = float(exponent)
        self.chunk = chunk

    def action(self, U):
        return -self.gamma * exact_observables(U, self.mass, self.geo, self.chunk)[0]

    def force(self, U):
        out = []
        for s in range(0, U.shape[0], self.chunk):
            Us = U[s:s + self.chunk].detach()
            with torch.enable_grad():
                Ug = Us.clone().requires_grad_(True)
                L = torch.linalg.cholesky(dense_M(Ug, self.mass, self.geo))
                S = -self.gamma * 2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1).real).sum()
                (G,) = torch.autograd.grad(S, Ug)
            out.append(project_hermitian_traceless(1j * SUN_mul(Us, SUN_dagger(G))))
        return torch.cat(out)


def driver_args(args, geo, extra=()):
    """main_hmc.py options of the RHMC at this point (the approximation options of args)."""
    argv = ["--D", "4", "--T", str(geo.T), "--L", str(geo.L), "--N", "3", "--fermions", "staggered",
            "--mass", repr(float(args.mass)), "--beta", repr(float(args.beta)), "--staggered-flavours",
            str(args.flavours), "--n-gauge-substeps", str(args.n_gauge), "--solver-tol", repr(args.solver_tol),
            "--max-iter", str(args.max_iter), "--device", "cpu", "--quiet"]
    for name in ("action_approx_tol", "force_approx_tol", "action_degree", "heatbath_degree", "force_degree",
                 "margin", "n_pf"):
        value = getattr(args, name)
        if value is not None:
            argv += [f"--rhmc-{name.replace('_', '-')}", str(value)]
    if args.action_tol is not None:
        argv += ["--action-tol", repr(args.action_tol)]
    return main_hmc.parse_args(argv + list(extra))


def rhmc_hamiltonian(args, geo, **overrides):
    """(RootedStaggeredHamiltonian, its fermion term) from main_hmc.build_hamiltonian."""
    a = driver_args(args, geo)
    for k, v in overrides.items():
        setattr(a, k, v)
    return main_hmc.build_hamiltonian(a, geo)


def nf4_hamiltonian(path, args, geo):
    kw = dict(solver_tol=args.solver_tol, max_iter=args.max_iter)
    if path == "fast":
        return FastStaggeredHamiltonian(args.beta, args.mass, geo, n_gauge_substeps=args.n_gauge,
                                        on_unconverged="raise", **kw)
    return StaggeredHamiltonian(args.beta, args.mass, geo, n_gauge_substeps=args.n_gauge, **kw)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return jsonable(x.item())
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(jsonable(obj), handle, indent=1)


def gamma(values, S=2.0):
    values = np.asarray(values, dtype=np.float64)
    out = main_hmc.gamma_summary(values, S)
    if values.shape[0] >= 2 and values.shape[1] >= 2:
        out["replica_error"] = main_hmc.robust_summary(values)["error"]
    return out


def fmt(s, digits=5):
    if s is None or s.get("value") is None:
        return "n/a"
    err = s.get("error")
    tau = s.get("tau_int")
    tail = f" tau_int {tau:.2f}" if tau is not None else ""
    rep = s.get("replica_error")
    tail += f" [replica-spread err {rep:.2g}]" if rep is not None else ""
    return f"{s['value']:.{digits}f} +- {err if err is None else f'{err:.2g}'}{tail}"


def jackknife(fn, x):
    n = x.shape[0]
    full = fn(x)
    if n < 2:
        return full, float("nan")
    loo = np.array([fn(np.delete(x, i, axis=0)) for i in range(n)])
    return full, float(math.sqrt((n - 1) / n * ((loo - loo.mean()) ** 2).sum()))


def dH_stats(dH):
    a = np.abs(dH)
    return dict(median_abs=float(np.median(a)), q90_abs=float(np.quantile(a, 0.9)), max=float(dH.max()),
                frac_gt_2=float((a > 2).mean()), frac_gt_10=float((a > 10).mean()))


def load_links(path, device):
    if path.endswith(".pt") and not path.endswith("checkpoint.pt"):
        return torch.load(path, map_location="cpu").to(device)
    return load_state(path)[0].to(device)


def run_chain(args, geo, device, ham, seed, budget, label, n_steps, U0=None, start="cold"):
    """HMC chain with `ham` from a cold start (or U0); exact observables of every configuration."""
    # ['·.]   one seed per chain group, 128 chains each
    gen = torch.Generator(device=device).manual_seed(seed)
    U = cold_links(geo, args.batch, device) if U0 is None else U0.contiguous()
    hmc = HMC(geo, ham, tau=args.tau, n_steps=n_steps, integrator="omelyan")
    fermion = getattr(ham, "fermion", None)
    st = fermion.stats if fermion is not None else None
    rec = {k: [] for k in OBS}
    wall, solves, cg_iter, t_exact = [], [], [], []
    t_start = time.perf_counter()
    for it in range(args.therm + args.n_traj):
        if it >= args.min_traj and time.perf_counter() - t_start > budget:
            break
        s0, i0 = (st["solves"], st["cg_iterations"]) if st is not None else (0, 0)
        t0 = now(device)
        U, acc, dH, stats = hmc.trajectory(U, gen)
        t1 = now(device)
        ld, tr = exact_observables(U, args.mass, geo)
        t_exact.append(now(device) - t1)
        wall.append(t1 - t0)
        solves.append(st["solves"] - s0 if st is not None else 0)
        cg_iter.append(st["cg_iterations"] - i0 if st is not None else 0)
        for name, value in (("plaquette", stats["plaquette"]), ("logdet", ld), ("pbp", pbp_of(tr, args.mass, geo)),
                            ("accepted", acc.double()), ("dH", dH), ("exp_mdH", torch.exp(-dH))):
            rec[name].append(value.detach().double().cpu().numpy())
        if (it + 1) % 25 == 0:
            msg = (f"  {label} traj {it + 1}: P {float(np.mean(rec['plaquette'][-1])):.5f} "
                   f"acc {float(np.mean(rec['accepted'][-25:])):.3f} s/traj {np.mean(wall[-25:]):.3f}")
            if st is not None:
                msg += f" CG/solve {sum(cg_iter[-25:]) / max(sum(solves[-25:]), 1):.1f}"
            print(msg, flush=True)
    data = {k: np.stack(v) for k, v in rec.items()}
    data.update(wall=np.asarray(wall), solves=np.asarray(solves), cg_iter=np.asarray(cg_iter),
                exact_seconds=np.asarray(t_exact))
    meta = dict(kind=label, beta=args.beta, mass=args.mass, batch=int(U.shape[0]), start=start, therm=args.therm,
                tau=args.tau, n_steps=n_steps, n_gauge=args.n_gauge, T=geo.T, L=geo.L, seed=seed,
                n_rows=int(data["plaquette"].shape[0]), seconds=time.perf_counter() - t_start)
    return U, data, meta


def save_run(args, stem, U, data, meta):
    np.savez(Path(args.out) / f"{stem}.npz", **data)
    save_json(meta, Path(args.out) / f"{stem}.json")
    torch.save(U.cpu(), Path(args.out) / f"{stem}_links.pt")
    n = data["wall"].size
    msg = f"  {stem}: {n} trajectories in {meta['seconds']:.0f} s, s/traj {data['wall'][1:].mean():.3f}"
    if data["solves"].sum() > 0:
        msg += (f", solves/traj {data['solves'].mean():.1f}, CG iterations/solve "
                f"{data['cg_iter'].sum() / data['solves'].sum():.1f}")
    msg += f", acceptance {float(data['accepted'].mean()):.3f}"
    print(msg, flush=True)


# ---- exact-determinant HMC of det(M_ee)^gamma ---------------------------------------------------
def part_exact4(args, geo, device):
    gamma_ = Fraction(args.exponent)
    gen = torch.Generator(device=device).manual_seed(99)
    U = expi(0.6 * random_algebra(geo.link_shape(4), generator=gen, dtype=C, device=device))
    term = ExactDetTerm(args.mass, geo, gamma_)
    ld_ref = log_det_staggered(U, args.mass, geo)
    S = term.action(U)
    F = term.force(U)
    X = random_algebra(U.shape, generator=gen, dtype=C, device=device)
    eps = 1e-5
    fd = (term.action(SUN_mul(expi(eps * X), U)) - term.action(SUN_mul(expi(-eps * X), U))) / (2 * eps)
    an = link_sum(trace_product(F, X))
    print(f"  checks (gamma {gamma_}): |S + gamma slogdet| {float((S + float(gamma_) * ld_ref).abs().max()):.2e}; "
          f"force vs central difference max rel diff {float(((fd - an) / an).abs().max()):.2e}", flush=True)
    del U, F, X
    ham = Hamiltonian([([ExactDetTerm(args.mass, geo, gamma_)], 1), ([WilsonGaugeAction(args.beta, geo)], args.n_gauge)])
    U0, start = None, "cold"
    if args.start_links:
        U0, start = load_links(args.start_links, device)[:args.batch], args.start_links
    U, data, meta = run_chain(args, geo, device, ham, args.seed, args.budget, f"exact_g{gamma_}", args.n_steps,
                              U0=U0, start=start)
    meta["exponent"] = str(gamma_)
    save_run(args, f"exact4_{args.tag}_exact{args.suffix or ''}", U, data, meta)
    if args.budget_quenched > 0:
        ham = WilsonGaugeHamiltonian(args.beta, geo)
        U, data, meta = run_chain(args, geo, device, ham, args.seed + 1, args.budget_quenched, "quenched", args.n_steps)
        save_run(args, f"exact4_{args.tag}_quenched", U, data, meta)


# ---- RHMC ---------------------------------------------------------------------------------------
def part_rhmc4(args, geo, device):
    t0 = time.perf_counter()
    ham, fermion = rhmc_hamiltonian(args, geo)
    info = fermion.approximation_info()
    print(f"  RHMC built in {time.perf_counter() - t0:.1f} s: " + ", ".join(
        f"{k} x^{info[k]['power']} {info[k]['method']} degree {info[k]['degree']} error {info[k]['error']:.2e}"
        for k in ("action", "heatbath", "force")) + f"; interval {info['spectral_bounds']}; bias bound on "
        f"|log weight| {info['log_weight_error_bound']:.2e}", flush=True)
    U0, start = None, "cold"
    if args.start_links and "," in args.start_links:
        part_rhmc4_joint(args, geo, device, ham, info)
        return
    if args.start_links:
        U0, start = load_links(args.start_links, device)[:args.batch], args.start_links
    U, data, meta = run_chain(args, geo, device, ham, args.seed, args.budget, "rhmc" + (args.suffix or ""),
                              args.n_steps, U0=U0, start=start)
    meta.update(rhmc=info, solver_tol=args.solver_tol)
    save_run(args, f"rhmc4_{args.tag}{args.suffix or ''}", U, data, meta)


def part_rhmc4_joint(args, geo, device, ham, info):
    """Several chain groups in one batch (--start-links a,b,... and --suffix sa,sb,...): the chains
    are independent, so one process runs them together (the 4^4 RHMC costs the same per CG iteration
    at batch 64 and 128). Each group's columns and links are saved under its own suffix, as if it had
    run alone (a continuation of that group)."""
    starts, suffixes = args.start_links.split(","), (args.suffix or "").split(",")
    if len(starts) != len(suffixes):
        raise ValueError(f"--start-links has {len(starts)} files, --suffix {len(suffixes)} entries")
    parts = [load_links(s, device)[:args.batch] for s in starts]
    edges = np.cumsum([0] + [int(u.shape[0]) for u in parts])
    U, data, meta = run_chain(args, geo, device, ham, args.seed, args.budget, "rhmc_joint" + "+".join(suffixes),
                              args.n_steps, U0=torch.cat(parts), start="joint")
    for i, (start, suffix) in enumerate(zip(starts, suffixes)):
        cols = slice(int(edges[i]), int(edges[i + 1]))
        part = {k: (v[:, cols] if v.ndim == 2 else v) for k, v in data.items()}
        m = dict(meta, batch=int(edges[i + 1] - edges[i]), start=start, rhmc=info, solver_tol=args.solver_tol,
                 joint=dict(starts=starts, suffixes=suffixes, columns=[int(edges[i]), int(edges[i + 1])],
                            batch=int(edges[-1])))
        save_run(args, f"rhmc4_{args.tag}{suffix}", U[cols], part, m)


# ---- molecular dynamics checks ------------------------------------------------------------------
def part_md(args, geo, device):
    U = load_links(args.links, device)
    if args.max_batch and U.shape[0] > args.max_batch:
        U = U[:args.max_batch].contiguous()
    out = {"label": args.label, "batch": int(U.shape[0]), "tau": args.tau, "n_gauge": args.n_gauge}
    ham, fermion = rhmc_hamiltonian(args, geo)
    out["rhmc"] = fermion.approximation_info()
    for scheme, ns in (("omelyan", args.omelyan_steps), ("leapfrog", args.leapfrog_steps)):
        rows = []
        for n in ns:
            gen = torch.Generator(device=device).manual_seed(args.seed)
            ham.refresh(U, gen)
            P = random_momenta(U.shape, generator=gen, dtype=C, device=device)
            hmc = HMC(geo, ham, tau=args.tau, n_steps=n, integrator=scheme)
            t0 = now(device)
            U1, P1, _ = hmc.integrate(U, P)
            U1 = unitarize(U1)
            dH = ham.energy_difference(U, P, U1, P1).double().cpu().numpy()
            dt = now(device) - t0
            rms, rms_err = jackknife(lambda x: float(np.sqrt((x ** 2).mean())), dH)
            mean, mean_err = float(dH.mean()), float(dH.std(ddof=1) / math.sqrt(dH.size))
            rows.append(dict(n_steps=n, h=args.tau / n, dH_rms=rms, dH_rms_err=rms_err, dH_mean=mean,
                             dH_mean_err=mean_err, exp_mdH=float(np.exp(-dH).mean()), seconds=dt, **dH_stats(dH)))
            print(f"  {args.label} {scheme} n_steps {n:3d}: dH rms {rms:.3e} +- {rms_err:.1e}, <dH> {mean:.3e} +- "
                  f"{mean_err:.1e}, median |dH| {rows[-1]['median_abs']:.3e}, max dH {rows[-1]['max']:.3e}, "
                  f"<exp(-dH)> {rows[-1]['exp_mdH']:.4f}, {dt:.1f} s", flush=True)
        h = np.array([r["h"] for r in rows])
        rms = np.array([r["dH_rms"] for r in rows])
        slope = float(np.polyfit(np.log(h), np.log(rms), 1)[0]) if (rms > 0).all() else float("nan")
        ratios = [float(rms[i] / rms[i + 1]) for i in range(len(rms) - 1)]
        print(f"  {args.label} {scheme}: log-log slope of dH rms against h {slope:.2f} (2 expected); ratios at "
              f"h -> h/2 {['%.2f' % r for r in ratios]} (4 expected)", flush=True)
        out[scheme] = dict(rows=rows, slope=slope, ratios=ratios)
    rev = []
    for tol in (args.solver_tol, 1e-13):  # multishift CG always from zero
        gen = torch.Generator(device=device).manual_seed(args.seed + 7)
        h2, _ = rhmc_hamiltonian(args, geo, solver_tol=tol)
        h2.refresh(U, gen)
        P = random_momenta(U.shape, generator=gen, dtype=C, device=device)
        hmc = HMC(geo, h2, tau=args.tau, n_steps=args.n_steps, integrator="omelyan")
        U1, P1, _ = hmc.integrate(U, P)
        U2, P2, _ = hmc.integrate(U1, -P1)
        dHf = h2.energy_difference(U, P, U1, P1)
        dHb = h2.energy_difference(U1, -P1, U2, P2)
        r = dict(solver_tol=tol, max_dU=float((U2 - U).abs().max()), max_dP=float((P2 + P).abs().max()),
                 max_dH_closure=float((dHf + dHb).abs().max()), max_abs_dH=float(dHf.abs().max()))
        rev.append(r)
        print(f"  {args.label} reversibility (multishift from zero, tol {tol:g}): max|U2 - U| {r['max_dU']:.2e}, "
              f"max|P2 + P| {r['max_dP']:.2e}, max|dH_fwd + dH_back| {r['max_dH_closure']:.2e} "
              f"(max|dH_fwd| {r['max_abs_dH']:.2e})", flush=True)
    out["reversibility"] = rev
    save_json(out, Path(args.out) / f"md_{args.label}.json")


# ---- cost ---------------------------------------------------------------------------------------
def part_time(args, geo, device):
    """Seconds per trajectory, solves and CG iterations of the RHMC and of the N_f = 4 HMC (reference
    and fast path) from the same links, same integrator."""
    U0 = load_links(args.links, device)
    if args.max_batch and U0.shape[0] > args.max_batch:
        U0 = U0[:args.max_batch].contiguous()
    res = {"batch": int(U0.shape[0]), "lattice": [geo.T, geo.L], "n_steps": args.n_steps, "n_gauge": args.n_gauge}
    for kind in ("rhmc", "nf4_reference", "nf4_fast"):
        gen = torch.Generator(device=device).manual_seed(args.seed)
        if kind == "rhmc":
            ham, fermion = rhmc_hamiltonian(args, geo)
            res["rhmc_degrees"] = {k: fermion.approximation_info()[k]["degree"] for k in ("action", "heatbath", "force")}
        else:
            ham = nf4_hamiltonian(kind[4:], args, geo)
        hmc = HMC(geo, ham, tau=args.tau, n_steps=args.n_steps, integrator="omelyan")
        U, times, acc = U0, [], []
        for _ in range(args.n_traj):
            t0 = now(device)
            U, a, dH, stats = hmc.trajectory(U, gen)
            times.append(now(device) - t0)
            acc.append(float(a.double().mean()))
        st = ham.fermion.stats
        res[kind] = dict(seconds_per_traj=times, solves=st["solves"], cg_iterations=st["cg_iterations"],
                         cg_per_solve=st["cg_iterations"] / max(st["solves"], 1),
                         cg_per_traj=st["cg_iterations"] / args.n_traj, acceptance=acc,
                         seconds_per_cg_iter=sum(times) / max(st["cg_iterations"], 1))
        print(f"  time {args.label} {kind}: s/traj {['%.2f' % t for t in times]}, solves/traj "
              f"{st['solves'] / args.n_traj:.1f}, CG iterations/solve {res[kind]['cg_per_solve']:.1f}, CG "
              f"iterations/traj {res[kind]['cg_per_traj']:.0f}, whole trajectory per CG iteration "
              f"{res[kind]['seconds_per_cg_iter'] * 1e3:.3f} ms, acceptance {acc}", flush=True)
        del ham, hmc
        if device.type == "cuda":
            torch.cuda.empty_cache()
    save_json(res, Path(args.out) / f"time_{args.label}.json")


# ---- analysis -----------------------------------------------------------------------------------
def blocks(values, size=10, n=12):
    m = values.shape[0] // size
    return [float(values[i * size:(i + 1) * size].mean()) for i in range(min(m, n))]


def load_run(out, stem):
    with open(out / f"{stem}.json", encoding="utf-8") as handle:
        return dict(np.load(out / f"{stem}.npz")), json.load(handle)


def part_compare4(args):
    """Exact HMC of det^(1/2) against the RHMC runs at one (beta, mass): each chain group (a cold
    start and its continuations *_cont, *_cont2, ..., concatenated along the trajectory axis) cut at
    args.cut_cold from the cold start, args.cut_warm from thermalised links; errors by the Gamma
    method (S = 2). The differences are also given with the conservative error, the larger of the
    Gamma error and the error from the spread of the 128 chain means (the Gamma method underestimates
    tau_int on short chains), and for all RHMC runs with the default approximations combined
    (inverse-variance weights on the conservative errors)."""
    out = Path(args.out)
    exact = [f.stem for f in out.glob(f"exact4_{args.tag}_exact*.npz")
             if re.fullmatch(rf"exact4_{re.escape(args.tag)}_exact(_cont\d*)?", f.stem)]
    groups = {"exact": exact, "quenched": [f"exact4_{args.tag}_quenched"]}
    for f in sorted(out.glob(f"rhmc4_{args.tag}*.npz")):
        name = f.stem[len(f"rhmc4_{args.tag}"):]
        base = re.sub(r"_cont\d*$", "", name)
        groups.setdefault("rhmc" + base, []).append(f.stem)
    for k in groups:  # the start first, then its continuations _cont, _cont2, ...
        groups[k] = sorted(groups[k], key=lambda s: (re.search(r"_cont(\d*)$", s) is not None,
                                                     int(re.search(r"_cont(\d*)$", s).group(1) or 1)
                                                     if re.search(r"_cont(\d*)$", s) else 0))
    summary = {}
    print(f"  compare4 at {args.tag} (cut {args.cut_cold} trajectories from the cold start; Gamma method, S = 2)")
    for label, stems in groups.items():
        parts = [load_run(out, s) for s in stems if (out / f"{s}.npz").exists()]
        if not parts:
            continue
        cold = parts[0][1].get("start", "cold") == "cold"
        data = {k: np.concatenate([p[0][k] for p in parts], axis=0) for k in OBS}
        wall = np.concatenate([p[0]["wall"][1:] for p in parts])
        solves = np.concatenate([p[0]["solves"] for p in parts])
        cg_iter = np.concatenate([p[0]["cg_iter"] for p in parts])
        cut = args.cut_cold if cold else args.cut_warm
        n = data["plaquette"].shape[0]
        if n - cut < 10:
            print(f"  {label}: {n} rows, fewer than 10 after the cut {cut}: skipped")
            continue
        meta = parts[0][1]
        print(f"  {label}: {' + '.join(str(p[1]['n_rows']) for p in parts)} rows x {meta['batch']} chains, cut {cut}, "
              f"n_steps {meta['n_steps']}, start {meta.get('start')}")
        print(f"    P per 10 trajectories: {' '.join('%.4f' % v for v in blocks(data['plaquette'], 10, 40))}")
        s = {}
        for name in OBS:
            if name == "dH":
                continue
            v = data[name][cut:]
            half = v.shape[0] // 2
            s[name] = gamma(v)
            s[name + "_first_half"] = gamma(v[:half])
            s[name + "_second_half"] = gamma(v[half:])
            print(f"    {name:9s} {fmt(s[name])}   first half {fmt(s[name + '_first_half'])}   second half "
                  f"{fmt(s[name + '_second_half'])}")
        dH = data["dH"][cut:]
        s["dH_rms"] = float(np.sqrt((dH ** 2).mean()))
        s["dH"] = dH_stats(dH.ravel())
        s["seconds_per_traj"] = float(wall.mean())
        s["n_measured"] = int(n - cut)
        if solves.sum() > 0:
            s["cg_per_solve"] = float(cg_iter.sum() / solves.sum())
            s["solves_per_traj"] = float(solves.mean())
            s["rhmc"] = meta.get("rhmc")
        print(f"    dH rms {s['dH_rms']:.3e}, median |dH| {s['dH']['median_abs']:.3e}, |dH| > 2: "
              f"{s['dH']['frac_gt_2']:.4f}, max {s['dH']['max']:.2e}; s/traj {s['seconds_per_traj']:.3f}"
              + (f", CG iterations/solve {s['cg_per_solve']:.1f}, solves/traj {s['solves_per_traj']:.1f}"
                 if "cg_per_solve" in s else ""))
        summary[label] = s
    def cons(x):  # conservative error: the larger of the Gamma and the replica-spread error
        return max(x.get("error") or 0.0, x.get("replica_error") or 0.0)

    if "exact" in summary:
        ex = summary["exact"]
        default = [k for k in summary if k.startswith("rhmc") and "_loose" not in k]
        if len(default) > 1:  # independent chains with the default approximations, combined
            comb = {}
            for name in ("plaquette", "logdet", "pbp"):
                xs = [summary[k][name] for k in default if cons(summary[k][name]) > 0]
                w = np.array([1.0 / cons(x) ** 2 for x in xs])
                v = np.array([x["value"] for x in xs])
                comb[name] = dict(value=float((w * v).sum() / w.sum()), error=float(w.sum() ** -0.5),
                                  replica_error=None, parts=default)
            summary["rhmc_combined"] = comb
        for other in [k for k in summary if k.startswith("rhmc")]:
            for name in ("plaquette", "logdet", "pbp"):
                a, b = summary[other][name], ex[name]
                if not a.get("error") or not b.get("error"):
                    continue
                d = a["value"] - b["value"]
                e = math.hypot(a["error"], b["error"])
                ec = math.hypot(cons(a), cons(b))
                summary.setdefault("differences", {})[f"{other}-exact:{name}"] = dict(
                    diff=d, error=e, sigma=d / e, error_conservative=ec, sigma_conservative=d / ec,
                    rel_error=ec / abs(b["value"]))
                print(f"  {other} - exact, {name:9s}: {d:+.2e} +- {e:.1e} ({d / e:+.2f} sigma; conservative "
                      f"+- {ec:.1e}, {d / ec:+.2f} sigma); precision of the test {100 * ec / abs(b['value']):.3f}% of "
                      f"the value")
        if "rhmc_combined" in summary:
            print("  rhmc_combined = " + " + ".join(summary["rhmc_combined"]["plaquette"]["parts"]) + ": " + ", ".join(
                f"{name} {summary['rhmc_combined'][name]['value']:.5f}({summary['rhmc_combined'][name]['error']:.1e})"
                for name in ("plaquette", "logdet", "pbp")))
        p2 = ex["plaquette"]
        nf4 = NF4_PLAQUETTE.get(round(float(args.mass), 6))
        q = summary.get("quenched", {}).get("plaquette")
        line = f"  plaquette ladder at {args.tag}: N_f = 2 (exact) {p2['value']:.5f}({p2['error']:.1e})"
        if nf4 is not None:
            line += (f", N_f = 4 (exact, section 5e) {nf4[0]:.5f}({nf4[1]:.1e}) [{(nf4[0] - p2['value']) / math.hypot(nf4[1], p2['error']):.0f} sigma "
                     f"above]")
        for qv, qe, src in ([(q["value"], q["error"], "this job")] if q and q.get("error") else []) + [
                (QUENCHED_5E[0], QUENCHED_5E[1], "section 5e")]:
            line += f", quenched ({src}) {qv:.5f}({qe:.1e}) [{(p2['value'] - qv) / math.hypot(qe, p2['error']):.0f} sigma below]"
        print(line)
        summary["ladder"] = line
    save_json(summary, out / f"compare4_{args.tag}_cut{args.cut_cold}.json")


# ---- main ---------------------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("exact4", "rhmc4", "md", "time", "compare4"))
    p.add_argument("--beta", type=float, default=5.2)
    p.add_argument("--mass", type=float, default=0.1)
    p.add_argument("--T", type=int, default=4)
    p.add_argument("--L", type=int, default=4)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--n-steps", type=int, default=12)
    p.add_argument("--n-gauge", type=int, default=3)
    p.add_argument("--therm", type=int, default=0, help="recorded only; the cut is applied by compare4")
    p.add_argument("--n-traj", type=int, default=100000)
    p.add_argument("--min-traj", type=int, default=5)
    p.add_argument("--budget", type=float, default=300.0)
    p.add_argument("--budget-quenched", type=float, default=0.0)
    p.add_argument("--exponent", type=str, default="1/2", help="exact4: gamma of det(M_ee)^gamma")
    p.add_argument("--flavours", type=int, default=2, help="RHMC: --staggered-flavours")
    p.add_argument("--solver-tol", type=float, default=1e-10)
    p.add_argument("--action-tol", type=float, default=None)
    p.add_argument("--max-iter", type=int, default=5000)
    p.add_argument("--n-pf", type=int, default=None)
    p.add_argument("--action-approx-tol", type=float, default=None)
    p.add_argument("--force-approx-tol", type=float, default=None)
    p.add_argument("--action-degree", type=int, default=None)
    p.add_argument("--heatbath-degree", type=int, default=None)
    p.add_argument("--force-degree", type=int, default=None)
    p.add_argument("--margin", type=float, default=None)
    p.add_argument("--links", type=str, default=None, help="md / time: links (.pt or a checkpoint prefix)")
    p.add_argument("--start-links", type=str, default=None, help="exact4 / rhmc4: start from these links")
    p.add_argument("--suffix", type=str, default=None)
    p.add_argument("--cut-cold", type=int, default=100)
    p.add_argument("--cut-warm", type=int, default=10, help="compare4: cut of runs started from thermalised links")
    p.add_argument("--max-batch", type=int, default=0)
    p.add_argument("--omelyan-steps", type=int, nargs=3, default=(8, 16, 32))
    p.add_argument("--leapfrog-steps", type=int, nargs=3, default=(16, 32, 64))
    p.add_argument("--label", type=str, default="md")
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--out", type=str, required=True)
    args = p.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    geo = Geometry(4, args.T, args.L, 3)
    print(f"=== part {args.part} {vars(args)} device {device}", flush=True)
    t0 = time.perf_counter()
    parts = {"exact4": lambda: part_exact4(args, geo, device), "rhmc4": lambda: part_rhmc4(args, geo, device),
             "md": lambda: part_md(args, geo, device), "time": lambda: part_time(args, geo, device),
             "compare4": lambda: part_compare4(args)}
    parts[args.part]()
    print(f"=== part {args.part} done in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
PYEOF

run_py() {  # run_py <lane> <log name> <seconds> <part> args...: one part on the lane's GPU, stopped at the deadline
  local lane="$1" log="$2" limit="$3"; shift 3
  (( limit > $(left) )) && limit=$(left)
  CUDA_VISIBLE_DEVICES=$(gpu "$lane") timeout "$limit" python "$PY" "$@" > "$OUT/log_${log}_${JOB}.txt" 2>&1
}

# unit tests in the background (CPU tests and the CUDA twins), summary at the end
UNIT_LOG="$OUT/units_${JOB}.txt"
if [[ "$UNITS" != "none" ]]; then
  # shellcheck disable=SC2086
  NPAR=12 MARGIN=60 bash job/debug_tests_fermions.sh $UNITS > "$UNIT_LOG" 2>&1 &
  UNIT_PID=$!
fi

PA=(--tag "$TAG_A" --out "$OUT" --beta "$BETA" --mass "$MASS_A")
PB=(--tag "$TAG_B" --out "$OUT" --beta "$BETA" --mass "$MASS_B")
EX_A="$OUT/exact4_${TAG_A}_exact_links.pt"; EX_B="$OUT/exact4_${TAG_B}_exact_links.pt"
RH_A="$OUT/rhmc4_${TAG_A}_links.pt"; RH_B="$OUT/rhmc4_${TAG_B}_links.pt"
LONG=$(( TOTAL_SECONDS - 120 ))

laneA() {
  case "$1" in
    0) run_py 0 exactA "$LONG" exact4 "${PA[@]}" --n-steps "$N_STEPS_EXACT" --budget "$EXACT_SECONDS" \
         --budget-quenched "$QUENCHED_SECONDS" --seed 2124 ;;
    1) run_py 1 rhmcA "$LONG" rhmc4 "${PA[@]}" --n-steps "$N_STEPS_A" --budget "$RHMC_SECONDS" --seed 3131 ;;
    2) run_py 2 exactB "$LONG" exact4 "${PB[@]}" --n-steps "$N_STEPS_EXACT" --budget "$EXACT_SECONDS" --seed 2125 ;;
    3) run_py 3 rhmcB "$LONG" rhmc4 "${PB[@]}" --n-steps "$N_STEPS_B" --budget "$RHMC_SECONDS" --seed 3132 ;;
  esac
  note_rc $? "lane $1 A"
}
laneB() {  # second job: md and cost at MASS_A, the cold RHMC chains continued, RHMC at MASS_B from the exact links
  case "$1" in
    0) [[ -f "$RH_A" ]] && run_py 0 mdA "$MD_SECONDS" md "${PA[@]}" --links "$RH_A" --n-steps "$N_STEPS_A" \
         --max-batch 64 --label "md_${TAG_A}" --seed 77
       note_rc $? "lane 0 B md"
       cost 0 ;;
    1) [[ -f "$RH_A" ]] && run_py 1 rhmcA_cont "$LONG" rhmc4 "${PA[@]}" --n-steps "$N_STEPS_A" \
         --budget "$RHMC_SECONDS" --seed 3231 --start-links "$RH_A" --suffix _cont
       note_rc $? "lane 1 B" ;;
    2) [[ -f "$EX_B" ]] && run_py 2 rhmcB_eq "$LONG" rhmc4 "${PB[@]}" --n-steps "$N_STEPS_B" \
         --budget "$RHMC_SECONDS" --seed 3233 --start-links "$EX_B" --suffix _from_exact
       note_rc $? "lane 2 B" ;;
    3) [[ -f "$RH_B" ]] && run_py 3 rhmcB_cont "$LONG" rhmc4 "${PB[@]}" --n-steps "$N_STEPS_B" \
         --budget "$RHMC_SECONDS" --seed 3232 --start-links "$RH_B" --suffix _cont
       note_rc $? "lane 3 B" ;;
  esac
}
laneC() {  # third job: md at MASS_B, loose approximations and RHMC at MASS_A from the exact links, cold chains at MASS_B continued
  case "$1" in
    0) [[ -f "$RH_B" ]] && run_py 0 mdB "$MD_SECONDS" md "${PB[@]}" --links "$RH_B" --n-steps "$N_STEPS_B" \
         --max-batch 64 --label "md_${TAG_B}" --seed 78
       note_rc $? "lane 0 C md"
       # shellcheck disable=SC2086
       [[ -f "$EX_B" ]] && run_py 0 looseB "$LONG" rhmc4 "${PB[@]}" --n-steps "$N_STEPS_B" \
         --budget "$(( RHMC_SECONDS - MD_SECONDS - 60 ))" --seed 3332 --start-links "$EX_B" --suffix _loose $LOOSE_ARGS
       note_rc $? "lane 0 C loose" ;;
    1) # shellcheck disable=SC2086
       [[ -f "$EX_A" ]] && run_py 1 looseA "$LONG" rhmc4 "${PA[@]}" --n-steps "$N_STEPS_A" --budget "$RHMC_SECONDS" \
         --seed 3331 --start-links "$EX_A" --suffix _loose $LOOSE_ARGS
       note_rc $? "lane 1 C" ;;
    2) [[ -f "$EX_A" ]] && run_py 2 rhmcA_eq "$LONG" rhmc4 "${PA[@]}" --n-steps "$N_STEPS_A" \
         --budget "$RHMC_SECONDS" --seed 3333 --start-links "$EX_A" --suffix _from_exact
       note_rc $? "lane 2 C" ;;
    3) local last="$OUT/rhmc4_${TAG_B}_cont_links.pt"
       [[ -f "$last" ]] && run_py 3 rhmcB_cont2 "$LONG" rhmc4 "${PB[@]}" --n-steps "$N_STEPS_B" \
         --budget "$RHMC_SECONDS" --seed 3234 --start-links "$last" --suffix _cont2
       note_rc $? "lane 3 C" ;;
  esac
}
laneD() {  # fourth job: more statistics, mostly at MASS_B (each chain continued from its last links)
  local src
  case "$1" in
    0) src="$OUT/rhmc4_${TAG_B}_cont2_links.pt"; [[ -f "$src" ]] && run_py 0 rhmcB_cont3 "$LONG" rhmc4 "${PB[@]}" \
         --n-steps "$N_STEPS_B" --budget "$RHMC_SECONDS" --seed 3434 --start-links "$src" --suffix _cont3 ;;
    1) src="$OUT/rhmc4_${TAG_B}_from_exact_links.pt"; [[ -f "$src" ]] && run_py 1 rhmcB_eq_cont "$LONG" rhmc4 "${PB[@]}" \
         --n-steps "$N_STEPS_B" --budget "$RHMC_SECONDS" --seed 3435 --start-links "$src" --suffix _from_exact_cont ;;
    2) # shellcheck disable=SC2086
       src="$OUT/rhmc4_${TAG_B}_loose_links.pt"; [[ -f "$src" ]] && run_py 2 looseB_cont "$LONG" rhmc4 "${PB[@]}" \
         --n-steps "$N_STEPS_B" --budget "$RHMC_SECONDS" --seed 3436 --start-links "$src" --suffix _loose_cont $LOOSE_ARGS ;;
    3) # the exact chain at MASS_B continued for EXACT_D_SECONDS (about 20 tau_int), then an RHMC chain from its last
       # links: a start independent of the other runs from the exact links
       [[ -f "$EX_B" ]] && run_py 3 exactB_cont "$LONG" exact4 "${PB[@]}" --n-steps "$N_STEPS_EXACT" \
         --budget "$EXACT_D_SECONDS" --seed 2225 --start-links "$EX_B" --suffix _cont
       note_rc $? "lane 3 D exact"
       src="$OUT/exact4_${TAG_B}_exact_cont_links.pt"; [[ -f "$src" ]] && run_py 3 rhmcB_eq2 "$LONG" rhmc4 "${PB[@]}" \
         --n-steps "$N_STEPS_B" --budget "$(( RHMC_SECONDS - EXACT_D_SECONDS - 30 ))" --seed 3438 --start-links "$src" \
         --suffix _from_exact2 ;;
  esac
  note_rc $? "lane $1 D"
}
chain_name() {  # chain_name <stem> <i>: file i of a chain (0: <stem>, 1: <stem>_cont, i > 1: <stem>_cont<i>)
  case "$2" in 0) echo "$1" ;; 1) echo "${1}_cont" ;; *) echo "${1}_cont$2" ;; esac
}
chain_length() {  # chain_length <stem>: files of the chain with saved links in OUT
  local i=0
  while [[ -f "$OUT/$(chain_name "$1" "$i")_links.pt" ]]; do i=$(( i + 1 )); done
  echo "$i"
}
last_links() {  # last_links <stem>: the links of the last file of the chain <stem> ("" if none)
  local n; n=$(chain_length "$1")
  (( n > 0 )) && echo "$OUT/$(chain_name "$1" $(( n - 1 )))_links.pt"
}
plan_group() {  # plan_group <group>: sets G_PART G_SRC G_SUFFIX G_SEED G_LOOSE for the next file of the group
  local prefix="rhmc4_${TAG_B}" base gi n
  G_PART=rhmc4; G_LOOSE=0
  case "$1" in
    cold) base="$prefix"; gi=1 ;;
    from_exact) base="${prefix}_from_exact"; gi=2 ;;
    from_exact2) base="${prefix}_from_exact2"; gi=3 ;;
    loose) base="${prefix}_loose"; gi=4; G_LOOSE=1 ;;
    warm) base="${prefix}_warm"; gi=5 ;;
    exact) G_PART=exact4; prefix="exact4_${TAG_B}_exact"; base="$prefix"; gi=6 ;;
    from_exact3) base="${prefix}_from_exact3"; gi=7 ;;
    *) echo "=== part E: unknown group $1"; return 1 ;;
  esac
  n=$(chain_length "$base")
  G_SRC=$(last_links "$base")
  # the first file of warm / from_exact3 starts from the last links of the loose / exact chain
  if [[ -z "$G_SRC" && "$1" == warm ]]; then G_SRC=$(last_links "${prefix}_loose"); fi
  if [[ -z "$G_SRC" && "$1" == from_exact3 ]]; then G_SRC=$(last_links "exact4_${TAG_B}_exact"); fi
  [[ -n "$G_SRC" ]] || { echo "=== part E: nothing to continue for $1 ($base)"; return 1; }
  local stem; stem=$(chain_name "$base" "$n")
  G_SUFFIX="${stem#"$prefix"}"
  # [:·:]   a new seed for every file of every chain
  G_SEED=$(( SEED_E + 100 * n + gi ))
}
laneE() {  # laneE <group>[+<group>...] <gpu>: one more file of each chain group at MASS_B (part E); groups
  # joined by + run as one batch (RHMC groups with the same approximations only), saved per group
  local spec="$1" lane="$2" g srcs=() sfx=() seed="" loose="" budget="$RHMC_SECONDS" n_steps="$N_STEPS_B" extra=()
  for g in ${spec//+/ }; do
    plan_group "$g" || { note_rc 2 "part E $spec"; return; }
    if [[ "$spec" == *+* ]] && { [[ "$G_PART" != rhmc4 ]] || [[ -n "$loose" && "$loose" != "$G_LOOSE" ]]; }; then
      echo "=== part E: $spec: only RHMC groups with the same approximations can share a batch"
      note_rc 2 "part E $spec"; return
    fi
    srcs+=("$G_SRC"); sfx+=("$G_SUFFIX"); loose="$G_LOOSE"
    [[ -n "$seed" ]] || seed=$(( G_SEED + ( ${#spec} > ${#g} ? 1000 : 0 ) ))
    echo "=== part E: $g from ${G_SRC##*/} into suffix ${G_SUFFIX} (GPU $(gpu "$lane"))"
  done
  [[ "$G_PART" == exact4 ]] && { budget="$EXACT_E_SECONDS"; n_steps="$N_STEPS_EXACT"; }
  (( loose )) && read -r -a extra <<< "$LOOSE_ARGS"
  local IFS=,
  echo "=== part E: $spec seed $seed budget $budget s"
  run_py "$lane" "E_${spec}" "$LONG" "$G_PART" "${PB[@]}" --n-steps "$n_steps" --budget "$budget" --seed "$seed" \
    --start-links "${srcs[*]}" --suffix "${sfx[*]}" "${extra[@]}"
  note_rc $? "part E $spec"
}
cost() {  # cost <lane>: seconds per trajectory against the N_f = 4 HMC at 4^4 and 8^4, the 8^4 driver run
  local lane="$1"
  [[ -f "$EX_A" ]] && run_py "$lane" time4 600 time "${PA[@]}" --links "$EX_A" --max-batch 64 --n-steps 16 \
    --n-traj 3 --label "time4_${TAG_A}" --seed 79
  note_rc $? "lane $lane time4"
  [[ -f "${START8}.json" ]] && run_py "$lane" time8 600 time "${PA[@]}" --T 8 --L 8 --links "$START8" --n-steps 24 \
    --n-gauge 4 --n-traj 2 --label "time8_${TAG_A}" --seed 80
  note_rc $? "lane $lane time8"
  if [[ -f "${START8}.json" ]]; then
    local d8="$OUT/s8_${TAG_A}_nf2"
    local common=(--device cuda --seed 4321 --out "$d8" --D 4 --T 8 --L 8 --N 3 --fermions staggered
                  --staggered-flavours 2 --beta "$BETA" --mass "$MASS_A" --batch 16 --tau 1.0 --n-steps 24
                  --n-gauge-substeps 4 --integrator omelyan --start-config "$START8" --checkpoint-every 2)
    CUDA_VISIBLE_DEVICES=$(gpu "$lane") timeout "$(left)" python main/main_hmc.py "${common[@]}" --n-traj 2 --overwrite \
      > "$OUT/log_driver8_${JOB}.txt" 2>&1
    note_rc $? "lane $lane driver8 (2 trajectories)"
    CUDA_VISIBLE_DEVICES=$(gpu "$lane") timeout "$(left)" python main/main_hmc.py "${common[@]}" --n-traj 4 --resume \
      >> "$OUT/log_driver8_${JOB}.txt" 2>&1
    note_rc $? "lane $lane driver8 resume (to 4)"
  fi
}

if has E && [[ -n "$E_FROM" ]]; then
  for f in "$E_FROM"/rhmc4_"${TAG_B}"* "$E_FROM"/exact4_"${TAG_B}"_*; do
    [[ -f "$f" ]] && cp -n "$f" "$OUT/"
  done
  echo "=== part E: the $TAG_B files of $E_FROM copied into $OUT (existing files kept)"
fi

LANE_PIDS=()
for lane in 0 1 2 3; do
  {
    has A && laneA "$lane"
    has B && laneB "$lane"
    has C && laneC "$lane"
    has D && laneD "$lane"
  } > "$OUT/lane${lane}_${JOB}.txt" 2>&1 &
  LANE_PIDS+=($!)
done
if has E; then
  for entry in $E_LANES; do
    laneE "${entry%%:*}" "${entry##*:}" > "$OUT/laneE_${entry%%:*}_${JOB}.txt" 2>&1 &
    LANE_PIDS+=($!)
  done
fi
wait "${LANE_PIDS[@]}"
FAILED=0
for lane in 0 1 2 3; do echo "=== lane $lane"; cat "$OUT/lane${lane}_${JOB}.txt"; done
for f in "$OUT"/laneE_*_"${JOB}".txt; do [[ -f "$f" ]] && { echo "=== ${f##*/}"; cat "$f"; }; done
grep -q "rc [1-9]" "$OUT"/lane*_"${JOB}".txt && FAILED=1

for log in "$OUT"/log_*_"${JOB}".txt; do
  [[ -f "$log" ]] || continue
  echo "=== $log"
  cat "$log"
done

echo "=== compare4 $(date -Is)"
for tag in "$TAG_A" "$TAG_B"; do
  for cut in 100 60; do
    [[ -f "$OUT/exact4_${tag}_exact.npz" ]] && { python "$PY" compare4 --tag "$tag" --out "$OUT" --mass "${tag##*_m}" \
      --cut-cold "$cut" || FAILED=1; }
  done
done
for f in "$OUT"/md_*.json "$OUT"/time_*.json; do [[ -f "$f" ]] && echo "=== $f" && cat "$f"; done
if [[ -f "$OUT/s8_${TAG_A}_nf2/run_meta.json" ]]; then
  python - "$OUT/s8_${TAG_A}_nf2/run_meta.json" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))
s, r = m["summary"], m["run"]
print("=== driver8 run_meta: n_flavours", r["n_flavours"], "segments", len(r["segments"]), "trajectories",
      m["trajectories_done"], "s/traj", s.get("seconds_per_traj"), "s/solve", s.get("seconds_per_solve"),
      "CG/solve", s.get("cg_iter_per_solve"), "solves/traj", s.get("solves_per_traj"))
print("=== driver8 rhmc", json.dumps(r.get("rhmc")))
EOF
fi
if [[ "$UNITS" != "none" ]]; then
  wait "$UNIT_PID"; urc=$?
  echo "=== units (rc $urc)"
  sed -n '/^=== tests done/,$p' "$UNIT_LOG"
  (( urc != 0 )) && FAILED=1
fi
echo "=== done $(date -Is) failed=$FAILED"
exit $FAILED
