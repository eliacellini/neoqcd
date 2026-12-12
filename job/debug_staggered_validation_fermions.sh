#!/bin/bash
#SBATCH --account=INF26_sft
#SBATCH --job-name=neoqcd-staggered-validation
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
# GPU validation of the N_f = 4 staggered HMC (one even-site staggered pseudofermion, Wilson gauge
# action; doc/fermions.md, section 5e). Measurement only: no source file is changed. Before the
# lanes, `mkstart8` writes a disordered 8^4 start (links exp(i eps X), X Gaussian in su(3), eps set
# so that the plaquette is TARGET_P8; a Haar start is useless: dH ~ 900 at 8^4, nothing accepted).
# Four lanes then run in parallel, lane k on GPU k mod (number of GPUs):
#   lane 0  exact4  exact-determinant HMC on T x L^3 = 4^4 at (BETA4, MASS4), batch 128, cold start:
#                   S = S_g - log det M_ee with the dense M_ee = m^2 + K_eo K_eo^dagger, its force
#                   by autograd through the Cholesky factorisation (checked against finite
#                   differences in the log), no pseudofermion and no CG anywhere; plus a quenched
#                   HMC at the same beta (size of the fermion effect); then
#           cost    operator throughput at 8^4 B16, 16^4 B1 and 16^4 B4: staggered M_ee (reference
#                   and half lattice) against the Wilson normal operator (half lattice and the fused
#                   CUDA kernel), site-updates per second; then, if in PARTS,
#           md8     dH at three step sizes (Omelyan, leapfrog) and reversibility at 8^4, and
#           time8   seconds per trajectory of the reference and fast paths at 8^4 (TIME8_TRAJ
#                   trajectories each), both from a copy of the cold 8^4 checkpoint taken at the
#                   start of the job; then, if in PARTS,
#           point4b exact HMC and fast pseudofermion HMC at a second 4^4 point (BETA4, MASS4B),
#                   both from the first 64 / 128 final configurations of the exact HMC at MASS4,
#                   --therm 30 (budgets EXACTB_SECONDS, PFB_SECONDS).
# PARTS="point4c" replaces the four lanes by longer runs at (BETA4, MASS4B), C_SECONDS each, files
# tagged cont_*: lane 0 continues the exact HMC of point4b, lane 1 its fast pseudofermion HMC; lane 2
# (reference path, --therm 10) and lane 3 (fast path at 24 steps, --therm 10) start from the exact
# HMC's final links.
#   lane 1  pf4     the pseudofermion HMC at the 4^4 point, fast path (FastStaggeredHamiltonian) and
#                   reference path (StaggeredHamiltonian), batch 64, cold start, with the exact log
#                   det M_ee and Tr M_ee^-1 of every configuration; then
#           md4     dH at three step sizes and the reversibility round trip from the final links; then
#           pfeq4   (if in PARTS) both paths again from thermalised links (fast: the first 64 final
#                   configurations of the exact HMC; reference: the final links of the fast run),
#                   --therm 5, budgets PFEQ_FAST_SECONDS and PFEQ_REF_SECONDS (files pf4_*_eq.*).
#   lane 2  run8    main/main_hmc.py --fermions staggered --fast at 8^4 (BETA8, MASS8), batch 16,
#                   cold start, --therm 0 (the cut is applied by analyse8), checkpoints every 10
#                   trajectories, stopped after RUN8_SECONDS (resubmitting resumes it).
#   lane 3  run8    the same from the disordered start (--start-config) with another seed.
# After the lanes: compare4 (Gamma method: exact HMC against pseudofermion HMC, both paths; cold
# starts cut at 60 trajectories: from a cold start the fraction of configurations with a low log det
# M_ee, ~5% in equilibrium, is 15-25% at trajectories 10-30 and relaxes slowly) and
# analyse8 (thermalisation of the 8^4 runs, Gamma-method plaquette for several cuts, cost).
# Parts whose outputs exist from an earlier job are analysed again (outputs accumulate in OUT).
#
# Environment (defaults): PARTS ("exact4 cost pf4 run8"; md8 time8 optional), BETA4 (5.2), MASS4
# (0.1), BETA8 (5.2), MASS8 (0.1), N_STEPS4 (16, pseudofermion HMC), N_STEPS_EXACT (8), N_STEPS8
# (24), TARGET_P8 (0.4), RUN8_SECONDS (1440), EXACT_SECONDS (480), QUENCHED_SECONDS (60),
# PF_FAST_SECONDS (330), PF_REF_SECONDS (540), PFEQ_FAST_SECONDS (480), PFEQ_REF_SECONDS (780),
# MASS4B (0.05), EXACTB_SECONDS (420), PFB_SECONDS (360), C_SECONDS (1380), TIME8_TRAJ (2), TOTAL_SECONDS (1560: every lane is
# stopped by then; the analysis follows), OUT (output/staggered_validation).
# Outputs in OUT: exact4_* / pf4_* (.npz per-trajectory data, .json metadata), md_*.json,
# time8_*.json, cost.json, compare4_*.json, analyse8_*.json, s8_<point>_<cold|disordered>/
# (main_hmc.py runs, log.txt), logs log_<part>_<job>.txt; the summaries are printed in the job log.
# Usage: sbatch --chdir=$PWD -J ferm-stag-val job/debug_staggered_validation_fermions.sh
#        PARTS="pfeq4 run8 md8 time8 point4b" sbatch --chdir=$PWD -J ferm-stag-val2 job/debug_staggered_validation_fermions.sh
#        PARTS="point4c" sbatch --chdir=$PWD -J ferm-stag-val3 job/debug_staggered_validation_fermions.sh

set -uo pipefail

module load profile/deeplrn
module load cineca-ai/
source /leonardo_work/INF26_sft/ecellini/neoqcd/.sunenv/bin/activate
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
mkdir -p reports
export OMP_NUM_THREADS=2

JOB="${SLURM_JOB_ID:-manual}"
PARTS=" ${PARTS:-exact4 cost pf4 run8} "
BETA4="${BETA4:-5.2}"; MASS4="${MASS4:-0.1}"; N_STEPS4="${N_STEPS4:-16}"; N_STEPS_EXACT="${N_STEPS_EXACT:-8}"
BETA8="${BETA8:-5.2}"; MASS8="${MASS8:-0.1}"; N_STEPS8="${N_STEPS8:-24}"; TARGET_P8="${TARGET_P8:-0.4}"
RUN8_SECONDS="${RUN8_SECONDS:-1440}"
EXACT_SECONDS="${EXACT_SECONDS:-480}"; QUENCHED_SECONDS="${QUENCHED_SECONDS:-60}"
PF_FAST_SECONDS="${PF_FAST_SECONDS:-330}"; PF_REF_SECONDS="${PF_REF_SECONDS:-540}"; TIME8_TRAJ="${TIME8_TRAJ:-2}"
PFEQ_FAST_SECONDS="${PFEQ_FAST_SECONDS:-480}"; PFEQ_REF_SECONDS="${PFEQ_REF_SECONDS:-780}"
MASS4B="${MASS4B:-0.05}"; EXACTB_SECONDS="${EXACTB_SECONDS:-420}"; PFB_SECONDS="${PFB_SECONDS:-360}"
C_SECONDS="${C_SECONDS:-1380}"
TOTAL_SECONDS="${TOTAL_SECONDS:-1560}"
OUT="${OUT:-output/staggered_validation}"
mkdir -p "$OUT"
TAG4="b${BETA4}_m${MASS4}"
TAG8="b${BETA8}_m${MASS8}"
TAG4B="b${BETA4}_m${MASS4B}"
TAG4C="cont_b${BETA4}_m${MASS4B}"  # not a prefix of TAG4B: compare4 globs pf4_<tag>_*

echo "=== worktree $PWD commit $(git rev-parse HEAD) ($(git status --porcelain --untracked-files=no | wc -l) modified tracked files)"
echo "=== node $(hostname) job $JOB parts:${PARTS}$(date -Is)"
echo "=== 4^4: beta $BETA4 mass $MASS4 n_steps $N_STEPS4 (exact HMC $N_STEPS_EXACT); 8^4: beta $BETA8 mass $MASS8 n_steps $N_STEPS8"
NGPU=$(python -c 'import torch; print(max(torch.cuda.device_count(), 1))')
echo "=== python $(python -c 'import sys, torch; print(sys.version.split()[0], "torch", torch.__version__)') GPUs $NGPU"
nvidia-smi -L || true

has() { [[ "$PARTS" == *" $1 "* ]]; }
gpu() { echo $(( $1 % NGPU )); }
left() { local r=$(( TOTAL_SECONDS - SECONDS )); (( r < 10 )) && r=10; echo "$r"; }
note_rc() { echo "=== $2 rc $1 $(date -Is)"; }

PY="$OUT/validate_staggered_${JOB}.py"
cat > "$PY" <<'PYEOF'
"""GPU validation of the N_f = 4 staggered HMC (written by job/debug_staggered_validation_fermions.sh).

Parts (first argument): exact4, pf4, md (md4 / md8), time8, mkstart, cost, compare4, analyse8; see
the job script. Conventions: neoqcd.fermions.staggered (D = m + K, eta phases, antiperiodic in
time), neoqcd.fermions.staggered_pseudofermion (S_pf = phi^dagger M_ee^-1 phi, weight det M_ee =
det D, N_f = 4 in 4D). Observables per configuration:
    plaquette  <Re tr U_p / N> over all plaquettes;
    logdet     log det M_ee (dense Cholesky M_ee = L L^dagger: 2 sum log L_ii);
    pbp        <psibar psi> = Tr D^-1 / V = 2 m Tr M_ee^-1 / V (per staggered field, colour
               traced; Tr[K f(K^2)] = 0 and Tr M_oo^-1 = Tr M_ee^-1), Tr M_ee^-1 = ||L^-1||_F^2.
"""

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT = Path.cwd()
for _sub in ("src", "main"):
    if str(ROOT / _sub) not in sys.path:
        sys.path.insert(0, str(ROOT / _sub))

from neoqcd.fermions._gauge import (  # noqa: E402
    SUN_dagger,
    SUN_haar,
    SUN_identity,
    SUN_mul,
    mean_plaquette,
    plaquette_fields,
)
from neoqcd.fermions.algebra import (  # noqa: E402
    expi,
    project_hermitian_traceless,
    random_algebra,
    trace_product,
    unitarize,
)
from neoqcd.fermions.exact import _site_tables  # noqa: E402
from neoqcd.fermions.fast_terms import FastStaggeredHamiltonian, HalfLatticeStaggered  # noqa: E402
from neoqcd.fermions.hmc import (  # noqa: E402
    HMC,
    ActionTerm,
    Hamiltonian,
    WilsonGaugeAction,
    WilsonGaugeHamiltonian,
    link_sum,
    random_momenta,
)
from neoqcd.fermions.io import load_state, save_state  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402
from neoqcd.fermions.staggered import StaggeredDirac  # noqa: E402
from neoqcd.fermions.staggered_exact import (  # noqa: E402
    assemble_staggered_even_odd,
    assemble_staggered_hopping,
    log_det_staggered,
)
from neoqcd.fermions.staggered_pseudofermion import StaggeredHamiltonian  # noqa: E402

C = torch.complex128
OBS = ("plaquette", "logdet", "pbp", "accepted", "dH", "exp_mdH")


# ---- helpers ------------------------------------------------------------------------------------
def now(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def plaquette(U, geo):
    return mean_plaquette(plaquette_fields(U, geo.D), geo.N)


def cold_links(geo, B, device):
    return SUN_identity(geo.link_shape(B)[:-1], dtype=C, device=device)


def dense_M(U, mass, geo):
    """Dense M_ee = m^2 + K_eo K_eo^dagger (K_oe = -K_eo^dagger, K anti-hermitian), batched, the even
    sites in lexicographic order; differentiable in U (index_put, matmul)."""
    _, _, par = _site_tables(geo, U.device)
    even = (par == 0).nonzero().squeeze(-1)
    odd = (par == 1).nonzero().squeeze(-1)
    K_eo = assemble_staggered_hopping(U, geo, even, odd)
    eye = torch.eye(K_eo.shape[-2], dtype=U.dtype, device=U.device)
    return float(mass) ** 2 * eye + torch.matmul(K_eo, K_eo.conj().transpose(-1, -2))


def exact_observables(U, mass, geo, chunk=64):
    """(log det M_ee, Tr M_ee^-1) per configuration, float64 (B,), from the dense M_ee."""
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
    """S_det = -log det M_ee from the dense matrix, with its exact force: no pseudofermion, no CG.

    Force: autograd gives G = dS/dRe U + i dS/dIm U, so dS = Re sum conj(G) dU; with dU = i t X U,
    dS/dt = Re tr(i X U G^dagger) = tr(X F), F = project_hermitian_traceless(i U G^dagger), the
    convention of neoqcd.fermions.hmc (tr(F X) = d/dt S(e^{itX} U) at t = 0). Exactness of the HMC
    built on it needs only a reversible, volume-preserving MD map, which any force F(U) gives; a
    wrong force would only lower the acceptance (checked against finite differences anyway).
    """

    def __init__(self, mass, geo, chunk=64):
        self.mass = mass
        self.geo = geo
        self.chunk = chunk

    def action(self, U):
        return -exact_observables(U, self.mass, self.geo, self.chunk)[0]

    def force(self, U):
        out = []
        for s in range(0, U.shape[0], self.chunk):
            Us = U[s:s + self.chunk].detach()
            with torch.enable_grad():
                Ug = Us.clone().requires_grad_(True)
                L = torch.linalg.cholesky(dense_M(Ug, self.mass, self.geo))
                S = -2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1).real).sum()
                (G,) = torch.autograd.grad(S, Ug)
            out.append(project_hermitian_traceless(1j * SUN_mul(Us, SUN_dagger(G))))
        return torch.cat(out)


def make_hamiltonian(path, beta, mass, geo, n_gauge, **kw):
    if path == "fast":
        return FastStaggeredHamiltonian(beta, mass, geo, n_gauge_substeps=n_gauge, **kw)
    kw.pop("on_unconverged", None)  # the reference staggered term has no convergence policy
    return StaggeredHamiltonian(beta, mass, geo, n_gauge_substeps=n_gauge, **kw)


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
    """Gamma-method mean of an (n, B) array (main_hmc.gamma_summary) plus the replica-spread error."""
    from main_hmc import gamma_summary, robust_summary
    values = np.asarray(values, dtype=np.float64)
    out = gamma_summary(values, S)
    if values.shape[0] >= 2 and values.shape[1] >= 2:
        out["replica_error"] = robust_summary(values)["error"]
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
    """Jackknife error of fn over the leading axis of x (fn: array -> float)."""
    n = x.shape[0]
    full = fn(x)
    if n < 2:
        return full, float("nan")
    loo = np.array([fn(np.delete(x, i, axis=0)) for i in range(n)])
    return full, float(math.sqrt((n - 1) / n * ((loo - loo.mean()) ** 2).sum()))


def dH_stats(dH):
    """Robust summary of a sample of dH: quantiles and the tail fractions."""
    a = np.abs(dH)
    return dict(median_abs=float(np.median(a)), q90_abs=float(np.quantile(a, 0.9)), max=float(dH.max()),
                frac_gt_2=float((a > 2).mean()), frac_gt_10=float((a > 10).mean()))


def run_chain(args, geo, device, ham, seed, budget, label, mass, n_steps, U0=None, start="cold"):
    """HMC chain with `ham` from a cold start (or from the links U0); exact observables of every
    configuration."""
    gen = torch.Generator(device=device).manual_seed(seed)
    U = cold_links(geo, args.batch, device) if U0 is None else U0.contiguous()
    hmc = HMC(geo, ham, tau=args.tau, n_steps=n_steps, integrator="omelyan")
    fermion = getattr(ham, "fermion", None)
    st = fermion.stats if fermion is not None else None
    rec = {k: [] for k in OBS}
    wall, solves, cg_iter, t_exact = [], [], [], []
    t_start = time.perf_counter()
    for it in range(args.therm + args.n_traj):
        if it >= args.therm + args.min_traj and time.perf_counter() - t_start > budget:
            break
        s0, i0 = (st["solves"], st["cg_iterations"]) if st is not None else (0, 0)
        t0 = now(device)
        U, acc, dH, stats = hmc.trajectory(U, gen)
        t1 = now(device)
        ld, tr = exact_observables(U, mass, geo)
        t_exact.append(now(device) - t1)
        wall.append(t1 - t0)
        solves.append(st["solves"] - s0 if st is not None else 0)
        cg_iter.append(st["cg_iterations"] - i0 if st is not None else 0)
        # [s0]->[s1]->[s1]->[s2]   a rejection repeats the state
        for name, value in (("plaquette", stats["plaquette"]), ("logdet", ld), ("pbp", pbp_of(tr, mass, geo)),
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
    meta = dict(kind=label, beta=args.beta, mass=mass, batch=int(U.shape[0]), start=start, therm=args.therm,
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
    msg += f", acceptance after the cut {float(data['accepted'][meta['therm']:].mean()):.3f}"
    print(msg, flush=True)


# ---- exact-determinant HMC ----------------------------------------------------------------------
def part_exact4(args, geo, device):
    gen = torch.Generator(device=device).manual_seed(99)
    X0 = random_algebra(geo.link_shape(4), generator=gen, dtype=C, device=device)
    U = expi(0.6 * X0)  # rough links, not Haar: generic but not pathological
    M = dense_M(U, args.mass, geo)
    M_ref = assemble_staggered_even_odd(U, args.mass, geo)
    ld, tr = exact_observables(U, args.mass, geo)
    ld_ref = log_det_staggered(U, args.mass, geo)
    tr_ref = torch.linalg.inv(M_ref).diagonal(dim1=-2, dim2=-1).sum(-1).real
    print(f"  checks: |M - assemble_staggered_even_odd| {float((M - M_ref).abs().max()):.2e}; Cholesky log det "
          f"vs slogdet {float((ld - ld_ref).abs().max()):.2e}; Tr M^-1 vs inverse (rel) "
          f"{float(((tr - tr_ref) / tr_ref).abs().max()):.2e}", flush=True)
    term = ExactDetTerm(args.mass, geo)
    F = term.force(U)
    X = random_algebra(U.shape, generator=gen, dtype=C, device=device)
    eps = 1e-5
    fd = (term.action(SUN_mul(expi(eps * X), U)) - term.action(SUN_mul(expi(-eps * X), U))) / (2 * eps)
    an = link_sum(trace_product(F, X))
    print(f"  exact force vs central difference (eps {eps:g}): {fd.tolist()} vs {an.tolist()}, max rel diff "
          f"{float(((fd - an) / an).abs().max()):.2e}", flush=True)
    del U, M, M_ref, F, X
    # exact-determinant HMC: fermion term outside, gauge inside, as in StaggeredHamiltonian
    ham = Hamiltonian([([ExactDetTerm(args.mass, geo)], 1), ([WilsonGaugeAction(args.beta, geo)], args.n_gauge)])
    U0, start = None, "cold"
    if args.start_links:  # from thermalised links (of another point): no quenched run then
        U0, start = load_links(args.start_links, device)[:args.batch], args.start_links
    U, data, meta = run_chain(args, geo, device, ham, args.seed, args.budget, "exact", args.mass, args.n_steps,
                              U0=U0, start=start)
    save_run(args, f"exact4_{args.tag}_exact", U, data, meta)
    if U0 is not None:
        return
    ham = WilsonGaugeHamiltonian(args.beta, geo)
    U, data, meta = run_chain(args, geo, device, ham, args.seed + 1, args.budget_quenched, "quenched", args.mass,
                              args.n_steps)
    save_run(args, f"exact4_{args.tag}_quenched", U, data, meta)


# ---- pseudofermion HMC --------------------------------------------------------------------------
def part_pf4(args, geo, device):
    ham = make_hamiltonian(args.path, args.beta, args.mass, geo, args.n_gauge, solver_tol=args.solver_tol,
                           max_iter=args.max_iter, on_unconverged="raise")
    U0, start, suffix = None, "cold", ""
    if args.start_links:  # a continuation from thermalised links: the first --batch configurations
        U0, start, suffix = load_links(args.start_links, device)[:args.batch], args.start_links, "_eq"
    if args.suffix is not None:
        suffix = args.suffix
    U, data, meta = run_chain(args, geo, device, ham, args.seed, args.budget, f"pf_{args.path}{suffix}", args.mass,
                              args.n_steps, U0=U0, start=start)
    meta["solver_tol"] = args.solver_tol
    save_run(args, f"pf4_{args.tag}_{args.path}{suffix}", U, data, meta)


# ---- molecular dynamics checks ------------------------------------------------------------------
def md_checks(args, geo, device, U, label):
    """dH at three step sizes per integrator (same phi and P) and the reversibility round trip."""
    out = {"label": label, "batch": int(U.shape[0]), "tau": args.tau, "n_gauge": args.n_gauge, "path": args.path}
    for scheme, ns in (("omelyan", args.omelyan_steps), ("leapfrog", args.leapfrog_steps)):
        rows = []
        for n in ns:
            gen = torch.Generator(device=device).manual_seed(args.seed)
            ham = make_hamiltonian(args.path, args.beta, args.mass, geo, args.n_gauge, solver_tol=args.solver_tol,
                                   max_iter=args.max_iter, on_unconverged="raise")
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
            print(f"  {label} {scheme} n_steps {n:3d}: dH rms {rms:.3e} +- {rms_err:.1e}, <dH> {mean:.3e} +- "
                  f"{mean_err:.1e}, median |dH| {rows[-1]['median_abs']:.3e}, max dH {rows[-1]['max']:.3e}, "
                  f"{dt:.1f} s", flush=True)
        h = np.array([r["h"] for r in rows])
        slopes = {}
        for key in ("dH_rms", "median_abs"):
            y = np.array([r[key] for r in rows])
            slopes[key] = float(np.polyfit(np.log(h), np.log(y), 1)[0]) if (y > 0).all() else float("nan")
        rms = np.array([r["dH_rms"] for r in rows])
        ratios = [float(rms[i] / rms[i + 1]) for i in range(len(rms) - 1)]
        print(f"  {label} {scheme}: log-log slope against h: dH rms {slopes['dH_rms']:.2f}, median |dH| "
              f"{slopes['median_abs']:.2f} (2 expected); rms ratios at h -> h/2 {['%.2f' % r for r in ratios]} "
              f"(4 expected)", flush=True)
        out[scheme] = dict(rows=rows, slopes=slopes, ratios=ratios)
    rev = []
    for reuse, tol in ((False, 1e-13), (True, args.solver_tol)):
        gen = torch.Generator(device=device).manual_seed(args.seed + 7)
        ham = make_hamiltonian(args.path, args.beta, args.mass, geo, args.n_gauge, solver_tol=tol,
                               action_tol=min(tol, 1e-12), max_iter=args.max_iter, reuse_guess=reuse,
                               on_unconverged="warn")
        ham.refresh(U, gen)
        P = random_momenta(U.shape, generator=gen, dtype=C, device=device)
        hmc = HMC(geo, ham, tau=args.tau, n_steps=args.n_steps, integrator="omelyan")
        U1, P1, _ = hmc.integrate(U, P)
        U2, P2, _ = hmc.integrate(U1, -P1)
        dU = float((U2 - U).abs().max())
        dP = float((P2 + P).abs().max())
        dHf = ham.energy_difference(U, P, U1, P1)
        dHb = ham.energy_difference(U1, -P1, U2, P2)
        closure = float((dHf + dHb).abs().max())
        rev.append(dict(reuse_guess=reuse, solver_tol=tol, max_dU=dU, max_dP=dP, max_dH_closure=closure,
                        max_abs_dH=float(dHf.abs().max())))
        print(f"  {label} reversibility (reuse_guess {reuse}, tol {tol:g}): max|U2 - U| {dU:.2e}, "
              f"max|P2 + P| {dP:.2e}, max|dH_fwd + dH_back| {closure:.2e} (max|dH_fwd| {float(dHf.abs().max()):.2e})",
              flush=True)
    out["reversibility"] = rev
    return out


def load_links(path, device):
    if path.endswith(".pt") and not path.endswith("checkpoint.pt"):
        return torch.load(path, map_location="cpu").to(device)
    return load_state(path)[0].to(device)


def part_md(args, geo, device):
    U = load_links(args.links, device)
    if args.max_batch and U.shape[0] > args.max_batch:
        U = U[:args.max_batch].contiguous()
    save_json(md_checks(args, geo, device, U, args.label), Path(args.out) / f"md_{args.label}.json")


def part_time8(args, geo, device):
    """Seconds per trajectory and CG iterations per solve of both paths from the same links."""
    U0 = load_links(args.links, device)
    res = {}
    for path in ("fast", "reference"):
        gen = torch.Generator(device=device).manual_seed(args.seed)
        ham = make_hamiltonian(path, args.beta, args.mass, geo, args.n_gauge, solver_tol=args.solver_tol,
                               max_iter=args.max_iter, on_unconverged="raise")
        hmc = HMC(geo, ham, tau=args.tau, n_steps=args.n_steps, integrator="omelyan")
        U, times = U0, []
        for _ in range(args.n_traj):
            t0 = now(device)
            U, _, dH, stats = hmc.trajectory(U, gen)
            times.append(now(device) - t0)
        st = ham.fermion.stats
        res[path] = dict(seconds_per_traj=times, solves=st["solves"], cg_iterations=st["cg_iterations"],
                         force_evals_per_level=list(stats["force_evals"]),
                         cg_per_solve=st["cg_iterations"] / max(st["solves"], 1),
                         seconds_per_cg_iter=sum(times) / max(st["cg_iterations"], 1))
        print(f"  time8 {path}: s/traj {['%.2f' % t for t in times]}, CG iterations/solve "
              f"{res[path]['cg_per_solve']:.1f}, whole trajectory per CG iteration "
              f"{res[path]['seconds_per_cg_iter'] * 1e3:.3f} ms, force evaluations per level "
              f"{res[path]['force_evals_per_level']}", flush=True)
    gauge = WilsonGaugeAction(args.beta, geo)
    med, _ = timed(lambda: gauge.force(U0), device)
    res["gauge_force_seconds"] = med
    print(f"  time8 WilsonGaugeAction.force: {med * 1e3:.3f} ms per call", flush=True)
    save_json(res, Path(args.out) / f"time8_{args.label}.json")


def part_mkstart(args, geo, device):
    """Disordered start exp(i eps X) (X Gaussian in su(N), one per link), eps bisected so that the
    mean plaquette is args.target; written as a main_hmc.py checkpoint for --start-config."""
    gen = torch.Generator(device=device).manual_seed(args.seed)
    X = random_algebra(geo.link_shape(args.batch), generator=gen, dtype=C, device=device)
    lo, hi = 0.0, 3.0
    for _ in range(40):
        eps = 0.5 * (lo + hi)
        if float(plaquette(expi(eps * X), geo).mean()) > args.target:
            lo = eps
        else:
            hi = eps
    U = unitarize(expi(eps * X))
    P = plaquette(U, geo)
    save_state(Path(args.links), U, geometry=geo, beta=args.beta, fermions="staggered", trajectory=0,
               mass=args.mass, extra={"seed": args.seed, "disordered_eps": eps})
    print(f"  mkstart: eps {eps:.4f}, plaquette {float(P.mean()):.4f} (min {float(P.min()):.4f}, max "
          f"{float(P.max()):.4f}) -> {args.links}", flush=True)


# ---- operator cost ------------------------------------------------------------------------------
def timed(fn, device, trials=5, target=0.2):
    fn()
    t0 = now(device)
    fn()
    single = max(now(device) - t0, 1e-6)
    k = max(1, int(target / single))
    times = []
    for _ in range(trials):
        t0 = now(device)
        for _ in range(k):
            fn()
        times.append((now(device) - t0) / k)
    return float(np.median(times)), float(np.min(times))


def part_cost(args, device):
    from neoqcd.fermions.fast import HalfLatticeWilson
    rows = []
    for T, L, B in ((8, 8, 16), (16, 16, 1), (16, 16, 4)):
        geo = Geometry(4, T, L, 3)
        g = torch.Generator(device=device).manual_seed(5)
        U = SUN_haar(geo.link_shape(B)[:-1], device=device, dtype=C, generator=g)
        V = geo.volume
        ops = []
        eo = StaggeredDirac(U, args.mass, geo).even_odd()
        chi = eo.even(torch.randn(geo.staggered_shape(B), dtype=C, device=device, generator=g))
        ops.append(("staggered", "reference M_ee (2 hops)", lambda: eo.apply(chi)))
        op = HalfLatticeStaggered(U, args.mass, geo)
        x = torch.randn(op.field_shape, dtype=C, device=device, generator=g)
        ops.append(("staggered", "half-lattice M_ee (2 hops)", lambda: op.apply(x)))
        ops.append(("staggered", "half-lattice hop", lambda: op.hop(x, 1)))
        w = HalfLatticeWilson(U, args.kappa, geo)
        y = torch.randn(w.field_shape, dtype=C, device=device, generator=g)
        ops.append(("wilson", "half-lattice normal (4 hops)", lambda: w.normal(y)))
        ops.append(("wilson", "half-lattice hop", lambda: w.hop(y, 1)))
        try:
            from neoqcd.fermions.fused import FusedHalfLatticeWilson
            f = FusedHalfLatticeWilson(U, args.kappa, geo, kernel="cuda", strict=True)
            ops.append(("wilson", "fused CUDA normal (4 hops)", lambda: f.normal(y)))
            ops.append(("wilson", "fused CUDA hop", lambda: f.hop(y, 1)))
        except Exception as exc:  # no compiled kernel: report and go on
            print(f"  cost {T}x{L}^3 B{B}: fused Wilson kernel unavailable: {exc.__class__.__name__}: {exc}")
        for fermion, name, fn in ops:
            try:
                med, best = timed(fn, device)
            except Exception as exc:
                print(f"  cost {T}x{L}^3 B{B} {fermion} {name}: failed {exc.__class__.__name__}: {exc}")
                continue
            rows.append(dict(lattice=f"{T}x{L}^3", batch=B, fermion=fermion, op=name, seconds=med, best=best,
                             site_updates_per_s=V * B / med))
            print(f"  cost {T}x{L}^3 B{B:2d} {fermion:9s} {name:30s} {med * 1e3:8.3f} ms  "
                  f"{V * B / med:.3e} site-updates/s", flush=True)
        del U, eo, chi, op, x, w, y
        if device.type == "cuda":
            torch.cuda.empty_cache()
    save_json(rows, Path(args.out) / "cost.json")


# ---- analysis -----------------------------------------------------------------------------------
def blocks(values, size=10, n=12):
    """Means of consecutive blocks of `size` rows (all columns), the first n blocks."""
    m = values.shape[0] // size
    return [float(values[i * size:(i + 1) * size].mean()) for i in range(min(m, n))]


def part_compare4(args):
    out = Path(args.out)
    runs = {}
    stems = [("exact", f"exact4_{args.tag}_exact"), ("quenched", f"exact4_{args.tag}_quenched")]
    prefix = f"pf4_{args.tag}_"
    stems += [("hmc_" + f.stem[len(prefix):], f.stem) for f in sorted(out.glob(f"{prefix}*.npz"))]
    for label, stem in stems:
        if (out / f"{stem}.npz").exists():
            with open(out / f"{stem}.json", encoding="utf-8") as handle:
                runs[label] = (dict(np.load(out / f"{stem}.npz")), json.load(handle))
    if not runs:
        print("  compare4: no runs found")
        return
    summary = {}
    print(f"  compare4 at {args.tag} (cut: {args.cut_cold} trajectories for cold starts, the run's --therm for "
          f"continuations; errors: Gamma method, S = 2)")
    for label, (data, meta) in runs.items():
        cut = max(meta["therm"], args.cut_cold) if meta.get("start", "cold") == "cold" else meta["therm"]
        if data["plaquette"].shape[0] - cut < 10:
            print(f"  {label}: {meta['n_rows']} rows, fewer than 10 after the cut {cut}: skipped")
            continue
        print(f"  {label}: {meta['n_rows']} rows x {meta['batch']} chains, cut {cut}, n_steps {meta['n_steps']}")
        print(f"    P per 10 trajectories: {' '.join('%.4f' % v for v in blocks(data['plaquette'], 10, 20))}")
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
        s["seconds_per_traj"] = float(data["wall"][1:].mean())
        s["exact_seconds_per_traj"] = float(data["exact_seconds"].mean())
        if data["solves"].sum() > 0:
            s["cg_per_solve"] = float(data["cg_iter"].sum() / data["solves"].sum())
            s["solves_per_traj"] = float(data["solves"].mean())
        print(f"    dH rms {s['dH_rms']:.3e}, median |dH| {s['dH']['median_abs']:.3e}, |dH| > 2: "
              f"{s['dH']['frac_gt_2']:.4f}, > 10: {s['dH']['frac_gt_10']:.4f}, max {s['dH']['max']:.2e}; "
              f"s/traj {s['seconds_per_traj']:.3f} (+ {s['exact_seconds_per_traj']:.3f} exact observables)"
              + (f", CG iterations/solve {s['cg_per_solve']:.1f}, solves/traj {s['solves_per_traj']:.1f}"
                 if "cg_per_solve" in s else ""))
        summary[label] = s
    if "exact" in summary:
        ex = summary["exact"]
        for other in [k for k in summary if k != "exact"]:
            for name in ("plaquette", "logdet", "pbp"):
                a, b = summary[other][name], ex[name]
                if not a.get("error") or not b.get("error"):
                    continue
                d = a["value"] - b["value"]
                e = math.hypot(a["error"], b["error"])
                rel = e / abs(b["value"]) if b["value"] else float("nan")
                summary.setdefault("differences", {})[f"{other}-exact:{name}"] = dict(diff=d, error=e,
                                                                                      sigma=d / e, rel_error=rel)
                print(f"  {other} - exact, {name:9s}: {d:+.2e} +- {e:.1e} ({d / e:+.2f} sigma); "
                      f"precision of the test {100 * rel:.3f}% of the value")
    save_json(summary, out / f"compare4_{args.tag}.json")


def read_csv_tolerant(path):
    """Columns of an observables.csv (rows of the wrong length skipped), as float arrays."""
    import csv
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        rows = [r for r in reader if len(r) == len(header)]
    return {name: np.array([float(r[j]) if r[j] != "" else np.nan for r in rows]) for j, name in enumerate(header)}


def per_replica(cols, name, B):
    order = np.lexsort((cols["replica"], cols["traj"]))
    v = cols[name][order]
    n = v.size // B
    return v[:n * B].reshape(n, B)


def part_analyse8(args):
    out = Path(args.out)
    runs = {}
    for start in ("cold", "disordered"):
        d = out / f"s8_{args.tag}_{start}"
        if (d / "observables.csv").exists():
            cols = read_csv_tolerant(d / "observables.csv")
            B = int(cols["replica"].max()) + 1
            runs[start] = {k: per_replica(cols, k, B) for k in ("plaquette", "accepted", "exp_mdH", "dH", "wall_s",
                                                                "solves", "cg_iter", "solve_s")}
    if not runs:
        print("  analyse8: no runs found")
        return
    summary = {}
    for start, r in runs.items():
        n = r["plaquette"].shape[0]
        print(f"  8^4 {args.tag} {start}: {n} trajectories x {r['plaquette'].shape[1]} replicas")
        print(f"    P per 10 trajectories: {' '.join('%.4f' % v for v in blocks(r['plaquette'], 10, 60))}")
        print(f"    acceptance per 10 trajectories: {' '.join('%.2f' % v for v in blocks(r['accepted'], 10, 60))}")
    cuts = [c for c in (30, 60, 100, 150, 200, 300) if all(r["plaquette"].shape[0] - c >= 30 for r in runs.values())]
    for cut in cuts:
        line = {}
        for start, r in runs.items():
            q = {k: gamma(r[k][cut:]) for k in ("plaquette", "accepted", "exp_mdH")}
            dH = r["dH"][cut:]
            q.update(dH_rms=float(np.sqrt((dH ** 2).mean())), dH=dH_stats(dH.ravel()),
                     seconds_per_traj=float(r["wall_s"][cut:, 0].mean()),
                     solves_per_traj=float(r["solves"][cut:, 0].mean()),
                     cg_per_solve=float(r["cg_iter"][cut:, 0].sum() / r["solves"][cut:, 0].sum()),
                     seconds_per_cg_iter=float(r["solve_s"][cut:, 0].sum() / r["cg_iter"][cut:, 0].sum()))
            line[start] = q
            print(f"  cut {cut} {start}: P {fmt(q['plaquette'])}; acc {fmt(q['accepted'], 3)}; <exp(-dH)> "
                  f"{fmt(q['exp_mdH'], 3)}; dH rms {q['dH_rms']:.3f}, median |dH| {q['dH']['median_abs']:.3f}, "
                  f"max {q['dH']['max']:.2e}; s/traj {q['seconds_per_traj']:.2f}; solves/traj "
                  f"{q['solves_per_traj']:.1f}; CG/solve {q['cg_per_solve']:.1f}; ms per CG iteration (solve "
                  f"time) {1e3 * q['seconds_per_cg_iter']:.3f}")
        if len(runs) == 2:
            n = min(r["plaquette"].shape[0] for r in runs.values())
            both = np.concatenate([runs["cold"]["plaquette"][cut:n], runs["disordered"]["plaquette"][cut:n]], axis=1)
            line["combined"] = gamma(both)
            a, b = line["cold"]["plaquette"], line["disordered"]["plaquette"]
            if a.get("error") and b.get("error"):
                sig = (a["value"] - b["value"]) / math.hypot(a["error"], b["error"])
                print(f"  cut {cut} cold - disordered: {a['value'] - b['value']:+.5f} ({sig:+.2f} sigma); combined P "
                      f"{fmt(line['combined'])}")
        summary[str(cut)] = line
    save_json(summary, out / f"analyse8_{args.tag}.json")


# ---- main ---------------------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("exact4", "pf4", "md", "time8", "mkstart", "cost", "compare4", "analyse8"))
    p.add_argument("--beta", type=float, default=5.2)
    p.add_argument("--mass", type=float, default=0.1)
    p.add_argument("--kappa", type=float, default=0.153, help="Wilson operator of the cost part")
    p.add_argument("--T", type=int, default=4)
    p.add_argument("--L", type=int, default=4)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--n-steps", type=int, default=16)
    p.add_argument("--n-gauge", type=int, default=3)
    p.add_argument("--therm", type=int, default=30)
    p.add_argument("--n-traj", type=int, default=5000)
    p.add_argument("--min-traj", type=int, default=30)
    p.add_argument("--budget", type=float, default=300.0, help="seconds (exact4: the exact-determinant HMC)")
    p.add_argument("--budget-quenched", type=float, default=60.0)
    p.add_argument("--path", choices=("fast", "reference"), default="fast")
    p.add_argument("--solver-tol", type=float, default=1e-10)
    p.add_argument("--max-iter", type=int, default=5000)
    p.add_argument("--links", type=str, default=None, help="md / time8: links (.pt or a checkpoint); mkstart: output")
    p.add_argument("--target", type=float, default=0.4, help="mkstart: plaquette of the disordered start")
    p.add_argument("--start-links", type=str, default=None, help="exact4 / pf4: start from these links")
    p.add_argument("--suffix", type=str, default=None, help="pf4: file suffix (default _eq with --start-links)")
    p.add_argument("--cut-cold", type=int, default=60, help="compare4: thermalisation cut of cold-start runs")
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
    parts = {"exact4": lambda: part_exact4(args, geo, device), "pf4": lambda: part_pf4(args, geo, device),
             "md": lambda: part_md(args, geo, device), "time8": lambda: part_time8(args, geo, device),
             "mkstart": lambda: part_mkstart(args, geo, device), "cost": lambda: part_cost(args, device),
             "compare4": lambda: part_compare4(args), "analyse8": lambda: part_analyse8(args)}
    parts[args.part]()
    print(f"=== part {args.part} done in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
PYEOF

run_py() {  # run_py <lane> <log name> <part> args...: one part on the lane's GPU, stopped at the deadline
  local lane="$1" log="$2"; shift 2
  CUDA_VISIBLE_DEVICES=$(gpu "$lane") timeout "$(left)" python "$PY" "$@" > "$OUT/log_${log}_${JOB}.txt" 2>&1
}

DIS8="$OUT/start8_${TAG8}_disordered/checkpoint"
run8() {  # run8 <lane> <name> <seed> <start arguments...>: main_hmc.py at the 8^4 point (resumed if possible)
  local lane="$1" name="$2" seed="$3"; shift 3
  local dir="$OUT/s8_${TAG8}_${name}"
  local resume=()
  [[ -f "$dir/checkpoint.json" ]] && resume=(--resume)
  mkdir -p "$dir"
  local limit=$RUN8_SECONDS
  (( limit > $(left) )) && limit=$(left)
  CUDA_VISIBLE_DEVICES=$(gpu "$lane") timeout "$limit" python main/main_hmc.py --device cuda --seed "$seed" \
    --out "$dir" "${resume[@]}" --D 4 --T 8 --L 8 --N 3 --fermions staggered --beta "$BETA8" --mass "$MASS8" \
    --batch 16 --tau 1.0 --n-steps "$N_STEPS8" --n-gauge-substeps 4 --integrator omelyan "$@" \
    --therm 0 --n-traj 5000 --meas-every 10 --checkpoint-every 10 --fast >> "$dir/log.txt" 2>&1
  local rc=$?
  (( rc == 124 )) && rc=0  # stopped by the time limit, as intended
  return $rc
}

P4=(--tag "$TAG4" --out "$OUT" --beta "$BETA4" --mass "$MASS4" --T 4 --L 4)
P8=(--tag "$TAG8" --out "$OUT" --beta "$BETA8" --mass "$MASS8" --T 8 --L 8 --n-steps "$N_STEPS8" --n-gauge 4)

# the disordered 8^4 start (once) and a copy of the cold 8^4 checkpoint for md8 / time8
if has run8 && [[ ! -f "${DIS8}.json" ]]; then
  run_py 3 mkstart8 mkstart "${P8[@]}" --batch 16 --target "$TARGET_P8" --links "$DIS8" --seed 8642
  note_rc $? "mkstart8"; cat "$OUT/log_mkstart8_${JOB}.txt"
fi
SNAP8="$OUT/snap8_${TAG8}_cold_${JOB}/checkpoint"
if [[ -f "$OUT/s8_${TAG8}_cold/checkpoint.json" ]] && { has md8 || has time8; }; then
  mkdir -p "$(dirname "$SNAP8")"
  cp "$OUT/s8_${TAG8}_cold/checkpoint.pt" "$OUT/s8_${TAG8}_cold/checkpoint.json" "$(dirname "$SNAP8")/"
  echo "=== snapshot of the cold 8^4 checkpoint: $(grep -o '"trajectory": [0-9]*' "${SNAP8}.json")"
fi

lane0() {
  if has exact4; then
    run_py 0 exact4 exact4 "${P4[@]}" --batch 128 --therm 30 --n-steps "$N_STEPS_EXACT" --n-gauge 3 \
      --budget "$EXACT_SECONDS" --budget-quenched "$QUENCHED_SECONDS" --seed 2024
    note_rc $? "lane 0 exact4"
  fi
  if has cost; then run_py 0 cost cost --tag cost --out "$OUT" --mass "$MASS4"; note_rc $? "lane 0 cost"; fi
  if has md8 && [[ -f "${SNAP8}.json" ]]; then
    run_py 0 md8 md "${P8[@]}" --path fast --links "$SNAP8" --omelyan-steps 16 32 64 --leapfrog-steps 24 48 96 \
      --label "md8_${TAG8}_fast" --seed 78
    note_rc $? "lane 0 md8"
  fi
  if has time8 && [[ -f "${SNAP8}.json" ]]; then
    run_py 0 time8 time8 "${P8[@]}" --links "$SNAP8" --n-traj "$TIME8_TRAJ" --label "time8_${TAG8}" --seed 79
    note_rc $? "lane 0 time8"
  fi
  if has point4b && [[ -f "$OUT/exact4_${TAG4}_exact_links.pt" ]]; then
    local P4B=(--tag "$TAG4B" --out "$OUT" --beta "$BETA4" --mass "$MASS4B" --T 4 --L 4)
    local start="$OUT/exact4_${TAG4}_exact_links.pt"
    run_py 0 exact4b exact4 "${P4B[@]}" --batch 128 --therm 30 --n-steps "$N_STEPS_EXACT" --n-gauge 3 \
      --budget "$EXACTB_SECONDS" --seed 2025 --start-links "$start"
    note_rc $? "lane 0 exact4 at mass $MASS4B"
    run_py 0 pf4b pf4 "${P4B[@]}" --path fast --batch 64 --therm 30 --n-steps "$N_STEPS4" --n-gauge 3 \
      --budget "$PFB_SECONDS" --seed 3032 --start-links "$start"
    note_rc $? "lane 0 pf4 fast at mass $MASS4B"
  fi
}
lane1() {
  if has pf4; then
    run_py 1 pf4_fast pf4 "${P4[@]}" --path fast --batch 64 --therm 30 --n-steps "$N_STEPS4" --n-gauge 3 \
      --budget "$PF_FAST_SECONDS" --seed 3031
    note_rc $? "lane 1 pf4 fast"
    run_py 1 pf4_reference pf4 "${P4[@]}" --path reference --batch 64 --therm 30 --n-steps "$N_STEPS4" --n-gauge 3 \
      --budget "$PF_REF_SECONDS" --seed 4041
    note_rc $? "lane 1 pf4 reference"
    for path in fast reference; do
      if [[ -f "$OUT/pf4_${TAG4}_${path}_links.pt" ]]; then
        run_py 1 "md4_${path}" md "${P4[@]}" --path "$path" --links "$OUT/pf4_${TAG4}_${path}_links.pt" \
          --n-steps "$N_STEPS4" --n-gauge 3 --label "md4_${TAG4}_${path}" --seed 77
        note_rc $? "lane 1 md4 $path"
      fi
    done
  fi
}
lane1eq() {  # continuations from thermalised links: fast from the exact HMC's, reference from the fast run's
  if has pfeq4 && [[ -f "$OUT/exact4_${TAG4}_exact_links.pt" ]]; then
    run_py 1 pf4_fast_eq pf4 "${P4[@]}" --path fast --batch 64 --therm 5 --n-steps "$N_STEPS4" --n-gauge 3 \
      --budget "$PFEQ_FAST_SECONDS" --seed 5051 --start-links "$OUT/exact4_${TAG4}_exact_links.pt"
    note_rc $? "lane 1 pf4 fast continuation"
  fi
  if has pfeq4 && [[ -f "$OUT/pf4_${TAG4}_fast_links.pt" ]]; then
    run_py 1 pf4_reference_eq pf4 "${P4[@]}" --path reference --batch 64 --therm 5 --n-steps "$N_STEPS4" \
      --n-gauge 3 --budget "$PFEQ_REF_SECONDS" --seed 6061 --start-links "$OUT/pf4_${TAG4}_fast_links.pt"
    note_rc $? "lane 1 pf4 reference continuation"
  fi
}
lane2() {
  if has run8; then run8 2 cold 1234 --start cold; note_rc $? "lane 2 run8 cold"; fi
}
lane3() {
  if has run8 && [[ -f "${DIS8}.json" ]]; then
    run8 3 disordered 5678 --start-config "$DIS8"; note_rc $? "lane 3 run8 disordered"
  fi
}
# point4c: the second 4^4 point again, longer (lane k on GPU k): continuations of the exact and fast
# chains of point4b, and the reference path and the fast path at 24 steps from the exact chain's links
point4c() {
  local lane="$1"
  local P4C=(--tag "$TAG4C" --out "$OUT" --beta "$BETA4" --mass "$MASS4B" --T 4 --L 4 --n-gauge 3 --budget "$C_SECONDS")
  local ex="$OUT/exact4_${TAG4B}_exact_links.pt" pf="$OUT/pf4_${TAG4B}_fast_eq_links.pt"
  case "$lane" in
    0) [[ -f "$ex" ]] && run_py 0 exact4c exact4 "${P4C[@]}" --batch 128 --therm 0 --n-steps "$N_STEPS_EXACT" \
         --seed 2026 --start-links "$ex" ;;
    1) [[ -f "$pf" ]] && run_py 1 pf4c_fast pf4 "${P4C[@]}" --path fast --batch 64 --therm 0 --n-steps "$N_STEPS4" \
         --seed 3033 --start-links "$pf" --suffix _eq ;;
    2) [[ -f "$ex" ]] && run_py 2 pf4c_reference pf4 "${P4C[@]}" --path reference --batch 64 --therm 10 \
         --n-steps "$N_STEPS4" --seed 4043 --start-links "$ex" --suffix _from_exact ;;
    3) [[ -f "$ex" ]] && run_py 3 pf4c_fast24 pf4 "${P4C[@]}" --path fast --batch 64 --therm 10 --n-steps 24 \
         --seed 5053 --start-links "$ex" --suffix _n24_from_exact ;;
  esac
  note_rc $? "lane $lane point4c"
}

if has point4c; then
  for lane in 0 1 2 3; do point4c "$lane" > "$OUT/lane${lane}_${JOB}.txt" 2>&1 & done
else
  lane0 > "$OUT/lane0_${JOB}.txt" 2>&1 &
  { lane1; lane1eq; } > "$OUT/lane1_${JOB}.txt" 2>&1 &
  lane2 > "$OUT/lane2_${JOB}.txt" 2>&1 &
  lane3 > "$OUT/lane3_${JOB}.txt" 2>&1 &
fi
wait
FAILED=0
for lane in 0 1 2 3; do echo "=== lane $lane"; cat "$OUT/lane${lane}_${JOB}.txt"; done
grep -q "rc [1-9]" "$OUT"/lane?_"${JOB}".txt && FAILED=1

for log in "$OUT"/log_*_"${JOB}".txt; do
  [[ -f "$log" ]] || continue
  echo "=== $log"
  cat "$log"
done
for dir in "$OUT"/s8_*; do
  [[ -f "$dir/log.txt" ]] || continue
  echo "=== $dir/log.txt (last 12 lines)"
  tail -n 12 "$dir/log.txt"
done

echo "=== compare4 $(date -Is)"
python "$PY" compare4 --tag "$TAG4" --out "$OUT" || FAILED=1
for tag in "$TAG4B" "$TAG4C"; do
  if [[ -f "$OUT/exact4_${tag}_exact.npz" ]]; then python "$PY" compare4 --tag "$tag" --out "$OUT" || FAILED=1; fi
done
echo "=== analyse8 $(date -Is)"
python "$PY" analyse8 --tag "$TAG8" --out "$OUT" || FAILED=1
for f in "$OUT"/md_*.json "$OUT"/time8_*.json "$OUT"/cost.json; do [[ -f "$f" ]] && echo "=== $f" && cat "$f"; done
echo "=== done $(date -Is) failed=$FAILED"
exit $FAILED
