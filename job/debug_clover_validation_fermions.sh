#!/bin/bash
#SBATCH --account=INF26_sft
#SBATCH --job-name=neoqcd-clover-validation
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
# checkout. reports/ must exist there before sbatch. Also runs as the command of
# job/debug_tests_fermions.sh (-- bash job/debug_clover_validation_fermions.sh): it then stops by the
# DEADLINE that script exports.
#
# GPU validation of the N_f = 2 clover (Sheikholeslami-Wohlert) Wilson HMC (neoqcd.fermions.clover,
# main_hmc.py --csw; doc/fermions.md, section 5f). Measurement only: no source file is changed.
# Parts (PARTS, any subset; the lanes run in parallel, lane k on GPU k mod the number of GPUs):
#   lane 0  exactA  exact-determinant HMC on T x L^3 = TS x LS^3 (default 4 x 2^3) at (BETA, KAPPA_S,
#                   CSW_A): S = S_g - log det(D^dagger D), log det = 2 (log|det A_oo| + log|det D_hat|)
#                   from the dense D_hat = A_ee - kappa^2 H_eo A_oo^-1 H_oe
#                   (clover.log_det_clover_two_flavour, "assembled"), its force by autograd through
#                   the dense matrices; no pseudofermion and no CG; then exact0 (the same at c_sw = 0)
#                   and quenched (pure gauge, the size of the fermion effect).
#   lane 1  pfA     the pseudofermion HMC (CloverHamiltonian, reference torch path) at the same point,
#                   with the exact log det of every configuration.
#   lane 2  exactB  exact-determinant HMC at c_sw = CSW_B; then pfW, the plain Wilson pseudofermion
#                   HMC (TwoFlavourHamiltonian) at c_sw = 0 (the Wilson side of the c_sw effect).
#   lane 3  kscan   CG iterations of D_hat^dagger D_hat at 8^4 for KSCAN kappas at c_sw = 1 (and the
#                   Wilson point kappa = 0.153, c_sw = 0) on thermalised Wilson links (LINKS8); then
#           pfB     the pseudofermion HMC at c_sw = CSW_B.
# Continuation parts (start from the final links of earlier runs in OUT, files tagged _c<n>):
#   cont    lanes 0-3 continue exactA then exact0, pfA, exactB then pfW, pfB (budget CONT_SECONDS
#           per lane, half of it for exactA and exactB).
# compare quotes the differences with the larger of the Gamma-method and the replica-spread error.
# 4^4 and 8^4 at (BETA, KAPPA8, CSW8), each on its own GPU (0: run8, 1: run4 then md4, 2: md8, 3: time8):
#   run4 / run8 main_hmc.py --csw CSW8 --kappa KAPPA8 (reference path) on 4^4 (batch 32, cold) / 8^4
#               (batch B8, from LINKS8), checkpoints every 5 trajectories, stopped after RUN_SECONDS
#               (a later job resumes them).
#   md4 / md8   dH at three step sizes (Omelyan and leapfrog at 4^4, Omelyan at 8^4) and the
#               reversibility round trip, on MD4_LINKS (default: run4's checkpoint) / MD8_LINKS
#               (default LINKS8; batch B8).
#   time8       seconds per trajectory of the clover and the plain Wilson reference paths (Wilson at
#               KAPPA8 and at 0.153) from LINKS8, two trajectories each.
# After the lanes: compare (Gamma method: each pseudofermion run against the exact run at its c_sw;
# cold starts cut at CUT_COLD trajectories) and analyse (main_hmc runs).
#
# Environment (defaults): PARTS ("exactA pfA exactB kscan pfB"), BETA (5.6), KAPPA_S (0.13), CSW_A
# (1.0), CSW_B (2.0), TS (4), LS (2), BATCH_S (256), N_STEPS_PF (12), N_STEPS_EXACT (8), N_GAUGE (3),
# EXACT_SECONDS (540), EXACT0_SECONDS (300), QUENCHED_SECONDS (40), PF_SECONDS (900), KSCAN
# ("0.125 0.13 0.135 0.14 0.145"), LINKS8 (thermalised 8^4 Wilson links, beta 5.6, kappa 0.153),
# KAPPA8 (0.135), CSW8 (1.0), B8 (16), N_STEPS8 (10), N_STEPS4 (10), MD4_LINKS, MD8_LINKS, CONT_SECONDS
# (1200), RUN_SECONDS (1300), RUN4_SECONDS (RUN_SECONDS; md4 follows run4 on its GPU), CUT_COLD
# (60), TOTAL_SECONDS (1560, or what DEADLINE leaves: every lane is stopped by then), OUT
# (output/clover_validation).
# Usage: sbatch --chdir=$PWD -J ferm-clover-val job/debug_clover_validation_fermions.sh
#        sbatch --chdir=$PWD -J ferm-clover-tests --gpus-per-node=4 --cpus-per-task=32 \
#          job/debug_tests_fermions.sh test_fermions_clover ... -- bash job/debug_clover_validation_fermions.sh

set -uo pipefail

if [[ -z "${DEADLINE:-}" ]]; then  # standalone; under debug_tests_fermions.sh the environment is set
  module load profile/deeplrn
  module load cineca-ai/
  source /leonardo_work/INF26_sft/ecellini/neoqcd/.sunenv/bin/activate
  export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
fi
mkdir -p reports
export OMP_NUM_THREADS=2

JOB="${SLURM_JOB_ID:-manual}"
PARTS=" ${PARTS:-exactA pfA exactB kscan pfB} "
BETA="${BETA:-5.6}"; KAPPA_S="${KAPPA_S:-0.13}"; CSW_A="${CSW_A:-1.0}"; CSW_B="${CSW_B:-2.0}"
TS="${TS:-4}"; LS="${LS:-2}"; BATCH_S="${BATCH_S:-256}"
N_STEPS_PF="${N_STEPS_PF:-12}"; N_STEPS_EXACT="${N_STEPS_EXACT:-8}"; N_GAUGE="${N_GAUGE:-3}"
EXACT_SECONDS="${EXACT_SECONDS:-540}"; EXACT0_SECONDS="${EXACT0_SECONDS:-300}"; QUENCHED_SECONDS="${QUENCHED_SECONDS:-40}"
PF_SECONDS="${PF_SECONDS:-900}"; CONT_SECONDS="${CONT_SECONDS:-1200}"; RUN_SECONDS="${RUN_SECONDS:-1300}"
KSCAN="${KSCAN:-0.125 0.13 0.135 0.14 0.145}"
LINKS8="${LINKS8:-/leonardo_work/INF26_sft/ecellini/ferm_runs/infra3/output/hmc_fermions/wilson_8x8_b5.6_k0.153_fusedmd/checkpoint}"
KAPPA8="${KAPPA8:-0.135}"; CSW8="${CSW8:-1.0}"; B8="${B8:-16}"; N_STEPS8="${N_STEPS8:-10}"; N_STEPS4="${N_STEPS4:-10}"
RUN4_SECONDS="${RUN4_SECONDS:-$RUN_SECONDS}"
CUT_COLD="${CUT_COLD:-60}"
OUT="${OUT:-output/clover_validation}"
if [[ -n "${DEADLINE:-}" ]]; then TOTAL_SECONDS=$(( DEADLINE - $(date +%s) - 120 )); fi
TOTAL_SECONDS="${TOTAL_SECONDS:-1560}"
mkdir -p "$OUT"
TAG="b${BETA}_k${KAPPA_S}_${TS}x${LS}"

echo "=== worktree $PWD commit $(git rev-parse HEAD) ($(git status --porcelain --untracked-files=no | wc -l) modified tracked files)"
echo "=== node $(hostname) job $JOB parts:${PARTS}$(date -Is); lanes stop within $TOTAL_SECONDS s"
echo "=== small lattice ${TS}x${LS}^3 beta $BETA kappa $KAPPA_S c_sw $CSW_A / $CSW_B; 8^4: kappa $KAPPA8 c_sw $CSW8"
NGPU=$(python -c 'import torch; print(max(torch.cuda.device_count(), 1))')
echo "=== python $(python -c 'import sys, torch; print(sys.version.split()[0], "torch", torch.__version__)') GPUs $NGPU"

has() { [[ "$PARTS" == *" $1 "* ]]; }
gpu() { echo $(( $1 % NGPU )); }
left() { local r=$(( TOTAL_SECONDS - SECONDS )); (( r < 10 )) && r=10; echo "$r"; }
note_rc() { echo "=== $2 rc $1 $(date -Is)"; }

PY="$OUT/validate_clover_${JOB}.py"
cat > "$PY" <<'PYEOF'
"""GPU validation of the N_f = 2 clover Wilson HMC (written by job/debug_clover_validation_fermions.sh).

Parts (first argument): exact, pf, kscan, md, time8, compare, analyse; see the job script.
Conventions: neoqcd.fermions.clover (openQCD's traditional SW term, D = 1 + T - kappa H, even-odd
D_hat = A_ee - kappa^2 H_eo A_oo^-1 H_oe, det D = det A_oo det D_hat). Observables per configuration:
    plaquette  <Re tr U_p / N> over all plaquettes;
    logdet     log det(D^dagger D) = 2 (log|det A_oo| + log|det D_hat|), dense (the N_f = 2 weight).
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

from neoqcd.fermions._gauge import SUN_dagger, SUN_identity, SUN_mul, mean_plaquette, plaquette_fields  # noqa: E402
from neoqcd.fermions.algebra import expi, project_hermitian_traceless, random_algebra, trace_product, unitarize  # noqa: E402
from neoqcd.fermions.clover import CloverHamiltonian, CloverWilsonDirac, log_det_clover_two_flavour  # noqa: E402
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
from neoqcd.fermions.pseudofermion import TwoFlavourHamiltonian  # noqa: E402
from neoqcd.fermions.solver import cg  # noqa: E402

C = torch.complex128
OBS = ("plaquette", "logdet", "accepted", "dH", "exp_mdH")


# ---- helpers ------------------------------------------------------------------------------------
def now(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def plaquette(U, geo):
    return mean_plaquette(plaquette_fields(U, geo.D), geo.N)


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
    err, tau, rep = s.get("error"), s.get("tau_int"), s.get("replica_error")
    tail = f" tau_int {tau:.2f}" if tau is not None else ""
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


def exact_logdet(U, kappa, csw, geo, chunk=128):
    """log det(D^dagger D) per configuration (dense, even-odd assembled), float64 (B,)."""
    with torch.no_grad():
        return torch.cat([log_det_clover_two_flavour(U[s:s + chunk], kappa, csw, geo, method="assembled")
                          for s in range(0, U.shape[0], chunk)])


class ExactCloverTerm(ActionTerm):
    """S_f = -log det(D^dagger D) from the dense even-odd matrices, with its exact force: no
    pseudofermion, no CG. Force by autograd: G = dS/dRe U + i dS/dIm U, F = P_ht(-i G U^dagger)
    (tr(F X) = d/dt S(e^{itX} U) at t = 0, the convention of neoqcd.fermions.hmc). An HMC with any
    force F(U) is exact (reversible, volume-preserving MD, exact H); a wrong force only lowers the
    acceptance (and the force is checked against finite differences in part exact)."""

    def __init__(self, kappa, csw, geo, chunk=128):
        self.kappa, self.csw, self.geo, self.chunk = kappa, csw, geo, chunk

    def action(self, U):
        return -exact_logdet(U, self.kappa, self.csw, self.geo, self.chunk)

    def force(self, U):
        out = []
        for s in range(0, U.shape[0], self.chunk):
            Us = U[s:s + self.chunk].detach()
            with torch.enable_grad():
                Ug = Us.clone().requires_grad_(True)
                S = -log_det_clover_two_flavour(Ug, self.kappa, self.csw, self.geo, method="assembled").sum()
                (G,) = torch.autograd.grad(S, Ug)
            out.append(project_hermitian_traceless(-1j * SUN_mul(G, SUN_dagger(Us))))
        return torch.cat(out)


def make_pf_hamiltonian(args, geo, csw, **kw):
    """Clover pseudofermion Hamiltonian (reference path); csw = 0 with --wilson-path: the plain
    TwoFlavourHamiltonian."""
    kw = dict(dict(solver_tol=args.solver_tol, max_iter=args.max_iter, on_unconverged="raise"), **kw)
    if csw == 0 and args.wilson_path:
        return TwoFlavourHamiltonian(args.beta, args.kappa, geo, n_gauge_substeps=args.n_gauge, **kw)
    return CloverHamiltonian(args.beta, args.kappa, csw, geo, n_gauge_substeps=args.n_gauge, **kw)


def run_chain(args, geo, device, ham, seed, budget, label, csw, n_steps, U0=None, start="cold"):
    """HMC chain from a cold start (or from U0) with the exact log det of every configuration."""
    gen = torch.Generator(device=device).manual_seed(seed)
    U = SUN_identity(geo.link_shape(args.batch)[:-1], dtype=C, device=device) if U0 is None else U0.contiguous()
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
        ld = exact_logdet(U, args.kappa, csw, geo)
        t_exact.append(now(device) - t1)
        wall.append(t1 - t0)
        solves.append(st["solves"] - s0 if st is not None else 0)
        cg_iter.append(st["cg_iterations"] - i0 if st is not None else 0)
        # [s0]->[s1]->[s1]->[s2]   a rejection repeats the state
        for name, value in (("plaquette", stats["plaquette"]), ("logdet", ld), ("accepted", acc.double()),
                            ("dH", dH), ("exp_mdH", torch.exp(-dH))):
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
    meta = dict(kind=label, beta=args.beta, kappa=args.kappa, csw=csw, batch=int(U.shape[0]), start=start,
                therm=args.therm, tau=args.tau, n_steps=n_steps, n_gauge=args.n_gauge, T=geo.T, L=geo.L, seed=seed,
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


def csw_tag(csw):
    return f"c{csw:g}"


# ---- exact-determinant HMC ----------------------------------------------------------------------
def part_exact(args, geo, device):
    csw = args.csw
    if args.checks:
        gen = torch.Generator(device=device).manual_seed(99)
        U = expi(0.6 * random_algebra(geo.link_shape(4), generator=gen, dtype=C, device=device))
        ld_a = exact_logdet(U, args.kappa, csw, geo)
        ld_d = log_det_clover_two_flavour(U, args.kappa, csw, geo, method="dense_matrix")
        ld_e = log_det_clover_two_flavour(U, args.kappa, csw, geo, method="even_odd")
        w = CloverWilsonDirac(U, args.kappa, csw, geo)
        print(f"  checks c_sw {csw:g}: log det assembled vs dense full D {float((ld_a - ld_d).abs().max()):.2e}, vs "
              f"dense even-odd {float((ld_a - ld_e).abs().max()):.2e}; min |eig A| {w.min_abs_eig_A.tolist()}",
              flush=True)
        term = ExactCloverTerm(args.kappa, csw, geo)
        F = term.force(U)
        X = random_algebra(U.shape, generator=gen, dtype=C, device=device)
        eps = 1e-5
        fd = (term.action(SUN_mul(expi(eps * X), U)) - term.action(SUN_mul(expi(-eps * X), U))) / (2 * eps)
        an = link_sum(trace_product(F, X))
        print(f"  exact force vs central difference (eps {eps:g}): max rel diff "
              f"{float(((fd - an) / an).abs().max()):.2e} ({an.tolist()})", flush=True)
    ham = Hamiltonian([([ExactCloverTerm(args.kappa, csw, geo)], 1), ([WilsonGaugeAction(args.beta, geo)], args.n_gauge)])
    U0, start = None, "cold"
    if args.start_links:
        U0, start = load_links(args.start_links, device)[:args.batch], args.start_links
    U, data, meta = run_chain(args, geo, device, ham, args.seed, args.budget, f"exact_{csw_tag(csw)}", csw,
                              args.n_steps, U0=U0, start=start)
    save_run(args, f"exact_{args.tag}_{csw_tag(csw)}{args.suffix or ''}", U, data, meta)
    if args.budget_quenched > 0:
        ham = WilsonGaugeHamiltonian(args.beta, geo)
        U, data, meta = run_chain(args, geo, device, ham, args.seed + 1, args.budget_quenched, "quenched", csw,
                                  args.n_steps)
        save_run(args, f"quenched_{args.tag}", U, data, meta)


def part_pf(args, geo, device):
    csw = args.csw
    ham = make_pf_hamiltonian(args, geo, csw)
    U0, start = None, "cold"
    if args.start_links:
        U0, start = load_links(args.start_links, device)[:args.batch], args.start_links
    label = ("pfW" if csw == 0 and args.wilson_path else "pf") + f"_{csw_tag(csw)}"
    U, data, meta = run_chain(args, geo, device, ham, args.seed, args.budget, label, csw, args.n_steps, U0=U0,
                              start=start)
    meta["solver_tol"] = args.solver_tol
    save_run(args, f"{label.split('_')[0]}_{args.tag}_{csw_tag(csw)}{args.suffix or ''}", U, data, meta)


# ---- kappa scan at 8^4: CG iterations on thermalised links ---------------------------------------
def part_kscan(args, device):
    U = load_links(args.links, device)
    geo = Geometry(4, U.shape[2], U.shape[3], 3)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    eta = torch.randn(geo.wilson_shape(U.shape[0]), generator=gen, dtype=C, device=device)
    rows = []
    print(f"  kscan on {args.links}: {U.shape[0]} configurations, plaquette {float(plaquette(U, geo).mean()):.5f}",
          flush=True)
    for kappa, csw in [(0.153, 0.0)] + [(float(k), args.csw) for k in args.kappas]:
        w = CloverWilsonDirac(U, kappa, csw, geo)
        eo = w.even_odd()
        phi = eo.apply_dagger(eo.even(eta))
        t0 = now(device)
        res = cg(eo.normal, phi, tol=1e-10, max_iter=args.max_iter)
        dt = now(device) - t0
        it = res.iterations.cpu().numpy()
        row = dict(kappa=kappa, csw=csw, iterations_max=int(it.max()), iterations_mean=float(it.mean()),
                   iterations=it.tolist(), residual_max=float(res.residual.max()), seconds=dt,
                   min_abs_eig_A=float(w.min_abs_eig_A.min()), ms_per_iteration=1e3 * dt / max(int(it.max()), 1))
        rows.append(row)
        print(f"  kscan kappa {kappa:.4f} c_sw {csw:g}: CG iterations max {row['iterations_max']} mean "
              f"{row['iterations_mean']:.1f} (true residual {row['residual_max']:.1e}), {dt:.1f} s "
              f"({row['ms_per_iteration']:.2f} ms per iteration), min |eig A| {row['min_abs_eig_A']:.3f}", flush=True)
    save_json(rows, Path(args.out) / "kscan.json")


# ---- molecular dynamics checks ------------------------------------------------------------------
def md_checks(args, geo, device, U, label):
    out = {"label": label, "batch": int(U.shape[0]), "tau": args.tau, "n_gauge": args.n_gauge, "kappa": args.kappa,
           "csw": args.csw}
    for scheme, ns in (("omelyan", args.omelyan_steps), ("leapfrog", args.leapfrog_steps)):
        if scheme not in args.schemes:
            continue
        rows = []
        for n in ns:
            gen = torch.Generator(device=device).manual_seed(args.seed)
            ham = make_pf_hamiltonian(args, geo, args.csw)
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
                  f"{mean_err:.1e}, max dH {rows[-1]['max']:.3e}, {dt:.1f} s", flush=True)
        h = np.array([r["h"] for r in rows])
        y = np.array([r["dH_rms"] for r in rows])
        slope = float(np.polyfit(np.log(h), np.log(y), 1)[0]) if (y > 0).all() else float("nan")
        ratios = [float(y[i] / y[i + 1]) for i in range(len(y) - 1)]
        print(f"  {label} {scheme}: log-log slope of dH rms against h {slope:.2f} (2 expected); rms ratios at "
              f"h -> h/2 {['%.2f' % r for r in ratios]} (4 expected)", flush=True)
        out[scheme] = dict(rows=rows, slope=slope, ratios=ratios)
    rev = []
    for reuse, tol in ((False, 1e-13), (True, args.solver_tol)):
        gen = torch.Generator(device=device).manual_seed(args.seed + 7)
        ham = make_pf_hamiltonian(args, geo, args.csw, solver_tol=tol, action_tol=min(tol, 1e-12), reuse_guess=reuse,
                                  on_unconverged="warn")
        ham.refresh(U, gen)
        P = random_momenta(U.shape, generator=gen, dtype=C, device=device)
        hmc = HMC(geo, ham, tau=args.tau, n_steps=args.n_steps, integrator="omelyan")
        U1, P1, _ = hmc.integrate(U, P)
        U2, P2, _ = hmc.integrate(U1, -P1)
        dU, dP = float((U2 - U).abs().max()), float((P2 + P).abs().max())
        dHf = ham.energy_difference(U, P, U1, P1)
        dHb = ham.energy_difference(U1, -P1, U2, P2)
        closure = float((dHf + dHb).abs().max())
        rev.append(dict(reuse_guess=reuse, solver_tol=tol, max_dU=dU, max_dP=dP, max_dH_closure=closure,
                        max_abs_dH=float(dHf.abs().max())))
        print(f"  {label} reversibility (reuse_guess {reuse}, tol {tol:g}): max|U2 - U| {dU:.2e}, max|P2 + P| {dP:.2e}, "
              f"max|dH_fwd + dH_back| {closure:.2e} (max|dH_fwd| {float(dHf.abs().max()):.2e})", flush=True)
    out["reversibility"] = rev
    return out


def part_md(args, device):
    U = load_links(args.links, device)
    if args.max_batch and U.shape[0] > args.max_batch:
        U = U[:args.max_batch].contiguous()
    geo = Geometry(4, U.shape[2], U.shape[3], 3)
    save_json(md_checks(args, geo, device, U, args.label), Path(args.out) / f"md_{args.label}.json")


def part_time8(args, device):
    """Seconds per trajectory, solves and CG iterations of the clover and the plain Wilson reference
    paths from the same links (Wilson at its own point kappa_w, c_sw = 0, and at the clover kappa)."""
    U0 = load_links(args.links, device)
    if args.max_batch and U0.shape[0] > args.max_batch:
        U0 = U0[:args.max_batch].contiguous()
    geo = Geometry(4, U0.shape[2], U0.shape[3], 3)
    res = {}
    for name, kappa, csw in (("clover", args.kappa, args.csw), ("wilson_same_kappa", args.kappa, 0.0),
                             ("wilson_k0.153", 0.153, 0.0)):
        gen = torch.Generator(device=device).manual_seed(args.seed)
        a = argparse.Namespace(**dict(vars(args), kappa=kappa, wilson_path=True))
        ham = make_pf_hamiltonian(a, geo, csw)
        hmc = HMC(geo, ham, tau=args.tau, n_steps=args.n_steps, integrator="omelyan")
        U, times = U0, []
        for _ in range(args.n_traj):
            t0 = now(device)
            U, _, dH, stats = hmc.trajectory(U, gen)
            times.append(now(device) - t0)
        st = ham.fermion.stats
        res[name] = dict(kappa=kappa, csw=csw, seconds_per_traj=times, solves=st["solves"],
                         cg_iterations=st["cg_iterations"], cg_per_solve=st["cg_iterations"] / max(st["solves"], 1),
                         seconds_per_cg_iter=sum(times) / max(st["cg_iterations"], 1),
                         force_evals_per_level=list(stats["force_evals"]))
        print(f"  time8 {name} (kappa {kappa}, c_sw {csw:g}, batch {U0.shape[0]}): s/traj {['%.1f' % t for t in times]}, "
              f"solves {st['solves']}, CG iterations/solve {res[name]['cg_per_solve']:.1f}, whole trajectory per CG "
              f"iteration {res[name]['seconds_per_cg_iter'] * 1e3:.2f} ms, force evaluations per level "
              f"{res[name]['force_evals_per_level']}", flush=True)
    save_json(res, Path(args.out) / f"time8_{args.label}.json")


# ---- analysis -----------------------------------------------------------------------------------
def blocks(values, size=10, n=20):
    m = values.shape[0] // size
    return [float(values[i * size:(i + 1) * size].mean()) for i in range(min(m, n))]


def load_run(out, stem):
    with open(out / f"{stem}.json", encoding="utf-8") as handle:
        return dict(np.load(out / f"{stem}.npz")), json.load(handle)


def concat_runs(out, stems):
    """Chains continued over several jobs: rows concatenated along the trajectory axis (same batch)."""
    datas, metas = zip(*[load_run(out, s) for s in stems])
    data = {k: np.concatenate([d[k] for d in datas], axis=0) for k in datas[0]}
    meta = dict(metas[0])
    meta["n_rows"] = int(data["plaquette"].shape[0])
    meta["parts"] = list(stems)
    return data, meta


def summarise(label, data, meta, cut):
    print(f"  {label}: {meta['n_rows']} rows x {meta['batch']} chains, cut {cut}, n_steps {meta['n_steps']}")
    print(f"    P per 10 trajectories: {' '.join('%.4f' % v for v in blocks(data['plaquette'], 10, 30))}")
    s = {}
    for name in ("plaquette", "logdet", "accepted", "exp_mdH"):
        v = data[name][cut:]
        half = v.shape[0] // 2
        s[name] = gamma(v)
        s[name + "_halves"] = [gamma(v[:half]), gamma(v[half:])]
        print(f"    {name:9s} {fmt(s[name])}   halves {fmt(s[name + '_halves'][0])} | {fmt(s[name + '_halves'][1])}")
    dH = data["dH"][cut:]
    s["dH_rms"] = float(np.sqrt((dH ** 2).mean()))
    s["dH"] = dH_stats(dH.ravel())
    s["seconds_per_traj"] = float(data["wall"][1:].mean())
    s["rows_used"] = int(dH.shape[0])
    if data["solves"].sum() > 0:
        s["cg_per_solve"] = float(data["cg_iter"].sum() / data["solves"].sum())
        s["solves_per_traj"] = float(data["solves"].mean())
    print(f"    dH rms {s['dH_rms']:.3e}, |dH| > 2: {s['dH']['frac_gt_2']:.4f}, max {s['dH']['max']:.2e}; s/traj "
          f"{s['seconds_per_traj']:.3f}" + (f", CG iterations/solve {s['cg_per_solve']:.1f}, solves/traj "
                                            f"{s['solves_per_traj']:.1f}" if "cg_per_solve" in s else ""))
    return s


def honest_error(s):
    """The larger of the Gamma-method and the replica-spread error: on short chains (a few tens of
    trajectories after the cut) the Gamma window is too short and its error 1.5-1.7x too small."""
    return max(s["error"], s.get("replica_error") or 0.0)


def diff(a, b):
    d = a["value"] - b["value"]
    e = math.hypot(honest_error(a), honest_error(b))
    return d, e


def part_compare(args):
    out = Path(args.out)
    files = sorted(p.stem for p in out.glob(f"*_{args.tag}_*.npz"))
    groups = {}
    for stem in files:  # <kind>_<tag>_c<csw>[_c<n>] -> group (kind, csw), continuation parts in order
        kind, rest = stem.split(f"_{args.tag}_")[0], stem.split(f"_{args.tag}_")[1]
        csw = rest.split("_")[0]
        groups.setdefault((kind, csw), []).append(stem)
    qstem = f"quenched_{args.tag}"
    summary = {}
    for (kind, csw), stems in sorted(groups.items()):
        stems = sorted(stems, key=lambda s: (len(s), s))  # the base run first, then _c1, _c2, ...
        data, meta = concat_runs(out, stems)
        cut = max(meta["therm"], args.cut_cold) if meta.get("start", "cold") == "cold" else meta["therm"]
        if data["plaquette"].shape[0] - cut < 10:
            print(f"  {kind} {csw}: {meta['n_rows']} rows, fewer than 10 after the cut {cut}: skipped")
            continue
        summary[f"{kind}_{csw}"] = summarise(f"{kind} {csw} ({'+'.join(stems)})", data, meta, cut)
    if (out / f"{qstem}.npz").exists():
        data, meta = load_run(out, qstem)
        summary["quenched"] = summarise("quenched", data, meta, min(args.cut_cold, data["plaquette"].shape[0] // 2))
    print("  differences below: errors are the larger of the Gamma-method and the replica-spread error")
    for key in list(summary):
        kind, _, csw = key.partition("_")
        if kind in ("pf", "pfW") and f"exact_{csw}" in summary:
            for name in ("plaquette", "logdet"):
                a, b = summary[key][name], summary[f"exact_{csw}"][name]
                if not a.get("error") or not b.get("error"):
                    continue
                d, e = diff(a, b)
                rel = e / abs(b["value"])
                summary.setdefault("differences", {})[f"{key}-exact:{name}"] = dict(diff=d, error=e, sigma=d / e,
                                                                                    rel_error=rel)
                print(f"  {key} - exact_{csw}, {name:9s}: {d:+.2e} +- {e:.1e} ({d / e:+.2f} sigma); precision of the "
                      f"test {100 * rel:.3f}% of the value")
    ex = {k: v for k, v in summary.items() if k.startswith("exact_")}
    for k, v in ex.items():
        for ref in ("exact_c0", "quenched"):
            if ref in summary and ref != k:
                d, e = diff(v["plaquette"], summary[ref]["plaquette"])
                print(f"  effect on P: {k} - {ref} = {d:+.5f} +- {e:.5f} ({d / e:+.1f} sigma, {100 * d / summary[ref]['plaquette']['value']:+.2f}%)")
    save_json(summary, out / f"compare_{args.tag}.json")


def read_csv_tolerant(path):
    import csv
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        rows = [r for r in reader if len(r) == len(header)]
    return {name: np.array([float(r[j]) if r[j] != "" else np.nan for r in rows]) for j, name in enumerate(header)}


def part_analyse(args):
    out = Path(args.out)
    summary = {}
    for d in sorted(out.glob("run*_*")):
        if not (d / "observables.csv").exists():
            continue
        cols = read_csv_tolerant(d / "observables.csv")
        B = int(cols["replica"].max()) + 1
        order = np.lexsort((cols["replica"], cols["traj"]))
        r = {}
        for k in ("plaquette", "accepted", "exp_mdH", "dH", "wall_s", "solves", "cg_iter", "solve_s"):
            v = cols[k][order]
            r[k] = v[:v.size // B * B].reshape(-1, B)
        n = r["plaquette"].shape[0]
        print(f"  {d.name}: {n} trajectories x {B} replicas")
        print(f"    P per 5 trajectories: {' '.join('%.4f' % v for v in blocks(r['plaquette'], 5, 60))}")
        print(f"    acceptance per 5: {' '.join('%.2f' % v for v in blocks(r['accepted'], 5, 60))}")
        line = {}
        for cut in (0, 10, 20, 40, 60, 100):
            if n - cut < 10:
                continue
            q = {k: gamma(r[k][cut:]) for k in ("plaquette", "accepted", "exp_mdH")}
            dH = r["dH"][cut:]
            q.update(dH_rms=float(np.sqrt((dH ** 2).mean())), dH=dH_stats(dH.ravel()),
                     seconds_per_traj=float(r["wall_s"][cut:, 0].mean()),
                     solves_per_traj=float(r["solves"][cut:, 0].mean()),
                     cg_per_solve=float(r["cg_iter"][cut:, 0].sum() / max(r["solves"][cut:, 0].sum(), 1)),
                     seconds_per_cg_iter=float(r["solve_s"][cut:, 0].sum() / max(r["cg_iter"][cut:, 0].sum(), 1)))
            line[str(cut)] = q
            print(f"    cut {cut}: P {fmt(q['plaquette'])}; acc {fmt(q['accepted'], 3)}; <exp(-dH)> {fmt(q['exp_mdH'], 3)}; "
                  f"dH rms {q['dH_rms']:.3f}, max {q['dH']['max']:.2e}; s/traj {q['seconds_per_traj']:.2f}; solves/traj "
                  f"{q['solves_per_traj']:.1f}; CG/solve {q['cg_per_solve']:.1f}; ms per CG iteration (solve time) "
                  f"{1e3 * q['seconds_per_cg_iter']:.2f}")
        summary[d.name] = line
    save_json(summary, out / "analyse_runs.json")


# ---- main ---------------------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("exact", "pf", "kscan", "md", "time8", "compare", "analyse"))
    p.add_argument("--beta", type=float, default=5.6)
    p.add_argument("--kappa", type=float, default=0.13)
    p.add_argument("--csw", type=float, default=1.0)
    p.add_argument("--kappas", type=float, nargs="*", default=())
    p.add_argument("--T", type=int, default=4)
    p.add_argument("--L", type=int, default=2)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--n-steps", type=int, default=12)
    p.add_argument("--n-gauge", type=int, default=3)
    p.add_argument("--therm", type=int, default=0)
    p.add_argument("--n-traj", type=int, default=100000)
    p.add_argument("--min-traj", type=int, default=20)
    p.add_argument("--budget", type=float, default=300.0)
    p.add_argument("--budget-quenched", type=float, default=0.0)
    p.add_argument("--checks", action="store_true")
    p.add_argument("--wilson-path", action="store_true", help="c_sw = 0: the plain TwoFlavourHamiltonian")
    p.add_argument("--solver-tol", type=float, default=1e-10)
    p.add_argument("--max-iter", type=int, default=5000)
    p.add_argument("--links", type=str, default=None)
    p.add_argument("--start-links", type=str, default=None)
    p.add_argument("--suffix", type=str, default=None)
    p.add_argument("--cut-cold", type=int, default=60)
    p.add_argument("--max-batch", type=int, default=0)
    p.add_argument("--omelyan-steps", type=int, nargs=3, default=(6, 12, 24))
    p.add_argument("--leapfrog-steps", type=int, nargs=3, default=(12, 24, 48))
    p.add_argument("--schemes", nargs="+", default=("omelyan", "leapfrog"), help="md: integrators to scan")
    p.add_argument("--label", type=str, default="md")
    p.add_argument("--tag", type=str, default="")
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--out", type=str, required=True)
    args = p.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    geo = Geometry(4, args.T, args.L, 3)
    print(f"=== part {args.part} {vars(args)} device {device}", flush=True)
    t0 = time.perf_counter()
    parts = {"exact": lambda: part_exact(args, geo, device), "pf": lambda: part_pf(args, geo, device),
             "kscan": lambda: part_kscan(args, device), "md": lambda: part_md(args, device),
             "time8": lambda: part_time8(args, device), "compare": lambda: part_compare(args),
             "analyse": lambda: part_analyse(args)}
    parts[args.part]()
    print(f"=== part {args.part} done in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
PYEOF

run_py() {  # run_py <lane> <log name> <budget seconds> <part> args...: one part on the lane's GPU
  # The part stops itself after --budget (cut to what the lane has left minus PAD, so that its
  # results are saved); `timeout` at budget + PAD is the safety net.
  local lane="$1" log="$2" budget="$3"; shift 3
  local room=$(( $(left) - PAD ))
  (( budget > room )) && budget=$room
  (( budget < 30 )) && { echo "=== $log: no time left, skipped"; return 0; }
  CUDA_VISIBLE_DEVICES=$(gpu "$lane") timeout $(( budget + PAD )) python "$PY" "$@" --budget "$budget" \
    > "$OUT/log_${log}_${JOB}.txt" 2>&1
}
S=(--tag "$TAG" --out "$OUT" --beta "$BETA" --kappa "$KAPPA_S" --T "$TS" --L "$LS" --batch "$BATCH_S" --n-gauge "$N_GAUGE")
PAD=120  # seconds of slack per part over its budget (startup, the last trajectory, saving)

lane0() {
  if has exactA; then
    run_py 0 exactA "$EXACT_SECONDS" exact "${S[@]}" --csw "$CSW_A" --n-steps "$N_STEPS_EXACT" --checks --seed 2024
    note_rc $? "lane 0 exact c_sw $CSW_A"
    # the quenched run comes after the c_sw = 0 one, within the same budget
    run_py 0 exact0 "$EXACT0_SECONDS" exact "${S[@]}" --csw 0 --n-steps "$N_STEPS_EXACT" \
      --budget-quenched "$QUENCHED_SECONDS" --seed 2025
    note_rc $? "lane 0 exact c_sw 0 and quenched"
  fi
}
lane1() {
  if has pfA; then
    run_py 1 pfA "$PF_SECONDS" pf "${S[@]}" --csw "$CSW_A" --n-steps "$N_STEPS_PF" --seed 3031
    note_rc $? "lane 1 pf c_sw $CSW_A"
  fi
}
lane2() {
  if has exactB; then
    run_py 2 exactB "$EXACT_SECONDS" exact "${S[@]}" --csw "$CSW_B" --n-steps "$N_STEPS_EXACT" --checks --seed 2026
    note_rc $? "lane 2 exact c_sw $CSW_B"
    run_py 2 pfW "$EXACT0_SECONDS" pf "${S[@]}" --csw 0 --wilson-path --n-steps "$N_STEPS_PF" --seed 3033
    note_rc $? "lane 2 pf Wilson c_sw 0"
  fi
}
lane3() {
  if has kscan && [[ -f "${LINKS8}.json" || -f "$LINKS8" ]]; then
    run_py 3 kscan 300 kscan --out "$OUT" --links "$LINKS8" --csw 1.0 --kappas $KSCAN --seed 11
    note_rc $? "lane 3 kscan"
  fi
  if has pfB; then
    run_py 3 pfB "$PF_SECONDS" pf "${S[@]}" --csw "$CSW_B" --n-steps "$N_STEPS_PF" --seed 3032
    note_rc $? "lane 3 pf c_sw $CSW_B"
  fi
}
cont() {  # cont <lane> <kind> <csw> <n_steps> <seed> <seconds>: continue the latest run of (kind, csw) from its final links
  local lane="$1" kind="$2" csw="$3" n="$4" seed="$5" budget="$6"
  local stem last k=1 part="$kind" extra=()
  [[ "$kind" == pfW ]] && { part=pf; extra=(--wilson-path); }
  stem="${kind}_${TAG}_c$(python -c "print(f'{float($csw):g}')")"
  [[ -f "$OUT/${stem}_links.pt" ]] || { echo "=== no $stem to continue"; return 0; }
  last="$OUT/${stem}_links.pt"
  while [[ -f "$OUT/${stem}_c${k}_links.pt" ]]; do last="$OUT/${stem}_c${k}_links.pt"; k=$(( k + 1 )); done
  run_py "$lane" "cont_${kind}_${csw}" "$budget" "$part" "${S[@]}" --csw "$csw" --n-steps "$n" "${extra[@]}" \
    --start-links "$last" --suffix "_c${k}" --min-traj 5 --seed "$seed"
  note_rc $? "lane $lane continuation ${stem}_c${k}"
}
run_main() {  # run_main <lane> <name> <seconds> <main_hmc arguments...>: a main_hmc.py run in OUT/<name> (resumed if possible)
  local lane="$1" name="$2" limit="$3"; shift 3
  local dir="$OUT/$name" resume=()
  [[ -f "$dir/checkpoint.json" ]] && resume=(--resume)
  mkdir -p "$dir"
  (( limit > $(left) )) && limit=$(left)
  CUDA_VISIBLE_DEVICES=$(gpu "$lane") timeout "$limit" python main/main_hmc.py --device cuda --out "$dir" "${resume[@]}" \
    "$@" --therm 0 --n-traj 100000 --meas-every 1 --checkpoint-every 5 >> "$dir/log.txt" 2>&1
  local rc=$?
  (( rc == 124 )) && rc=0  # stopped by the time limit, as intended
  return $rc
}

if has cont; then
  # the exact lanes split their time with the c_sw = 0 runs (exact and Wilson pseudofermion)
  { cont 0 exact "$CSW_A" "$N_STEPS_EXACT" 4024 $(( CONT_SECONDS / 2 ))
    cont 0 exact 0 "$N_STEPS_EXACT" 4025 "$CONT_SECONDS"; } > "$OUT/lane0_${JOB}.txt" 2>&1 &
  { cont 1 pf "$CSW_A" "$N_STEPS_PF" 5031 "$CONT_SECONDS"; } > "$OUT/lane1_${JOB}.txt" 2>&1 &
  { cont 2 exact "$CSW_B" "$N_STEPS_EXACT" 4026 $(( CONT_SECONDS / 2 ))
    cont 2 pfW 0 "$N_STEPS_PF" 5033 "$CONT_SECONDS"; } > "$OUT/lane2_${JOB}.txt" 2>&1 &
  { cont 3 pf "$CSW_B" "$N_STEPS_PF" 5032 "$CONT_SECONDS"; } > "$OUT/lane3_${JOB}.txt" 2>&1 &
else
  lane0 > "$OUT/lane0_${JOB}.txt" 2>&1 &
  lane1 > "$OUT/lane1_${JOB}.txt" 2>&1 &
  lane2 > "$OUT/lane2_${JOB}.txt" 2>&1 &
  lane3 > "$OUT/lane3_${JOB}.txt" 2>&1 &
fi
# 8^4 / 4^4 parts, each on its own GPU (shared with the lanes above if both are requested)
RUN4="run4_k${KAPPA8}_c${CSW8}"
if has run8; then
  { run_main 0 "run8_k${KAPPA8}_c${CSW8}" "$RUN_SECONDS" --D 4 --T 8 --L 8 --N 3 --fermions wilson --beta "$BETA" --kappa "$KAPPA8" \
      --csw "$CSW8" --batch "$B8" --tau 1.0 --n-steps "$N_STEPS8" --n-gauge-substeps 4 --integrator omelyan --seed 1234 \
      --start-config "$LINKS8" --start-replicas "$(python -c "print(','.join(map(str, range($B8))))")"
    note_rc $? "run8"; } > "$OUT/lane_run8_${JOB}.txt" 2>&1 &
fi
if has run4 || has md4; then
  {
    if has run4; then
      run_main 1 "$RUN4" "$RUN4_SECONDS" --D 4 --T 4 --L 4 --N 3 --fermions wilson --beta "$BETA" --kappa "$KAPPA8" --csw "$CSW8" \
        --batch 32 --tau 1.0 --n-steps "$N_STEPS4" --n-gauge-substeps 4 --integrator omelyan --seed 4321 --start cold
      note_rc $? "run4"
    fi
    if has md4 && [[ -f "${MD4_LINKS:-$OUT/$RUN4/checkpoint}.json" ]]; then
      run_py 1 md4 900 md --out "$OUT" --beta "$BETA" --kappa "$KAPPA8" --csw "$CSW8" \
        --links "${MD4_LINKS:-$OUT/$RUN4/checkpoint}" --n-steps "$N_STEPS4" --n-gauge 4 --omelyan-steps 5 10 20 \
        --leapfrog-steps 10 20 40 --label "md4_k${KAPPA8}_c${CSW8}" --seed 77
      note_rc $? "md4"
    fi
  } > "$OUT/lane_run4_${JOB}.txt" 2>&1 &
fi
if has md8; then
  { run_py 2 md8 1300 md --out "$OUT" --beta "$BETA" --kappa "$KAPPA8" --csw "$CSW8" --links "${MD8_LINKS:-$LINKS8}" \
      --max-batch "$B8" --n-steps "$N_STEPS8" --n-gauge 4 --omelyan-steps 5 10 20 --schemes omelyan \
      --label "md8_k${KAPPA8}_c${CSW8}" --seed 78; note_rc $? "md8"; } > "$OUT/lane_md8_${JOB}.txt" 2>&1 &
fi
if has time8; then
  { run_py 3 time8 1300 time8 --out "$OUT" --beta "$BETA" --kappa "$KAPPA8" --csw "$CSW8" --links "$LINKS8" \
      --max-batch "$B8" --n-steps "$N_STEPS8" --n-gauge 4 --n-traj 2 --wilson-path --label "time8_k${KAPPA8}_c${CSW8}" \
      --seed 79; note_rc $? "time8"; } > "$OUT/lane_time8_${JOB}.txt" 2>&1 &
fi
wait
FAILED=0
for f in "$OUT"/lane*_"${JOB}".txt; do echo "=== $f"; cat "$f"; done
grep -q "rc [1-9]" "$OUT"/lane*_"${JOB}".txt && FAILED=1
for log in "$OUT"/log_*_"${JOB}".txt; do
  [[ -f "$log" ]] || continue
  echo "=== $log"
  cat "$log"
done
for dir in "$OUT"/run*_*; do
  [[ -f "$dir/log.txt" ]] || continue
  echo "=== $dir/log.txt (last 15 lines)"
  tail -n 15 "$dir/log.txt"
done
echo "=== compare $(date -Is)"
python "$PY" compare --tag "$TAG" --out "$OUT" --cut-cold "$CUT_COLD" || FAILED=1
echo "=== analyse $(date -Is)"
python "$PY" analyse --out "$OUT" || FAILED=1
for f in "$OUT"/kscan.json "$OUT"/md_*.json "$OUT"/time8_*.json; do [[ -f "$f" ]] && echo "=== $f" && cat "$f"; done
echo "=== done $(date -Is) failed=$FAILED"
exit $FAILED
