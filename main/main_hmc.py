"""HMC benchmark driver for dynamical fermions (fermions_plan.md, phase 1: Benchmark, cost).

Runs B independent HMC chains of
    --fermions wilson     N_f = 2 Wilson (TwoFlavourHamiltonian, even-odd pseudofermion),
    --fermions staggered  one staggered field, N_f = 2^(D/2) (StaggeredHamiltonian),
    --fermions none       pure Wilson gauge,
with the Wilson gauge action S_g = beta sum (1 - Re tr U_p / N). Fermion force on the outer time
scale, gauge force on the inner one with --n-gauge-substeps steps per outer position update.

Output directory (--out, default output/hmc_fermions/<auto name>):
    observables.csv   one row per (trajectory, replica); columns in OBS_FIELDS (doc below);
    observables.npz   the same columns as numpy arrays, all rows (written at the end);
    run_meta.json     parameters + summary (Gamma-method plaquette, acceptance, <exp(-dH)>,
                      seconds per trajectory and per solve, CG iterations per solve);
    checkpoint.pt / checkpoint.json   links, RNG state, trajectory count (neoqcd.fermions.io).
Trajectory numbering: `traj` = 0, 1, ... counts all trajectories, thermalisation included
(therm = 1 for the first --therm). --n-traj counts the measured ones, so the run ends at
traj = therm + n_traj. Summaries use the therm = 0 rows only.

--meas-every k: the exact log det (--exact-logdet) and the progress line are produced every k
trajectories (field empty otherwise); the cheap per-trajectory data (plaquette, dH, cost) are
always written.

Defaults (since 12 December 2026; doc/fermions.md 5b "Defaults"). Plain Wilson HMC (--fermions
wilson, c_sw = 0, no --kappa-heavy, no --dd-blocks) runs by default on the validated fast path:
--fast --kernel cuda --md-kernels all --cg-kernel iter12_c3 --precision mixed --solver rucg
--force-guess zero --force-tol 1e-5 (doc/fermions_solver_profile.md 9.7-9.10). Each option given on
the command line wins, and each has its way back (--no-fast, --kernel off, --md-kernels none,
--cg-kernel step, --precision double, --solver cg, --force-guess last, which also drops the default
--force-tol). --reference restores the defaults of before 12 December for every option not given
(the reference torch path: no --fast, last guess, force tolerance = --solver-tol), so a reference
run is one flag away. Staggered, quenched, clover, Hasenbusch and DD-HMC runs keep the old defaults,
and so do plain Wilson runs on odd extents (the --fast operator is even-odd; with a log line).
The compiled kernels are a default only on a CUDA device where they load (probed when the
arguments are parsed): on the CPU, or where the CUDA hop library is unavailable, the default is
--kernel off (the --fast torch operator) with --md-kernels none and --cg-kernel step; where only
the MD or the CG library is missing, the parts that load. One line in the log says what the
defaults resolved to (a WARNING on stderr when a GPU run goes without kernels). The resolved
values, never "auto", are what run_meta.json ("parameters", "run"."defaults") and the resume key
hold; a resume that resolves otherwise is refused (module doc, Resume).

--fast uses neoqcd.fermions.fast.FastTwoFlavourWilson (Wilson) or
neoqcd.fermions.fast_terms.FastStaggeredPseudofermion (staggered): the same action, heat bath and
force through the half-lattice even-odd operator and lean_cg;
--precision mixed (with --fast) solves with complex64 inner CG and complex128 residuals to the
same tolerances (--inner-tol, --max-outer; --max-iter is then the total inner budget per solve);
--colour-product picks the SU(N) x spinor product (auto: broadcast_sum on CUDA, matmul on CPU);
--check-every is the host convergence check interval of lean_cg;
--kernel auto|cuda|cpu|loop|off (off: the --fast operator as above; default: Defaults) runs the Wilson term
through neoqcd.fermions.fused.FusedTwoFlavourWilson (same physics, fused hop kernel): "cuda" the
compiled CUDA kernel, "cpu" its host build (testing), "loop" the pure-torch variant, "auto" the
CUDA kernel when it builds, the --fast operator otherwise. It needs --fast and --fermions wilson;
with --kappa-heavy both Hasenbusch terms run on the fused operators
(neoqcd.fermions.fused_hasenbusch.FusedMDHasenbuschHamiltonian). An explicit "cuda" / "cpu" that
cannot be built is an error (no silent fallback). --link-layout soa (default) | site picks the link layout of the compiled kernel. The
requested and resolved kernel, the layout and the backend status are recorded in run_meta.json
("run"."fused_kernel"); a fallback of "auto" to the --fast operator (compiled kernel unavailable)
is also one WARNING line on stderr with the reason, --quiet or not. Kernel and layout are part of
the resume key (checkpoints without them count as --kernel off). --precision, --colour-product,
--check-every, --inner-tol and --max-outer are rejected without --fast (the last two also
without --precision mixed). All are recorded in run_meta.json ("parameters" and "run").
--md-kernels none | all (default with --kernel cuda: Defaults) | a comma list of gauge_force, update, fermion_force, cg (needs
--kernel cuda, cpu or auto; not with --dd-blocks) runs the rest of the trajectory through the
fused kernels of neoqcd.fermions.fused_hmc on the target of the hop ("cuda", or "cpu" = the host
build): the gauge force with the defect weights (and the momentum kick in the same pass),
U <- exp(i eps P) U with P <- P - eps F (the last kick of each position update fused with it), the
pseudofermion force from the half-lattice solve, the CG linear algebra between the hops (with
--kappa-heavy: the force kernel and the CG step for both the ratio and the heavy term, every solve
included; FusedMDHasenbuschHamiltonian). Same physics: agreement with the torch code to rounding,
not bitwise (a different chain from the same seed). With "auto" falling back to the --fast operator the MD kernels run the torch code too (in
the same WARNING line). The components are in the resume key (older checkpoints: none) and in
run_meta.json ("run"."md_kernels": requested, target, backend status).
With --fermions staggered (reference or --fast; no --kernel: there is no staggered hop kernel)
--md-kernels takes the two components that do not depend on the fermion, gauge_force and update
("all" = both, recorded and keyed as that list; fermion_force and cg are refused). Their target is
the device's ("cuda", or "cpu" = the host build) and an unavailable library is an error; the
staggered solves and fermion force stay the torch code (fused_hmc.fuse_gauge_force, FusedHMC).

Force solves (Wilson --fast, plain HMC: not with --kappa-heavy or --dd-blocks; defaults zero and
1e-5 since 12 December, see Defaults): --force-guess last (the last solution; the default with
--reference) | zero, and --force-tol T (with --reference or --force-guess last: --solver-tol). With
zero the force is a fixed function of the links: the trajectory is reversible
to rounding at any force tolerance, so a loose --force-tol keeps HMC exact and only shifts dH
(doc/fermions_solver_profile.md, sections 5.3-5.4); zero also freezes converged configurations in
the batched CG (`fast.lean_cg(freeze=True)`), so each chain's trajectory is that of the chain run
alone, to rounding. The action (Metropolis) solves keep --action-tol and the last solution as their
guess. Both options are in the resume key when given (older keys unchanged) and in run_meta.json
("run"."force_solves"). --solver rucg (with --precision mixed, same restrictions; the default
there, see Defaults; cg = the defect correction) runs every solve as complex64 CG with complex128 reliable updates
(neoqcd.fermions.krylov.reliable_cg; doc/fermions_solver_profile.md, section 9); in the resume key
and in "force_solves" when given.

Cost columns. `cg_iter` is the sum over the solves of the trajectory of the largest per-replica
CG iteration count (the reference and --fast double: one operator application each). With
--precision mixed it is instead the real cost of the batch: complex64 operator applications of
the inner loops (`cg_loop_iterations`) plus the complex128 applications of the outer residuals
(`double_applications`), so `cg_iter_per_solve` and `seconds_per_cg_iter` in run_meta.json are
per operator application of either precision; `cg_iter_replica` stays the per-replica inner
iteration count. run_meta.json "run"."cg_iter_definition" records which one applies.

Hasenbusch (Wilson): --kappa-heavy K' (0 < K' < --kappa) runs HasenbuschHamiltonian (reference),
FastHasenbuschHamiltonian (--fast) or FusedMDHasenbuschHamiltonian (--fast --kernel ..., with
--md-kernels as for the plain term) with --hasenbusch-layout nested (ratio > heavy > gauge,
three integrator levels: --n-ratio-substeps, --n-heavy-substeps, --n-gauge-substeps) or shared
([ratio, heavy] > gauge, two levels; --n-heavy-substeps rejected). The cost columns sum both
fermion terms; solve_s and max_residual cover the light and heavy MD/action solves but not the
heavy solve inside the ratio refresh (guarded by the term itself). kappa_heavy and the layout
are recorded in run_meta.json and are part of the resume key.

DD-HMC (Wilson): --dd-blocks b0,b1,... (block extents, one per direction or one for all; even,
>= 4, each lattice extent an even multiple of its block extent) runs Luescher's domain-decomposed
HMC (hep-lat/0409106, neoqcd.fermions.ddhmc): DDHMCHamiltonian with three integrator levels, the
Schur-complement term (global solves) outermost with --n-steps steps, the block term with
--n-block-substeps steps per Schur position update, the masked gauge force with
--n-gauge-substeps steps per block position update (--integrator: one scheme or three); only the
active links move, and every trajectory is preceded by a translation of the gauge field
(DDHMC.cycle; --dd-translation random (default) | luscher (appendix C) | odometer | none, the
last not ergodic, with a WARNING line). With --fast both fermion terms run through the
half-lattice operator (neoqcd.fermions.fast_ddhmc.FastDDHMCHamiltonian: the block term on the
block links, the Schur term's full and block solves, hops and force), with --precision,
--colour-product, --check-every, --inner-tol, --max-outer and --kernel / --link-layout (fused hop)
as for plain HMC. Without --dd-blocks the run is plain HMC, bitwise as before. Refused with
staggered or no fermions and with --kappa-heavy. The CSV columns are those of plain HMC (cost
columns: Schur + block solves; block solves are global CGs on the block operator, one operator
application per iteration like a full solve; with --precision mixed the real cost of both terms,
as below) plus shift_0, ..., shift_{D-1}, the translation of the replica's field before its
trajectory (U'(n) = U(n - shift), DDHMC.cycle; a DD run started before these columns resumes
without them), summarised in run_meta.json "summary"."dd_shifts"; run_meta.json "run"."dd" records the
blocks, the active-link fraction (measured and the formula of the paper), the translation and its
period, the levels and the Schur/block split of the solves and iterations of this process. The
block extents and the translation are part of the resume key (older checkpoints count as plain
HMC); the checkpoint stores the state of the "luscher"/"odometer" sequence (extra.dd_state), so a
resumed run is bitwise the uninterrupted one.

Clover (Wilson): --csw C (default 0: plain Wilson, the run is bitwise as before) adds the
Sheikholeslami-Wohlert term with coefficient c_sw (neoqcd.fermions.clover, openQCD's traditional
SW term, isw = 0; D = 1 + T - kappa H with T = i kappa c_sw sum_{mu<nu} sigma_{mu nu} Fhat_{mu nu}):
CloverHamiltonian, the even-odd pseudofermion phi^dagger (D_hat^dagger D_hat)^-1 phi with
D_hat = A_ee - kappa^2 H_eo A_oo^-1 H_oe on the outer level, and the small determinant
S_det = -2 log|det A_oo| (local, no solve) on the gauge level with the gauge action. Reference
torch path only: --fast, --kernel, --md-kernels, --kappa-heavy and --dd-blocks are refused (the
half-lattice operator and the fused kernels are c_sw = 0 only). --exact-logdet measures the clover
log det(D^dagger D). c_sw is part of the resume key (checkpoints without it count as c_sw = 0) and
of run_meta.json ("run"."clover"); the default --out name gets _csw<C>.

RHMC (staggered): --staggered-flavours N_f with 1 <= N_f < 2^(D/2) (N_f = 2 in 4D, 1 in 2D) runs the
rooted staggered RHMC of neoqcd.fermions.rhmc (RootedStaggeredHamiltonian, reference operator),
weight det(M_ee)^gamma with gamma = N_f / 2^(D/2): n_pf = --rhmc-n-pf pseudofermions (default 1),
rational approximations on the rigorous spectral interval [m^2, m^2 + D^2] widened by the relative
--rhmc-margin (default 0.01): action and Metropolis r_S ~ x^(-gamma/n_pf) and heat bath
r_H ~ x^(gamma/(2 n_pf)) with certified relative error <= --rhmc-action-approx-tol (default 1e-12),
MD force r_F ~ x^(-gamma/n_pf) with <= --rhmc-force-approx-tol (default 1e-7), or explicit
numbers of poles --rhmc-action-degree / --rhmc-heatbath-degree / --rhmc-force-degree. Multishift CG
from zero (--no-reuse-guess is then implied), --solver-tol for the force solves, --action-tol
(default min(--solver-tol, 1e-12)) for the action and heat-bath solves; an unconverged multishift
solve always raises. Omitted, or N_f = 2^(D/2): the unrooted StaggeredHamiltonian, bitwise as
before. Not with --fast (no half-lattice rooted term) and not with --md-kernels (the RHMC runs the
torch MD, as validated in doc/fermions.md 5g). The flavour count and the approximation
settings are part of the resume key (extra.rhmc; absent for unrooted runs); run_meta.json "run"
"rhmc" records the resolved approximations (method, degree, certified error), the spectral interval
and the bound on the bias (RootedStaggeredPseudofermion.approximation_info); "logdet" stays
log det M_ee (not multiplied by gamma).

Convergence (Wilson, and staggered, reference or --fast; not the rooted RHMC, whose multishift
solves always raise): every solve is checked on its true relative residual
(neoqcd.fermions.pseudofermion, convergence policy); --on-unconverged raise (default) | warn |
ignore. `max_residual` is the largest true relative residual of the solves of the trajectory
(over replicas and solves; empty without fermion solves).

Start: --start cold (default) | hot, or --start-config PATH: the gauge field of another run's checkpoint
(PATH its directory, or the checkpoint prefix / .pt / .json; any checkpoint of this driver, plain,
Hasenbusch or DD), loaded bitwise, e.g. thermalised configurations for a DD-HMC run or for another
integrator. The source's lattice and gauge group must be the run's and its batch --batch, unless
--start-replicas i0,i1,... (as many as --batch, distinct, each below the source batch) picks
replicas; anything else is an error. Only the links are taken: the run has its own --seed,
couplings and translation state (a source at other couplings is accepted, with one log line). The
origin (source prefix, trajectory, batch, replicas, couplings, seed, sha256 of its .pt) is in
run_meta.json "run"."start" and in the checkpoint (extra.start_origin). --start-config and
--start-replicas are part of the resume key (extra.start; cold/hot runs and older checkpoints have
none), so the new run resumes only with them and never as the source run; the default --out name
gets the suffix _from-<source directory>, and an --out whose checkpoint is the source is refused.

Resume: --resume reads <out>/checkpoint.*, checks that the physics parameters agree, drops CSV
rows past the checkpoint and continues with the stored generator state: the continuation is
bitwise identical to an uninterrupted run with the same seed (same device and thread count).
The solver path is part of the check (`solver_key`: --fast, and with it --precision,
--colour-product, --check-every, --inner-tol / --max-outer with mixed precision and --force-guess /
--force-tol when given; plus --kernel, --link-layout and --md-kernels): a run is resumed only with
the settings it was started with, so run_meta.json describes the whole run. Checkpoints written before the key had the solver path take it from the
run_meta.json written with them, else from the defaults (reference path); one line in the log says so.
So are the CG settings of every path (`solve_key`, entry "solves" since 5 December): --solver-tol,
the action tolerance in use and --no-reuse-guess (older checkpoints: from their run_meta.json, else
the defaults, with one log line). A refused resume names every differing setting. The integrator
(--tau, --n-steps, the substeps, --integrator) is not in the key: it may change between segments.
A run started before the defaults changed (12 December) holds its solver options in its checkpoint;
resumed with the new defaults it is refused, and the message gives the options that reproduce the
checkpoint's (--reference for a reference run, else the explicit --fast ... list).

Time limit: --max-minutes M (default none) stops the run before a trajectory that would end more
than M minutes after the start of the process, the estimate being the longest trajectory of this
process (at least one trajectory always runs); the final checkpoint, run_meta.json (with "run"
"time_limit" and "finished": false) and observables.npz are then written as at a normal end, and
--resume continues the run. Not in the resume key; without it the run is as before.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
import time
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neoqcd.fermions._gauge import SUN_haar, SUN_identity  # noqa: E402
from neoqcd.fermions.hmc import HMC, INTEGRATORS, Hamiltonian, WilsonGaugeAction  # noqa: E402
from neoqcd.fermions.io import (  # noqa: E402
    ObservableWriter,
    atomic_json_save,
    load_state,
    n_flavours,
    read_observables,
    restore_generator,
    save_state,
    source_info,
    write_npz,
)
from neoqcd.fermions.fast import (  # noqa: E402
    FORCE_GUESSES,
    FastTwoFlavourHamiltonian,
    FastTwoFlavourWilson,
    resolve_colour_product,
)
from neoqcd.fermions.fast_terms import FastHasenbuschHamiltonian, FastStaggeredHamiltonian  # noqa: E402
from neoqcd.fermions import fused as fused_mod  # noqa: E402
from neoqcd.fermions import fused_hmc as fused_hmc_mod  # noqa: E402
from neoqcd.fermions import fused_cg as fused_cg_mod  # noqa: E402
from neoqcd.fermions.fused_cg import CG_KERNELS  # noqa: E402
from neoqcd.fermions.fused_hasenbusch import FusedMDHasenbuschHamiltonian  # noqa: E402
from neoqcd.fermions.ddhmc import DDHMC, BlockDecomposition, DDHMCHamiltonian  # noqa: E402
from neoqcd.fermions.fast_ddhmc import FastDDHMCHamiltonian  # noqa: E402
from neoqcd.fermions.hasenbusch import HasenbuschHamiltonian  # noqa: E402
from neoqcd.fermions.krylov import SOLVERS  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402
from neoqcd.fermions.pseudofermion import TwoFlavourHamiltonian  # noqa: E402
from neoqcd.fermions.rhmc import RootedStaggeredHamiltonian  # noqa: E402
from neoqcd.fermions.staggered_pseudofermion import StaggeredHamiltonian  # noqa: E402

OBS_FIELDS = (
    "traj",            # trajectory index (0-based, thermalisation included)
    "replica",         # batch entry b
    "therm",           # 1 during thermalisation
    "plaquette",       # <Re tr U_p / N> of the configuration after the Metropolis step
    "dH",              # H(U', P') - H(U, P) of the proposal
    "accepted",        # 0/1
    "exp_mdH",         # exp(-dH)
    "logdet",          # exact log det of the fermion weight (Wilson: log det D^dag D; staggered: log det M_ee); empty if not measured
    "solves",          # CG solves in this trajectory (batched: one solve serves the B replicas)
    "cg_iter",         # sum over solves of the largest per-replica iteration count (cost of the batch)
    "cg_iter_replica", # CG iterations of this replica in this trajectory
    "wall_s",          # wall time of the trajectory (whole batch)
    "solve_s",         # wall time spent inside the CG solves of this trajectory
    "s_per_solve",     # solve_s / solves
    "max_residual",    # largest true relative CG residual of the trajectory's solves (all replicas)
)

STATE_NAME = "checkpoint"
DEFAULT_EXACT_MAX_DIM = 3072


def obs_fields(args):
    """CSV columns of a run: OBS_FIELDS, plus for DD-HMC shift_0, ..., shift_{D-1}, the translation
    U'(n) = U(n - shift) applied to this replica before the trajectory (DDHMC.cycle, stats["shifts"])."""
    if args.dd_blocks is None:
        return OBS_FIELDS
    return OBS_FIELDS + tuple(f"shift_{mu}" for mu in range(args.D))


def csv_header(path):
    """The header of an existing CSV, or None."""
    try:
        with open(path, newline="", encoding="utf-8") as handle:
            return next(csv.reader(handle), None)
    except OSError:
        return None


# ---- arguments ----------------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HMC benchmark for N_f = 2 Wilson / staggered fermions.")
    p.add_argument("--D", type=int, default=4)
    p.add_argument("--T", type=int, default=4)
    p.add_argument("--L", type=int, default=4)
    p.add_argument("--N", type=int, default=3)
    p.add_argument("--beta", type=float, default=5.6)
    p.add_argument("--kappa", type=float, default=None, help="Wilson hopping parameter (--fermions wilson).")
    p.add_argument("--mass", type=float, default=None, help="Staggered bare mass (--fermions staggered).")
    p.add_argument("--fermions", choices=("wilson", "staggered", "none"), default="wilson")
    p.add_argument("--time-sign", type=float, default=-1.0, choices=(-1.0, 1.0),
                   help="Fermion boundary phase in time: -1 antiperiodic, +1 periodic.")
    p.add_argument("--csw", type=float, default=0.0,
                   help="Wilson: Sheikholeslami-Wohlert coefficient c_sw (openQCD convention; default 0 = plain "
                        "Wilson). Reference path only (module doc, Clover).")
    p.add_argument("--batch", type=int, default=1, help="Independent chains B, run as one batch.")
    p.add_argument("--tau", type=float, default=1.0, help="Trajectory length.")
    p.add_argument("--n-steps", type=int, default=10, help="Outer integrator steps per trajectory.")
    p.add_argument("--n-gauge-substeps", type=int, default=4,
                   help="Gauge steps per outer position update (ignored with --fermions none).")
    p.add_argument("--integrator", default="omelyan",
                   help=f"One of {INTEGRATORS}, or one per level separated by commas (outer first).")
    p.add_argument("--solver-tol", type=float, default=1e-10, help="CG relative residual (force solves).")
    p.add_argument("--action-tol", type=float, default=None, help="CG relative residual (Metropolis solves).")
    p.add_argument("--max-iter", type=int, default=5000, help="CG iteration cap per solve.")
    p.add_argument("--no-reuse-guess", dest="reuse_guess", action="store_false",
                   help="Start every CG from zero: a deterministic CG start (reversible to the solver "
                        "tolerance; with --fast the batched CG still couples the chains at that level). "
                        "Implied by the RHMC (rooted staggered), whose multishift CG always starts from zero.")
    p.add_argument("--reference", action="store_true",
                   help="The defaults of before 12 December for every solver option not given (the reference "
                        "torch path; module doc, Defaults).")
    p.add_argument("--fast", action="store_true",
                   help="Wilson or staggered: half-lattice operator and lean CG (neoqcd.fermions.fast, "
                        "fast_terms); same physics. Default for plain Wilson HMC (module doc, Defaults).")
    p.add_argument("--no-fast", dest="fast", action="store_false",
                   help="The reference operator and CG (and the reference defaults of the fast-only options).")
    p.add_argument("--kappa-heavy", type=float, default=None,
                   help="Wilson: Hasenbusch mass preconditioning with this heavier-quark kappa' < kappa.")
    p.add_argument("--hasenbusch-layout", choices=("nested", "shared"), default=None,
                   help="With --kappa-heavy: nested (ratio > heavy > gauge, default) or shared ([ratio, heavy] > gauge).")
    p.add_argument("--n-ratio-substeps", type=int, default=None,
                   help="With --kappa-heavy: steps of the ratio level per HMC outer step (default 1).")
    p.add_argument("--n-heavy-substeps", type=int, default=None,
                   help="With --kappa-heavy --hasenbusch-layout nested: heavy steps per ratio position update (default 1).")
    p.add_argument("--dd-blocks", type=str, default=None,
                   help="Wilson: domain-decomposed HMC (Luescher hep-lat/0409106) with these block extents "
                        "b0,b1,... (one per direction, or one value for all); absent = plain HMC.")
    p.add_argument("--dd-translation", choices=("random", "luscher", "odometer", "none"), default=None,
                   help="With --dd-blocks: translation of the gauge field before every trajectory (default random; "
                        "luscher = appendix C of the paper; none is not ergodic).")
    p.add_argument("--n-block-substeps", type=int, default=None,
                   help="With --dd-blocks: block-force steps per Schur-force position update (default 1).")
    p.add_argument("--precision", choices=("double", "mixed"), default=None,
                   help="With --fast: 'mixed' uses complex64 inner CG with complex128 residuals (default for plain "
                        "Wilson HMC; double with --reference).")
    p.add_argument("--colour-product", choices=("auto", "matmul", "broadcast", "broadcast_sum"), default=None,
                   help="With --fast: SU(N) x spinor product; auto (default) = broadcast_sum on CUDA, matmul on CPU.")
    p.add_argument("--kernel", choices=("auto", "cuda", "cpu", "loop", "off"), default=None,
                   help="With --fast, Wilson (Hasenbusch included): fused hop kernel (neoqcd.fermions.fused); "
                        "off = the --fast operator. Default: cuda for plain Wilson HMC on a GPU where it loads, "
                        "else off (module doc, Defaults).")
    p.add_argument("--link-layout", choices=fused_mod.LINK_LAYOUTS, default=None,
                   help=f"With --kernel: link layout of the compiled kernel (default {fused_mod.DEFAULT_LINK_LAYOUT}).")
    p.add_argument("--md-kernels", default=None,
                   help="With --kernel cuda|cpu|auto: fused kernels for the rest of the trajectory "
                        "(neoqcd.fermions.fused_hmc): none, all (default with --kernel cuda where the library "
                        f"loads), or a comma list of {', '.join(fused_hmc_mod.MD_COMPONENTS)}. With --fermions "
                        f"staggered (no --kernel): {', '.join(fused_hmc_mod.GAUGE_MD_COMPONENTS)} (= all), on the "
                        "device's target.")
    p.add_argument("--cg-kernel", choices=CG_KERNELS, default=None,
                   help="With --md-kernels including cg (plain Wilson): step = FusedCGStep; iter, fused, iter12, "
                        "fused12, iter12_c3, ... = one library call per CG iteration (neoqcd.fermions.fused_cg). "
                        "Default iter12_c3 with --kernel cuda where the library loads, else step.")
    p.add_argument("--check-every", type=int, default=None,
                   help="With --fast: host convergence check of the CG every k iterations (default 10).")
    p.add_argument("--inner-tol", type=float, default=None,
                   help="With --precision mixed: relative tolerance of the complex64 inner solves (default 1e-6).")
    p.add_argument("--max-outer", type=int, default=None,
                   help="With --precision mixed: maximum outer (defect-correction) steps per solve (default 30).")
    p.add_argument("--solver", choices=SOLVERS, default=None,
                   help="With --fast --precision mixed, Wilson plain HMC: cg (defect correction) or rucg (complex64 "
                        "CG with complex128 reliable updates, neoqcd.fermions.krylov.reliable_cg; the default "
                        "with mixed precision, cg with --reference).")
    add_force_solve_args(p)
    add_rhmc_args(p)
    p.add_argument("--on-unconverged", choices=("raise", "warn", "ignore"), default=None,
                   help="Wilson and staggered (not the rooted RHMC): a solve above 10 max(tol, 1e3 eps) in true "
                        "relative residual raises (default), warns once per kind, or is ignored.")
    p.add_argument("--start", choices=("cold", "hot"), default=None, help="Initial links (default cold).")
    p.add_argument("--start-config", type=str, default=None,
                   help="Start from the gauge field of another run's checkpoint: its directory or the checkpoint "
                        "prefix / .pt / .json (module doc, Start). Replaces --start.")
    p.add_argument("--start-replicas", type=str, default=None,
                   help="With --start-config: the source replicas to start from, i0,i1,... (as many as --batch).")
    p.add_argument("--therm", type=int, default=0, help="Thermalisation trajectories (recorded with therm = 1).")
    p.add_argument("--n-traj", type=int, default=100, help="Measured trajectories after thermalisation.")
    p.add_argument("--meas-every", type=int, default=1, help="Exact log det and progress line every k trajectories.")
    p.add_argument("--checkpoint-every", type=int, default=50, help="Checkpoint every k trajectories (0: end only).")
    p.add_argument("--max-minutes", type=float, default=None,
                   help="Stop before a trajectory that would end more than this many minutes after the start of the "
                        "process (estimate: the longest trajectory so far) and write the final checkpoint "
                        "(module doc, Time limit). Default: no limit.")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--out", type=str, default=None, help="Output directory (default output/hmc_fermions/<name>).")
    p.add_argument("--resume", action="store_true", help="Continue from <out>/checkpoint.*.")
    p.add_argument("--allow-kernel-change", action="store_true",
                   help="With --resume: continue even if the hop kernel or the MD target resolves otherwise than "
                        "in the checkpoint (e.g. --kernel auto without nvcc): other arithmetic from there on, "
                        "recorded per segment in run_meta.json.")
    p.add_argument("--overwrite", action="store_true", help="Start afresh in a directory that holds a previous run.")
    p.add_argument("--exact-logdet", action="store_true", help="Measure the exact fermion log det (tiny lattices only).")
    p.add_argument("--exact-max-dim", type=int, default=DEFAULT_EXACT_MAX_DIM,
                   help="Refuse --exact-logdet if the dense even-odd matrix is larger than this.")
    p.add_argument("--gamma-S", type=float, default=2.0, help="S parameter of the Gamma method.")
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(fast=None)  # None = not given (`apply_defaults`)
    args = p.parse_args(argv)
    validate_args(args)
    return args


def add_force_solve_args(p):
    """--force-guess and --force-tol (module doc, Force solves); shared with main_snf_fermions.py."""
    p.add_argument("--force-guess", choices=FORCE_GUESSES, default=None,
                   help="With --fast, Wilson: initial guess of the force solves, last (the last solution; the default "
                        "except for plain Wilson HMC in main_hmc.py, where it is zero) or zero (reversible to rounding "
                        "at any --force-tol; freezes converged configurations in the batched CG).")
    p.add_argument("--force-tol", type=float, default=None,
                   help="With --fast, Wilson: CG relative residual of the force solves only (default --solver-tol; "
                        "1e-5 with the zero guess of plain Wilson HMC in main_hmc.py); the action solves keep "
                        "--action-tol.")


def validate_force_solves(args, unsupported=None):
    """--force-guess / --force-tol need --fast with Wilson fermions (and no `unsupported` option, a
    message naming it); --force-tol > 0. Fills in --force-guess last; --force-tol stays None (=
    --solver-tol). Values filled in by main_hmc.py's `apply_defaults` do not count as given."""
    filled = (getattr(args, "defaults", None) or {}).get("filled", {})
    given = [f"--{n.replace('_', '-')}" for n in ("force_guess", "force_tol")
             if getattr(args, n) is not None and n not in filled]
    if given:
        if args.fermions != "wilson" or not args.fast:
            raise SystemExit(f"{' and '.join(given)} need --fast with --fermions wilson")
        if unsupported:
            raise SystemExit(f"{' and '.join(given)}: {unsupported}")
    if args.force_tol is not None and not args.force_tol > 0:
        raise SystemExit("--force-tol must be > 0")
    args.force_guess = "last" if args.force_guess is None else args.force_guess


def force_solve_kwargs(args):
    """Keywords of the Wilson fast term for --force-guess / --force-tol: none when they are not given,
    so that the term is built exactly as before (last guess, force tolerance = --solver-tol)."""
    kw = {}
    if getattr(args, "force_guess", None) not in (None, "last"):
        kw["force_guess"] = args.force_guess
    if getattr(args, "force_tol", None) is not None:
        kw["force_tol"] = float(args.force_tol)
    if getattr(args, "solver", None) not in (None, "cg"):  # main_hmc.py --solver (not in the other drivers)
        kw["solver"] = args.solver
    return kw


def force_solve_info(fermion):
    """run_meta.json "run"."force_solves" of a Wilson fast term (None for other terms)."""
    if not isinstance(fermion, FastTwoFlavourWilson):
        return None
    info = {"guess": fermion.force_guess, "tol": fermion.force_tolerance, "freeze": fermion.freeze,
            "action_tol": fermion.action_tol}
    if getattr(fermion, "solver", "cg") != "cg":
        info["solver"] = fermion.solver
    return info


RHMC_DEFAULTS = {"rhmc_n_pf": 1, "rhmc_action_approx_tol": 1e-12, "rhmc_force_approx_tol": 1e-7, "rhmc_margin": 0.01}
RHMC_DEGREES = ("rhmc_action_degree", "rhmc_heatbath_degree", "rhmc_force_degree")


def add_rhmc_args(p):
    """--staggered-flavours and the --rhmc-* options (module doc, RHMC)."""
    p.add_argument("--staggered-flavours", type=int, default=None,
                   help="Staggered: N_f = gamma 2^(D/2); below 2^(D/2) (2 in 4D) the rooted RHMC with det(M_ee)^gamma "
                        "(neoqcd.fermions.rhmc). Default: 2^(D/2), one unrooted staggered field.")
    p.add_argument("--rhmc-n-pf", type=int, default=None, help="RHMC: pseudofermion fields (default 1).")
    p.add_argument("--rhmc-action-approx-tol", type=float, default=None,
                   help="RHMC: certified relative error of the action (Metropolis) and heat-bath approximations "
                        "(default 1e-12).")
    p.add_argument("--rhmc-force-approx-tol", type=float, default=None,
                   help="RHMC: certified relative error of the MD force approximation (default 1e-7).")
    for name in ("action", "heatbath", "force"):
        p.add_argument(f"--rhmc-{name}-degree", type=int, default=None,
                       help=f"RHMC: number of poles of the {name} approximation (overrides its tolerance).")
    p.add_argument("--rhmc-margin", type=float, default=None,
                   help="RHMC: relative margin of the spectral interval [m^2, m^2 + D^2] (default 0.01).")


def is_rooted(args):
    """True for the rooted staggered RHMC (--staggered-flavours below 2^(D/2))."""
    return getattr(args, "staggered_flavours", None) is not None


def validate_rhmc(args):
    """--staggered-flavours and --rhmc-* (module doc, RHMC). N_f = 2^(D/2) is the unrooted run and is
    normalised to None (same Hamiltonian and resume key as without the option); rooted runs get the
    defaults of the unset --rhmc-* options."""
    full = 2 ** (args.D // 2)
    if args.staggered_flavours is not None:
        if args.fermions != "staggered":
            raise SystemExit("--staggered-flavours is for --fermions staggered")
        if not 1 <= args.staggered_flavours <= full:
            raise SystemExit(f"--staggered-flavours: 1 .. {full} in {args.D}D, got {args.staggered_flavours}")
        if args.staggered_flavours == full:
            args.staggered_flavours = None
    names = tuple(RHMC_DEFAULTS) + RHMC_DEGREES
    if not is_rooted(args):
        given = [f"--{n.replace('_', '-')}" for n in names if getattr(args, n) is not None]
        if given:
            raise SystemExit(f"{', '.join(given)} need --staggered-flavours below {full} (the rooted RHMC)")
        return
    if args.fast:
        raise SystemExit("--staggered-flavours below 2^(D/2): the RHMC runs the reference operator, not --fast")
    if args.md_kernels:  # validated without kernels (doc/fermions.md, 5g); the RHMC gauge term is not fused
        raise SystemExit("--staggered-flavours below 2^(D/2): the RHMC runs the torch MD, not --md-kernels "
                         f"{','.join(args.md_kernels)}")
    for name, value in RHMC_DEFAULTS.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    if args.rhmc_n_pf < 1 or any(getattr(args, n) is not None and getattr(args, n) < 1 for n in RHMC_DEGREES):
        raise SystemExit("--rhmc-n-pf and the --rhmc-*-degree options must be >= 1")
    if not (args.rhmc_action_approx_tol > 0 and args.rhmc_force_approx_tol > 0 and args.rhmc_margin >= 0):
        raise SystemExit("--rhmc-action-approx-tol and --rhmc-force-approx-tol must be > 0, --rhmc-margin >= 0")


def rhmc_key(args):
    """Resume-key entry of the RHMC: None for unrooted runs (their checkpoints have no extra.rhmc),
    else the flavours, exponent and approximation settings."""
    if not is_rooted(args):
        return None
    key = {"n_flavours": int(args.staggered_flavours),
           "exponent": str(Fraction(int(args.staggered_flavours), 2 ** (args.D // 2))),
           "n_pf": int(args.rhmc_n_pf), "action_approx_tol": float(args.rhmc_action_approx_tol),
           "force_approx_tol": float(args.rhmc_force_approx_tol), "margin": float(args.rhmc_margin)}
    key.update({n[len("rhmc_"):]: None if getattr(args, n) is None else int(getattr(args, n)) for n in RHMC_DEGREES})
    return key


# o---o---o   one colour vector per site, phases on the
# |   |   |   links; the root is taken on the even sites
# o---o---o
def build_rooted_staggered(args, geometry):
    """RootedStaggeredHamiltonian of --staggered-flavours / --rhmc-* (fermion outside, gauge inside)."""
    full = 2 ** (geometry.D // 2)
    ham = RootedStaggeredHamiltonian(
        args.beta, args.mass, geometry, exponent=Fraction(int(args.staggered_flavours), full),
        n_gauge_substeps=args.n_gauge_substeps, n_pf=args.rhmc_n_pf, time_sign=args.time_sign,
        spectral_margin=args.rhmc_margin, action_approx_tol=args.rhmc_action_approx_tol,
        force_approx_tol=args.rhmc_force_approx_tol, action_degree=args.rhmc_action_degree,
        heatbath_degree=args.rhmc_heatbath_degree, force_degree=args.rhmc_force_degree,
        solver_tol=args.solver_tol, action_solver_tol=args.action_tol, max_iter=args.max_iter)
    return ham, ham.fermion


def run_flavours(args):
    """N_f of the run: --staggered-flavours for the RHMC, else io.n_flavours."""
    return int(args.staggered_flavours) if is_rooted(args) else n_flavours(args.fermions, args.D)


# ---- defaults (module doc, Defaults) ------------------------------------------------------------
# The solver options whose default depends on the run (None on the command line: not given). The
# reference set is the defaults of before 12 December 2026, the fast set those of plain Wilson HMC since.
REFERENCE_DEFAULTS = {"fast": False, "kernel": "off", "md_kernels": "none", "cg_kernel": "step", "precision": "double",
                      "solver": "cg", "force_guess": "last", "force_tol": None}
FAST_DEFAULTS = {"fast": True, "kernel": "cuda", "md_kernels": "all", "cg_kernel": "iter12_c3", "precision": "mixed",
                 "solver": "rucg", "force_guess": "zero", "force_tol": 1e-5}
_PROBES = {}


def kernel_probe(device, D, T, L, N):
    """What the compiled kernels of the defaults can use on `device` for a D-dimensional SU(N) lattice
    (cached per device, D and N): {"hop", "md", "cg": bool, "reason": why the first missing one is
    missing, or None}. Only a CUDA device is probed: on the CPU the host build (--kernel cpu) is a test
    path, never a default. The libraries are built or loaded here, as `resolve_fused_kernel` does later
    (the cache is shared)."""
    key = (str(device), D, N)
    if key not in _PROBES:
        out = {"hop": False, "md": False, "cg": False, "reason": None}
        if device.type != "cuda":
            out["reason"] = f"no compiled kernels by default on {device.type} (the host build is a test path)"
        else:
            try:
                geometry = Geometry(D, T, L, N)
            except ValueError as exc:  # refused later by the argument checks, with their message
                geometry, why = None, str(exc)
            resolved, why = ("fast", why) if geometry is None else fused_mod.resolve_kernel("auto", device, geometry)
            out["hop"] = resolved == "cuda"
            if not out["hop"]:
                out["reason"] = f"the CUDA hop kernel is unavailable: {why}"
            else:
                out["md"], why = fused_hmc_mod.md_backend_status("cuda", device)
                if not out["md"]:
                    out["reason"] = f"the CUDA MD kernel library is unavailable: {why}"
                else:
                    out["cg"], why = fused_cg_mod.cg_backend_status("cuda", device)
                    if not out["cg"]:
                        out["reason"] = f"the CUDA CG kernel library is unavailable: {why}"
        _PROBES[key] = out
    return dict(_PROBES[key])


def plain_wilson(args):
    """Plain Wilson HMC: the runs whose defaults are the fast set (module doc, Defaults)."""
    return args.fermions == "wilson" and not float(args.csw) and args.kappa_heavy is None and args.dd_blocks is None


def why_reference(args):
    """Why a run takes the reference set of defaults (None for plain Wilson HMC without --reference)."""
    if args.reference:
        return "--reference"
    for name, on in (("--fermions " + args.fermions, args.fermions != "wilson"), ("--csw", bool(float(args.csw))),
                     ("--kappa-heavy", args.kappa_heavy is not None), ("--dd-blocks", args.dd_blocks is not None)):
        if on:
            return f"{name}: the fast defaults are for plain Wilson HMC"
    if args.T % 2 or args.L % 2:
        return f"{ODD_EXTENTS} (--T {args.T} --L {args.L})"
    return None


ODD_EXTENTS = "odd extents: the --fast operator is even-odd, so the reference path"


def apply_defaults(args):
    """Fill in the solver options of REFERENCE_DEFAULTS that were not given (None) and record what was
    filled in args.defaults (run_meta.json "run"."defaults"). Plain Wilson HMC without --reference takes
    FAST_DEFAULTS, except where an option given excludes them (--no-fast: every fast-only option at its
    reference value; --precision double: --solver cg; --force-guess last: --force-tol = --solver-tol;
    --kernel other than cuda: no MD or CG kernels) and except the kernels `kernel_probe` finds unusable
    on the run's device (then --kernel off, --md-kernels none, --cg-kernel step, as far as needed).
    Every other run takes the reference set."""
    reason = why_reference(args)
    filled, notes = {}, []

    def fill(name, value):
        if getattr(args, name) is None:
            setattr(args, name, value)
            filled[name] = value

    fill("fast", reason is None)
    if reason is None and not args.fast:
        reason = "--no-fast"
    if reason is not None and reason.startswith(ODD_EXTENTS):
        notes.append(reason)
    #  @_'-'   the reference path: slower, and on purpose
    if reason is not None:
        for name, value in REFERENCE_DEFAULTS.items():
            fill(name, value)
    else:
        fill("precision", "mixed")
        fill("solver", "rucg" if args.precision == "mixed" else "cg")
        fill("force_guess", "zero")
        fill("force_tol", FAST_DEFAULTS["force_tol"] if args.force_guess == "zero" else None)
        probe = None
        if args.kernel in (None, "cuda") and None in (args.kernel, args.md_kernels, args.cg_kernel):
            probe = kernel_probe(choose_device(args.device), args.D, args.T, args.L, args.N)
        if args.kernel is None:
            fill("kernel", "cuda" if probe["hop"] else "off")
        cuda = args.kernel == "cuda" and probe is not None and probe["hop"]
        fill("md_kernels", "all" if cuda and probe["md"] else "none")
        try:
            md = fused_hmc_mod.parse_md_kernels(args.md_kernels)
        except ValueError:  # refused below by validate_args, with its message
            md = ()
        fill("cg_kernel", "iter12_c3" if cuda and probe["cg"] and "cg" in md else "step")
        downgraded = [k for k in ("kernel", "md_kernels", "cg_kernel") if k in filled and filled[k] != FAST_DEFAULTS[k]]
        if probe is not None and probe["reason"] is not None and downgraded:
            notes.append(probe["reason"])
    args.defaults = {"set": "reference" if reason is not None else "fast", "why": reason or "plain Wilson HMC",
                     "filled": filled, "notes": notes}


def option_flags(options):
    """'--name value' for a dict of options (the log line of the defaults, the hint of a refused resume;
    also main_orex_fermions.py): True / False as --name / --no-name, None (e.g. --force-tol at
    --solver-tol) as nothing."""
    out = []
    for name, value in options.items():
        flag = "--" + name.replace("_", "-")
        if isinstance(value, bool):
            out.append(flag if value else "--no-" + flag[2:])
        elif value is not None:
            out.append(f"{flag} {value:g}" if isinstance(value, float) else f"{flag} {value}")
    return " ".join(out)


def defaults_log_line(args, device):
    """(line, is_warning) saying what the defaults of a plain Wilson HMC run resolved to, or None for
    the runs that take the reference set (their defaults did not change; a plain Wilson run on odd
    extents excepted) or when every option was given. A warning (stderr whatever --quiet says) when a
    run on a GPU goes without its kernels."""
    d = getattr(args, "defaults", None)
    if not d or not d["filled"] or (d["set"] != "fast" and not d["notes"]):
        return None
    line = f"defaults (plain Wilson HMC, since 12 December): {option_flags(d['filled'])}"
    if d["notes"]:
        line += f" ({'; '.join(d['notes'])})"
    warning = bool(d["notes"]) and device.type == "cuda"
    return ("WARNING: " if warning else "") + line + "; --reference for the reference path", warning


def validate_args(args):
    apply_defaults(args)
    if args.fermions == "wilson":
        if args.kappa is None:
            raise SystemExit("--fermions wilson needs --kappa")
        if args.mass is not None:
            raise SystemExit("--mass is for --fermions staggered")
    elif args.fermions == "staggered":
        if args.mass is None or args.mass <= 0:
            raise SystemExit("--fermions staggered needs --mass > 0")
        if args.kappa is not None:
            raise SystemExit("--kappa is for --fermions wilson")
    elif args.kappa is not None or args.mass is not None:
        raise SystemExit("--fermions none takes neither --kappa nor --mass")
    validate_clover(args)
    for name in ("D", "T", "L", "N", "batch", "n_steps", "n_gauge_substeps", "meas_every", "max_iter"):
        if getattr(args, name) < 1:
            raise SystemExit(f"--{name.replace('_', '-')} must be >= 1")
    if args.N not in (2, 3):
        raise SystemExit("--N must be 2 or 3")
    if args.therm < 0 or args.n_traj < 0 or args.checkpoint_every < 0:
        raise SystemExit("--therm, --n-traj, --checkpoint-every must be >= 0")
    if args.max_minutes is not None and not args.max_minutes > 0:
        raise SystemExit("--max-minutes must be > 0")
    if args.fermions != "none" and (args.T % 2 or args.L % 2):
        raise SystemExit("even-odd pseudofermions need even T and L")
    if args.exact_logdet and args.fermions == "none":
        raise SystemExit("--exact-logdet needs fermions")
    if args.fast and args.fermions == "none":
        raise SystemExit("--fast is for --fermions wilson or staggered")
    if args.kappa_heavy is not None:
        if args.fermions != "wilson":
            raise SystemExit("--kappa-heavy is for --fermions wilson")
        if not 0 < args.kappa_heavy < args.kappa:
            raise SystemExit("--kappa-heavy must satisfy 0 < kappa_heavy < kappa")
        args.hasenbusch_layout = "nested" if args.hasenbusch_layout is None else args.hasenbusch_layout
        if args.n_heavy_substeps is not None and args.hasenbusch_layout != "nested":
            raise SystemExit("--n-heavy-substeps needs --hasenbusch-layout nested")
        for name in ("n_ratio_substeps", "n_heavy_substeps"):
            if getattr(args, name) is not None and getattr(args, name) < 1:
                raise SystemExit(f"--{name.replace('_', '-')} must be >= 1")
    else:
        for name in ("hasenbusch_layout", "n_ratio_substeps", "n_heavy_substeps"):
            if getattr(args, name) is not None:
                raise SystemExit(f"--{name.replace('_', '-')} needs --kappa-heavy")
    if args.precision != "double" and not args.fast:
        raise SystemExit("--precision mixed needs --fast")
    for name in ("colour_product", "check_every"):
        if getattr(args, name) is not None and not args.fast:
            raise SystemExit(f"--{name.replace('_', '-')} needs --fast")
    for name in ("inner_tol", "max_outer"):
        if getattr(args, name) is not None and args.precision != "mixed":
            raise SystemExit(f"--{name.replace('_', '-')} needs --fast --precision mixed")
    if args.kernel != "off":
        if args.fermions != "wilson":
            raise SystemExit("--kernel is for --fermions wilson (the fused kernel is Wilson only)")
        if not args.fast:
            raise SystemExit("--kernel needs --fast")
        args.link_layout = fused_mod.DEFAULT_LINK_LAYOUT if args.link_layout is None else args.link_layout
    elif args.link_layout is not None:
        raise SystemExit("--link-layout needs --kernel")
    try:  # staggered: "all" = the fermion-independent components; fermion_force / cg refused
        md = fused_hmc_mod.parse_md_kernels(args.md_kernels,
                                            fermions="staggered" if args.fermions == "staggered" else "wilson")
    except ValueError as exc:
        raise SystemExit(f"--md-kernels: {exc}")
    if md and args.fermions == "staggered":  # no hop kernel: the target is the device's (resolve_md_kernels)
        reason = fused_hmc_mod.kernel_supports(Geometry(args.D, args.T, args.L, args.N))
        if reason is not None:
            raise SystemExit(f"--md-kernels: {reason}")
    elif md:
        if args.kernel == "off":
            raise SystemExit("--md-kernels needs --kernel cuda, cpu or auto (and --fast)")
        if args.kernel == "loop":
            raise SystemExit("--md-kernels needs a compiled kernel: --kernel cuda, cpu or auto, not loop")
        if args.dd_blocks is not None:
            raise SystemExit("--md-kernels does not support DD-HMC (--dd-blocks)")
    args.md_kernels = list(md)
    args.cg_kernel = None if getattr(args, "cg_kernel", None) == "step" else getattr(args, "cg_kernel", None)
    if args.cg_kernel is not None and ("cg" not in md or args.fermions != "wilson" or args.kappa_heavy is not None):
        raise SystemExit("--cg-kernel needs --md-kernels with cg, plain Wilson fermions (no --kappa-heavy)")
    args.colour_product = "auto" if args.colour_product is None else args.colour_product
    args.check_every = 10 if args.check_every is None else args.check_every
    args.inner_tol = 1e-6 if args.inner_tol is None else args.inner_tol
    args.max_outer = 30 if args.max_outer is None else args.max_outer
    if args.check_every < 1:
        raise SystemExit("--check-every must be >= 1")
    if args.max_outer < 1 or not args.inner_tol > 0:
        raise SystemExit("--max-outer must be >= 1 and --inner-tol > 0")
    if args.resume and args.overwrite:
        raise SystemExit("--resume and --overwrite exclude each other")
    validate_force_solves(args, "not with --kappa-heavy" if args.kappa_heavy is not None else
                          "not with --dd-blocks" if args.dd_blocks is not None else None)
    if args.solver not in (None, "cg") and (args.fermions != "wilson" or args.precision != "mixed"
                                            or args.kappa_heavy is not None or args.dd_blocks is not None):
        raise SystemExit(f"--solver {args.solver} needs --fast --precision mixed with Wilson fermions "
                         "(plain HMC: not with --kappa-heavy or --dd-blocks)")
    validate_start(args)
    validate_dd(args)
    validate_rhmc(args)
    if args.on_unconverged is not None and (args.fermions == "none" or is_rooted(args)):
        raise SystemExit("--on-unconverged is for --fermions wilson or staggered (the multishift solves of the rooted "
                         "RHMC always raise)")
    if args.fermions != "none" and not is_rooted(args):  # every Wilson and staggered term has the check
        args.on_unconverged = "raise" if args.on_unconverged is None else args.on_unconverged
    levels = 1 if args.fermions == "none" else 2
    if args.kappa_heavy is not None and args.hasenbusch_layout == "nested":
        levels = 3
    if args.dd_blocks is not None:
        levels = 3
    integrator = [s.strip().lower() for s in args.integrator.split(",")]
    if len(integrator) == 1:
        integrator = integrator * levels
    if len(integrator) != levels or any(s not in INTEGRATORS for s in integrator):
        raise SystemExit(f"--integrator: {levels} level(s), each one of {INTEGRATORS}")
    args.integrator_levels = integrator


def validate_clover(args):
    """--csw (module doc, Clover): c_sw = 0 is plain Wilson and accepted everywhere; c_sw > 0 needs
    --fermions wilson on the reference path. Called before the solver-path checks, so that a clover
    run asking for a fast or fused path gets this message and not another one."""
    csw = float(args.csw)
    if not math.isfinite(csw) or csw < 0:
        raise SystemExit(f"--csw must be finite and >= 0, got {args.csw}")
    if csw == 0:
        return
    if args.fermions != "wilson":
        raise SystemExit("--csw is for --fermions wilson (the clover term of Wilson quarks)")
    refused = [("--kernel", args.kernel != "off"), ("--md-kernels", args.md_kernels not in (None, "", "none")),
               ("--fast", args.fast), ("--kappa-heavy", args.kappa_heavy is not None),
               ("--dd-blocks", args.dd_blocks is not None)]
    given = [name for name, on in refused if on]
    if given:
        raise SystemExit(f"--csw {csw:g} runs on the reference torch path only: {', '.join(given)} "
                         "(half-lattice operator, fused kernels, Hasenbusch, DD-HMC) are Wilson c_sw = 0 only")


def clover_info(args, ham):
    """run_meta.json "run"."clover" (None without --csw)."""
    if not getattr(args, "csw", 0.0):
        return None
    return {"csw": float(args.csw), "convention": "openQCD traditional SW term (isw = 0), Fhat with its trace "
                                                  "(neoqcd.fermions.clover, traceless=False)",
            "levels": [[[type(t).__name__ for t in terms], n] for terms, n in ham.levels]}


def validate_start(args):
    """--start / --start-config / --start-replicas (module doc, Start): sets args.start to "cold",
    "hot" or "checkpoint" and args.start_replicas to a list of ints (or None)."""
    if args.start_config is None:
        if args.start_replicas is not None:
            raise SystemExit("--start-replicas needs --start-config")
        args.start = "cold" if args.start is None else args.start
        return
    if args.start is not None:
        raise SystemExit("--start-config replaces --start (cold / hot): give one of them")
    args.start = "checkpoint"
    if args.start_replicas is None:
        return
    try:
        replicas = [int(x) for x in str(args.start_replicas).split(",")]
    except ValueError:
        raise SystemExit(f"--start-replicas: integers separated by commas, got {args.start_replicas!r}")
    if len(replicas) != args.batch:
        raise SystemExit(f"--start-replicas: {len(replicas)} replicas for --batch {args.batch}")
    if len(set(replicas)) != len(replicas) or min(replicas) < 0:
        raise SystemExit(f"--start-replicas: distinct non-negative indices, got {replicas}")
    args.start_replicas = replicas


def start_prefix(path):
    """Checkpoint prefix of --start-config (absolute): a run directory holds <dir>/checkpoint.*; a path
    ending in .pt or .json names the same prefix without the suffix."""
    path = Path(path).expanduser()
    if path.is_dir():
        path = path / STATE_NAME
    elif path.suffix in (".pt", ".json"):
        path = path.with_suffix("")
    return path.resolve()


def start_key(args):
    """Resume-key entry of the initial links: None for cold / hot (as before the entry existed), else
    the source checkpoint prefix and the replicas taken from it. A run started from a checkpoint
    resumes only with the same --start-config / --start-replicas, and its key differs from the source
    run's (whose entry is None or another source)."""
    if args.start != "checkpoint":
        return None
    return {"checkpoint": str(start_prefix(args.start_config)), "replicas": args.start_replicas}


# ><(((('>   links fished out of another run, bit for bit
def load_start_links(args, geometry, device):
    """(links, origin) for --start-config: the gauge field of the source checkpoint, bitwise, on
    `device`. The source's lattice and gauge group must be the run's, and its batch --batch unless
    --start-replicas picks replicas (each index below the source batch); anything else is a
    SystemExit. `origin` (run_meta.json "run"."start" and the checkpoint's extra.start_origin):
    the source prefix, its trajectory count, batch and replicas, its couplings and seed, and the
    sha256 of its .pt file (the source may later be extended or overwritten)."""
    import hashlib
    prefix = start_prefix(args.start_config)
    if not prefix.with_suffix(".json").exists() or not prefix.with_suffix(".pt").exists():
        raise SystemExit(f"--start-config: no checkpoint {prefix}.json / .pt")
    try:
        U, meta, _ = load_state(prefix, device="cpu")
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        raise SystemExit(f"--start-config: cannot read {prefix}: {exc.__class__.__name__}: {exc}")
    want = {"D": geometry.D, "T": geometry.T, "L": geometry.L, "N": geometry.N}
    if {k: meta["geometry"].get(k) for k in want} != want:
        raise SystemExit(f"--start-config: the checkpoint's lattice and gauge group {meta['geometry']} differ from "
                         f"the run's {want}")
    if U.dtype != torch.cdouble:
        raise SystemExit(f"--start-config: the checkpoint's links are {U.dtype}, the run needs complex128")
    source_batch = int(U.shape[0])
    if args.start_replicas is None:
        if source_batch != args.batch:
            raise SystemExit(f"--start-config: the checkpoint has batch {source_batch}, the run --batch {args.batch} "
                             "(--start-replicas picks replicas)")
        replicas = list(range(source_batch))
    else:
        replicas = list(args.start_replicas)
        if max(replicas) >= source_batch:
            raise SystemExit(f"--start-replicas: indices {replicas} out of range for the source batch {source_batch}")
        U = U[torch.tensor(replicas)]
    digest = hashlib.sha256(prefix.with_suffix(".pt").read_bytes()).hexdigest()
    extra = meta.get("extra", {})
    origin = {"checkpoint": str(prefix), "trajectory": int(meta["trajectory"]), "source_batch": source_batch,
              "replicas": replicas, "sha256_pt": digest,
              "source": {k: meta.get(k) for k in ("beta", "kappa", "mass", "fermions", "time_sign")}
              | {"seed": extra.get("seed"), "dd": extra.get("dd"), "kernel": extra.get("kernel")}}
    return U.to(device), origin


def parse_dd_blocks(text, D):
    """'4,4,4,4' or '4' -> a tuple of D ints (SystemExit on anything else)."""
    try:
        blocks = tuple(int(x) for x in str(text).split(","))
    except ValueError:
        raise SystemExit(f"--dd-blocks: integers separated by commas, got {text!r}")
    if len(blocks) == 1:
        blocks = blocks * D
    if len(blocks) != D:
        raise SystemExit(f"--dd-blocks: one extent per direction ({D}) or one for all, got {text!r}")
    return blocks


def validate_dd(args):
    """--dd-blocks and its options (module doc, DD-HMC). Sets args.dd_blocks to a tuple, the
    translation and the block substeps to their defaults."""
    if args.dd_blocks is None:
        for name in ("dd_translation", "n_block_substeps"):
            if getattr(args, name) is not None:
                raise SystemExit(f"--{name.replace('_', '-')} needs --dd-blocks")
        return
    if args.fermions != "wilson":
        raise SystemExit("--dd-blocks is for --fermions wilson (DD-HMC is N_f = 2 Wilson only)")
    if args.kappa_heavy is not None:
        raise SystemExit("--dd-blocks does not combine with Hasenbusch (--kappa-heavy)")
    blocks = parse_dd_blocks(args.dd_blocks, args.D)
    lattice = (args.T,) + (args.L,) * (args.D - 1)
    for mu, (n, b) in enumerate(zip(lattice, blocks)):
        if b < 4 or b % 2:
            raise SystemExit(f"--dd-blocks: block extents must be even and >= 4 (a block extent 2 leaves no "
                             f"active link), got {b} in direction {mu}")
        if n % b or (n // b) % 2:
            raise SystemExit(f"--dd-blocks: the extent {n} in direction {mu} must be an even multiple of the "
                             f"block extent {b} (chessboard of blocks)")
    args.dd_blocks = blocks
    args.dd_translation = "random" if args.dd_translation is None else args.dd_translation
    args.n_block_substeps = 1 if args.n_block_substeps is None else args.n_block_substeps
    if args.n_block_substeps < 1:
        raise SystemExit("--n-block-substeps must be >= 1")


def dd_key(args):
    """Resume-key entry of DD-HMC: None for plain HMC, else the block extents and the translation."""
    if args.dd_blocks is None:
        return None
    return {"blocks": [int(b) for b in args.dd_blocks], "translation": args.dd_translation}


def dd_translation(args):
    """The `DDHMC(translation=...)` value of --dd-translation ("none" -> None)."""
    return None if args.dd_translation == "none" else args.dd_translation


def dd_state(hmc):
    """Checkpoint entry of the "luscher"/"odometer" translation sequence (`DDHMC._k`, `_offset`)."""
    offset = getattr(hmc, "_offset", None)
    return {"k": int(hmc._k), "offset": None if offset is None else offset.cpu().tolist()}


def restore_dd_state(hmc, state, device):
    """Put the translation sequence of a checkpoint back into `hmc` (`dd_state`)."""
    hmc._k = int(state["k"])
    hmc._offset = None if state["offset"] is None else torch.tensor(state["offset"], dtype=torch.long, device=device)


def dd_cost(ham):
    """Integer counters (solves, CG iterations, calls, ...) of the Schur and block terms since this
    process started: the split of the cost between the global and the block solves."""
    return {name: {k: v for k, v in term.stats.items() if isinstance(v, int)}
            for name, term in (("schur", ham.schur), ("block", ham.block))}


def dd_run_info(args, ham, hmc):
    """run_meta.json "run"."dd": blocks, translation, active-link fraction, levels, cost split."""
    bd = ham.blocks
    sequence = args.dd_translation in ("luscher", "odometer")
    return {
        "blocks": list(bd.block_size), "n_blocks": list(bd.n_blocks), "translation": args.dd_translation,
        "n_regular": hmc.n_regular if sequence else None,
        "luscher_step": None if hmc.luscher_step is None else list(hmc.luscher_step),
        "active_fraction": bd.active_fraction, "expected_active_fraction": bd.expected_active_fraction(),
        "schur_components": ham.schur.n_components,
        "levels": [[[type(t).__name__ for t in terms], n] for terms, n in ham.levels],
        "n_schur_steps": args.n_steps, "n_block_substeps": args.n_block_substeps,
        "n_gauge_substeps": args.n_gauge_substeps,
        "cost_this_process": dd_cost(ham),
    }


def default_name(args):
    if args.fermions == "wilson":
        f = f"wilson_k{args.kappa:g}" + ("" if args.kappa_heavy is None else f"_hb{args.kappa_heavy:g}")
        f += f"_csw{args.csw:g}" if args.csw else ""
    elif args.fermions == "staggered":
        f = f"staggered_m{args.mass:g}" + (f"_nf{args.staggered_flavours}" if is_rooted(args) else "")
    else:
        f = "quenched"
    if args.dd_blocks is not None:
        f += "_dd" + "x".join(str(b) for b in args.dd_blocks)
    lat = f"{args.T}x{args.L}^{args.D - 1}".replace("^", "p")
    name = f"{f}_b{args.beta:g}_D{args.D}_{lat}_SU{args.N}_B{args.batch}_s{args.seed}"
    if args.start == "checkpoint":  # never the source run's directory
        name += "_from-" + start_prefix(args.start_config).parent.name
    return name


def physics_key(args):
    """Parameters that must agree between a checkpoint and a resumed run (the solver path
    included: `solver_key`)."""
    return {
        "geometry": {"D": args.D, "T": args.T, "L": args.L, "N": args.N},
        "batch": args.batch, "beta": float(args.beta), "fermions": args.fermions,
        "kappa": None if args.kappa is None else float(args.kappa),
        "mass": None if args.mass is None else float(args.mass),
        "time_sign": float(args.time_sign),
        "csw": float(args.csw),
        "kappa_heavy": None if args.kappa_heavy is None else float(args.kappa_heavy),
        "hasenbusch_layout": args.hasenbusch_layout,
        "kernel": args.kernel, "link_layout": args.link_layout,
        "md_kernels": list(args.md_kernels),
        "cg_kernel": getattr(args, "cg_kernel", None),
        "solver": solver_key(vars(args)),
        "solves": run_solve_key(args),
        "dd": dd_key(args),
        "start": start_key(args),
        "rhmc": rhmc_key(args),
    }


# the argument defaults of that time (the reference set): the solver settings of a run whose records predate
# the solver key (20 November)
SOLVER_KEY_DEFAULTS = {"fast": False, "precision": "double", "colour_product": "auto", "check_every": 10,
                       "inner_tol": 1e-6, "max_outer": 30, "force_guess": "last", "force_tol": None}


def solver_key(settings):
    """Resume-key entry of the fermion solver path, from a mapping of the settings (vars(args) or
    the "parameters" of a run_meta.json; missing entries take SOLVER_KEY_DEFAULTS): {"fast": False}
    for the reference path; with --fast also the precision, the requested colour product, the
    check interval and, with --precision mixed, inner_tol and max_outer (as `fast_key` of
    main_snf_fermions.py), and --force-guess / --force-tol when given (so the keys of runs without
    them are unchanged). These change the chain beyond bitwise (fast and reference agree to the
    solver tolerance; the check interval and the mixed settings change the CG iterates), so a run
    is resumed only with the same ones and run_meta.json describes the whole run."""
    s = dict(SOLVER_KEY_DEFAULTS)
    s.update({k: v for k, v in settings.items() if k in SOLVER_KEY_DEFAULTS and v is not None})
    if not s["fast"]:
        return {"fast": False}
    key = {"fast": True, "precision": s["precision"], "colour_product": s["colour_product"],
           "check_every": int(s["check_every"])}
    if s["precision"] == "mixed":
        key.update(inner_tol=float(s["inner_tol"]), max_outer=int(s["max_outer"]))
    if s["force_guess"] != "last":
        key["force_guess"] = s["force_guess"]
    if s["force_tol"] is not None:
        key["force_tol"] = float(s["force_tol"])
    if settings.get("solver") not in (None, "cg"):  # --solver rucg; absent from older keys
        key["solver"] = settings["solver"]
    return key


def stored_solver_key(extra, meta_path):
    """(solver key of a checkpoint, where it came from). Checkpoints written since the key has the
    solver path store it ("checkpoint"). For older ones the settings come from the "parameters" of
    the run_meta.json written with that checkpoint ("run_meta.json"), else from the argument
    defaults, i.e. the reference path ("defaults"): an old --fast checkpoint then resumes only with
    its own --fast settings, and an old reference one only without --fast."""
    if extra.get("solver") is not None:
        return extra["solver"], "checkpoint"
    try:
        params = json.loads(Path(meta_path).read_text())["parameters"]
    except (OSError, ValueError, KeyError, TypeError):
        params = None
    if isinstance(params, dict) and "fast" in params:
        return solver_key(params), "run_meta.json"
    return solver_key({}), "defaults"


# the argument defaults of the CG settings in every driver (unchanged since 7 November): the values of a
# run whose records predate their resume-key entries (5 December)
SOLVE_KEY_DEFAULTS = {"solver_tol": 1e-10, "action_tol": None, "reuse_guess": True}


def action_tolerance(solver_tol, action_tol):
    """The action (Metropolis) tolerance a fermion term uses: --action-tol, or min(--solver-tol, 1e-12)
    when it is None (the rule of every term: `pseudofermion.TwoFlavourWilson`, the staggered, DD and
    Hasenbusch terms)."""
    return min(float(solver_tol), 1e-12) if action_tol is None else float(action_tol)


def solve_key(settings):
    """Resume-key entries of the CG settings that change the chain on every solver path, from a mapping
    of the settings (vars(args) or the "parameters" of a run_meta.json; missing entries take
    SOLVE_KEY_DEFAULTS): --solver-tol (force solves), the action tolerance in use (`action_tolerance`:
    --action-tol 1e-12 and the default resume each other when --solver-tol >= 1e-12) and the guess of
    the solves (--no-reuse-guess). The tolerances move the trajectory and dH, the guess the CG
    iterates. Not included: --max-iter and --on-unconverged, which act only on a solve that fails
    (a raised cap is the way to rescue such a run). Shared with the SNF and REX drivers."""
    s = dict(SOLVE_KEY_DEFAULTS)
    s.update({k: settings[k] for k in SOLVE_KEY_DEFAULTS if settings.get(k) is not None})
    return {"solver_tol": float(s["solver_tol"]), "action_tol": action_tolerance(s["solver_tol"], s["action_tol"]),
            "reuse_guess": bool(s["reuse_guess"])}


def run_solve_key(args):
    """`solve_key` of this run (None for --fermions none). The RHMC (rooted staggered) starts every
    multishift CG from zero whatever --no-reuse-guess says, so its key has reuse_guess False: a
    rooted run resumes with or without the flag (review 02#6)."""
    if args.fermions == "none":
        return None
    key = solve_key(vars(args))
    if is_rooted(args):
        key["reuse_guess"] = False
    return key


def run_meta_parameters(meta_path):
    """The "parameters" of a run_meta.json (a dict), or None when it is missing or unreadable."""
    try:
        params = json.loads(Path(meta_path).read_text())["parameters"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return params if isinstance(params, dict) else None


def stored_solves_key(meta, meta_path):
    """(the "solves" entry of a checkpoint, where it came from): stored since 5 December
    ("checkpoint"); for an older checkpoint `solve_key` of the "parameters" of the run_meta.json written
    with it ("run_meta.json"), else of the argument defaults ("defaults"), so that an old run resumes
    with the settings it ran with and is refused, naming the setting, with others. None for
    --fermions none (no solves)."""
    extra = meta.get("extra", {})
    if "solves" in extra:
        return extra["solves"], "checkpoint"
    # [s0]->[s1]->[s1]->[s2]   a resumed chain keeps the CG of its first segment
    if meta.get("fermions") == "none":
        return None, "defaults"
    params = run_meta_parameters(meta_path)
    if params is not None and "solver_tol" in params:
        return solve_key(params), "run_meta.json"
    return solve_key({}), "defaults"


# the resume-key entries of the solver path (`physics_key`): the options whose defaults changed on 12 December
SOLVER_PATH_ENTRIES = ("kernel", "link_layout", "md_kernels", "cg_kernel", "solver")


def resume_hint(args, stored, current):
    """The end of the message of a plain Wilson resume refused on its solver path (module doc, Resume):
    the options that give this run the checkpoint's entries, --reference for a reference run, else the
    explicit --fast ... list. Empty when those entries agree or the run is not plain Wilson HMC."""
    if not plain_wilson(args) or all(stored.get(k) == current.get(k) for k in SOLVER_PATH_ENTRIES):
        return ""
    s = stored.get("solver") or {"fast": False}
    if not s.get("fast"):
        flags = "--reference"
    else:
        opts = {"fast": True, "kernel": stored.get("kernel") or "off"}
        if opts["kernel"] != "off":
            opts["link_layout"] = stored.get("link_layout") or fused_mod.DEFAULT_LINK_LAYOUT
        opts["md_kernels"] = ",".join(stored.get("md_kernels") or []) or "none"
        opts["cg_kernel"] = stored.get("cg_kernel") or "step"
        opts["precision"] = s.get("precision", "double")
        others = (("colour_product", "auto"), ("check_every", 10))
        if opts["precision"] == "mixed":
            others += (("inner_tol", 1e-6), ("max_outer", 30), ("solver", "cg"))
        for name, default in others:
            opts[name] = s.get(name, default)
        opts["force_guess"] = s.get("force_guess", "last")
        opts["force_tol"] = s.get("force_tol")
        flags = option_flags(opts)
    return (f". The checkpoint's solver options are those of `{flags}`: pass them to resume it (the defaults of "
            "plain Wilson HMC changed on 12 December 2026, module doc Defaults)")


def resume_key_differences(stored, current, prefix=""):
    """'name: checkpoint -> this run' for every entry of two resume keys that differs (entries of
    nested dicts named a.b): empty exactly when the keys are equal."""
    out = []
    for k in sorted(set(stored) | set(current), key=str):
        a, b = stored.get(k, "<absent>"), current.get(k, "<absent>")
        if a == b:
            continue
        if isinstance(a, dict) and isinstance(b, dict):
            out += resume_key_differences(a, b, f"{prefix}{k}.")
        else:
            out.append(f"{prefix}{k}: {a!r} -> {b!r}")
    return out


def resolve_fused_kernel(args, device, geometry):
    """run_meta record of the fused kernel (None with --kernel off). An explicit "cuda" / "cpu"
    that cannot be used is a SystemExit (no silent fallback in a production run)."""
    if args.kernel == "off":
        return None
    strict = args.kernel in ("cuda", "cpu")
    try:
        resolved, reason = fused_mod.resolve_kernel(args.kernel, device, geometry, strict=strict)
    except fused_mod.BackendUnavailable as exc:
        raise SystemExit(f"--kernel {args.kernel}: unavailable: {exc}")
    target = {"auto": "cuda" if device.type == "cuda" else None}.get(args.kernel, args.kernel)
    if resolved in ("cuda", "cpu"):
        status = f"{resolved} library {fused_mod.load_backend(resolved, device).path}"
    elif target in ("cuda", "cpu"):
        status = f"{target} unavailable: {reason}"
    else:
        status = "no compiled backend requested"
    return {"requested": args.kernel, "resolved": resolved, "fallback_reason": reason,
            "link_layout": args.link_layout, "compiled": resolved in ("cuda", "cpu"), "backend_status": status,
            "colour_product_of_fallback": (resolve_colour_product(args.colour_product, device)
                                           if resolved == "fast" else None)}


def resolve_md_kernels(args, fused_info, device):
    """run_meta record of --md-kernels (None without it): the compiled target is the resolved hop
    kernel's ("cuda" or "cpu"); with the hop resolved to "fast" ("auto" without a usable compiled
    kernel) the MD kernels run the torch code (reason recorded). For an explicit "cuda" / "cpu" an
    unavailable MD library is a SystemExit, as for the hop. Staggered fermions have no hop kernel:
    the target is the device's ("cuda" on a GPU, "cpu" = the host build), and an unavailable
    library is a SystemExit (the components were asked for explicitly)."""
    if not args.md_kernels:
        return None
    if getattr(args, "fermions", "wilson") == "staggered":
        target = "cuda" if device.type == "cuda" else "cpu"
        ok, why = fused_hmc_mod.md_backend_status(target, device)
        if not ok:
            raise SystemExit(f"--md-kernels with --fermions staggered: {target} MD kernel library unavailable: {why}")
        return {"requested": list(args.md_kernels), "target": target, "fallback_reason": None,
                "backend_status": f"{target} library {why}"}
    target = fused_info["resolved"] if fused_info is not None and fused_info["resolved"] in ("cuda", "cpu") else None
    reason, status = None, None
    if target is None:
        reason = (f"the hop kernel resolved to {fused_info['resolved'] if fused_info else None!r}: "
                  f"no compiled target ({fused_info['fallback_reason'] if fused_info else 'no --kernel'})")
    else:
        ok, why = fused_hmc_mod.md_backend_status(target, device)
        if ok:
            status = f"{target} library {why}"
        elif args.kernel in ("cuda", "cpu"):
            raise SystemExit(f"--md-kernels with --kernel {args.kernel}: MD kernel library unavailable: {why}")
        else:
            reason, target = why, None
    return {"requested": list(args.md_kernels), "target": target, "fallback_reason": reason,
            "backend_status": status if status is not None else f"torch code ({reason})"}


def resolved_kernels(fused_info, md_target):
    """What the kernel requests resolved to: the hop ("cuda", "cpu", "loop", "fast"; None with
    --kernel off) and the MD target (None: torch). Stored in the checkpoint and compared on
    --resume: the request alone ("auto") does not fix the arithmetic of the chain."""
    return {"hop": None if fused_info is None else fused_info["resolved"], "md": md_target}


def run_segments(meta_path, resumed, segment):
    """The per-segment records of run_meta.json ("run" -> "segments"): those of the previous
    run_meta.json when resuming (one record rebuilt from its "run" if it predates segments), then
    `segment`."""
    previous = []
    if resumed and meta_path.exists():
        run = json.loads(meta_path.read_text()).get("run", {})
        previous = run.get("segments") or [{
            "started": run.get("started"), "device": run.get("device"), "first_trajectory": None,
            "kernels": {"hop": (run.get("fused_kernel") or {}).get("resolved"),
                        "md": (run.get("md_kernels") or {}).get("target")}}]
    return previous + [segment]


def fused_kernel_log_line(info):
    """(line, is_warning) for the log when --kernel runs the --fast operator instead of a compiled
    kernel, else None. A compiled backend that was tried and is unavailable ("auto" on a CUDA
    device: nvcc missing, build or load failure) is a warning: the run is several times slower
    than with the kernel, and run_meta.json alone would not show it in the job log."""
    if info is None or info["resolved"] != "fast":
        return None
    if info["fallback_reason"] is not None:
        return (f"WARNING: --kernel {info['requested']}: the compiled kernel is unavailable "
                f"({info['fallback_reason']}); running the --fast operator instead (colour product "
                f"{info['colour_product_of_fallback']}), several times slower on a GPU"), True
    return (f"--kernel {info['requested']}: no compiled kernel requested on this device; running the --fast "
            f"operator (colour product {info['colour_product_of_fallback']})"), False


# ---- runtime ------------------------------------------------------------------------------------
def choose_device(name):
    if name == "cuda" or (name == "auto" and torch.cuda.is_available()):
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda but CUDA is not available")
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class FermionTerms:
    """Several fermion terms seen as one by the driver: `stats` sums the counters of every term
    (per-sample tensors added, `last_residual` the elementwise largest); `terms` lists them."""

    SUMMED = ("solves", "cg_iterations", "cg_loop_iterations", "double_applications", "outer_iterations",
              "refresh_calls", "action_calls", "force_calls", "unconverged_solves")

    def __init__(self, terms):
        self.terms = list(terms)

    @property
    def stats(self):
        out = {k: sum(t.stats.get(k, 0) for t in self.terms) for k in self.SUMMED}
        for key in ("cg_iterations_per_sample", "last_residual"):
            vals = [t.stats.get(key) for t in self.terms if t.stats.get(key) is not None]
            if not vals:
                out[key] = None
            elif key == "last_residual":
                out[key] = torch.stack([v.reshape(-1) for v in vals]).max(dim=0).values
            else:
                out[key] = sum(vals[1:], vals[0].clone())
        return out


def build_dd_hamiltonian(args, geometry, device=None):
    """DD-HMC Hamiltonian (Schur > block > gauge) and its two fermion terms as one `FermionTerms`."""
    blocks = BlockDecomposition(geometry, args.dd_blocks, device=device)
    common = dict(solver_tol=args.solver_tol, action_tol=args.action_tol, max_iter=args.max_iter,
                  on_unconverged=args.on_unconverged)
    kw = dict(n_block_substeps=args.n_block_substeps, n_gauge_substeps=args.n_gauge_substeps,
              time_sign=args.time_sign, block_kwargs=dict(common, reuse_guess=args.reuse_guess), schur_kwargs=common)
    if args.fast:
        fast_kwargs = dict(precision=args.precision, check_every=args.check_every, colour_product=args.colour_product,
                           inner_tol=args.inner_tol, max_outer=args.max_outer)
        ham = FastDDHMCHamiltonian(args.beta, args.kappa, blocks, fast_kwargs=fast_kwargs, kernel=args.kernel,
                                   link_layout=args.link_layout or fused_mod.DEFAULT_LINK_LAYOUT,
                                   strict=args.kernel in ("cuda", "cpu"), **kw)
    else:
        ham = DDHMCHamiltonian(args.beta, args.kappa, blocks, **kw)
    return ham, FermionTerms([ham.schur, ham.block])


def build_hamiltonian(args, geometry, device=None, md_target=None):
    """Hamiltonian and its fermion term (None for --fermions none; `FermionTerms` for Hasenbusch
    and DD-HMC). `device` is where the DD-HMC block masks are built (default CPU); `md_target` the
    compiled target of --md-kernels ("cuda", "cpu" or None: torch code)."""
    if args.dd_blocks is not None:
        return build_dd_hamiltonian(args, geometry, device)
    kw = dict(time_sign=args.time_sign, solver_tol=args.solver_tol, action_tol=args.action_tol,
              max_iter=args.max_iter, reuse_guess=args.reuse_guess)
    fast_kw = dict(precision=args.precision, check_every=args.check_every, colour_product=args.colour_product,
                   inner_tol=args.inner_tol, max_outer=args.max_outer)
    if args.fermions == "wilson" and args.csw:  # reference path only (validate_clover)
        from neoqcd.fermions.clover import CloverHamiltonian
        ham = CloverHamiltonian(args.beta, args.kappa, args.csw, geometry, n_gauge_substeps=args.n_gauge_substeps,
                                on_unconverged=args.on_unconverged, **kw)
        return ham, ham.fermion
    if args.fermions == "wilson" and args.kappa_heavy is not None:
        sub = {"n_ratio_substeps": args.n_ratio_substeps, "n_gauge_substeps": args.n_gauge_substeps}
        if args.hasenbusch_layout == "nested":
            sub["n_heavy_substeps"] = args.n_heavy_substeps
        if args.fast and args.kernel != "off":  # fused hop, and the MD kernels of --md-kernels (if any)
            ham = FusedMDHasenbuschHamiltonian(
                args.beta, args.kappa, args.kappa_heavy, geometry, layout=args.hasenbusch_layout,
                md_kernels=args.md_kernels, md_target=md_target,
                md_strict=md_target is not None and args.kernel in ("cuda", "cpu"), kernel=args.kernel,
                link_layout=args.link_layout, strict=args.kernel in ("cuda", "cpu"),
                on_unconverged=args.on_unconverged, **sub, **fast_kw, **kw)
        elif args.fast:
            ham = FastHasenbuschHamiltonian(args.beta, args.kappa, args.kappa_heavy, geometry,
                                            layout=args.hasenbusch_layout, on_unconverged=args.on_unconverged,
                                            **sub, **fast_kw, **kw)
        else:
            ham = HasenbuschHamiltonian(args.beta, args.kappa, args.kappa_heavy, geometry, layout=args.hasenbusch_layout,
                                        on_unconverged=args.on_unconverged, **sub, **kw)
        return ham, FermionTerms([ham.ratio, ham.heavy])
    if args.fermions == "staggered" and is_rooted(args):  # no --fast, no --md-kernels (validate_rhmc)
        return build_rooted_staggered(args, geometry)
    if args.fermions == "staggered":
        if args.fast:
            ham = FastStaggeredHamiltonian(args.beta, args.mass, geometry, n_gauge_substeps=args.n_gauge_substeps,
                                           on_unconverged=args.on_unconverged, **fast_kw, **kw)
        else:
            ham = StaggeredHamiltonian(args.beta, args.mass, geometry, n_gauge_substeps=args.n_gauge_substeps,
                                       on_unconverged=args.on_unconverged, **kw)
        # --md-kernels gauge_force: the gauge term of any staggered Hamiltonian (fermion outside, gauge
        # inside) through the kernel; the "update" component is the integrator's (main)
        if "gauge_force" in args.md_kernels:
            fused_hmc_mod.fuse_gauge_force(ham, md_target, strict=True)
        return ham, ham.fermion
    if args.fermions == "wilson" and args.fast and args.kernel != "off" and args.md_kernels:
        ham = fused_hmc_mod.FusedMDHamiltonian(
            args.beta, args.kappa, geometry, n_gauge_substeps=args.n_gauge_substeps, md_kernels=args.md_kernels,
            md_target=md_target, md_strict=md_target is not None and args.kernel in ("cuda", "cpu"),
            kernel=args.kernel, link_layout=args.link_layout, strict=args.kernel in ("cuda", "cpu"),
            precision=args.precision, check_every=args.check_every, colour_product=args.colour_product,
            inner_tol=args.inner_tol, max_outer=args.max_outer, on_unconverged=args.on_unconverged,
            **({"cg_kernel": args.cg_kernel} if getattr(args, "cg_kernel", None) else {}),
            **force_solve_kwargs(args), **kw)
        return ham, ham.fermion
    if args.fermions == "wilson" and args.fast and args.kernel != "off":
        ham = fused_mod.FusedTwoFlavourHamiltonian(
            args.beta, args.kappa, geometry, n_gauge_substeps=args.n_gauge_substeps, kernel=args.kernel,
            link_layout=args.link_layout, strict=args.kernel in ("cuda", "cpu"), precision=args.precision,
            check_every=args.check_every, colour_product=args.colour_product, inner_tol=args.inner_tol,
            max_outer=args.max_outer, on_unconverged=args.on_unconverged, **force_solve_kwargs(args), **kw)
        return ham, ham.fermion
    if args.fermions == "wilson" and args.fast:
        ham = FastTwoFlavourHamiltonian(args.beta, args.kappa, geometry, n_gauge_substeps=args.n_gauge_substeps,
                                        precision=args.precision, check_every=args.check_every,
                                        colour_product=args.colour_product, inner_tol=args.inner_tol,
                                        max_outer=args.max_outer, on_unconverged=args.on_unconverged,
                                        **force_solve_kwargs(args), **kw)
        return ham, ham.fermion
    if args.fermions == "wilson":
        ham = TwoFlavourHamiltonian(args.beta, args.kappa, geometry, n_gauge_substeps=args.n_gauge_substeps,
                                    on_unconverged=args.on_unconverged, **kw)
        return ham, ham.fermion
    return Hamiltonian([([WilsonGaugeAction(args.beta, geometry)], 1)]), None


def exact_dimension(args, geometry):
    """Size of the dense even-odd matrix behind the exact log det."""
    n = geometry.volume // 2 * geometry.N
    return n * geometry.spin if args.fermions == "wilson" else n


def exact_logdet(args, geometry, U):
    """(B,) exact log det of the fermion weight (module doc of OBS_FIELDS)."""
    if args.fermions == "wilson" and args.csw:
        from neoqcd.fermions.clover import log_det_clover_two_flavour
        return log_det_clover_two_flavour(U, args.kappa, args.csw, geometry, args.time_sign, method="assembled")
    if args.fermions == "wilson":
        from neoqcd.fermions.exact import log_det_two_flavour
        return log_det_two_flavour(U, args.kappa, geometry, args.time_sign, method="assembled")
    from neoqcd.fermions.staggered_exact import log_det_staggered
    return log_det_staggered(U, args.mass, geometry, args.time_sign, method="assembled")


class SolveTimer:
    """Wraps the fermion term's `_solve` (and `_solve_light` of the reference Hasenbusch ratio term;
    instance attributes, the classes are untouched) to time it and to track the largest true
    residual (`max_residual`, None until a solve has run). `term` may be a `FermionTerms`."""

    def __init__(self, term, device):
        self.seconds = 0.0
        self.max_residual = None
        self.device = device
        for t in getattr(term, "terms", [term]):
            for name in ("_solve", "_solve_light"):
                if hasattr(t, name):
                    setattr(t, name, self._wrap(t, getattr(t, name)))

    def _wrap(self, term, original):
        device = self.device

        def timed(*a, **k):
            _sync(device)
            t0 = time.perf_counter()
            try:
                x = original(*a, **k)
            finally:
                _sync(device)
                self.seconds += time.perf_counter() - t0
                last = term.stats.get("last_residual")
                if last is not None:
                    self.max_residual = worse_residual(self.max_residual, float(last.max().item()))
            return x

        return timed


def worse_residual(a, b):
    """The larger of two residuals, a non-finite one sticky whatever the order (Python's max drops a
    NaN that comes second: max(1e-10, nan) = 1e-10); NaN wins over inf. None is "no solve yet"."""
    if a is None:
        return b
    if math.isnan(a) or math.isnan(b):
        return math.nan
    return max(a, b)


def initial_links(args, geometry, device, generator):
    """Cold (identity) or hot (Haar, from the run generator) links; --start-config is `load_start_links`."""
    if args.start == "checkpoint":
        raise ValueError("--start-config: the links come from load_start_links")
    shape = geometry.link_shape(args.batch)[:-1]
    if args.start == "hot":
        return SUN_haar(shape, device=device, dtype=torch.cdouble, generator=generator)
    return SUN_identity(shape, dtype=torch.cdouble, device=device)


# ---- analysis -----------------------------------------------------------------------------------
def gamma_summary(values, S=2.0):
    """Mean of an (n, B) array with the Gamma method (B replicas of one ensemble, neoqcd.obs.Obs).

    Falls back to the naive standard error (status "naive") with fewer than 5 rows per replica
    or if the Obs dependencies are missing.
    """
    values = np.asarray(values, dtype=np.float64)
    n = values.shape[0]
    if n == 0:
        return {"value": None, "error": None, "tau_int": None, "n": 0, "status": "empty"}
    flat = values.reshape(-1)
    naive = float(flat.std(ddof=1) / math.sqrt(flat.size)) if flat.size > 1 else None
    out = {"value": float(flat.mean()), "error": naive, "error_of_error": None, "tau_int": None,
           "tau_int_error": None, "window": None, "n": int(n), "replicas": int(values.shape[1]), "status": "naive"}
    if n < 5:
        return out
    try:
        from neoqcd.obs import Obs
    except ImportError as exc:  # autograd / numdifftools missing
        out["status"] = f"naive ({exc.__class__.__name__})"
        return out
    if np.all(flat == flat[0]):  # constant data (e.g. accepted = 1 everywhere): no fluctuation
        out.update(error=0.0, status="constant")
        return out
    try:
        obs = Obs([values[:, b].copy() for b in range(values.shape[1])],
                  [f"hmc|r{b}" for b in range(values.shape[1])])
        obs.gamma_method(S=float(S))
        ens = next(iter(obs.e_tauint))
        out.update(value=float(obs.value), error=float(obs.dvalue), error_of_error=float(obs.ddvalue),
                   tau_int=float(obs.e_tauint[ens]), tau_int_error=float(obs.e_dtauint[ens]),
                   window=float(obs.e_windowsize[ens]), status="gamma")
    except Exception as exc:  # a statistics bug must never kill a run or a checkpoint
        out.update(robust_summary(values))
        out["status"] = f"gamma_failed: {exc.__class__.__name__}: {exc}"
    return out


def robust_summary(values):
    """Fallback estimate of an (n, B) array: error from the spread of the B replica means (B >= 2),
    else the naive error, plus binned errors (bins along the trajectory axis, all replicas)."""
    values = np.asarray(values, dtype=np.float64)
    n, B = values.shape
    flat = values.reshape(-1)
    res = {"value": float(flat.mean()), "error": None, "error_method": "naive", "binned_errors": {}}
    if B >= 2:
        means = values.mean(axis=0)
        res.update(error=float(means.std(ddof=1) / math.sqrt(B)), error_method="replica_means")
    elif flat.size > 1:
        res["error"] = float(flat.std(ddof=1) / math.sqrt(flat.size))
    for bs in (1, 2, 4, 8, 16):
        nb = n // bs
        if nb < 2 or nb * B < 2:
            break
        bins = values[:nb * bs].reshape(nb, bs, B).mean(axis=1).reshape(-1)
        res["binned_errors"][str(bs)] = float(bins.std(ddof=1) / math.sqrt(bins.size))
    return res


def summarize(csv_path, batch, S=2.0):
    """Summary of the therm = 0 rows of observables.csv (all derived from the file, resume-safe)."""
    cols = read_observables(csv_path)
    keep = cols["therm"] == 0
    cols = {k: v[keep] for k, v in cols.items()}
    order = np.lexsort((cols["replica"], cols["traj"]))
    cols = {k: v[order] for k, v in cols.items()}
    n_rows = cols["traj"].size
    if n_rows % batch:
        raise ValueError(f"{n_rows} measured rows are not a multiple of the batch {batch}")
    n_traj = n_rows // batch

    def per_replica(name):
        return cols[name].reshape(n_traj, batch)

    per_traj = {k: per_replica(k)[:, 0] for k in ("wall_s", "solve_s", "solves", "cg_iter")}
    total_solves = float(per_traj["solves"].sum())
    summary = {
        "n_traj_measured": int(n_traj),
        "plaquette": gamma_summary(per_replica("plaquette"), S),
        "acceptance": gamma_summary(per_replica("accepted"), S),
        "exp_minus_dH": gamma_summary(per_replica("exp_mdH"), S),
        "dH": {"mean": float(cols["dH"].mean()) if n_rows else None,
               "rms": float(np.sqrt((cols["dH"] ** 2).mean())) if n_rows else None},
        "seconds_per_traj": float(per_traj["wall_s"].mean()) if n_traj else None,
        "seconds_per_traj_excluding_first": float(per_traj["wall_s"][1:].mean()) if n_traj > 1 else None,
        "solve_seconds_per_traj": float(per_traj["solve_s"].mean()) if n_traj else None,
        "solves_per_traj": float(per_traj["solves"].mean()) if n_traj else None,
        "seconds_per_solve": float(per_traj["solve_s"].sum() / total_solves) if total_solves else None,
        "cg_iter_per_solve": float(per_traj["cg_iter"].sum() / total_solves) if total_solves else None,
        "cg_iter_per_traj": float(per_traj["cg_iter"].mean()) if n_traj else None,
        "seconds_per_cg_iter": (float(per_traj["solve_s"].sum() / per_traj["cg_iter"].sum())
                                if n_traj and per_traj["cg_iter"].sum() > 0 else None),
    }
    logdet = per_replica("logdet")
    measured = ~np.isnan(logdet[:, 0]) if n_traj else np.zeros(0, dtype=bool)
    if measured.any():
        summary["logdet"] = gamma_summary(logdet[measured], S)
    shift_names = sorted((k for k in cols if k.startswith("shift_")), key=lambda k: int(k.split("_")[1]))
    if shift_names:  # DD-HMC: the translations applied before the measured trajectories
        shifts = np.stack([cols[k] for k in shift_names], axis=1) if n_rows else np.zeros((0, len(shift_names)))
        summary["dd_shifts"] = {
            "rows": int(n_rows),
            "translated_fraction": float(np.any(shifts != 0, axis=1).mean()) if n_rows else None,
            "mean_abs_per_direction": [float(x) for x in np.abs(shifts).mean(axis=0)] if n_rows else None,
        }
    return summary, cols


# ---- main ---------------------------------------------------------------------------------------
def _log(args, *msg):
    if not args.quiet:
        print(*msg, flush=True)


def main(argv=None):
    t_process = time.perf_counter()  # --max-minutes counts from here
    args = parse_args(argv)
    device = choose_device(args.device)
    geometry = Geometry(args.D, args.T, args.L, args.N)
    defaults_line = defaults_log_line(args, device)
    if defaults_line is not None:
        if defaults_line[1]:  # a GPU run without its kernels: in the job log whatever --quiet says
            print(defaults_line[0], file=sys.stderr, flush=True)
        else:
            _log(args, defaults_line[0])
    if args.exact_logdet and exact_dimension(args, geometry) > args.exact_max_dim:
        raise SystemExit(f"--exact-logdet: dense matrix of size {exact_dimension(args, geometry)} "
                         f"> --exact-max-dim {args.exact_max_dim}")
    out = Path(args.out) if args.out else ROOT / "output" / "hmc_fermions" / default_name(args)
    out.mkdir(parents=True, exist_ok=True)
    csv_path, meta_path, state_prefix = out / "observables.csv", out / "run_meta.json", out / STATE_NAME

    generator = torch.Generator(device=device)
    generator.manual_seed(int(args.seed))
    torch.manual_seed(int(args.seed))  # no global draws are made; kept for hygiene

    started = datetime.now().isoformat(timespec="seconds")
    resumed_dd_state = None
    resumed_kernels = None
    if args.resume:
        if not state_prefix.with_suffix(".json").exists():
            raise SystemExit(f"--resume: no checkpoint in {out}")
        U, meta, rng_state = load_state(state_prefix, device=device)
        stored = {k: meta[k] for k in ("geometry", "batch", "beta", "fermions", "kappa", "mass", "time_sign")}
        stored["csw"] = float(meta.get("extra", {}).get("csw", 0.0))  # older checkpoints: plain Wilson
        stored.update({k: meta.get("extra", {}).get(k) for k in ("kappa_heavy", "hasenbusch_layout", "link_layout",
                                                                  "dd", "start", "rhmc")})  # older: plain, cold/hot, unrooted
        start_origin = meta.get("extra", {}).get("start_origin")
        stored["kernel"] = meta.get("extra", {}).get("kernel", "off")  # older checkpoints: --kernel off
        stored["md_kernels"] = list(meta.get("extra", {}).get("md_kernels", []))  # older checkpoints: none
        stored["cg_kernel"] = meta.get("extra", {}).get("cg_kernel")  # older checkpoints and default: None (step)
        stored["solver"], solver_source = stored_solver_key(meta.get("extra", {}), meta_path)
        stored["solves"], solves_source = stored_solves_key(meta, meta_path)
        if is_rooted(args) and isinstance(stored["solves"], dict):
            stored["solves"] = dict(stored["solves"], reuse_guess=False)  # RHMC: as `run_solve_key`
        current = physics_key(args)
        differences = resume_key_differences(stored, current)
        stored_seed = meta.get("extra", {}).get("seed")
        if stored_seed is not None and int(stored_seed) != int(args.seed):
            # the chain continues from the checkpoint's generator: a new --seed would have no effect, yet it
            # would be recorded as the run's seed (review 05#6)
            differences.append(f"seed: {stored_seed} -> {args.seed}")
        if differences:
            raise SystemExit("--resume: the checkpoint parameters differ from this run's: " + "; ".join(differences)
                             + resume_hint(args, stored, current))
        if solver_source != "checkpoint":
            _log(args, f"resume: the checkpoint predates the solver key; solver settings {stored['solver']} "
                       f"taken from {solver_source}")
        if solves_source != "checkpoint":
            _log(args, f"resume: the checkpoint predates the solves key; CG settings {stored['solves']} "
                       f"taken from {solves_source}")
        if meta["rng"]["device"].split(":")[0] != device.type:
            raise SystemExit(f"--resume: checkpoint RNG is for {meta['rng']['device']}, run on {device}")
        restore_generator(generator, rng_state)
        resumed_dd_state = meta.get("extra", {}).get("dd_state")
        resumed_kernels = meta.get("extra", {}).get("resolved_kernels")  # None: older checkpoint or --kernel off
        if args.dd_blocks is not None and resumed_dd_state is None:
            raise SystemExit("--resume: the DD-HMC checkpoint has no translation state (extra.dd_state)")
        traj_done = int(meta["trajectory"])
        fields = obs_fields(args)
        if args.dd_blocks is not None and csv_header(csv_path) == list(OBS_FIELDS):
            fields = OBS_FIELDS  # a DD run started before the shift columns: its CSV keeps its header
            _log(args, "resume: observables.csv predates the shift_* columns; continuing without them")
        writer = ObservableWriter(csv_path, fields)
        writer.truncate(traj_done)
        _log(args, f"resumed {out} at trajectory {traj_done}")
    else:
        previous = [p for p in (csv_path, state_prefix.with_suffix(".json"), state_prefix.with_suffix(".pt"), meta_path)
                    if p.exists()]
        if args.start == "checkpoint" and start_prefix(args.start_config) == state_prefix.resolve():
            raise SystemExit(f"--start-config {args.start_config} is the checkpoint of --out {out}: a new run "
                             "there would overwrite its own source; give another --out")
        if previous and not args.overwrite:
            raise SystemExit(f"{out} holds a previous run ({[p.name for p in previous]}): use --resume or --overwrite")
        start_origin = None
        if args.start == "checkpoint":  # read before anything is overwritten
            U, start_origin = load_start_links(args, geometry, device)
            src = start_origin["source"]
            if (src["beta"], src["kappa"], src["fermions"], src["time_sign"]) != (
                    float(args.beta), args.kappa, args.fermions, float(args.time_sign)):
                _log(args, f"note: --start-config a run at {src}, this run beta={args.beta} kappa={args.kappa} "
                           f"fermions={args.fermions} time_sign={args.time_sign}")
        for p in previous:  # --overwrite: the files of the previous run in this directory are replaced
            p.unlink()
        if args.start != "checkpoint":
            U = initial_links(args, geometry, device, generator)
        traj_done = 0
        fields = obs_fields(args)
        writer = ObservableWriter(csv_path, fields)

    fused_info = resolve_fused_kernel(args, device, geometry)
    kernel_line = fused_kernel_log_line(fused_info)
    if kernel_line is not None:
        line, warning = kernel_line
        if warning:  # in the job log whatever --quiet says
            print(line, file=sys.stderr, flush=True)
        else:
            _log(args, line)
    md_info = resolve_md_kernels(args, fused_info, device)
    md_target = None if md_info is None else md_info["target"]
    if md_info is not None and md_target is None:
        line = (f"--md-kernels {','.join(args.md_kernels)}: no compiled target ({md_info['fallback_reason']}); "
                "running the torch code")
        if device.type == "cuda":  # several times slower: in the job log whatever --quiet says
            print("WARNING: " + line, file=sys.stderr, flush=True)
        else:
            _log(args, line)
    kernels = resolved_kernels(fused_info, md_target)
    if resumed_kernels is not None and resumed_kernels != kernels:
        line = (f"--resume: the checkpoint's kernels resolved to {resumed_kernels}, this run's to {kernels} "
                "(other arithmetic from here on)")
        if not args.allow_kernel_change:
            raise SystemExit(line + ": pass --allow-kernel-change to continue anyway")
        print("WARNING: " + line, file=sys.stderr, flush=True)
    ham, fermion = build_hamiltonian(args, geometry, device, md_target=md_target)
    integrator = args.integrator_levels
    if args.dd_blocks is None and md_target is not None and "update" in args.md_kernels:
        strict = args.kernel in ("cuda", "cpu") or args.fermions == "staggered"  # staggered: no "auto"
        hmc = fused_hmc_mod.FusedHMC(geometry, ham, tau=args.tau, n_steps=args.n_steps, integrator=integrator,
                                     target=md_target, strict=strict)
        update = hmc.trajectory
    elif args.dd_blocks is None:
        hmc = HMC(geometry, ham, tau=args.tau, n_steps=args.n_steps, integrator=integrator)
        update = hmc.trajectory
    else:
        hmc = DDHMC(geometry, ham, tau=args.tau, n_steps=args.n_steps, integrator=integrator,
                    translation=dd_translation(args))
        update = hmc.cycle  # translation of the gauge field, then a trajectory on the active links
        if args.resume:
            restore_dd_state(hmc, resumed_dd_state, device)
        if args.dd_translation == "none":
            print("WARNING: --dd-translation none: only the active links of the fixed block grid are updated; "
                  "the chain is not ergodic", file=sys.stderr, flush=True)
    timer = SolveTimer(fermion, device) if fermion is not None else None

    total = args.therm + args.n_traj
    params = {k: v for k, v in vars(args).items()}
    source = source_info()  # commit and uncommitted state of the checkout (review B10)
    run_info = {
        "script": "main/main_hmc.py", "argv": list(sys.argv[1:] if argv is None else argv),
        "started": started, "device": str(device), **source,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "torch": torch.__version__, "python": platform.python_version(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"), "torch_threads": torch.get_num_threads(),
        "n_flavours": run_flavours(args), "lattice": list(geometry.lattice),
        "volume": geometry.volume, "dtype": "complex128", "obs_fields": list(fields),
        "fermion_operator": ("reference" if not args.fast else
                             "half_lattice_fast" if fused_info is None else "half_lattice_fused"),
        "fused_kernel": fused_info,
        "md_kernels": md_info,
        "defaults": args.defaults,
        "segments": run_segments(meta_path, args.resume, {"started": started, "device": str(device),
                                                          "first_trajectory": traj_done, "kernels": kernels,
                                                          "commit": source["commit"], "dirty": source["dirty"]}),
        "precision": args.precision,
        "colour_product": resolve_colour_product(args.colour_product, device) if args.fast else None,
        "hasenbusch": (None if args.kappa_heavy is None else
                       {"kappa_heavy": args.kappa_heavy, "layout": args.hasenbusch_layout,
                        "levels": [[[type(t).__name__ for t in terms], n] for terms, n in ham.levels]}),
        "on_unconverged": args.on_unconverged,
        "clover": clover_info(args, ham),
        "force_solves": force_solve_info(fermion),
        "start": start_origin,
        "dd": None if args.dd_blocks is None else dd_run_info(args, ham, hmc),
        "cg_iter_definition": (
            "complex64 inner loop applications + complex128 outer applications per trajectory (real cost)"
            if args.fast and args.precision == "mixed" else
            "sum over solves of the largest per-replica CG iteration count"),
    }
    if is_rooted(args):  # unrooted runs keep the run_meta.json they always had
        run_info["rhmc"] = fermion.approximation_info()

    def checkpoint(final=False):
        extra = {"seed": args.seed, "final": bool(final), "kappa_heavy": args.kappa_heavy,
                 "hasenbusch_layout": args.hasenbusch_layout, "kernel": args.kernel,
                 "link_layout": args.link_layout, "solver": solver_key(vars(args)),
                 "solves": run_solve_key(args)}
        if args.md_kernels:  # runs without --md-kernels keep the checkpoint they always had
            extra["md_kernels"] = list(args.md_kernels)
        if getattr(args, "cg_kernel", None):  # runs without --cg-kernel keep the checkpoint they always had
            extra["cg_kernel"] = args.cg_kernel
        if args.csw:  # c_sw = 0 runs keep the checkpoint they always had
            extra["csw"] = float(args.csw)
        if args.kernel != "off" or args.md_kernels:  # what "auto" (or the device) resolved to: compared on --resume
            extra["resolved_kernels"] = kernels
        if args.start == "checkpoint":  # cold / hot runs keep the checkpoint they always had
            extra.update(start=start_key(args), start_origin=start_origin)
        if is_rooted(args):  # unrooted runs keep the checkpoint they always had
            extra["rhmc"] = rhmc_key(args)
        if args.dd_blocks is not None:  # plain runs keep the checkpoint they always had
            extra.update(dd=dd_key(args), dd_state=dd_state(hmc))
            run_info["dd"]["cost_this_process"] = dd_cost(ham)
        save_state(state_prefix, U, geometry=geometry, beta=args.beta, fermions=args.fermions,
                   trajectory=traj_done, time_sign=args.time_sign, kappa=args.kappa, mass=args.mass,
                   generator=generator, extra=extra)
        try:
            summary, _ = summarize(csv_path, args.batch, args.gamma_S)
        except Exception as exc:  # checkpoint files are already written; never die on statistics
            print(f"WARNING: summary failed ({exc.__class__.__name__}: {exc})", file=sys.stderr, flush=True)
            summary = {"status": f"summary_failed: {exc.__class__.__name__}: {exc}"}
        if final:
            write_npz(out / "observables.npz", read_observables(csv_path))  # all rows, therm included
        atomic_json_save({"parameters": params, "run": run_info, "trajectories_done": traj_done,
                          "finished": bool(final and traj_done >= total), "summary": summary}, meta_path)
        return summary

    _log(args, f"HMC {args.fermions} N_f={run_flavours(args)} lattice {geometry.lattice} SU({args.N}) "
               f"beta={args.beta} kappa={args.kappa} mass={args.mass}" + (f" csw={args.csw}" if args.csw else "")
               + f" B={args.batch} device={device} -> {out}")
    if is_rooted(args):
        r = run_info["rhmc"]
        _log(args, f"RHMC det(M_ee)^{r['exponent']} with n_pf={r['n_pf']}, interval [{r['spectral_bounds'][0]:.6g}, "
                   f"{r['spectral_bounds'][1]:.6g}]: " + ", ".join(
                       f"{k} x^{r[k]['power']} {r[k]['method']} degree {r[k]['degree']} error {r[k]['error']:.2e}"
                       for k in ("action", "heatbath", "force"))
                   + f"; bound on |log weight ratio| {r['log_weight_error_bound']:.2e}")
    if args.dd_blocks is not None:
        dd = run_info["dd"]
        _log(args, f"DD-HMC blocks {dd['blocks']} ({dd['n_blocks']} per direction), translation {dd['translation']}, "
                   f"active-link fraction {dd['active_fraction']:.4f}, steps Schur {args.n_steps} x block "
                   f"{args.n_block_substeps} x gauge {args.n_gauge_substeps}")
    longest = None  # wall time of the longest trajectory of this process (--max-minutes)
    while traj_done < total:
        if (args.max_minutes is not None and longest is not None
                and time.perf_counter() - t_process + longest > 60.0 * args.max_minutes):
            run_info["time_limit"] = {"max_minutes": args.max_minutes, "stopped_at_trajectory": traj_done,
                                      "longest_trajectory_s": longest}
            _log(args, f"--max-minutes {args.max_minutes:g}: stopping at trajectory {traj_done} of {total} "
                       f"(longest trajectory {longest:.2f} s)")
            break
        if fermion is not None:
            s0 = dict(fermion.stats)
            per_sample0 = s0["cg_iterations_per_sample"]
            timer.seconds = 0.0
            timer.max_residual = None
        _sync(device)
        t0 = time.perf_counter()
        U, accepted, dH, stats = update(U, generator)
        _sync(device)
        wall = time.perf_counter() - t0
        longest = wall if longest is None else max(longest, wall)

        if fermion is not None:
            solves = fermion.stats["solves"] - s0["solves"]
            if args.fast and args.precision == "mixed":  # real cost (module doc, cost columns)
                cg_iter = (fermion.stats["cg_loop_iterations"] - s0["cg_loop_iterations"]
                           + fermion.stats["double_applications"] - s0["double_applications"])
            else:
                cg_iter = fermion.stats["cg_iterations"] - s0["cg_iterations"]
            per_sample = fermion.stats["cg_iterations_per_sample"]
            if per_sample is None:
                cg_rep = torch.zeros(args.batch, dtype=torch.long)
            elif per_sample0 is None or per_sample0.shape != per_sample.shape:
                cg_rep = per_sample.cpu()
            else:
                cg_rep = (per_sample - per_sample0).cpu()
            solve_s = timer.seconds
            max_res = timer.max_residual
        else:
            max_res = None
            solves, cg_iter, solve_s = 0, 0, 0.0
            cg_rep = torch.zeros(args.batch, dtype=torch.long)

        measure = traj_done % args.meas_every == 0
        logdet = None
        if args.exact_logdet and measure:
            logdet = exact_logdet(args, geometry, U).cpu().tolist()
        plaq = stats["plaquette"].cpu().tolist()
        dHl = dH.cpu().tolist()
        acc = accepted.cpu().tolist()
        emdH = stats["exp_minus_dH"].cpu().tolist()
        rows = [{
            "traj": traj_done, "replica": b, "therm": int(traj_done < args.therm),
            "plaquette": plaq[b], "dH": dHl[b], "accepted": int(acc[b]), "exp_mdH": emdH[b],
            "logdet": None if logdet is None else logdet[b],
            "solves": solves, "cg_iter": cg_iter, "cg_iter_replica": int(cg_rep[b]),
            "wall_s": wall, "solve_s": solve_s, "s_per_solve": (solve_s / solves) if solves else None,
            "max_residual": max_res,
        } for b in range(args.batch)]
        if "shift_0" in fields:  # DD-HMC: the translation of this cycle, per replica
            shifts = stats["shifts"].cpu().tolist()
            for b, row in enumerate(rows):
                row.update({f"shift_{mu}": int(shifts[b][mu]) for mu in range(args.D)})
        writer.write_rows(rows)
        traj_done += 1

        if measure:
            _log(args, f"traj {traj_done - 1:6d} plaq {np.mean(plaq):.6f} dH {np.mean(dHl):+.3e} "
                       f"acc {np.mean(acc):.2f} solves {solves} cg/solve {cg_iter / max(solves, 1):.1f} "
                       f"{wall:.3f} s" + ("" if logdet is None else f" logdet {np.mean(logdet):.4f}"))
        if args.checkpoint_every and traj_done % args.checkpoint_every == 0 and traj_done < total:
            checkpoint()

    summary = checkpoint(final=True)
    if "plaquette" in summary:
        p = summary["plaquette"]
        _log(args, f"done: {summary['n_traj_measured']} trajectories, plaquette {p['value']} +- {p['error']} "
                   f"(tau_int {p['tau_int']}), acceptance {summary['acceptance']['value']}, "
                   f"<exp(-dH)> {summary['exp_minus_dH']['value']}, {summary['seconds_per_traj']} s/traj, "
                   f"{summary['seconds_per_solve']} s/solve, {summary['cg_iter_per_solve']} CG it/solve")
    else:
        _log(args, f"done: {traj_done} trajectories, summary {summary.get('status')}")
    return {"out": str(out), "summary": summary}


if __name__ == "__main__":
    main()
