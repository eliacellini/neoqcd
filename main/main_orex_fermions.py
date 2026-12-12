"""O-REX (out-of-equilibrium replica exchange) on the gauge-only defect with N_f = 2 Wilson fermions,
single process: `neoqcd.fermions.orex.FermionOREX` (orex_neorex_fermions_plan.md step 4; doc/fermions.md
section 5j, where the exactness argument of both options is written out; the module doc of orex.py).

One step = one fermionic HMC trajectory of every replica at its rung (as main_rex_fermions.py: the
same physics, HMC and kernel options), then swap round(s) between neighbouring rungs (DEO with
--swap-parity alternating) in which each pair first runs block-only protocols of K = --orex-steps
steps (rung k up, rung k + 1 down; K - 1 updates of the active links of one block Lambda around the
defect, --block-size and --margin) and is accepted on the sum of its two works:
    --option 1 (default): W = W_gauge + S_Schur(U_end, phi) - eta^dag eta, phi = R(U_0) eta per protocol;
    --option 2: W = W_gauge, every block-only update followed by a Schur accept/reject (fresh phi).
--orex-steps takes a comma list, used in turn (one value per pair of steps with alternating parity),
so one run measures several K on the same ensemble; K = 1 is the plain REX swap (bitwise the swap of
main_rex_fermions.py; equal to it to rounding with --wgauge-defect-plaquettes, which sums the W_gauge
jumps over another set of plaquettes). The --therm steps use K = 1 (plain REX swaps, flagged therm = 1).
Wilson only. No resume: a run directory holding a previous run is refused unless --overwrite, which
deletes that run's outputs (region_plaquette.npz and final_config.* included); --max-run-minutes
stops the run early and writes the outputs of the steps done. Every output is written atomically (a
kill during a write leaves the previous version).

NEO-REX (--flow CHECKPOINT, option 1 only; `neoqcd.fermions.neorex`, doc/fermions.md 5j "NEO-REX with
fermions"): after every jump of a K > 1 protocol the pure-gauge defect patch layer of main_pt_obc.py
maps the links (its inverse for the replica going down), and the work gains the layer's gauge action
change, - log J and a block pseudofermion term drawn at the layer's input (--flow-tol, own stream
--flow-seed). CHECKPOINT is a NEO-REX flow checkpoint or a CNF field (converted in memory by
main/convert_cnf_to_smearing_flow.py, with its checks). The layer is built by main_pt_obc.py from the
run's lattice, beta, defect and ladder ends plus --flow-flags (its network options, e.g.
"--hyper-smearing-mode class"; later flags win; --fused-kernels and --cuda-graphs there run the patch map
through the pure-gauge kernels and graphs, `DefectPatchFlow`). Opt-in cost options, equal to rounding:
--flow-gauge-plaquettes (the layer's gauge action change from the plaquettes of its links only),
--flow-cg-kernel (the CG step kernel in its pseudofermion solves); equal to the solver tolerance:
--flow-warm-start (the output solve of the layer's pseudofermion term started from its input solution, the
draw itself; neorex.FermionNEOREX.flow_pf). The constructor refuses a layer that moves links
outside the active links of the block, or a defect whose patch would wrap. The --therm steps stay plain
REX; K = 1 too unless --flow-k1. Extra outputs: attempts.npz flow_gauge, lnJ, flow_pf; steps.csv
flow_* columns; run_meta.json "flow" and "flow_inverse" (the fixed point of the inverse). Without --flow
the driver is O-REX, unchanged, and the --flow-* options are refused unless at their defaults. Residual class (doc 5j "NEO-REX with fermions: residual class"):
--flow-flags "--nf-layer-type residual --residual-mode class --residual-n-pt 1 --residual-eta-mode hyper"
(patch buffer 3: 3 <= t <= T - 3, 3 <= s <= L - L_d - 3); --flow-inverse-tol / --flow-inverse-max-iter
set its fixed-point inverse (default 1e-12, 100), which stops the run if it does not converge.

Defaults (since 12 December 2026; doc/fermions.md 5j "Defaults"). Without options the driver runs the
validated fast attempt of doc 5j: the HMC as main_hmc.py's plain Wilson defaults (--fast --kernel cuda
--md-kernels all --precision mixed --force-guess zero --force-tol 1e-5; this driver has no --cg-kernel
or --solver), the protocols with --orex-kernel cuda --orex-precision mixed --orex-block-lattice sub
--orex-md-kernels all --schur-lambda-sub --orex-compact-md --orex-gauge-box --wgauge-defect-plaquettes
--block-action-guess --block-force-tol 1e-6 --schur-difference --schur-tol 1e-5 (the "All together"
options, LOREX of job/debug_orex_fermions.sh, with the difference form of "Schur solves"). With --flow
(NEO-REX, where the difference form is untested) the Schur defaults are those of LOREX instead:
--schur-guess --schur-tol 1e-6, no --schur-difference. An option given wins; each has its way back
(--no-fast, --kernel off, --md-kernels none, --precision double, --force-guess last, --orex-kernel off,
--orex-precision double, --orex-block-lattice full, --orex-md-kernels none, --no-schur-lambda-sub,
--no-orex-compact-md, --no-orex-gauge-box, --no-wgauge-defect-plaquettes, --no-block-action-guess,
--block-force-tol equal to --block-tol, --no-schur-difference, --schur-tol 1e-10, --no-schur-guess), and
--reference restores the defaults of before 12 December for every option not given. The options that
need another one follow it: --no-fast keeps the reference HMC, --orex-block-lattice full drops the
sub-lattice options. The compiled kernels (--kernel, --md-kernels, --orex-kernel, --orex-md-kernels) are
a default only on a CUDA device where they load (main_hmc.kernel_probe); elsewhere off / none, with one
line in the log (a WARNING on a GPU). run_meta.json holds the resolved values ("parameters") and what
was filled in ("run"."defaults").

Start: --start-config (a main_hmc.py / REX checkpoint at bc = 1, the run's beta and kappa), with
--start-repeat to reuse its configurations cyclically; default cold.

Outputs (--out, default output/orex_fermions/<auto name>):
    steps.csv          one row per step (STEP_FIELDS): K, swaps, HMC acceptance, solves and CG
                       iterations of the trajectories (hmc_*), of the Schur term (schur_*: with --reference
                       refresh = two solves of D_bl and action = one full solve, all of full-lattice
                       size; with --schur-lambda-sub the D_Lambda solve of a refresh runs on the
                       sub-lattice; with --schur-difference a refresh is one D_Lambda solve and an
                       action a full solve of a moved configuration only, none for an unmoved one) and
                       of the block pseudofermion (block_*: on Lambda only), protocol replicas and updates,
                       seconds (wall, protocol, block updates, Schur solves); the *_solves and *_cg_iter
                       columns count batched solves, *_replica_solves multiply them by the batch;
    attempts.npz       one entry per protocol replica of every swap round: step, therm, n_step, parity,
                       pair k, chain, up (rung k -> k + 1), c_start, c_target, work, gauge, schur,
                       schur_S0 (eta^dag eta), block_accepted, schur_accepted (option 2), n_updates,
                       block_dH_rms, accepted (the pair's decision);
    replica_history.npz  as main_rex_fermions.py (labels, plaquette, defect_action, ...; therm_* apart);
    run_meta.json      arguments, block geometry, and the summary of the measured steps: per K and
                       pair the swap acceptance (error from the spread of the chain means, and
                       binomial), the work statistics (pair work, per-replica gauge and Schur parts),
                       the option-2 Schur acceptance of real moves, the block HMC acceptance, and the
                       cost per swap attempt (seconds, Schur solves, block solves); the plaquette per
                       rung (Gamma method, chains as replicas); HMC acceptance and cost per step.
"""

from __future__ import annotations

import argparse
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

from main_hmc import (_sync, choose_device, fused_kernel_log_line, gamma_summary, kernel_probe, option_flags,  # noqa: E402
                      resolve_fused_kernel, resolve_md_kernels)
from main_rex_fermions import add_kernel_args, add_rex_args, kernel_kwargs, resolve_ladder, save_history, validate_kernels  # noqa: E402
from main_snf_fermions import (_log, action_kwargs, add_physics_args, build_defect_mask, clean_json,  # noqa: E402
                               fermion_kwargs, run_info, start_links, validate_common)
from measure_orex_schur_fermions import c_dependent_links  # noqa: E402

from neoqcd.fermions.defect_block import DefectBlockDecomposition, defect_block_origin, defect_link_mask  # noqa: E402
from neoqcd.fermions.fused_hmc import parse_md_kernels  # noqa: E402
from neoqcd.fermions._gauge import plaquette_fields  # noqa: E402
from neoqcd.fermions.io import ObservableWriter, atomic_json_save, save_state, write_npz  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402
from neoqcd.fermions.orex import STREAM_PROTOCOL, STREAM_SCHUR, FermionOREX  # noqa: E402
from neoqcd.fermions.rex import STREAM_GLOBAL, STREAM_RUN, STREAM_SWAP, derived_seed  # noqa: E402

STEP_FIELDS = ("step", "therm", "n_step", "swap_accepted", "swap_proposed", "hmc_acceptance", "hmc_solves",
               "hmc_cg_iter", "schur_solves", "schur_cg_iter", "block_solves", "block_cg_iter", "protocol_replicas",
               "updates", "wall_s", "protocol_s", "block_s", "schur_s", "schur_replica_solves", "block_replica_solves")
ATTEMPT_KEYS = ("step", "therm", "n_step", "parity", "pair", "chain", "up", "c_start", "c_target", "work", "gauge",
                "schur", "schur_S0", "block_accepted", "schur_accepted", "n_updates", "block_dH_rms", "accepted")
# with --flow only (NEO-REX): the parts of the work from the layers, and their solves and seconds per step
FLOW_ATTEMPT_KEYS = ("flow_gauge", "lnJ", "flow_pf")
FLOW_STEP_FIELDS = ("flow_solves", "flow_cg_iter", "flow_s", "flow_replica_solves")
KERNEL_CHOICES = ("off", "auto", "cuda", "cpu", "loop")


def int_list(text):
    return [int(x) for x in str(text).split(",") if x.strip()]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="O-REX on the gauge-only defect with N_f = 2 Wilson fermions.")
    add_physics_args(p)
    p.add_argument("--reference", action="store_true",
                   help="The defaults of before 12 December for every option of the HMC and the protocols not given "
                        "(module doc, Defaults).")
    p.add_argument("--no-fast", dest="fast", action="store_false", help="The HMC on the reference operator and CG.")
    add_rex_args(p)
    p.add_argument("--n-rep", type=int, default=None, help="Uniform ladder of n values in [--bc-min, --bc-max].")
    p.add_argument("--n-chains", type=int, default=1)
    p.add_argument("--steps", type=int, default=100, help="Measured steps after --therm.")
    p.add_argument("--swap-parity", choices=("alternating", "even_odd"), default="alternating")
    p.add_argument("--periodic-translation", action="store_true")
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--start-repeat", action="store_true",
                   help="With --start-config: reuse its configurations cyclically (entry b takes configuration b mod n).")
    p.add_argument("--log-every", type=int, default=0, help="Progress line every k steps (0: about 20 lines).")
    p.add_argument("--save-every", type=int, default=20, help="Write the outputs every k steps (0: at the end only).")
    p.add_argument("--region-plaquettes", action="store_true",
                   help="Per step and slot, the mean plaquette over the plaquettes based at sites of the block core "
                        "(depth >= margin), of the rest of the block, and outside it -> region_plaquette.npz.")
    p.add_argument("--save-config", action="store_true",
                   help="Write the final links (slot order) and labels to final_config.pt / .json (io.save_state).")
    p.add_argument("--max-run-minutes", type=float, default=0.0,
                   help="Stop before the step that would end after this many minutes (the larger of 1.5 x the mean "
                        "step time and 1.2 x the longest step); 0 = off.")
    add_kernel_args(p)
    g = p.add_argument_group("O-REX")
    g.add_argument("--orex-steps", type=int_list, default=[4],
                   help="Protocol steps K of a swap (K - 1 block-only updates); a comma list is used in turn.")
    g.add_argument("--option", type=int, choices=(1, 2), default=1,
                   help="1: Schur term once in the work; 2: Schur accept/reject after every update (module doc).")
    g.add_argument("--block-size", type=int, default=6, help="Extent of the block Lambda (all directions).")
    g.add_argument("--margin", type=int, default=3, help="Active links: link distance from the faces >= margin.")
    g.add_argument("--block-tau", type=float, default=1.0)
    g.add_argument("--block-md-steps", type=int, default=3, help="Omelyan steps of a block-only update.")
    g.add_argument("--block-gauge-substeps", type=int, default=4)
    g.add_argument("--updates-per-step", type=int, default=1)
    g.add_argument("--block-tol", type=float, default=1e-10, help="CG tolerance of the block pseudofermion.")
    g.add_argument("--schur-tol", type=float, default=None,
                   help="D-system tolerance of the Schur solves (default 1e-5 with --schur-difference, else 1e-6; "
                        "1e-10 with --reference).")
    g.add_argument("--orex-precision", choices=("double", "mixed"), default=None,
                   help="Block and Schur solves: double (the default with --reference), or complex64 inner CG with "
                        "complex128 residuals (default).")
    g.add_argument("--orex-kernel", choices=KERNEL_CHOICES, default=None,
                   help="Hop of the block and Schur terms: off (the fast torch operator) or a fused kernel (default "
                        "cuda on a GPU where it loads, else off).")
    g.add_argument("--orex-block-lattice", choices=("full", "sub"), default=None,
                   help="Where the block-only updates run: full (whole-lattice operators with masks; the default with "
                        "--reference) or sub (default: the region around the block gathered into a lattice of the "
                        "block's size, the same operators and kernels there, the active links scattered back; the "
                        "same random draws, equal to the full path to rounding and solver tolerance; doc/fermions.md "
                        "5j).")
    g.add_argument("--block-force-tol", type=float, default=None,
                   help="CG tolerance of the block force solves (default 1e-6; --block-tol with --reference; the block "
                        "Metropolis keeps --block-tol).")
    g.add_argument("--block-action-guess", action="store_true",
                   help="Start the action solve of each block Metropolis step from the last force solution of the "
                        "trajectory (default; the force solves start from zero either way).")
    g.add_argument("--no-block-action-guess", dest="block_action_guess", action="store_false",
                   help="The action solve of each block Metropolis step from zero (the default with --reference).")
    g.add_argument("--orex-md-kernels", type=str, default=None,
                   help="MD kernels of the block updates with --orex-block-lattice sub: none, all or a comma list of "
                        "gauge_force, update, fermion_force, cg (the CG step kernel; the last two need --orex-kernel). "
                        "Default all with --orex-kernel cuda on a GPU where they load, else none.")
    g.add_argument("--schur-guess", action="store_true",
                   help="Start the full solve of each Schur action from the solutions of the refresh that drew phi "
                        "(exact to --schur-tol; fast_ddhmc module doc). Default without --schur-difference.")
    g.add_argument("--no-schur-guess", dest="schur_guess", action="store_false")
    g.add_argument("--schur-lambda-sub", action="store_true",
                   help="The D_Lambda solve of each Schur refresh on the sub-lattice (needs --orex-block-lattice sub; "
                        "default there).")
    g.add_argument("--no-schur-lambda-sub", dest="schur_lambda_sub", action="store_false")
    g.add_argument("--schur-difference", action="store_true",
                   help="The Schur actions in the difference form: |eta + P D(U')^-1 (D(U') - D(U)) y|^2, the same "
                        "number to --schur-tol without the D_rest solve of each refresh; unmoved configurations "
                        "get eta^dag eta without a solve (orex.py module doc; --schur-guess then has no effect). "
                        "Default without --flow.")
    g.add_argument("--no-schur-difference", dest="schur_difference", action="store_false")
    g.add_argument("--orex-compact-md", action="store_true",
                   help="The block MD on the active links only (link updates, kicks, momenta, kinetic energy and "
                        "unitarisation on a compact array; the forces on the sub-lattice links, their active links "
                        "taken). The same draws and per-link arithmetic: equal to --orex-block-lattice sub to rounding "
                        "(needs it; default there; block_lattice.py module doc).")
    g.add_argument("--no-orex-compact-md", dest="orex_compact_md", action="store_false")
    g.add_argument("--orex-gauge-box", action="store_true",
                   help="With --orex-compact-md: the gauge force of the block MD on the smallest box of the sub-lattice "
                        "holding the plaquettes of the active links (the same force on the active links; default "
                        "there).")
    g.add_argument("--no-orex-gauge-box", dest="orex_gauge_box", action="store_false")
    g.add_argument("--orex-block-draws", choices=("full", "block"), default="full",
                   help="Random draws of the block updates: full (default: eta and the momenta drawn with the "
                        "full-lattice shapes and gathered, the random stream of --orex-block-lattice full) or block "
                        "(drawn on Lambda and the active links only: ANOTHER random stream, the same law; the run then "
                        "agrees with the full path in distribution only; needs --orex-block-lattice sub).")
    g.add_argument("--wgauge-defect-plaquettes", action="store_true",
                   help="The W_gauge jumps of the protocols from the plaquettes whose weight depends on c only (a "
                        "precomputed index set) instead of a sum over the lattice; equal to rounding (default).")
    g.add_argument("--no-wgauge-defect-plaquettes", dest="wgauge_defect_plaquettes", action="store_false")
    f = p.add_argument_group("NEO-REX (module doc)")
    f.add_argument("--flow", type=str, default=None,
                   help="Checkpoint of the defect patch layer: a NEO-REX flow checkpoint or a CNF field (default: none, "
                        "O-REX).")
    f.add_argument("--flow-flags", type=str, default="--nf-layer-type smearing",
                   help="main_pt_obc.py flags of the layer's network, added after those taken from the run (lattice, "
                        "beta, defect, ladder ends); one string, split as a shell would.")
    f.add_argument("--flow-tol", type=float, default=1e-12,
                   help="CG tolerance of the block pseudofermion solves of the layers' work.")
    f.add_argument("--flow-seed", type=int, default=None,
                   help="Seed of the layers' pseudofermion stream (default: derived from --seed, tag 5).")
    f.add_argument("--flow-k1", action="store_true",
                   help="Run one layer at K = 1 too (default: K = 1 is the plain REX swap).")
    f.add_argument("--flow-inverse-tol", type=float, default=None,
                   help="Fixed-point tolerance of the layer's inverse (replicas going down): the largest entry of "
                        "|X(U) U - U'| of a masked update (default: the layer's, 1e-12). A residual-class inverse that "
                        "does not reach it within --flow-inverse-max-iter iterations stops the run.")
    f.add_argument("--flow-inverse-max-iter", type=int, default=None,
                   help="Iterations of that fixed point at most (default: the layer's, 100).")
    f.add_argument("--flow-gauge-plaquettes", action="store_true",
                   help="The layers' gauge action change from the plaquettes of the links the layer can move (an "
                        "index set) instead of the whole lattice; equal to rounding.")
    f.add_argument("--flow-cg-kernel", action="store_true",
                   help="The layers' pseudofermion solves with the CG step kernel of the block term (needs "
                        "--orex-md-kernels with cg); equal to rounding.")
    f.add_argument("--flow-warm-start", action="store_true",
                   help="Start the layers' pseudofermion solve at the output links from its input-links solution "
                        "(the Gaussian draw, no extra solve): the same converged action to --flow-tol, fewer CG "
                        "iterations (neorex.FermionNEOREX.flow_pf).")
    # None = not given (`apply_defaults`): the options whose default changed on 12 December
    p.set_defaults(**{name: None for name in REFERENCE_DEFAULTS})
    args = p.parse_args(argv)
    apply_defaults(args)
    validate_common(args)
    validate_kernels(args)
    if args.fermions != "wilson":
        raise SystemExit("main_orex_fermions.py is for --fermions wilson")
    if args.resume:
        raise SystemExit("main_orex_fermions.py has no --resume (pilot driver): start a new run")
    if args.start_repeat and args.start_config is None:
        raise SystemExit("--start-repeat needs --start-config")
    if (args.ladder is None) == (args.n_rep is None):
        raise SystemExit("give exactly one of --ladder (--ladder-file) and --n-rep")
    if args.ladder is None and args.n_rep < 2:
        raise SystemExit("--n-rep must be >= 2")
    args.ladder_values = resolve_ladder(args, args.n_rep)
    if args.n_chains < 1 or args.steps < 0 or args.save_every < 0 or args.log_every < 0 or args.max_run_minutes < 0:
        raise SystemExit("--n-chains >= 1; --steps, --save-every, --log-every, --max-run-minutes >= 0")
    if not args.orex_steps or any(k < 0 for k in args.orex_steps):
        raise SystemExit("--orex-steps: integers >= 0")
    if args.margin < 1 or args.block_size < 2 * args.margin:
        raise SystemExit("--margin >= 1 and --block-size >= 2 x --margin")
    if args.updates_per_step < 1 or args.block_md_steps < 1 or args.block_gauge_substeps < 1:
        raise SystemExit("--updates-per-step, --block-md-steps, --block-gauge-substeps >= 1")
    try:
        args.orex_md_kernels = parse_md_kernels(args.orex_md_kernels)
    except ValueError as exc:
        raise SystemExit(f"--orex-md-kernels: {exc}")
    if (args.orex_md_kernels or args.schur_lambda_sub) and args.orex_block_lattice != "sub":
        raise SystemExit("--orex-md-kernels and --schur-lambda-sub need --orex-block-lattice sub")
    if (args.orex_compact_md or args.orex_block_draws != "full") and args.orex_block_lattice != "sub":
        raise SystemExit("--orex-compact-md and --orex-block-draws block need --orex-block-lattice sub")
    if args.orex_gauge_box and not args.orex_compact_md:
        raise SystemExit("--orex-gauge-box needs --orex-compact-md")
    if {"fermion_force", "cg"} & set(args.orex_md_kernels) and args.orex_kernel == "off":
        raise SystemExit("--orex-md-kernels fermion_force / cg need --orex-kernel")
    if args.block_force_tol is not None and not args.block_force_tol > 0:
        raise SystemExit("--block-force-tol must be > 0")
    if args.flow is not None:
        if args.option != 1:
            raise SystemExit("--flow (NEO-REX) needs --option 1")
        if args.D != 4 or args.N != 3 or args.defect_shape != "cube":
            raise SystemExit("--flow: the defect patch layers are 4D SU(3) with a cube defect")
        if not args.flow_tol > 0:
            raise SystemExit("--flow-tol must be > 0")
        if args.flow_inverse_tol is not None and not args.flow_inverse_tol > 0:
            raise SystemExit("--flow-inverse-tol must be > 0")
        if args.flow_inverse_max_iter is not None and args.flow_inverse_max_iter < 1:
            raise SystemExit("--flow-inverse-max-iter must be >= 1")
    elif args.flow_inverse_tol is not None or args.flow_inverse_max_iter is not None:
        raise SystemExit("--flow-inverse-tol and --flow-inverse-max-iter need --flow")
    if args.flow_cg_kernel and (args.flow is None or "cg" not in set(args.orex_md_kernels)):
        raise SystemExit("--flow-cg-kernel needs --flow and --orex-md-kernels with cg")
    if args.flow_gauge_plaquettes and args.flow is None:
        raise SystemExit("--flow-gauge-plaquettes needs --flow")
    validate_flow_defaults(args)
    if args.schur_difference and args.schur_guess:
        # the difference form never solves from the refresh's solution: --schur-guess would have no effect,
        # and run_meta.json would record it as in use (the run is bitwise the same without it)
        args.schur_guess = False
        print("--schur-guess has no effect with --schur-difference: dropped (recorded as false)", file=sys.stderr,
              flush=True)
    if args.flow_warm_start and args.flow is None:
        raise SystemExit("--flow-warm-start needs --flow")
    return args


# ---- defaults (module doc, Defaults) ------------------------------------------------------------
# The options whose default depends on the run (None on the command line: not given): the HMC's, then the
# protocols'. The reference set is the defaults of before 12 December 2026.
REFERENCE_DEFAULTS = {"fast": False, "kernel": "off", "md_kernels": "none", "precision": "double", "force_guess": "last",
                      "force_tol": None, "orex_kernel": "off", "orex_precision": "double", "orex_block_lattice": "full",
                      "orex_md_kernels": "none", "schur_lambda_sub": False, "orex_compact_md": False,
                      "orex_gauge_box": False, "wgauge_defect_plaquettes": False, "block_action_guess": False,
                      "block_force_tol": None, "schur_difference": False, "schur_tol": 1e-10, "schur_guess": False}
FAST_HMC_FORCE_TOL = 1e-5        # doc/fermions_solver_profile.md 9.7 (as main_hmc.FAST_DEFAULTS)
FAST_BLOCK_FORCE_TOL = 1e-6      # doc 5j, knee of the block force tolerance
FAST_SCHUR_TOL = {True: 1e-5, False: 1e-6}  # with / without --schur-difference (doc 5j, Schur solves)


def apply_defaults(args):
    """Fill in the options of REFERENCE_DEFAULTS that were not given (None) and record what was filled in
    args.defaults (run_meta.json "parameters"."defaults"). Without --reference: the validated fast set
    of the module doc, where the options given allow it (--no-fast: the reference HMC; --force-guess
    last: --force-tol = --solver-tol; --orex-block-lattice full: none of the sub-lattice options;
    --schur-guess or --flow: no --schur-difference) and the compiled kernels only where `kernel_probe`
    finds them on the run's device. With --reference: the reference set."""
    filled, notes = {}, []

    def fill(name, value):
        if getattr(args, name) is None:
            setattr(args, name, value)
            filled[name] = value

    if args.reference:
        for name, value in REFERENCE_DEFAULTS.items():
            fill(name, value)
        args.defaults = {"set": "reference", "why": "--reference", "filled": filled, "notes": notes}
        return
    #     ,_,
    #    (O,O)   watching which options were given
    #    (   )
    #    -"-"-
    probe = {"hop": False, "md": False, "cg": False, "reason": None}
    if None in (args.kernel, args.md_kernels, args.orex_kernel, args.orex_md_kernels):
        probe = kernel_probe(choose_device(args.device), args.D, args.T, args.L, args.N)
    # the HMC: main_hmc.py's plain Wilson defaults, without --cg-kernel and --solver (not in this driver)
    fill("fast", args.fermions == "wilson")
    if not args.fast:
        for name in ("kernel", "md_kernels", "precision", "force_guess", "force_tol"):
            fill(name, REFERENCE_DEFAULTS[name])
    else:
        fill("precision", "mixed")
        fill("force_guess", "zero")
        fill("force_tol", FAST_HMC_FORCE_TOL if args.force_guess == "zero" else None)
        fill("kernel", "cuda" if probe["hop"] else "off")
        fill("md_kernels", "all" if args.kernel == "cuda" and probe["hop"] and probe["md"] else "none")
    # the protocols: doc 5j "All together", block action guess, compact MD, gauge box, defect plaquettes,
    # and the difference form of the Schur actions (not with --flow: untested with NEO-REX)
    fill("orex_kernel", "cuda" if probe["hop"] else "off")
    fill("orex_precision", "mixed")
    fill("orex_block_lattice", "sub")
    sub = args.orex_block_lattice == "sub"
    fill("orex_md_kernels", "all" if sub and args.orex_kernel == "cuda" and probe["hop"] and probe["md"] else "none")
    fill("schur_lambda_sub", sub)
    fill("orex_compact_md", sub)
    fill("orex_gauge_box", bool(args.orex_compact_md))
    fill("wgauge_defect_plaquettes", True)
    fill("block_action_guess", True)
    fill("block_force_tol", FAST_BLOCK_FORCE_TOL)
    fill("schur_difference", args.flow is None and not args.schur_guess)
    fill("schur_tol", FAST_SCHUR_TOL[bool(args.schur_difference)])
    fill("schur_guess", not args.schur_difference)
    compiled = {"kernel": "cuda", "md_kernels": "all", "orex_kernel": "cuda", "orex_md_kernels": "all"}
    if probe["reason"] is not None and any(filled[k] != v for k, v in compiled.items() if k in filled):
        notes.append(probe["reason"])
    args.defaults = {"set": "fast", "why": None, "filled": filled, "notes": notes}


def defaults_log_line(args, device):
    """(line, is_warning) saying what the defaults resolved to (None with --reference or when every option
    was given); a warning (stderr whatever --quiet says) when a run on a GPU goes without its kernels."""
    d = getattr(args, "defaults", None)
    if not d or d["set"] != "fast" or not d["filled"]:
        return None
    line = f"defaults (since 12 December): {option_flags(d['filled'])}"
    if d["notes"]:
        line += f" ({'; '.join(d['notes'])})"
    warning = bool(d["notes"]) and device.type == "cuda"
    return ("WARNING: " if warning else "") + line + "; --reference for the defaults of before", warning


# --flow-* options and their defaults: without --flow (O-REX) a value other than these has no effect
FLOW_DEFAULTS ={"flow_flags": "--nf-layer-type smearing", "flow_tol": 1e-12, "flow_seed": None, "flow_k1": False}


def validate_flow_defaults(args):
    """Without --flow the --flow-* options (FLOW_DEFAULTS) are refused unless at their defaults; with --flow
    and no K > 1 (and no --flow-k1) the run is plain REX under the NEO-REX name: a warning."""
    if args.flow is None:
        given = [k for k, v in FLOW_DEFAULTS.items() if getattr(args, k, v) != v]
        if given:
            raise SystemExit(f"{', '.join('--' + k.replace('_', '-') for k in given)} need --flow (without it the run "
                             f"is O-REX and they have no effect)")
    elif max(args.orex_steps) <= 1 and not args.flow_k1:
        print(f"WARNING: --flow with --orex-steps {args.orex_steps} and no --flow-k1: no layer runs (plain REX swaps)",
              file=sys.stderr, flush=True)


def default_name(args):
    ks = "-".join(str(k) for k in args.orex_steps)
    algo = "orex" if args.flow is None else "neorex"
    return (f"{algo}_o{args.option}_K{ks}_b{args.block_size}m{args.margin}_r{len(args.ladder_values)}_c{args.n_chains}"
            f"_d{args.defect_size}_b{args.beta:g}_k{args.kappa:g}_D{args.D}_{args.T}x{args.L}_s{args.seed}")


# ---- statistics ---------------------------------------------------------------------------------
def record_arrays(rec, therm):
    """One `FermionOREX.orex_round` record as numpy arrays of one entry per protocol replica
    (ATTEMPT_KEYS; parity 0 = even, 1 = odd)."""
    n = len(rec["work"])
    scalars = {"step": rec["step"], "therm": int(therm), "n_step": rec["n_step"],
               "parity": 0 if rec["parity"] == "even" else 1, "n_updates": rec["n_updates"]}
    out = {}
    for k in ATTEMPT_KEYS + (FLOW_ATTEMPT_KEYS if "lnJ" in rec else ()):
        out[k] = np.full(n, scalars[k]) if k in scalars else np.asarray(rec[k]).reshape(-1)
    return out


def _concat(parts):
    if not parts:
        return {k: np.zeros(0) for k in ATTEMPT_KEYS}
    return {k: np.concatenate([np.asarray(p[k]).reshape(-1) for p in parts]) for k in parts[0]}


def _chain_error(values, chains):
    """Mean of `values` and its error from the spread of the per-chain means (independent ladders)."""
    ids = np.unique(chains)
    means = np.array([values[chains == c].mean() for c in ids if np.any(chains == c)])
    if means.size < 2:
        return float(values.mean()), float("nan")
    return float(values.mean()), float(means.std(ddof=1) / math.sqrt(means.size))


def pair_statistics(a, n_rungs, n_chains):
    """Per K and pair: acceptance and work statistics of the measured attempts (module doc). The
    acceptance also with the Gamma method (`main_hmc.gamma_summary`: the attempts of a pair as a
    series per chain, chains as replicas)."""
    out = {}
    for K in sorted(set(int(k) for k in a["n_step"])):
        per_k = {}
        for k in range(n_rungs - 1):
            m = (a["n_step"] == K) & (a["pair"] == k)
            if not np.any(m):
                continue
            up, down = m & a["up"].astype(bool), m & ~a["up"].astype(bool)
            # the two replicas of an attempt are stored in the same order (step, round, chain)
            W_pair = a["work"][up] + a["work"][down]
            acc = a["accepted"][up].astype(np.float64)
            chains = a["chain"][up]
            n = int(acc.size)
            acc_mean, acc_err = _chain_error(acc, chains)
            p_exp = np.minimum(1.0, np.exp(-W_pair))
            pe_mean, pe_err = _chain_error(p_exp, chains)
            entry = {"attempts": n, "acceptance": acc_mean, "acceptance_error_chains": acc_err,
                     "acceptance_error_binomial": float(math.sqrt(max(acc_mean * (1 - acc_mean), 0.0) / max(n, 1))),
                     "acceptance_gamma": gamma_summary(acc.reshape(-1, n_chains)) if n % n_chains == 0 else None,
                     "min1_exp_minus_W": pe_mean, "min1_exp_minus_W_error_chains": pe_err,
                     "W_pair_mean": float(W_pair.mean()), "W_pair_var": float(W_pair.var(ddof=1)) if n > 1 else None,
                     "W_mean_up": float(a["work"][up].mean()), "W_mean_down": float(a["work"][down].mean())}
            # per replica, within one direction (the up and down works have opposite means), then
            # averaged over the two directions
            flow_parts = tuple(k for k in FLOW_ATTEMPT_KEYS if k in a)
            for part in ("work", "gauge", "schur") + flow_parts:
                xu, xd = a[part][up], a[part][down]
                entry[f"replica_{part}_var"] = (float(0.5 * (xu.var(ddof=1) + xd.var(ddof=1)))
                                                if min(xu.size, xd.size) > 1 else None)
            entry["replica_schur_mean"] = float(a["schur"][m].mean())
            if flow_parts:  # NEO-REX: the means of the layer parts going up, and <e^-W_pair> (1 if exact)
                for part in flow_parts:
                    entry[f"replica_{part}_mean_up"] = float(a[part][up].mean())
                    entry[f"replica_{part}_mean_down"] = float(a[part][down].mean())
                ew_mean, ew_err = _chain_error(np.exp(-W_pair), chains)
                entry["exp_minus_W_pair"], entry["exp_minus_W_pair_error_chains"] = ew_mean, ew_err
            nu = a["n_updates"][m].sum()
            if nu > 0:
                entry["block_hmc_acceptance"] = float(a["block_accepted"][m].sum() / nu)
                if np.all(a["schur_accepted"][m] >= 0):
                    moved = a["block_accepted"][m].sum()
                    entry["option2_acceptance"] = float(a["schur_accepted"][m].sum() / moved) if moved else None
            per_k[str(k)] = entry
        out[str(K)] = per_k
    return out


def cost_statistics(rows):
    """Per K over the measured steps: seconds per step and per swap attempt, solves per attempt."""
    out = {}
    meas = [r for r in rows if not r["therm"]]
    for K in sorted(set(r["n_step"] for r in meas)):
        rs = [r for r in meas if r["n_step"] == K]
        attempts = sum(r["swap_proposed"] for r in rs)
        tot = {f: float(sum(r[f] for r in rs)) for f in rs[0] if f not in ("step", "therm", "n_step")}
        per = max(attempts, 1)
        out[str(K)] = {"steps": len(rs), "attempts": int(attempts),
                       "seconds_per_step": tot["wall_s"] / len(rs),
                       "protocol_seconds_per_attempt": tot["protocol_s"] / per,
                       "block_seconds_per_attempt": tot["block_s"] / per,
                       "schur_seconds_per_attempt": tot["schur_s"] / per,
                       "schur_solves_per_attempt": tot["schur_solves"] / per,
                       "schur_cg_iter_per_attempt": tot["schur_cg_iter"] / per,
                       "block_solves_per_attempt": tot["block_solves"] / per,
                       "block_cg_iter_per_attempt": tot["block_cg_iter"] / per,
                       "schur_replica_solves_per_attempt": tot["schur_replica_solves"] / per,
                       "block_replica_solves_per_attempt": tot["block_replica_solves"] / per,
                       "hmc_seconds_per_step": (tot["wall_s"] - tot["protocol_s"]) / len(rs),
                       "hmc_solves_per_step": tot["hmc_solves"] / len(rs)}
        if "flow_s" in tot:  # NEO-REX: the layers (maps and their pseudofermion solves)
            out[str(K)].update(flow_seconds_per_attempt=tot["flow_s"] / per,
                               flow_solves_per_attempt=tot["flow_solves"] / per,
                               flow_cg_iter_per_attempt=tot["flow_cg_iter"] / per,
                               flow_replica_solves_per_attempt=tot["flow_replica_solves"] / per)
    return out


def summarize(orex, rows, attempts, therm):
    a = _concat([p for p in attempts if not p["therm"][0]])
    summary = {"steps_total": orex.n_steps_done, "therm": int(therm),
               "steps_measured": int(max(orex.n_steps_done - therm, 0)), "n_chains": orex.n_chains}
    if summary["steps_measured"] <= 0 or a["work"].size == 0:
        return summary
    summary["pairs"] = pair_statistics(a, orex.n_rungs, orex.n_chains)
    summary["cost"] = cost_statistics(rows)
    labels, plaq, _, _ = orex.history_arrays(therm)
    per_rung = []
    for r in range(orex.n_rungs):
        series = np.asarray(orex.rung_series(plaq, labels, r))  # (steps, chains)
        g = gamma_summary(series)
        m = series.mean(axis=0)
        g["chain_means_error"] = float(m.std(ddof=1) / math.sqrt(m.size)) if m.size > 1 else None
        per_rung.append(g)
    summary["plaquette_per_rung"] = per_rung
    try:
        summary["history"] = orex.summarize(therm)
    except Exception as exc:  # noqa: BLE001 - round trips need enough steps; keep the rest
        summary["history"] = f"failed: {exc.__class__.__name__}: {exc}"
    meas = [r for r in rows if not r["therm"]]
    summary["hmc_acceptance"] = float(np.mean([r["hmc_acceptance"] for r in meas]))
    summary["hmc_solves_per_step"] = float(np.mean([r["hmc_solves"] for r in meas]))
    summary["seconds_per_step"] = float(np.mean([r["wall_s"] for r in meas]))
    summary["swap_acceptance_all"] = orex.swap_acceptance
    return summary


def build_orex(args, device):
    """The run's streams, start links, block and `FermionOREX`, in this order (the run is a function of
    the arguments; also used by bench_orex_fermions.py). Returns (orex, generator, info) with info:
    B, n_rungs, source, block, fused_kernel, md_kernels."""
    geometry = Geometry(args.D, args.T, args.L, args.N)
    # [:·:]  five streams of one seed: run, global, swap, protocol, Schur
    generator = torch.Generator(device=device).manual_seed(derived_seed(args.seed, 0, STREAM_RUN))
    swap_generator = torch.Generator().manual_seed(derived_seed(args.seed, 0, STREAM_SWAP))
    torch.manual_seed(derived_seed(args.seed, 0, STREAM_GLOBAL))
    n_rungs = len(args.ladder_values)
    B = n_rungs * args.n_chains
    defect_mask = build_defect_mask(args, geometry).to(device)
    fused_info = resolve_fused_kernel(args, device, geometry)
    md_info = resolve_md_kernels(args, fused_info, device)
    md_target = md_info["target"] if md_info is not None else None
    U, source = start_links(args, geometry, device, B, args.beta, args.kappa, 1.0, repeat=args.start_repeat)

    origin = defect_block_origin(defect_mask.cpu(), args.block_size)
    blocks = DefectBlockDecomposition(geometry, args.block_size, origin=origin, margin=args.margin, device=device)
    dlinks = defect_link_mask(defect_mask).to(device)
    clinks = c_dependent_links(defect_mask, geometry.D).to(device)
    block_info = {"block_size": blocks.block_size, "origin": origin, "margin": args.margin, "n_active": blocks.n_active,
                  "schur_dimension": blocks.schur_dimension(), "defect_links": int(dlinks.sum()),
                  "defect_links_active": int((dlinks & blocks.active_links).sum()),
                  "c_dependent_links": int(clinks.sum()),
                  "c_dependent_links_active": int((clinks & blocks.active_links).sum())}

    akw = action_kwargs(args)
    cls, flow_kwargs = FermionOREX, {}
    if args.flow is not None:  # NEO-REX (module doc); imported here, the O-REX path stays as it was
        from neoqcd.fermions.neorex import STREAM_FLOW, DefectPatchFlow, FermionNEOREX
        cls = FermionNEOREX
        # the network's initialisation (then overwritten by the checkpoint) must not move the global
        # streams: the same seeds then give O-REX and NEO-REX the same trajectories until they differ
        dev = torch.device(device)
        with torch.random.fork_rng(devices=[dev.index or 0] if dev.type == "cuda" else []):
            flow = DefectPatchFlow(flow_runner_flags(args), device=device, checkpoint=args.flow,
                                   inverse_tol=args.flow_inverse_tol, inverse_max_iter=args.flow_inverse_max_iter)
        flow_seed = derived_seed(args.seed, 0, STREAM_FLOW) if args.flow_seed is None else args.flow_seed
        flow_kwargs = dict(flow=flow, flow_tol=args.flow_tol, flow_at_k1=args.flow_k1, flow_seed=flow_seed,
                           flow_gauge_plaquettes=args.flow_gauge_plaquettes, flow_cg_kernel=args.flow_cg_kernel,
                           flow_warm_start=args.flow_warm_start)
    orex = cls(geometry, args.beta, akw.pop("kappa"), defect_mask, args.ladder_values, blocks, **flow_kwargs,
               protocol_steps=args.orex_steps, option=args.option, block_tau=args.block_tau,
               block_md_steps=args.block_md_steps, block_gauge_substeps=args.block_gauge_substeps,
               updates_per_step=args.updates_per_step, block_tol=args.block_tol, schur_tol=args.schur_tol,
               block_max_iter=args.max_iter, orex_precision=args.orex_precision, orex_kernel=args.orex_kernel,
               block_lattice=args.orex_block_lattice, block_force_tol=args.block_force_tol,
               orex_md_kernels=args.orex_md_kernels,
               schur_guess=args.schur_guess, schur_lambda_sub=args.schur_lambda_sub,
               block_action_guess=args.block_action_guess, compact_md=args.orex_compact_md,
               gauge_box=args.orex_gauge_box, block_draws=args.orex_block_draws,
               wgauge_defect=args.wgauge_defect_plaquettes, schur_difference=args.schur_difference,
               protocol_seed=derived_seed(args.seed, 0, STREAM_PROTOCOL),
               schur_seed=derived_seed(args.seed, 0, STREAM_SCHUR),
               n_chains=args.n_chains, tau=args.tau, n_steps=args.n_steps, integrator=args.integrator_levels,
               n_gauge_substeps=args.n_gauge_substeps, swap_parity=args.swap_parity,
               periodic_translation=args.periodic_translation, U=U, swap_generator=swap_generator,
               **akw, **fermion_kwargs(args), **kernel_kwargs(args, md_target))
    block_info["block_lattice"] = args.orex_block_lattice
    if orex.sub is not None:
        block_info["sub_lattice"] = orex.sub.describe()
    if orex.gauge_box is not None:
        block_info["gauge_box"] = orex.gauge_box.describe()
    if orex.defect_plaquettes is not None:
        block_info["wgauge_plaquettes"] = orex.defect_plaquettes.n_plaquettes
    out = {"B": B, "n_rungs": n_rungs, "source": source, "block": block_info, "fused_kernel": fused_info,
           "md_kernels": md_info}
    if args.flow is not None:
        out["flow"] = orex.describe_flow()
        block_info["flow_moved_links"] = int(orex.moved_links.sum())
        block_info["flow_moved_c_dependent"] = int((orex.moved_links.to(clinks.device) & clinks).sum())
    return orex, generator, out


def flow_runner_flags(args):
    """The main_pt_obc.py flags of the layer: the run's lattice, beta, defect and ladder ends (the protocol
    interval the converter checks against a CNF field's training interval), then --flow-flags."""
    base = ["--D", args.D, "--T", args.T, "--L", args.L, "--N", args.N, "--beta", args.beta,
            "--defect-size", args.defect_size, "--time-slice", args.defect_time_slice,
            "--space-slice", args.defect_space_slice, "--parameter-min", min(args.ladder_values),
            "--parameter-max", max(args.ladder_values), "--neorex-protocol-steps", max(max(args.orex_steps), 1)]
    return [str(x) for x in base] + shlex.split(args.flow_flags)


def optional_outputs(out):
    """The outputs a run writes only with an option (--region-plaquettes, --save-config)."""
    return [out / "region_plaquette.npz", out / "final_config.pt", out / "final_config.json"]


def main(argv=None):
    t_start = time.time()
    args = parse_args(argv)
    device = choose_device(args.device)
    defaults_line = defaults_log_line(args, device)
    if defaults_line is not None:
        if defaults_line[1]:  # a GPU run without its kernels: in the job log whatever --quiet says
            print(defaults_line[0], file=sys.stderr, flush=True)
        else:
            _log(args, defaults_line[0])
    out = Path(args.out) if args.out else ROOT / "output" / "orex_fermions" / default_name(args)
    out.mkdir(parents=True, exist_ok=True)
    paths = {name: out / name for name in ("steps.csv", "attempts.npz", "replica_history.npz", "run_meta.json")}
    # the optional outputs of a previous run count and go too: left next to this run's they would look like its own
    previous = [p for p in list(paths.values()) + optional_outputs(out) if p.exists()]
    if previous and not args.overwrite:
        raise SystemExit(f"{out} holds a previous run ({[p.name for p in previous]}): use --overwrite or another --out")
    start = set() if args.start_config is None else {
        Path(args.start_config).with_suffix(ext).resolve() for ext in (".pt", ".json")}
    for p in previous:
        if p.resolve() not in start:  # never the --start-config of this run (read below)
            p.unlink()

    orex, generator, built = build_orex(args, device)
    geometry, block_info, fused_info = orex.geometry, built["block"], built["fused_kernel"]
    info = run_info("main/main_orex_fermions.py", argv, device, args)
    info.update(lattice=list(geometry.lattice), start_source=built["source"], B=built["B"], n_rungs=built["n_rungs"],
                block=block_info, fused_kernel=fused_info, md_kernels=built["md_kernels"], defaults=args.defaults)
    neo = args.flow is not None
    if neo:
        info["flow"] = built["flow"]
    note = fused_kernel_log_line(fused_info)
    if note is not None:
        print(note[0], file=sys.stderr if note[1] else sys.stdout, flush=True)
    _log(args, f"{'NEO-REX' if neo else 'O-REX'} option {args.option} K {args.orex_steps}, ladder {args.ladder_values} x {args.n_chains} chains, "
               f"lattice {geometry.lattice} SU({args.N}) beta={args.beta} kappa={args.kappa}; block {block_info}; "
               f"device={device} -> {out}")

    hmc_term, schur, block = orex.qcd.fermion, orex.schur, orex.block_term
    if neo:
        _log(args, f"flow: {built['flow']}")
    writer = ObservableWriter(paths["steps.csv"], STEP_FIELDS + (FLOW_STEP_FIELDS if neo else ()), trajectory_field="step")
    rows, attempts = [], []
    total = args.therm + args.steps

    def counters():
        return (hmc_term.stats["solves"], hmc_term.stats["cg_iterations"], schur.stats["solves"],
                schur.stats["cg_iterations"], block.stats["solves"], block.stats["cg_iterations"],
                orex.cost["protocols"], orex.cost["updates"], orex.cost["protocol_seconds"],
                orex.cost["block_seconds"], orex.cost["schur_seconds"], orex.cost["schur_replica_solves"],
                orex.cost["block_replica_solves"])

    def flow_counters():
        term = orex.flow_term
        return (term.stats["solves"], term.stats["cg_iterations"],
                orex.cost["flow_map_seconds"] + orex.cost["flow_pf_seconds"], orex.cost["flow_replica_solves"])

    region, region_rows = None, []
    if args.region_plaquettes:  # base sites of the plaquettes: core (depth >= margin), rest of the block, outside
        bl = orex.blocks
        core = bl.black & (bl.site_depth >= args.margin)
        region = torch.stack([core, bl.black & ~core, bl.white]).to(orex.U.device)

    def region_plaquette():  # (B, 3) mean Re tr U_p / N per region, all planes
        fields = plaquette_fields(orex.U, geometry.D)
        site = sum(fields) / (len(fields) * geometry.N)
        dims = tuple(range(1, site.dim()))
        return torch.stack([(site * m).sum(dims) / m.sum() for m in region], dim=1).cpu().numpy()

    def write_outputs(final=False):
        a = _concat(attempts)
        write_npz(paths["attempts.npz"], a)  # atomic: no resume, so a kill during a write must keep the last copy
        if region is not None:
            write_npz(out / "region_plaquette.npz", {
                "plaquette": np.asarray(region_rows), "regions": np.array(["core", "margin", "outside"]),
                "sites": region.sum(dim=tuple(range(1, region.dim()))).cpu().numpy()})
        save_history(paths["replica_history.npz"], orex, min(args.therm, orex.n_steps_done))
        try:
            summary = summarize(orex, rows, attempts, args.therm)
        except Exception as exc:  # noqa: BLE001 - statistics must not lose the raw outputs
            summary = {"status": f"summary_failed: {exc.__class__.__name__}: {exc}"}
        meta = {"algorithm": f"{'neorex' if neo else 'orex'}_fermions_option{args.option}", "parameters": vars(args),
                "run": info,
                "steps_done": orex.n_steps_done, "finished": bool(final and orex.n_steps_done >= total),
                "elapsed_seconds": time.time() - t_start, "summary": summary}
        if neo and hasattr(orex.flow, "inverse_stats"):
            meta["flow_inverse"] = orex.flow.inverse_stats()
        atomic_json_save(clean_json(meta), paths["run_meta.json"])
        return summary

    loop_t0, stop_s, max_wall = time.time(), 60.0 * args.max_run_minutes, 0.0
    while orex.n_steps_done < total:
        step = orex.n_steps_done
        if stop_s > 0 and step > 0:
            now = time.time()  # steps of different K take different times: the longest one counts too
            if (now - t_start) + max(1.5 * (now - loop_t0) / step, 1.2 * max_wall) > stop_s:
                _log(args, f"time_limit_stop=1 steps_done={step} of {total} (--max-run-minutes {args.max_run_minutes})")
                break
        therm = step < args.therm
        if neo:
            orex.flow_enabled = not therm  # the thermalisation steps are plain REX
            f0 = flow_counters()
        c0 = counters()
        _sync(device)
        t0 = time.perf_counter()
        st = orex.step(generator, n_step=1 if therm else None)
        _sync(device)
        wall = time.perf_counter() - t0
        max_wall = max(max_wall, wall)
        d = [b - a for a, b in zip(c0, counters())]
        row = {"step": step, "therm": int(therm), "n_step": st["n_step"], "swap_accepted": int(sum(st["link_accepted"])),
               "swap_proposed": int(sum(st["link_proposed"])), "hmc_acceptance": st["hmc_acceptance"],
               "hmc_solves": d[0], "hmc_cg_iter": d[1], "schur_solves": d[2], "schur_cg_iter": d[3],
               "block_solves": d[4], "block_cg_iter": d[5], "protocol_replicas": d[6], "updates": d[7],
               "wall_s": wall, "protocol_s": d[8], "block_s": d[9], "schur_s": d[10], "schur_replica_solves": d[11],
               "block_replica_solves": d[12]}
        if neo:
            fd = [b - a for a, b in zip(f0, flow_counters())]
            row.update(flow_solves=fd[0], flow_cg_iter=fd[1], flow_s=fd[2], flow_replica_solves=fd[3])
        writer.write_rows([row])
        rows.append(row)
        attempts.extend(record_arrays(rec, therm) for rec in st["orex"])
        if region is not None:
            region_rows.append(region_plaquette())
        if step % (args.log_every or max(1, total // 20)) == 0:
            _log(args, f"step {step:5d} K {st['n_step']} swaps {st['link_accepted']}/{st['link_proposed']} "
                       f"hmc acc {st['hmc_acceptance']:.2f} solves hmc {d[0]} schur {d[2]} block {d[4]} "
                       f"{wall:.2f} s (protocol {d[8]:.2f} s)")
        if args.save_every and orex.n_steps_done % args.save_every == 0:
            write_outputs()

    summary = write_outputs(final=True)
    if args.save_config:
        save_state(out / "final_config", orex.U, geometry=geometry, beta=args.beta, fermions=args.fermions,
                   trajectory=orex.n_steps_done, time_sign=args.time_sign, kappa=args.kappa,
                   extra={"labels": orex.labels.tolist(), "ladder": [float(c) for c in args.ladder_values],
                          "note": "final links of main_orex_fermions.py, slot order"})
    for K, pairs in summary.get("pairs", {}).items():
        cost = summary["cost"].get(K, {})
        for k, e in pairs.items():
            _log(args, f"K {K} pair {k}: acceptance {e['acceptance']:.3f}({e['acceptance_error_chains']:.3f}) "
                       f"[{e['attempts']} attempts], <W_pair> {e['W_pair_mean']:.3f}, Var W_pair "
                       f"{e['W_pair_var'] if e['W_pair_var'] is None else round(e['W_pair_var'], 4)}, Var W_gauge "
                       f"{e['replica_gauge_var']}, Var W_Schur {e['replica_schur_var']}, option-2 acc "
                       f"{e.get('option2_acceptance')}, block acc {e.get('block_hmc_acceptance')}")
            if "replica_lnJ_var" in e:
                _log(args, f"K {K} pair {k}: Var flow_gauge {e['replica_flow_gauge_var']}, Var lnJ {e['replica_lnJ_var']}, "
                           f"Var flow_pf {e['replica_flow_pf_var']}, <lnJ> up {e['replica_lnJ_mean_up']:.4f}, "
                           f"<e^-W_pair> {e['exp_minus_W_pair']:.3f}({e['exp_minus_W_pair_error_chains']:.3f})")
        if cost:
            _log(args, f"K {K} cost: {cost['protocol_seconds_per_attempt']:.3f} s/attempt (protocol), "
                       f"{cost['schur_solves_per_attempt']:.2f} Schur solves/attempt, "
                       f"{cost['block_solves_per_attempt']:.2f} block solves/attempt, {cost['seconds_per_step']:.2f} s/step"
                       + (f", flow {cost['flow_seconds_per_attempt']:.3f} s and {cost['flow_solves_per_attempt']:.2f} "
                          "solves/attempt" if "flow_s" in rows[0] else ""))
    if neo and hasattr(orex.flow, "inverse_stats"):
        _log(args, f"flow inverse: {orex.flow.inverse_stats()}")
    _log(args, f"done: {summary.get('steps_measured')} measured steps -> {out}")
    return {"out": str(out), "summary": summary}


if __name__ == "__main__":
    main()
