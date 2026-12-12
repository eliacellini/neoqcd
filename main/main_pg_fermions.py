"""Path Gradient training of a flow field on a fermionic REX ladder (N_f = 2 Wilson), one rung per rank.

The fermionic port of main/main_cnf_rex.py (doc/cnf.md, doc/fermions.md section 5d). The field (--architecture and the field flags of main_cnf_rex.py) is
trained with the unchanged local Path Gradient loss on a persistent REX ensemble of the joint
action S_g(U; beta, bc) + S_pf(U, phi) (`neoqcd.fermions.pg`): one epoch = --mcmc-steps fermionic
HMC trajectories of every replica at its bc label (fresh phi per trajectory), solve-free gauge-only
swaps, the PG loss of every chain at its post-swap label with the phi of its last trajectory (the
pure-gauge loss on the ladder's gauge action plus the pseudofermion term, two CG solves per chain),
one Adam step. The defect is the gauge-only bc defect, the time variable of the field is bc.

Launch: under torchrun (WORLD_SIZE > 1) one rung per rank (`pg.DistributedFermionCNFREXTrainer`:
`ParallelTempering` + `FermionREXTarget`, field broadcast, gradients all-reduced), --replicas must
equal the number of ranks, --batch-size chains per rank; --device cpu (Gloo) or cuda/auto
(cuda:LOCAL_RANK, NCCL; --allow-shared-gpu for tests). Without torchrun one process holds the
--replicas x --batch-size replicas (`pg.FermionCNFREXTrainer` on `rex.FermionREX`).

Flags: the field and optimiser flags of main_cnf_rex.py (--architecture, --replicas, --batch-size,
--hidden-dim, --depth, --rho-init, --rho-functional, --hyper-smearing-mode, --residual-n-pt,
--loop-max, --residual-mask-mod, --residual-mode, --mcmc-steps, --warmup, --epochs, --lr,
--lr-schedule, --lr-min, --grad-clip-norm, --pg-chunk-size, --pg-direction-batch, --save-every,
--swap-parity, --output-dir, --checkpoint; the ladder --parameter-min/--parameter-max (aliases
--bc-min/--bc-max) or --parameter-ladder (aliases --ladder, --ladder-file)), and the physics, HMC,
solver and defect flags of main_snf_fermions.py (--D --T --L --N --beta --kappa --time-sign
--solver-tol --action-tol --max-iter --no-reuse-guess --on-unconverged --fast --precision
--colour-product --check-every --inner-tol --max-outer --tau --n-steps --n-gauge-substeps
--integrator --defect-size --defect-time-slice (alias --time-slice) --defect-space-slice (alias
--space-slice) --start-config --therm --seed --device --resume --overwrite --quiet), plus
--loss-tol (the two loss solves; default --solver-tol), the pure-gauge options of 9c5d708 / 8eae43f /
54e3330 --pg-action local|full (the gauge part of the residual on the field's patch, default local;
the swaps are always the gauge-only bc jump), --pg-rung-weight uniform|lambda, --residual-eta-mode
static|hyper, the baseline --quenched-loss [--loss-beta B] (`pg.quenched_path_gradient_loss`: the
pure-gauge loss of S_g(U; beta, c) + S_g(U; B - beta, 1), no fermion term, the same dynamical
sampling and metrics), and --max-skipped-updates (stop after that many consecutive epochs without
an optimizer update, default 3). A fresh run saves its field before the first epoch as
cnf_initial.pt (the "untrained flow" of an evaluation). --fast (and its options) puts both the
trajectories and the two loss solves on the half-lattice operator and the lean / mixed-precision CG of
`neoqcd.fermions.fast` (same physics to the solver tolerance; in the resume check). The fast sampler
(opt-in, training only; default off, runs without it unchanged): --kernel auto|cuda|cpu|loop and
--md-kernels none|all|<components> (with --link-layout; the rules, resolution and fallbacks of
main_rex_fermions.py / main_hmc.py) put the trajectories on the fused kernels of the O-REX driver
(`QCDAction(fast=True, kernel=..., md_kernels=...)`, `fused_hmc.FusedHMC` with "update"), usually with
--force-guess zero --force-tol T (force solves from zero at their own tolerance; the action solves
keep --action-tol, so the Metropolis step stays exact). The loss and its two solves stay on the --fast
torch operator (`pg.pg_fermion_kind`: equal to the --fast loss bitwise at equal links and phi); the
trajectories and accept decisions agree with the --fast sampler to the solver tolerance. The request
and its resolution are in config.json ("fermions"."kernels", so a resume on another path is refused),
--force-guess / --force-tol in "fermions"."solver" when given; run_info.json records fused_kernel and
md_kernels. The domain is always the bc defect
(--defect-shape cube, `utils.Defect`, the defect of main_pt_obc.py and of the CNF checkpoint); N = 3,
Wilson fermions. --therm trajectories at fixed labels and --warmup REX steps (with swaps) precede a
fresh run. The field's defect mask (`cnf_io.build_cnf`) and the action's
(`main_snf_fermions.build_defect_mask`) are built separately and checked to agree.

Outputs in --output-dir:
    metrics.jsonl   (rank 0) one line per epoch: per rung (lists over the ladder) losses_by_rung,
                    pinn_by_rung = V Var(xi_g + xi_f), pinn_gauge_by_rung, pinn_fermion_by_rung,
                    pinn_cov_by_rung = V Cov(xi_g, xi_f), residuals[_gauge|_fermion]_by_rung,
                    spf_per_component_by_rung (<S_pf>/n, 1 in equilibrium), plaquette_by_rung;
                    swap_acceptance_by_edge, swap_acceptance, hmc_acceptance; trajectory_* and loss_*
                    solves, cg_iter (sum of the per-solve maximum) and cg_applications (operator
                    applications, the real cost with --fast), max_residual (largest true relative CG
                    residual, NaN-sticky), unconverged_solves (all summed over the ranks);
                    sweep_s, loss_s, gauge_loss_s, fermion_loss_s (slowest rank), peak_memory_gb;
                    grad_norm, optimizer_updated, lr, epoch_s; rung_weights (used in the epoch);
                    with --quenched-loss pinn_loss_by_rung, residuals_loss_by_rung (the residual
                    the loss trains; the other columns stay the dynamical residual);
    config.json     the checkpoint's config: the keys of main_cnf_rex.py (domain "defect") and a
                    "fermions" block (type, kappa, time_sign, HMC, solver and defect settings,
                    fermion_term "joint_pseudofermion", pg_loss "joint" | "quenched", loss_beta);
    run_info.json   commit, uncommitted changes, command line, world size of this launch, and
                    "launches": those of every launch of the run (a resume appends);
    cnf_checkpoint.pt  the unchanged `neoqcd_cnf` version-1 checkpoint (`cnf_io.save_cnf_checkpoint`:
                    config, field, epoch, trainer state with the shard slot), so `cnf_io.load_cnf_checkpoint`
                    and main/convert_cnf_to_smearing_flow.py read it as a pure-gauge field;
    cnf_checkpoint.rank<r>.slot<s>.pt  rank r's chains, labels and generators (two slots: the shards
                    of a checkpoint are written first, atomically, into the slot the main checkpoint
                    does not reference, then the main checkpoint commits the slot; a kill at any point
                    leaves a consistent pair).
Resume: --resume (or --checkpoint PATH) continues from cnf_checkpoint.pt; the saved config must equal
the one of the command line except the run-control flags (--epochs, --save-every, --pg-chunk-size,
--pg-direction-batch, --pg-action, --device, --quiet, and --max-iter / --on-unconverged, which act
only on a failing solve: the new values are used and recorded) and the fresh-start ones
(--start-config, --therm, --warmup: the saved values are kept); the CG tolerances are compared as in
main_hmc.py (`solve_key`: --action-tol unset and its value in use resume each other);
metrics.jsonl lines past the checkpoint (and a last line cut by a kill) are dropped. --resume without
a checkpoint starts afresh. A previous run in --output-dir is refused without --resume or
--overwrite, also with --checkpoint PATH outside --output-dir (a new run from another run's field). The continuation repeats an
uninterrupted run bitwise (same device and thread count). The cosine schedule is a function of
--epochs (as main_cnf_rex.py): changing --epochs on resume changes the remaining learning rates.

--phase evaluate (alias measure; `evaluate`): no training; the fields of --fields (CNF checkpoints
of this driver or of main_cnf_rex.py on the same lattice and defect) on the dynamical ladder of the
command line (physics, ladder, start, --therm, --warmup; its chains from their own seed
`derived_seed(--seed, 102)`, so not the training's chains at the same --seed: before 12 December
the evaluation reran the training's chains and scored the fields in-sample), --measurements REX
steps each followed by
a measurement of every field on the same links and phi (`pg.measure_fields`): the PINN variance by
rung (pinn.csv; main_cnf_rex.py --phase measure on another ladder), flowed swaps at fixed phi with
--flow-steps CF4 steps (flowed_swaps*.csv), the phi noise with --phi-noise-draws fresh pseudofermions
(phi_noise*.csv, --phi-noise-gradient for the parameter gradient), the floor with
--phi-floor-trajectories (phi_floor.csv); evaluation.json holds the pooled tables. All outputs are
rewritten after every measurement, so a run stopped by its time limit keeps what it measured. Options
of the other phase (the field, optimiser and resume flags at evaluation, --measurements and
--flow-steps in training) are refused unless at their defaults.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "main"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from main_hmc import (  # noqa: E402
    choose_device,
    force_solve_kwargs,
    fused_kernel_log_line,
    resolve_fused_kernel,
    resolve_md_kernels,
    solve_key,
)
from main_rex_fermions import add_kernel_args, kernel_key, kernel_kwargs, validate_kernels  # noqa: E402
from main_rex_fermions_distributed import (  # noqa: E402
    choose_rank_device,
    destroy_process_group,
    init_process_group,
)
from main_snf_fermions import (  # noqa: E402
    add_physics_args,
    build_defect_mask,
    clean_json,
    fermion_kwargs,
    start_links,
    validate_common,
)

from neoqcd.fermions._gauge import parse_ladder, validate_ladder  # noqa: E402
from neoqcd.fermions._gauge_cnf import (  # noqa: E402
    DEFECT_PATCH_ARCHITECTURES,
    build_cnf,
    defect_patch_buffer,
    load_cnf_checkpoint,
    save_cnf_checkpoint,
)
from neoqcd.fermions.io import _atomic_write, source_info  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402
from neoqcd.fermions.pg import (  # noqa: E402
    FERMION_TERM,
    FLOOR_KEYS,
    PHI_KEYS,
    PINN_KEYS,
    WORK_KEYS,
    DistributedFermionCNFREXTrainer,
    FermionCNFREXTrainer,
    check_same_defect,
    measure_fields,
    phi_floor_summary,
    phi_noise_summary,
)
from neoqcd.fermions.rex import derived_seed  # noqa: E402

ARCHITECTURES = ("clover-chair", "smearing", "hyper-smearing", "defect-hyper-smearing", "residual", "hyper-residual",
                 "defect-hyper-residual", "defect-clover-chair")
CHECKPOINT = "cnf_checkpoint.pt"
INITIAL = "cnf_initial.pt"  # the field before the first epoch (fresh runs): the "untrained flow" of an evaluation
# flags that may change between a run and its continuation (not compared on resume); --pg-action changes
# only the rounding of the gauge residual (the patch-local action gives the same xi and gradients)
RUN_CONTROL = ("epochs", "save_every", "pg_chunk_size", "pg_direction_batch", "device", "pg_action")
# (--max-skipped-updates is not in the config at all)
STREAM_MEASURE = 101  # `derived_seed` tag of the evaluation's pseudofermion draws (rex.py uses 0-2)
STREAM_EVALUATE = 102  # `derived_seed` tag of the evaluation's chains (`evaluation_seed`)
# options of one phase that the other ignores: refused there unless at their defaults (review 04#9)
TRAINING_ONLY = ("resume", "checkpoint", "pg_action", "pg_rung_weight", "architecture", "hidden_dim", "depth",
                 "rho_init", "rho_functional", "hyper_smearing_mode", "residual_n_pt", "loop_max", "residual_mask_mod",
                 "residual_mode", "residual_eta_mode", "lr", "lr_schedule", "lr_min", "grad_clip_norm", "epochs",
                 "save_every", "max_skipped_updates")
EVALUATION_ONLY = ("measurements", "flow_steps")
# entries of the "fermions"."solver" block that act only on a solve that fails (as main_hmc.py `solve_key`: a raised
# cap is the way to rescue such a run): not compared on resume, the continuation's values are used and recorded
SOLVER_RUN_CONTROL = ("max_iter", "on_unconverged")


# ---- arguments ----------------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="PG training of a flow field on a fermionic REX ladder.",
                                allow_abbrev=False)
    add_physics_args(p)
    add_kernel_args(p)  # the opt-in fast sampler (module doc): training only
    p.add_argument("--time-slice", dest="defect_time_slice", type=int, default=argparse.SUPPRESS,
                   help="Alias of --defect-time-slice (main_cnf_rex.py / main_pt_obc.py name).")
    p.add_argument("--space-slice", dest="defect_space_slice", type=int, default=argparse.SUPPRESS,
                   help="Alias of --defect-space-slice (main_cnf_rex.py / main_pt_obc.py name).")
    p.add_argument("--architecture", choices=ARCHITECTURES, default="clover-chair")
    p.add_argument("--parameter-min", "--bc-min", dest="parameter_min", type=float, default=0.0)
    p.add_argument("--parameter-max", "--bc-max", dest="parameter_max", type=float, default=1.0)
    p.add_argument("--parameter-ladder", "--ladder", "--ladder-file", dest="parameter_ladder", default=None,
                   help="Explicit bc values, comma-separated or a JSON file of main/optimal_ladder.py; one per "
                        "replica, from --parameter-min to --parameter-max. Default: evenly spaced.")
    p.add_argument("--swap-parity", choices=("alternating", "even_odd"), default="alternating")
    p.add_argument("--replicas", type=int, default=4, help="Rungs; = the number of ranks under torchrun.")
    p.add_argument("--batch-size", type=int, default=4, help="Chains per rung (per rank); >= 2 for PINN.")
    p.add_argument("--hidden-dim", type=int, default=16)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--rho-init", type=float, default=1e-3)
    p.add_argument("--rho-functional", action="store_true")
    p.add_argument("--hyper-smearing-mode", choices=("shared", "per_link", "class", "per_site"), default="shared")
    p.add_argument("--residual-n-pt", type=int, default=0)
    p.add_argument("--loop-max", type=int, default=2)
    p.add_argument("--residual-mask-mod", type=int, choices=(2, 4), default=2)
    p.add_argument("--residual-mode", choices=("shared", "class"), default="shared")
    p.add_argument("--residual-eta-mode", choices=("static", "hyper"), default="static",
                   help="Weights eta of the residual-n-pt convolution: learned (static) or from the hypernetwork "
                        "(hyper; hyper-residual architectures with --residual-n-pt >= 1), as main_cnf_rex.py.")
    p.add_argument("--mcmc-steps", type=int, default=1, help="HMC trajectories per replica per epoch (before the swaps).")
    p.add_argument("--warmup", type=int, default=20, help="REX steps (with swaps) before the first epoch.")
    p.add_argument("--epochs", type=int, default=100, help="Total epochs (also on resume).")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    p.add_argument("--lr-min", type=float, default=0.0)
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--pg-chunk-size", type=int, default=0, help="Chains per PG chunk (memory only; 0: all).")
    p.add_argument("--pg-direction-batch", type=int, choices=(1, 2, 4, 8), default=1)
    p.add_argument("--loss-tol", type=float, default=None,
                   help="CG tolerance of the two loss solves (default --solver-tol).")
    p.add_argument("--pg-action", choices=("local", "full"), default="local",
                   help="Gauge action of the PG residual for a field on a defect patch: the plaquettes of the defect "
                        "and of the field's links (local, exact for them) or the whole lattice (full), as "
                        "main_cnf_rex.py. The swaps always use the gauge-only bc jump (no solve).")
    p.add_argument("--pg-rung-weight", choices=("uniform", "lambda"), default="uniform",
                   help="Weight of each rung in the loss: uniform, or lambda = tau_r / sqrt(Var_r) (the gradient of "
                        "the PINN length int dc sqrt(Var) of the residual the loss trains), as main_cnf_rex.py.")
    p.add_argument("--quenched-loss", action="store_true",
                   help="Baseline: the pure-gauge PG loss only (no fermion term, no loss solve beyond the one X "
                        "solve of the metrics), on the same dynamical ensemble; the metrics keep the dynamical "
                        "residual (pg.quenched_path_gradient_loss).")
    p.add_argument("--loss-beta", type=float, default=None,
                   help="With --quenched-loss: the quenched coupling of the dynamical plaquette; the loss's action is "
                        "S_g(U; beta, c) + S_g(U; loss_beta - beta, 1) (pg.QuenchedModelAction). Default --beta.")
    p.add_argument("--phase", choices=("train", "evaluate", "measure"), default="train",
                   help="evaluate (alias measure): the fields of --fields on the dynamical ladder of this run (no "
                        "training): PINN variance by rung (as main_cnf_rex.py --phase measure), flowed swap "
                        "acceptances and works at fixed phi, phi noise per rung, the phi floor.")
    p.add_argument("--fields", default=None,
                   help="evaluate: comma-separated [name=]path of CNF checkpoints (e.g. a run's cnf_initial.pt and "
                        "cnf_checkpoint.pt, or a pure-gauge main_cnf_rex.py field on the same lattice and defect).")
    p.add_argument("--measurements", type=int, default=10, help="evaluate: REX steps, each followed by a measurement.")
    p.add_argument("--flow-steps", type=int, default=4,
                   help="evaluate: CF4 steps of each flowed move between neighbouring rungs (0: no flowed swaps).")
    p.add_argument("--phi-noise-draws", type=int, default=0,
                   help="evaluate: fresh pseudofermions per chain for the phi noise of xi_f (0: off, else >= 2).")
    p.add_argument("--phi-floor-trajectories", type=int, default=0,
                   help="evaluate: fixed-phi HMC trajectories of each of the two replicas of the floor estimate "
                        "Var_phi(E[d_c S | phi]) / V (pg.phi_floor_sample; 0: off).")
    p.add_argument("--phi-noise-gradient", action="store_true",
                   help="evaluate: also the phi noise of the parameter gradient of the fermionic loss per rung "
                        "(2 solves per chain and draw).")
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--max-skipped-updates", type=int, default=3,
                   help="Stop after this many consecutive epochs without an optimizer update (0: never).")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=None, help="Resume from this cnf_checkpoint.pt.")
    p.add_argument("--allow-shared-gpu", action="store_true", help="Ranks may share a GPU (tests and debugging).")
    args = p.parse_args(argv)
    validate(args)
    ignored = [k for k in (TRAINING_ONLY if args.phase == "evaluate" else EVALUATION_ONLY)
               if getattr(args, k) != p.get_default(k)]
    if ignored:
        raise SystemExit(f"--phase {args.phase} ignores {', '.join('--' + k.replace('_', '-') for k in ignored)}: "
                         f"leave {'them' if len(ignored) > 1 else 'it'} at the default")
    return args


def validate(args):
    validate_common(args)
    validate_kernels(args)
    if args.kernel != "off" and args.phase != "train":
        raise SystemExit("--kernel / --md-kernels (the fused sampler) are a training option: the evaluation keeps "
                         "the --fast or reference sampler")
    if args.N != 3:
        raise SystemExit("the flow fields are SU(3): --N 3")
    if args.fermions != "wilson":
        raise SystemExit("PG training with fermions is N_f = 2 Wilson only (--fermions wilson)")
    if args.defect_shape != "cube":
        raise SystemExit("--defect-shape cube only: the CNF checkpoint records the defect of utils.Defect "
                         "(main_pt_obc.py), which the field and the evaluation runners rebuild")
    for key in ("replicas", "batch_size", "hidden_dim", "depth", "mcmc_steps", "epochs", "save_every"):
        if getattr(args, key) < 1:
            raise SystemExit(f"--{key.replace('_', '-')} must be positive")
    if args.batch_size < 2 or args.replicas < 2:
        raise SystemExit("--batch-size and --replicas must be >= 2")
    if args.loop_max < 1 or args.pg_chunk_size < 0 or args.warmup < 0 or args.residual_n_pt < 0:
        raise SystemExit("--loop-max >= 1, --pg-chunk-size, --warmup, --residual-n-pt >= 0")
    values = (args.parameter_min, args.parameter_max, args.lr, args.beta, args.rho_init, args.grad_clip_norm)
    if not all(math.isfinite(v) for v in values):
        raise SystemExit("numeric parameters must be finite")
    if not 0 <= args.parameter_min < args.parameter_max <= 1:
        raise SystemExit("require 0 <= --parameter-min < --parameter-max <= 1 (bc ladder)")
    if args.lr <= 0 or args.grad_clip_norm < 0 or not 0 <= args.lr_min <= args.lr:
        raise SystemExit("require --lr > 0, --grad-clip-norm >= 0 and 0 <= --lr-min <= --lr")
    if args.loss_tol is not None and not args.loss_tol > 0:
        raise SystemExit("--loss-tol must be positive")
    if args.loss_beta is not None and not (args.quenched_loss and math.isfinite(args.loss_beta) and args.loss_beta > 0):
        raise SystemExit("--loss-beta needs --quenched-loss and a finite positive value")
    if args.residual_eta_mode == "hyper" and (args.architecture not in {"hyper-residual", "defect-hyper-residual"}
                                             or args.residual_n_pt < 1):
        raise SystemExit("--residual-eta-mode hyper requires a hyper-residual architecture with --residual-n-pt >= 1")
    if args.phase == "measure":
        args.phase = "evaluate"
    if args.max_skipped_updates < 0 or args.phi_floor_trajectories < 0:
        raise SystemExit("--max-skipped-updates and --phi-floor-trajectories must be >= 0")
    if args.phase == "evaluate":
        if not args.fields:
            raise SystemExit("--phase evaluate needs --fields")
        if args.measurements < 1 or args.flow_steps < 0 or args.phi_noise_draws < 0:
            raise SystemExit("--measurements >= 1, --flow-steps and --phi-noise-draws >= 0")
        if args.phi_noise_draws == 1 or (args.phi_noise_gradient and args.phi_noise_draws < 2):
            raise SystemExit("the phi noise needs --phi-noise-draws >= 2")
        if args.quenched_loss:
            raise SystemExit("--quenched-loss is a training option")
    elif args.fields is not None or args.phi_noise_draws or args.phi_noise_gradient or args.phi_floor_trajectories:
        raise SystemExit("--fields, --phi-noise-* and --phi-floor-trajectories belong to --phase evaluate")
    if args.parameter_ladder is not None:
        try:
            args.parameter_ladder = validate_ladder(parse_ladder(args.parameter_ladder), args.replicas,
                                                    args.parameter_min, args.parameter_max)
        except (ValueError, KeyError, OSError) as err:
            raise SystemExit(f"--parameter-ladder: {err}")
    if args.rho_functional and args.architecture != "smearing":
        raise SystemExit("--rho-functional requires --architecture smearing")
    if args.hyper_smearing_mode != "shared" and args.architecture not in {"hyper-smearing", "defect-hyper-smearing"}:
        raise SystemExit("--hyper-smearing-mode requires a hyper-smearing architecture")
    if args.residual_mode == "class" and args.architecture != "defect-hyper-residual":
        raise SystemExit("--residual-mode class requires --architecture defect-hyper-residual")
    if args.hyper_smearing_mode in {"class", "per_site"} and args.architecture != "defect-hyper-smearing":
        raise SystemExit(f"--hyper-smearing-mode {args.hyper_smearing_mode} requires defect-hyper-smearing")
    ts, ss, size = args.defect_time_slice, args.defect_space_slice, args.defect_size
    if not (0 <= ts < args.T and 0 <= ss <= args.L - size):
        raise SystemExit("the defect must fit inside the lattice")
    if args.architecture in DEFECT_PATCH_ARCHITECTURES:
        if args.D != 4:
            raise SystemExit(f"{args.architecture} requires --D 4")
        b = defect_patch_buffer(args.architecture, args.residual_n_pt, args.loop_max)
        if args.T < 2 * b or args.L < size + 2 * b:
            raise SystemExit(f"{args.architecture} requires T >= {2 * b} and L >= defect-size + {2 * b}")
        if not (b <= ts <= args.T - b and b <= ss <= args.L - size - b):
            raise SystemExit(f"{args.architecture} requires a {b}-site buffer around the defect")


def ladder_values(args):
    if args.parameter_ladder is not None:
        return [float(v) for v in args.parameter_ladder]
    return torch.linspace(args.parameter_min, args.parameter_max, args.replicas, dtype=torch.float64).tolist()


def build_config(args):
    """The checkpoint config: the keys of main_cnf_rex.py (domain "defect") plus the "fermions" block."""
    return {
        "architecture": args.architecture, "domain": "defect", "D": args.D, "T": args.T, "L": args.L, "N": args.N,
        "parameter_min": float(args.parameter_min), "parameter_max": float(args.parameter_max),
        "parameter_ladder": args.parameter_ladder, "swap_parity": args.swap_parity, "beta": float(args.beta),
        "defect_size": args.defect_size, "time_slice": args.defect_time_slice, "space_slice": args.defect_space_slice,
        "replicas": args.replicas, "batch_size": args.batch_size, "hidden_dim": args.hidden_dim, "depth": args.depth,
        "rho_init": float(args.rho_init), "rho_functional": bool(args.rho_functional),
        "hyper_smearing_mode": args.hyper_smearing_mode, "residual_n_pt": args.residual_n_pt,
        "loop_max": args.loop_max, "residual_mask_mod": args.residual_mask_mod, "residual_mode": args.residual_mode,
        "residual_eta_mode": args.residual_eta_mode, "pg_rung_weight": args.pg_rung_weight, "pg_action": args.pg_action,
        "orsteps": 0,  # no HB/OR here: the replicas are updated by the fermionic HMC
        "mcmc_steps": args.mcmc_steps, "warmup": args.warmup, "epochs": args.epochs, "lr": float(args.lr),
        "lr_schedule": args.lr_schedule, "lr_min": float(args.lr_min), "grad_clip_norm": float(args.grad_clip_norm),
        "pg_chunk_size": args.pg_chunk_size, "pg_direction_batch": args.pg_direction_batch, "seed": args.seed,
        "device": args.device, "save_every": args.save_every, "time_normalization": "unit_interval",
        "fermions": {
            "type": "wilson", "n_flavours": 2, "kappa": float(args.kappa), "time_sign": float(args.time_sign),
            "fermion_term": FERMION_TERM,
            # the loss: "joint" (the fermion term) or "quenched" (baseline: pure-gauge loss, quenched model at loss_beta)
            "pg_loss": "quenched" if args.quenched_loss else "joint",
            "loss_beta": float(args.beta if args.loss_beta is None else args.loss_beta),
            "hmc": {"tau": float(args.tau), "n_steps": args.n_steps, "n_gauge_substeps": args.n_gauge_substeps,
                    "integrator": list(args.integrator_levels), "trajectories_per_epoch": args.mcmc_steps,
                    "therm": args.therm, "start_config": args.start_config},
            "solver": {"solver_tol": float(args.solver_tol), "action_tol": args.action_tol, "max_iter": args.max_iter,
                       "reuse_guess": bool(args.reuse_guess), "on_unconverged": args.on_unconverged,
                       "loss_tol": float(args.solver_tol if args.loss_tol is None else args.loss_tol),
                       "fast": bool(args.fast), "precision": args.precision if args.fast else None,
                       "colour_product": args.colour_product if args.fast else None,
                       "check_every": args.check_every if args.fast else None,
                       "inner_tol": args.inner_tol if args.fast and args.precision == "mixed" else None,
                       "max_outer": args.max_outer if args.fast and args.precision == "mixed" else None,
                       # --force-guess / --force-tol when given (configs of runs without them unchanged)
                       **force_solve_kwargs(args)},
            "defect": {"shape": args.defect_shape, "size": args.defect_size, "time_slice": args.defect_time_slice,
                       "space_slice": args.defect_space_slice},
        },
    }


def _compared(config):
    """The config as compared on resume: the "fermions"."solver" block with the CG settings of
    `main_hmc.solve_key` (--action-tol None and its value in use resume each other) and without
    SOLVER_RUN_CONTROL, as the HMC and REX drivers compare them."""
    solver = (config.get("fermions") or {}).get("solver")
    if not isinstance(solver, dict):
        return config
    config = copy.deepcopy(config)
    solver = {k: v for k, v in solver.items() if k not in SOLVER_RUN_CONTROL}
    solver.update(solve_key(solver))
    config["fermions"]["solver"] = solver
    return config


def config_differences(saved, current):
    """'key: saved -> current' for every key that is not run control (the solver block as `_compared`)."""
    saved, current = _compared(saved), _compared(current)
    keys = sorted((set(saved) | set(current)) - set(RUN_CONTROL))
    return [f"{k}: {saved.get(k, '<absent>')!r} -> {current.get(k, '<absent>')!r}"
            for k in keys if saved.get(k, "<absent>") != current.get(k, "<absent>")]


def fresh_start_settings(saved, current):
    """`current` with the settings that act only on a fresh start (--start-config, --therm,
    --warmup) taken from `saved`: a continuation does not use them, so they do not block it."""
    current = copy.deepcopy(current)
    if "warmup" in saved:
        current["warmup"] = saved["warmup"]
    hmc, saved_hmc = current.get("fermions", {}).get("hmc"), (saved.get("fermions") or {}).get("hmc") or {}
    if isinstance(hmc, dict):
        for key in ("start_config", "therm"):
            if key in saved_hmc:
                hmc[key] = saved_hmc[key]
    return current


def shard_path(checkpoint, rank, slot):
    checkpoint = Path(checkpoint)
    return checkpoint.with_name(f"{checkpoint.stem}.rank{rank}.slot{slot}{checkpoint.suffix}")


def learning_rate(config, epochs, epoch):
    """Learning rate of a 0-based epoch (main_cnf_rex.py `_learning_rate`)."""
    if config["lr_schedule"] == "constant":
        return config["lr"]
    return config["lr_min"] + 0.5 * (config["lr"] - config["lr_min"]) * (1 + math.cos(math.pi * epoch / epochs))


def evaluation_seed(seed):
    """The seed of the evaluation's chains (`--phase evaluate`): derived from --seed with its own tag, so
    that the evaluation does not rerun the training's chains (same start, --therm and --warmup) and score
    the fields on the configurations they were trained on (review 04#2). Training keeps --seed."""
    # ['·.]  one --seed, another face for the evaluation
    return derived_seed(seed, STREAM_EVALUATE)


def run_info(argv, world_size, device):
    """This launch: script, commit and uncommitted state (`io.source_info`), command line, world size."""
    return {"script": "main/main_pg_fermions.py", **source_info(),
            "argv": list(sys.argv[1:] if argv is None else argv), "world_size": world_size,
            "device": str(device), "torch": torch.__version__, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}


def write_run_info(path, info, continued):
    """run_info.json: this launch at the top level and "launches", the records of every launch of the run
    (the earlier ones kept when `continued`, a resume; a fresh start begins a new list)."""
    launches = []
    if continued:
        try:
            previous = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            previous = None
        if isinstance(previous, dict):
            launches = previous.get("launches") or [previous]
    payload = dict(info, launches=[*launches, info])
    _atomic_write(path, lambda tmp: Path(tmp).write_text(json.dumps(clean_json(payload), indent=2) + "\n"))


class _CommittedState:
    """The trainer's state_dict plus the shard slot and epoch it commits (for save_cnf_checkpoint)."""

    def __init__(self, trainer, slot, epoch):
        self.trainer, self.slot, self.epoch = trainer, slot, epoch

    def state_dict(self):
        return dict(self.trainer.state_dict(), shard_slot=int(self.slot), shard_epoch=int(self.epoch))


# ---- the run ------------------------------------------------------------------------------------
def main(argv=None):
    args = parse_args(argv)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    own_group = False
    if world > 1:
        device, backend = choose_rank_device(args.device, args.allow_shared_gpu)
        own_group = init_process_group(backend, device)
    else:
        device = choose_device(args.device)
    try:
        return run(args, argv, device, world)
    finally:
        if own_group and dist.is_initialized():
            # not dist.destroy_process_group(): it can deadlock on the GIL (see the REX driver)
            destroy_process_group(device)


def _start(args, out):
    """The checkpoint to resume, or None (fresh start): the same read-only decision on every rank.

    --checkpoint PATH resumes PATH; --resume resumes --output-dir/cnf_checkpoint.pt if it exists and
    otherwise starts afresh (a job killed before its first checkpoint holds nothing resumable);
    without either, a previous run in --output-dir (checkpoint or metrics) is refused unless
    --overwrite."""
    checkpoint = out / CHECKPOINT
    metrics = out / "metrics.jsonl"
    previous = checkpoint.exists() or (metrics.exists() and metrics.stat().st_size > 0)
    if args.checkpoint is not None:
        if not args.checkpoint.exists():
            raise SystemExit(f"--checkpoint {args.checkpoint} does not exist")
        if not _inside(args.checkpoint, out) and previous and not args.overwrite:
            # its checkpoint, config and metrics would be overwritten or mixed with the new run's (review 04#4)
            raise SystemExit(f"--checkpoint {args.checkpoint} lies outside --output-dir {out}, which holds a previous "
                             f"run: use another --output-dir or --overwrite")
        return args.checkpoint
    if args.resume:
        return checkpoint if checkpoint.exists() else None
    if previous and not args.overwrite:
        raise SystemExit(f"{out} holds a previous run: use --resume or --overwrite")
    return None


def _inside(path, out):
    """True if the checkpoint `path` lies in the directory `out` (its run continues there)."""
    return Path(path).resolve().parent == Path(out).resolve()


def _metrics_epoch(line):
    """The epoch of a metrics.jsonl line, None for a line that does not parse (cut by a kill inside the
    write: it lies past the checkpoint and is dropped on resume)."""
    try:
        return int(json.loads(line)["epoch"])
    except (ValueError, KeyError, TypeError):
        return None


def run(args, argv, device, world):
    if args.phase == "evaluate":
        return evaluate(args, argv, device, world)
    distributed = world > 1
    rank = dist.get_rank() if distributed else 0
    out = args.output_dir
    resume_from = _start(args, out)
    geometry = Geometry(args.D, args.T, args.L, args.N)
    config = build_config(args)
    log = (lambda *m: print(*m, flush=True)) if rank == 0 and not args.quiet else (lambda *m: None)
    # the opt-in fast sampler: request and resolution in the config (so in the resume check), as main_rex_fermions.py
    fused_info = resolve_fused_kernel(args, device, geometry)
    md_info = resolve_md_kernels(args, fused_info, device)
    md_target = md_info["target"] if md_info is not None else None
    if args.kernel != "off":
        config["fermions"]["kernels"] = kernel_key(args, fused_info, md_target)
    note = fused_kernel_log_line(fused_info)
    if note is not None and rank == 0:
        print(note[0], file=sys.stderr if note[1] else sys.stdout, flush=True)
    if md_info is not None and md_info["target"] is None:
        log(f"--md-kernels {','.join(args.md_kernels)}: torch code ({md_info['fallback_reason']})")

    torch.manual_seed(args.seed)  # the field's initialisation (rank 0's is broadcast)
    payload = None
    if resume_from is not None:
        field, _, field_mask, payload = load_cnf_checkpoint(resume_from, device)
        saved = payload["config"]
        if not isinstance(saved.get("fermions"), dict) or saved["fermions"].get("fermion_term") != FERMION_TERM:
            raise SystemExit(f"{resume_from} is not a checkpoint of this driver (no fermions block)")
        differences = config_differences(saved, fresh_start_settings(saved, config))
        if differences:
            raise SystemExit(f"--resume: the checkpoint's settings differ from this run's: {'; '.join(differences)}")
        solver = config["fermions"]["solver"]
        config = dict(saved, **{k: config[k] for k in RUN_CONTROL})
        config["fermions"] = dict(config["fermions"], solver=dict(
            config["fermions"]["solver"], **{k: solver[k] for k in SOLVER_RUN_CONTROL}))
    else:
        field, _, field_mask = build_cnf(config, device)
    if distributed and config["replicas"] != world:
        raise SystemExit(f"one rung per rank: --replicas {config['replicas']} on {world} ranks")
    ladder = ladder_values(args)
    defect_mask = build_defect_mask(args, geometry)
    C = config["batch_size"]
    total = C * (world if distributed else config["replicas"])
    U0 = None
    if payload is None:
        U0, source = start_links(args, geometry, device, total, args.beta, args.kappa, 1.0)
        if distributed:
            U0 = U0[rank * C:(rank + 1) * C].clone()
    optimizer = torch.optim.Adam(field.parameters(), lr=config["lr"])
    kw = dict(geometry=geometry, beta=args.beta, kappa=args.kappa, defect_mask=defect_mask, ladder=ladder,
              batch_size=C, tau=args.tau, n_steps=args.n_steps, integrator=args.integrator_levels,
              n_gauge_substeps=args.n_gauge_substeps, updates_per_replica=config["mcmc_steps"],
              swap_parity=config["swap_parity"], grad_clip_norm=config["grad_clip_norm"],
              chunk_size=args.pg_chunk_size or None, directions_per_term=args.pg_direction_batch,
              loss_tol=config["fermions"]["solver"]["loss_tol"], seed=config["seed"], device=device, U=U0,
              field_defect_mask=field_mask, local_action=args.pg_action == "local",
              rung_weight=config["pg_rung_weight"], pg_loss=config["fermions"]["pg_loss"],
              loss_beta=config["fermions"]["loss_beta"], **fermion_kwargs(args), **kernel_kwargs(args, md_target))
    if distributed:
        trainer = DistributedFermionCNFREXTrainer(field, optimizer, rank=rank, world_size=world, **kw)
    else:
        trainer = FermionCNFREXTrainer(field, optimizer, **kw)

    checkpoint = out / CHECKPOINT
    start, slot = 0, 1
    if payload is not None:
        state = payload.get("trainer")
        if state is None:
            raise SystemExit(f"{resume_from} holds no trainer state")
        slot, start = int(state["shard_slot"]), int(payload["epoch"])
        shard_file = shard_path(resume_from, rank, slot)
        shard = torch.load(shard_file, map_location="cpu", weights_only=True)
        if int(shard.get("epoch", -1)) != start or int(state.get("shard_epoch", -1)) != start:
            raise SystemExit(f"{shard_file} holds epoch {shard.get('epoch')}, the checkpoint epoch {start}")
        trainer.load_state_dict(state, shard)
        log(f"resumed from {resume_from} at epoch {start}")
    else:
        log(f"{'distributed ' + str(world) + ' ranks' if distributed else 'single process'}, device {device}, "
            f"ladder {ladder} x {C} chains, {geometry.lattice} SU(3), beta {args.beta}, kappa {args.kappa}, "
            f"defect L_d={args.defect_size} ({int(defect_mask[1].sum())} links), start {source}, "
            f"loss {config['fermions']['pg_loss']} (loss beta {config['fermions']['loss_beta']}), gauge residual "
            f"{'patch-local' if trainer.actions.local else 'whole lattice'}, rung weights {config['pg_rung_weight']} "
            f"-> {out}")
        if rank == 0:
            # the field before any update (the same on every rank after the trainer's broadcast)
            save_cnf_checkpoint(out / INITIAL, field, config, epoch=0)
        trainer.thermalize(args.therm)
        trainer.warmup(config["warmup"])

    metrics_path = out / "metrics.jsonl"
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        if payload is None and checkpoint.exists():
            # a fresh start over a previous run (--overwrite, or --resume after a kill before the
            # first checkpoint of an earlier --overwrite): its main checkpoint must not be resumed
            log(f"{checkpoint}: a previous run's checkpoint, removed (fresh start)")
            checkpoint.unlink()
        kept = []
        if payload is not None and metrics_path.exists() and _inside(resume_from, out):
            kept = [line for line in metrics_path.read_text().splitlines()
                    if line.strip() and (_metrics_epoch(line) or start + 1) <= start]
        metrics_path.write_text("".join(line + "\n" for line in kept))
        (out / "config.json").write_text(json.dumps(clean_json(config), indent=2) + "\n")
        info = dict(run_info(argv, world, device), fused_kernel=fused_info, md_kernels=md_info)
        write_run_info(out / "run_info.json", info, continued=payload is not None and _inside(resume_from, out))
    if distributed:
        dist.barrier()

    def save(epoch):
        nonlocal slot
        new = 1 - slot
        shard = dict(trainer.shard_state_dict(), epoch=int(epoch))
        _atomic_write(shard_path(checkpoint, rank, new), lambda tmp: torch.save(shard, tmp))
        if distributed:
            dist.barrier()
        if rank == 0:
            save_cnf_checkpoint(checkpoint, field, config, epoch=epoch, trainer=_CommittedState(trainer, new, epoch))
        if distributed:
            dist.barrier()
        slot = new

    output = metrics_path.open("a") if rank == 0 else None
    skipped = 0
    try:
        for epoch in range(start, args.epochs):
            t0 = time.perf_counter()
            lr = learning_rate(config, args.epochs, epoch)
            for group in optimizer.param_groups:
                group["lr"] = lr
            metrics = trainer.step()
            metrics = {"epoch": epoch + 1, **metrics, "lr": lr, "epoch_s": round(time.perf_counter() - t0, 4)}
            if rank == 0:
                line = json.dumps(clean_json(metrics))
                output.write(line + "\n")
                output.flush()
                if not args.quiet:
                    print(line, flush=True)
            # one non-finite chain (any rank) vetoes the update of every rank: stop after a few in a row
            skipped = 0 if metrics["optimizer_updated"] else skipped + 1
            if args.max_skipped_updates and skipped >= args.max_skipped_updates:
                raise SystemExit(f"epoch {epoch + 1}: {skipped} consecutive epochs without an optimizer update (a "
                                 f"non-finite loss, residual or gradient on some chain: see max_residual and "
                                 f"unconverged_solves in {metrics_path}); the last checkpoint is kept")
            if (epoch + 1) % args.save_every == 0 or epoch + 1 == args.epochs:
                save(epoch + 1)
    finally:
        if output is not None:
            output.close()
    return {"out": str(out), "rank": rank, "epochs": max(start, args.epochs)}


# ---- evaluation ---------------------------------------------------------------------------------
def parse_fields(spec):
    """[(name, path)] from "name=path,path,...": the name defaults to the run directory and file stem."""
    fields = []
    for item in (part.strip() for part in spec.split(",")):
        if not item:
            continue
        name, _, path = item.rpartition("=")
        path = Path(path)
        fields.append((name or f"{path.parent.name}/{path.stem}", path))
    names = [name for name, _ in fields]
    if not fields or len(set(names)) != len(names):
        raise SystemExit(f"--fields: give distinct names to the fields ({names})")
    return fields


def _write_csv(path, header, rows):
    def write(tmp):
        with open(tmp, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows([[clean_json(row.get(key)) for key in header] for row in rows])
    _atomic_write(path, write)


def _mean_err(values):
    x = torch.tensor([v for v in values if v == v], dtype=torch.float64)
    if x.numel() == 0:
        return float("nan"), float("nan")
    err = float(x.std(unbiased=True) / x.numel() ** 0.5) if x.numel() > 1 else float("nan")
    return float(x.mean()), err


def _ess_fraction(work):
    """(sum e^-W)^2 / (n sum e^-2W) of a set of works (the importance weights of the flowed move)."""
    w = -(work - work.min())
    return float(torch.exp(2 * torch.logsumexp(w, 0) - torch.logsumexp(2 * w, 0)) / work.numel())


def edge_summary(per_measurement, works, labels, measurement, ladder):
    """Pooled per-edge table of one field: acceptances (mean and error over the measurements; their
    ratio with a delete-one jackknife), and the works of the edge's chains pooled."""
    rows = []
    M = len(per_measurement)
    for k in range(len(ladder) - 1):
        flow = [m[k]["acceptance_flow"] for m in per_measurement]
        plain = [m[k]["acceptance_plain"] for m in per_measurement]
        row = {"edge": k, "c_lo": ladder[k], "c_hi": ladder[k + 1], "measurements": M}
        row["acceptance_flow"], row["acceptance_flow_err"] = _mean_err(flow)
        row["acceptance_plain"], row["acceptance_plain_err"] = _mean_err(plain)
        f, q = torch.tensor(flow, dtype=torch.float64), torch.tensor(plain, dtype=torch.float64)
        row["gain"] = float(f.mean() / q.mean())
        if M > 1:
            jk = torch.stack([(f.sum() - f[i]) / (q.sum() - q[i]) for i in range(M)])
            row["gain_err"] = float(((M - 1) / M * (jk - jk.mean()).square().sum()).sqrt())
        else:
            row["gain_err"] = float("nan")
        up, down = works["W_up"][labels == k], works["W_down"][labels == k + 1]
        for name, w in (("up", up), ("down", down)):
            row[f"W_{name}_mean"] = float(w.mean()) if w.numel() else float("nan")
            row[f"W_{name}_var"] = float(w.var(unbiased=True)) if w.numel() > 1 else float("nan")
            row[f"ess_{name}"] = _ess_fraction(w) if w.numel() else float("nan")
        rows.append(row)
    return rows


def pinn_summary(measurement, labels, xi_gauge, xi_fermion, volume, n_rungs):
    """Per rung: V Var(xi) of the joint residual (the replica's phi), of its gauge and fermion parts
    and V Cov(xi_g, xi_f), pooled over chains and measurements (unbiased), delete-one-measurement
    jackknife errors (a lower bound: consecutive measurements share chains)."""
    V = float(volume)

    def quantities(sel):
        if int(sel.sum()) < 2:
            return None
        g, f = xi_gauge[sel], xi_fermion[sel]
        cov = ((g - g.mean()) * (f - f.mean())).sum() / (g.numel() - 1)
        return {"pinn": float(V * (g + f).var(unbiased=True)), "pinn_gauge": float(V * g.var(unbiased=True)),
                "pinn_fermion": float(V * f.var(unbiased=True)), "pinn_cov": float(V * cov)}

    rows = []
    for r in range(int(n_rungs)):
        sel = labels == r
        ids = torch.unique(measurement[sel]).tolist()
        row = {"rung": r, "chains": int(sel.sum()), "measurements": len(ids)}
        value = quantities(sel)
        if value is not None:
            samples = [q for q in (quantities(sel & (measurement != i)) for i in ids) if q is not None] if len(ids) > 1 else []
            for key, v in value.items():
                row[key] = v
                x = torch.tensor([q[key] for q in samples], dtype=torch.float64)
                row[key + "_err"] = (float(((x.numel() - 1) / x.numel() * (x - x.mean()).square().sum()).sqrt())
                                     if x.numel() > 1 else float("nan"))
        rows.append(row)
    return rows


def evaluate(args, argv, device, world):
    """--phase evaluate: the fields of --fields on this run's dynamical ladder (pg.measure_fields).

    The ensemble has the training's start, --therm trajectories and --warmup REX steps, then one REX
    step before each of the --measurements measurements, but its own chains (`evaluation_seed`);
    every field is measured on the same links and phi (paired comparison). No checkpoint, no resume: a short run. Outputs (rank 0) in
    --output-dir: evaluation.json (config, fields, pooled tables, solve cost), flowed_swaps.csv
    (per field, measurement and edge), flowed_swaps_summary.csv (per field and edge, pooled),
    flowed_work_chains.csv, phi_noise_chains.csv, phi_noise.csv (per field and rung, pooled:
    `pg.phi_noise_summary`), phi_noise_gradient.csv (per field, measurement and rung).
    """
    distributed = world > 1
    rank = dist.get_rank() if distributed else 0
    out = args.output_dir
    if (out / "evaluation.json").exists() and not args.overwrite:
        raise SystemExit(f"{out} holds an evaluation: use --overwrite")
    log = (lambda *m: print(*m, flush=True)) if rank == 0 and not args.quiet else (lambda *m: None)
    geometry = Geometry(args.D, args.T, args.L, args.N)
    defect_mask = build_defect_mask(args, geometry)
    torch.manual_seed(args.seed)
    fields = []
    for name, path in parse_fields(args.fields):
        if not path.exists():
            raise SystemExit(f"--fields {name}: {path} does not exist")
        field, _, mask, payload = load_cnf_checkpoint(path, device)
        saved = payload["config"]
        if (saved.get("D"), saved.get("T"), saved.get("L")) != (args.D, args.T, args.L) or saved.get("domain") != "defect":
            raise SystemExit(f"--fields {name}: a field of {saved.get('D')}D {saved.get('T')}x{saved.get('L')} "
                             f"domain {saved.get('domain')!r}, this run {args.D}D {args.T}x{args.L} domain 'defect'")
        try:
            check_same_defect(mask, defect_mask, what=f"--fields {name}")
        except ValueError as err:
            raise SystemExit(str(err))
        fermions = saved.get("fermions") or {}
        fields.append({"name": name, "path": str(path), "field": field, "mask": mask, "epoch": payload.get("epoch"),
                       "architecture": saved.get("architecture"), "beta": saved.get("beta"),
                       "pg_loss": fermions.get("pg_loss", "joint" if fermions else "pure_gauge"),
                       "loss_beta": fermions.get("loss_beta")})
    ladder = ladder_values(args)
    C = args.batch_size
    total = C * (world if distributed else args.replicas)
    if distributed and args.replicas != world:
        raise SystemExit(f"one rung per rank: --replicas {args.replicas} on {world} ranks")
    U0, source = start_links(args, geometry, device, total, args.beta, args.kappa, 1.0)
    if distributed:
        U0 = U0[rank * C:(rank + 1) * C].clone()
    loss_tol = float(args.solver_tol if args.loss_tol is None else args.loss_tol)
    chain_seed = evaluation_seed(args.seed)  # not the training's chains (`evaluation_seed`)
    kw = dict(geometry=geometry, beta=args.beta, kappa=args.kappa, defect_mask=defect_mask, ladder=ladder,
              batch_size=C, tau=args.tau, n_steps=args.n_steps, integrator=args.integrator_levels,
              n_gauge_substeps=args.n_gauge_substeps, updates_per_replica=args.mcmc_steps,
              swap_parity=args.swap_parity, chunk_size=args.pg_chunk_size or None,
              directions_per_term=args.pg_direction_batch, loss_tol=loss_tol, seed=chain_seed, device=device, U=U0,
              field_defect_mask=fields[0]["mask"], local_action=args.pg_action == "local", **fermion_kwargs(args))
    if distributed:
        trainer = DistributedFermionCNFREXTrainer(fields[0]["field"], None, rank=rank, world_size=world, **kw)
    else:
        trainer = FermionCNFREXTrainer(fields[0]["field"], None, **kw)
    log(f"evaluate {[f['name'] for f in fields]} on ladder {ladder} x {C} chains, {geometry.lattice} SU(3), beta "
        f"{args.beta}, kappa {args.kappa}, start {source}; {args.measurements} measurements, flow steps "
        f"{args.flow_steps}, phi draws {args.phi_noise_draws}{' + gradient' if args.phi_noise_gradient else ''}")
    trainer.thermalize(args.therm)
    trainer.warmup(args.warmup)
    generator = torch.Generator(device=device).manual_seed(derived_seed(args.seed, rank, STREAM_MEASURE))
    per_field = [{"edges": [], "works": [], "phi": [], "gradient": [], "pinn": []} for _ in fields]
    info = run_info(argv, world, device)
    floors = []
    labels_all, ids, cost = [], [], {"solves": 0, "cg_iterations": 0, "seconds": 0.0, "max_residual": None}
    def write_outputs(done):
        """The pooled tables of the measurements so far, written at once (rank 0): a kill keeps them."""
        labels = torch.cat(labels_all)
        measurement = torch.cat(ids)
        R = len(ladder)
        summary = {"fields": [], "cost": cost, "measurements": done,
                   "flowed_swap": "accept min(1, exp(-(W_up[a] + W_down[b]))) averaged over all pairs (a at rung k, "
                                  "b at k + 1); plain: the identity map (REX swap) on the same pairs",
                   "phi_noise": "pg.phi_noise_summary: V-scaled variances per rung, jackknife over measurements"}
        swap_rows, swap_summary_rows, work_rows, phi_rows, phi_chain_rows, grad_rows = [], [], [], [], [], []
        pinn_rows = []
        for store, field in zip(per_field, fields):
            entry = {k: field[k] for k in ("name", "path", "epoch", "architecture", "beta", "pg_loss", "loss_beta")}
            xi = {k: torch.cat([p[k] for p in store["pinn"]]) for k in PINN_KEYS}
            entry["pinn"] = pinn_summary(measurement, labels, xi["xi_gauge"], xi["xi_fermion"], geometry.volume, R)
            pinn_rows += [dict(r, field=field["name"], c=ladder[r["rung"]]) for r in entry["pinn"]]
            if store["edges"]:
                works = {k: torch.cat([w[k] for w in store["works"]]) for k in WORK_KEYS}
                entry["edges"] = edge_summary(store["edges"], works, labels, measurement, ladder)
                for m, edges in enumerate(store["edges"]):
                    swap_rows += [dict(e, field=field["name"], measurement=m + 1, c_lo=ladder[e["edge"]],
                                       c_hi=ladder[e["edge"] + 1]) for e in edges]
                swap_summary_rows += [dict(e, field=field["name"]) for e in entry["edges"]]
                for i in range(labels.numel()):
                    work_rows.append(dict({k: float(works[k][i]) for k in WORK_KEYS}, field=field["name"],
                                          measurement=int(measurement[i]) + 1, rung=int(labels[i]),
                                          c=ladder[int(labels[i])]))
            if store["phi"]:
                phi = {k: torch.cat([p[k] for p in store["phi"]]) for k in PHI_KEYS}
                draws = store["phi"][0]["draws"]
                rows = phi_noise_summary(measurement, labels, phi["xi_gauge"], phi["xi_fermion_mean"],
                                         phi["xi_fermion_var"], draws, geometry.volume, R)
                entry["phi_noise"] = rows
                phi_rows += [dict(r, field=field["name"], c=ladder[r["rung"]], draws=draws) for r in rows]
                for i in range(labels.numel()):
                    phi_chain_rows.append(dict({k: float(phi[k][i]) for k in PHI_KEYS}, field=field["name"],
                                               measurement=int(measurement[i]) + 1, rung=int(labels[i]),
                                               c=ladder[int(labels[i])], draws=draws))
                if store["gradient"]:
                    table = []
                    for r in range(R):
                        row = {"rung": r, "c": ladder[r]}
                        for key in ("noise", "mean_sq", "gauge_sq", "total_sq"):
                            row[key], row[key + "_err"] = _mean_err([g[key][r] for g in store["gradient"]])
                        row["noise_over_total"] = row["noise"] / row["total_sq"] if row["total_sq"] else float("nan")
                        table.append(row)
                        grad_rows += [dict({k: g[k][r] for k in ("noise", "mean_sq", "gauge_sq", "total_sq", "chains")},
                                           field=field["name"], measurement=m + 1, rung=r, c=ladder[r], draws=draws)
                                      for m, g in enumerate(store["gradient"])]
                    entry["phi_noise_gradient"] = table
            summary["fields"].append(entry)
        if floors:
            floor = torch.cat(floors)
            summary["phi_floor"] = phi_floor_summary(labels, *(floor[:, FLOOR_KEYS.index(k)] for k in ("dcS", "dcS_1", "dcS_2")),
                                                     geometry.volume, R, measurement=measurement)
            summary["phi_floor_trajectories"] = args.phi_floor_trajectories
            summary["phi_floor_acceptance"] = float(floor[:, 3:5].mean())
        out.mkdir(parents=True, exist_ok=True)
        keys = ("pinn", "pinn_gauge", "pinn_fermion", "pinn_cov")
        _write_csv(out / "pinn.csv", ["field", "rung", "c", "chains", "measurements",
                                      *[k + suffix for k in keys for suffix in ("", "_err")]], pinn_rows)
        if floors:
            _write_csv(out / "phi_floor.csv", ["rung", "c", "chains", "floor", "floor_err", "var_dcS", "var_dcS_err",
                                               "floor_fraction", "floor_fraction_err"],
                       [dict(r, c=ladder[r["rung"]]) for r in summary["phi_floor"]])
        if swap_rows:
            _write_csv(out / "flowed_swaps.csv", ["field", "measurement", "edge", "c_lo", "c_hi", "n_pairs",
                                                  "acceptance_flow", "acceptance_plain", "W_up_mean", "W_up_var",
                                                  "W_down_mean", "W_down_var", "dS_up_mean", "dS_down_mean"], swap_rows)
            _write_csv(out / "flowed_swaps_summary.csv",
                       ["field", "edge", "c_lo", "c_hi", "measurements", "acceptance_flow", "acceptance_flow_err",
                        "acceptance_plain", "acceptance_plain_err", "gain", "gain_err", "W_up_mean", "W_up_var",
                        "W_down_mean", "W_down_var", "ess_up", "ess_down"], swap_summary_rows)
            _write_csv(out / "flowed_work_chains.csv", ["field", "measurement", "rung", "c", *WORK_KEYS], work_rows)
        if phi_rows:
            keys = ("var_gauge", "var_fermion", "noise", "var_marginal", "var_joint", "cov", "noise_fraction",
                    "mean_xi_fermion")
            _write_csv(out / "phi_noise.csv", ["field", "rung", "c", "chains", "measurements", "draws",
                                               *[k + suffix for k in keys for suffix in ("", "_err")]], phi_rows)
            _write_csv(out / "phi_noise_chains.csv", ["field", "measurement", "rung", "c", "draws", *PHI_KEYS],
                       phi_chain_rows)
        if grad_rows:
            _write_csv(out / "phi_noise_gradient.csv", ["field", "measurement", "rung", "c", "chains", "draws", "noise",
                                                        "mean_sq", "gauge_sq", "total_sq"], grad_rows)
        config = {"phase": "evaluate", "physics": {k: v for k, v in vars(args).items() if not isinstance(v, Path)},
                  "ladder": ladder, "start": source,
                  "chain_seed": chain_seed, "chain_seed_rule": f"derived_seed(seed, {STREAM_EVALUATE}): not the training's"}
        payload = {"config": config, **summary}
        _atomic_write(out / "evaluation.json", lambda tmp: Path(tmp).write_text(json.dumps(clean_json(payload), indent=2)
                                                                                 + "\n"))
        write_run_info(out / "run_info.json", info, continued=False)
        return summary

    start = time.perf_counter()
    # o---o---o
    # |   |   |   every field on the same links and phi
    # o---o---o
    for m in range(args.measurements):
        trainer._sweep()
        results, labels, counter = measure_fields(
            trainer, [f["field"] for f in fields], flow_steps=args.flow_steps, phi_draws=args.phi_noise_draws,
            phi_gradient=args.phi_noise_gradient, generator=generator, tol=loss_tol, chunk_size=args.pg_chunk_size or None)
        labels_all.append(labels)
        ids.append(torch.full_like(labels, m))
        if args.phi_floor_trajectories:
            floors.append(trainer.floor_sample(args.phi_floor_trajectories, generator))
        c = counter.as_dict()
        cost["solves"] += c["solves"]
        cost["cg_iterations"] += c["cg_iterations"]
        cost["seconds"] += c["seconds"]
        if c["max_residual"] is not None:
            cost["max_residual"] = c["max_residual"] if cost["max_residual"] is None else max(cost["max_residual"],
                                                                                               c["max_residual"])
        line = {"measurement": m + 1}
        for store, field, result in zip(per_field, fields, results):
            store["pinn"].append(result["pinn"])
            if "edges" in result:
                store["edges"].append(result["edges"])
                store["works"].append(result["works"])
                line[field["name"]] = [[round(e["acceptance_flow"], 4), round(e["acceptance_plain"], 4)]
                                       for e in result["edges"]]
            if "phi" in result:
                store["phi"].append(result["phi"])
                if result["phi_gradient"] is not None:
                    store["gradient"].append(result["phi_gradient"])
        log(json.dumps(clean_json(dict(line, elapsed_s=round(time.perf_counter() - start, 2)))))
        if rank == 0:
            summary = write_outputs(m + 1)
    if rank != 0:
        return {"out": str(out), "rank": rank}
    return {"out": str(out), "rank": rank, "summary": summary}


if __name__ == "__main__":
    main()
