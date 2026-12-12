"""Path Gradient (PG) training of flow fields with N_f = 2 Wilson fermions: the pseudofermion term.

The pure-gauge PG training (`neoqcd.cnf`, `neoqcd.cnf_training`, doc/cnf.md) trains a velocity
field F(U, c) on SU(3) links, dU/dc = i F_a T_a U (T_a = lambda_a / 2), on a persistent REX
ensemble. Per chain the residual is

    xi = [d_c S + F . grad S - div_Haar F] / V,        F . grad S = Re <grad_U S, i F U>,

and the PG loss is Re <grad_U xi_frozen, i F_theta U> (parameters frozen inside xi, links
differentiated; `cnf.path_gradient_loss`). With dynamical fermions the action of a replica is the
joint S(U, phi; c) = S_g(U; beta, c) + S_pf(U, phi), S_pf = phi^dagger M^-1 phi, M = D_hat^dagger
D_hat (`pseudofermion.TwoFlavourWilson`, even-odd). The defect parameter c enters S_g only, so
d_c S and div F are the pure-gauge ones; the only new piece is the pseudofermion term with the
replica's own phi HELD FIXED (the convention of the fermionic SNF, `snf_layers`):

    xi_f = F . grad S_pf / V = s / V,     s = -X^dagger (d_F M) X,     X = M^-1 phi,

where d_F is the derivative along the tangent V = i F U (the hopping term is linear in the links,
boundary phase included, so (d_F D_hat) x is D_hat's hopping with the links replaced by V: no jvp).
With M = D_hat^dagger D_hat, s = -2 Re[(D_hat X)^dagger (d_F D_hat) X].

Its link gradient (the Hessian-vector product of S_pf along the flow; the loss is linear in xi, so
the gauge and fermion parts add) for any direction W:

    d_W s = [-X^dagger (d_W d_F M) X]_(X fixed)  +  2 Re[X^dagger (d_W M) Y],   Y = M^-1 (d_F M) X.

Proof: dX = -M^-1 (d_W M) X, and A = d_F M is hermitian, so the X-variation of -X^dagger A X is
-2 Re[X^dagger A dX] = 2 Re[(M^-1 A X)^dagger (d_W M) X]. Both terms are autograd at fixed fields
(no backpropagation through the solver): the first is autograd of s with X a constant (through the
sparse operator AND through the dependence of V = i F(U) U on the links, i.e. the frozen field), the
second autograd of 2 Re[(D_hat X)^dagger (D_hat Y)] with X, Y constants. Cost: two CG solves per
chain (X and Y) and a few operator applications. (d_F M) X = (d_F D_hat)^dagger D_hat X
+ D_hat^dagger (d_F D_hat) X with (d_F D_hat)^dagger = gamma_5 (d_F D_hat) gamma_5.

The gradient G is PyTorch's Wirtinger gradient of the unconstrained expression (dxi = Re sum
conj(G) dU, the convention of `cnf._residual_and_gradient`); only its contraction with tangent
vectors i H U is meaningful. Because s is computed as the exact directional derivative of S_pf in
the space of complex matrices (D_hat^dagger = gamma_5 D_hat gamma_5 for any complex links), xi_f and
G equal those of the dense phi^dagger (D_hat^dagger D_hat)^-1 phi with the same extension (unit tests).

Solves: Y is solved with `solver.cg` directly (not `fermion._solve`, which takes phi as its
right-hand side and overwrites the cached X); X is solved afresh from zero (the term's cached X is
the last solution of the trajectory, generally at other links), both at `tol` (default the term's
`solver_tol`: a gradient, like the MD force). After each solve the true relative residual is
checked against `pseudofermion.convergence_limit(tol)` with the term's `on_unconverged` policy
("raise" default, "warn" once per kind, "ignore" counts), as every solve of the package; a sample
with non-finite links or phi ends with a non-finite residual and is named by the check. The solves
are counted in a `LossSolveCounter`, not in the term's `stats` (the drivers split trajectory and
loss costs).

Supported terms (exact type): `TwoFlavourWilson` and `ParametricTwoFlavourWilson` even-odd (the
`QCDAction` default), and on the fast path (`QCDAction(..., fast=True)`) `fast.FastTwoFlavourWilson`
and `ParametricFastTwoFlavourWilson`: the same formulas on half-lattice fields with
`fast.HalfLatticeWilson` (the term's colour product; autograd through its gathered links) and the
term's solver (`lean_cg`, or `mixed_precision_cg` with precision "mixed", converging to the same
tolerance); equal to the reference to the solver tolerance (unit tests). The fused-kernel terms
(`QCDAction(..., fast=True, kernel=..., md_kernels=...)`: `fused.FusedTwoFlavourWilson`,
`fused_hmc.FusedForceTwoFlavourWilson`, `action.ParametricFusedTwoFlavourWilson`) are accepted as fast
terms: their kernels serve the trajectory (opt-in fast sampler of the trainers, `fused_hmc.FusedHMC`
with "update"), while the PG term itself runs on the fast torch operator with the term's settings, so
at equal links and phi it equals the fast term's bitwise (unit tests); the sampler agrees with the
fast and reference ones to the solver tolerance (same accept and swap decisions). Anything else
(staggered, Hasenbusch, clover, DD-HMC, subclasses) raises TypeError.

Joint loss (`fermion_path_gradient_loss`): the pure-gauge `cnf.path_gradient_loss` with the gauge
action of the ladder, unchanged, plus Re <grad_U xi_f, i F_theta U> (the loss is linear in xi):
xi_f and its gradient at frozen field parameters, the live field only in the tangent, so the
parameter gradient is that of the pure-gauge construction applied to the joint action. d_c S comes
from `defect_ladder_action` (the pure-gauge `ladder_action`), never from `QCDAction`, whose
parameters are constants (a jvp through it is silently zero; unit test). At kappa = 0 the fermion
term vanishes identically and the joint loss is the pure-gauge loss with the same gauge action,
bitwise: a check of the plumbing, blind to the fermion formulas (those are checked against dense
autograd).

Options of the trainers inherited from the pure-gauge ones (`loss_actions`, `RungWeights`): the
gauge part of the residual on the field's patch (`DefectLocalAction`, exact for the gauge part:
S_pf has no defect and its solves stay on the whole lattice), the fermionic loss contracted on the
generator coordinates chunk by chunk, rung weights "uniform" | "lambda".

Quenched-loss baseline (`quenched_path_gradient_loss`, `QuenchedModelAction`): the same field and
dynamical ensemble, the loss without the fermion term (pure-gauge PG on S_g(U; beta, c) + S_g(U;
beta_loss - beta, 1)), the dynamical residual still measured (one X solve per chain).

Measurements, off the training path (`measure_fields`; main_pg_fermions.py --phase evaluate): the
PINN variance by rung; flowed swaps at fixed phi (`flowed_works`: W of the joint map (T(U), phi),
the acceptance of a swap that flows both configurations); the phi noise of xi_f at fixed U
(`phi_noise_sample`, `phi_noise_summary`: options (a) and (c) differ by it); the field-independent
floor Var_phi(E[d_c S | phi]) / V of the PINN variance of option (a) (`phi_floor_sample`, two
replicas of fixed-phi HMC). doc/fermions.md section 5d.
"""

import contextlib
import functools
import math
import time
import warnings
from types import SimpleNamespace

import torch
import torch.distributed as dist

from neoqcd.fermions._gauge import SUN_identity, is_uniform, mean_plaquette, plaquette_fields
from neoqcd.fermions._gauge_cnf import (
    DefectLocalAction,
    ParallelTempering,
    PTConfig,
    RungWeights,
    integrate_flow,
    ladder_action,
    lie_tangent,
    path_gradient_loss,
    path_gradient_xi,
    su3_generators,
)
from neoqcd.fermions.action import (
    ParametricFastTwoFlavourWilson,
    ParametricFusedTwoFlavourWilson,
    ParametricTwoFlavourWilson,
    QCDAction,
)
from neoqcd.fermions.algebra import unitarize
from neoqcd.fermions.dirac import WilsonDirac
from neoqcd.fermions.fast import FastTwoFlavourWilson, HalfLatticeWilson, lean_cg, mixed_precision_cg, to_half
from neoqcd.fermions.fused import FusedTwoFlavourWilson
from neoqcd.fermions.fused_hmc import FusedForceTwoFlavourWilson
from neoqcd.fermions.pseudofermion import (
    ON_UNCONVERGED,
    TwoFlavourWilson,
    UnconvergedSolveWarning,
    convergence_limit,
)
from neoqcd.fermions.hmc import random_momenta
from neoqcd.fermions.rex import (
    STREAM_RUN,
    STREAM_SWAP,
    FermionREX,
    FermionREXTarget,
    GlobalRNGStream,
    defect_action,
    derived_seed,
    distributed_rex_step,
)
from neoqcd.fermions.solver import cg

__all__ = ["LossSolveCounter", "pseudofermion_pg_term", "pg_fermion_kind", "hermitian_tangent",
           "defect_ladder_action", "check_same_defect", "fermion_path_gradient_loss", "frozen_parameters",
           "FERMION_TERM", "TrajectorySolveWatch", "FermionCNFREXTrainer", "DistributedFermionCNFREXTrainer",
           "field_patch", "QuenchedModelAction", "loss_actions", "fermion_residual", "quenched_path_gradient_loss",
           "draw_pseudofermions", "pseudofermion_action", "flowed_works", "flowed_swap_summary", "phi_noise_sample",
           "phi_noise_summary", "measure_fields", "PG_LOSSES", "WORK_KEYS", "PHI_KEYS", "PINN_KEYS", "FLOOR_KEYS",
           "fixed_phi_trajectory", "phi_floor_sample", "phi_floor_summary"]

# The fermion contribution of the residual: S_pf of the joint action with the replica's phi held fixed.
FERMION_TERM = "joint_pseudofermion"
# The loss of the trainers: the joint PG loss, or the quenched baseline (`quenched_path_gradient_loss`).
PG_LOSSES = ("joint", "quenched")


# ---- bookkeeping ------------------------------------------------------------------------------
def _nan_max(a, b):
    """max of two floats or None, NaN-sticky (as `main_snf_fermions.nan_max`)."""
    if a is None:
        return b
    if b is None:
        return a
    if a != a or b != b:
        return float("nan")
    return max(a, b)


class LossSolveCounter:
    """Solves of the PG loss (kept apart from the fermion term's `stats`, which count the HMC).

    Attributes: `solves`, `cg_iterations` (sum over solves of the largest per-sample count: the
    batch costs as its slowest sample), `cg_loop_iterations` (operator applications actually
    performed, fast path; equal to cg_iterations on the reference path), `max_residual` (largest
    true relative residual, NaN-sticky; None before any solve), `unconverged_solves` (solves with a
    sample above `convergence_limit(tol)`), `seconds` (wall time of the pseudofermion term).
    `reset()` zeroes them; the "warn once per kind" memory survives a reset.
    """

    def __init__(self):
        self._warned = set()
        self.reset()

    def reset(self):
        self.solves = 0
        self.cg_iterations = 0
        self.cg_loop_iterations = 0
        self.max_residual = None
        self.unconverged_solves = 0
        self.seconds = 0.0

    def as_dict(self):
        return {"solves": self.solves, "cg_iterations": self.cg_iterations,
                "cg_loop_iterations": self.cg_loop_iterations, "max_residual": self.max_residual,
                "unconverged_solves": self.unconverged_solves, "seconds": self.seconds}

    def record(self, result, tol, kind, policy, max_iter, owner="pseudofermion_pg_term", loop_iterations=None):
        """Book-keeping of one solve and the convergence policy of `TwoFlavourWilson._check_converged`."""
        it = result.iterations
        self.solves += 1
        self.cg_iterations += int(it.max().item()) if it.numel() else 0
        self.cg_loop_iterations += int(it.max().item()) if loop_iterations is None else int(loop_iterations)
        res = result.residual.detach()
        if res.numel():
            self.max_residual = _nan_max(self.max_residual, float(res.to(torch.float64).max().item()))
        limit = convergence_limit(float(tol), res.dtype)
        bad = ~(res <= limit)  # NaN counts as unconverged
        if not bool(bad.any()):
            return
        self.unconverged_solves += 1
        if policy == "ignore":
            return
        samples = bad.nonzero().flatten().tolist()
        worst = float(res[bad].nan_to_num(nan=float("inf")).max().item())
        its = it[bad].tolist()
        msg = (f"{owner} {kind}: CG not converged, relative residual {worst:.3e} > {limit:.1e} "
               f"(tol {float(tol):.1e} x slack 10, eps floor 1e3 eps) for sample(s) {samples}, "
               f"iterations {its}, max_iter {max_iter}")
        if policy == "raise":
            raise RuntimeError(msg)
        if kind not in self._warned:
            self._warned.add(kind)
            warnings.warn(msg, UnconvergedSolveWarning, stacklevel=4)


# ---- dispatch ---------------------------------------------------------------------------------
_REFERENCE_TERMS = (TwoFlavourWilson, ParametricTwoFlavourWilson)
_FAST_TERMS = (FastTwoFlavourWilson, ParametricFastTwoFlavourWilson)
# The fused-kernel terms (`QCDAction(..., fast=True, kernel=...)`, the sampler of main_pg_fermions.py
# --kernel): the action, heat bath and phi of the fast term, the hop / force / CG through kernels. Their
# kernels serve the trajectory only; the PG term runs on the fast torch operator (`_FastOps`: autograd
# through the links, the term's colour product, precision and solver settings), so at equal links and
# phi it is the fast term's, bitwise.
_FUSED_TERMS = (FusedTwoFlavourWilson, FusedForceTwoFlavourWilson, ParametricFusedTwoFlavourWilson)


def pg_fermion_kind(fermion):
    """"wilson" (reference even-odd terms) or "wilson_fast" (`fast.FastTwoFlavourWilson`, its
    parametric variant and the fused-kernel terms of `_FUSED_TERMS`, whose PG term is the fast one), by
    exact type; TypeError for any other term (staggered, Hasenbusch, clover, DD-HMC, subclasses) and
    ValueError for the full-lattice reference term."""
    if type(fermion) in _REFERENCE_TERMS:
        if not fermion.even_odd:
            raise ValueError("the PG pseudofermion term is even-odd only (TwoFlavourWilson(even_odd=True), the "
                             "QCDAction default)")
        return "wilson"
    if type(fermion) in _FAST_TERMS + _FUSED_TERMS:
        return "wilson_fast"
    names = ", ".join(c.__name__ for c in _REFERENCE_TERMS + _FAST_TERMS + _FUSED_TERMS)
    raise TypeError(f"unsupported fermion term {type(fermion).__name__}: the PG pseudofermion term handles "
                    f"{names} (N_f = 2 Wilson, even-odd)")


# ---- operators --------------------------------------------------------------------------------
class _ReferenceOps:
    """D_hat, D_hat^dagger, gamma_5 and d_V D_hat on full-lattice even fields (dirac.py operators),
    CG of `solver.cg` (per-sample convergence)."""

    def __init__(self, U, kappa, geometry, time_sign, fermion=None):
        self.geometry, self.kappa, self.time_sign = geometry, kappa, time_sign
        self.w = WilsonDirac(U, kappa, geometry, time_sign)
        self.eo = self.w.even_odd()

    def field(self, phi):
        return phi

    def apply(self, x):
        return self.eo.apply(x)

    def apply_dagger(self, x):
        return self.eo.apply_dagger(x)

    def gamma5(self, x):
        return self.eo.gamma5(x)

    def tangent(self, V):
        """d_V D_hat x = -kappa^2 even[H(V) H(U) x + H(U) H(V) x], x even (H linear in the links)."""
        wV = WilsonDirac(V, self.kappa, self.geometry, self.time_sign)
        w, eo = self.w, self.eo

        def apply(x):
            x = eo.even(x)
            k2 = w._kappa_view(x) ** 2
            return -k2 * eo.even(wV.hopping(w.hopping(x)) + w.hopping(wV.hopping(x)))
        return apply

    def solve(self, b, tol, max_iter):
        return cg(self.eo.normal, b, tol=tol, max_iter=max_iter), None


class _FastOps(_ReferenceOps):
    """The same on half-lattice even fields (`fast.HalfLatticeWilson`: the term's colour product), with
    the term's solver (`lean_cg`, or `mixed_precision_cg` with precision "mixed")."""

    def __init__(self, U, kappa, geometry, time_sign, fermion=None):
        self.geometry, self.kappa, self.time_sign = geometry, kappa, time_sign
        self.fermion = fermion
        self.colour_product = fermion.colour_product
        self.op = HalfLatticeWilson(U, kappa, geometry, time_sign, colour_product=self.colour_product)

    def field(self, phi):
        return to_half(phi, self.geometry, 0)

    def apply(self, x):
        return self.op.apply(x)

    def apply_dagger(self, x):
        return self.op.apply(x, dagger=True)

    def gamma5(self, x):
        return self.op.gamma5(x)

    def tangent(self, V):
        """d_V D_hat x = -kappa^2 [H_eo(V) H_oe(U) + H_eo(U) H_oe(V)] x on half fields."""
        opV = HalfLatticeWilson(V, self.kappa, self.geometry, self.time_sign, colour_product=self.colour_product)
        op = self.op

        def apply(x):
            return -op._k2 * (opV.hop(op.hop(x, 1), 0) + op.hop(opV.hop(x, 1), 0))
        return apply

    def solve(self, b, tol, max_iter):
        f, info = self.fermion, {}
        if f.precision == "double":
            res = lean_cg(self.op.normal, b, tol=tol, max_iter=max_iter, check_every=f.check_every, info=info)
        else:
            if getattr(self, "_low", None) is None:
                self._low = self.op.to(torch.complex64)
            res = mixed_precision_cg(self.op, self._low, b, tol=tol, inner_tol=f.inner_tol, max_outer=f.max_outer,
                                     max_iter=max_iter, check_every=f.check_every, info=info)
        return res, info["loop_iterations"]


_OPS = {"wilson": _ReferenceOps, "wilson_fast": _FastOps}


def _rdot(a, b):
    """Per-sample Re <a, b> = Re sum conj(a) b, shape (B,)."""
    return (a.conj() * b).real.reshape(a.shape[0], -1).sum(1)


def hermitian_tangent(H):
    """The tangent field U -> i H U of a fixed hermitian (traceless) field H, shape like U."""
    return lambda U: 1j * torch.matmul(H.to(U.dtype), U)


@contextlib.contextmanager
def _timed(counter):
    start = time.perf_counter()
    try:
        yield
    finally:
        if counter is not None:
            counter.seconds += time.perf_counter() - start


def pseudofermion_pg_term(U, fermion, velocity, *, phi=None, kappa=None, volume=None, tol=None, max_iter=None,
                          on_unconverged=None, counter=None, gradient=True):
    """xi_f = F . grad S_pf / V per chain and its link gradient (module doc), with two solves
    (one with gradient=False: xi_f and S_pf only, no Y solve, no autograd; "gradient" is then None).

    Args:
        U: links (B, D, lattice, N, N) (not modified; differentiated on a detached copy).
        fermion: `TwoFlavourWilson` / `ParametricTwoFlavourWilson` (even-odd) or the fast
            `FastTwoFlavourWilson` / `ParametricFastTwoFlavourWilson` (half-lattice operator with the
            term's colour product, lean or mixed-precision CG as the term's `precision`; also the
            fused-kernel terms, treated as the fast term), with phi set; its kappa, time_sign, geometry, solver_tol, max_iter and on_unconverged are the
            defaults.
        velocity: a callable U -> tangent field i F(U) U (e.g. the frozen flow field; it is
            differentiated through), or a hermitian (B, D, lattice, N, N) field H held fixed
            (tangent i H U).
        phi, kappa: override the term's phi (full-lattice, even sites) and kappa (float or (B,)),
            e.g. for a slice of the batch.
        volume: V of xi (default the number of sites, as `cnf.path_gradient_loss`).
        tol, max_iter, on_unconverged: of both solves (defaults: the term's solver_tol, max_iter,
            on_unconverged).
        counter: a `LossSolveCounter` to accumulate into (default a new one).
    Returns a dict:
        xi (B,) float (detached), gradient (like U, complex; Wirtinger, divided by V), S_pf (B,)
        = Re phi^dagger X (the action at U, free from the X solve), counter.
    """
    Ops = _OPS[pg_fermion_kind(fermion)]
    if counter is None:
        counter = LossSolveCounter()
    geometry = fermion.geometry
    phi = fermion.phi if phi is None else phi
    if phi is None:
        raise RuntimeError("the pseudofermion field is not set: the PG term needs the phi of the last trajectory")
    kappa = fermion.kappa if kappa is None else kappa
    tol = float(fermion.solver_tol if tol is None else tol)
    max_iter = int(fermion.max_iter if max_iter is None else max_iter)
    policy = getattr(fermion, "on_unconverged", "raise") if on_unconverged is None else on_unconverged
    if policy not in ON_UNCONVERGED:
        raise ValueError(f"on_unconverged must be one of {ON_UNCONVERGED}, got {policy!r}")
    if volume is None:
        volume = geometry.volume
    volume = int(volume)
    tangent_of = velocity if callable(velocity) else hermitian_tangent(velocity)
    if phi.shape[0] != U.shape[0]:
        raise ValueError(f"phi holds {phi.shape[0]} fields, U {U.shape[0]} configurations")

    with _timed(counter):
        U0 = U.detach()
        ops = Ops(U0, kappa, geometry, fermion.time_sign, fermion)
        phi = ops.field(phi)
        X_res, loops = ops.solve(phi, tol, max_iter)
        counter.record(X_res, tol, "pg_X", policy, max_iter, loop_iterations=loops)
        X = X_res.x
        S_pf = _rdot(phi, X)
        if not gradient:
            V = tangent_of(U0).detach()
            if V.shape != U.shape:
                raise ValueError(f"the velocity must return a tangent of shape {tuple(U.shape)}, got {tuple(V.shape)}")
            s = -2.0 * _rdot(ops.apply(X), ops.tangent(V)(X))
            return {"xi": s.detach() / volume, "gradient": None, "S_pf": S_pf.detach(), "counter": counter}
        with torch.enable_grad():
            Ug = U0.clone().requires_grad_(True)
            V = tangent_of(Ug)
            if V.shape != U.shape:
                raise ValueError(f"the velocity must return a tangent of shape {tuple(U.shape)}, got {tuple(V.shape)}")
            g_ops = Ops(Ug, kappa, geometry, fermion.time_sign, fermion)
            dD = g_ops.tangent(V)
            DX = g_ops.apply(X)
            dDX = dD(X)
            s = -2.0 * _rdot(DX, dDX)
            with torch.no_grad():  # (d_V M) X = gamma_5 (d_V D_hat) gamma_5 D_hat X + D_hat^dagger (d_V D_hat) X
                rhs = ops.gamma5(dD(ops.gamma5(DX))) + ops.apply_dagger(dDX)
                rhs = rhs.detach()
            Y_res, loops = ops.solve(rhs, tol, max_iter)
            counter.record(Y_res, tol, "pg_Y", policy, max_iter, loop_iterations=loops)
            t2 = 2.0 * _rdot(DX, g_ops.apply(Y_res.x.detach()))
            (gradient,) = torch.autograd.grad((s + t2).sum(), Ug)
    return {"xi": s.detach() / volume, "gradient": gradient / volume, "S_pf": S_pf.detach(), "counter": counter}


# ---- the joint loss ---------------------------------------------------------------------------
@contextlib.contextmanager
def frozen_parameters(model):
    """Parameters of `model` without requires_grad inside the block (as `cnf._frozen_parameters`)."""
    flags = [(p, p.requires_grad) for p in model.parameters()]
    for p, _ in flags:
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p, flag in flags:
            p.requires_grad_(flag)


def defect_ladder_action(geometry, beta, defect_mask):
    """The gauge action S_g(U; beta, c) of the bc ladder as a function (U, c) -> (B,), differentiable
    in c: the pure-gauge `cnf_training.ladder_action` (domain "defect").

    d_c S of the PG residual must come from here: `QCDAction` stores its parameters as floats or
    detached tensors (`action._as_parameter`), so a derivative in c through it does not exist. The
    value equals `QCDAction.gauge_action(U, c)` (unit test).
    """
    pars = SimpleNamespace(D=int(geometry.D), N=int(geometry.N))
    return functools.partial(ladder_action, pars, "defect", float(beta), defect_mask, int(geometry.volume))


def check_same_defect(field_mask, action_mask, what="defect"):
    """ValueError unless two (2, D, lattice) defect masks agree link by link (the field's patch and
    the action's mask are built separately: `cnf_io.build_cnf` and the fermion drivers)."""
    a = torch.as_tensor(field_mask).detach().to("cpu", torch.float64)
    b = torch.as_tensor(action_mask).detach().to("cpu", torch.float64)
    if a.shape != b.shape:
        raise ValueError(f"{what}: the field's defect mask has shape {tuple(a.shape)}, the action's {tuple(b.shape)}")
    differ = int((a != b).any(dim=0).sum())
    if differ:
        raise ValueError(f"{what}: the field's defect mask and the action's differ on {differ} links "
                         f"(field {int(a[1].sum())} defect links, action {int(b[1].sum())})")


def _slice_kappa(kappa, sl, B):
    if torch.is_tensor(kappa) and kappa.dim() == 1 and kappa.numel() == B and B > 1:
        return kappa[sl]
    return kappa


def _pinn(xi, t, volume):
    """V Var(xi | t) within groups of equal t (`cnf._pinn`), 0-dim."""
    groups = torch.unique(t.detach())
    total, count = xi.new_zeros(()), 0
    for value in groups:
        sample = xi[t.detach() == value]
        if sample.numel() > 1:
            total = total + sample.var(unbiased=False) * sample.numel()
            count += sample.numel()
    return volume * total / max(count, 1)


def _fermion_loss(field, fermion, U, t, phi, *, volume, chunk_size=None, tol=None, max_iter=None, on_unconverged=None,
                  counter=None):
    """(loss_f, xi_f, S_pf), (B,) each: the fermionic loss Re <grad_U xi_f, i F_theta U> (differentiable
    in the live field's parameters), xi_f and S_pf at fixed phi, chunk by chunk (two solves each)."""
    B = U.shape[0]
    size = B if chunk_size is None else int(chunk_size)
    generators = su3_generators(dtype=U.dtype, device=U.device)
    xis, spfs, losses = [], [], []
    for begin in range(0, B, size):
        sl = slice(begin, begin + size)
        Uc, tc = U[sl].detach(), t[sl]
        tangent = lambda value, tc=tc: lie_tangent(value, field.drift(value, tc))
        with frozen_parameters(field):
            part = pseudofermion_pg_term(Uc, fermion, tangent, phi=phi[sl], kappa=_slice_kappa(fermion.kappa, sl, B),
                                         volume=volume, tol=tol, max_iter=max_iter,
                                         on_unconverged=on_unconverged, counter=counter)
        # The live field contracted on the generator coordinates, chunk by chunk (as the pure-gauge
        # loss since 9c5d708): Re sum conj(G) i F_a T_a U = sum_a F_a g_a, g_a = -Im tr(T_a U G^dagger),
        # so no lattice-sized velocity of the whole batch (nor its graph) is built.
        coeff = field.drift(Uc, tc)
        with torch.no_grad():
            W = torch.matmul(Uc, part["gradient"].conj().transpose(-1, -2))
            g = -torch.einsum("aij,...ji->...a", generators, W).imag.to(coeff.dtype)
        losses.append((coeff * g).flatten(1).sum(1))
        xis.append(part["xi"])
        spfs.append(part["S_pf"])
    return torch.cat(losses), torch.cat(xis), torch.cat(spfs)


def fermion_path_gradient_loss(field, action_fn, fermion, U, t, *, volume=None, chunk_size=None,
                               directions_per_term=1, tol=None, max_iter=None, on_unconverged=None,
                               counter=None):
    """PG loss of the joint action S_g(U; c) + S_pf(U, phi) per chain (module doc).

    loss = [unchanged pure-gauge `cnf.path_gradient_loss(field, action_fn, U, t)`]
           + Re <grad_U xi_f, lie_tangent(U, field.drift(U, t))>,
    the second with xi_f from `pseudofermion_pg_term` at frozen field parameters (links
    differentiated, also through the frozen field) and the live field in the tangent, so the
    parameter gradient reaches the live field only. `action_fn(U, c)` is the gauge action of the
    ladder (`defect_ladder_action`, or its patch-local `DefectLocalAction`: same xi and gradients on
    the field's links); `fermion` holds the phi of each chain (the phi of its last trajectory: S_pf
    does not depend on c). `chunk_size` splits the chains (memory only); the fermionic loss is
    contracted on the generator coordinates chunk by chunk, as the pure-gauge one.

    Returns a dict: loss (B,) (differentiable in the field parameters), loss_gauge, loss_fermion,
    xi = xi_gauge + xi_fermion, xi_gauge, xi_fermion (B,) detached, S_pf (B,) (= Re phi^dagger X at
    U: <S_pf>/n = 1 in equilibrium), pinn (V Var(xi | t) of the total), F_norm (of the pure-gauge
    loss), solves (`LossSolveCounter.as_dict()` of the fermion part), gauge_seconds.
    """
    pg_fermion_kind(fermion)
    if volume is None:
        volume = fermion.geometry.volume
    volume = int(volume)
    t = torch.as_tensor(t, dtype=U.real.dtype, device=U.device).reshape(-1)
    if t.numel() == 1:
        t = t.expand(U.shape[0]).clone()
    if t.numel() != U.shape[0]:
        raise ValueError(f"t must be scalar or have one value per chain ({U.shape[0]})")
    counter = LossSolveCounter() if counter is None else counter
    start = time.perf_counter()
    gauge = path_gradient_loss(field, action_fn, U, t, volume=volume, chunk_size=chunk_size,
                               directions_per_term=directions_per_term)
    gauge_seconds = time.perf_counter() - start
    phi = fermion.phi
    if phi is None:
        raise RuntimeError("the pseudofermion field is not set: the PG term needs the phi of the last trajectory")
    loss_f, xi_f, S_pf = _fermion_loss(field, fermion, U, t, phi, volume=volume, chunk_size=chunk_size, tol=tol,
                                       max_iter=max_iter, on_unconverged=on_unconverged, counter=counter)
    xi_g = gauge["xi"]
    xi = xi_g + xi_f
    return {
        "loss": gauge["loss"] + loss_f,
        "loss_gauge": gauge["loss"].detach(),
        "loss_fermion": loss_f.detach(),
        "xi": xi,
        "xi_gauge": xi_g,
        "xi_fermion": xi_f,
        "S_pf": S_pf,
        "pinn": _pinn(xi, t, volume),
        "F_norm": gauge["F_norm"],
        "solves": counter.as_dict(),
        "gauge_seconds": gauge_seconds,
    }


# ---- the gauge actions of the loss: patch-local, quenched model -------------------------------
def field_patch(field):
    """(defect, buffer) of a field that acts on a defect patch (`cnf.DefectCloverChairDrift`,
    `cnf_adapters.DefectHyperSmearingDrift`, `DefectResidualDrift`), else None."""
    defect, buffer = getattr(field, "defect", None), getattr(field, "buffer", None)
    if defect is None or buffer is None:
        return None
    return defect, int(buffer)


class QuenchedModelAction:
    """S_g(U; beta, c) + S_g(U; beta_loss - beta, c = 1): the quenched model of the joint action.

    The leading effect of det M(U) is a shift of the bulk coupling, -log det M(U) ~ const + S_g(U;
    dbeta, 1) (hopping expansion: every plaquette, the defect ones included, because the fermions do
    not see the defect); dbeta = beta_loss - beta with beta_loss the quenched coupling of the
    dynamical plaquette. So the bulk is at beta_loss while the defect switches off only the bare
    beta: the shift is evaluated at c = 1 (every weight 1) and adds nothing to d_c S. (Scaling the
    whole ladder action to beta_loss, S_g(U; beta_loss, c), would also scale the defect by
    beta_loss / beta, which the dynamical ensemble does not do.)
    `action`, `shift`: callables (U, c) -> (B,) of one kind (whole lattice or patch-local), at beta
    and at dbeta.
    """

    def __init__(self, action, shift, beta_shift):
        self.action, self.shift, self.beta_shift = action, shift, float(beta_shift)

    def __call__(self, configs, parameter):
        return self.action(configs, parameter) + self.shift(configs, 1.0)


def loss_actions(field, geometry, beta, defect_mask, *, local=True, loss_beta=None, device="cpu"):
    """The gauge actions of a trainer: SimpleNamespace(full, action, loss_action, local, beta_shift).

    full: `defect_ladder_action` (whole lattice; the flowed-swap works). action: the gauge action of
    the PG residual (joint loss, metrics, measurements): `DefectLocalAction` (pure gauge, 9c5d708:
    the plaquettes that hold a defect link or a link of the field's patch, differing from the
    whole-lattice action by a term independent of c and of the patch links, hence the same d_c S,
    F . grad S and link gradient on the patch) when `local` and the field acts on a patch, else
    `full`. loss_action: the action of the quenched loss, `action` itself for loss_beta None or
    beta, else `QuenchedModelAction` with dbeta = loss_beta - beta, of the same kind as `action`.
    The fermionic term is unaffected: S_pf has no defect and its two solves are on the whole lattice.
    """
    full = defect_ladder_action(geometry, beta, defect_mask)
    mask = torch.as_tensor(defect_mask, dtype=torch.float64).to(device)
    patch = field_patch(field) if local else None
    pars = SimpleNamespace(D=int(geometry.D), N=int(geometry.N))
    if patch is not None:
        action = DefectLocalAction(pars, float(beta), mask, patch[0], patch[1], device)
    else:
        action = full
    shift = 0.0 if loss_beta is None else float(loss_beta) - float(beta)
    if not math.isfinite(shift):
        raise ValueError(f"loss_beta must be finite, got {loss_beta!r}")
    loss_action = action
    if shift != 0.0:
        if patch is not None:
            shifted = DefectLocalAction(pars, shift, mask, patch[0], patch[1], device)
        else:
            shifted = defect_ladder_action(geometry, shift, defect_mask)
        loss_action = QuenchedModelAction(action, shifted, shift)
    return SimpleNamespace(full=full, action=action, loss_action=loss_action, local=patch is not None,
                           beta_shift=shift)


def _solve_settings(fermion, tol, max_iter, on_unconverged):
    tol = float(fermion.solver_tol if tol is None else tol)
    max_iter = int(fermion.max_iter if max_iter is None else max_iter)
    policy = getattr(fermion, "on_unconverged", "raise") if on_unconverged is None else on_unconverged
    if policy not in ON_UNCONVERGED:
        raise ValueError(f"on_unconverged must be one of {ON_UNCONVERGED}, got {policy!r}")
    return tol, max_iter, policy


def fermion_residual(field, fermion, U, t, *, phi=None, volume=None, chunk_size=None, tol=None, max_iter=None,
                     on_unconverged=None, counter=None):
    """(xi_f, S_pf), (B,) each, detached: xi_f = F . grad S_pf / V at fixed phi (default the term's)
    with the field frozen, one solve per chunk (`pseudofermion_pg_term(..., gradient=False)`)."""
    pg_fermion_kind(fermion)
    phi = fermion.phi if phi is None else phi
    if phi is None:
        raise RuntimeError("the pseudofermion field is not set")
    volume = int(fermion.geometry.volume if volume is None else volume)
    t = torch.as_tensor(t, dtype=U.real.dtype, device=U.device).reshape(-1).expand(U.shape[0])
    B = U.shape[0]
    size = B if chunk_size is None else int(chunk_size)
    xis, spfs = [], []
    with frozen_parameters(field):
        for begin in range(0, B, size):
            sl = slice(begin, begin + size)
            tangent = lambda value, tc=t[sl]: lie_tangent(value, field.drift(value, tc))
            part = pseudofermion_pg_term(U[sl].detach(), fermion, tangent, phi=phi[sl],
                                         kappa=_slice_kappa(fermion.kappa, sl, B), volume=volume, tol=tol,
                                         max_iter=max_iter, on_unconverged=on_unconverged, counter=counter,
                                         gradient=False)
            xis.append(part["xi"])
            spfs.append(part["S_pf"])
    return torch.cat(xis), torch.cat(spfs)


def quenched_path_gradient_loss(field, loss_action, action_fn, fermion, U, t, *, volume=None, chunk_size=None,
                                directions_per_term=1, tol=None, max_iter=None, on_unconverged=None, counter=None):
    """The quenched-loss baseline: the pure-gauge PG loss of `loss_action` alone, the dynamical residual
    measured beside it.

    loss = `cnf.path_gradient_loss(field, loss_action, U, t)` (no fermionic term: no Y solve, no
    Hessian-vector product), xi_loss its residual. The dynamical residual xi = xi_gauge + xi_fermion
    (what the joint loss trains, and what a flowed swap at fixed phi sees) is still measured, so the
    two loss modes are compared on the same metric: xi_gauge with `action_fn` (the bare-beta ladder
    action: xi_loss itself when loss_action is action_fn, else `cnf.path_gradient_xi`), xi_fermion
    from `fermion_residual` (one X solve per chain, at the phi of the chain's last trajectory).
    Returns the keys of `fermion_path_gradient_loss` (loss_fermion zero) plus xi_loss, pinn_loss.
    """
    pg_fermion_kind(fermion)
    volume = int(fermion.geometry.volume if volume is None else volume)
    t = torch.as_tensor(t, dtype=U.real.dtype, device=U.device).reshape(-1)
    if t.numel() == 1:
        t = t.expand(U.shape[0]).clone()
    if t.numel() != U.shape[0]:
        raise ValueError(f"t must be scalar or have one value per chain ({U.shape[0]})")
    counter = LossSolveCounter() if counter is None else counter
    start = time.perf_counter()
    gauge = path_gradient_loss(field, loss_action, U, t, volume=volume, chunk_size=chunk_size,
                               directions_per_term=directions_per_term)
    if loss_action is action_fn:
        xi_g = gauge["xi"]
    else:
        xi_g = path_gradient_xi(field, action_fn, U, t, volume=volume, chunk_size=chunk_size,
                                directions_per_term=directions_per_term).detach()
    gauge_seconds = time.perf_counter() - start
    xi_f, S_pf = fermion_residual(field, fermion, U, t, volume=volume, chunk_size=chunk_size, tol=tol,
                                  max_iter=max_iter, on_unconverged=on_unconverged, counter=counter)
    xi = xi_g + xi_f
    return {
        "loss": gauge["loss"],
        "loss_gauge": gauge["loss"].detach(),
        "loss_fermion": torch.zeros_like(gauge["loss"].detach()),
        "xi": xi, "xi_gauge": xi_g, "xi_fermion": xi_f, "xi_loss": gauge["xi"],
        "S_pf": S_pf,
        "pinn": _pinn(xi, t, volume), "pinn_loss": gauge["pinn"],
        "F_norm": gauge["F_norm"],
        "solves": counter.as_dict(),
        "gauge_seconds": gauge_seconds,
    }


# ---- measurements: phi noise, flowed swaps (opt-in, off the training path) ----------------------
def draw_pseudofermions(U, fermion, generator, kappa=None):
    """Fresh phi = D_hat^dagger eta per chain (eta complex Gaussian on the even sites, <|eta_i|^2> =
    1): the heat bath of `TwoFlavourWilson.refresh`, full lattice, reference even-odd operator (the
    fast terms draw the same distribution). The term is not touched (its phi, cached solution and
    stats stay those of the trajectory), and only `generator` is consumed."""
    kappa = fermion.kappa if kappa is None else kappa
    eo = WilsonDirac(U.detach(), kappa, fermion.geometry, fermion.time_sign).even_odd()
    eta = torch.randn(fermion.geometry.wilson_shape(U.shape[0]), generator=generator, dtype=U.dtype,
                      device=U.device)
    return eo.apply_dagger(eo.even(eta))


def pseudofermion_action(U, fermion, phi, *, kappa=None, tol=None, max_iter=None, on_unconverged=None,
                         counter=None):
    """S_pf(U, phi) = Re phi^dagger (D_hat^dagger D_hat)^-1 phi per chain, (B,) detached: one solve with
    the term's operator and solver, from zero, booked in `counter` (kind "eval_S") with the policy."""
    Ops = _OPS[pg_fermion_kind(fermion)]
    tol, max_iter, policy = _solve_settings(fermion, tol, max_iter, on_unconverged)
    counter = LossSolveCounter() if counter is None else counter
    kappa = fermion.kappa if kappa is None else kappa
    with _timed(counter), torch.no_grad():
        ops = Ops(U.detach(), kappa, fermion.geometry, fermion.time_sign, fermion)
        phi = ops.field(phi)
        res, loops = ops.solve(phi, tol, max_iter)
        counter.record(res, tol, "eval_S", policy, max_iter, owner="pseudofermion_action", loop_iterations=loops)
        return _rdot(phi, res.x).detach()


def _index_kappa(kappa, index, B):
    if torch.is_tensor(kappa) and kappa.dim() == 1 and kappa.numel() == B and B > 1:
        return kappa.index_select(0, index.to(kappa.device))
    return kappa


#   [s0]->[s1]->[s1]->[s2]
#   a flowed swap: accept with min(1, exp(-(W_up + W_down)))
@torch.no_grad()
def flowed_works(field, fermion, action_fn, U, labels, ladder, n_steps, *, S_pf=None, phi=None, chunk_size=None,
                 tol=None, max_iter=None, on_unconverged=None, counter=None):
    """Works of the flowed moves of every chain to its neighbouring rungs, at fixed phi.

    For a chain at rung k (bc c_k = ladder[labels]): up (k < R - 1) to c' = c_{k+1}, down (k > 0)
    to c' = c_{k-1},
        (U', log J) = cnf.integrate_flow(U, c_k, c', field, n_steps)       (CF4),
        W = S_g(U'; c') - S_g(U; c_k) + S_pf(U', phi) - S_pf(U, phi) - log J:
    the work of the joint map (U, phi) -> (T(U), phi), the identity on phi (option (a)); W = V
    int xi dc to first order in c' - c_k. dS = S_g(U; c') - S_g(U; c_k) is the identity map (the
    plain REX swap). A swap of rungs (k, k + 1) between chains a (at k) and b (at k + 1) that maps a
    forward and b backward is accepted with min(1, exp(-(W_up[a] + W_down[b]))): exact when the
    backward integration inverts the forward one, which CF4 does to its integration error (the
    order of its log J). `action_fn` should be the whole-lattice ladder action (the patch-local one
    gives the same differences for a patch field). S_pf: the action at U with `phi` (default: one
    solve here). Solves: one per chain and direction (plus one per chain without S_pf).
    Returns a dict of (B,) float64 CPU tensors, NaN where there is no neighbour: W_up, W_down, dS_up,
    dS_down, logJ_up, logJ_down.
    """
    B = U.shape[0]
    ladder = torch.as_tensor(ladder, dtype=torch.float64).reshape(-1).cpu()
    R = ladder.numel()
    labels = torch.as_tensor(labels).to("cpu", torch.long).reshape(-1)
    if labels.numel() != B:
        raise ValueError(f"labels must hold one rung per chain ({B})")
    phi = fermion.phi if phi is None else phi
    common = dict(tol=tol, max_iter=max_iter, on_unconverged=on_unconverged, counter=counter)
    if S_pf is None:
        S_pf = pseudofermion_action(U, fermion, phi, **common)
    S_pf = S_pf.detach().to("cpu", torch.float64)
    nan = torch.full((B,), float("nan"), dtype=torch.float64)
    out = {key: nan.clone() for key in ("W_up", "W_down", "dS_up", "dS_down", "logJ_up", "logJ_down")}
    real = U.real.dtype
    cpu = lambda v: v.detach().to("cpu", torch.float64)
    with frozen_parameters(field):
        for name, step in (("up", 1), ("down", -1)):
            index = ((labels + step >= 0) & (labels + step < R)).nonzero().flatten()
            size = max(int(index.numel()), 1) if chunk_size is None else int(chunk_size)
            for begin in range(0, int(index.numel()), size):
                sel = index[begin:begin + size]
                dev = sel.to(U.device)
                Uc = U.index_select(0, dev)
                c0 = ladder[labels[sel]].to(device=U.device, dtype=real)
                c1 = ladder[labels[sel] + step].to(device=U.device, dtype=real)
                U1, logJ = integrate_flow(Uc, c0, c1, field, n_steps)
                S0 = action_fn(Uc, c0)
                spf1 = pseudofermion_action(U1, fermion, phi.index_select(0, dev),
                                            kappa=_index_kappa(fermion.kappa, sel, B), **common)
                out["W_" + name][sel] = cpu(action_fn(U1, c1) - S0) + (spf1.cpu().double() - S_pf[sel]) - cpu(logJ)
                out["dS_" + name][sel] = cpu(action_fn(Uc, c1) - S0)
                out["logJ_" + name][sel] = cpu(logJ)
    return out


def flowed_swap_summary(works, labels, n_rungs):
    """Per edge (k, k + 1) of one ensemble: the swap acceptance probability averaged over every pair
    (a at rung k, b at rung k + 1) (the chains are independent, so every pairing is a valid swap),
    with the flow (W_up[a] + W_down[b]) and without it (dS_up[a] + dS_down[b]); and the moments of
    the works. Returns a list of dicts (n_rungs - 1)."""
    labels = torch.as_tensor(labels).to("cpu", torch.long).reshape(-1)
    rows = []
    for k in range(int(n_rungs) - 1):
        a, b = labels == k, labels == k + 1
        up, down = works["W_up"][a], works["W_down"][b]
        plain_up, plain_down = works["dS_up"][a], works["dS_down"][b]
        accept = lambda x, y: torch.exp(-(x[:, None] + y[None, :]).clamp_min(0.0)).mean()
        nan = float("nan")
        both = bool(a.any()) and bool(b.any())
        rows.append({
            "edge": k, "n_pairs": int(a.sum()) * int(b.sum()),
            "acceptance_flow": float(accept(up, down)) if both else nan,
            "acceptance_plain": float(accept(plain_up, plain_down)) if both else nan,
            "W_up_mean": float(up.mean()) if up.numel() else nan,
            "W_up_var": float(up.var(unbiased=True)) if up.numel() > 1 else nan,
            "W_down_mean": float(down.mean()) if down.numel() else nan,
            "W_down_var": float(down.var(unbiased=True)) if down.numel() > 1 else nan,
            "dS_up_mean": float(plain_up.mean()) if plain_up.numel() else nan,
            "dS_down_mean": float(plain_down.mean()) if plain_down.numel() else nan,
        })
    return rows


def phi_noise_sample(field, fermion, action_fn, U, labels, ladder, n_draws, generator, *, gradient=False,
                     reduce=None, volume=None, chunk_size=None, directions_per_term=1, tol=None, max_iter=None,
                     on_unconverged=None, counter=None):
    """At fixed links, the fermionic residual over `n_draws` fresh pseudofermions per chain.

    For every chain b (rung labels[b], c = ladder[labels[b]]): xi_gauge[b] (the gauge residual,
    field frozen) and, over draws phi_d = D_hat^dagger eta_d (`draw_pseudofermions`, `generator`),
    the mean m[b] and the unbiased variance s2[b] of xi_f(U_b, phi_d). m estimates the phi average
    E[xi_f | U] = -F . grad log det M / V (the marginal residual of option (c) is xi_gauge + E[xi_f |
    U]); s2 is the phi noise that option (a) adds to it: V Var(xi_g + xi_f) = V Var(xi_g + m) + V
    E[s2] (law of total variance; `phi_noise_summary`).
    gradient=True also returns, per rung r (lists over the ladder), the noise of the parameter
    gradient of the fermionic loss of the rung's chains (mean over them), g_rd for draw d: noise =
    tr Cov_d(g_rd) (unbiased), mean_sq = |mean_d g_rd|^2 - noise / n_draws, gauge_sq = |g_r^gauge|^2
    (the gauge loss of the same chains), total_sq = |g_r^gauge + mean_d g_rd|^2 - noise / n_draws.
    `reduce(tensor)` sums a tensor over the ranks (default: identity, one process). Cost: n_draws
    solves per chain (2 n_draws and n_draws x n_rungs backward passes with gradient=True).
    Returns dict: xi_gauge, xi_fermion_mean, xi_fermion_var ((B,) float64 CPU), draws, gradient.
    """
    if int(n_draws) < 2:
        raise ValueError("the phi noise needs n_draws >= 2")
    n_draws = int(n_draws)
    reduce = (lambda tensor: tensor) if reduce is None else reduce
    volume = int(fermion.geometry.volume if volume is None else volume)
    ladder = torch.as_tensor(ladder, dtype=torch.float64).reshape(-1).cpu()
    R = ladder.numel()
    labels = torch.as_tensor(labels).to("cpu", torch.long).reshape(-1)
    t = ladder[labels].to(device=U.device, dtype=U.real.dtype)
    U = U.detach()
    common = dict(volume=volume, chunk_size=chunk_size, tol=tol, max_iter=max_iter, on_unconverged=on_unconverged,
                  counter=counter)
    cpu = lambda v: v.detach().to("cpu", torch.float64)
    stats = None
    if gradient:
        params = [p for p in field.parameters() if p.requires_grad]
        if not params:
            raise ValueError("gradient=True needs a field with trainable parameters")
        on_device = labels.to(U.device)
        counts = reduce(torch.bincount(labels, minlength=R).to(device=U.device, dtype=torch.float64))

        def by_rung(loss):
            """(R, P) sum over the ranks of the per-rung parameter gradients of loss (B,), / counts."""
            rows = []
            for r in range(R):
                chosen = on_device == r
                if bool(chosen.any()):
                    grads = torch.autograd.grad(loss[chosen].sum(), params, retain_graph=True, allow_unused=True)
                    rows.append(torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1).to(torch.float64)
                                           for g, p in zip(grads, params)]))
                else:
                    rows.append(torch.zeros(sum(p.numel() for p in params), dtype=torch.float64, device=U.device))
            return reduce(torch.stack(rows)) / counts.clamp_min(1.0)[:, None]

        gauge = path_gradient_loss(field, action_fn, U, t, volume=volume, chunk_size=chunk_size,
                                   directions_per_term=directions_per_term)
        xi_gauge = gauge["xi"]
        g_gauge = by_rung(gauge["loss"])
        del gauge
        g_sum = torch.zeros_like(g_gauge)
        g_sq = torch.zeros(R, dtype=torch.float64, device=U.device)
    else:
        xi_gauge = path_gradient_xi(field, action_fn, U, t, volume=volume, chunk_size=chunk_size,
                                    directions_per_term=directions_per_term)
    draws = []
    for _ in range(n_draws):
        phi = draw_pseudofermions(U, fermion, generator)
        if gradient:
            loss_f, xi_f, _ = _fermion_loss(field, fermion, U, t, phi, **common)
            g = by_rung(loss_f)
            g_sum += g
            g_sq += g.square().sum(1)
            del loss_f
        else:
            xi_f, _ = fermion_residual(field, fermion, U, t, phi=phi, **common)
        draws.append(cpu(xi_f))
    draws = torch.stack(draws)
    if gradient:
        mean = g_sum / n_draws
        noise = (g_sq - n_draws * mean.square().sum(1)) / (n_draws - 1)
        stats = {"noise": cpu(noise).tolist(),
                 "mean_sq": cpu(mean.square().sum(1) - noise / n_draws).tolist(),
                 "gauge_sq": cpu(g_gauge.square().sum(1)).tolist(),
                 "total_sq": cpu((g_gauge + mean).square().sum(1) - noise / n_draws).tolist(),
                 "chains": cpu(counts).tolist()}
    return {"xi_gauge": cpu(xi_gauge), "xi_fermion_mean": draws.mean(0), "xi_fermion_var": draws.var(0, unbiased=True),
            "draws": n_draws, "gradient": stats}


def phi_noise_summary(measurement, labels, xi_gauge, xi_mean, xi_var, n_draws, volume, n_rungs):
    """Per rung, pooled over the chains of every measurement (tensors of one value per chain and
    measurement; `phi_noise_sample`), with jackknife errors over the measurements (delete one):

        var_gauge    V Var(xi_g)                          the ensemble variance of the gauge part
        var_fermion  V [Var(m) - E[s2] / n]               of the phi-averaged fermionic part
        noise        V E[s2]                              the phi noise at fixed U
        var_marginal V [Var(xi_g + m) - E[s2] / n]        the PINN variance of option (c)
        var_joint    var_marginal + noise                 the PINN variance of option (a)
        cov          V Cov(xi_g, m)
        noise_fraction = noise / var_joint, mean_xi_fermion = E[m].

    (Var(m) = Var(E[xi_f | U]) + E[s2] / n: the finite-draw bias is subtracted.) Consecutive
    measurements of one run are correlated through the chains, so the errors are a lower bound.
    Returns a list of dicts (n_rungs), each quantity with its "_err".
    """
    measurement = torch.as_tensor(measurement).reshape(-1).to(torch.long)
    labels = torch.as_tensor(labels).reshape(-1).to(torch.long)
    g, m, s2 = (torch.as_tensor(v, dtype=torch.float64).reshape(-1) for v in (xi_gauge, xi_mean, xi_var))
    V, n = float(volume), int(n_draws)

    def quantities(sel):
        if int(sel.sum()) < 2:
            return None
        gs, ms, ss = g[sel], m[sel], s2[sel]
        bias = ss.mean() / n
        noise = V * ss.mean()
        var_marginal = V * ((gs + ms).var(unbiased=True) - bias)
        var_joint = var_marginal + noise
        cov = V * ((gs - gs.mean()) * (ms - ms.mean())).sum() / (gs.numel() - 1)
        return {"var_gauge": float(V * gs.var(unbiased=True)), "var_fermion": float(V * (ms.var(unbiased=True) - bias)),
                "noise": float(noise), "var_marginal": float(var_marginal), "var_joint": float(var_joint),
                "cov": float(cov), "noise_fraction": float(noise / var_joint), "mean_xi_fermion": float(ms.mean())}

    rows = []
    for r in range(int(n_rungs)):
        in_rung = labels == r
        value = quantities(in_rung)
        row = {"rung": r, "chains": int(in_rung.sum()), "measurements": int(torch.unique(measurement[in_rung]).numel())}
        if value is None:
            rows.append(row)
            continue
        ids = torch.unique(measurement[in_rung]).tolist()
        samples = [quantities(in_rung & (measurement != i)) for i in ids] if len(ids) > 1 else []
        samples = [s for s in samples if s is not None]
        for key, v in value.items():
            row[key] = v
            if len(samples) > 1:
                x = torch.tensor([s[key] for s in samples], dtype=torch.float64)
                row[key + "_err"] = float(((len(samples) - 1) / len(samples) * (x - x.mean()).square().sum()).sqrt())
            else:
                row[key + "_err"] = float("nan")
        rows.append(row)
    return rows


WORK_KEYS = ("W_up", "W_down", "dS_up", "dS_down", "logJ_up", "logJ_down")
PHI_KEYS = ("xi_gauge", "xi_fermion_mean", "xi_fermion_var")
PINN_KEYS = ("xi_gauge", "xi_fermion")
FLOOR_KEYS = ("dcS", "dcS_1", "dcS_2", "accepted_1", "accepted_2")


@torch.no_grad()
def fixed_phi_trajectory(hmc, U, generator):
    """One trajectory of `hmc.HMC` at the term's current phi (no refresh): momenta, MD, Metropolis on
    H = P^2/2 + S_g + phi^dagger M^-1 phi. It samples p(U | phi), the conditional of the joint
    distribution. The term's phi is not touched (its solution cache and stats are). Returns (U',
    accepted, dH)."""
    P = random_momenta(U.shape, generator=generator, dtype=U.dtype, device=U.device)
    U1, P1, _ = hmc.integrate(U, P)
    U1 = unitarize(U1)
    dH = hmc.hamiltonian.energy_difference(U, P, U1, P1)
    r = torch.rand(U.shape[0], generator=generator, dtype=dH.dtype, device=dH.device)
    accepted = torch.log(r) < -dH
    return torch.where(accepted.reshape((U.shape[0],) + (1,) * (U.dim() - 1)), U1, U), accepted, dH


@torch.no_grad()
def phi_floor_sample(hmc, qcd, U, parameters, n_trajectories, generator):
    """The field-independent floor of the PINN variance of option (a), two-replica estimator.

    At fixed phi every F-term of xi has zero conditional mean (integration by parts in U at fixed
    phi), so E[xi | phi] = E[d_c S_g | phi] / V for every field, and V Var(xi) = V E_phi Var(xi | phi)
    + Var_phi(E[d_c S_g | phi]) / V: the second term (the floor) no field removes. With two chains
    U -> U_1, U -> U_2 of `n_trajectories` fixed-phi trajectories each (independent momenta from
    `generator`), Cov(d_c S(U_1), d_c S(U_2)) = Var_phi(E[d_c S | phi]) + E_phi C(2 n | phi), the
    second the conditional autocovariance of d_c S at lag 2 n (positive, decaying: an upper bound,
    exact as n grows). `hmc`: `hmc.HMC` of the chains' own bc (the term's phi set, `FermionREXTarget.hmc`);
    `qcd`: their `QCDAction` (bc); `parameters`: (B,) bc. U is not modified.
    Returns dict of (B,) float64 CPU tensors (`FLOOR_KEYS`): dcS = d_c S_g at U, dcS_1, dcS_2 at the
    ends, accepted_1, accepted_2 (acceptance rates of the two chains).
    """
    out = {"dcS": defect_action(qcd, U, parameters)}
    for replica in (1, 2):
        V, acc = U.clone(), torch.zeros(U.shape[0], dtype=torch.float64, device=U.device)
        for _ in range(int(n_trajectories)):
            V, accepted, _ = fixed_phi_trajectory(hmc, V, generator)
            acc += accepted.to(torch.float64)
        out[f"dcS_{replica}"] = defect_action(qcd, V, parameters)
        out[f"accepted_{replica}"] = acc / max(int(n_trajectories), 1)
    return {k: v.detach().to("cpu", torch.float64).reshape(-1) for k, v in out.items()}


def phi_floor_summary(labels, dcS, dcS_1, dcS_2, volume, n_rungs, measurement=None):
    """Per rung: floor = Cov(d_c S(U_1), d_c S(U_2)) / V (the two-replica estimate, an upper bound by
    the lag-2n autocovariance; `phi_floor_sample`) and var_dcS = Var(d_c S) / V (the PINN variance of
    the zero field), pooled over chains and measurements; floor_fraction = floor / var_dcS, the
    fraction of the variance of d_c S that the pseudofermion fixes. With `measurement` (one id per
    chain) the "_err" are delete-one-measurement jackknife errors. Returns a list of dicts."""
    labels = torch.as_tensor(labels).reshape(-1).to(torch.long)
    measurement = (torch.zeros_like(labels) if measurement is None
                   else torch.as_tensor(measurement).reshape(-1).to(torch.long))

    def quantities(sel):
        if int(sel.sum()) < 2:
            return None
        a, b, o = dcS_1[sel], dcS_2[sel], dcS[sel]
        mean = 0.5 * (a.mean() + b.mean())
        cov = float(((a - mean) * (b - mean)).sum() / (a.numel() - 1))
        var = float(o.var(unbiased=True))  # at the chains' own links (the replicas are not independent of them)
        return {"floor": cov / float(volume), "var_dcS": var / float(volume),
                "floor_fraction": cov / var if var else float("nan")}

    rows = []
    for r in range(int(n_rungs)):
        sel = labels == r
        row = {"rung": r, "chains": int(sel.sum())}
        value = quantities(sel)
        if value is not None:
            ids = torch.unique(measurement[sel]).tolist()
            samples = [q for q in (quantities(sel & (measurement != i)) for i in ids) if q is not None] if len(ids) > 1 else []
            for key, v in value.items():
                row[key] = v
                x = torch.tensor([q[key] for q in samples], dtype=torch.float64)
                row[key + "_err"] = (float(((x.numel() - 1) / x.numel() * (x - x.mean()).square().sum()).sqrt())
                                     if x.numel() > 1 else float("nan"))
        rows.append(row)
    return rows


def measure_fields(trainer, fields, *, flow_steps=0, phi_draws=0, phi_gradient=False, generator=None, tol=None,
                   chunk_size=None, pinn=True):
    """One measurement of every field on the trainer's current ensemble (links, labels, the phi of
    each chain's last trajectory), all ranks together; nothing of the trainer changes.

    flow_steps > 0: `flowed_works` (CF4 steps per edge, the whole-lattice ladder action, the S_pf
    at U solved once and shared by the fields) and `flowed_swap_summary`. phi_draws >= 2:
    `phi_noise_sample` (whole-lattice action: a field other than the trainer's may have another
    patch) from `generator` (consumed; the chains' generators are not). pinn: the residual of every
    chain with its own phi, xi_gauge (whole lattice) and xi_fermion (one solve): its per-rung
    variance is the PINN metric of the field on this ladder (main_cnf_rex.py --phase measure). The
    fields are evaluated on the same links and phi, so their differences are paired.
    Returns (results, labels, counter): per field a dict with "works" (gathered per-chain
    tensors, `WORK_KEYS`) and "edges", "phi" (gathered `PHI_KEYS`, "draws") and "phi_gradient",
    "pinn" (gathered `PINN_KEYS`); labels gathered (N,); the `LossSolveCounter` of the solves.
    """
    U, labels = trainer.ensemble()
    ladder = trainer.ladder_values()
    fermion = trainer.fermion
    counter = LossSolveCounter()
    all_labels = trainer.gather_rows(labels.to(torch.float64)).round().to(torch.long)
    common = dict(tol=tol, counter=counter, chunk_size=chunk_size)
    S_pf = pseudofermion_action(U, fermion, fermion.phi, tol=tol, counter=counter) if flow_steps else None
    results = []
    t = ladder[labels].to(device=U.device, dtype=U.real.dtype)
    for field in fields:
        entry = {}
        if pinn:
            xi_g = path_gradient_xi(field, trainer.full_action, U, t, volume=trainer.volume, chunk_size=chunk_size,
                                    directions_per_term=trainer.directions_per_term)
            xi_f, _ = fermion_residual(field, fermion, U, t, volume=trainer.volume, chunk_size=chunk_size, tol=tol,
                                       counter=counter)
            gathered = trainer.gather_rows(torch.stack([xi_g.detach().to("cpu", torch.float64),
                                                        xi_f.to("cpu", torch.float64)], dim=1))
            entry["pinn"] = {k: gathered[:, i] for i, k in enumerate(PINN_KEYS)}
        if flow_steps:
            works = flowed_works(field, fermion, trainer.full_action, U, labels, ladder, int(flow_steps), S_pf=S_pf,
                                 **common)
            gathered = trainer.gather_rows(torch.stack([works[k] for k in WORK_KEYS], dim=1))
            entry["works"] = {k: gathered[:, i] for i, k in enumerate(WORK_KEYS)}
            entry["edges"] = flowed_swap_summary(entry["works"], all_labels, ladder.numel())
        if phi_draws:
            sample = phi_noise_sample(field, fermion, trainer.full_action, U, labels, ladder, int(phi_draws), generator,
                                      gradient=phi_gradient, reduce=trainer.reduce_sum, volume=trainer.volume,
                                      directions_per_term=trainer.directions_per_term, **common)
            gathered = trainer.gather_rows(torch.stack([sample[k] for k in PHI_KEYS], dim=1))
            entry["phi"] = dict({k: gathered[:, i] for i, k in enumerate(PHI_KEYS)}, draws=sample["draws"])
            entry["phi_gradient"] = sample["gradient"]
        results.append(entry)
    return results, all_labels, counter


# ---- trainers ---------------------------------------------------------------------------------
class TrajectorySolveWatch:
    """Largest true residual and unconverged count of the solves of a fermion term (the HMC ones).

    Wraps the term's `_solve(op, tol)` as an instance attribute (the class is untouched), as
    `main_snf_fermions.SolveMonitor` does: after every solve that reached the term's bookkeeping it
    reads `stats["last_residual"]`; `interval()` returns (max_residual or None, NaN-sticky;
    unconverged solves) since the previous call and resets them.
    """

    def __init__(self, fermion):
        self.fermion = fermion
        self._max, self._unconverged = None, 0
        original = fermion._solve

        def watched(op, tol):
            before = fermion.stats["solves"]
            try:
                return original(op, tol)
            finally:
                if fermion.stats["solves"] > before:
                    self._record(fermion.stats.get("last_residual"), tol)

        fermion._solve = watched

    def _record(self, residual, tol):
        if residual is None:
            return
        residual = residual.detach().reshape(-1).to("cpu", torch.float64)
        if residual.numel():
            self._max = _nan_max(self._max, float(residual.max()))
        self._unconverged += int(bool((~(residual <= convergence_limit(float(tol), torch.float64))).any()))

    def interval(self):
        out = (self._max, self._unconverged)
        self._max, self._unconverged = None, 0
        return out


def _cost(fermion):
    """(solves, cg_iterations, operator applications) of the term so far (fast terms count the loop)."""
    s = fermion.stats
    return s["solves"], s["cg_iterations"], s.get("cg_loop_iterations", s["cg_iterations"])


def _clock(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _finite_gradients(parameters):
    return all(bool(torch.isfinite(p.grad).all()) for p in parameters if p.grad is not None)


def _by_rung(values, labels, n_rungs, reduce):
    """[reduce(values[labels == k]) for each rung], floats (NaN for an empty rung)."""
    out = []
    for k in range(n_rungs):
        v = values[labels == k]
        out.append(float(reduce(v)) if v.numel() else float("nan"))
    return out


def _rung_statistics(volume, n_components, labels, n_rungs, loss, xi_g, xi_f, S_pf, plaquette, xi_loss=None):
    """Per-rung metrics of one epoch (lists over rungs) from per-chain (cpu, float64) tensors;
    `xi_loss`: the residual of the quenched loss (pinn_loss_by_rung, residuals_loss_by_rung)."""
    xi = xi_g + xi_f
    var = lambda v: volume * v.var(unbiased=False)
    cov = lambda a, b: volume * ((a - a.mean()) * (b - b.mean())).mean()
    extra = {}
    if xi_loss is not None:
        extra = {"pinn_loss_by_rung": _by_rung(xi_loss, labels, n_rungs, var),
                 "residuals_loss_by_rung": _by_rung(xi_loss, labels, n_rungs, torch.mean)}
    return {
        **extra,
        "losses_by_rung": _by_rung(loss, labels, n_rungs, torch.mean),
        "pinn_by_rung": _by_rung(xi, labels, n_rungs, var),
        "pinn_gauge_by_rung": _by_rung(xi_g, labels, n_rungs, var),
        "pinn_fermion_by_rung": _by_rung(xi_f, labels, n_rungs, var),
        "pinn_cov_by_rung": [float(cov(xi_g[labels == k], xi_f[labels == k])) if bool((labels == k).any())
                             else float("nan") for k in range(n_rungs)],
        "residuals_by_rung": _by_rung(xi, labels, n_rungs, torch.mean),
        "residuals_gauge_by_rung": _by_rung(xi_g, labels, n_rungs, torch.mean),
        "residuals_fermion_by_rung": _by_rung(xi_f, labels, n_rungs, torch.mean),
        "spf_per_component_by_rung": _by_rung(S_pf / float(n_components), labels, n_rungs, torch.mean),
        "plaquette_by_rung": _by_rung(plaquette, labels, n_rungs, torch.mean),
    }


class _TrainerBase:
    """Optimizer step and gradient checks shared by both trainers (as `cnf_training`)."""

    def _optimizer_step(self, finite):
        parameters = [p for p in self.field.parameters() if p.requires_grad]
        grads = [p.grad for p in parameters if p.grad is not None]
        grad_norm, updated = float("nan"), False
        if finite and grads:
            if self.grad_clip_norm > 0:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(parameters, self.grad_clip_norm).item())
            else:
                grad_norm = float(torch.linalg.vector_norm(torch.stack([g.detach().norm() for g in grads])).item())
            if math.isfinite(grad_norm) and _finite_gradients(parameters):
                self.optimizer.step()
                updated = True
        self.n_updates += 1
        return grad_norm, updated

    def _setup_loss(self, geometry, beta, defect_mask, local_action, rung_weight, pg_loss, loss_beta):
        """The gauge actions (`loss_actions`), the loss mode and the rung weights (`RungWeights`)."""
        if pg_loss not in PG_LOSSES:
            raise ValueError(f"pg_loss must be one of {PG_LOSSES}, got {pg_loss!r}")
        if pg_loss == "joint" and loss_beta is not None and float(loss_beta) != float(beta):
            raise ValueError("loss_beta (the quenched model's coupling) needs pg_loss='quenched': the joint loss "
                             "has the fermion term itself")
        self.pg_loss = pg_loss
        self.actions = loss_actions(self.field, geometry, beta, defect_mask, local=local_action,
                                    loss_beta=loss_beta if pg_loss == "quenched" else None, device=self.device)
        self.action, self.full_action, self.loss_action = (self.actions.action, self.actions.full,
                                                           self.actions.loss_action)
        self.rung_weights = RungWeights(rung_weight, self.parameters.detach().cpu())

    def _loss(self, U, t):
        self.counter.reset()
        common = dict(volume=self.volume, chunk_size=self.chunk_size, directions_per_term=self.directions_per_term,
                      tol=self.loss_tol, counter=self.counter)
        if self.pg_loss == "quenched":
            return quenched_path_gradient_loss(self.field, self.loss_action, self.action, self.fermion, U, t, **common)
        return fermion_path_gradient_loss(self.field, self.action, self.fermion, U, t, **common)

    def _chain_weights(self, labels, dtype):
        """The rung weight of every chain (1 for uniform weights), on the trainer's device."""
        return self.rung_weights.weights(self.device).to(dtype).index_select(0, labels.to(self.device))

    def _update_rung_weights(self, out):
        """Feed the variance the loss trains (total residual, or the quenched loss's) to the rung
        weights; a non-finite epoch (no optimizer step) leaves them alone."""
        variances = out["pinn_loss_by_rung" if self.pg_loss == "quenched" else "pinn_by_rung"]
        if all(math.isfinite(v) for v in variances):
            self.rung_weights.update(variances)

    # ---- measurements (opt-in; they do not advance the chains nor consume their generators) ----
    def ensemble(self):
        """(links, labels): the local chains and their rungs ((B,) long, CPU)."""
        raise NotImplementedError

    def ladder_values(self):
        return self.parameters.detach().to("cpu", torch.float64)

    def floor_sample(self, n_trajectories, generator):
        """`phi_floor_sample` of the local chains at their bc with their phi (measurement only: the
        chains do not move; the term's solution cache and stats do), gathered over the ranks."""
        U, labels = self.ensemble()
        target = self._target()
        target.set_parameter(self.ladder_values()[labels])
        sample = phi_floor_sample(target.hmc(), target.qcd, U, self.ladder_values()[labels], n_trajectories,
                                  generator)
        return self.gather_rows(torch.stack([sample[k] for k in FLOOR_KEYS], dim=1))

    def reduce_sum(self, tensor):
        """Sum over the ranks (identity on one process)."""
        return tensor

    def gather_rows(self, tensor):
        """Concatenation over the ranks of equal-shaped per-chain tensors (identity on one process)."""
        return tensor


class FermionCNFREXTrainer(_TrainerBase):
    """PG training of a flow field on a single-process fermionic REX (`rex.FermionREX`).

    n_rungs = len(ladder) rungs x `batch_size` independent ladders, one batched `QCDAction`
    (entry b = slot * batch_size + chain; labels move, configurations and their phi stay). One epoch
    (`step`): `updates_per_replica` fermionic HMC trajectories of every replica at its bc (fresh phi
    per trajectory; the swaps follow the last one) -> swap rounds (`swap_parity`) -> PG loss of every
    chain at its post-swap label with the phi of its last trajectory (`fermion_path_gradient_loss`)
    -> one optimizer step on the mean loss. No periodic translation (phi would belong to the
    untranslated links). The defect enters the gauge action only: swaps cost no solve.

    Swaps: labels are exchanged, every configuration keeps its links and its phi (`rex.FermionREX`),
    and the swap dS is the gauge-only bc jump of `rex.swap_action_difference`: S_pf(U_a, phi_a) and
    S_pf(U_b, phi_b) enter both sides of the ratio and cancel, configuration by configuration. The
    table costs one plaquette evaluation per step, shared with the observables, against the
    trajectory's solves: the pure-gauge patch-local swap table (`DefectLocalAction.table`) would
    save nothing measurable here and is not used.
    Options of the pure-gauge trainers (9c5d708, 8eae43f): `local_action` (default True) puts the
    gauge part of the residual on the field's patch (`loss_actions`; whole lattice for a field
    without a patch or with False; `full_action` is always the whole lattice); `rung_weight`
    "uniform" | "lambda" (`cnf_training.RungWeights` on the variance the loss trains: weights in the
    metrics and the checkpoint). `pg_loss` "joint" (default) | "quenched", with `loss_beta` for the
    quenched model (`quenched_path_gradient_loss`, `QuenchedModelAction`): the baseline that drops
    the fermionic term from the loss and keeps the dynamical sampling and metrics.

    Args: the flow `field` and its `optimizer`; physics `geometry`, `beta`, `kappa`, `defect_mask`
    ((2, D) + lattice), `ladder` (increasing bc); HMC `tau`, `n_steps`, `integrator`,
    `n_gauge_substeps`; `field_defect_mask` (the mask the field was built with, checked against
    `defect_mask`); `loss_tol` (tolerance of the two loss solves, default the term's solver_tol);
    `seed` (run generator `derived_seed(seed, 0, STREAM_RUN)`, swap generator `(seed, 0, STREAM_SWAP)`);
    `U` initial links (default cold); extra keywords go to `QCDAction` / the fermion term
    (time_sign, solver_tol, action_tol, max_iter, reuse_guess, on_unconverged, fast options, and the
    opt-in fast sampler: kernel, link_layout, strict, md_kernels, md_target, md_strict of
    `action.FUSED_OPTIONS`, with force_guess / force_tol of the fast term: the trajectories through the
    fused kernels and `fused_hmc.FusedHMC`, the loss unchanged on the fast torch operator).
    API of `cnf_training.DistributedCNFREXTrainer`: `step`, `warmup`, `thermalize`, `state_dict`,
    `shard_state_dict`, `load_state_dict(state, shard)`.
    """

    def __init__(self, field, optimizer, *, geometry, beta, kappa, defect_mask, ladder, batch_size=2,
                 tau=1.0, n_steps=2, integrator="omelyan", n_gauge_substeps=3, updates_per_replica=1,
                 swap_parity="alternating", grad_clip_norm=0.0, chunk_size=None, directions_per_term=1,
                 loss_tol=None, seed=1234, device="cpu", U=None, field_defect_mask=None, local_action=True,
                 rung_weight="uniform", pg_loss="joint", loss_beta=None, **fermion_kwargs):
        if field_defect_mask is not None:
            check_same_defect(field_defect_mask, defect_mask)
        self.field, self.optimizer = field, optimizer
        self.geometry = geometry
        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self.updates_per_replica = int(updates_per_replica)
        self.grad_clip_norm = float(grad_clip_norm)
        self.chunk_size = None if chunk_size is None else int(chunk_size)
        self.directions_per_term = int(directions_per_term)
        self.loss_tol = None if loss_tol is None else float(loss_tol)
        if self.batch_size < 2:
            raise ValueError("batch_size must be >= 2 to measure PINN within each replica")
        if self.updates_per_replica < 1:
            raise ValueError("updates_per_replica must be positive")
        ladder = torch.as_tensor(ladder, dtype=torch.float64).reshape(-1).cpu()
        if ladder.numel() < 2:
            raise ValueError("replica exchange requires at least two rungs")
        defect_mask = torch.as_tensor(defect_mask, dtype=torch.float64).to(self.device)
        B = ladder.numel() * self.batch_size
        if U is None:
            U = SUN_identity(geometry.link_shape(B)[:-1], dtype=torch.cdouble, device=self.device)
        self.rex = FermionREX(geometry, beta, kappa, defect_mask, ladder, n_chains=self.batch_size, tau=tau,
                              n_steps=n_steps, integrator=integrator, n_gauge_substeps=n_gauge_substeps,
                              swap_parity=swap_parity, periodic_translation=False, U=U.to(self.device),
                              swap_seed=derived_seed(seed, 0, STREAM_SWAP), **fermion_kwargs)
        self.fermion = self.rex.qcd.fermion
        pg_fermion_kind(self.fermion)
        self.generator = torch.Generator(device=self.device).manual_seed(derived_seed(seed, 0, STREAM_RUN))
        self.parameters = self.rex.ladder
        self.n_rungs = int(self.parameters.numel())
        self.volume = geometry.volume
        self._setup_loss(geometry, beta, defect_mask, local_action, rung_weight, pg_loss, loss_beta)
        self.counter = LossSolveCounter()
        self.watch = TrajectorySolveWatch(self.fermion)
        self.n_updates = 0

    @property
    def x(self):
        """The links of every replica, (n_rungs * batch_size, D, lattice, N, N)."""
        return self.rex.U

    def labels(self):
        """Rung of every batch entry, (B,) long (cpu)."""
        return self.rex.labels.reshape(-1)

    def local_parameters(self):
        return self.rex.parameters()

    def ensemble(self):
        return self.rex.U, self.labels().to("cpu", torch.long)

    def _target(self):
        return self.rex.target

    @torch.no_grad()
    def _trajectories(self, n):
        for _ in range(int(n)):
            self.rex.target.set_parameter(self.rex.parameters())
            self.rex.U, _, _, _ = self.rex.target.trajectory(self.rex.U, self.generator)

    def thermalize(self, n=1):
        """n trajectories of every replica at its current bc, no swaps."""
        if int(n) < 0:
            raise ValueError("thermalisation trajectories must be non-negative")
        self._trajectories(n)

    def _sweep(self):
        self._trajectories(self.updates_per_replica - 1)
        return self.rex.step(self.generator)

    def warmup(self, sweeps=1):
        sweeps = int(sweeps)
        if sweeps < 0:
            raise ValueError("warmup sweeps must be non-negative")
        for _ in range(sweeps):
            self._sweep()

    def _backward(self):
        t = self.rex.parameters().to(device=self.device, dtype=self.rex.U.real.dtype)
        result = self._loss(self.rex.U, t)
        # each chain weighs as its rung (RungWeights; 1 for uniform, which leaves the loss bitwise unchanged)
        weights = self._chain_weights(self.labels(), result["loss"].dtype)
        (weights * result["loss"]).mean().backward()
        return result

    def step(self):
        start = _clock(self.device)
        self.watch.interval()
        c0 = _cost(self.fermion)
        stats = self._sweep()
        c1 = _cost(self.fermion)
        traj_res, traj_bad = self.watch.interval()
        swept = _clock(self.device)
        self.optimizer.zero_grad(set_to_none=True)
        result = self._backward()
        backward = _clock(self.device)
        loss, xi = result["loss"].detach(), result["xi"]
        finite = bool(torch.isfinite(loss).all()) and bool(torch.isfinite(xi).all())
        grad_norm, updated = self._optimizer_step(finite)
        labels = self.labels()
        with torch.no_grad():
            plaq = mean_plaquette(plaquette_fields(self.rex.U, self.geometry.D), self.geometry.N)
        cpu = lambda v: v.detach().to("cpu", torch.float64).reshape(-1)
        weights = self.rung_weights.weights()
        out = _rung_statistics(self.volume, self.fermion.n_components, labels, self.n_rungs, cpu(loss),
                               cpu(result["xi_gauge"]), cpu(result["xi_fermion"]), cpu(result["S_pf"]), cpu(plaq),
                               xi_loss=cpu(result["xi_loss"]) if "xi_loss" in result else None)
        self._update_rung_weights(out)
        out["rung_weights"] = [round(float(v), 6) for v in weights]
        acc = torch.tensor(stats["link_accepted"], dtype=torch.float64)
        prop = torch.tensor(stats["link_proposed"], dtype=torch.float64)
        loss_cost = result["solves"]
        out.update({
            "swap_acceptance_by_edge": [float(v) for v in acc / prop.clamp_min(1.0)],
            "swap_acceptance": float(acc.sum() / prop.sum().clamp_min(1.0)),
            "hmc_acceptance": stats["hmc_acceptance"],
            "grad_norm": grad_norm, "optimizer_updated": updated, "updates": self.n_updates,
            "trajectory_solves": c1[0] - c0[0], "trajectory_cg_iter": c1[1] - c0[1],
            "trajectory_cg_applications": c1[2] - c0[2],
            "loss_solves": loss_cost["solves"], "loss_cg_iter": loss_cost["cg_iterations"],
            "loss_cg_applications": loss_cost["cg_loop_iterations"],
            "trajectory_max_residual": traj_res, "loss_max_residual": loss_cost["max_residual"],
            "max_residual": _nan_max(traj_res, loss_cost["max_residual"]),
            "trajectory_unconverged_solves": traj_bad, "loss_unconverged_solves": loss_cost["unconverged_solves"],
            "unconverged_solves": traj_bad + loss_cost["unconverged_solves"],
            "sweep_s": round(swept - start, 4), "loss_s": round(backward - swept, 4),
            "gauge_loss_s": round(result["gauge_seconds"], 4), "fermion_loss_s": round(loss_cost["seconds"], 4),
        })
        return out

    def state_dict(self):
        """State shared by all ranks (here one), saved with the field."""
        return {"distributed": False, "world_size": 1, "parameters": self.parameters.detach().cpu(),
                "n_updates": self.n_updates, "optimizer": self.optimizer.state_dict(),
                "rung_weights": self.rung_weights.state_dict()}

    def shard_state_dict(self):
        """The chains and their random streams (the only "rank")."""
        shard = {"rank": 0, "configs": self.rex.U.detach().cpu(), "labels": self.rex.labels.clone(),
                 "n_steps_done": int(self.rex.n_steps_done), "link_accepted": self.rex.link_accepted.clone(),
                 "link_proposed": self.rex.link_proposed.clone(), "generator": self.generator.get_state(),
                 "swap_generator": self.rex.swap_generator.get_state(), "torch_rng_state": torch.get_rng_state()}
        if self.device.type == "cuda":
            shard["cuda_rng_state"] = torch.cuda.get_rng_state(self.device)
        return shard

    def load_state_dict(self, state, shard):
        if state.get("distributed") or int(state.get("world_size", 1)) != 1:
            raise ValueError("checkpoint was written by a distributed run")
        if not torch.equal(state["parameters"].cpu(), self.parameters.detach().cpu()):
            raise ValueError("checkpoint replica ladder does not match")
        if int(shard["rank"]) != 0 or tuple(shard["configs"].shape) != tuple(self.rex.U.shape):
            raise ValueError("checkpoint chains do not match this trainer")
        labels = shard["labels"].to(torch.long)
        if tuple(labels.shape) != tuple(self.rex.labels.shape) or not bool(
                (labels.sort(dim=0).values == torch.arange(self.n_rungs).view(-1, 1)).all()):
            raise ValueError("checkpoint labels are not a permutation of the rungs in every chain")
        self.rex.U = shard["configs"].to(device=self.device, dtype=self.rex.U.dtype)
        self.rex.labels = labels.clone()
        self.rex.n_steps_done = int(shard["n_steps_done"])
        self.rex.link_accepted = shard["link_accepted"].clone()
        self.rex.link_proposed = shard["link_proposed"].clone()
        self.rex.target.set_parameter(self.rex.parameters())
        self.generator.set_state(shard["generator"])
        self.rex.swap_generator.set_state(shard["swap_generator"])
        self.n_updates = int(state["n_updates"])
        self.optimizer.load_state_dict(state["optimizer"])
        if "rung_weights" in state:
            self.rung_weights.load_state_dict(state["rung_weights"])
        torch.set_rng_state(shard["torch_rng_state"].cpu())
        if self.device.type == "cuda" and "cuda_rng_state" in shard:
            torch.cuda.set_rng_state(shard["cuda_rng_state"], self.device)


class DistributedFermionCNFREXTrainer(_TrainerBase):
    """PG training with one rung per rank: `distributedPT.ParallelTempering` + `rex.FermionREXTarget`.

    As `cnf_training.DistributedCNFREXTrainer` with the HBOR sweep replaced by the fermionic REX step
    of `rex.distributed_rex_step` (trajectory of every local chain at its bc label, gauge-only swap
    table, `pt.step` with the swap uniforms of rank 0 from a private `GlobalRNGStream`, new labels;
    no translation). The field is broadcast from rank 0 at construction; the loss of the local
    chains (at their post-swap labels, with the phi of their last trajectory) is backpropagated
    with weight 1/world_size and the parameter gradients are summed over the ranks (all_reduce), so
    every rank applies the same update to an identical field and the loss is the mean over all
    chains (each chain weighted as its rung with `rung_weight` "lambda"). Arguments as
    `FermionCNFREXTrainer` (swaps, `local_action`, `rung_weight`, `pg_loss`, `loss_beta` there),
    plus `rank`, `world_size`; `batch_size` is the number of chains per rank; seeds
    `derived_seed(seed, rank, STREAM_RUN / STREAM_SWAP)`.
    """

    def __init__(self, field, optimizer, *, rank, world_size, geometry, beta, kappa, defect_mask, ladder,
                 batch_size=2, tau=1.0, n_steps=2, integrator="omelyan", n_gauge_substeps=3,
                 updates_per_replica=1, swap_parity="alternating", grad_clip_norm=0.0, chunk_size=None,
                 directions_per_term=1, loss_tol=None, seed=1234, device="cpu", U=None, field_defect_mask=None,
                 local_action=True, rung_weight="uniform", pg_loss="joint", loss_beta=None, **fermion_kwargs):
        if field_defect_mask is not None:
            check_same_defect(field_defect_mask, defect_mask)
        self.field, self.optimizer = field, optimizer
        self.rank, self.world_size = int(rank), int(world_size)
        self.geometry = geometry
        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self.updates_per_replica = int(updates_per_replica)
        self.grad_clip_norm = float(grad_clip_norm)
        self.chunk_size = None if chunk_size is None else int(chunk_size)
        self.directions_per_term = int(directions_per_term)
        self.loss_tol = None if loss_tol is None else float(loss_tol)
        ladder = torch.as_tensor(ladder, dtype=torch.float64).reshape(-1).cpu()
        if ladder.numel() != self.world_size:
            raise ValueError(f"one rung per rank: {ladder.numel()} rungs on {self.world_size} ranks")
        if self.world_size < 2 or not bool((ladder[1:] > ladder[:-1]).all()):
            raise ValueError("the bc ladder must be strictly increasing, one rung per rank")
        if self.batch_size < 2:
            raise ValueError("batch_size must be >= 2")
        if self.updates_per_replica < 1:
            raise ValueError("updates_per_replica must be positive")
        # Same field on every rank, whatever each rank's random initialization.
        with torch.no_grad():
            for tensor in list(field.parameters()) + list(field.buffers()):
                dist.broadcast(tensor.data, src=0)
        explicit = None if is_uniform(ladder.tolist()) else ladder.tolist()
        self.pt = ParallelTempering(
            PTConfig(batch_size=self.batch_size, parameter_min=float(ladder[0]), parameter_max=float(ladder[-1]),
                     swap_parity=swap_parity, parameter_dtype=torch.float64, parameter_name="bc",
                     acceptance_rule="exact", parameter_ladder=explicit),
            self.rank, self.world_size, self.device)
        self.parameters = self.pt.ladder.detach().to(torch.float64)
        defect_mask = torch.as_tensor(defect_mask, dtype=torch.float64).to(self.device)
        self.qcd = QCDAction(geometry, "bc", beta=beta, kappa=kappa, bc=self.pt.local_parameters.to(torch.float64).cpu(),
                             defect_mask=defect_mask, n_gauge_substeps=n_gauge_substeps, **fermion_kwargs)
        self.target = FermionREXTarget(self.qcd, tau=tau, n_steps=n_steps, integrator=integrator)
        self.fermion = self.qcd.fermion
        pg_fermion_kind(self.fermion)
        if U is None:
            U = SUN_identity(geometry.link_shape(self.batch_size)[:-1], dtype=torch.cdouble, device=self.device)
        if tuple(U.shape) != geometry.link_shape(self.batch_size):
            raise ValueError(f"U must have shape {geometry.link_shape(self.batch_size)}, got {tuple(U.shape)}")
        self.x = U.to(self.device)
        self.generator = torch.Generator(device=self.device).manual_seed(derived_seed(seed, self.rank, STREAM_RUN))
        self.swap_rng = GlobalRNGStream(self.device, derived_seed(seed, self.rank, STREAM_SWAP))
        self.volume = geometry.volume
        self._setup_loss(geometry, beta, defect_mask, local_action, rung_weight, pg_loss, loss_beta)
        self.counter = LossSolveCounter()
        self.watch = TrajectorySolveWatch(self.fermion)
        self.n_updates = 0

    def ensemble(self):
        return self.x, self._labels().to("cpu", torch.long)

    def _target(self):
        return self.target

    def reduce_sum(self, tensor):
        tensor = tensor.clone()
        dist.all_reduce(tensor)
        return tensor

    def gather_rows(self, tensor):
        return self._gather(tensor.to(self.device)).cpu()

    def _labels(self):
        """Ladder index of each local chain."""
        return torch.argmin((self.pt.local_parameters[:, None] - self.parameters.to(self.pt.local_parameters)[None, :])
                            .abs(), dim=1)

    @torch.no_grad()
    def _trajectories(self, n):
        for _ in range(int(n)):
            self.target.set_parameter(self.pt.local_parameters.to(torch.float64).cpu())
            self.x, _, _, _ = self.target.trajectory(self.x, self.generator)

    def thermalize(self, n=1):
        """n trajectories of every local chain at its current bc, no swaps."""
        if int(n) < 0:
            raise ValueError("thermalisation trajectories must be non-negative")
        self._trajectories(n)

    def _sweep(self):
        self._trajectories(self.updates_per_replica - 1)
        self.x, stats, hmc = distributed_rex_step(self.pt, self.target, self.x, self.generator,
                                                  periodic_translation=False, swap_rng=self.swap_rng)
        stats = dict(stats, hmc_accepted=hmc["accepted"])
        return stats

    def warmup(self, sweeps=1):
        sweeps = int(sweeps)
        if sweeps < 0:
            raise ValueError("warmup sweeps must be non-negative")
        for _ in range(sweeps):
            self._sweep()

    def _backward(self):
        """PG loss of the local chains at their labels, gradients summed over ranks."""
        t = self.pt.local_parameters.to(dtype=self.x.real.dtype)
        result = self._loss(self.x, t)
        # each chain weighs as its rung (RungWeights; 1 for uniform, which leaves the loss bitwise unchanged)
        weights = self._chain_weights(self._labels(), result["loss"].dtype)
        ((weights * result["loss"]).mean() / self.world_size).backward()
        for parameter in self.field.parameters():
            if parameter.requires_grad:
                if parameter.grad is None:
                    parameter.grad = torch.zeros_like(parameter)
                dist.all_reduce(parameter.grad)
        return result

    def _gather(self, tensor):
        parts = [torch.empty_like(tensor) for _ in range(self.world_size)]
        dist.all_gather(parts, tensor.contiguous())
        return torch.cat(parts)

    def step(self):
        start = _clock(self.device)
        self.watch.interval()
        c0 = _cost(self.fermion)
        stats = self._sweep()
        c1 = _cost(self.fermion)
        traj_res, traj_bad = self.watch.interval()
        swept = _clock(self.device)
        self.optimizer.zero_grad(set_to_none=True)
        result = self._backward()
        backward = _clock(self.device)
        loss, xi = result["loss"].detach(), result["xi"]
        flag = float(bool(torch.isfinite(loss).all()) and bool(torch.isfinite(xi).all())
                     and _finite_gradients([p for p in self.field.parameters() if p.requires_grad]))
        finite = torch.tensor(flag, device=self.device)
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        grad_norm, updated = self._optimizer_step(bool(finite.item()))

        with torch.no_grad():
            plaq = mean_plaquette(plaquette_fields(self.x, self.geometry.D), self.geometry.N)
        f64 = lambda v: v.detach().to(device=self.device, dtype=torch.float64).reshape(-1)
        columns = [f64(loss), f64(result["xi_gauge"]), f64(result["xi_fermion"]), f64(result["S_pf"]),
                   f64(plaq), self._labels().to(torch.float64), f64(stats["hmc_accepted"].to(torch.float64))]
        if "xi_loss" in result:
            columns.append(f64(result["xi_loss"]))
        gathered = self._gather(torch.stack(columns, dim=1)).cpu()
        labels = gathered[:, 5].round().to(torch.long)
        weights = self.rung_weights.weights()
        out = _rung_statistics(self.volume, self.fermion.n_components, labels, self.world_size, gathered[:, 0],
                               gathered[:, 1], gathered[:, 2], gathered[:, 3], gathered[:, 4],
                               xi_loss=gathered[:, 7] if "xi_loss" in result else None)
        self._update_rung_weights(out)  # the same gathered variances on every rank
        out["rung_weights"] = [round(float(v), 6) for v in weights]
        n_links = self.world_size - 1
        links = (torch.tensor(stats["link_accepted"] + stats["link_proposed"], dtype=torch.float64, device=self.device)
                 if self.rank == 0 else torch.zeros(2 * n_links, dtype=torch.float64, device=self.device))
        dist.broadcast(links, src=0)
        acc, prop = links[:n_links].cpu(), links[n_links:].cpu()
        loss_cost = result["solves"]
        nan = float("nan")
        # sums over the ranks: solves, iterations, unconverged; maxima: times, residuals, memory
        sums = torch.tensor([c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2], loss_cost["solves"],
                             loss_cost["cg_iterations"], loss_cost["cg_loop_iterations"], traj_bad,
                             loss_cost["unconverged_solves"]], dtype=torch.float64, device=self.device)
        dist.all_reduce(sums)
        residuals = torch.tensor([-1.0 if traj_res is None else traj_res,
                                  -1.0 if loss_cost["max_residual"] is None else loss_cost["max_residual"]],
                                 dtype=torch.float64, device=self.device)
        res_all = self._gather(residuals).view(self.world_size, 2).cpu()
        maxima = torch.tensor([swept - start, backward - swept, result["gauge_seconds"], loss_cost["seconds"],
                               torch.cuda.max_memory_allocated(self.device) / 2**30 if self.device.type == "cuda" else 0.0],
                              dtype=torch.float64, device=self.device)
        dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
        maxima = maxima.cpu()

        def nan_sticky(column):
            value = None
            for r in res_all[:, column].tolist():  # -1: no solve on that rank
                if r != r or r >= 0:
                    value = _nan_max(value, r)
            return value

        traj_max, loss_max = nan_sticky(0), nan_sticky(1)
        sums = sums.cpu().tolist()
        out.update({
            "swap_acceptance_by_edge": [float(v) for v in acc / prop.clamp_min(1.0)],
            "swap_acceptance": float(acc.sum() / prop.sum().clamp_min(1.0)) if n_links else nan,
            "hmc_acceptance": float(gathered[:, 6].mean()),
            "grad_norm": grad_norm, "optimizer_updated": updated, "updates": self.n_updates,
            "trajectory_solves": int(sums[0]), "trajectory_cg_iter": int(sums[1]),
            "trajectory_cg_applications": int(sums[2]),
            "loss_solves": int(sums[3]), "loss_cg_iter": int(sums[4]), "loss_cg_applications": int(sums[5]),
            "trajectory_max_residual": traj_max, "loss_max_residual": loss_max,
            "max_residual": _nan_max(traj_max, loss_max),
            "trajectory_unconverged_solves": int(sums[6]), "loss_unconverged_solves": int(sums[7]),
            "unconverged_solves": int(sums[6] + sums[7]),
            "sweep_s": round(float(maxima[0]), 4), "loss_s": round(float(maxima[1]), 4),
            "gauge_loss_s": round(float(maxima[2]), 4), "fermion_loss_s": round(float(maxima[3]), 4),
            "peak_memory_gb": round(float(maxima[4]), 2),
        })
        return out

    def state_dict(self):
        """State shared by all ranks, saved by rank 0 with the field."""
        return {"distributed": True, "world_size": self.world_size, "parameters": self.parameters.detach().cpu(),
                "parameter_matrix": self.pt.parameter_matrix.detach().cpu() if self.rank == 0 else None,
                "pt_step": int(self.pt._pt_step), "n_updates": self.n_updates,
                "optimizer": self.optimizer.state_dict(), "rung_weights": self.rung_weights.state_dict()}

    def shard_state_dict(self):
        """State of this rank: its chains, their labels and its random streams."""
        shard = {"rank": self.rank, "configs": self.x.detach().cpu(),
                 "local_parameters": self.pt.local_parameters.detach().cpu(),
                 "generator": self.generator.get_state(), "swap_rng": self.swap_rng.get_state(),
                 "torch_rng_state": torch.get_rng_state()}
        if self.device.type == "cuda":
            shard["cuda_rng_state"] = torch.cuda.get_rng_state(self.device)
        return shard

    def load_state_dict(self, state, shard):
        if not state.get("distributed") or int(state["world_size"]) != self.world_size:
            raise ValueError("checkpoint was not written by a distributed run on this many ranks")
        if not torch.equal(state["parameters"].cpu(), self.parameters.detach().cpu()):
            raise ValueError("checkpoint replica ladder does not match")
        if int(shard["rank"]) != self.rank or tuple(shard["configs"].shape) != tuple(self.x.shape):
            raise ValueError("checkpoint shard does not belong to this rank")
        if self.rank == 0:
            self.pt.parameter_matrix.copy_(state["parameter_matrix"].to(self.pt.parameter_matrix))
        self.pt._scatter_parameters()
        if not torch.equal(self.pt.local_parameters.cpu(), shard["local_parameters"].to(self.pt.local_parameters.dtype)):
            raise ValueError("checkpoint chain labels disagree with the replica ladder state")
        self.pt._pt_step = int(state["pt_step"])
        self.target.set_parameter(self.pt.local_parameters.to(torch.float64).cpu())
        self.x = shard["configs"].to(device=self.device, dtype=self.x.dtype)
        self.generator.set_state(shard["generator"])
        self.swap_rng.set_state(shard["swap_rng"])
        self.n_updates = int(state["n_updates"])
        self.optimizer.load_state_dict(state["optimizer"])
        if "rung_weights" in state:
            self.rung_weights.load_state_dict(state["rung_weights"])
        torch.set_rng_state(shard["torch_rng_state"].cpu())
        if self.device.type == "cuda" and "cuda_rng_state" in shard:
            torch.cuda.set_rng_state(shard["cuda_rng_state"], self.device)
