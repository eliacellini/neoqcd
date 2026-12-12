"""Opt-in fused kernels for Hasenbusch mass preconditioning (N_f = 2 even-odd Wilson).

`fast_terms.FastHasenbuschHamiltonian` (ratio term, heavy term, gauge action) with the fused hop of
`fused.py` and the molecular-dynamics kernels of `fused_hmc.py`, as `fused_hmc.FusedMDHamiltonian`
is for the plain two-flavour term. No new kernel code: both fermion terms are expressed through
the kernels of the plain term.

- Heavy term, S_1 = phi_1^dag (D_hat'^dag D_hat')^-1 phi_1: the plain term at kappa'
  (`FusedHeavyWilsonTerm` = `fused_hmc.FusedForceTwoFlavourWilson` at kappa_heavy): the same
  solve, the same fused CG step and the same force kernel with the scale 2 kappa'^2. Inside the
  Hamiltonian it uses the ratio term's heavy operator (`fast_terms.FastHeavyWilsonTerm` sharing,
  plus the same hop kernel and link layout).
- Ratio term, S_2 = chi^dag M^-1 chi, chi = D_hat'^dag phi_2, M = D_hat^dag D_hat
  (`FusedRatioWilsonTerm`). Its force (`hasenbusch.py`) is
      F = 2 G(c + Z c, X + W X),   c = kappa^2 Y - kappa'^2 phi_2,   Y = D_hat X,   X = M^-1 chi,
  with G = `HalfLatticeWilson.hopping_derivative`, W = H_oe and Z = (H^dag)_oe. G is linear in its
  first argument and c = kappa^2 c' with c' = Y - (kappa'^2 / kappa^2) phi_2, so
      F = 2 kappa^2 G(c' + Z c', X + W X),
  which is the plain term's force kernel (scale 2 kappa^2, fields (Y, Z Y, X, W X)) with Y
  replaced by c'. The ratio term therefore only overrides the fields (`_force_fields`): Y by the
  hop kernel with the axpy fused (as the plain term), c' = Y - (kappa'^2 / kappa^2) phi_2 by one
  torch axpy, Z c' by one dagger hop; `force`, `force_kick` (P - c F in the kernel pass) and the
  fallback rules are those of `FusedForceTwoFlavourWilson`.
- CG: every solve of both terms runs its iterations through `fused_hmc.FusedCGStep` when the
  "cg" component is on: the light solves of the ratio term (force and action, M X = chi), the heavy
  solve of its heat bath (D_hat'^dag D_hat' at `action_tol`) and the solves of the heavy term. The
  CG loop itself is untouched: the step reaches `lean_cg` / `mixed_precision_cg` through the `step`
  hook, read from the term's `_cg_step` as in `fast.FastTwoFlavourWilson._solve`.
- Gauge term: `fused_hmc.FusedWilsonGaugeAction`; the integrator: `fused_hmc.FusedHMC` with
  `md_hmc_target()`. In the nested layout every level holds one term, so every kick is fused into
  its force kernel (ratio and heavy: the fermion-force kernel; gauge: the gauge-force kernel, with
  the last kick before a move fused with the move); in the shared layout the [ratio, heavy] level
  sums the two kernel forces and kicks through the update kernel.

`FusedMDHasenbuschHamiltonian(beta, kappa, kappa_heavy, geometry, ..., md_kernels, md_target,
md_strict, kernel=..., link_layout=..., strict=...)`: the arguments of `FastHasenbuschHamiltonian`
plus those of `FusedMDHamiltonian`. With every component off (md_kernels "none" or md_target None)
the terms are `FastRatioWilsonTerm` / `FastHeavyWilsonTerm` on `FusedHalfLatticeWilson` operators
(the fused hop only) and the gauge term is `WilsonGaugeAction`; with the torch hop as well (kernel
"auto" on a CPU device), a trajectory is bitwise that of `FastHasenbuschHamiltonian`. Results with kernels agree with the torch
code to rounding, not bitwise (test/test_fermions_fused_hasenbusch.py). `main_hmc.py --fast
--kernel cuda|cpu|auto [--md-kernels ...] --kappa-heavy K'` runs it.

The force-solve options of `fast.FastTwoFlavourWilson` (force_guess "zero", force_tol, freeze) are
refused (ValueError) by both terms and the Hamiltonian: the ratio term's solve (`fast_terms`)
has neither the zero force guess nor the freeze, and main_hmc.py refuses --force-guess /
--force-tol with --kappa-heavy. Their default values (force_guess "last", force_tol None, freeze
None or False) are accepted and change nothing. `FastRatioWilsonTerm` itself also refuses solver
and reliable_delta other than the defaults, and `FusedRatioWilsonTerm` a cg_kernel other than
"step" (its solves always take the fused CG step).
"""

import contextlib

import torch

from neoqcd.fermions.fast_terms import _FAST_OPTIONS, FastHeavyWilsonTerm, FastRatioWilsonTerm
from neoqcd.fermions.fused_hmc import (
    FusedCGStep,
    FusedForceTwoFlavourWilson,
    FusedWilsonGaugeAction,
    fermion_force,
    parse_md_kernels,
)
from neoqcd.fermions.hasenbusch import HasenbuschHamiltonian
from neoqcd.fermions.hmc import Hamiltonian

__all__ = ["FusedHeavyWilsonTerm", "FusedRatioWilsonTerm", "FusedMDHasenbuschHamiltonian"]

# options of the fused hop operator (FusedTwoFlavourWilson), passed to both fermion terms
_FUSED_OPTIONS = ("kernel", "link_layout", "strict")
# force-solve options of FastTwoFlavourWilson and the values that leave the solves as before
_FORCE_SOLVE_DEFAULTS = {"force_guess": ("last",), "force_tol": (None,), "freeze": (None, False)}


def _refuse_force_solve_options(where, kwargs):
    """ValueError when `kwargs` sets force_guess, force_tol or freeze to anything but its default
    (module docstring); the defaults stay in `kwargs`."""
    given = [f"{k}={kwargs[k]!r}" for k, ok in _FORCE_SOLVE_DEFAULTS.items() if k in kwargs and kwargs[k] not in ok]
    if given:
        raise ValueError(f"{where}: {', '.join(given)} is not supported by the Hasenbusch terms (the ratio "
                         "term's solve has no zero force guess and no freeze); leave the defaults")


@contextlib.contextmanager
def _fused_cg(term, op):
    """The solves inside run their CG iterations through `FusedCGStep` when the term's "cg"
    component is on (the rule of `FusedForceTwoFlavourWilson._solve`, as a context for solves that
    do not go through the plain `_solve`); `cg_kernel_used` then reports the path taken."""
    step = None
    if term._cg_choice.target is not None:
        backend = term._cg_choice.backend(op.device, term.geometry, torch.complex128)
        if backend is not None:
            key = str(op.device)
            if key not in term._cg_steps:
                term._cg_steps[key] = FusedCGStep(backend, op.device)
            step = term._cg_steps[key]
    calls = step.calls if step is not None else 0
    term._cg_step = step
    try:
        yield
    finally:
        term._cg_step = None
        ran = step is not None and step.calls > calls
        term._cg_choice.last_used = term._cg_choice.target if ran else "torch"


def _same_hop(a, b):
    """True when two fused terms build their operators with the same hop kernel and layout."""
    return (getattr(a, "kernel", None), getattr(a, "link_layout", None), getattr(a, "strict", None)) == (
        getattr(b, "kernel", None), getattr(b, "link_layout", None), getattr(b, "strict", None))


class FusedHeavyWilsonTerm(FastHeavyWilsonTerm, FusedForceTwoFlavourWilson):
    """`fast_terms.FastHeavyWilsonTerm` with the fused hop and the MD kernels of the plain term:
    `fused_hmc.FusedForceTwoFlavourWilson` at kappa_heavy (fused CG step, force kernel, fused kick).

    Arguments: kappa_heavy, geometry and those of `FusedForceTwoFlavourWilson` (md_target,
    md_strict, cg_target, kernel, link_layout, strict, solver settings). Inside
    `FusedMDHasenbuschHamiltonian` its operator is the ratio term's heavy operator whenever kappa,
    time_sign, colour product, geometry, hop kernel and link layout agree (checked at every call),
    otherwise it builds its own. The force-solve options are refused (module docstring).
    """

    def __init__(self, kappa_heavy, geometry, **kwargs):
        _refuse_force_solve_options("FusedHeavyWilsonTerm", kwargs)
        super().__init__(kappa_heavy, geometry, **kwargs)

    def operator(self, U):
        src = self._share_with
        if src is not None and not _same_hop(self, src):
            return FusedForceTwoFlavourWilson.operator(self, U)
        return FastHeavyWilsonTerm.operator(self, U)


class FusedRatioWilsonTerm(FastRatioWilsonTerm, FusedForceTwoFlavourWilson):
    """`fast_terms.FastRatioWilsonTerm` with the fused hop, the fused CG step and the fermion-force
    kernel (module docstring: the force is the plain kernel's with the first field c').

    Arguments: kappa, kappa_heavy, geometry and those of `FusedForceTwoFlavourWilson`. Heat bath,
    action, force, refresh guard and stats are those of `FastRatioWilsonTerm` (same draws); the paths
    taken are reported as for the plain term (`force_kernel_used`, `cg_kernel_used`,
    `last_kick_fused`). The heavy operator shares the light one's gathered links and, with the
    compiled "soa" layout, its site-fastest copy of them (no second copy per configuration). The
    force-solve options are refused (module docstring).
    """

    def __init__(self, kappa, kappa_heavy, geometry, **kwargs):
        _refuse_force_solve_options("FusedRatioWilsonTerm", kwargs)
        if kwargs.get("cg_kernel", "step") != "step":  # _fused_cg always runs FusedCGStep
            raise ValueError(f"FusedRatioWilsonTerm: cg_kernel={kwargs['cg_kernel']!r} is not supported (its "
                             "solves use the fused CG step, cg_kernel 'step'); leave the default")
        super().__init__(kappa, kappa_heavy, geometry, **kwargs)

    # ---- operators ---------------------------------------------------------------------------
    def heavy_operator(self, U):
        heavy = FastRatioWilsonTerm.heavy_operator(self, U)
        if getattr(heavy, "_links_soa", 0) is None and getattr(heavy, "compiled", False) and heavy.link_layout == "soa":
            light = self.operator(U)
            if light.dtype == heavy.dtype and light._links[0] is heavy._links[0]:
                light._kernel_links(0)  # builds the "soa" copy of both parities once
                heavy._links_soa = light._links_soa
        return heavy

    # ---- solves ------------------------------------------------------------------------------
    def _solve(self, op, tol):
        """Light solve M X = chi (`FastRatioWilsonTerm._solve`) with the fused CG step when "cg" is on."""
        with _fused_cg(self, op):
            return FastRatioWilsonTerm._solve(self, op, tol)

    def refresh(self, U, generator=None):
        """`FastRatioWilsonTerm.refresh` (one heavy solve at action_tol) with the fused CG step."""
        with _fused_cg(self, self.operator(U)):
            FastRatioWilsonTerm.refresh(self, U, generator)

    # ---- force -------------------------------------------------------------------------------
    def _force_fields(self, op, X):
        """(c', Z c', X, W X) with c' = D_hat X - (kappa'^2 / kappa^2) phi_2 (module docstring), for
        the force kernel with the scale 2 kappa^2 of the light operator `op`."""
        heavy = self.heavy_operator(op.U)
        phi = self._require_phi()
        W = op.hop(X, 1)
        if getattr(op, "compiled", False):
            c = op._hop_kernel(W, 0, scale=op._scale_neg_k2, add=X)
        else:
            c = op.hop(W, 0).mul_(-op._k2).add_(X)
        c.addcmul_(phi, (heavy._k2 / op._k2).to(c.dtype), value=-1)
        Z = op.hop(c, 1, dagger=True)
        return c, Z, X, W

    def _torch_force(self, op, X):
        """The force of `FastRatioWilsonTerm.force` from its solution X (torch arithmetic)."""
        heavy = self.heavy_operator(op.U)
        W = op.hop(X, 1)
        Y = op.hop(W, 0).mul_(-op._k2).add_(X)
        c = Y.mul_(op._k2).sub_(heavy._k2 * self._phi_h)
        Zc = op.hop(c, 1, dagger=True)
        return 2.0 * op.hopping_derivative(c, Zc, X, W)

    def force_from_solution(self, op, X):
        """The ratio force from the light solution X (kernel when it runs here, else torch)."""
        backend = self._force_backend(op)
        if backend is None:
            self._force_choice.last_used = "torch"
            return self._torch_force(op, X)
        self._force_choice.last_used = backend.target
        return fermion_force(op, *self._force_fields(op, X), 2.0 * op.kappa ** 2, backend=backend)

    def force(self, U):
        """2 G(c + Z c, X + W X) (`FastRatioWilsonTerm.force`): one light solve, then the kernel."""
        self.stats["force_calls"] += 1
        op = self.operator(U)
        X = self._solve_as("force", op, self.force_tolerance)  # = solver_tol (force_tol refused), as force_kick
        return self.force_from_solution(op, X)

    # force_kick is FusedForceTwoFlavourWilson's: one light solve (self._solve), then the force kernel
    # with self._force_fields and the scale 2 kappa^2, the kick in the same pass.


class FusedMDHasenbuschHamiltonian(HasenbuschHamiltonian):
    """`FastHasenbuschHamiltonian` with the fused hop and the MD kernels of `md_kernels`.

    Same arguments, layouts and validation as `HasenbuschHamiltonian` / `FastHasenbuschHamiltonian`
    (the fast options precision, check_every, inner_tol, max_outer, colour_product in
    `fermion_kwargs` for both fermion terms and in `heavy_kwargs` for the heavy one), plus:
    `md_kernels` (components of `fused_hmc.MD_COMPONENTS`, `parse_md_kernels`) run through the
    compiled target `md_target` ("cuda" or "cpu"; None: none of them) with `md_strict`:
    "gauge_force" for the gauge term (`FusedWilsonGaugeAction`), "fermion_force" and "cg" for both
    fermion terms (`FusedRatioWilsonTerm`, `FusedHeavyWilsonTerm`), "update" for the integrator
    (`FusedHMC(target=ham.md_hmc_target())`); and the fused hop options `kernel`, `link_layout`,
    `strict` of `FusedTwoFlavourWilson` (both terms; in `heavy_kwargs` for the heavy term only,
    which then builds its own operator). The heavy term uses the ratio term's heavy operator.
    """

    def __init__(self, beta, kappa, kappa_heavy, geometry, n_ratio_substeps=None, n_heavy_substeps=None,
                 n_gauge_substeps=None, layout="nested", plaquette_weights=None, heavy_kwargs=None, md_kernels=(),
                 md_target=None, md_strict=False, **fermion_kwargs):
        self.md_kernels = parse_md_kernels(md_kernels)
        self.md_target = md_target
        self.md_strict = bool(md_strict)
        options = _FAST_OPTIONS + _FUSED_OPTIONS
        hk = dict(heavy_kwargs or {})
        # the force-solve options: refused, or their defaults dropped (the reference terms do not take them)
        for where, kw in (("FusedMDHasenbuschHamiltonian", fermion_kwargs),
                          ("FusedMDHasenbuschHamiltonian heavy_kwargs", hk)):
            _refuse_force_solve_options(where, kw)
            for k in _FORCE_SOLVE_DEFAULTS:
                kw.pop(k, None)
        extra = {k: fermion_kwargs.pop(k) for k in options if k in fermion_kwargs}
        extra_heavy = {k: hk.pop(k) for k in options if k in hk}
        # the reference constructor validates the arguments and the layout (its terms are replaced below)
        super().__init__(beta, kappa, kappa_heavy, geometry, n_ratio_substeps=n_ratio_substeps,
                         n_heavy_substeps=n_heavy_substeps, n_gauge_substeps=n_gauge_substeps, layout=layout,
                         plaquette_weights=plaquette_weights, heavy_kwargs=hk, **fermion_kwargs)

        def target(component):
            return md_target if component in self.md_kernels else None

        md = dict(md_target=target("fermion_force"), md_strict=self.md_strict, cg_target=target("cg"))
        self.ratio = FusedRatioWilsonTerm(kappa, kappa_heavy, geometry, **fermion_kwargs, **extra, **md)
        heavy_args = dict(fermion_kwargs)
        heavy_args.update(extra)
        heavy_args.update(hk)
        heavy_args.update(extra_heavy)
        self.heavy = FusedHeavyWilsonTerm(kappa_heavy, geometry, **heavy_args, **md)
        self.heavy._share_with = self.ratio
        self.gauge = FusedWilsonGaugeAction(beta, geometry, plaquette_weights, target=target("gauge_force"),
                                            strict=self.md_strict)
        terms = {"ratio": self.ratio, "heavy": self.heavy, "gauge": self.gauge}
        # [ratio] > [heavy] > [gauge]
        #   ><(((('>  ><(((('>  ><(((('>   three shoals, three time scales
        Hamiltonian.__init__(self, [([terms[n] for n in names], s) for names, s in self.layout])

    def md_hmc_target(self):
        """The `FusedHMC` target of the "update" component (None when it is off)."""
        return self.md_target if "update" in self.md_kernels else None
