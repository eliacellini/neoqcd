"""One parametric joint action for N_f = 2 Wilson fermions, three protocol parameters.

    S(U, phi; lambda) = S_g(U; beta, bc) + S_pf(U, phi; kappa),

with lambda one of "beta", "kappa", "bc" (chosen by `parameter_name`), the other two parameters
fixed at construction (phase 3/4 of fermions_plan.md, "Tre protocolli, una interfaccia").

- S_g is `neoqcd.theory.Wilson_action` (via `hmc.WilsonGaugeAction`), with the defect weights of
  `theory.plaquette_weight`: the link coupling is c = defect_mask[0] + defect_mask[1] * bc and the
  weight of a plaquette is the product of the c of its four links. The defect is gauge-only
  (Bonanno et al., arXiv:2404.14151): the fermions never see bc.
- S_pf = phi^dagger (D_hat^dagger D_hat)^-1 phi (`pseudofermion.TwoFlavourWilson`, even-odd by
  default). The pseudofermion field phi is state: it lives in the one fermion term held by the
  action (`QCDAction.fermion`), is drawn by `refresh` and by every HMC trajectory, and is shared
  with the Hamiltonians built by `hamiltonian(parameter)`.

Cost of a jump at fixed fields, S(U, phi; p_new) - S(U, phi; p_old) (`action_difference`):
- beta: (p_new - p_old) dS_g/dbeta = (p_new - p_old) S_g(U; beta = 1, bc), no solve;
- kappa: S_pf(kappa_new) - S_pf(kappa_old) at fixed phi, two CG solves (the NE-MCMC driver
  keeps S at the old value and spends one);
- bc: gauge only, sum over plaquettes of (beta/N) (w_old - w_new) Re tr U_p, no solve.

Parameters are a float or a (B,) tensor (one value per configuration). For bc a (B,) tensor gives
per-configuration plaquette weights of shape (B,) + lattice (`bc_plaquette_weights`), which
`hmc.WilsonGaugeAction` accepts as they are.

Staggered fermions (`QCDAction(..., fermions="staggered", mass=m)`): the fermion term is
`ParametricStaggeredPseudofermion` (one even-site field, N_f = 2^(D/2), see
`staggered_pseudofermion`), S_pf = phi^dagger M_ee(m)^-1 phi, and the mass protocol replaces the
kappa one: parameter_name in {"beta", "mass", "bc"} ("kappa" is rejected for staggered, "mass" for
Wilson). A mass jump at fixed fields is S_pf(m_new) - S_pf(m_old), two CG solves of M_ee (the
NE-MCMC driver spends one, as for kappa); beta and bc are unchanged (gauge only, no solve). Z(m) is
proportional to int dU det M_ee(m) exp(-S_g).

Fast path (`QCDAction(..., fast=True)`, Wilson only): the fermion term is
`ParametricFastTwoFlavourWilson`, the same set_kappa / set_phi / cache rules on top of
`fast.FastTwoFlavourWilson`. Its operator (half-lattice links) is cached per links tensor and per
VALUE of kappa, so a kappa change rebuilds it and a kappa jump still costs one solve; phi and X are
stored on the even sites only but read and written as full-lattice tensors.

Fused kernels (`QCDAction(..., fast=True, kernel="cuda"|"cpu"|"auto"|"loop", md_kernels=...)`,
Wilson only, opt-in): the fermion term is `ParametricFusedTwoFlavourWilson`, the fast parametric term
with the fused hop of `fused.FusedTwoFlavourWilson` and, per component of `md_kernels`
(`fused_hmc.MD_COMPONENTS`), the fermion-force kernel and the CG kernels of
`fused_hmc.FusedForceTwoFlavourWilson` on the compiled target `md_target` ("cuda" or "cpu"); with
"gauge_force" the gauge term of every Hamiltonian is `fused_hmc.FusedWilsonGaugeAction` (the defect
weights, per-configuration bc included, go to the kernel); "update" is the integrator's
(`md_hmc_target()`, used by `rex.FermionREXTarget.hmc` for `fused_hmc.FusedHMC`). The kernel options
(`FUSED_OPTIONS`) are those of main_hmc.py's `build_hamiltonian` and are refused without fast=True;
actions, action differences and the bc jump are unchanged (the kernels only replace the hop, the
forces, the CG algebra and the link updates, to rounding).
Staggered fermions take only the MD kernels that do not depend on the fermion
(`QCDAction(..., fermions="staggered", md_kernels=..., md_target=..., md_strict=...)`, no fast, no
kernel: `STAGGERED_FUSED_OPTIONS`): "gauge_force" (the gauge term above) and "update" (the
integrator's); "all" means these two, "fermion_force" and "cg" are refused (Wilson kernels), and so
are the hop options. The staggered term, its solves and its force are unchanged.

kappa updates: `ParametricTwoFlavourWilson` is a `TwoFlavourWilson` with `set_kappa`. Nothing is
cached per kappa in TwoFlavourWilson (the Dirac operator is rebuilt from `self.kappa` at every
call), so changing kappa costs nothing; the only kappa-dependent cache is eta^dagger eta = S_pf at
the refresh links, which this subclass uses only while kappa equals the kappa of the refresh. The
last CG solution X is kept across kappa changes as the initial guess (it is a good one for nearby
kappa and only affects the iteration count).
"""

import torch

from neoqcd.fermions._gauge import plaquette_fields
from neoqcd.fermions.fast import FastTwoFlavourWilson, to_half
from neoqcd.fermions.fused import DEFAULT_LINK_LAYOUT
from neoqcd.fermions.fused_hmc import FusedForceTwoFlavourWilson, FusedWilsonGaugeAction, parse_md_kernels
from neoqcd.fermions.hmc import Hamiltonian, WilsonGaugeAction
from neoqcd.fermions.pseudofermion import TwoFlavourWilson
from neoqcd.fermions.staggered_pseudofermion import StaggeredPseudofermion

__all__ = ["PARAMETER_NAMES", "STAGGERED_PARAMETER_NAMES", "FERMION_TYPES", "FAST_OPTIONS", "FUSED_OPTIONS",
           "STAGGERED_FUSED_OPTIONS",
           "bc_link_couplings", "bc_plaquette_weights", "ParametricTwoFlavourWilson", "ParametricFastTwoFlavourWilson",
           "ParametricFusedTwoFlavourWilson", "ParametricStaggeredPseudofermion", "JointHamiltonian", "QCDAction"]

PARAMETER_NAMES = ("beta", "kappa", "bc")  # Wilson fermions (the default)
STAGGERED_PARAMETER_NAMES = ("beta", "mass", "bc")
FERMION_TYPES = ("wilson", "staggered")
# keyword arguments of FastTwoFlavourWilson that the reference term does not take
FAST_OPTIONS = ("precision", "check_every", "inner_tol", "max_outer", "colour_product", "force_guess", "force_tol",
                "freeze")
# fused kernels (module doc): hop kernel, its link layout and strictness, MD components and their target
FUSED_OPTIONS = ("kernel", "link_layout", "strict", "md_kernels", "md_target", "md_strict")
# those that staggered fermions take (no fused staggered hop; md_kernels: fused_hmc.GAUGE_MD_COMPONENTS)
STAGGERED_FUSED_OPTIONS = ("md_kernels", "md_target", "md_strict")


def _as_parameter(value):
    """A float for scalars (python numbers, 0-dim or one-element tensors), else a float64 (B,) tensor.

    The tensor is always a copy: it never shares storage with the caller's tensor, so an in-place
    change of that tensor cannot change a stored parameter or a cache tag (the refresh caches of
    `ParametricTwoFlavourWilson` and `ParametricStaggeredPseudofermion` are keyed by it)."""
    if torch.is_tensor(value):
        if value.numel() == 1:
            return float(value.reshape(-1)[0].item())
        if value.dim() != 1:
            raise ValueError(f"a parameter must be a scalar or a (B,) tensor, got shape {tuple(value.shape)}")
        return value.detach().to(torch.float64).clone()
    return float(value)


def _same_parameter(a, b):
    if a is None or b is None:
        return False
    if torch.is_tensor(a) or torch.is_tensor(b):
        a, b = torch.as_tensor(a, dtype=torch.float64), torch.as_tensor(b, dtype=torch.float64)
        return bool(torch.equal(*torch.broadcast_tensors(a, b)))
    return float(a) == float(b)


def bc_link_couplings(defect_mask, bc):
    """c = defect_mask[0] + defect_mask[1] * bc on the links: (D,) + lattice for a scalar bc,
    (B, D) + lattice for a (B,) tensor."""
    bc = _as_parameter(bc)
    if torch.is_tensor(bc):
        view = (-1,) + (1,) * (defect_mask.dim() - 1)
        bc = bc.to(dtype=defect_mask.dtype, device=defect_mask.device).view(view)
        return defect_mask[0].unsqueeze(0) + defect_mask[1].unsqueeze(0) * bc
    return defect_mask[0] + defect_mask[1] * bc


def bc_plaquette_weights(defect_mask, bc, D):
    """Plaquette weights {(mu, nu): w} (mu < nu) of `theory.Wilson_action` with `defect_par = bc`.

    w_{mu nu}(x) = c_mu(x) c_nu(x + mu) c_mu(x + nu) c_nu(x) as in `theory.plaquette_weight`
    (x + mu = roll by +1 along the axis of mu). Shape lattice for a scalar bc, (B,) + lattice for a
    (B,) tensor (batched defect weights, kept local to this module).
    """
    c = bc_link_couplings(defect_mask, bc)
    link_axis = c.dim() - D - 1  # 0 (scalar bc) or 1 (batched)
    weights = {}
    for nu in range(1, D):
        for mu in range(nu):
            c_mu, c_nu = c.select(link_axis, mu), c.select(link_axis, nu)
            weights[(mu, nu)] = (c_mu * torch.roll(c_nu, 1, dims=-D + mu)
                                 * torch.roll(c_mu, 1, dims=-D + nu) * c_nu)
    return weights


class _ParametricKappa:
    """set_kappa / set_phi and the kappa-tagged refresh cache, shared by the reference and the fast
    parametric Wilson terms (mixed in before `TwoFlavourWilson` or `FastTwoFlavourWilson`)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.kappa = _as_parameter(self.kappa)  # private copy (cache tags compare by value)
        self._refresh_kappa = None

    def set_kappa(self, kappa):
        self.kappa = _as_parameter(kappa)

    def set_phi(self, phi):
        """Install a pseudofermion field (e.g. carried by a `FieldState`); drops the refresh cache."""
        self.phi = phi
        self.X = None
        self._refresh_links = None
        self._refresh_action = None
        self._refresh_kappa = None

    def refresh(self, U, generator=None):
        super().refresh(U, generator)
        self._refresh_kappa = self.kappa

    def action_difference(self, U_old, U_new):
        if _same_parameter(self.kappa, self._refresh_kappa):
            return super().action_difference(U_old, U_new)
        return self.action(U_new) - self.action(U_old)


class ParametricTwoFlavourWilson(_ParametricKappa, TwoFlavourWilson):
    """`TwoFlavourWilson` whose kappa can change between calls at fixed phi (module doc)."""


class ParametricFastTwoFlavourWilson(_ParametricKappa, FastTwoFlavourWilson):
    """`ParametricTwoFlavourWilson` on the fast path (`fast.FastTwoFlavourWilson`: half-lattice
    operator, lean / mixed-precision CG), for `QCDAction(..., fast=True)`.

    Same interface and cache rules: kappa is a private copy (`set_kappa`), the operator cache of
    the fast term is keyed by the value of kappa (so a kappa change rebuilds the operator, a kappa
    jump costs the one solve of the action), and eta^dagger eta of the refresh is reused only while
    kappa equals the kappa of the refresh. `phi` / `X` read and write full-lattice tensors (odd
    sites zero, the layout of the reference even-odd term), so `FieldState.phi` and checkpoints are
    interchangeable with the reference path; `set_phi` refuses a field with nonzero odd sites
    (it would be silently dropped by the half-lattice storage).
    """

    def set_phi(self, phi):
        if phi is not None:
            odd = to_half(phi, self.geometry, 1)
            if bool((odd != 0).any()):
                raise ValueError("the even-odd pseudofermion field must vanish on the odd sites")
        super().set_phi(phi)


class ParametricFusedTwoFlavourWilson(ParametricFastTwoFlavourWilson, FusedForceTwoFlavourWilson):
    """`ParametricFastTwoFlavourWilson` with the fused kernels of `fused_hmc.FusedForceTwoFlavourWilson`
    (fused hop `kernel` / `link_layout` / `strict`; fermion-force kernel `md_target`, CG kernels
    `cg_target`, `md_strict`), for `QCDAction(..., fast=True, kernel=...)`.

    Same set_kappa / set_phi / cache rules as the fast parametric term (it is one: isinstance of
    `ParametricFastTwoFlavourWilson`); MRO: this class, ParametricFastTwoFlavourWilson,
    _ParametricKappa, FusedForceTwoFlavourWilson, FusedTwoFlavourWilson, FastTwoFlavourWilson, so the
    operator, the solves and the force are the fused ones. With md_target = cg_target = None it is
    `FusedTwoFlavourWilson` with set_kappa / set_phi.
    """


class ParametricStaggeredPseudofermion(StaggeredPseudofermion):
    """`StaggeredPseudofermion` whose mass can change between calls at fixed phi.

    Nothing is cached per mass in the base class except S_pf at the refresh links, which (unlike
    the Wilson eta^dagger eta) needs a solve and is computed lazily by `action_difference` at
    whatever mass is current at that moment. Here that cached value is keyed by the mass it was
    computed at: it is reused only while the current mass equals that mass, otherwise it is
    recomputed (one solve) at the current mass. The last CG solution X is kept across mass changes
    as the initial guess (only affects the iteration count).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mass = _as_parameter(self.mass)
        self._refresh_action_mass = None

    def set_mass(self, mass):
        self.mass = _as_parameter(mass)

    def set_phi(self, phi):
        """Install a pseudofermion field (e.g. carried by a `FieldState`); drops the refresh cache."""
        self.phi = phi
        self.X = None
        self._refresh_links = None
        self._refresh_version = None
        self._refresh_action = None
        self._refresh_action_mass = None

    def refresh(self, U, generator=None):
        super().refresh(U, generator)
        self._refresh_action_mass = None

    def action_difference(self, U_old, U_new):
        """S_pf(U_new) - S_pf(U_old) at fixed phi and the current mass; the refresh-links value is
        cached per mass (class doc)."""
        S_new = self.action(U_new)
        if U_old is self._refresh_links and U_old._version == self._refresh_version:
            if self._refresh_action is None or not _same_parameter(self.mass, self._refresh_action_mass):
                self._refresh_action = self.action(U_old)
                self._refresh_action_mass = self.mass
            S_old = self._refresh_action
        else:
            S_old = self.action(U_old)
        return S_new - S_old


class JointHamiltonian(Hamiltonian):
    """Fermion term on the outer level, gauge term on the inner one (as `TwoFlavourHamiltonian`),
    but with a given (shared) fermion term. Attributes `fermion` and `gauge`."""

    def __init__(self, fermion, gauge, n_gauge_substeps=1):
        self.fermion = fermion
        self.gauge = gauge
        super().__init__([([fermion], 1), ([gauge], n_gauge_substeps)])


class QCDAction:
    """S(U, phi; lambda) = S_g(U; beta, bc) + S_pf(U, phi; kappa or mass), lambda = `parameter_name`.

    Args:
        geometry: `lattice.Geometry`.
        parameter_name: "beta", "kappa" or "bc" (Wilson), "beta", "mass" or "bc" (staggered), the
            protocol parameter.
        beta, kappa: couplings; the one named by `parameter_name` is the initial parameter value.
            kappa is required for Wilson fermions and must be None for staggered ones.
        fermions: "wilson" (default, N_f = 2 `TwoFlavourWilson`) or "staggered" (one even-site
            staggered field, N_f = 2^(D/2), `StaggeredPseudofermion`).
        mass: staggered bare mass (required for "staggered", must be None for "wilson").
        bc: defect parameter (default 1, no defect); needs `defect_mask` (shape (2, D) + lattice,
            the layout of `utils.Defect`/`DefectMCMCAdapter`) unless bc stays 1 and the protocol
            is not "bc".
        n_gauge_substeps: inner gauge steps per outer fermion step of the Hamiltonians.
        fast: Wilson only: the fermion term is `ParametricFastTwoFlavourWilson` (half-lattice
            operator and lean CG of `fast.py`; same physics, action and force to the solver
            tolerance, the same heat-bath draws); it then also takes `FAST_OPTIONS` (precision,
            check_every, inner_tol, max_outer, colour_product; force_guess, force_tol, freeze of
            the force solves), which are refused without it.
            `hamiltonian(p)` is then the fast two-level Hamiltonian (fast fermion term outside,
            gauge inside, as `fast.FastTwoFlavourHamiltonian`). ValueError for staggered fermions.
        kernel, link_layout, strict, md_kernels, md_target, md_strict (`FUSED_OPTIONS`, need
            fast=True; module doc): kernel None or "off" (default) keeps the fast term; otherwise the
            fermion term is `ParametricFusedTwoFlavourWilson` with that hop kernel, and the
            components of `md_kernels` (needs a kernel other than "loop") run on `md_target`
            ("cuda", "cpu" or None: the torch code, as `fused_hmc.FusedMDHamiltonian`).
            Staggered: md_kernels, md_target, md_strict only, without fast and kernel; the
            components gauge_force and update ("all" = both; module doc).
        Extra keyword arguments go to `TwoFlavourWilson` (time_sign, even_odd, solver_tol, ...,
        on_unconverged), `FastTwoFlavourWilson` (the same plus FAST_OPTIONS) or
        `StaggeredPseudofermion` (time_sign, solver_tol, action_tol, max_iter, reuse_guess).

    Interface (that of a target for distributedPT/Flow):
        set_parameter(value), parameter;
        action(U, parameter=None) -> (B,)                 needs phi (call `refresh` first);
        gauge_action(U, parameter=None), fermion_action(U, parameter=None);
        action_difference(U, p_old, p_new) -> (B,)        at fixed (U, phi), see module doc;
        refresh(U, generator)                             phi heat bath at the current parameter;
        hamiltonian(parameter=None) -> JointHamiltonian   for the HMC blocks;
        phi (get/set), fermion (the shared ParametricTwoFlavourWilson or
        ParametricStaggeredPseudofermion, holding phi and its stats);
        fermions ("wilson"/"staggered"), fermion_parameter_name ("kappa"/"mass").
    `hamiltonian(p)` sets the current parameter to p, because its fermion term is the shared one.
    """

    def __init__(self, geometry, parameter_name, beta, kappa=None, bc=1.0, defect_mask=None,
                 n_gauge_substeps=1, fermions="wilson", mass=None, fast=False, **fermion_kwargs):
        if fermions not in FERMION_TYPES:
            raise ValueError(f"fermions must be one of {FERMION_TYPES}, got {fermions!r}")
        fast = bool(fast)
        if fast and fermions != "wilson":
            raise ValueError("fast=True is for Wilson fermions only (no fast staggered term)")
        extra = sorted(k for k in FAST_OPTIONS if k in fermion_kwargs)
        if extra and not fast:
            raise ValueError(f"{extra} are options of the fast path: pass fast=True")
        if fast and not fermion_kwargs.get("even_odd", True):
            raise ValueError("fast=True is even-odd only")
        fused = {k: fermion_kwargs.pop(k) for k in FUSED_OPTIONS if k in fermion_kwargs}
        fused = {k: v for k, v in fused.items() if v is not None}  # None = not given
        kernel = fused.pop("kernel", None)
        kernel = None if kernel == "off" else kernel
        self.md_kernels = parse_md_kernels(fused.get("md_kernels"), fermions=fermions)
        if fermions == "staggered":  # no fused staggered operator: only the fermion-independent MD kernels
            hop = sorted(k for k in fused if k not in STAGGERED_FUSED_OPTIONS) + (["kernel"] if kernel else [])
            if hop:
                raise ValueError(f"{hop}: the fused hop is Wilson only; staggered fermions take "
                                 f"{list(STAGGERED_FUSED_OPTIONS)} (md_kernels gauge_force, update)")
        elif (kernel is not None or fused) and not fast:
            raise ValueError(f"{sorted(fused) + (['kernel'] if kernel else [])} are options of the fused kernels: "
                             "pass fast=True and a kernel")
        elif kernel is None and fused:
            raise ValueError(f"{sorted(fused)} need a fused hop kernel (kernel='cuda', 'cpu', 'auto' or 'loop')")
        elif self.md_kernels and kernel == "loop":
            raise ValueError("md_kernels need a compiled hop kernel ('cuda', 'cpu' or 'auto'), not 'loop'")
        self.fast = fast
        self.kernel = kernel
        self.md_target = fused.get("md_target") if self.md_kernels else None
        self.md_strict = bool(fused.get("md_strict", False))
        names = PARAMETER_NAMES if fermions == "wilson" else STAGGERED_PARAMETER_NAMES
        if parameter_name not in names:
            raise ValueError(f"parameter_name must be one of {names} for {fermions} fermions, got {parameter_name!r}")
        if fermions == "wilson":
            if kappa is None:
                raise ValueError("Wilson fermions need kappa")
            if mass is not None:
                raise ValueError("mass is a staggered parameter: Wilson fermions take kappa (use fermions='staggered')")
        else:
            if mass is None:
                raise ValueError("staggered fermions need mass")
            if kappa is not None:
                raise ValueError("kappa is a Wilson parameter: staggered fermions take mass")
        self.geometry = geometry
        self.fermions = fermions
        self.fermion_parameter_name = "kappa" if fermions == "wilson" else "mass"
        self.parameter_name = parameter_name
        self.beta = _as_parameter(beta)
        self.kappa = None if kappa is None else _as_parameter(kappa)
        self.mass = None if mass is None else _as_parameter(mass)
        self.bc = _as_parameter(bc)
        if defect_mask is not None:
            defect_mask = torch.as_tensor(defect_mask, dtype=torch.float64)
            expected = (2, geometry.D) + geometry.lattice
            if tuple(defect_mask.shape) != expected:
                raise ValueError(f"defect_mask must have shape {expected}, got {tuple(defect_mask.shape)}")
        elif parameter_name == "bc":
            raise ValueError("a bc protocol needs a defect_mask")
        self.defect_mask = defect_mask
        self.n_gauge_substeps = int(n_gauge_substeps)
        if fermions == "wilson" and kernel is not None:
            self.fermion = ParametricFusedTwoFlavourWilson(
                self.kappa, geometry, kernel=kernel, link_layout=fused.get("link_layout") or DEFAULT_LINK_LAYOUT,
                strict=bool(fused.get("strict", False)), md_target=self._md_component("fermion_force"),
                md_strict=self.md_strict, cg_target=self._md_component("cg"), **fermion_kwargs)
        elif fermions == "wilson":
            cls = ParametricFastTwoFlavourWilson if fast else ParametricTwoFlavourWilson
            self.fermion = cls(self.kappa, geometry, **fermion_kwargs)
        else:
            self.fermion = ParametricStaggeredPseudofermion(self.mass, geometry, **fermion_kwargs)

    # ---- parameter -------------------------------------------------------------------------
    @property
    def parameter(self):
        return getattr(self, self.parameter_name)

    def set_parameter(self, value):
        setattr(self, self.parameter_name, _as_parameter(value))
        if self.parameter_name == self.fermion_parameter_name:
            self._set_fermion_parameter(getattr(self, self.parameter_name))

    def _set_fermion_parameter(self, value):
        if self.fermions == "wilson":
            self.fermion.set_kappa(value)
        else:
            self.fermion.set_mass(value)

    def _get_fermion_parameter(self):
        return self.fermion.kappa if self.fermions == "wilson" else self.fermion.mass

    def _couplings(self, parameter):
        """(beta, kappa, bc) with the protocol parameter replaced by `parameter` if given; for
        staggered fermions the middle entry is the mass."""
        f = self.fermion_parameter_name
        c = {"beta": self.beta, f: getattr(self, f), "bc": self.bc}
        if parameter is not None:
            c[self.parameter_name] = _as_parameter(parameter)
        return c["beta"], c[f], c["bc"]

    # ---- pseudofermion state ---------------------------------------------------------------
    @property
    def phi(self):
        return self.fermion.phi

    @phi.setter
    def phi(self, value):
        self.fermion.set_phi(value)

    def refresh(self, U, generator=None):
        """phi heat bath at the current kappa (Wilson: phi = D_hat^dagger eta, S_pf(U) = eta^dagger eta
        afterwards) or mass (staggered: phi = (D^dagger chi)_e)."""
        self._set_fermion_parameter(getattr(self, self.fermion_parameter_name))
        self.fermion.refresh(U, generator)

    # ---- gauge part -----------------------------------------------------------------------
    def plaquette_weights(self, bc):
        if self.defect_mask is None:
            if not _same_parameter(bc, 1.0):
                raise ValueError("bc != 1 needs a defect_mask")
            return None
        return bc_plaquette_weights(self.defect_mask, bc, self.geometry.D)

    def gauge_term(self, parameter=None):
        """The gauge term at `parameter`: `fused_hmc.FusedWilsonGaugeAction` (force kernel on md_target)
        when "gauge_force" is in md_kernels, else `WilsonGaugeAction` (same action either way)."""
        beta, _, bc = self._couplings(parameter)
        # o-->--o
        # ^     |
        # |  P  v
        # o--<--o
        target = self._md_component("gauge_force")
        if target is not None:
            return FusedWilsonGaugeAction(beta, self.geometry, self.plaquette_weights(bc), target=target,
                                          strict=self.md_strict)
        return WilsonGaugeAction(beta, self.geometry, self.plaquette_weights(bc))

    # ---- fused MD kernels ------------------------------------------------------------------
    def _md_component(self, component):
        """md_target if `component` is one of md_kernels, else None (the torch code)."""
        return self.md_target if component in self.md_kernels else None

    def md_hmc_target(self):
        """Target of the "update" component for `fused_hmc.FusedHMC` (None: the torch integrator)."""
        return self._md_component("update")

    def gauge_action(self, U, parameter=None):
        return self.gauge_term(parameter).action(U)

    # ---- fermion part ---------------------------------------------------------------------
    def fermion_action(self, U, parameter=None):
        """S_pf(U, phi; kappa or mass) at the value of `parameter` (one solve); the current one is kept."""
        _, value, _ = self._couplings(parameter)
        saved = self._get_fermion_parameter()
        self._set_fermion_parameter(value)
        try:
            return self.fermion.action(U)
        finally:
            self._set_fermion_parameter(saved)

    # ---- joint action ---------------------------------------------------------------------
    def action(self, U, parameter=None):
        return self.gauge_action(U, parameter) + self.fermion_action(U, parameter)

    def action_difference(self, U, p_old, p_new):
        """S(U, phi; p_new) - S(U, phi; p_old) at fixed fields, shape (B,)."""
        name = self.parameter_name
        if name == "beta":
            beta_old, beta_new = _as_parameter(p_old), _as_parameter(p_new)
            dbeta = beta_new - beta_old
            if torch.is_tensor(dbeta):
                dbeta = dbeta.to(device=U.device)
            slope = WilsonGaugeAction(1.0, self.geometry, self.plaquette_weights(self.bc)).action(U)
            return dbeta * slope
        if name in ("kappa", "mass"):
            return self.fermion_action(U, p_new) - self.fermion_action(U, p_old)
        # bc: gauge only, (beta/N) sum_p (w_old - w_new) Re tr U_p
        D, N = self.geometry.D, self.geometry.N
        w_old = bc_plaquette_weights(self.defect_mask, p_old, D)
        w_new = bc_plaquette_weights(self.defect_mask, p_new, D)
        planes = ((mu, nu) for nu in range(1, D) for mu in range(nu))
        total = None
        for (mu, nu), retr in zip(planes, plaquette_fields(U, D)):
            dw = (w_old[(mu, nu)] - w_new[(mu, nu)]).to(device=retr.device, dtype=retr.dtype)
            term = dw * retr
            total = term if total is None else total + term
        total = total.sum(tuple(range(1, total.dim())))
        beta = self.beta
        if torch.is_tensor(beta):
            beta = beta.to(device=U.device)
        return beta * total / float(N)

    # ---- HMC -------------------------------------------------------------------------------
    def hamiltonian(self, parameter=None):
        """JointHamiltonian at `parameter` (default: the current one), which becomes current."""
        if parameter is not None:
            self.set_parameter(parameter)
        self._set_fermion_parameter(getattr(self, self.fermion_parameter_name))
        return JointHamiltonian(self.fermion, self.gauge_term(), self.n_gauge_substeps)
