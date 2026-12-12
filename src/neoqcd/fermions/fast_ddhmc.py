"""Fast path of the DD-HMC (`ddhmc.py`, Luescher hep-lat/0409106): the pseudofermion terms through
the half-lattice operator of `fast.py` (and the fused hop of `fused.py`).

The reference classes of `ddhmc.py` stay the ground truth; test/test_fermions_ddhmc_fast.py checks
every class here against them (and against dense matrices) to the solver tolerance. Conventions
and formulas are those of `ddhmc.py` (module doc) and `fast.py`.

Block term
----------
S_bl = phi^dag (D_bl_hat^dag D_bl_hat)^-1 phi is `FastTwoFlavourWilson` with the operator built on
the block links: `HalfLatticeWilson(U * inblock_mask)` (the cut links set to zero, so both hops
across block faces vanish and D_bl = D_Omega (+) D_Omega*). The global parity is the parity of the
blocks' own even-odd decomposition because the block extents are even. One global CG covers all
blocks (no block-local solver). The operator is cached on the UNMASKED links (identity and
`_version`, as `FastTwoFlavourWilson`), so the masked copy is made once per configuration; the force
is the parent's half-lattice force (`HalfLatticeWilson.hopping_derivative` with the masked links,
zero on the cut links) times the active-link mask. Same heat-bath draws as `BlockTwoFlavour`, same
stats, policy (`on_unconverged`), precisions ("double": lean CG; "mixed": complex64 inner CG) and,
in `FusedBlockTwoFlavour`, the fused hop kernels ("cuda", "cpu", "loop", "auto"): the kernel reads
full links, so the zeroed cut links need no kernel change.

Schur term
----------
`FastSchurTwoFlavour` is `SchurTwoFlavour` (S_R = |R^-1 phi_R|^2, phi_R on the code's dOmega*) with
every field kept as a pair of half-lattice fields (even, odd sites; `fast.to_half` order) and
every solve D^-1 b (full operator) or D_bl^-1 b (block operator) done as the reference's
`ddhmc.solve_d_system` but on the half lattice:
    rhs = b_e + kappa H_eo b_o                       (`HalfLatticeWilson.prepare_rhs_half`),
    D_hat^dag D_hat x_e = D_hat^dag rhs               (`lean_cg`, or `mixed_precision_cg`),
    x_o = b_o + kappa H_oe x_e                        (`reconstruct_odd`),
from zero (no chronological guess, as the reference), with the CGNE passes of
`ddhmc.cgne_d_system`: the tolerance is on the residual of the D system, and a sample whose
|rhs - D_hat x_e| is still above max(tol, 1e3 eps) |b| after the CGNE pass at tol gets correction
passes (CGNE on D_hat e = rhs - D_hat x_e from zero, x_e += e; stats `refinements`). The residual
recorded and checked by the convergence policy is the reference's, the true |b - D x| / |b| of
the full-lattice system: its even part is rhs - D_hat x_e and its odd part vanishes up to
rounding, so it is |rhs - D_hat x_e| / |b| (one extra application of D_hat per pass, one of
D_hat^dag per correction pass).
The hops between the colours use the FULL operator and site masks only:
    D_dOmega psi  = -kappa P_Omega  H P_Omega* psi,     D_dOmegaS psi = -kappa P_Omega* H P_Omega psi,
which is exactly the reference's hop through the cut links: the in-block hops join sites of one
colour, so P_Omega H_in P_Omega* = 0 term by term (the masked sources contribute exact zeros), and
no third operator (cut links) is gathered. Refresh: phi_R = P(v - D_bl^-1 D_dOmegaS D_bl^-1
D_dOmega v), v = P eta (two block solves; in a `FastDDHMCHamiltonian` the block operator is the
block term's, cached on the same links, when both terms build the same one, else it is built for
the refresh only);
action: chi = P(phi_R - D^-1 D_dOmega phi_R); force: zeta = gamma_5 D^-1 gamma_5 chi and
F_R = -2 kappa `HalfLatticeWilson.hopping_derivative`(zeta, x) masked to the active links (two full
solves). The full operator (and its complex64 copy with mixed precision) is cached per links tensor
(identity and `_version`) and operator parameters, as in `FastTwoFlavourWilson`. Same draws
(eta on the full lattice, then masked and split), stats (refinements included; plus
cg_loop_iterations, outer_iterations, double_applications) and `on_unconverged` policy as the
reference. With
`kernel` != "off" the operators are `FusedHalfLatticeWilson` (kernel, link_layout, strict).

Opt-in (O-REX, `orex.FermionOREX`; defaults as above): `refresh_guess=True` starts the full solve of
`chi_half` from the refresh's own solutions. With y = D_bl^-1 D_dOmega v (on Omega) and
z = D_bl^-1 D_dOmegaS y (on Omega*) of the refresh at U, x = y - z solves D(U) x = D_dOmega phi_R exactly: its Omega* row is
D_dOmegaS y - D_Omega* z = 0, its Omega row D_Omega y - D_dOmega z = D_dOmega (v - z) = D_dOmega phi_R
(D_dOmega reads Omega* on P only). At links U' that differ from U only inside Omega (the O-REX block
moves, the cut links fixed), the residual of that guess is (D_Omega(U) - D_Omega(U')) y, on the sites
of the moved links: the solve starts from it, its first CGNE pass at the tolerance scaled by |b| / |r_0|
so that the target stays tol |b|. The solution is the cold start's to the solver tolerance.
`lambda_solve` (attribute, default None): a callable (U, b, tol) -> D_Omega^-1 b for the first solve
of the refresh, whose source D_dOmega v lies on Omega (O-REX sets it to a solve on the sub-lattice of
the block, `orex.FermionOREX(schur_lambda_sub=True)`); the same CGNE passes and bookkeeping.

Opt-in (O-REX, `orex.FermionOREX(schur_difference=True)`): `difference=True`, the difference form of
the action, for links U' that differ from the links U of the refresh only on links with both
endpoints in Omega (doc/fermions.md 5j, "Schur solves"). The same eta and the same number
S(U') = |R(U')^-1 phi_R|^2 (to the solver tolerance) without the D_rest solve of the refresh and
without phi_R. With y = D_Omega(U)^-1 D_dOmega v and z = D_bl^-1 D_dOmegaS y as above, x0 = y - z solves
D(U) x0 = D_dOmega phi_R; dD = D(U') - D(U) maps Omega to Omega (the cut hops and D_rest do not change)
and z lives on Omega*, so D(U') x0 = D_dOmega phi_R + dD y and
    chi(U') = P(phi_R - D(U')^-1 D_dOmega phi_R) = P(phi_R - x0) + P D(U')^-1 dD y = v + P e,
    e = D(U')^-1 s,   s = dD y = -kappa (H(U') - H(U)) y
(P y = 0 and P(phi_R + z) = v). `refresh` draws eta (the same draw) and solves for y only (one solve on
Omega, through `lambda_solve` when set); phi_R is never formed, so `phi` is None, `force` raises and
`refresh_guess` plays no part. `action(U')` compares U' with the refresh links: a link outside
Omega that moved raises (the identity needs it fixed); a configuration whose links inside Omega did
not move has s = 0 and gets S = eta^dag eta exactly (no solve); the others are solved as one batch of
the moved configurations: s from the hops of the full operator at U and U', one full solve of
D(U') e = s at the tolerance relative to |s|. Per action: one full solve, against the D_rest and the
full solve of the other path.
`stats["sample_solves"]` counts every solve times its batch size (the configurations solved).

`FastDDHMCHamiltonian` is `DDHMCHamiltonian` with these terms; it points the Schur term's refresh
at the block term's cached block operator (`FastSchurTwoFlavour.block_source`).
"""

import torch

from neoqcd.fermions.ddhmc import DDHMCHamiltonian, SchurTwoFlavour, cgne_d_system
from neoqcd.fermions.fast import (
    COLOUR_PRODUCTS,
    FastTwoFlavourWilson,
    HalfLatticeWilson,
    lean_cg,
    mixed_precision_cg,
    site_tables,
    to_full,
    to_half,
)
from neoqcd.fermions.fused import (
    DEFAULT_LINK_LAYOUT,
    KERNELS,
    LINK_LAYOUTS,
    FusedHalfLatticeWilson,
    FusedTwoFlavourWilson,
)
from neoqcd.fermions.solver import SolverResult, _norm2

__all__ = ["FastBlockTwoFlavour", "FusedBlockTwoFlavour", "FastSchurTwoFlavour", "FastDDHMCHamiltonian",
           "FAST_OPTIONS"]

# options of the fast terms (FastTwoFlavourWilson) shared by both DD terms
FAST_OPTIONS = ("precision", "check_every", "inner_tol", "max_outer", "colour_product")


class _BlockOperator:
    """`operator(U)`: the half-lattice operator of the block links U * inblock_mask, cached on the
    unmasked U (identity, `_version`) and the operator key; `force` masked to the active links."""

    def operator(self, U):
        c = self._op_cache
        key = self._operator_key()
        if c is not None and c[0] is U and c[1] == U._version and self._same_key(c[2], key):
            return c[3]
        op = self._half_lattice(U * self.blocks.link_mask(self.blocks.inblock_links, U))
        op._low = None
        self._op_cache = (U, U._version, key, op)
        return op

    def force(self, U):
        return self.blocks.link_mask(self.blocks.active_links, U) * super().force(U)


class FastBlockTwoFlavour(_BlockOperator, FastTwoFlavourWilson):
    """`ddhmc.BlockTwoFlavour` through `HalfLatticeWilson` on the block links (module doc). Extra
    keyword arguments are those of `FastTwoFlavourWilson` (precision, check_every, inner_tol,
    max_outer, colour_product, solver_tol, action_tol, max_iter, reuse_guess, on_unconverged)."""

    def __init__(self, kappa, blocks, time_sign=-1.0, **kwargs):
        self.blocks = blocks
        super().__init__(kappa, blocks.geometry, time_sign=time_sign, **kwargs)

    def _half_lattice(self, links):
        return HalfLatticeWilson(links, self.kappa, self.geometry, self.time_sign, colour_product=self.colour_product)


class FusedBlockTwoFlavour(_BlockOperator, FusedTwoFlavourWilson):
    """`FastBlockTwoFlavour` with `FusedHalfLatticeWilson` (kernel, link_layout, strict as
    `FusedTwoFlavourWilson`)."""

    def __init__(self, kappa, blocks, time_sign=-1.0, **kwargs):
        self.blocks = blocks
        super().__init__(kappa, blocks.geometry, time_sign=time_sign, **kwargs)

    def _half_lattice(self, links):
        return FusedHalfLatticeWilson(links, self.kappa, self.geometry, self.time_sign,
                                      colour_product=self.colour_product, kernel=self.kernel,
                                      link_layout=self.link_layout, strict=self.strict)


class FastSchurTwoFlavour(SchurTwoFlavour):
    """`ddhmc.SchurTwoFlavour` on the half lattice (module doc, "Schur term").

    Extra args (as `FastTwoFlavourWilson`): precision ("double": `lean_cg`; "mixed": complex64
    inner CG with complex128 residuals), check_every, inner_tol, max_outer (mixed: max_iter is
    the total inner budget per solve), colour_product; kernel ("off": `HalfLatticeWilson`, else a
    kernel of `fused.KERNELS` for `FusedHalfLatticeWilson`), link_layout, strict; refresh_guess and
    difference (opt-in, module doc).

    Internally phi_R is the half-lattice pair `_phi_h` = (even, odd); `phi` reads and writes it as a
    full-lattice tensor. `_solve(op, b, tol)` takes a half-lattice operator and a pair b = (b_e, b_o)
    and returns the pair x with D x = b (all solves go through it, so a wrapper of the instance
    attribute, as main_hmc's SolveTimer, sees them). `operators(U, tol)` (inherited) still gives
    the reference `DDOperators`.
    """

    def __init__(self, kappa, blocks, time_sign=-1.0, solver_tol=1e-10, action_tol=None, max_iter=5000,
                 on_unconverged="raise", precision="double", check_every=10, inner_tol=1e-6, max_outer=30,
                 colour_product="auto", kernel="off", link_layout=DEFAULT_LINK_LAYOUT, strict=False,
                 refresh_guess=False, difference=False):
        if precision not in ("double", "mixed"):
            raise ValueError(f"precision must be 'double' or 'mixed', got {precision!r}")
        self.refresh_guess = bool(refresh_guess)
        self._x_guess = None
        self.difference = bool(difference)
        self._diff = None  # difference form: (v, y, H(U) y) of the refresh, half-lattice pairs
        self._link_sets = {}
        self.lambda_solve = None  # optional (U, b pair on Omega, tol) -> D_Omega^-1 b for the refresh (module doc)
        if colour_product not in COLOUR_PRODUCTS:
            raise ValueError(f"colour_product must be one of {COLOUR_PRODUCTS}, got {colour_product!r}")
        if kernel != "off" and kernel not in KERNELS:
            raise ValueError(f"kernel must be 'off' or one of {KERNELS}, got {kernel!r}")
        if link_layout not in LINK_LAYOUTS:
            raise ValueError(f"link_layout must be one of {LINK_LAYOUTS}, got {link_layout!r}")
        self._phi_h = None
        self._op_cache = None
        self._half_masks = {}
        self.block_source = None  # a block term whose cached block operator the refresh may use
        self.precision = precision
        self.check_every = int(check_every)
        self.inner_tol = float(inner_tol)
        self.max_outer = int(max_outer)
        self.colour_product = colour_product
        self.kernel = kernel
        self.link_layout = link_layout
        self.strict = bool(strict)
        super().__init__(kappa, blocks, time_sign=time_sign, solver_tol=solver_tol, action_tol=action_tol,
                         max_iter=max_iter, on_unconverged=on_unconverged)

    def reset_stats(self):
        super().reset_stats()
        self.stats.update(cg_loop_iterations=0, outer_iterations=0, double_applications=0, sample_solves=0)

    # ---- full-lattice view of phi_R --------------------------------------------------------------
    @property
    def phi(self):
        if self._phi_h is None:
            return None
        return to_full(self._phi_h[0], self.geometry, 0, odd=self._phi_h[1])

    @phi.setter
    def phi(self, value):
        self._phi_h = None if value is None else self._split(value)

    def _split(self, psi):
        return to_half(psi, self.geometry, 0), to_half(psi, self.geometry, 1)

    # ---- masks and operators ---------------------------------------------------------------------
    def _mask(self, name, like):
        """(even, odd) halves of the site mask `blocks.<name>` as real (1, V/2, 1, 1) tensors on
        like's device and real dtype (cached)."""
        key = (name, str(like.device), like.real.dtype)
        out = self._half_masks.get(key)
        if out is None:
            tab = site_tables(self.geometry, like.device)
            flat = getattr(self.blocks, name).reshape(-1).to(device=like.device, dtype=like.real.dtype)
            out = tuple(flat.index_select(0, tab["sites"][p]).view(1, -1, 1, 1) for p in (0, 1))
            self._half_masks[key] = out
        return out

    def _masked(self, name, psi):
        m = self._mask(name, psi[0])
        return psi[0] * m[0], psi[1] * m[1]

    def _operator_key(self):
        k = self.kappa
        kappa = ("tensor", k.detach().to("cpu", torch.float64).clone()) if torch.is_tensor(k) else ("float", float(k))
        return (kappa, float(self.time_sign), self.colour_product, self.geometry, self.kernel, self.link_layout)

    def _half_lattice(self, links):
        if self.kernel == "off":
            op = HalfLatticeWilson(links, self.kappa, self.geometry, self.time_sign, colour_product=self.colour_product)
        else:
            op = FusedHalfLatticeWilson(links, self.kappa, self.geometry, self.time_sign,
                                        colour_product=self.colour_product, kernel=self.kernel,
                                        link_layout=self.link_layout, strict=self.strict)
        op._low = None
        return op

    def full_operator(self, U):
        """Half-lattice D_hat at links U, cached on U (identity, _version) and the operator key."""
        c = self._op_cache
        key = self._operator_key()
        if c is not None and c[0] is U and c[1] == U._version and FastTwoFlavourWilson._same_key(c[2], key):
            return c[3]
        op = self._half_lattice(U)
        self._op_cache = (U, U._version, key, op)
        return op

    def _shares_block_operator(self, term):
        """True when `term` (a fast or fused block term) builds exactly the block operator this term
        would: the same operator class and kernel options and the same kappa, time_sign,
        colour_product and geometry (compared at call time, so a later change of either term's
        parameters stops the sharing)."""
        if self.kernel == "off":
            same_class = isinstance(term, FastBlockTwoFlavour)
        else:
            same_class = (isinstance(term, FusedBlockTwoFlavour) and term.kernel == self.kernel
                          and term.link_layout == self.link_layout and term.strict == self.strict)
        return (same_class and term.blocks is self.blocks
                and FastTwoFlavourWilson._same_key(term._operator_key()[:4], self._operator_key()[:4]))

    def block_operator(self, U):
        """Half-lattice D_bl_hat on the block links U * inblock_mask (the refresh only). With
        `block_source` set (`FastDDHMCHamiltonian` sets it to its block term) and the same operator
        (`_shares_block_operator`), the block term's operator cached on U: the refresh of the block
        term at the same links then reuses it instead of masking and converting the links again.
        Otherwise built here (not cached)."""
        src = self.block_source
        if src is not None and self._shares_block_operator(src):
            return src.operator(U)
        return self._half_lattice(U * self.blocks.link_mask(self.blocks.inblock_links, U))

    # ---- solves and hops -------------------------------------------------------------------------
    def _normal_solve(self, op, nrhs, tol, max_iter):
        """CG on D_hat^dag D_hat x = nrhs from zero (`lean_cg`, or `mixed_precision_cg`), its cost
        added to the stats; returns (x, iterations (B,), loop iterations) for `cgne_d_system`."""
        info = {}
        if self.precision == "double":
            res = lean_cg(op.normal, nrhs, tol=tol, max_iter=max_iter, check_every=self.check_every, info=info)
        else:
            res = mixed_precision_cg(op, FastTwoFlavourWilson._low_precision(op), nrhs, tol=tol,
                                     inner_tol=self.inner_tol, max_outer=self.max_outer, max_iter=max_iter,
                                     check_every=self.check_every, info=info)
            self.stats["outer_iterations"] += info["outer"]
            self.stats["double_applications"] += info["double_applications"]
        self.stats["cg_loop_iterations"] += info["loop_iterations"]
        return res.x, res.iterations, info["loop_iterations"]

    def _solve(self, op, b, tol, x0=None, index=None):
        """x = (x_e, x_o) with D x = b for the full or block half-lattice operator `op` (module doc):
        `ddhmc.cgne_d_system` (CGNE passes until |b - D x| <= max(tol, 1e3 eps) |b|), bookkeeping and
        the convergence check on that true residual |b - D x| / |b| = |rhs - D_hat x_e| / |b|. With
        a guess x0 (a pair; its even half is used) the passes solve for the correction from the
        residual rhs - D_hat x0_e, the first one at tol |b| / |r_0| (module doc, `refresh_guess`).
        `index` = (idx, B) when `op` holds the configurations idx of a batch of B (the difference
        form's subset solve): the iterations and residuals are scattered into (B,) tensors (zero
        elsewhere) before the bookkeeping, so the per-sample totals keep accumulating and an
        unconverged sample is reported by its index in the batch."""
        b_e, b_o = b
        b2 = _norm2(b_e) + _norm2(b_o)
        rhs = op.prepare_rhs_half(b_e, b_o)

        def normal_solve(nrhs, t, budget):
            return self._normal_solve(op, nrhs, t, budget)

        if x0 is not None:
            rhs = rhs - op.apply(x0[0])
            ratio = torch.sqrt(b2 / _norm2(rhs).clamp(min=torch.finfo(b2.dtype).tiny))
            ratio = torch.where(b2 > 0, ratio, torch.ones_like(ratio))
            first = [True]

            def normal_solve(nrhs, t, budget):  # noqa: F811 - the guessed solve's first pass
                if first[0]:
                    first[0] = False
                    t = torch.clamp(torch.as_tensor(t, dtype=ratio.dtype, device=ratio.device) * ratio, max=0.5)
                return self._normal_solve(op, nrhs, t, budget)

        x_e, iterations, residual, refinements = cgne_d_system(op.apply, op.apply_dagger, normal_solve, rhs, b2, tol,
                                                               self.max_iter)
        if x0 is not None:
            x_e = x_e + x0[0]
        self.stats["refinements"] += refinements
        self.stats["sample_solves"] += int(b_e.shape[0])
        if index is not None:
            idx, n = index
            iterations = iterations.new_zeros(n).index_copy_(0, idx, iterations)
            residual = residual.new_zeros(n).index_copy_(0, idx, residual)
        self._count(SolverResult(None, iterations, residual), tol, self._solve_kind or "solve")
        return x_e, op.reconstruct_odd(x_e, b_o)

    def _hop(self, op, psi, source, target):
        """-kappa P_target H P_source psi with the full hopping H (module doc: = the cut-link hop)."""
        s_e, s_o = self._masked(source, psi)
        t_e, t_o = self._mask(target, psi[0])
        k = -op._k
        return op.hop(s_o, 0).mul_(k).mul_(t_e), op.hop(s_e, 1).mul_(k).mul_(t_o)

    def D_dOmega(self, op, psi):
        """P_Omega (-kappa H_cut) P_Omega* psi (white -> black), psi a half-lattice pair."""
        return self._hop(op, psi, "white", "black")

    def D_dOmegaS(self, op, psi):
        """P_Omega* (-kappa H_cut) P_Omega psi (black -> white), psi a half-lattice pair."""
        return self._hop(op, psi, "black", "white")

    @staticmethod
    def _sub(a, b):
        return a[0] - b[0], a[1] - b[1]

    def R(self, U, eta):
        """R eta = P (v - D_bl^-1 D_dOmegaS D_bl^-1 D_dOmega v), v = P eta (two block solves at
        action_tol)."""
        full, block = self.full_operator(U), self.block_operator(U)
        v = self._masked("exterior_boundary", eta)
        if self.lambda_solve is not None:  # D_Omega^-1 elsewhere (a source on Omega has its solution there)
            y = self.lambda_solve(U, self.D_dOmega(full, v), self.action_tol)
        else:
            y = self._solve(block, self.D_dOmega(full, v), self.action_tol)
        z = self._solve(block, self.D_dOmegaS(full, y), self.action_tol)
        if self.refresh_guess:
            self._x_guess = self._sub(y, z)  # D(U)^-1 D_dOmega phi_R (module doc)
        return self._masked("exterior_boundary", self._sub(v, z))

    def _clear_refresh(self):
        super()._clear_refresh()
        self._x_guess = None
        self._diff = None

    # ---- the difference form (module doc) ----------------------------------------------------------
    @staticmethod
    def _hops(op, psi):
        """H psi as a half-lattice pair: (H_eo psi_o, H_oe psi_e)."""
        return op.hop(psi[1], 0), op.hop(psi[0], 1)

    def _refresh_difference(self, U, v):
        """(v, y, H(U) y) with y = D_Omega(U)^-1 D_dOmega v at action_tol (`lambda_solve` when set): the
        refresh of the difference form, no D_rest solve and no phi_R."""
        full = self.full_operator(U)
        b = self.D_dOmega(full, v)
        if self.lambda_solve is not None:
            y = self.lambda_solve(U, b, self.action_tol)
        else:
            y = self._solve(self.block_operator(U), b, self.action_tol)
        return v, y, self._hops(full, y)

    def _inside_links(self, device):
        """(D,) + lattice bool on `device`: the links with both endpoints in Omega (cached)."""
        key = str(device)
        m = self._link_sets.get(key)
        if m is None:
            m = (self.blocks.inblock_links & self.blocks.black.unsqueeze(0)).to(device)
            self._link_sets[key] = m
        return m

    def _moved(self, U0, U):
        """((B,) bool: some link inside Omega differs between U0 and U, bool: some link outside does)."""
        diff = (U != U0).flatten(-2).any(-1)  # (B, D) + lattice
        inside = self._inside_links(U.device)
        moved = (diff & inside).reshape(diff.shape[0], -1).any(1)
        return moved, bool((diff & ~inside).any())

    def _action_difference(self, U):
        """S(U) = |v + P D(U)^-1 dD y|^2 (module doc): eta^dag eta, bitwise, where no link inside Omega
        moved; one full solve for the batch of the moved configurations."""
        if self._diff is None:
            raise RuntimeError("eta is not set: call refresh(U, generator) first")
        U0 = self._refresh_links
        if U0._version != self._refresh_version:
            raise RuntimeError("the links of the refresh were changed in place")
        moved, outside = self._moved(U0, U)
        if outside:
            raise ValueError("difference form: links outside Omega moved since the refresh (fast_ddhmc module doc)")
        S = self._refresh_action.clone()
        idx = moved.nonzero().squeeze(-1)
        if idx.numel() == 0:
            return S
        v, y, h0 = self._diff
        k = self.kappa
        if idx.numel() < moved.numel() and not (torch.is_tensor(k) and k.numel() > 1):
            # the moved configurations only; the others keep eta^dag eta
            v, y, h0 = ((p[0].index_select(0, idx), p[1].index_select(0, idx)) for p in (v, y, h0))
            op = self._half_lattice(U.index_select(0, idx))
        else:
            idx = None
            op = self.full_operator(U)
        h1 = self._hops(op, y)
        mk = -op._k
        #   \       /
        #    >~~~~~<     only the moved links exchange: s = dD y
        #   /       \
        s = self._masked("black", ((h1[0] - h0[0]).mul_(mk), (h1[1] - h0[1]).mul_(mk)))
        index = None if idx is None else (idx, moved.numel())
        e = self._as("action", self._solve, op, s, self.action_tol, None, index)
        pe = self._masked("exterior_boundary", e)
        S_m = sum(((a + b).conj() * (a + b)).real.reshape(a.shape[0], -1).sum(1) for a, b in zip(v, pe))
        if idx is not None:
            return S.index_copy_(0, idx, S_m)
        return torch.where(moved, S_m, S)

    def chi_half(self, U, tol):
        """(x, chi) with x = D^-1 D_dOmega phi_R and chi = R^-1 phi_R = P(phi_R - x) (one full solve;
        from the refresh's solution with `refresh_guess`)."""
        if self._phi_h is None:
            raise RuntimeError("phi_R is not set: call refresh(U, generator) first")
        op = self.full_operator(U)
        b = self.D_dOmega(op, self._phi_h)
        guess = self._x_guess if self.refresh_guess else None
        x = self._solve(op, b, tol) if guess is None else self._solve(op, b, tol, x0=guess)
        return op, x, self._masked("exterior_boundary", self._sub(self._phi_h, x))

    # ---- ActionTerm interface --------------------------------------------------------------------
    def refresh(self, U, generator=None):
        """phi_R = R eta with the reference draw of eta (full lattice, masked to dOmega*); as the
        reference, the previous state is cleared first and the refresh solves always raise when
        unconverged (`SchurTwoFlavour` class doc)."""
        self._clear_refresh()
        eta = self._draw_eta(U, generator)
        if self.difference:  # eta and y only (module doc, difference form)
            v = self._masked("exterior_boundary", self._split(eta))
            self._diff = self._as("refresh", self._refresh_difference, U, v)
        else:
            self._phi_h = self._as("refresh", self.R, U, self._split(eta))
        self._set_refresh(U, eta)

    def chi(self, U, tol):
        """(full operator, chi = R^-1 phi_R as a full-lattice tensor)."""
        op, _, chi = self.chi_half(U, tol)
        return op, to_full(chi[0], self.geometry, 0, odd=chi[1])

    def action(self, U):
        self.stats["action_calls"] += 1
        if self.difference:
            return self._action_difference(U)
        _, _, chi = self._as("action", self.chi_half, U, self.action_tol)
        return sum((c.conj() * c).real.reshape(c.shape[0], -1).sum(1) for c in chi)

    def force(self, U):
        """F_R = -2 kappa grad Re[zeta^dag H x] on the active links, zeta = gamma_5 D^-1 gamma_5 chi."""
        if self.difference:
            raise RuntimeError("the difference form never forms phi_R: no force (fast_ddhmc module doc)")
        self.stats["force_calls"] += 1
        op, x, chi = self._as("force", self.chi_half, U, self.solver_tol)
        g5 = (op.gamma5(chi[0]), op.gamma5(chi[1]))
        z = self._as("force", self._solve, op, g5, self.solver_tol)
        zeta = (op.gamma5(z[0]), op.gamma5(z[1]))
        G = op.hopping_derivative(zeta[0], zeta[1], x[0], x[1])
        k = op.kappa.view((-1,) + (1,) * (G.dim() - 1)).to(G.dtype)
        return self.blocks.link_mask(self.blocks.active_links, U) * (-2.0 * k * G)


class FastDDHMCHamiltonian(DDHMCHamiltonian):
    """`DDHMCHamiltonian` with the fast terms (levels, masks and translations unchanged).

    `fast_kwargs` (keys in FAST_OPTIONS) go to both fermion terms; `kernel` ("off" = the --fast
    operator, else a kernel of `fused.KERNELS`), `link_layout` and `strict` select the fused hop
    for both. `block_kwargs` / `schur_kwargs` as in `DDHMCHamiltonian`. `fast_schur=False` keeps the
    reference Schur term (the fast block term alone).
    """

    def __init__(self, beta, kappa, blocks, n_block_substeps=1, n_gauge_substeps=1, time_sign=-1.0,
                 block_kwargs=None, schur_kwargs=None, fast_kwargs=None, kernel="off",
                 link_layout=DEFAULT_LINK_LAYOUT, strict=False, fast_schur=True):
        fast_kwargs = dict(fast_kwargs or {})
        unknown = set(fast_kwargs) - set(FAST_OPTIONS)
        if unknown:
            raise ValueError(f"unknown fast options {sorted(unknown)}; expected a subset of {FAST_OPTIONS}")
        self.fast_kwargs = fast_kwargs
        self.fast_schur = bool(fast_schur)
        self.kernel = kernel
        self.kernel_kwargs = {} if kernel == "off" else {"kernel": kernel, "link_layout": link_layout,
                                                         "strict": bool(strict)}
        super().__init__(beta, kappa, blocks, n_block_substeps=n_block_substeps, n_gauge_substeps=n_gauge_substeps,
                         time_sign=time_sign, block_kwargs=block_kwargs, schur_kwargs=schur_kwargs)
        if self.fast_schur:  # one block operator per configuration for both terms (when they agree)
            self.schur.block_source = self.block

    def _make_block(self, kappa, blocks, time_sign, kwargs):
        kwargs = dict(self.fast_kwargs, **kwargs)
        if self.kernel == "off":
            return FastBlockTwoFlavour(kappa, blocks, time_sign=time_sign, **kwargs)
        return FusedBlockTwoFlavour(kappa, blocks, time_sign=time_sign, **self.kernel_kwargs, **kwargs)

    def _make_schur(self, kappa, blocks, time_sign, kwargs):
        if not self.fast_schur:
            return SchurTwoFlavour(kappa, blocks, time_sign=time_sign, **kwargs)
        return FastSchurTwoFlavour(kappa, blocks, time_sign=time_sign, **self.kernel_kwargs,
                                   **dict(self.fast_kwargs, **kwargs))
