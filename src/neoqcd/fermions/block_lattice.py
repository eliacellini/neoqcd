"""The block Lambda of `defect_block.DefectBlockDecomposition` as a small periodic lattice: the
block-only HMC updates of O-REX (`orex.FermionOREX(block_lattice="sub")`) with the operator, the
solves and the gauge force applied on the block only (doc/fermions.md section 5j, "Block updates on
a sub-lattice").

The full-lattice path (`block_lattice="full"`, the default) applies whole-lattice operators with
masks: D_Lambda is a `HalfLatticeWilson` over the full volume with the links outside Lambda zeroed,
and the gauge force and the link updates run on every link. Here the links of a region around Lambda
are gathered into a lattice of the block's size, the trajectory runs there with the existing
operators and kernels (fast torch hop, fused hop, mixed precision, the MD kernels of `fused_hmc`),
and the active links are scattered back.

Region and sub-lattice
----------------------
The region is Lambda grown by `halo` sites on both sides of every direction in which Lambda has
faces (default halo = max(0, 2 - margin): the plaquettes of an active link reach one site beyond
its endpoints, which lie at depth >= margin, so margin >= 2 needs no halo). A direction in which the
grown block would reach the whole extent is taken whole ("spanning": region = the full extent, the
sub-lattice coordinate equals the full one). Otherwise the region has e = b + 2 halo sites from
the corner o = origin - halo, i.e. k = (x - o) mod L in [0, e), and its sub-lattice coordinate is
    y = (k + s) mod n,     n = e rounded up to even (one padding layer for odd e).
`Geometry` has one spatial extent, so the spatial n are the largest spatial n (padding again).
Padding sites are not region sites: their links are zero and nothing is drawn on them.

Links. The sub-lattice link U_mu at y (array convention of `lattice.py`: it joins y and y - e_mu)
is the full link U_mu at x(y) when y and y - e_mu are region sites that are full-lattice neighbours
(`region_links`); every other link of the sub-lattice is ZERO. In particular the links at k_mu = 0
of a non-spanning direction, which on the sub torus would join the two faces, are zero: on the sub
torus the region is a Dirichlet box, and D_Lambda is the Wilson operator of the sub-lattice with
every link outside Lambda zeroed (`fermion_links`: both endpoints in Lambda), exactly the operator
of the full path restricted to Lambda (the hops that leave Lambda are absent in both).

Parity. The even-odd kernels use the parity of the sub-lattice's own coordinates. The shift s is
chosen with s_mu = o_mu mod 2, so (n even, L even) the parity of y equals the parity of x in every
direction: the even sites of the sub-lattice are the full lattice's even sites of the region, and
the even-odd operator D_hat = 1 - kappa^2 H_eo H_oe of the sub-lattice is that of the full path on
Lambda. (With the opposite parity the sub-lattice's D_hat would be the Schur complement on the odd
sites: the same determinant, but another pseudofermion and another random stream; checked at
construction and by a mutant in the tests.)

Antiperiodic time. The fermion boundary sign sits on the full-lattice time links at t = 0 (joining
t = 0 and t = T - 1; `lattice.fermion_boundary_links`), and the kernels put it on the sub-lattice
time links at local t = 0. When the region contains a t = 0 time link as a region link (spanning,
or o_0 + e_0 > T: the block wraps around the time boundary), s_0 = (o_0 - T) mod n_0 puts the full
t = 0 on the local t = 0 (its parity is that of o_0, since T and n_0 are even), and the sub operator
gets the run's time sign. Otherwise no region link carries the sign, s_0 = o_0 mod 2, and the sub
operator is periodic (+1): its local t = 0 links are then zero (s_0 = 0) or ordinary interior links
(s_0 = 1), which must not be flipped (`fermion_time_sign`). The gauge field is never multiplied by the
sign (the gauge action does not see it, and an SU(3) link times -1 is not in SU(3)).

The random streams (exactness of the comparison with the full path)
-------------------------------------------------------------------
`SubLatticeBlockHMC.trajectory` draws exactly what `ddhmc.DDHMC.trajectory` draws, in the same
order, from the same generator: the pseudofermion noise eta with the FULL-lattice Wilson shape
(then the Lambda sites of the even half are gathered: the eta of `defect_block.LambdaOnlyHeatBath`),
the momenta with the full link shape (then the active links are gathered), and the Metropolis
uniforms. So the sub path sees the same eta, the same momenta and the same uniforms as the full
path, and its trajectory is the full path's up to rounding: the reductions (norms, sums over
sites) run in another order, so the CG iterates differ at the rounding level, the solutions at the
solver tolerance, and dH at that level times the force sensitivity. The accept decisions are the
same unless log u lies within that difference of -dH. The generator ends in the same state.
The two full-size draws cost two full-volume random fields per update (measured in the profile).

Terms on the sub-lattice
------------------------
`SubLatticeFastLambda` / `SubLatticeFusedLambda`: the Lambda pseudofermion (|det D_Lambda|^2) of
`defect_block.FastLambdaTwoFlavour` / `FusedLambdaTwoFlavour` with the operator built on the
sub-lattice links times `fermion_links` (cached on the unmasked sub links, as `_BlockOperator`),
the time sign of `fermion_time_sign`, the full-lattice draw of eta (above), and the force times the
active-link mask. `SubLatticeFusedLambda` is a `fused_hmc.FusedForceTwoFlavourWilson`: with its
`md_target` the force runs through the fermion-force kernel and with `cg_target` / `cg_kernel` the
CG iterations through the CG kernels; its kicks are never fused (`fuses_kicks` False), because a
fused kick would move inactive links (the mask is applied to the force first, then the update
kernel kicks). The gauge term is `WilsonGaugeAction` (or `FusedWilsonGaugeAction`) on the sub-lattice
with the plaquette weights of the defect gathered to it (`sub_defect_mask`), masked to the active
links by `ddhmc.MaskedActionTerm` (again no fused kick). `SubLatticeBlockHMC` integrates with
`hmc.HMC` or, with an update target, `fused_hmc.FusedHMC`.
"""

import time

import torch

from neoqcd.fermions.algebra import unitarize
from neoqcd.fermions.ddhmc import BlockDecomposition
from neoqcd.fermions.fast import FastTwoFlavourWilson, HalfLatticeWilson, site_tables
from neoqcd.fermions.fused import FusedHalfLatticeWilson
from neoqcd.fermions.fused_hmc import FusedForceTwoFlavourWilson, FusedHMC
from neoqcd.fermions.hmc import HMC, random_momenta
from neoqcd.fermions.lattice import Geometry, parity

__all__ = ["BlockSubLattice", "SubLatticeMasks", "SubLatticeFastLambda", "SubLatticeFusedLambda",
           "SubLatticeBlockHMC"]


def _flat_index(coords, lattice):
    """Lexicographic flat index of integer coordinate tensors (last direction fastest)."""
    out = torch.zeros_like(coords[0])
    for x, n in zip(coords, lattice):
        out = out * n + x
    return out


class SubLatticeMasks(BlockDecomposition):
    """The masks of the sub-lattice under the names `ddhmc.BlockDecomposition` uses, so that
    `ddhmc.MaskedActionTerm` and `orex.BlockOnlyHamiltonian` take it as their `blocks`: black (the
    sites of Lambda), active_links, inblock_links (= fermion links: both endpoints in Lambda),
    region_links; `link_mask` / `field_mask` cached as in the parent. Not a decomposition: built
    from given masks (no chessboard)."""

    LINK_MASKS = ("inblock_links", "active_links", "region_links")
    SITE_MASKS = ("black", "valid")

    def __init__(self, geometry, black, valid, active_links, fermion_links, region_links, margin):
        self._mask_cache = {}
        self.geometry = geometry
        self.black = black
        self.valid = valid
        self.active_links = active_links
        self.inblock_links = fermion_links
        self.region_links = region_links
        self.margin = margin

    def expected_active_fraction(self):
        raise NotImplementedError("not a chessboard decomposition")

    @property
    def n_active(self):
        return int(self.active_links.sum().item())


class BlockSubLattice:
    """The region around Lambda as a periodic sub-lattice (module doc).

    Args: `blocks` (a `DefectBlockDecomposition`; its masks' device is used), `halo` (None: max(0,
    2 - margin)). Attributes: `geometry` (the sub-lattice), `full_geometry`, `halo`, `spans`,
    `region_origin`, `region_extent`, `shift`, `time_wraps`, `sites` (sub-lattice shaped long: the
    full flat site index, -1 on padding), `masks` (`SubLatticeMasks`), `n_active`.
    Raises ValueError when the region does not hold every plaquette of the active links (a halo
    smaller than 2 - margin) or when a parity check fails.
    """

    def __init__(self, blocks, halo=None):
        g = blocks.geometry
        if not g.has_even_extents:
            raise ValueError(f"the sub-lattice path needs even extents, got {g.lattice}")
        D, lattice = g.D, tuple(g.lattice)
        device = blocks.black.device
        self.blocks = blocks
        self.full_geometry = g
        self.halo = max(0, 2 - int(blocks.margin)) if halo is None else int(halo)
        if self.halo < 0:
            raise ValueError(f"halo must be >= 0, got {halo}")
        self.spans, self.region_origin, self.region_extent = [], [], []
        for mu in range(D):
            L, b, o = lattice[mu], blocks.block_size[mu], blocks.origin[mu]
            e = b + 2 * self.halo
            if b == L or e >= L:
                self.spans.append(True)
                self.region_origin.append(0)
                self.region_extent.append(L)
            else:
                self.spans.append(False)
                self.region_origin.append((o - self.halo) % L)
                self.region_extent.append(e)
        ext = [e + e % 2 for e in self.region_extent]
        self.geometry = Geometry(D, ext[0], max(ext[1:]), g.N)
        sub_lattice = tuple(self.geometry.lattice)
        o0, e0 = self.region_origin[0], self.region_extent[0]
        self.time_wraps = bool(self.spans[0] or (o0 != 0 and o0 + e0 > lattice[0]))
        self.shift = tuple(self._shift(mu) for mu in range(D))

        # sub site -> full site
        grids = torch.meshgrid(*[torch.arange(n, device=device) for n in sub_lattice], indexing="ij")
        valid = torch.ones(sub_lattice, dtype=torch.bool, device=device)
        coords = []
        for mu in range(D):
            k = (grids[mu] - self.shift[mu]) % sub_lattice[mu]
            valid = valid & (k < self.region_extent[mu])
            coords.append((self.region_origin[mu] + k) % lattice[mu])
        full = _flat_index(coords, lattice)
        self.sites = torch.where(valid, full, torch.full_like(full, -1))
        self._flat_sites = self.sites.reshape(-1).clamp(min=0)
        # region links: both ends are region sites and full-lattice neighbours (U_mu at y joins y, y - e_mu)
        region = []
        for mu in range(D):
            partner = torch.roll(self.sites, 1, mu)
            xm = list(coords)
            xm[mu] = (coords[mu] - 1) % lattice[mu]
            region.append(valid & (partner == _flat_index(xm, lattice)))
        region = torch.stack(region)
        black = self.gather_site_mask(blocks.black) & valid
        active = self.gather_link_mask(blocks.active_links) & region
        fermion = self.gather_link_mask(blocks.inblock_links & blocks.black.unsqueeze(0)) & region
        self.masks = SubLatticeMasks(self.geometry, black, valid, active, fermion, region, blocks.margin)
        self.n_active = self.masks.n_active
        if self.n_active != blocks.n_active:
            raise ValueError(f"the sub-lattice holds {self.n_active} of the {blocks.n_active} active links")
        self._check_plaquettes(region, valid)
        self._check_parity(valid, coords)

        # index tables: links, active links, the even half of a Wilson field
        V, Vs = g.volume, self.geometry.volume
        mu_index = torch.arange(D, device=device).view(D, 1)
        self._link_index = (mu_index * V + self._flat_sites.view(1, -1)).reshape(-1)
        act_sub = active.reshape(D, -1).nonzero()  # (n_active, 2): (mu, sub site), row-major
        self._active_sub = act_sub[:, 0] * Vs + act_sub[:, 1]
        self._active_full = act_sub[:, 0] * V + self._flat_sites[act_sub[:, 1]]
        halves = site_tables(self.geometry, device)["sites"]
        self._half_full = [self._flat_sites.index_select(0, h) for h in halves]  # full flat site per sub half site
        self._half_lambda = [black.reshape(-1).index_select(0, h) for h in halves]  # bool: Lambda sites per half
        self._half_masks = {}
        # half <-> half: the position in the full lattice's half array of each Lambda site of a sub half
        full_halves = site_tables(g, device)["sites"]
        position = torch.empty(V, dtype=torch.long, device=device)
        for h in full_halves:
            position[h] = torch.arange(h.numel(), device=device)
        self._half_src = [position.index_select(0, f) for f in self._half_full]  # (V_s/2,), any value off Lambda
        self._lambda_sub = [m.nonzero().squeeze(-1) for m in self._half_lambda]  # sub half index of Lambda sites
        self._lambda_full = [s.index_select(0, i) for s, i in zip(self._half_src, self._lambda_sub)]

    # ---- geometry choices (methods, so that the tests can build mutants) -----------------------
    def _shift(self, mu):
        """s_mu of y = (k + s) mod n (module doc): parity of the full coordinate, and the full t = 0
        on the local t = 0 when the region holds a t = 0 time link."""
        n = self.geometry.lattice[mu]
        if self.spans[mu]:
            return 0
        if mu == 0 and self.time_wraps:
            return (self.region_origin[0] - self.full_geometry.lattice[0]) % n
        return self.region_origin[mu] % 2

    def fermion_time_sign(self, time_sign):
        """The time sign of the sub-lattice operator: the run's when a full t = 0 time link is a region
        link (then on the local t = 0), else +1 (module doc)."""
        return float(time_sign) if self.time_wraps else 1.0

    def _check_parity(self, valid, coords):
        """Every region site has the parity of its full site (the even half is the full path's)."""
        sub_par = parity(self.geometry, device=valid.device)
        full_par = sum(coords) % 2
        if bool((valid & (sub_par != full_par)).any()):
            raise ValueError("the sub-lattice parity differs from the full lattice's on some region site")

    def _check_plaquettes(self, region, valid):
        """Every plaquette of an active link lies in the region (checked on the full lattice, where
        the rolls are true neighbours): its six other links are region links."""
        g = self.full_geometry
        D = g.D
        reg = torch.zeros((D, g.volume), dtype=torch.bool, device=region.device)
        vflat = valid.reshape(-1)
        reg[:, self.sites.reshape(-1)[vflat]] = region.reshape(D, -1)[:, vflat]
        reg = reg.view((D,) + tuple(g.lattice))
        act = self.blocks.active_links
        #  o-->--o
        #  ^     |
        #  |  P  v
        #  o--<--o
        for mu in range(D):
            for nu in range(D):
                if nu == mu:
                    continue
                r_nu, r_mu = reg[nu], reg[mu]
                need = (torch.roll(r_nu, 1, mu), torch.roll(r_mu, 1, nu), r_nu, torch.roll(r_mu, -1, nu),
                        torch.roll(torch.roll(r_nu, -1, nu), 1, mu), torch.roll(r_nu, -1, nu))
                for m in need:
                    if bool((act[mu] & ~m).any()):
                        raise ValueError(f"the region (halo {self.halo}) misses links of the plaquettes of active "
                                         f"links at margin {self.blocks.margin}: use halo >= {max(0, 2 - self.blocks.margin)}")

    # ---- gathers -----------------------------------------------------------------------------
    def gather_site_mask(self, mask):
        """A full-lattice site field (lattice,) -> the sub-lattice (padding: entry of site 0)."""
        return mask.reshape(-1).index_select(0, self._flat_sites).reshape(self.geometry.lattice)

    def gather_link_mask(self, mask):
        """A full-lattice link field ((D,) + lattice) -> (D,) + sub lattice (padding: site 0)."""
        D = self.full_geometry.D
        return mask.reshape(D, -1).index_select(1, self._flat_sites).reshape((D,) + self.geometry.lattice)

    def sub_defect_mask(self, defect_mask):
        """The defect mask (2, D) + lattice of `utils.Defect` gathered to the sub-lattice; links that
        are not region links get the defect-free coupling (1, 0) (their plaquettes hold a zero link)."""
        dm = defect_mask.to(self.masks.region_links.device)
        D = self.full_geometry.D
        out = dm.reshape(2, D, -1).index_select(2, self._flat_sites).reshape((2, D) + self.geometry.lattice)
        region = self.masks.region_links.unsqueeze(0)
        default = torch.stack((torch.ones_like(out[0]), torch.zeros_like(out[1])))
        return torch.where(region, out, default)

    def gather_links(self, U):
        """Links (B, D) + lattice + (N, N) -> the sub-lattice links: the region links, zero elsewhere."""
        B, D, N = U.shape[0], U.shape[1], U.shape[-1]
        out = U.reshape(B, D * self.full_geometry.volume, N, N).index_select(1, self._link_index)
        out = out.reshape((B, D) + self.geometry.lattice + (N, N))
        return out * self.masks.link_mask(self.masks.region_links, out)

    def gather_active(self, P):
        """A full link-shaped field -> the sub-lattice, kept on the active links only (momenta)."""
        out = P.reshape(P.shape[0], -1, P.shape[-2], P.shape[-1]).index_select(1, self._link_index)
        out = out.reshape((P.shape[0], self.full_geometry.D) + self.geometry.lattice + P.shape[-2:])
        return out * self.masks.link_mask(self.masks.active_links, out)

    def lambda_half(self, field, parity=0):
        """A full-lattice Wilson field (B,) + lattice + (S, N) -> its Lambda sites on the half of the
        sub-lattice of `parity` (B, V_s/2, S, N), zero elsewhere. Parity 0 of the noise is the eta
        of `LambdaOnlyHeatBath` (`lambda_even_half`)."""
        g = self.full_geometry
        B = field.shape[0]
        out = field.reshape(B, g.volume, g.spin, g.N).index_select(1, self._half_full[parity])
        return out * self._lambda_mask(parity, out)

    def _lambda_mask(self, parity, like):
        key = (parity, str(like.device), like.real.dtype)
        m = self._half_masks.get(key)
        if m is None:
            m = self._half_lambda[parity].to(device=like.device, dtype=like.real.dtype).view(1, -1, 1, 1)
            self._half_masks[key] = m
        return m

    def lambda_even_half(self, eta):
        return self.lambda_half(eta, 0)

    def half_to_sub(self, x, parity):
        """A full-lattice half field of `parity` (B, V/2, S, N) -> the sub-lattice half of `parity`, its
        Lambda sites (zero elsewhere)."""
        out = x.index_select(1, self._half_src[parity])
        return out * self._lambda_mask(parity, out)

    def sub_to_half(self, x_sub, parity):
        """A sub-lattice half field of `parity` -> the full-lattice half of `parity`: its Lambda sites,
        zero elsewhere (a new tensor)."""
        out = x_sub.new_zeros((x_sub.shape[0], self.full_geometry.volume // 2) + tuple(x_sub.shape[2:]))
        out.index_copy_(1, self._lambda_full[parity], x_sub.index_select(1, self._lambda_sub[parity]))
        return out

    def scatter_active(self, U, U_sub, accepted=None):
        """U with its active links replaced by those of U_sub (a new tensor); where `accepted` ((B,)
        bool) is False the configuration is U bitwise."""
        B, D, N = U.shape[0], U.shape[1], U.shape[-1]
        out = U.clone()
        flat = out.view(B, D * self.full_geometry.volume, N, N)
        vals = U_sub.reshape(B, -1, N, N).index_select(1, self._active_sub)
        if accepted is not None:
            old = flat.index_select(1, self._active_full)
            vals = torch.where(accepted.view(B, 1, 1, 1), vals, old)
        flat.index_copy_(1, self._active_full, vals)
        return out

    def describe(self):
        """A JSON-able summary (run_meta)."""
        return {"lattice": list(self.geometry.lattice), "halo": self.halo, "spans": list(self.spans),
                "region_origin": list(self.region_origin), "region_extent": list(self.region_extent),
                "shift": list(self.shift), "time_wraps": self.time_wraps, "n_active": self.n_active,
                "volume_ratio": self.full_geometry.volume / self.geometry.volume}


# ---- the Lambda pseudofermion on the sub-lattice ------------------------------------------------------
class _SubLatticeLambda:
    """Mixin (module doc, "Terms on the sub-lattice"): operator on sub links x fermion_links, eta drawn
    with the full-lattice shape and gathered to Lambda, force x active-link mask, no fused kicks."""

    fuses_kicks = False

    def _init_sub(self, sub):
        self.sub = sub
        self.blocks = sub.masks

    def operator(self, U):
        c = self._op_cache
        key = self._operator_key()
        if c is not None and c[0] is U and c[1] == U._version and self._same_key(c[2], key):
            return c[3]
        op = self._half_lattice(U * self.blocks.link_mask(self.blocks.inblock_links, U))
        op._low = None
        self._op_cache = (U, U._version, key, op)
        return op

    def refresh(self, U, generator=None):
        """phi = D_hat^dag eta with eta of `LambdaOnlyHeatBath` drawn from the full-lattice shape."""
        self._clear_refresh()
        op = self.operator(U)
        eta = torch.randn(self.sub.full_geometry.wilson_shape(U.shape[0]), generator=generator, dtype=U.dtype,
                          device=U.device)
        eta = self.sub.lambda_even_half(eta)
        self._phi_h = op.apply_dagger(eta)
        self._X_h = None
        self._refresh_links = U
        self._refresh_version = U._version
        self._refresh_action = (eta.conj() * eta).real.reshape(eta.shape[0], -1).sum(1)
        self.stats["refresh_calls"] += 1

    def force(self, U):
        return self.blocks.link_mask(self.blocks.active_links, U) * super().force(U)


class SubLatticeFastLambda(_SubLatticeLambda, FastTwoFlavourWilson):
    """`defect_block.FastLambdaTwoFlavour` on the sub-lattice (`HalfLatticeWilson`). Keyword arguments
    of `FastTwoFlavourWilson`; `time_sign` is the run's (converted by `fermion_time_sign`)."""

    def __init__(self, kappa, sub, time_sign=-1.0, **kwargs):
        self._init_sub(sub)
        super().__init__(kappa, sub.geometry, time_sign=sub.fermion_time_sign(time_sign), **kwargs)

    def _half_lattice(self, links):
        return HalfLatticeWilson(links, self.kappa, self.geometry, self.time_sign, colour_product=self.colour_product)


class SubLatticeFusedLambda(_SubLatticeLambda, FusedForceTwoFlavourWilson):
    """`defect_block.FusedLambdaTwoFlavour` on the sub-lattice (`FusedHalfLatticeWilson`), with the
    optional fermion-force kernel (`md_target`) and CG kernels (`cg_target`, `cg_kernel`) of
    `fused_hmc.FusedForceTwoFlavourWilson` (kicks never fused: module doc)."""

    def __init__(self, kappa, sub, time_sign=-1.0, **kwargs):
        self._init_sub(sub)
        super().__init__(kappa, sub.geometry, time_sign=sub.fermion_time_sign(time_sign), **kwargs)

    def _half_lattice(self, links):
        return FusedHalfLatticeWilson(links, self.kappa, self.geometry, self.time_sign,
                                      colour_product=self.colour_product, kernel=self.kernel,
                                      link_layout=self.link_layout, strict=self.strict)


# ---- the trajectory --------------------------------------------------------------------------------
class SubLatticeBlockHMC:
    """One block-only HMC trajectory of full-lattice links U on the sub-lattice (module doc): the
    trajectory of `ddhmc.DDHMC(translation=None)` with the same draws, run on `sub`.

    Args: `sub` (`BlockSubLattice`), `hamiltonian` (an `orex.BlockOnlyHamiltonian` on `sub.masks` with
    sub-lattice terms), tau, n_steps, integrator, `md_target` (None: `hmc.HMC`; "cuda" / "cpu": the
    link and momentum update kernel of `fused_hmc.FusedHMC`), `profile` (None, or a dict that receives
    synchronised seconds per section: gather, refresh, momenta, md, energy, scatter).
    `trajectory(U, generator)` returns (U_new full, accepted (B,) bool, dH (B,), stats).
    """

    def __init__(self, sub, hamiltonian, tau, n_steps, integrator="omelyan", md_target=None, profile=None):
        self.sub = sub
        self.hamiltonian = hamiltonian
        self.geometry = sub.geometry
        cls_kwargs = {} if md_target is None else {"target": md_target}
        cls = HMC if md_target is None else FusedHMC
        self.hmc = cls(sub.geometry, hamiltonian, tau, n_steps, integrator=integrator, **cls_kwargs)
        self.profile = profile

    def _section(self, key, device, t0):
        if self.profile is None:
            return t0
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        t = time.perf_counter()
        if t0 is not None:
            self.profile[key] = self.profile.get(key, 0.0) + (t - t0)
        return t

    @torch.no_grad()
    def trajectory(self, U, generator=None):
        B, dev, sub = U.shape[0], U.device, self.sub
        t = self._section(None, dev, None)
        U_s = sub.gather_links(U)
        t = self._section("gather", dev, t)
        self.hamiltonian.refresh(U_s, generator)
        t = self._section("refresh", dev, t)
        # the momenta of DDHMC.momenta, drawn with the full link shape
        P_s = sub.gather_active(random_momenta(U.shape, generator=generator, dtype=U.dtype, device=dev))
        t = self._section("momenta", dev, t)
        U1, P1, force_evals = self.hmc.integrate(U_s, P_s)
        t = self._section("md", dev, t)
        active = self.sub.masks.link_mask(self.sub.masks.active_links, U_s) > 0
        U1 = torch.where(active, unitarize(U1), U_s)
        dH = self.hamiltonian.energy_difference(U_s, P_s, U1, P1)
        r = torch.rand(B, generator=generator, dtype=dH.dtype, device=dH.device)
        accepted = torch.log(r) < -dH
        t = self._section("energy", dev, t)
        U_new = sub.scatter_active(U, U1, accepted)
        self._section("scatter", dev, t)
        stats = {"exp_minus_dH": torch.exp(-dH), "force_evals": force_evals}
        return U_new, accepted, dH, stats
