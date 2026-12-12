"""One Dirichlet block around the defect: det D = det D_Lambda det D_rest det R (O-REX / NEO-REX with
N_f = 2 Wilson fermions, `orex_neorex_fermions_plan.md`; doc/fermions.md section 5h).

Conventions of neoqcd.fermions.dirac / lattice / ddhmc: D = 1 - kappa H, U_mu at array index n joins
n and n - e_mu ("x + mu" is array index n - 1), dense matrices in the C order (site, spin, colour)
with the sites of a set in lexicographic order.

Decomposition
-------------
The sites split into one block Lambda, a periodic box of extents b = (b_0, ..., b_{D-1}) with corner
`origin` (site n is in Lambda iff (n_mu - origin_mu) mod extent_mu < b_mu for every mu), and the
rest. A link is CUT iff exactly one of its endpoints is in Lambda; all other links (Lambda-Lambda
and rest-rest) are in-block. With H = H_in + H_cut as in `ddhmc`, D = D_bl - kappa H_cut and
D_bl = 1 - kappa H_in = D_Lambda (+) D_rest (Dirichlet at the faces of Lambda). The Schur complement
on the rest gives

    det D = det D_Lambda det D_rest det R,
    R = P (1 - D_rest^-1 D_dS D_Lambda^-1 D_d) P   on P = the rest sites with a neighbour in Lambda,

D_d = P_Lambda (-kappa H_cut) P_rest, D_dS = P_rest (-kappa H_cut) P_Lambda. The proof is the one
of the chessboard (`ddhmc` module doc, "Factorisation"): it uses only that H_cut joins Lambda and
the rest and that D_d reads the rest on P alone. `DefectBlockDecomposition` therefore carries the
attributes of `ddhmc.BlockDecomposition` under the same names, with Omega = Lambda ("black") and
Omega* = the rest ("white"): black, white, exterior_boundary (= P, the code's "dOmega*"),
interior_boundary (the sites of Lambda with a neighbour in the rest), cut_links, inblock_links,
active_links, and the cached `field_mask` / `link_mask`. `DDOperators`, `BlockWilsonDirac`,
`SchurTwoFlavour`, `BlockTwoFlavour` and the fast classes of `fast_ddhmc` work on it unchanged
(nothing is copied): R psi with two solves of D_bl (`DDOperators.R`), R^-1 psi with one full solve
(`DDOperators.R_inverse`), S_R = |R^-1 phi_R|^2 (`SchurTwoFlavour.action`). The DD translations
(`DDHMC(translation=...)`) and `expected_active_fraction` belong to the chessboard and are not
defined here (use translation=None).

Active links (the margin rule of the plan): `link_distance` is, for every link, the smallest number
of hops from one of its endpoints to a site outside Lambda (minimum over the two endpoints, 0 for a
link not inside Lambda), the definition of `pf_noise.block_link_distance`: 1 when an endpoint is on
the interior boundary of Lambda, 2 one site further in. `active_links` = (distance >= margin),
default margin 2, so an active link has no endpoint on the interior boundary: in a 4^4 block they
are the 32 links of the 2^4 centre, in a 6^4 block the 768 links of the 4^4 centre. Moving only
active links changes D_Lambda and R, never D_rest nor the cut hops. A direction in which the block
spans the whole lattice (b_mu = extent_mu) has no face, so it does not limit the distance.

Dense determinants (`restricted_dirac`, `restricted_log_det`; tiny lattices and single blocks)
--------------------------------------------------------------------------------------------
D_S = 1 - kappa H restricted to the rows and columns of a site set S (the hops that leave S
dropped; `exact.assemble_hopping`, boundary sign included). With all extents even the hops change
the global parity, so in the (even, odd) order of S, D_S = [[1, -kappa H_eo], [-kappa H_oe, 1]]
and det D_S = det D_S_hat, D_S_hat = 1 - kappa^2 H_eo H_oe on the even sites of S (the form of the
plan: dimension 1536 for a 4^4 block, 7776 for 6^4). `restricted_log_det` returns the N_f = 2
value log det(D_S^dag D_S) = 2 log|det D_S| per configuration, from the even-odd matrix or, with
even_odd=False, from the full one. `dense_schur_complement` builds R from the dense blocks of D
(the reference of the tests).

Frozen-noise Schur estimator (option 1 of the plan)
---------------------------------------------------
`FrozenSchurEstimator(term)`: at the start of a protocol phi = R(U_0) eta (eta complex Gaussian on P,
<|eta_i|^2> = 1; `term.refresh`, two solves of D_bl), then phi is held fixed and
S_Schur(U) = |R(U)^-1 phi|^2 (one full solve) along the protocol, W_Schur = S_Schur(U) - eta^dag eta.
With A = R(U)^-1 R(U_0), W_Schur = eta^dag (A^dag A - 1) eta, so for every U (exact identity)

    E_eta[exp(-W_Schur)] = 1 / det(A^dag A) = |det R(U)|^2 / |det R(U_0)|^2,

and with the exact dense block factor the full N_f = 2 ratio is recovered:
|det D(U)|^2 / |det D(U_0)|^2 = (|det D_Lambda(U)|^2 / |det D_Lambda(U_0)|^2) E_eta[exp(-W_Schur)]
when only active links moved (D_rest fixed). E[W] = sum (a_i - 1), Var[W] = sum (a_i - 1)^2 over the
eigenvalues a_i of A^dag A (doc/pseudofermion_flow.md, section 1.3); exp(-W) has a finite variance
iff every a_i > 1/2. Convention note: the plan writes phi = R^dag(U_0) eta together with
S = phi^dag (R R^dag)^-1 phi; that pair does not give S(U_0) = eta^dag eta unless R is normal. The
consistent pair, used here and by `SchurTwoFlavour`, is phi = R eta with S = |R^-1 phi|^2 =
phi^dag (R R^dag)^-1 phi (the other consistent choice, phi = R^dag eta with phi^dag (R^dag R)^-1 phi,
has the same law).

Block pseudofermion on Lambda only (`FastLambdaTwoFlavour`, `FusedLambdaTwoFlavour`)
-----------------------------------------------------------------------------------
The block term of `fast_ddhmc` (`FastBlockTwoFlavour`) represents |det D_bl|^2 = |det D_Lambda|^2
|det D_rest|^2 with one pseudofermion on the whole lattice. In a block-only update D_rest does not
change, so its part only costs solves (the CG on D_bl converges at the rate of D_rest, about that of
a full solve when the rest is most of the lattice) and adds a constant to the action. The
Lambda-only variants draw the heat-bath noise eta on the sites of Lambda only (the same full-lattice
draw as the parent, then masked): with D_bl_hat = D_Lambda_hat (+) D_rest_hat block diagonal in
the even-odd form, phi = D_bl_hat^dag eta vanishes on the rest, the CG stays in Lambda and
S = |eta_Lambda|^2 at the refresh, i.e. a pseudofermion for |det D_Lambda|^2 alone. On the active
links (which never touch the rest) the force is the parent's for the same eta_Lambda, so the
update has the same target exp(-S_g) |det D_Lambda|^2 there; the only difference is the dropped
constant |det D_rest|^2 and the cost.
"""

import torch

from neoqcd.fermions.ddhmc import BlockDecomposition
from neoqcd.fermions.dirac import _kappa_tensor
from neoqcd.fermions.exact import assemble_hopping
from neoqcd.fermions.fast import site_tables, to_half
from neoqcd.fermions.fast_ddhmc import FastBlockTwoFlavour, FusedBlockTwoFlavour
from neoqcd.fermions.lattice import parity

__all__ = ["DefectBlockDecomposition", "defect_link_mask", "defect_link_sites", "defect_block_origin",
           "site_indices", "restricted_dirac", "restricted_log_det", "dense_schur_complement",
           "FrozenSchurEstimator", "LambdaOnlyHeatBath", "FastLambdaTwoFlavour", "FusedLambdaTwoFlavour"]


class DefectBlockDecomposition(BlockDecomposition):
    """One block Lambda (periodic box of extents `block_size` with corner `origin`) and the rest
    (module doc). Attributes as `ddhmc.BlockDecomposition` (black = Lambda, white = rest,
    exterior_boundary = P, interior_boundary, cut_links, inblock_links, active_links; masks are
    B-independent, bool, built on `device`), plus block_size, origin, margin, colour /
    block_index (0 in Lambda, 1 in the rest), `site_depth` (lattice, long: hops from a site of
    Lambda to the rest, 0 outside) and `link_distance` ((D,) + lattice, long: module doc).

    block_size: an int (all directions) or D ints with 1 <= b_mu <= extent_mu, not all equal to the
    extents (the rest must not be empty). origin: D ints (default 0), taken modulo the extents.
    margin: active links are those with link_distance >= margin (>= 1).
    """

    def __init__(self, geometry, block_size, origin=None, margin=2, device=None):
        self._mask_cache = {}
        D = geometry.D
        lattice = geometry.lattice
        if isinstance(block_size, int):
            block_size = (block_size,) * D
        block_size = tuple(int(b) for b in block_size)
        if len(block_size) != D:
            raise ValueError(f"block_size needs {D} entries, got {block_size}")
        for mu, (n, b) in enumerate(zip(lattice, block_size)):
            if not 1 <= b <= n:
                raise ValueError(f"block size {b} in direction {mu} must be between 1 and the extent {n}")
        if block_size == tuple(lattice):
            raise ValueError("the block is the whole lattice: the rest is empty")
        origin = (0,) * D if origin is None else tuple(int(o) for o in origin)
        if len(origin) != D:
            raise ValueError(f"origin needs {D} entries, got {origin}")
        origin = tuple(o % n for o, n in zip(origin, lattice))
        margin = int(margin)
        if margin < 1:
            raise ValueError(f"margin must be >= 1, got {margin}")
        self.geometry = geometry
        self.block_size = block_size
        self.origin = origin
        self.margin = margin
        grids = torch.meshgrid(*[torch.arange(n, device=device) for n in lattice], indexing="ij")
        local = [(g - o) % n for g, o, n in zip(grids, origin, lattice)]
        inside = torch.ones(lattice, dtype=torch.bool, device=device)
        for y, b in zip(local, block_size):
            inside = inside & (y < b)
        self.black = inside
        self.white = ~inside
        self.colour = self.white.long()
        self.block_index = self.colour.clone()
        # hops from a site of Lambda to the rest: through the lower face y + 1, the upper face b - y;
        # a direction without faces (b = extent) does not count
        far = sum(lattice) + 1
        depth = torch.full(lattice, far, dtype=torch.long, device=device)
        for y, b, n in zip(local, block_size, lattice):
            if b < n:
                depth = torch.minimum(depth, torch.minimum(y + 1, b - y))
        self.site_depth = torch.where(inside, depth, torch.zeros_like(depth))
        nb_in = torch.zeros_like(inside)
        nb_out = torch.zeros_like(inside)
        for mu in range(D):
            for s in (1, -1):
                nb_in = nb_in | torch.roll(inside, s, mu)
                nb_out = nb_out | torch.roll(self.white, s, mu)
        self.interior_boundary = inside & nb_out
        self.exterior_boundary = self.white & nb_in
        # U_mu at n joins n and n - 1 (array index) along mu: roll by +1 brings the partner to n
        self.cut_links = torch.stack([inside ^ torch.roll(inside, 1, mu) for mu in range(D)])
        self.inblock_links = ~self.cut_links
        # o---o---o---o
        # |   o---o   |    active: the links of the core, both endpoints at depth >= margin
        # o---o---o---o
        self.link_distance = torch.stack([torch.minimum(self.site_depth, torch.roll(self.site_depth, 1, mu))
                                          for mu in range(D)])
        self.active_links = self.link_distance >= margin

    def expected_active_fraction(self):
        raise NotImplementedError("the chessboard formula of BlockDecomposition does not apply to one block; "
                                  "use active_fraction")

    @property
    def n_active(self):
        return int(self.active_links.sum().item())

    def block_sites(self):
        """Flat lexicographic indices of the sites of Lambda."""
        return site_indices(self.black)

    def rest_sites(self):
        """Flat lexicographic indices of the sites of the rest."""
        return site_indices(self.white)

    def boundary_sites(self):
        """Flat lexicographic indices of P (= exterior_boundary, the support of phi_R)."""
        return site_indices(self.exterior_boundary)

    def schur_dimension(self):
        """Complex dimension of R (and of phi_R): |P| x spin x colour."""
        g = self.geometry
        return int(self.exterior_boundary.sum().item()) * g.spin * g.N

    def block_dimension(self, even_odd=True):
        """Dimension of the dense block matrix: even sites of Lambda (or all its sites) x spin x colour."""
        g = self.geometry
        sites = self.block_sites()
        if even_odd:
            sites = sites[parity(g, device=sites.device).reshape(-1)[sites] == 0]
        return int(sites.numel()) * g.spin * g.N


def site_indices(mask):
    """Flat lexicographic indices of the True sites of a lattice-shaped bool mask."""
    return mask.reshape(-1).nonzero().squeeze(-1)


def defect_link_mask(defect_mask):
    """(D,) + lattice bool: the links whose coupling depends on bc (defect_mask[1] != 0, the layout
    of `utils.Defect.create_defect_mask`)."""
    return torch.as_tensor(defect_mask)[1] != 0


def defect_link_sites(defect_mask):
    """Lattice-shaped bool: the endpoints of the defect links (U_mu at n joins n and n - e_mu)."""
    links = defect_link_mask(defect_mask)
    sites = torch.zeros(links.shape[1:], dtype=torch.bool, device=links.device)
    for mu in range(links.shape[0]):
        # the endpoint n - e_mu of the link at n: roll by -1 brings links[mu][j + 1] to j
        sites = sites | links[mu] | torch.roll(links[mu], -1, mu)
    return sites


def _cyclic_span(occupied):
    """(lo, length) of the shortest cyclic interval holding every True entry of a 1D bool list."""
    n = len(occupied)
    if all(occupied):
        return 0, n
    if not any(occupied):
        raise ValueError("no occupied coordinate")
    best_gap, best_end = -1, 0
    for start in range(n):  # the longest run of free coordinates starting at `start`
        if occupied[start] or not occupied[start - 1]:
            continue
        k = 0
        while not occupied[(start + k) % n]:
            k += 1
        if k > best_gap:
            best_gap, best_end = k, (start + k) % n
    return best_end, n - best_gap


def defect_block_origin(defect_mask, block_size):
    """Corner of a block of extents `block_size` centred on the endpoints of the defect links, axis
    by axis (the shortest cyclic interval holding them, centred with the extra site on the upper
    side when b - span is odd). Raises when the span is longer than the block in some direction."""
    sites = defect_link_sites(defect_mask)
    D = sites.dim()
    if isinstance(block_size, int):
        block_size = (block_size,) * D
    origin = []
    for mu in range(D):
        others = tuple(a for a in range(D) if a != mu)
        occupied = (sites.sum(dim=others) > 0).tolist() if others else sites.tolist()
        lo, span = _cyclic_span(occupied)
        b = int(block_size[mu])
        if span > b:
            raise ValueError(f"the defect spans {span} sites in direction {mu}, more than the block size {b}")
        origin.append((lo - (b - span) // 2) % len(occupied))
    return tuple(origin)


def restricted_dirac(U, kappa, geometry, sites, time_sign=-1.0, even_odd=True):
    """Dense D_S for the site set `sites` (flat indices, lexicographic), batched (B, n, n): with
    even_odd D_S_hat = 1 - kappa^2 H_eo H_oe on the even sites of S (n = even sites x S x N, det equal
    to det D_S; needs even extents), else 1 - kappa H on all of S."""
    sites = sites.to(U.device)
    B = U.shape[0]
    k = _kappa_tensor(kappa, B, U.device).to(U.dtype).view(-1, 1, 1)
    if not even_odd:
        H = assemble_hopping(U, geometry, sites, sites, time_sign)
        return torch.eye(H.shape[-1], dtype=U.dtype, device=U.device) - k * H
    if not geometry.has_even_extents:
        raise ValueError(f"the even-odd form needs even extents, got lattice {geometry.lattice}")
    par = parity(geometry, device=U.device).reshape(-1)[sites]
    even, odd = sites[par == 0], sites[par == 1]
    H_eo = assemble_hopping(U, geometry, even, odd, time_sign)
    H_oe = assemble_hopping(U, geometry, odd, even, time_sign)
    eye = torch.eye(H_eo.shape[1], dtype=U.dtype, device=U.device)
    return eye - k ** 2 * torch.matmul(H_eo, H_oe)


def restricted_log_det(U, kappa, geometry, sites, time_sign=-1.0, even_odd=True, chunk=1):
    """log det(D_S^dag D_S) = 2 log|det D_S| per configuration, (B,) float64 (N_f = 2), from the dense
    `restricted_dirac` of `chunk` configurations at a time (memory: a 6^4 block in the even-odd
    form is a 7776^2 complex matrix, ~1 GB, plus two of the same size while it is assembled)."""
    B = U.shape[0]
    kappa_t = _kappa_tensor(kappa, B, U.device)
    out = []
    for start in range(0, B, int(chunk)):
        stop = min(B, start + int(chunk))
        k = kappa_t if kappa_t.shape[0] == 1 else kappa_t[start:stop]
        M = restricted_dirac(U[start:stop], k, geometry, sites, time_sign, even_odd)
        out.append(2.0 * torch.linalg.slogdet(M)[1])
        del M
    return torch.cat(out)


def dense_schur_complement(U, kappa, blocks, time_sign=-1.0):
    """Dense R (B, n_P, n_P) on the sites P = blocks.exterior_boundary (lexicographic x spin x colour,
    the order of `dense_matrix` with that support), from the dense blocks of the full (not even-odd)
    D: R = [1 - D_rest^-1 D_dS D_Lambda^-1 D_d] restricted to P. For tiny lattices (tests)."""
    g = blocks.geometry
    lam, rest = blocks.block_sites().to(U.device), blocks.rest_sites().to(U.device)
    k = _kappa_tensor(kappa, U.shape[0], U.device).to(U.dtype).view(-1, 1, 1)
    D_ll = restricted_dirac(U, kappa, g, lam, time_sign, even_odd=False)
    D_rr = restricted_dirac(U, kappa, g, rest, time_sign, even_odd=False)
    D_d = -k * assemble_hopping(U, g, lam, rest, time_sign)  # Lambda <- rest
    D_ds = -k * assemble_hopping(U, g, rest, lam, time_sign)  # rest <- Lambda
    K = torch.linalg.solve(D_rr, torch.matmul(D_ds, torch.linalg.solve(D_ll, D_d)))
    on_p = blocks.exterior_boundary.reshape(-1).to(U.device)[rest]
    idx = (on_p.nonzero().squeeze(-1)[:, None] * (g.spin * g.N)
           + torch.arange(g.spin * g.N, device=U.device)[None, :]).reshape(-1)
    one_minus_K = torch.eye(K.shape[-1], dtype=U.dtype, device=U.device) - K
    return one_minus_K[:, idx][:, :, idx]


class FrozenSchurEstimator:
    """Option 1 of the plan (module doc): phi = R(U_0) eta drawn once by `start` and held fixed;
    `action(U)` = |R(U)^-1 phi|^2 (one full solve), `work(U)` = action(U) - eta^dag eta.

    `term`: a `ddhmc.SchurTwoFlavour` or `fast_ddhmc.FastSchurTwoFlavour` built on a
    `DefectBlockDecomposition`; its refresh (two solves of D_bl, raising on an unconverged solve)
    draws phi, its `action` evaluates S_Schur, and its stats count the solves. Batched: one eta per
    configuration of the batch (repeat U to draw several per gauge field).
    """

    def __init__(self, term):
        self.term = term
        self.S0 = None

    def start(self, U0, generator=None):
        """Draw phi = R(U_0) eta; returns eta^dag eta (B,) = S_Schur(U_0) without a solve."""
        self.term.refresh(U0, generator)
        self.S0 = self.term._refresh_action.clone()
        return self.S0

    def action(self, U):
        if self.S0 is None:
            raise RuntimeError("call start(U0, generator) first")
        return self.term.action(U)

    def work(self, U):
        """W_Schur(U) = S_Schur(U) - eta^dag eta, (B,)."""
        return self.action(U) - self.S0


class LambdaOnlyHeatBath:
    """Mixin for `fast_ddhmc.FastBlockTwoFlavour` / `FusedBlockTwoFlavour` (module doc, "Block
    pseudofermion on Lambda only"): `refresh` is the parent's (`fast.FastTwoFlavourWilson.refresh`,
    the same full-lattice draw of eta) with eta set to zero outside Lambda (`blocks.black`) before
    phi = D_bl_hat^dag eta, so the refresh action is |eta_Lambda|^2."""

    def _lambda_mask(self, like):
        """Even-site mask of Lambda, real (1, V/2, 1, 1) on like's device and real dtype (cached)."""
        key = (str(like.device), like.real.dtype)
        cache = self.__dict__.setdefault("_lambda_masks", {})
        if key not in cache:
            sites = site_tables(self.geometry, like.device)["sites"][0]
            flat = self.blocks.black.reshape(-1).to(device=like.device, dtype=like.real.dtype)
            cache[key] = flat.index_select(0, sites).view(1, -1, 1, 1)
        return cache[key]

    def refresh(self, U, generator=None):
        self._clear_refresh()
        op = self.operator(U)
        eta = torch.randn(self.geometry.wilson_shape(U.shape[0]), generator=generator, dtype=U.dtype, device=U.device)
        eta = to_half(eta, self.geometry)
        #   ,_,
        #  (O,O)   eta lives on Lambda; the rest of the lattice stays dark
        #  (   )
        #  -"-"-
        eta = eta * self._lambda_mask(eta)
        self._phi_h = op.apply_dagger(eta)
        self._X_h = None
        self._refresh_links = U
        self._refresh_version = U._version
        self._refresh_action = (eta.conj() * eta).real.reshape(eta.shape[0], -1).sum(1)
        self.stats["refresh_calls"] += 1


class FastLambdaTwoFlavour(LambdaOnlyHeatBath, FastBlockTwoFlavour):
    """`FastBlockTwoFlavour` with the pseudofermion on Lambda only (`LambdaOnlyHeatBath`)."""


class FusedLambdaTwoFlavour(LambdaOnlyHeatBath, FusedBlockTwoFlavour):
    """`FusedBlockTwoFlavour` with the pseudofermion on Lambda only (`LambdaOnlyHeatBath`)."""
