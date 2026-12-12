"""Tests of neoqcd.fermions.defect_block (one Dirichlet block around the defect, det D = det D_Lambda
det D_rest det R, the frozen-noise Schur estimator). The measurement script is tested in
test_fermions_orex_schur.py.

CPU, complex128, fixed seeds:
- geometry: partition, cut links, P, the link distance against a breadth-first count and against
  `pf_noise.block_link_distance`, wrapping blocks and blocks spanning a whole direction, the margin-2
  cores of 4^4 and 6^4 blocks around the L_d = 2 defect on 8^4, the centring, the refusals;
- the dense factorisation log|det D|^2 = log|det D_Lambda|^2 + log|det D_rest|^2 + log|det R|^2 with
  and without the even-odd form (2D 8x8 SU(3), 4D 4^4 SU(2), 4D 4 x 2^3 SU(3); both time signs; a
  wrapping block, a block spanning the time direction, a block of odd extents), the phase, R and R^-1
  of the solver path (`DDOperators`) against the dense Schur complement;
- the frozen-noise estimator (reference and fast Schur terms): phi = R(U_0) eta, S(U_0) = eta^dag eta,
  the quadratic form W = eta^dag (A^dag A - 1) eta with A = R(U_1)^-1 R(U_0) (dense), the identity
  E exp(-W) = |det R_1|^2 / |det R_0|^2 = det-ratio of D over det-ratio of D_Lambda, and a Monte Carlo
  average over 4000 noise fields against it (mean, E W and Var W against the dense spectrum);
- the block pseudofermion on Lambda only (`FastLambdaTwoFlavour`, `FusedLambdaTwoFlavour`) against the
  full block term with the same draw.
"""

import math
import unittest

import numpy as np
import torch

from neoqcd.fermions._gauge import Defect, SUN_haar, SUN_mul
from neoqcd.fermions.algebra import expi, random_algebra
from neoqcd.fermions.ddhmc import BlockDecomposition, DDOperators, SchurTwoFlavour
from neoqcd.fermions.defect_block import (DefectBlockDecomposition, FastLambdaTwoFlavour, FrozenSchurEstimator,
                                          FusedLambdaTwoFlavour, defect_block_origin, defect_link_mask,
                                          dense_schur_complement, restricted_dirac, restricted_log_det)
from neoqcd.fermions.dirac import dense_matrix
from neoqcd.fermions.exact import log_det_two_flavour
from neoqcd.fermions.fast_ddhmc import FastBlockTwoFlavour, FastSchurTwoFlavour
from neoqcd.fermions.lattice import Geometry
from neoqcd.fermions.pf_noise import block_link_distance

G2 = Geometry(2, 8, 8, 3)  # 2D 8x8 SU(3)
G4_SU2 = Geometry(4, 4, 4, 2)  # 4^4 SU(2)
G4_SMALL = Geometry(4, 4, 2, 3)  # 4 x 2^3 SU(3)
G8 = Geometry(4, 8, 8, 3)  # 8^4 SU(3): masks only


def haar(geometry, batch, seed):
    gen = torch.Generator().manual_seed(seed)
    return SUN_haar(geometry.link_shape(batch)[:-1], generator=gen)


def smooth(geometry, batch, seed, scale=0.4):
    return expi(scale * random_algebra(geometry.link_shape(batch), torch.Generator().manual_seed(seed)))


class _Wrapped:
    """`apply` = mask * fn(mask * psi), with `support` for dense_matrix (batch-1 links)."""

    def __init__(self, fn, geometry, support):
        self.fn = fn
        self.geometry = geometry
        self.support = support
        self.dtype = torch.cdouble
        self.device = torch.device("cpu")

    def apply(self, psi):
        m = self.support.reshape((1,) + self.support.shape + (1, 1)).to(psi.real.dtype)
        return m * self.fn(m * psi)


def rotate_active(U, blocks, eps, seed):
    X = random_algebra(U.shape, generator=torch.Generator().manual_seed(seed), dtype=U.dtype)
    return SUN_mul(expi(eps * blocks.link_mask(blocks.active_links, U) * X), U)


def bfs_depth(inside):
    """Hops from every site of `inside` to the nearest site outside, by relaxation (0 outside)."""
    big = sum(inside.shape) * 4
    d = torch.where(inside, torch.full(inside.shape, big), torch.zeros(inside.shape, dtype=torch.long))
    while True:
        nb = d
        for mu in range(inside.dim()):
            for s in (1, -1):
                nb = torch.minimum(nb, torch.roll(d, s, mu) + 1)
        new = torch.where(inside, nb, d)
        if torch.equal(new, d):
            return d
        d = new


# ---------------------------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------------------------
class GeometryTest(unittest.TestCase):

    def check(self, geometry, block_size, origin, margin=2):
        bd = DefectBlockDecomposition(geometry, block_size, origin=origin, margin=margin)
        D = geometry.D
        b = bd.block_size
        self.assertTrue(bool((bd.black ^ bd.white).all()))
        self.assertEqual(int(bd.black.sum()), math.prod(b))
        # membership by explicit coordinates
        grids = torch.meshgrid(*[torch.arange(n) for n in geometry.lattice], indexing="ij")
        inside = torch.ones(geometry.lattice, dtype=torch.bool)
        for g, o, x, n in zip(grids, bd.origin, b, geometry.lattice):
            inside &= ((g - o) % n) < x
        self.assertTrue(torch.equal(inside, bd.black))
        for mu in range(D):
            partner = torch.roll(inside, 1, mu)  # the other endpoint of U_mu at n (array n - 1)
            self.assertTrue(torch.equal(bd.cut_links[mu], inside != partner))
            self.assertTrue(torch.equal(bd.inblock_links[mu], inside == partner))
        nb_in = torch.zeros_like(inside)
        nb_out = torch.zeros_like(inside)
        for mu in range(D):
            for s in (1, -1):
                nb_in |= torch.roll(inside, s, mu)
                nb_out |= torch.roll(~inside, s, mu)
        self.assertTrue(torch.equal(bd.exterior_boundary, ~inside & nb_in))
        self.assertTrue(torch.equal(bd.interior_boundary, inside & nb_out))
        depth = bfs_depth(inside)
        self.assertTrue(torch.equal(depth, bd.site_depth))
        for mu in range(D):
            ref = torch.minimum(depth, torch.roll(depth, 1, mu))
            self.assertTrue(torch.equal(ref, bd.link_distance[mu]))
        self.assertTrue(torch.equal(bd.active_links, bd.link_distance >= margin))
        # an active link never touches the interior boundary (margin >= 2) nor leaves Lambda
        for mu in range(D):
            a = bd.active_links[mu]
            self.assertTrue(bool((inside[a] & torch.roll(inside, 1, mu)[a]).all()))
            if margin >= 2:
                touches = bd.interior_boundary | torch.roll(bd.interior_boundary, 1, mu)
                self.assertFalse(bool((a & touches).any()))
        self.assertEqual(bd.schur_dimension(), int(bd.exterior_boundary.sum()) * geometry.spin * geometry.N)
        return bd

    def test_cases_and_wrapping(self):
        self.check(G2, 4, (6, 5))
        self.check(G2, (8, 4), (0, 2))  # the block spans the time direction: only x has faces
        self.check(G2, (3, 5), (7, 7), margin=1)
        self.check(G4_SU2, 2, (3, 3, 0, 1), margin=1)
        self.check(G8, 4, (6, 7, 7, 7))
        self.check(G8, 6, (5, 6, 6, 6))
        bd = self.check(G2, (8, 4), (0, 2))
        self.assertFalse(bool(bd.cut_links[0].any()))  # no face along time

    def test_distance_matches_pf_noise_convention(self):
        """Inside a block at the origin the distance is that of the chessboard measurement (d = 1 on the
        interior boundary, 2 in the core): `pf_noise.block_link_distance`."""
        bd = DefectBlockDecomposition(G8, 4, origin=(0, 0, 0, 0))
        ref = block_link_distance(BlockDecomposition(G8, 4))
        inner = torch.stack([bd.black & torch.roll(bd.black, 1, mu) for mu in range(4)])
        self.assertTrue(torch.equal(bd.link_distance[inner], ref[inner]))
        self.assertTrue(bool((bd.link_distance[~inner] == 0).all()))

    def test_cores_around_the_defect(self):
        """8^4, L_d = 2 defect at t = 0, x = 0 (the drivers' defaults): the 4^4 block has the 32 links of
        its 2^4 core active, the 8 defect links among them; the 6^4 block the 768 links of its 4^4 core;
        dense dimensions 1536 and 7776 (the c-dependent links: test_fermions_orex_schur)."""
        dmask = Defect(4, 8, 8, 2, time_slice=0, space_slice=0).create_defect_mask()
        dlinks = defect_link_mask(dmask)
        self.assertEqual(int(dlinks.sum()), 8)
        for b, origin, n_active, dim in ((4, (6, 7, 7, 7), 32, 1536), (6, (5, 6, 6, 6), 768, 7776)):
            self.assertEqual(defect_block_origin(dmask, b), origin)
            bd = DefectBlockDecomposition(G8, b, origin=defect_block_origin(dmask, b))
            self.assertEqual(bd.n_active, n_active)
            self.assertEqual(int((dlinks & bd.active_links).sum()), 8)
            self.assertEqual(bd.block_dimension(), dim)
            self.assertEqual(bd.block_dimension(even_odd=False), 2 * dim)
            self.assertEqual(int(bd.exterior_boundary.sum()), 8 * b ** 3)
        with self.assertRaises(ValueError):
            defect_block_origin(dmask, 1)  # the defect spans 2 sites in every direction

    def test_refusals(self):
        with self.assertRaises(ValueError):
            DefectBlockDecomposition(G2, 8)  # the whole lattice
        with self.assertRaises(ValueError):
            DefectBlockDecomposition(G2, 9)
        with self.assertRaises(ValueError):
            DefectBlockDecomposition(G2, 0)
        with self.assertRaises(ValueError):
            DefectBlockDecomposition(G2, 4, margin=0)
        with self.assertRaises(ValueError):
            DefectBlockDecomposition(G2, (4, 4, 4))
        with self.assertRaises(NotImplementedError):
            DefectBlockDecomposition(G2, 4).expected_active_fraction()


# ---------------------------------------------------------------------------------------------
# dense factorisation
# ---------------------------------------------------------------------------------------------
class FactorisationTest(unittest.TestCase):

    def run_case(self, geometry, block_size, origin, kappa, U, time_sign=-1.0, solver_R=True):
        bd = DefectBlockDecomposition(geometry, block_size, origin=origin, margin=1)
        all_sites = torch.arange(geometry.volume)
        lam, rest = bd.block_sites(), bd.rest_sites()
        R = dense_schur_complement(U, kappa, bd, time_sign)
        self.assertEqual(R.shape[-1], bd.schur_dimension())
        s_R, ld_R = torch.linalg.slogdet(R)
        ld_R = 2.0 * ld_R
        # full (not even-odd) matrices: sign / phase and log|det|
        full = {name: torch.linalg.slogdet(restricted_dirac(U, kappa, geometry, sites, time_sign, even_odd=False))
                for name, sites in (("all", all_sites), ("lam", lam), ("rest", rest))}
        msgs = []
        for eo in (True, False):
            if eo:
                ld_full = log_det_two_flavour(U, kappa, geometry, time_sign, method="assembled")
                ld_lam = restricted_log_det(U, kappa, geometry, lam, time_sign, even_odd=True)
                ld_rest = restricted_log_det(U, kappa, geometry, rest, time_sign, even_odd=True)
            else:
                ld_full, ld_lam, ld_rest = (2.0 * full[name][1] for name in ("all", "lam", "rest"))
            err = (ld_full - (ld_lam + ld_rest + ld_R)).abs().max().item()
            msgs.append(f"eo={eo}: {ld_full[0].item():.10f} = {ld_lam[0].item():.6f} + {ld_rest[0].item():.6f} "
                        f"+ {ld_R[0].item():.6f}, mismatch {err:.1e}")
            self.assertLess(err, 1e-9, msgs[-1])
        # the phase as well: det D = det D_Lambda det D_rest det R
        self.assertLess((full["all"][0] - full["lam"][0] * full["rest"][0] * s_R).abs().max().item(), 1e-9)
        # restricted_log_det without even-odd is the same number
        self.assertLess((restricted_log_det(U, kappa, geometry, lam, time_sign, even_odd=False)
                         - 2.0 * full["lam"][1]).abs().max().item(), 1e-12)
        if solver_R:
            for b in range(U.shape[0]):
                ops = DDOperators(U[b:b + 1], kappa, bd, time_sign=time_sign, tol=1e-13)
                MR = dense_matrix(_Wrapped(ops.R, geometry, bd.exterior_boundary))
                rel = (MR - R[b]).abs().max().item() / R[b].abs().max().item()
                self.assertLess(rel, 1e-9, f"R: solver path against the dense Schur complement, {rel:.1e}")
                if geometry.D == 2:
                    MRi = dense_matrix(_Wrapped(ops.R_inverse, geometry, bd.exterior_boundary))
                    rel_i = (MRi - torch.linalg.inv(R[b])).abs().max().item() / MRi.abs().max().item()
                    self.assertLess(rel_i, 1e-9)
        return msgs

    def test_2d_wrapping_block_both_signs(self):
        for ts in (-1.0, 1.0):
            U = torch.cat([haar(G2, 1, 31), smooth(G2, 1, 32)])
            self.run_case(G2, 4, (6, 5), 0.2, U, time_sign=ts)

    def test_2d_block_spanning_time(self):
        """The block holds whole time lines: the antiperiodic t = 0 links are inside D_Lambda."""
        U = torch.cat([haar(G2, 1, 33), smooth(G2, 1, 34)])
        self.run_case(G2, (8, 4), (0, 2), 0.2, U)
        self.run_case(G2, (3, 5), (7, 7), 0.2, U[:1])  # odd extents of the block: unequal parities

    def test_4d_su3_small(self):
        U = torch.cat([haar(G4_SMALL, 1, 35), smooth(G4_SMALL, 1, 36)])
        self.run_case(G4_SMALL, (2, 2, 2, 2), (3, 0, 0, 0), 0.12, U)
        self.run_case(G4_SMALL, (2, 2, 2, 2), (3, 0, 0, 0), 0.12, U, time_sign=1.0)

    def test_4d_su2_4x4x4x4(self):
        """4^4 SU(2), a 2^4 block wrapping in t and x (dense matrices of size 2048; R of size 512 from
        the dense blocks only)."""
        U = smooth(G4_SU2, 1, 37, scale=0.6)
        self.run_case(G4_SU2, 2, (3, 3, 0, 1), 0.12, U, solver_R=False)

    def test_restricted_log_det_chunks_and_kappa(self):
        U = torch.cat([haar(G2, 1, 38), smooth(G2, 1, 39), smooth(G2, 1, 40)])
        sites = DefectBlockDecomposition(G2, 4, origin=(1, 2)).block_sites()
        kt = torch.tensor([0.15, 0.2, 0.25], dtype=torch.float64)
        whole = restricted_log_det(U, kt, G2, sites, chunk=3)
        for b in range(3):
            one = restricted_log_det(U[b:b + 1], float(kt[b]), G2, sites)
            self.assertLess(abs(one.item() - whole[b].item()), 1e-11)
        self.assertLess((restricted_log_det(U, 0.2, G2, sites, chunk=1)
                         - restricted_log_det(U, 0.2, G2, sites, chunk=2)).abs().max().item(), 1e-12)


# ---------------------------------------------------------------------------------------------
# frozen-noise Schur estimator
# ---------------------------------------------------------------------------------------------
def _eta_of(term, U, gen_state):
    """The eta that `term.refresh(U, generator)` draws from a generator in state `gen_state`."""
    gen = torch.Generator()
    gen.set_state(gen_state)
    return term._draw_eta(U, gen)


class FrozenSchurTest(unittest.TestCase):
    KAPPA = 0.2

    def setUp(self):
        self.bd = DefectBlockDecomposition(G2, 4, origin=(6, 5), margin=1)
        self.U0 = haar(G2, 1, 41)

    def _moved(self, eps):
        U1 = rotate_active(self.U0, self.bd, eps, 42)
        # the rest operator does not see the active links
        rest = self.bd.rest_sites()
        d = (restricted_log_det(U1, self.KAPPA, G2, rest) - restricted_log_det(self.U0, self.KAPPA, G2, rest))
        self.assertLess(d.abs().item(), 1e-12)
        return U1

    def test_quadratic_form_and_identity(self):
        bd, U0, k = self.bd, self.U0, self.KAPPA
        U1 = self._moved(0.4)
        R0 = dense_schur_complement(U0, k, bd)[0]
        R1 = dense_schur_complement(U1, k, bd)[0]
        A = torch.linalg.solve(R1, R0)
        AA = A.conj().T @ A
        P = bd.boundary_sites()
        B = 6
        for make in (lambda: SchurTwoFlavour(k, bd, solver_tol=1e-12, action_tol=1e-12),
                     lambda: FastSchurTwoFlavour(k, bd, solver_tol=1e-12, action_tol=1e-12)):
            term = make()
            est = FrozenSchurEstimator(term)
            with self.assertRaises(RuntimeError):
                est.work(U0)
            gen = torch.Generator().manual_seed(43)
            state = gen.get_state()
            U0b = U0.repeat(B, 1, 1, 1, 1, 1)
            S0 = est.start(U0b, gen)
            eta = _eta_of(term, U0b, state)
            eta_P = eta.reshape(B, G2.volume, -1)[:, P].reshape(B, -1)
            self.assertLess((S0 - (eta_P.abs() ** 2).sum(1)).abs().max().item(), 1e-10)
            # phi = R(U_0) eta on P, zero elsewhere
            phi = term.phi.reshape(B, G2.volume, -1)
            off = torch.ones(G2.volume, dtype=torch.bool)
            off[P] = False
            self.assertEqual(phi[:, off].abs().max().item(), 0.0)
            ref_phi = eta_P @ R0.T
            self.assertLess((phi[:, P].reshape(B, -1) - ref_phi).abs().max().item(), 1e-10)
            # S(U_0) = eta^dag eta (the floor) and W(U_1) = eta^dag (A^dag A - 1) eta
            self.assertLess(est.work(U0b).abs().max().item(), 1e-8)
            W = est.work(U1.repeat(B, 1, 1, 1, 1, 1))
            ref_W = torch.einsum("bi,ij,bj->b", eta_P.conj(), AA, eta_P).real - (eta_P.abs() ** 2).sum(1)
            self.assertLess((W - ref_W).abs().max().item(), 1e-8 * S0.max().item())
        # E exp(-W) = 1 / det(A^dag A) = |det R_1|^2 / |det R_0|^2 = (D ratio) / (D_Lambda ratio)
        a = torch.linalg.eigvalsh(AA)
        ld_R = 2 * (torch.linalg.slogdet(R1)[1] - torch.linalg.slogdet(R0)[1])
        self.assertLess(abs(-torch.log(a).sum().item() - ld_R.item()), 1e-10)
        lam = bd.block_sites()
        ld_D = (log_det_two_flavour(U1, k, G2, method="assembled") - log_det_two_flavour(U0, k, G2, method="assembled"))
        ld_L = restricted_log_det(U1, k, G2, lam) - restricted_log_det(U0, k, G2, lam)
        self.assertLess(abs(ld_D.item() - (ld_L.item() + ld_R.item())), 1e-9)

    #  [: :]  4000 noise fields, one seed
    def test_monte_carlo_average(self):
        """<exp(-W)> over 4000 eta against |det R_1|^2 / |det R_0|^2, <W> against sum(a - 1) and Var W
        against sum (a - 1)^2 (doc/pseudofermion_flow.md 1.3), fast Schur term; the step is chosen so
        that min a > 1/2 (finite variance of exp(-W))."""
        bd, U0, k = self.bd, self.U0, self.KAPPA
        R0 = dense_schur_complement(U0, k, bd)[0]
        eps = 0.8
        while True:
            U1 = self._moved(eps)
            R1 = dense_schur_complement(U1, k, bd)[0]
            A = torch.linalg.solve(R1, R0)
            a = torch.linalg.eigvalsh(A.conj().T @ A)
            if a.min().item() > 0.6:
                break
            eps *= 0.5
        mean_exact = math.exp(-torch.log(a).sum().item())
        EW, VW = (a - 1).sum().item(), ((a - 1) ** 2).sum().item()
        B = 4000
        term = FastSchurTwoFlavour(k, bd, solver_tol=1e-11, action_tol=1e-11)
        est = FrozenSchurEstimator(term)
        est.start(U0.repeat(B, 1, 1, 1, 1, 1), torch.Generator().manual_seed(44))
        W = est.work(U1.repeat(B, 1, 1, 1, 1, 1)).numpy()
        w = np.exp(-W)
        m, se = w.mean(), w.std(ddof=1) / math.sqrt(B)
        self.assertLess(abs(m - mean_exact), 5 * se, f"<exp(-W)> {m:.5f}({se:.5f}) against {mean_exact:.5f}")
        self.assertLess(abs(W.mean() - EW), 5 * W.std(ddof=1) / math.sqrt(B))
        self.assertLess(abs(W.var(ddof=1) / VW - 1.0), 0.2, f"Var W {W.var(ddof=1):.4f} against {VW:.4f}")
        self.assertGreater(VW, 1e-3)  # the check is not empty


# ---------------------------------------------------------------------------------------------
# block pseudofermion on Lambda only
# ---------------------------------------------------------------------------------------------
class LambdaOnlyHeatBathTest(unittest.TestCase):
    """`FastLambdaTwoFlavour` (eta on Lambda only) against `FastBlockTwoFlavour` (eta everywhere) with
    the same draw, 2D 8x8 SU(3), a 4x4 block, margin 1: phi vanishes on the rest and equals the parent's
    on Lambda, S(U_0) = |eta_Lambda|^2, the forces on the active links and the action differences under
    a move of the active links agree, and the Lambda-only CG needs no more iterations; the fused class
    (kernel "loop") gives the same numbers."""
    KAPPA = 0.2
    B = 2

    def setUp(self):
        self.bd = DefectBlockDecomposition(G2, 4, origin=(6, 5), margin=1)
        self.U0 = torch.cat([haar(G2, 1, 51), smooth(G2, 1, 52)])
        self.U1 = rotate_active(self.U0, self.bd, 0.3, 53)

    def make(self, cls, **kw):
        return cls(self.KAPPA, self.bd, solver_tol=1e-12, action_tol=1e-12, reuse_guess=False, force_guess="zero",
                   **kw)

    def test_against_the_full_block_term(self):
        full, lam = self.make(FastBlockTwoFlavour), self.make(FastLambdaTwoFlavour)
        full.refresh(self.U0, torch.Generator().manual_seed(54))
        lam.refresh(self.U0, torch.Generator().manual_seed(54))
        mask = lam._lambda_mask(lam._phi_h)
        self.assertEqual(int(mask.sum().item()), int(self.bd.black.sum().item()) // 2)
        self.assertEqual((lam._phi_h * (1 - mask)).abs().max().item(), 0.0)
        self.assertLess((lam._phi_h - full._phi_h * mask).abs().max().item(), 1e-13)
        S0 = lam.action(self.U0)
        self.assertLess((S0 - lam._refresh_action).abs().max().item(), 1e-9 * S0.max().item())
        self.assertLess(lam._refresh_action.max().item(), full._refresh_action.min().item())
        active = self.bd.link_mask(self.bd.active_links, self.U0)
        F_full, F_lam = full.force(self.U0), lam.force(self.U0)
        self.assertGreater(F_lam.abs().max().item(), 1e-3)
        self.assertEqual((F_lam * (1 - active)).abs().max().item(), 0.0)
        self.assertLess((F_full - F_lam).abs().max().item(), 1e-9 * F_full.abs().max().item())
        dS_full = full.action(self.U1) - full.action(self.U0)
        dS_lam = lam.action(self.U1) - lam.action(self.U0)
        self.assertGreater(dS_lam.abs().max().item(), 1e-3)
        self.assertLess((dS_full - dS_lam).abs().max().item(), 1e-8)
        self.assertLessEqual(lam.stats["cg_iterations"], full.stats["cg_iterations"])
        #  \o/   same forces, fewer iterations

    def test_fused_loop_kernel(self):
        fast, fused = self.make(FastLambdaTwoFlavour), self.make(FusedLambdaTwoFlavour, kernel="loop")
        for term in (fast, fused):
            term.refresh(self.U0, torch.Generator().manual_seed(55))
        self.assertLess((fast._phi_h - fused._phi_h).abs().max().item(), 1e-13)
        F, G = fast.force(self.U1), fused.force(self.U1)
        self.assertLess((F - G).abs().max().item(), 1e-9 * F.abs().max().item())


if __name__ == "__main__":
    unittest.main()
