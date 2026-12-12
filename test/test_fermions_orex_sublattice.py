"""Tests of neoqcd.fermions.block_lattice: the block-only updates of O-REX on a sub-lattice of the
block's size (`FermionOREX(block_lattice="sub")`, main_orex_fermions.py --orex-block-lattice sub;
doc/fermions.md section 5j) against the full-lattice path (whole-lattice operators with masks).

CPU, complex128, SU(3), fixed seeds. Blocks (2D 8 x 8 unless said otherwise):
    even     (4, 4) at (2, 2), margin 2: no halo, even corner, inside the lattice;
    odd      (4, 4) at (3, 2), margin 2: corner of odd parity (shift 1 in time, periodic sub operator);
    wrap     (4, 4) at (6, 1), margin 2: wraps around the time boundary (the antiperiodic t = 0
             links inside the block, on the local t = 0) and odd in space;
    odd_ext  (5, 4) at (5, 0), margin 2: odd extent 5 (one padding layer), wraps in time, odd corner;
    halo     (4, 2) at (7, 3), margin 1: halo 1 (region 6 x 4), wraps in time;
    4d       8 x 6^3, (4, 4, 4, 4) at (6, 5, 5, 5), margin 2: wraps in time, odd spatial corners;
    4d_span  8 x 6^3, (4, 4, 4, 6) at (3, 1, 1, 0), margin 2: spans direction 3 (padding of the
             spatial extents 4 -> 6 in directions 1, 2).

1. Geometry: region, shift, time sign, the parity of every region site, active links and padding.
2. Operator: D_Lambda_hat, its dagger, the hops between the halves and the force bilinear of the
   sub-lattice operator against the masked full-lattice operator (`HalfLatticeWilson(U * inblock)`)
   on random Haar links and random fields on Lambda: equal to rounding (1e-12 relative). Mutants
   (subclasses of `BlockSubLattice`): the parity of the shift ignored (odd corner) and the time
   sign put on the wrong links (sign everywhere / nowhere) must fail the same comparison by > 1e-3.
3. Block pseudofermion: `SubLatticeFastLambda` against `defect_block.FastLambdaTwoFlavour` (refresh
   from the same generator: phi, eta^dag eta, generator state; action; force on the active links;
   action difference under a move of the active links), also mixed precision and the fused loop
   kernel (and the cpu kernel when it builds): to the solver tolerance.
4. Trajectory: `SubLatticeBlockHMC` against `ddhmc.DDHMC(translation=None)` with the same
   Hamiltonian (Lambda pseudofermion + masked gauge action with defect weights at per-configuration
   couplings), the same generator: the same accept decisions, dH to 1e-8, the active links to 1e-9,
   the inactive links bitwise, the generator in the same state; reversibility of the sub MD.
5. O-REX protocols (options 1 and 2, K = 3) with block_lattice "sub" against "full": the same works
   (1e-8), block and Schur decisions, end links (1e-8), streams; on 2D (wrap, odd corner) and 4D.
6. The driver: --orex-block-lattice sub (also with --schur-guess) reproduces the full run's attempts
   (works to 1e-8, the same decisions) on 2D 8 x 8.
7. The opt-in options of the attempt: the Schur guess from the refresh (S(U) = eta^dag eta, S(U') equal
   to the cold start's, fewer CG iterations; double and mixed precision); FermionOREX validation; the
   host MD kernels (gauge force, update) on the sub-lattice, the Schur guess and the Schur refresh's
   D_Lambda solve on the sub-lattice in protocols against the full path; a block force tolerance of 1e-6
   is used and moves W by < 1e-3; the block action guess moves W by < 1e-6 with the same decisions and
   fewer block CG iterations. Half fields full <-> sub round trip.
8. CUDA (skipped without a GPU): a 4D 8^4 protocol with the fused cuda hop and mixed precision, sub
   against full, and sub with every option exact to the tolerances (MD kernels, Schur guess, the
   Schur refresh's D_Lambda solve on the sub-lattice, block action guess) against full.
The existing tests of test_fermions_orex (protocol structure, Jarzynski, the option-2 Schur step)
run on the sub path too (their 4 x 4 lattice is the whole sub-lattice: the code path, not the cut).
"""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "main"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from neoqcd.fermions.action import bc_plaquette_weights  # noqa: E402
from neoqcd.fermions.algebra import expi, random_algebra  # noqa: E402
from neoqcd.fermions.block_lattice import (BlockSubLattice, SubLatticeBlockHMC, SubLatticeFastLambda,  # noqa: E402
                                           SubLatticeFusedLambda)
from neoqcd.fermions.ddhmc import DDHMC  # noqa: E402
from neoqcd.fermions.defect_block import (DefectBlockDecomposition, FastLambdaTwoFlavour,  # noqa: E402
                                          FusedLambdaTwoFlavour, defect_block_origin)
from neoqcd.fermions.fast import HalfLatticeWilson, to_full, to_half  # noqa: E402
from neoqcd.fermions.fast_ddhmc import FastSchurTwoFlavour  # noqa: E402
from neoqcd.fermions.fused import backend_status  # noqa: E402
from neoqcd.fermions.fused_hmc import md_backend_status  # noqa: E402
from neoqcd.fermions.hmc import WilsonGaugeAction  # noqa: E402
from neoqcd.fermions.lattice import Geometry, parity  # noqa: E402
from neoqcd.fermions.orex import BlockOnlyHamiltonian, FermionOREX  # noqa: E402

G2 = Geometry(2, 8, 8, 3)
G4 = Geometry(4, 8, 6, 3)
CASES = {
    "even": (G2, (4, 4), (2, 2), 2),
    "odd": (G2, (4, 4), (3, 2), 2),
    "wrap": (G2, (4, 4), (6, 1), 2),
    "odd_ext": (G2, (5, 4), (5, 0), 2),
    "halo": (G2, (4, 2), (7, 3), 1),
    "4d": (G4, (4, 4, 4, 4), (6, 5, 5, 5), 2),
    "4d_span": (G4, (4, 4, 4, 6), (3, 1, 1, 0), 2),
}
KAPPA = 0.15


def blocks_of(name, device=None):
    g, b, o, m = CASES[name]
    return DefectBlockDecomposition(g, b, origin=o, margin=m, device=device)


def links(g, batch, seed, scale=3.0, device=None):
    """scale 3: nearly Haar; smaller: smooth."""
    U = expi(scale * random_algebra(g.link_shape(batch), torch.Generator().manual_seed(seed)))
    return U.to(device) if device is not None else U


def rel(a, b):
    return ((a - b).abs().max() / b.abs().max().clamp(min=1e-300)).item()


def lambda_field(blocks, batch, seed):
    """A random Wilson field on the sites of Lambda (zero on the rest)."""
    g = blocks.geometry
    psi = torch.randn(g.wilson_shape(batch), generator=torch.Generator().manual_seed(seed), dtype=torch.cdouble)
    return psi * blocks.field_mask(blocks.black, psi)


def operator_deviation(sub, blocks, U, time_sign, seed=5):
    """Largest relative deviation between the sub-lattice and the masked full-lattice operator:
    apply, apply_dagger, hop even -> odd, hop odd -> even (dagger too) and the force bilinear."""
    g = blocks.geometry
    full = HalfLatticeWilson(U * blocks.link_mask(blocks.inblock_links, U), KAPPA, g, time_sign)
    U_s = sub.gather_links(U)
    op = HalfLatticeWilson(U_s * sub.masks.link_mask(sub.masks.inblock_links, U_s), KAPPA, sub.geometry,
                           sub.fermion_time_sign(time_sign))
    a, b = lambda_field(blocks, U.shape[0], seed), lambda_field(blocks, U.shape[0], seed + 1)
    a_e, a_o, b_e, b_o = to_half(a, g, 0), to_half(a, g, 1), to_half(b, g, 0), to_half(b, g, 1)
    s = {p: (sub.lambda_half(a, p), sub.lambda_half(b, p)) for p in (0, 1)}

    def back(x_half, p):  # a full-lattice half field -> the sub half of parity p
        return sub.lambda_half(to_full(x_half, g, p), p)

    out = {}
    out["apply"] = rel(op.apply(s[0][0]), back(full.apply(a_e), 0))
    out["apply_dagger"] = rel(op.apply_dagger(s[0][0]), back(full.apply_dagger(a_e), 0))
    out["hop_oe"] = rel(op.hop(s[0][0], 1), back(full.hop(a_e, 1), 1))
    out["hop_eo_dagger"] = rel(op.hop(s[1][0], 0, dagger=True), back(full.hop(a_o, 0, dagger=True), 0))
    Gf = full.hopping_derivative(a_e, a_o, b_e, b_o)
    Gs = op.hopping_derivative(s[0][0], s[1][0], s[0][1], s[1][1])
    fm = sub.masks.link_mask(sub.masks.inblock_links, Gs)
    out["force"] = rel(Gs * fm, sub.gather_links(Gf) * fm)
    # D_Lambda leaves Lambda invariant on the full lattice (sanity of the reference)
    lam_e = to_half(blocks.field_mask(blocks.black, a).expand(a.shape).contiguous(), g, 0)
    out["full_outside"] = (full.apply(a_e) * (1 - lam_e)).abs().max().item()
    return out


# ---- 1. geometry ----------------------------------------------------------------------------------------
class GeometryTest(unittest.TestCase):

    def test_cases(self):
        expect = {  # sub lattice, shift, time_wraps, halo
            "even": ((4, 4), (0, 0), False, 0),
            "odd": ((4, 4), (1, 0), False, 0),
            "wrap": ((4, 4), (2, 1), True, 0),
            "odd_ext": ((6, 4), (3, 0), True, 0),
            "halo": ((6, 4), (4, 0), True, 1),
            "4d": ((4, 4, 4, 4), (2, 1, 1, 1), True, 0),
            "4d_span": ((4, 6, 6, 6), (1, 1, 1, 0), False, 0),
        }
        for name, (lat, shift, wraps, halo) in expect.items():
            blocks = blocks_of(name)
            sub = BlockSubLattice(blocks)
            g = blocks.geometry
            with self.subTest(name=name):
                self.assertEqual(tuple(sub.geometry.lattice), lat)
                self.assertEqual(sub.shift, shift)
                self.assertEqual(sub.time_wraps, wraps)
                self.assertEqual(sub.halo, halo)
                self.assertEqual(sub.n_active, blocks.n_active)
                # every region site has the parity of its full site; Lambda maps onto Lambda bijectively
                valid = sub.sites >= 0
                fp = parity(g).reshape(-1)[sub.sites[valid]]
                self.assertTrue(torch.equal(fp, parity(sub.geometry)[valid]))
                lam = sub.sites[sub.masks.black]
                self.assertEqual(int(lam.numel()), int(blocks.black.sum()))
                self.assertEqual(int(torch.unique(lam).numel()), int(lam.numel()))
                self.assertTrue(bool(blocks.black.reshape(-1)[lam].all()))
                # fermion links: exactly the links with both ends in Lambda
                both = blocks.inblock_links & blocks.black.unsqueeze(0)
                self.assertEqual(int(sub.masks.inblock_links.sum()), int(both.sum()))
                # the t = 0 time links of the block sit on the local t = 0 when the block wraps
                if wraps:
                    t0 = sub.sites[0].reshape(-1)
                    t0 = t0[t0 >= 0]
                    self.assertTrue(bool((t0 // (g.volume // g.T) == 0).all()))

    def test_half_fields_round_trip(self):
        """Full half field on Lambda -> sub half -> full half is the identity; = lambda_half of the full field."""
        for name in ("odd", "wrap", "odd_ext", "halo", "4d", "4d_span"):
            blocks = blocks_of(name)
            sub = BlockSubLattice(blocks)
            g = blocks.geometry
            psi = lambda_field(blocks, 2, 3)
            for p in (0, 1):
                h = to_half(psi, g, p)
                s = sub.half_to_sub(h, p)
                with self.subTest(name=name, parity=p):
                    self.assertTrue(torch.equal(s, sub.lambda_half(psi, p)))
                    self.assertTrue(torch.equal(sub.sub_to_half(s, p), h))

    def test_halo_too_small_and_odd_extents(self):
        with self.assertRaises(ValueError):
            BlockSubLattice(blocks_of("halo"), halo=0)  # margin 1 needs the staples outside Lambda
        odd = DefectBlockDecomposition(Geometry(2, 6, 5, 3), (4, 4), margin=2)
        with self.assertRaises(ValueError):
            BlockSubLattice(odd)


# ---- 2. operator ------------------------------------------------------------------------------------------
class ParityMutant(BlockSubLattice):
    """The shift without the parity of the corner (s = 0); the parity check switched off."""

    def _shift(self, mu):
        return 0 if not self.spans[mu] and not (mu == 0 and self.time_wraps) else super()._shift(mu)

    def _check_parity(self, valid, coords):
        return None


class SignEverywhereMutant(BlockSubLattice):
    """The run's time sign on the local t = 0 links even when the block does not wrap."""

    def fermion_time_sign(self, time_sign):
        return float(time_sign)


class SignNowhereMutant(BlockSubLattice):
    """No time sign on the sub-lattice (periodic) even when the block wraps."""

    def fermion_time_sign(self, time_sign):
        return 1.0


class OperatorTest(unittest.TestCase):

    def test_operator_equals_masked_full(self):
        lines = []
        for name in CASES:
            blocks = blocks_of(name)
            sub = BlockSubLattice(blocks)
            U = links(blocks.geometry, 2, 11)
            for ts in (-1.0, 1.0):
                dev = operator_deviation(sub, blocks, U, ts)
                lines.append(f"{name} time_sign {ts:+.0f}: " + ", ".join(f"{k} {v:.1e}" for k, v in dev.items()))
                with self.subTest(name=name, time_sign=ts):
                    for k, v in dev.items():
                        self.assertLess(v, 1e-12, k)
        print("\n" + "\n".join(lines))

    def test_mutants_are_caught(self):
        """The deliberate mutants of the parity and of the boundary sign fail the comparison above."""
        lines = []
        cases = [(ParityMutant, "odd"), (ParityMutant, "4d"), (SignEverywhereMutant, "odd"),
                 (SignEverywhereMutant, "4d_span"), (SignNowhereMutant, "wrap"), (SignNowhereMutant, "4d")]
        for cls, name in cases:
            blocks = blocks_of(name)
            sub = cls(blocks)
            dev = operator_deviation(sub, blocks, links(blocks.geometry, 2, 13), -1.0)
            worst = max(v for k, v in dev.items() if k != "full_outside")
            lines.append(f"MUTATION {cls.__name__} on {name}: largest deviation {worst:.3g} ({dev})")
            with self.subTest(mutant=cls.__name__, name=name):
                self.assertGreater(worst, 1e-3)
        # the correct class on the same cases passes (control)
        for _, name in cases:
            blocks = blocks_of(name)
            dev = operator_deviation(BlockSubLattice(blocks), blocks, links(blocks.geometry, 2, 13), -1.0)
            self.assertLess(max(dev.values()), 1e-12)
        print("\n" + "\n".join(lines))


# ---- 3. block pseudofermion -----------------------------------------------------------------------------
def term_pair(name, cls_full=FastLambdaTwoFlavour, cls_sub=SubLatticeFastLambda, device=None, **kw):
    blocks = blocks_of(name, device=device)
    sub = BlockSubLattice(blocks)
    common = dict(time_sign=-1.0, solver_tol=1e-12, action_tol=1e-12, max_iter=4000, reuse_guess=False,
                  force_guess="zero")
    common.update(kw)
    return blocks, sub, cls_full(KAPPA, blocks, **common), cls_sub(KAPPA, sub, **common)


def move_active(blocks, U, seed, eps=0.3):
    X = random_algebra(U.shape, torch.Generator().manual_seed(seed)).to(U.device)
    act = blocks.link_mask(blocks.active_links, U) > 0
    return torch.where(act, expi(eps * X) @ U, U)


class BlockTermTest(unittest.TestCase):

    def _compare(self, name, cls_full=FastLambdaTwoFlavour, cls_sub=SubLatticeFastLambda, tol=1e-9, **kw):
        blocks, sub, full, term = term_pair(name, cls_full, cls_sub, **kw)
        U = links(blocks.geometry, 3, 21, scale=0.4)
        U_s = sub.gather_links(U)
        ga, gb = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
        full.refresh(U, ga)
        term.refresh(U_s, gb)
        out = {"generator": float(not torch.equal(ga.get_state(), gb.get_state())),
               "phi": rel(term._phi_h, sub.lambda_half(full.phi, 0)),
               "eta2": rel(term._refresh_action, full._refresh_action),
               "action": rel(term.action(U_s), full.action(U))}
        Ff, Fs = full.force(U), term.force(U_s)
        act = sub.masks.link_mask(sub.masks.active_links, Fs)
        out["force"] = rel(Fs, sub.gather_links(Ff) * act)
        out["force_off_active"] = (Fs * (1 - act)).abs().max().item()
        U2 = move_active(blocks, U, 31)
        out["action_difference"] = rel(term.action_difference(U_s, sub.gather_links(U2)), full.action_difference(U, U2))
        out["cg_iterations"] = float(term.stats["cg_iterations"] - full.stats["cg_iterations"])
        print(f"\n{name} {cls_sub.__name__} {kw}: " + ", ".join(f"{k} {v:.2g}" for k, v in out.items()))
        for k in ("generator", "phi", "eta2"):
            self.assertLess(out[k], 1e-13, k)
        for k in ("action", "force", "action_difference"):
            self.assertLess(out[k], tol, k)
        self.assertEqual(out["force_off_active"], 0.0)

    def test_fast_double(self):
        for name in ("wrap", "odd_ext", "halo", "4d"):
            self._compare(name)

    def test_fast_mixed(self):
        self._compare("wrap", precision="mixed", tol=1e-8)
        self._compare("4d_span", precision="mixed", tol=1e-8)

    def test_fused_loop_kernel(self):
        self._compare("wrap", FusedLambdaTwoFlavour, SubLatticeFusedLambda, kernel="loop")
        self._compare("4d", FusedLambdaTwoFlavour, SubLatticeFusedLambda, kernel="loop", precision="mixed", tol=1e-8)

    def test_fused_cpu_kernel(self):
        ok, why = backend_status("cpu", torch.device("cpu"))
        if not ok:
            self.skipTest(f"cpu kernel unavailable: {why}")
        self._compare("4d", FusedLambdaTwoFlavour, SubLatticeFusedLambda, kernel="cpu", strict=True)
        self._compare("odd_ext", FusedLambdaTwoFlavour, SubLatticeFusedLambda, kernel="cpu", strict=True,
                      precision="mixed", tol=1e-8)


# ---- 4. trajectory --------------------------------------------------------------------------------------
def defect_on_active(blocks, n=2):
    """A defect of the first n active time links (layout of utils.Defect)."""
    g = blocks.geometry
    d = torch.zeros((g.D,) + g.lattice, dtype=torch.double)
    idx = blocks.active_links[0].reshape(-1).nonzero().squeeze(-1)[:n]
    d[0].view(-1)[idx] = 1.0
    return torch.stack((1.0 - d, d), dim=0)


def trajectory_pair(name, beta=5.0, tau=0.5, n_steps=3, substeps=2, cls_full=FastLambdaTwoFlavour,
                    cls_sub=SubLatticeFastLambda, device=None, **kw):
    blocks, sub, full, term = term_pair(name, cls_full, cls_sub, device=device, **kw)
    g = blocks.geometry
    dm = defect_on_active(blocks).to(device or "cpu")
    return blocks, sub, full, term, dm, g, (beta, tau, n_steps, substeps)


def run_both(blocks, sub, full, term, dm, c, U, seed, beta, tau, n_steps, substeps):
    g, D = blocks.geometry, blocks.geometry.D
    gauge = WilsonGaugeAction(beta, g, bc_plaquette_weights(dm, c, D))
    hmc = DDHMC(g, BlockOnlyHamiltonian(blocks, full, gauge, substeps), tau, n_steps, translation=None)
    gauge_s = WilsonGaugeAction(beta, sub.geometry, bc_plaquette_weights(sub.sub_defect_mask(dm), c, D))
    hmc_s = SubLatticeBlockHMC(sub, BlockOnlyHamiltonian(sub.masks, term, gauge_s, substeps), tau, n_steps)
    # [:·:]   one seed, two lattices, the same draws
    ga = torch.Generator(device=U.device).manual_seed(seed)
    gb = torch.Generator(device=U.device).manual_seed(seed)
    Uf, af, dHf, _ = hmc.trajectory(U, ga)
    Us, as_, dHs, _ = hmc_s.trajectory(U, gb)
    return (Uf, af, dHf, ga), (Us, as_, dHs, gb), hmc_s


class TrajectoryTest(unittest.TestCase):

    def _check(self, name, B=6, **kw):
        blocks, sub, full, term, dm, g, (beta, tau, n_steps, substeps) = trajectory_pair(name, **kw)
        U = links(g, B, 41, scale=0.35)
        c = torch.linspace(0.2, 1.0, B, dtype=torch.float64)
        (Uf, af, dHf, ga), (Us, as_, dHs, gb), hmc_s = run_both(blocks, sub, full, term, dm, c, U, 7, beta, tau,
                                                                 n_steps, substeps)
        act = blocks.link_mask(blocks.active_links, U) > 0
        zero = torch.zeros_like(U)
        moved = (Uf - U).abs().amax(dim=tuple(range(1, Uf.dim())))
        d_act = torch.where(act, Us - Uf, zero).abs().max().item()
        line = (f"\n{name} ({blocks.n_active} active links): dH full {np.round(dHf.numpy(), 4).tolist()}, "
                f"|dH sub - full| max {(dHs - dHf).abs().max().item():.2e}, accepted {af.tolist()} / {as_.tolist()}, "
                f"active links {d_act:.2e}, moved {np.round(moved.numpy(), 3).tolist()}")
        print(line)
        self.assertTrue(torch.equal(ga.get_state(), gb.get_state()), line)
        self.assertLess((dHs - dHf).abs().max().item(), 1e-8, line)
        self.assertTrue(torch.equal(af, as_), line)
        self.assertLess(d_act, 1e-9, line)
        self.assertTrue(torch.equal(torch.where(act, zero, Us), torch.where(act, zero, U)), "inactive links moved (sub)")
        self.assertTrue(torch.equal(torch.where(act, zero, Uf), torch.where(act, zero, U)), "inactive links moved (full)")
        self.assertTrue(torch.equal(Us[~af], U[~af]), "rejected configurations not bitwise unchanged")
        return dHf, af

    def test_2d_cases(self):
        for name in ("wrap", "odd", "odd_ext", "halo"):
            self._check(name, beta=5.0, tau=1.0, n_steps=2)

    def test_rejected_configurations_restored(self):
        """The bitwise restore of `_check` is vacuous when every trajectory is accepted (review
        2026-12-12, 06a9): seeds until both paths reject a configuration, then the check."""
        blocks, sub, full, term, dm, g, (beta, tau, n_steps, substeps) = trajectory_pair("wrap", beta=5.0, tau=1.0,
                                                                                         n_steps=2)
        U = links(g, 6, 41, scale=0.35)
        c = torch.linspace(0.2, 1.0, 6, dtype=torch.float64)
        for seed in range(7, 37):
            (Uf, af, dHf, _), (Us, as_, dHs, _), _ = run_both(blocks, sub, full, term, dm, c, U, seed, beta, tau,
                                                               n_steps, substeps)
            self.assertTrue(torch.equal(af, as_))
            if bool((~af).any()) and bool(af.any()):
                break
        self.assertTrue(bool((~af).any()) and bool(af.any()), "no seed with both an accepted and a rejected trajectory")
        self.assertTrue(torch.equal(Us[~af], U[~af]))
        self.assertTrue(torch.equal(Uf[~af], U[~af]))
        self.assertFalse(torch.equal(Us[af], U[af]))

    def test_4d(self):
        self._check("4d", B=4, beta=5.6, tau=1.0, n_steps=2)
        self._check("4d_span", B=2, beta=5.6, tau=0.5, n_steps=2, precision="mixed")

    def test_reversibility(self):
        blocks, sub, full, term, dm, g, (beta, tau, n_steps, substeps) = trajectory_pair("4d")
        U = links(g, 2, 51, scale=0.35)
        c = torch.tensor([0.3, 0.9], dtype=torch.float64)
        gauge_s = WilsonGaugeAction(beta, sub.geometry, bc_plaquette_weights(sub.sub_defect_mask(dm), c, g.D))
        hmc_s = SubLatticeBlockHMC(sub, BlockOnlyHamiltonian(sub.masks, term, gauge_s, substeps), 1.0, 3)
        U_s = sub.gather_links(U)
        gen = torch.Generator().manual_seed(5)
        hmc_s.hamiltonian.refresh(U_s, gen)
        P = sub.gather_active(random_algebra(U.shape, gen))
        U1, P1, _ = hmc_s.hmc.integrate(U_s, P)
        U2, P2, _ = hmc_s.hmc.integrate(U1, -P1)
        dU, dP = (U2 - U_s).abs().max().item(), (P2 + P).abs().max().item()
        print(f"\nreversibility on the sub-lattice (4d, tol 1e-12): |U2 - U0| {dU:.2e}, |P2 + P0| {dP:.2e}")
        self.assertLess(dU, 1e-10)
        self.assertLess(dP, 1e-9)


# ---- 5. O-REX protocols ------------------------------------------------------------------------------------
def time_link_defect(g, t, xs):
    """Time links at t and spatial coordinates xs (tuples), layout of utils.Defect."""
    d = torch.zeros((g.D,) + g.lattice, dtype=torch.double)
    for x in xs:
        d[(0, t) + tuple(x)] = 1.0
    return torch.stack((1.0 - d, d), dim=0)


PROTO = {
    "2d": (G2, time_link_defect(G2, 0, [(0,), (1,)]), (6, 6), 2, 5.0, 0.18),
    "2d_halo": (G2, time_link_defect(G2, 0, [(0,), (1,)]), (4, 4), 1, 5.0, 0.18),
    "4d": (G4, time_link_defect(G4, 0, [(0, 0, 0), (1, 0, 0)]), (4, 4, 4, 4), 2, 5.6, 0.12),
}


def make_orex_pair(name, option, device=None, sub_kw=None, **kw):
    """(full, sub) O-REX on PROTO[name] with the same streams; `sub_kw` goes to the second only."""
    g, dm, b, margin, beta, kappa = PROTO[name]
    dm = dm.to(device or "cpu")
    out = []
    for lattice in ("full", "sub"):
        blocks = DefectBlockDecomposition(g, b, origin=defect_block_origin(dm.cpu(), b), margin=margin, device=device)
        args = dict(protocol_steps=3, option=option, block_tau=0.5, block_md_steps=2, block_gauge_substeps=2,
                    block_tol=1e-12, schur_tol=1e-12, block_lattice=lattice, protocol_seed=7, schur_seed=8,
                    n_chains=1, tau=1.0, n_steps=2, n_gauge_substeps=2, swap_parity="alternating")
        if device is not None:
            args["U"] = links(g, 3, 1, scale=0.3, device=device)
        args.update(kw)
        if lattice == "sub":
            args.update(sub_kw or {})
        out.append(FermionOREX(g, beta, kappa, dm, (0.0, 0.5, 1.0), blocks, **args))
    return out


def check_protocol(test, name, option, B=4, tol=1e-8, device=None, sub_kw=None, **kw):
    """One batch of K = 3 protocols (both directions, both options' records) with "full" and "sub"
    (plus `sub_kw`); returns the two records."""
    o_full, o_sub = make_orex_pair(name, option, device=device, sub_kw=sub_kw, **kw)
    g = o_full.geometry
    act = o_full.blocks.active_links
    test.assertTrue(bool(act[o_full.qcd.defect_mask[1].bool().to(act.device)].all()), "defect links not active")
    U0 = links(g, B, 61, scale=0.3, device=device)
    cs = torch.tensor([0.0, 0.5, 1.0, 0.5] * (B // 4), dtype=torch.float64)
    ct = torch.tensor([0.5, 1.0, 0.5, 0.0] * (B // 4), dtype=torch.float64)
    Uf, rf = o_full.protocol(U0, cs, ct, 3)
    Us, rs = o_sub.protocol(U0, cs, ct, 3)
    dW = (rs["work"] - rf["work"]).abs().max().item()
    dU = (Us - Uf).abs().max().item()
    it = [(o.block_term.stats["cg_iterations"], o.schur.stats["cg_iterations"]) for o in (o_full, o_sub)]
    line = (f"\n{name} option {option} ({o_sub.sub.describe()['lattice']} of {list(g.lattice)}{', ' + str(sub_kw) if sub_kw else ''}): "
            f"W full {np.round(rf['work'].cpu().numpy(), 4).tolist()}, |W sub - full| {dW:.2e}, |U_end| {dU:.2e}, block acc "
            f"{rf['block_accepted'].tolist()} / {rs['block_accepted'].tolist()}, Schur acc "
            f"{rf['schur_accepted'].tolist()} / {rs['schur_accepted'].tolist()}; CG iterations (block, Schur) full {it[0]}, "
            f"sub {it[1]}")
    print(line)
    test.assertLess(dW, tol, line)
    test.assertLess(dU, tol, line)
    test.assertTrue(torch.equal(rf["block_accepted"], rs["block_accepted"]), line)
    test.assertTrue(torch.equal(rf["schur_accepted"], rs["schur_accepted"]), line)
    for gen in ("protocol_generator", "schur_generator"):
        test.assertTrue(torch.equal(getattr(o_full, gen).get_state(), getattr(o_sub, gen).get_state()), gen)
    test.assertTrue(torch.equal(Us[:, ~act], U0[:, ~act]))
    return rf, rs, (o_full, o_sub)


class ProtocolTest(unittest.TestCase):

    def test_2d(self):
        for option in (1, 2):
            check_protocol(self, "2d", option)
        check_protocol(self, "2d_halo", 2)

    def test_4d(self):
        check_protocol(self, "4d", 1)
        check_protocol(self, "4d", 2)


# ---- 6. the driver ------------------------------------------------------------------------------------------
def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "main" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DriverTest(unittest.TestCase):
    # --reference: the solver defaults of before 12 December (the new defaults: test_fermions_driver_defaults)
    ARGS = ["--reference",
            "--D", "2", "--T", "8", "--L", "8", "--N", "3", "--beta", "5.0", "--kappa", "0.18", "--tau", "0.5",
            "--n-steps", "2", "--n-gauge-substeps", "2", "--device", "cpu", "--quiet", "--ladder", "0,0.5,1",
            "--defect-shape", "line", "--defect-size", "2", "--n-chains", "2", "--therm", "1", "--steps", "4",
            "--seed", "11", "--block-size", "6", "--margin", "2", "--block-tau", "0.5", "--block-md-steps", "2",
            "--block-gauge-substeps", "2", "--orex-steps", "3", "--save-every", "0", "--block-tol", "1e-12",
            "--schur-tol", "1e-12"]

    def test_sub_reproduces_full(self):
        main = _load("main_orex_fermions")
        runs = {"full": ["--orex-block-lattice", "full"], "sub": ["--orex-block-lattice", "sub"],
                "sub_guess": ["--orex-block-lattice", "sub", "--schur-guess", "--schur-lambda-sub"]}
        with tempfile.TemporaryDirectory() as tmp:
            res = {}
            for name, extra in runs.items():
                out = Path(tmp) / name
                main.main(self.ARGS + ["--option", "2", "--out", str(out)] + extra)
                res[name] = (np.load(out / "attempts.npz"), json.loads((out / "run_meta.json").read_text()))
            a = res["full"][0]
            self.assertEqual(res["sub"][1]["run"]["block"]["block_lattice"], "sub")
            self.assertEqual(res["sub"][1]["run"]["block"]["sub_lattice"]["lattice"], [6, 6])
            for name in ("sub", "sub_guess"):
                b = res[name][0]
                self.assertLess(np.abs(a["work"] - b["work"]).max(), 1e-8, name)
                for k in ("accepted", "block_accepted", "schur_accepted"):
                    self.assertTrue(np.array_equal(a[k], b[k]), (name, k))
                print(f"\ndriver {name}: {a['work'].size} protocol replicas, |W - W_full| "
                      f"{np.abs(a['work'] - b['work']).max():.2e}, accepted {int(a['accepted'].sum())} (identical)")


# ---- 7. opt-in speed options of the attempt -------------------------------------------------------------------
class SchurOptionsTest(unittest.TestCase):
    """`FastSchurTwoFlavour(refresh_guess=True)`: the refresh's y - z solves D(U) x = D_dOmega phi_R (the
    action at U needs almost no iteration), and at links moved inside the block the action equals the
    cold start's to the tolerance with fewer CG iterations; in double and in mixed precision."""

    def _run(self, blocks, U, U2, **kw):
        t = FastSchurTwoFlavour(KAPPA, blocks, solver_tol=1e-11, action_tol=1e-11, **kw)
        t.refresh(U, torch.Generator().manual_seed(4))
        S0 = t._refresh_action.clone()
        i0 = t.stats["cg_iterations"]
        S_same = t.action(U)
        i1 = t.stats["cg_iterations"]
        S_moved = t.action(U2)
        i2 = t.stats["cg_iterations"]
        return S0, S_same, S_moved, i1 - i0, i2 - i1

    def test_guess(self):
        for name in ("wrap", "4d"):
            blocks = blocks_of(name)
            U = links(blocks.geometry, 3, 71, scale=0.35)
            U2 = move_active(blocks, U, 72)
            cold = self._run(blocks, U, U2)
            warm = self._run(blocks, U, U2, refresh_guess=True)
            mixed = self._run(blocks, U, U2, precision="mixed")
            mixed_warm = self._run(blocks, U, U2, precision="mixed", refresh_guess=True)
            line = (f"\n{name}: S(U') - eta^2 cold {np.round((cold[2] - cold[0]).numpy(), 6).tolist()}; |dS| guess "
                    f"{rel(warm[2], cold[2]):.1e}, mixed {rel(mixed[2], cold[2]):.1e}, mixed + guess "
                    f"{rel(mixed_warm[2], cold[2]):.1e} (relative); CG iterations of the action at U / at U': cold "
                    f"{cold[3]} / {cold[4]}, guess {warm[3]} / {warm[4]}, mixed {mixed[3]} / {mixed[4]}, mixed + guess "
                    f"{mixed_warm[3]} / {mixed_warm[4]}")
            print(line)
            for r in (cold, warm, mixed, mixed_warm):
                self.assertTrue(torch.equal(r[0], cold[0]), line)  # the same draw
                self.assertLess(rel(r[1], r[0]), 1e-8, line)  # S(U, phi) = eta^dag eta
                self.assertLess(rel(r[2], cold[2]), 1e-8, line)
            for w, c in ((warm, cold), (mixed_warm, mixed)):
                self.assertLessEqual(w[4], c[4], line)
                self.assertLess(w[3], c[3], line)


class BlockOptionsTest(unittest.TestCase):
    """The block options of `FermionOREX` against the full path: validation; MD kernels on the host build
    (gauge force and link update) and the Schur guess exact to rounding / tolerance; a looser block force
    tolerance changes W by little and is used."""

    def test_validation(self):
        g, dm, b, margin, beta, kappa = PROTO["2d"]
        blocks = DefectBlockDecomposition(g, b, origin=defect_block_origin(dm, b), margin=margin)
        base = dict(protocol_steps=3, n_chains=1)
        with self.assertRaises(ValueError):
            FermionOREX(g, beta, kappa, dm, (0.0, 1.0), blocks, orex_md_kernels="update", **base)
        with self.assertRaises(ValueError):
            FermionOREX(g, beta, kappa, dm, (0.0, 1.0), blocks, block_lattice="sub", orex_md_kernels="cg", **base)
        with self.assertRaises(ValueError):
            FermionOREX(g, beta, kappa, dm, (0.0, 1.0), blocks, schur_lambda_sub=True, **base)

    def test_schur_guess(self):
        for name, option in (("2d", 1), ("2d", 2), ("4d", 2)):
            rf, rs, (of, os_) = check_protocol(self, name, option, sub_kw={"schur_guess": True})
            self.assertLessEqual(os_.schur.stats["cg_iterations"], of.schur.stats["cg_iterations"])

    def test_schur_lambda_sub(self):
        for name, option in (("2d", 1), ("2d_halo", 2), ("4d", 1), ("4d", 2)):
            rf, rs, (of, os_) = check_protocol(self, name, option, sub_kw={"schur_lambda_sub": True, "schur_guess": True})
            self.assertEqual(os_.schur.stats["solves"], of.schur.stats["solves"])

    def test_md_kernels_host(self):
        ok, why = md_backend_status("cpu", torch.device("cpu"))
        if not ok:
            self.skipTest(f"cpu MD kernels unavailable: {why}")
        for option in (1, 2):
            check_protocol(self, "4d", option, sub_kw={"orex_md_kernels": "gauge_force,update"})

    def test_block_force_tol(self):
        rf, rs, (of, os_) = check_protocol(self, "4d", 1, tol=1e-3, sub_kw={"block_force_tol": 1e-6})
        self.assertEqual(os_.block_term.force_tolerance, 1e-6)
        self.assertLess(os_.block_term.stats["cg_iterations"], of.block_term.stats["cg_iterations"])

    def test_block_action_guess(self):
        for name, option in (("2d", 1), ("4d", 2)):
            rf, rs, (of, os_) = check_protocol(self, name, option, tol=1e-6, sub_kw={"block_action_guess": True})
            self.assertFalse(of.block_term.reuse_guess)
            self.assertTrue(os_.block_term.reuse_guess)
            self.assertEqual(os_.block_term.stats["solves"], of.block_term.stats["solves"])
            self.assertLess(os_.block_term.stats["cg_iterations"], of.block_term.stats["cg_iterations"])


# ---- 8. CUDA ----------------------------------------------------------------------------------------------------
@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class CudaTest(unittest.TestCase):
    """8^4, block 6^4 at margin 2, fused cuda hop, mixed precision: the sub path, and the sub path with every
    option that is exact to the tolerances (MD kernels, the Schur guess, the Schur refresh's D_Lambda
    solve on the sub-lattice and the block action guess), against the full path."""

    def setUp(self):
        g = Geometry(4, 8, 8, 3)
        PROTO["8^4"] = (g, time_link_defect(g, 0, [(0, 0, 0), (1, 0, 0)]), (6, 6, 6, 6), 2, 5.6, 0.153)

    def tearDown(self):
        PROTO.pop("8^4", None)

    def test_8x4_fused_mixed(self):
        for option in (1, 2):
            check_protocol(self, "8^4", option, B=8, tol=1e-6, device=torch.device("cuda"), orex_kernel="cuda",
                           orex_precision="mixed", block_tol=1e-10, schur_tol=1e-10)

    def test_8x4_all_exact_options(self):
        opts = {"orex_md_kernels": "all", "schur_guess": True, "schur_lambda_sub": True, "block_action_guess": True}
        for option in (1, 2):
            check_protocol(self, "8^4", option, B=8, tol=1e-6, device=torch.device("cuda"), orex_kernel="cuda",
                           orex_precision="mixed", block_tol=1e-10, schur_tol=1e-10, sub_kw=opts)


if __name__ == "__main__":
    unittest.main()
