"""NEO-REX tests added by the review of 12 Dec 2026 (reports/review_2026-12-12: 06a7, 03 unconfirmed#1 and the
coverage gap "NEO-REX with the production option set"). Fixtures of test_fermions_neorex (2D 4 x 4 SU(3), the
block (4, 2) at margin 1 with 12 active links, `make_neo`), of test_fermions_neorex_residual (the 2D residual
test layer with its fixed-point inverse, the 4D residual patch layer) and of test_fermions_orex_compact (the 2D
8 x 8 core block (6, 6) at margin 3, where compact_md and gauge_box are known to hold). CPU, complex128.

1. Sign of ln J (06a7): the lnJ that a protocol records is the sum of the log J returned by the maps it applied
   (a spy on the flow: forward going up, inverse going down, K = 3), and it enters W with the minus sign; at
   K = 1 on a mixed batch it equals the log J of flow.forward / flow.inverse called directly on the same input.
   |ln J| > 1e-4, so a sign flip anywhere between the map and W fails. (The sign of the map's own log J is
   pinned against finite differences in test_fermions_neorex_residual, ResidualJacobianTest.)
2. The inverse changes only moved_links (03 unconfirmed#1: the difference form of the Schur term raises on any
   moved link outside Omega, even a bitwise change): forward and inverse of the 2D residual test layer and of
   the 4D smearing and residual patch layers leave every other link bitwise unchanged. Then NEO-REX with
   schur_difference True against False on the same seeds: the same links (bitwise), block decisions and
   streams, W and its Schur part equal to the Schur tolerance, and three full steps with the same swap
   decisions; fewer Schur solves.
3. The production option set of job/debug_orex_fermions.sh (LOREX with --schur-difference, NEO-REX: the
   sub-lattice, compact MD, gauge box, the defect plaquettes of the jumps and of the layers, block action
   guess, schur_lambda_sub, schur_guess) against the plain path (full lattice, every option off), same seeds:
   the same block and swap decisions, every part of W to 1e-8, end links to 1e-10, the same streams. Not
   covered here: orex_md_kernels / orex_kernel / flow_cg_kernel (compiled kernels: the CUDA driver tests),
   mixed precision and the loose production tolerances (block_force_tol 1e-6, schur_tol 1e-6).
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "main", ROOT / "test"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import test_fermions_neorex as N  # noqa: E402  (helpers; module attributes, their tests are not collected here)
import test_fermions_neorex_residual as R  # noqa: E402
import test_fermions_orex as T  # noqa: E402
import test_fermions_orex_sublattice as SL  # noqa: E402
from neoqcd.fermions.algebra import expi, random_algebra  # noqa: E402
from neoqcd.fermions.defect_block import DefectBlockDecomposition, defect_block_origin  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402
from neoqcd.fermions.neorex import DefectPatchFlow, FermionNEOREX  # noqa: E402

PARTS = ("work", "gauge", "flow_gauge", "lnJ", "flow_pf", "schur")
GENERATORS = ("protocol_generator", "schur_generator", "flow_generator")


def flow_2d():
    """The 2D residual test layer on the active links (fixed-point inverse at 1e-12), strong enough for |ln J| >> 0."""
    return R.ResidualTestFlow(N.ACTIVE, **R.STRONG)


def worst(a, b):
    """max |a - b| and the scale max(1, |b|) for a relative bound."""
    a, b = torch.as_tensor(a, dtype=torch.float64), torch.as_tensor(b, dtype=torch.float64)
    return (a - b).abs().max().item(), max(1.0, b.abs().max().item())


class SpyFlow:
    """The map of `base`, recording the log J of every call: (direction, (B,) float64)."""

    def __init__(self, base):
        self.base, self.moved_links = base, base.moved_links
        self.calls = []

    def forward(self, U, c, dc):
        V, lnJ = self.base.forward(U, c, dc)
        self.calls.append(("forward", lnJ.detach().to(torch.float64).reshape(-1).clone()))
        return V, lnJ

    def inverse(self, U, c, dc):
        V, lnJ = self.base.inverse(U, c, dc)
        self.calls.append(("inverse", lnJ.detach().to(torch.float64).reshape(-1).clone()))
        return V, lnJ


# ---- 1. the sign of ln J -----------------------------------------------------------------------------------------
class LogJacobianSignTest(unittest.TestCase):
    """Review 2026-12-12 06a7: the recorded lnJ is the log J of the maps applied, with the sign they return."""

    LO = torch.tensor([0.0, 0.2, 0.5, 0.1], dtype=torch.float64)
    HI = torch.tensor([0.5, 0.6, 1.0, 0.9], dtype=torch.float64)

    def _protocol(self, up):
        spy = SpyFlow(flow_2d())
        neo = N.make_neo(spy, K=3)
        cs, ct = (self.LO, self.HI) if up else (self.HI, self.LO)
        _, r = neo.protocol(T.smooth(4, 91), cs, ct, 3)
        self.assertEqual([k for k, _ in spy.calls], ["forward" if up else "inverse"] * 3)
        total = torch.zeros(4, dtype=torch.float64)
        for _, lnJ in spy.calls:
            total = total + lnJ
        d, s = worst(r["lnJ"], total)
        self.assertLess(d, 1e-12 * s, "recorded lnJ is not the sum of the maps' log J")
        #    ,_,
        #   (O,O)    a flipped sign anywhere between the map and W moves lnJ by 2 |ln J|
        #   (   )
        #   -"-"-
        self.assertGreater(total.abs().min().item(), 1e-4)
        rest = r["gauge"] + r["flow_gauge"] + r["flow_pf"] + r["schur"]
        d, s = worst(r["work"] - rest, -total)
        self.assertLess(d, 1e-10 * s, "ln J does not enter W as -ln J")
        return total

    def test_protocols_up_and_down(self):
        up, down = self._protocol(True), self._protocol(False)
        print(f"\nK = 3 lnJ up {up.tolist()}, down {down.tolist()}")

    def test_k1_mixed_batch_against_the_map(self):
        flow = flow_2d()
        neo = N.make_neo(flow, K=1, flow_at_k1=True)
        U0 = T.smooth(4, 92)
        c0 = torch.tensor([0.3, 0.3, 0.8, 0.6], dtype=torch.float64)
        c1 = torch.tensor([0.55, 0.45, 0.6, 0.2], dtype=torch.float64)  # two up, two down
        _, r = neo.protocol(U0, c0, c1, 1)
        up = c1 > c0
        with torch.no_grad():
            _, lf = flow.forward(U0[up], c0[up], (c1 - c0)[up])
            _, li = flow.inverse(U0[~up], c1[~up], (c0 - c1)[~up])
        for name, got, ref in (("up", r["lnJ"][up], lf), ("down", r["lnJ"][~up], li)):
            d, s = worst(got, ref)
            self.assertLess(d, 1e-12 * s, name)
            self.assertGreater(torch.as_tensor(ref).abs().min().item(), 1e-4, name)


# ---- 2. the inverse moves only moved_links; the difference form of the Schur term ---------------------------------
class InverseMovedLinksTest(unittest.TestCase):
    """Review 2026-12-12, 03 unconfirmed#1: forward and the (fixed-point) inverse change no link outside
    moved_links, bitwise; the inverse undoes the forward map and log J_down = -log J_up."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        N.write_cnf_field(root / "smearing.pt", N.CONFIG4)
        R.write_residual_cnf_field(root / "residual.pt", R.CONFIG_RES)
        cls.flows4 = {"smearing": (DefectPatchFlow(N.FLAGS4, "cpu", checkpoint=root / "smearing.pt"), N.G4),
                      "residual": (DefectPatchFlow(R.FLAGS_RES, "cpu", checkpoint=root / "residual.pt"), R.G6)}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _check(self, name, flow, U, c, dc):
        moved = torch.as_tensor(flow.moved_links).to(torch.bool).cpu()
        with torch.no_grad():
            Up, lf = flow.forward(U, c, dc)
            V, li = flow.inverse(Up, c, dc)
        for kind, A, B in (("forward", Up, U), ("inverse", V, Up)):
            changed = (A != B).reshape(A.shape[:-2] + (-1,)).any(-1)  # (B, D) + lattice
            self.assertFalse(bool((changed & ~moved).any()), f"{name} {kind}: a link outside moved_links changed")
            self.assertGreater(int(changed.any(0).sum()), 0, f"{name} {kind}: nothing moved")
        self.assertTrue(torch.equal(V[:, ~moved], U[:, ~moved]), name)
        self.assertLess((V - U).abs().max().item(), 1e-10, name)
        self.assertLess((li + lf).abs().max().item(), 1e-9, name)

    def test_2d_residual_layer(self):
        self._check("2D residual", flow_2d(), T.smooth(4, 93), torch.tensor([0.1, 0.3, 0.5, 0.9], dtype=torch.float64),
                    torch.tensor([0.2, 0.1, 0.3, 0.1], dtype=torch.float64))

    def test_4d_patch_layers(self):
        for name, (flow, g) in self.flows4.items():
            U = expi(0.4 * random_algebra(g.link_shape(2), torch.Generator().manual_seed(94)))
            self._check(f"4D {name}", flow, U, torch.tensor([0.2, 0.6], dtype=torch.float64),
                        torch.tensor([0.2, 0.1], dtype=torch.float64))


def compare_runs(test, a, b, Ua, Ub, ra, rb, tol_links, label):
    """Two NEO-REX instances after the same protocol: decisions, parts of W, end links, streams."""
    test.assertTrue(torch.equal(torch.as_tensor(ra["block_accepted"]), torch.as_tensor(rb["block_accepted"])), label)
    for key in PARTS + ("schur_S0",):
        d, s = worst(rb[key], ra[key])
        test.assertLess(d, 1e-8 * s, f"{label}: {key}")
    if tol_links == 0:
        test.assertTrue(torch.equal(Ua, Ub), f"{label}: end links")
    else:
        test.assertLess((Ua - Ub).abs().max().item(), tol_links, f"{label}: end links")
    for gen in GENERATORS:
        test.assertTrue(torch.equal(getattr(a, gen).get_state(), getattr(b, gen).get_state()), f"{label}: {gen}")


def compare_steps(test, a, b, n, tol_links, label):
    """n steps of both on the same generator: the same swap and block decisions, labels and links."""
    ga, gb = torch.Generator().manual_seed(9), torch.Generator().manual_seed(9)
    swaps = 0
    for _ in range(n):
        sa, sb = a.step(ga), b.step(gb)
        test.assertEqual(sa["link_accepted"], sb["link_accepted"], label)
        test.assertEqual(len(sa["orex"]), len(sb["orex"]), label)
        test.assertGreater(len(sa["orex"]), 0, label)
        for ra, rb in zip(sa["orex"], sb["orex"]):
            np.testing.assert_array_equal(ra["accepted"], rb["accepted"], err_msg=label)
            np.testing.assert_array_equal(ra["block_accepted"], rb["block_accepted"], err_msg=label)
            np.testing.assert_allclose(rb["work"], ra["work"], rtol=1e-8, atol=1e-8, err_msg=label)
            swaps += int(np.asarray(ra["accepted"]).sum())
    test.assertTrue(torch.equal(a.labels, b.labels), label)
    if tol_links == 0:
        test.assertTrue(torch.equal(a.U, b.U), label)
    else:
        test.assertLess((a.U - b.U).abs().max().item(), tol_links, label)
    return swaps


class SchurDifferenceTest(unittest.TestCase):
    """Review 2026-12-12, 03 unconfirmed#1: one NEO-REX protocol (and three steps) with schur_difference True
    against False, the residual test layer, K = 3: the Schur term changes neither the links nor the streams,
    W agrees to the Schur tolerance (1e-12 here) and every decision is the same."""

    def test_difference_against_default(self):
        cs = torch.tensor([0.0, 0.5, 1.0, 0.5], dtype=torch.float64)
        ct = torch.tensor([0.5, 1.0, 0.5, 0.0], dtype=torch.float64)
        runs = {}
        for diff in (False, True):
            neo = N.make_neo(flow_2d(), K=3, n_chains=2, U=T.smooth(3 * 2, 95, scale=0.6), schur_difference=diff)
            U1, r = neo.protocol(T.smooth(4, 96), cs, ct, 3)
            runs[diff] = (neo, U1, r)
        (a, Ua, ra), (b, Ub, rb) = runs[False], runs[True]
        compare_runs(self, a, b, Ua, Ub, ra, rb, 0, "protocol")
        self.assertGreater(int(torch.as_tensor(ra["block_accepted"]).sum()), 0)
        self.assertGreater(torch.as_tensor(ra["lnJ"]).abs().min().item(), 1e-4)
        swaps = compare_steps(self, a, b, 3, 0, "steps")
        self.assertLess(b.schur.stats["solves"], a.schur.stats["solves"])
        print(f"\nschur_difference: |dW| {worst(rb['work'], ra['work'])[0]:.1e}; Schur solves {a.schur.stats['solves']} -> "
              f"{b.schur.stats['solves']}; {swaps} swaps accepted in 3 steps, the same in both")


# ---- 3. the production option set against the plain path --------------------------------------------------------
G8 = Geometry(2, 8, 8, 3)
DM8 = SL.time_link_defect(G8, 0, [(0,), (1,)])
BLOCK8, MARGIN8, BETA8, KAPPA8 = (6, 6), 3, 5.0, 0.18  # test_fermions_orex_compact PROTO "2d_core"
PRODUCTION = dict(block_lattice="sub", compact_md=True, gauge_box=True, wgauge_defect=True, block_action_guess=True,
                  schur_difference=True, schur_lambda_sub=True, schur_guess=True, flow_gauge_plaquettes=True)


def make_neo8(**kw):
    blocks = DefectBlockDecomposition(G8, BLOCK8, origin=defect_block_origin(DM8, BLOCK8), margin=MARGIN8)
    flow = N.StoutTestFlow(blocks.active_links, geometry=G8)
    return FermionNEOREX(G8, BETA8, KAPPA8, DM8, T.LADDER, blocks, flow=flow, flow_tol=1e-12,
                         flow_generator=torch.Generator().manual_seed(9), protocol_steps=3, option=1, block_tau=0.5,
                         block_md_steps=2, block_gauge_substeps=2, block_tol=1e-12, schur_tol=1e-12,
                         protocol_generator=torch.Generator().manual_seed(7),
                         schur_generator=torch.Generator().manual_seed(8), n_chains=1, tau=1.0, n_steps=2,
                         n_gauge_substeps=2, swap_parity="alternating", U=SL.links(G8, 3, 1, scale=0.3),
                         swap_generator=torch.Generator().manual_seed(5), **kw)


class ProductionOptionsTest(unittest.TestCase):
    """Review 2026-12-12 (06 coverage, triage D): NEO-REX with the production option set against the plain path."""

    def test_production_against_plain(self):
        plain, prod = make_neo8(), make_neo8(**PRODUCTION)
        self.assertIsNone(plain.sub)
        self.assertTrue(prod.sub is not None and prod.compact_md and prod.gauge_box is not None)
        self.assertTrue(prod.defect_plaquettes is not None and prod.flow_plaquettes is not None)
        U0 = SL.links(G8, 4, 61, scale=0.3)
        cs = torch.tensor([0.0, 0.5, 1.0, 0.5], dtype=torch.float64)
        ct = torch.tensor([0.5, 1.0, 0.5, 0.0], dtype=torch.float64)
        Ua, ra = plain.protocol(U0, cs, ct, 3)
        Ub, rb = prod.protocol(U0, cs, ct, 3)
        compare_runs(self, plain, prod, Ua, Ub, ra, rb, 1e-10, "protocol")
        act = prod.blocks.active_links
        self.assertTrue(torch.equal(Ub[:, ~act], U0[:, ~act]), "inactive links moved")
        self.assertGreater(torch.as_tensor(ra["lnJ"]).abs().min().item(), 1e-6)
        self.assertGreater(torch.as_tensor(ra["flow_gauge"]).abs().max().item(), 1e-6)
        swaps = compare_steps(self, plain, prod, 2, 1e-10, "steps")
        diffs = {k: worst(rb[k], ra[k])[0] for k in PARTS}
        print("\nproduction options against the plain path: " + ", ".join(f"|d {k}| {v:.1e}" for k, v in diffs.items())
              + f"; {swaps} swaps accepted in 2 steps, the same in both")


if __name__ == "__main__":
    unittest.main()
