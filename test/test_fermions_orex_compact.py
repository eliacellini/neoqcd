"""Tests of two opt-in items of the O-REX attempt (doc/fermions.md section 5j, "Compact MD and the
defect plaquettes"): the block MD on the active links only and its gauge box (`block_lattice.CompactBlockMD`,
`GaugeBox`, `SubLatticeBlockHMC(compact=True, box=...)`), the block-only draws, and the W_gauge jumps
from the plaquettes of the defect (`rex.DefectPlaquettes`, `FermionOREX(wgauge_defect=True)`).

CPU, complex128, SU(3), fixed seeds. Blocks: those of test_fermions_orex_sublattice (2D 8 x 8, 4D 8 x 6^3;
there the box is most or all of the sub-lattice) and two whose active links are a core of the sub-lattice:
    2d_core  (6, 6) at (5, 7) on 8 x 8, margin 3: sub-lattice 6 x 6, box 4 x 4, wraps in both directions;
    4d_core  6^4 at (5, 6, 7, 1) on 8^4, margin 3: sub-lattice 6^4, box 4^4 (the 8^4 pilot's geometry).
1. Gauge box: it holds every active link; the box force on the active links equals the sub-lattice force
   (torch, and the host kernel when it builds) to rounding. Mutant: a box grown by 0 is refused at
   construction, and with that check switched off its force on the active links is wrong (caught).
2. Compact MD against the sub path (`HMC` / `FusedHMC` on the sub-lattice with masked forces) from the
   same links and momenta: the active links and momenta after the MD to rounding, the force counts
   equal; with and without the box, torch updates and the host update kernel. Trajectories: the same
   accept decisions, dH to 1e-11, the new links to rounding, inactive links bitwise, the generator in
   the same state. Reversibility of the compact MD. Mutant: one active link left out of the compact set
   (a subclass of `BlockSubLattice`): the links after the MD differ from the sub path by O(1) (caught).
3. Block draws: eta on the even Lambda sites only and the momenta on the active links only, from the
   generator as arrays of those shapes; the trajectory keeps the inactive links.
4. `DefectPlaquettes` against `bc_action_difference` (the whole-lattice sum) on nearly Haar SU(3) links:
   2D and 4D, defects that wrap the boundaries (time links at t = 0, a `utils.Defect` cube at t = 0,
   x = 0, spatial wraps, random links of every direction), betas 5.6, 1 and a (B,) tensor, jumps of
   floats, (B,) tensors and 0 -> 1: equal to 1e-12 (relative). The index set is exactly the set of
   plaquettes whose weight changes with c. Mutant: one c-dependent plaquette left out (caught).
5. O-REX protocols with the new options against the sub path with the present ones (works, block and
   Schur decisions, end links, streams), and the driver end to end.
6. CUDA (skipped without a GPU): 8^4, the 6^4 block at margin 3, the fused cuda hop in mixed precision and
   every MD kernel: the new options against the present all-on sub path.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "main", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from neoqcd.fermions import block_lattice  # noqa: E402
from neoqcd.fermions.action import bc_plaquette_weights  # noqa: E402
from neoqcd.fermions.algebra import random_algebra  # noqa: E402
from neoqcd.fermions.block_lattice import BlockSubLattice, GaugeBox, SubLatticeBlockHMC, SubLatticeFastLambda  # noqa: E402
from neoqcd.fermions.defect_block import DefectBlockDecomposition, defect_block_origin  # noqa: E402
from neoqcd.fermions.fused_hmc import FusedWilsonGaugeAction, md_backend_status  # noqa: E402
from neoqcd.fermions.hmc import WilsonGaugeAction  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402
from neoqcd.fermions.orex import BlockOnlyHamiltonian, FermionOREX  # noqa: E402
from neoqcd.fermions.rex import DefectPlaquettes, bc_action_difference  # noqa: E402
from neoqcd.utils import Defect  # noqa: E402
from test.test_fermions_orex_sublattice import (CASES, KAPPA, _load, defect_on_active, links, rel,  # noqa: E402
                                                time_link_defect)

G2, G4, G8 = Geometry(2, 8, 8, 3), Geometry(4, 8, 6, 3), Geometry(4, 8, 8, 3)
CORE = {"2d_core": (G2, (6, 6), (5, 7), 3), "4d_core": (G8, (6, 6, 6, 6), (5, 6, 7, 1), 3)}
ALL = dict(CASES, **CORE)


def blocks_of(name, device=None):
    g, b, o, m = ALL[name]
    return DefectBlockDecomposition(g, b, origin=o, margin=m, device=device)


def host_kernels():
    ok, _ = md_backend_status("cpu", torch.device("cpu"))
    return ok


def sub_gauge(sub, dm, c, beta=5.0, target=None):
    w = bc_plaquette_weights(sub.sub_defect_mask(dm), c, sub.geometry.D)
    if target is not None:
        return FusedWilsonGaugeAction(beta, sub.geometry, w, target=target, strict=True)
    return WilsonGaugeAction(beta, sub.geometry, w)


# ---- 1. the gauge box ---------------------------------------------------------------------------------------
class GaugeBoxTest(unittest.TestCase):

    def _force_deviation(self, box, sub, blocks, target=None, seed=81):
        c = torch.linspace(0.2, 1.0, 3, dtype=torch.float64)
        gauge = sub_gauge(sub, defect_on_active(blocks), c, target=target)
        U_s = sub.gather_links(links(blocks.geometry, 3, seed))
        F_sub = sub.take_active(gauge.force(U_s))
        F_box = box.take_active(box.gauge_action(gauge).force(box.gather_links(U_s)))
        return rel(F_box, F_sub)

    def test_force_on_the_active_links(self):
        lines = []
        targets = [None] + (["cpu"] if host_kernels() else [])
        for name in ALL:
            blocks = blocks_of(name)
            sub = BlockSubLattice(blocks)
            box = GaugeBox(sub)
            for target in targets:
                dev = self._force_deviation(box, sub, blocks, target)
                lines.append(f"{name} ({target or 'torch'}): sub {list(sub.geometry.lattice)} box "
                             f"{list(box.geometry.lattice)} spans {box.spans}, {box.n_active} active links, "
                             f"|F_box - F_sub| {dev:.1e} (relative)")
                with self.subTest(name=name, target=target):
                    self.assertEqual(box.n_active, sub.n_active)
                    self.assertLess(dev, 1e-13)
            if name in CORE:  # the box is smaller than the sub-lattice where the active links are a core
                self.assertEqual(tuple(box.geometry.lattice), (4,) * box.geometry.D)
                self.assertEqual(tuple(sub.geometry.lattice), (6,) * box.geometry.D)
                self.assertFalse(any(box.spans))
        print("\n" + "\n".join(lines))

    def test_mutant_box_without_staples(self):
        lines = []
        for name in CORE:
            blocks = blocks_of(name)
            sub = BlockSubLattice(blocks)
            with self.assertRaises(ValueError):
                GaugeBox(sub, grow=0)
            with mock.patch.object(block_lattice, "_plaquettes_covered", return_value=True):
                box = GaugeBox(sub, grow=0)  # the mutant: the plaquette check switched off
            dev = self._force_deviation(box, sub, blocks)
            lines.append(f"MUTATION box grown by 0 on {name} ({list(box.geometry.lattice)}): refused at construction; "
                         f"with the check switched off |F_box - F_sub| = {dev:.3g} (relative, caught)")
            self.assertGreater(dev, 1e-3)
        print("\n" + "\n".join(lines))


# ---- 2. the compact MD --------------------------------------------------------------------------------------
class DropOneActive(BlockSubLattice):
    """Mutant: the last active link left out of the compact set."""

    def __init__(self, blocks, halo=None):
        super().__init__(blocks, halo)
        self._active_sub = self._active_sub[:-1]
        self._active_full = self._active_full[:-1]


def md_pair(name, sub_cls=BlockSubLattice, box=False, md_target=None, gauge_target=None, B=3, beta=5.0, tau=1.0,
            n_steps=2, substeps=2, draws="full", precision="double"):
    """(blocks, sub, reference sub path, compact path) on equal Hamiltonians: the reference on a correct
    sub-lattice, the compact one on `sub_cls`."""
    blocks = blocks_of(name)
    sub, sub_c = BlockSubLattice(blocks), sub_cls(blocks)
    common = dict(time_sign=-1.0, solver_tol=1e-12, action_tol=1e-12, max_iter=4000, reuse_guess=False,
                  force_guess="zero", precision=precision)
    c = torch.linspace(0.2, 1.0, B, dtype=torch.float64)
    dm = defect_on_active(blocks)
    hams = []
    for s, d in ((sub, "full"), (sub_c, draws)):
        term = SubLatticeFastLambda(KAPPA, s, draws=d, **common)
        hams.append(BlockOnlyHamiltonian(s.masks, term, sub_gauge(s, dm, c, beta, gauge_target), substeps))
    ref = SubLatticeBlockHMC(sub, hams[0], tau, n_steps, md_target=md_target)
    new = SubLatticeBlockHMC(sub_c, hams[1], tau, n_steps, md_target=md_target, compact=True,
                             box=GaugeBox(sub_c) if box else None, draws=draws)
    return blocks, sub, ref, new


def integrate_pair(name, **kw):
    """One MD from the same links, pseudofermion and momenta on both paths; the compact result is written
    into the sub-lattice field (so that a mutant's missing link shows as an unmoved link)."""
    blocks, sub, ref, new = md_pair(name, **kw)
    sub_c = new.sub
    U = links(blocks.geometry, 3, 91, scale=0.35)
    U_s = sub.gather_links(U)
    gen = torch.Generator().manual_seed(17)
    ref.hamiltonian.refresh(U_s, gen)
    new.hamiltonian.refresh(U_s, torch.Generator().manual_seed(17))
    P = random_algebra(U.shape, gen)
    U1, P1, fe1 = ref.hmc.integrate(U_s, sub.gather_active(P))
    UA, PA, fe2 = new.hmc.integrate(U_s, sub_c.take_active_full(P))
    U1c = sub_c.put_active(U_s.clone(), UA)
    P1c = sub_c.put_active(torch.zeros_like(U_s), PA)
    dU, dP = rel(sub.take_active(U1c), sub.take_active(U1)), rel(sub.take_active(P1c), sub.take_active(P1))
    moved = (sub.take_active(U1) - sub.take_active(U_s)).abs().max().item()
    return dU, dP, fe1 == fe2, moved


class CompactMDTest(unittest.TestCase):

    def test_integrate_against_sub(self):
        lines = []
        variants = [{}, {"box": True}]
        if host_kernels():
            variants += [{"md_target": "cpu", "gauge_target": "cpu"},
                         {"md_target": "cpu", "gauge_target": "cpu", "box": True}]
        for name in ("wrap", "odd_ext", "halo", "4d_span", "2d_core", "4d_core"):
            for kw in variants:
                dU, dP, same, moved = integrate_pair(name, **kw)
                lines.append(f"{name} {kw}: |U_A - U_sub| {dU:.1e}, |P_A - P_sub| {dP:.1e} (relative), links moved by "
                             f"{moved:.2f}, force counts equal {same}")
                with self.subTest(name=name, **kw):
                    self.assertTrue(same)
                    self.assertLess(dU, 1e-13)
                    self.assertLess(dP, 1e-12)
                    self.assertGreater(moved, 1e-2)
        print("\n" + "\n".join(lines))

    def test_trajectory_against_sub(self):
        lines = []
        for name, kw in (("wrap", {}), ("4d", {"box": True}), ("2d_core", {"box": True}),
                         ("4d_core", {"box": True, "precision": "mixed"}), ("4d_core", {})):
            B = 4
            blocks, sub, ref, new = md_pair(name, B=B, **kw)
            U = links(blocks.geometry, B, 41, scale=0.35)
            ga, gb = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
            Ur, ar, dHr, _ = ref.trajectory(U, ga)
            Uc, ac, dHc, _ = new.trajectory(U, gb)
            act = blocks.link_mask(blocks.active_links, U) > 0
            zero = torch.zeros_like(U)
            ddH = (dHc - dHr).abs().max().item()
            line = (f"{name} {kw}: dH {np.round(dHr.numpy(), 4).tolist()}, |dH_compact - dH_sub| {ddH:.1e}, "
                    f"|U_compact - U_sub| {rel(Uc, Ur):.1e}, accepted {ar.tolist()} / {ac.tolist()}")
            lines.append(line)
            with self.subTest(name=name, **kw):
                self.assertTrue(torch.equal(ar, ac), line)
                self.assertLess(ddH, 1e-11, line)
                self.assertLess(rel(Uc, Ur), 1e-13, line)
                self.assertTrue(torch.equal(ga.get_state(), gb.get_state()))
                self.assertTrue(torch.equal(torch.where(act, zero, Uc), torch.where(act, zero, U)), "inactive links moved")
                self.assertTrue(torch.equal(Uc[~ac], U[~ac]), "rejected configurations not bitwise unchanged")
        print("\n" + "\n".join(lines))

    def test_rejected_configurations_restored(self):
        """The bitwise restore checked above is vacuous when every trajectory is accepted (review
        2026-12-12, 06a9): seeds until the compact path rejects a configuration, then the check. On
        the 4d_core block with the gauge box (dH 0.2-0.3; "wrap" has dH ~ 0.005 and never rejects)."""
        blocks, sub, ref, new = md_pair("4d_core", box=True, B=4)
        U = links(blocks.geometry, 4, 41, scale=0.35)
        for seed in range(7, 37):
            Ur, ar, _, _ = ref.trajectory(U, torch.Generator().manual_seed(seed))
            Uc, ac, _, _ = new.trajectory(U, torch.Generator().manual_seed(seed))
            self.assertTrue(torch.equal(ar, ac))
            if bool((~ac).any()) and bool(ac.any()):
                break
        self.assertTrue(bool((~ac).any()) and bool(ac.any()), "no seed with both an accepted and a rejected trajectory")
        self.assertTrue(torch.equal(Uc[~ac], U[~ac]))
        self.assertFalse(torch.equal(Uc[ac], U[ac]))

    def test_reversibility(self):
        blocks, sub, ref, new = md_pair("4d_core", box=True, B=2)
        U_s = sub.gather_links(links(blocks.geometry, 2, 51, scale=0.35))
        gen = torch.Generator().manual_seed(5)
        new.hamiltonian.refresh(U_s, gen)
        P = sub.take_active_full(random_algebra(blocks.geometry.link_shape(2), gen))
        UA1, PA1, _ = new.hmc.integrate(U_s, P)
        UA2, PA2, _ = new.hmc.integrate(sub.put_active(U_s.clone(), UA1), -PA1)
        dU, dP = (UA2 - sub.take_active(U_s)).abs().max().item(), (PA2 + P).abs().max().item()
        print(f"\nreversibility of the compact MD (4d_core, box, tol 1e-12): |U2 - U0| {dU:.2e}, |P2 + P0| {dP:.2e}")
        self.assertLess(dU, 1e-10)
        self.assertLess(dP, 1e-9)

    def test_mutant_active_link_left_out(self):
        lines = []
        for name in ("wrap", "4d_core"):
            dU, dP, same, moved = integrate_pair(name, sub_cls=DropOneActive)
            lines.append(f"MUTATION one active link left out of the compact set on {name}: |U_A - U_sub| = {dU:.3g}, "
                         f"|P_A - P_sub| = {dP:.3g} (relative, caught)")
            self.assertGreater(dU, 1e-3)
        print("\n" + "\n".join(lines))


# ---- 3. block draws ---------------------------------------------------------------------------------------
class BlockDrawsTest(unittest.TestCase):

    def test_draws_on_the_block(self):
        for name in ("wrap", "4d_core"):
            blocks, sub, ref, new = md_pair(name, box=True, B=2, draws="block")
            g = sub.geometry
            U = links(blocks.geometry, 2, 41, scale=0.35)
            U_s = sub.gather_links(U)
            term = new.hamiltonian.block
            term.refresh(U_s, torch.Generator().manual_seed(3))
            n_lambda = sub._lambda_sub[0].numel()
            noise = torch.randn((2, n_lambda, g.spin, g.N), generator=torch.Generator().manual_seed(3), dtype=torch.cdouble)
            self.assertLess(rel(term._refresh_action, (noise.abs() ** 2).reshape(2, -1).sum(1)), 1e-14)
            P = new.momenta(U, torch.Generator().manual_seed(4))
            self.assertEqual(tuple(P.shape), (2, sub.n_active, g.N, g.N))
            self.assertTrue(torch.equal(P, random_algebra((2, sub.n_active, g.N, g.N), torch.Generator().manual_seed(4))))
            gen, full = torch.Generator().manual_seed(9), torch.Generator().manual_seed(9)
            U1, acc, dH, _ = new.trajectory(U, gen)
            act = blocks.link_mask(blocks.active_links, U) > 0
            zero = torch.zeros_like(U)
            self.assertTrue(torch.equal(torch.where(act, zero, U1), torch.where(act, zero, U)))
            ref.trajectory(U, full)
            self.assertFalse(torch.equal(gen.get_state(), full.get_state()))  # fewer numbers drawn
            print(f"\n{name} block draws: {n_lambda} Lambda sites of {g.volume // 2} even sub sites, {sub.n_active} "
                  f"momenta of {g.D * g.volume} sub links; dH {np.round(dH.numpy(), 4).tolist()}, accepted {acc.tolist()}")


# ---- 4. W_gauge from the defect plaquettes ----------------------------------------------------------------
def random_link_defect(g, n, seed):
    """n random links of any direction with coupling bc (m1 = 1, m0 = 0)."""
    d = torch.zeros((g.D,) + g.lattice, dtype=torch.double)
    idx = torch.randperm(d.numel(), generator=torch.Generator().manual_seed(seed))[:n]
    d.view(-1)[idx] = 1.0
    return torch.stack((1.0 - d, d), dim=0)


DEFECTS = {
    "2d t=0 x=7,0": (G2, time_link_defect(G2, 0, [(7,), (0,)])),
    "2d random links": (G2, random_link_defect(G2, 6, 1)),
    "4d cube t=0 x=0 (utils.Defect)": (G4, Defect(4, 8, 6, 2, time_slice=0, space_slice=0).create_defect_mask().to(torch.float64)),
    "4d t=7 spatial wrap": (G4, time_link_defect(G4, 7, [(5, 5, 5), (0, 5, 5), (5, 0, 0), (0, 0, 0)])),
    "4d random links": (G4, random_link_defect(G4, 12, 2)),
}


def qcd_of(g, dm, beta):
    return SimpleNamespace(parameter_name="bc", geometry=g, defect_mask=dm, beta=beta)


class DropOnePlaquette(DefectPlaquettes):
    """Mutant: the first c-dependent plaquette left out of the index set."""

    def __init__(self, defect_mask, D):
        super().__init__(defect_mask, D)
        self.index = self.index[:, 1:]
        self.n_plaquettes -= 1
        self._m0, self._m1 = self._m0[:, 1:], self._m1[:, 1:]


class DefectPlaquettesTest(unittest.TestCase):
    B = 4

    def _jumps(self):
        gen = torch.Generator().manual_seed(8)
        a, b = torch.rand(self.B, generator=gen, dtype=torch.float64), torch.rand(self.B, generator=gen, dtype=torch.float64)
        return [(0.3, 0.7), (a, b), (torch.zeros(self.B, dtype=torch.float64), torch.ones(self.B, dtype=torch.float64)),
                (b, a)]

    def test_against_the_whole_lattice_sum(self):
        lines = []
        betas = [5.6, 1.0, torch.tensor([5.0, 5.5, 6.0, 6.5], dtype=torch.float64)]
        for name, (g, dm) in DEFECTS.items():
            dp = DefectPlaquettes(dm, g.D)
            U = links(g, self.B, 101, scale=3.0)
            worst, worst_abs = 0.0, 0.0
            for beta in betas:
                qcd = qcd_of(g, dm, beta)
                for p_old, p_new in self._jumps():
                    full = bc_action_difference(qcd, U, p_old, p_new)
                    mine = dp.action_difference(qcd, U, p_old, p_new)
                    worst = max(worst, rel(mine, full))
                    worst_abs = max(worst_abs, (mine - full).abs().max().item())
            # the index set is the set of plaquettes whose weight changes with c
            w0, w1 = bc_plaquette_weights(dm, 0.3, g.D), bc_plaquette_weights(dm, 0.7, g.D)
            changing = {(mu, nu, int(s)) for (mu, nu), w in w0.items() for s in (w != w1[(mu, nu)]).reshape(-1).nonzero()}
            V = g.volume
            in_set = {(int(i0) // V, int(i2) // V, int(i0) % V) for i0, i2 in zip(dp.index[0], dp.index[2])}
            lines.append(f"{name}: {dp.n_plaquettes} plaquettes of {V * g.D * (g.D - 1) // 2}, largest "
                         f"|dS_restricted - dS_full| {worst_abs:.1e} ({worst:.1e} relative)")
            with self.subTest(name=name):
                self.assertLess(worst, 1e-12)
                self.assertEqual(in_set, changing)
                self.assertEqual(len(in_set), dp.n_plaquettes)
        print("\n" + "\n".join(lines))

    def test_mutant_plaquette_left_out(self):
        lines = []
        for name in ("2d t=0 x=7,0", "4d cube t=0 x=0 (utils.Defect)"):
            g, dm = DEFECTS[name]
            U = links(g, self.B, 101, scale=3.0)
            qcd = qcd_of(g, dm, 5.6)
            full = bc_action_difference(qcd, U, 0.3, 0.7)
            dev = rel(DropOnePlaquette(dm, g.D).action_difference(qcd, U, 0.3, 0.7), full)
            lines.append(f"MUTATION one c-dependent plaquette left out ({name}): relative deviation {dev:.3g} (caught)")
            self.assertGreater(dev, 1e-6)
        print("\n" + "\n".join(lines))


# ---- 5. O-REX protocols and the driver ------------------------------------------------------------------------
PROTO = {
    "2d_core": (G2, time_link_defect(G2, 0, [(0,), (1,)]), (6, 6), 3, 5.0, 0.18),
    "4d": (G4, time_link_defect(G4, 0, [(0, 0, 0), (1, 0, 0)]), (4, 4, 4, 4), 2, 5.6, 0.12),
}
NEW = {"compact_md": True, "gauge_box": True, "wgauge_defect": True}


def orex_pair(name, option, new_kw, device=None, base_kw=None, **kw):
    """(present, new) O-REX on block_lattice "sub" with the same streams; `new_kw` goes to the second."""
    g, dm, b, margin, beta, kappa = PROTO[name]
    dm = dm.to(device or "cpu")
    out = []
    for extra in (dict(base_kw or {}), dict(base_kw or {}, **new_kw)):
        blocks = DefectBlockDecomposition(g, b, origin=defect_block_origin(dm.cpu(), b), margin=margin, device=device)
        args = dict(protocol_steps=3, option=option, block_tau=0.5, block_md_steps=2, block_gauge_substeps=2,
                    block_tol=1e-12, schur_tol=1e-12, block_lattice="sub", protocol_seed=7, schur_seed=8,
                    n_chains=1, tau=1.0, n_steps=2, n_gauge_substeps=2, swap_parity="alternating")
        if device is not None:
            args["U"] = links(g, 3, 1, scale=0.3, device=device)
        args.update(kw)
        args.update(extra)
        out.append(FermionOREX(g, beta, kappa, dm, (0.0, 0.5, 1.0), blocks, **args))
    return out


def compare_protocols(test, name, option, new_kw=NEW, B=4, tol=1e-10, device=None, **kw):
    o_ref, o_new = orex_pair(name, option, new_kw, device=device, **kw)
    g = o_ref.geometry
    act = o_ref.blocks.active_links
    U0 = links(g, B, 61, scale=0.3, device=device)
    cs = torch.tensor([0.0, 0.5, 1.0, 0.5] * (B // 4), dtype=torch.float64)
    ct = torch.tensor([0.5, 1.0, 0.5, 0.0] * (B // 4), dtype=torch.float64)
    Ur, rr = o_ref.protocol(U0, cs, ct, 3)
    Un, rn = o_new.protocol(U0, cs, ct, 3)
    dW, dG, dU = ((rn["work"] - rr["work"]).abs().max().item(), (rn["gauge"] - rr["gauge"]).abs().max().item(),
                  (Un - Ur).abs().max().item())
    line = (f"{name} option {option} {sorted(new_kw)}: W {np.round(rr['work'].cpu().numpy(), 4).tolist()}, |dW| {dW:.1e} "
            f"(W_gauge {dG:.1e}), |dU_end| {dU:.1e}, block acc {rr['block_accepted'].tolist()} / "
            f"{rn['block_accepted'].tolist()}, Schur acc {rr['schur_accepted'].tolist()} / {rn['schur_accepted'].tolist()}")
    print("\n" + line)
    test.assertLess(dW, tol, line)
    test.assertLess(dU, tol, line)
    test.assertTrue(torch.equal(rr["block_accepted"], rn["block_accepted"]), line)
    test.assertTrue(torch.equal(rr["schur_accepted"], rn["schur_accepted"]), line)
    test.assertTrue(torch.equal(Un[:, ~act], U0[:, ~act]), "inactive links moved")
    for gen in ("protocol_generator", "schur_generator"):
        test.assertTrue(torch.equal(getattr(o_ref, gen).get_state(), getattr(o_new, gen).get_state()), gen)
    return rr, rn, (o_ref, o_new)


class ProtocolTest(unittest.TestCase):

    def test_new_options(self):
        for name in PROTO:
            for option in (1, 2):
                compare_protocols(self, name, option)
        compare_protocols(self, "2d_core", 1, new_kw={"wgauge_defect": True})
        if host_kernels():
            compare_protocols(self, "4d", 2, base_kw={"orex_md_kernels": "gauge_force,update"})

    def test_validation(self):
        g, dm, b, margin, beta, kappa = PROTO["2d_core"]
        blocks = DefectBlockDecomposition(g, b, origin=defect_block_origin(dm, b), margin=margin)
        base = dict(protocol_steps=3, n_chains=1)
        for kw in ({"compact_md": True}, {"block_draws": "block"}, {"block_lattice": "sub", "gauge_box": True},
                   {"block_lattice": "sub", "block_draws": "lambda"}):
            with self.subTest(**kw), self.assertRaises(ValueError):
                FermionOREX(g, beta, kappa, dm, (0.0, 1.0), blocks, **base, **kw)


class DriverTest(unittest.TestCase):
    # --reference: the solver defaults of before 12 December (the new defaults: test_fermions_driver_defaults)
    ARGS = ["--reference",
            "--D", "2", "--T", "8", "--L", "8", "--N", "3", "--beta", "5.0", "--kappa", "0.18", "--tau", "0.5",
            "--n-steps", "2", "--n-gauge-substeps", "2", "--device", "cpu", "--quiet", "--ladder", "0,0.5,1",
            "--defect-shape", "line", "--defect-size", "2", "--n-chains", "2", "--therm", "1", "--steps", "4",
            "--seed", "11", "--block-size", "6", "--margin", "3", "--block-tau", "0.5", "--block-md-steps", "2",
            "--block-gauge-substeps", "2", "--orex-steps", "3", "--save-every", "0", "--block-tol", "1e-12",
            "--schur-tol", "1e-12", "--option", "2", "--orex-block-lattice", "sub"]

    def test_new_options_reproduce_sub(self):
        main = _load("main_orex_fermions")
        runs = {"sub": [], "new": ["--orex-compact-md", "--orex-gauge-box", "--wgauge-defect-plaquettes"],
                "draws": ["--orex-compact-md", "--orex-block-draws", "block"]}
        # [: :]   one seed for all three runs
        with tempfile.TemporaryDirectory() as tmp:
            res = {}
            for name, extra in runs.items():
                out = Path(tmp) / name
                main.main(self.ARGS + ["--out", str(out)] + extra)
                res[name] = (np.load(out / "attempts.npz"), json.loads((out / "run_meta.json").read_text()))
            a, b, d = res["sub"][0], res["new"][0], res["draws"][0]
            block = res["new"][1]["run"]["block"]
            self.assertEqual(block["gauge_box"]["lattice"], [4, 4])
            self.assertGreater(block["wgauge_plaquettes"], 0)
            self.assertLess(np.abs(a["work"] - b["work"]).max(), 1e-10)
            for k in ("accepted", "block_accepted", "schur_accepted"):
                self.assertTrue(np.array_equal(a[k], b[k]), k)
            self.assertEqual(d["work"].shape, a["work"].shape)
            self.assertFalse(np.array_equal(d["block_dH_rms"], a["block_dH_rms"]))  # another random stream
            print(f"\ndriver: {a['work'].size} protocol replicas, |W_new - W_sub| {np.abs(a['work'] - b['work']).max():.2e}, "
                  f"accepted {int(a['accepted'].sum())} (identical), {block['wgauge_plaquettes']} defect plaquettes, box "
                  f"{block['gauge_box']['lattice']}; block draws: accepted {int(d['accepted'].sum())}, block updates "
                  f"accepted {int(d['block_accepted'].sum())} against {int(a['block_accepted'].sum())}")


# ---- 6. CUDA ----------------------------------------------------------------------------------------------------
@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class CudaTest(unittest.TestCase):
    """8^4, the 6^4 block at margin 3 (box 4^4), the fused cuda hop in mixed precision and every MD kernel:
    the compact MD, the gauge box and the restricted W_gauge against the present all-on sub path."""

    def setUp(self):
        PROTO["8^4"] = (G8, time_link_defect(G8, 0, [(0, 0, 0), (1, 0, 0)]), (6, 6, 6, 6), 3, 5.6, 0.153)

    def tearDown(self):
        PROTO.pop("8^4", None)

    def test_8x4_all_on(self):
        base = {"orex_md_kernels": "all", "schur_guess": True, "schur_lambda_sub": True, "block_action_guess": True,
                "block_force_tol": 1e-6}
        for option in (1, 2):
            compare_protocols(self, "8^4", option, B=8, tol=1e-6, device=torch.device("cuda"), orex_kernel="cuda",
                              orex_precision="mixed", block_tol=1e-10, schur_tol=1e-10, base_kw=base)


if __name__ == "__main__":
    unittest.main()
