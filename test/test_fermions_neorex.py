"""Tests of neoqcd.fermions.neorex (NEO-REX with N_f = 2 Wilson fermions, doc/fermions.md 5j "NEO-REX with
fermions") and of main/main_orex_fermions.py --flow.

2D: the 4 x 4 SU(3) setup of test_fermions_orex (beta 5, kappa 0.18, two defect links at t = 0, block (4, 2)
at margin 1 with 12 active links, ladder (0, 0.5, 1)), with a test layer on the active links:
`StoutTestFlow`, a signed stout map (`smearing.Smearing` with its exact log J and inverse) of strength
rho = a (dc + d0)(1 + c) per configuration, so that the map depends on both arguments and is not the
identity at dc = 0. 4D: the defect patch layer of main_pt_obc.py (defect-hyper-smearing, class mode) on
4 x 6^3, L_d = 2, t = s = 2.

1. Identity layer: NEO-REX reproduces O-REX step by step (links, labels, decisions, the gauge and Schur
   records bitwise, the protocol and Schur streams; flow_pf zero to the solver tolerance); K = 1 is plain
   REX (no layer, no draw, no solve).
2. Structure (deterministic): inactive links bitwise unchanged; work = gauge + flow_gauge - lnJ + flow_pf
   + schur; `layer_action_change` against WilsonGaugeAction; the layer then the inverse of the step down
   gives back the links and w_R = -w_F (jump, layer gauge change, log J) on a mixed up/down batch, and
   two mutant layers are caught (the forward map going down; the inverse at the upper point); K = 1
   protocols with the layer (flow_at_k1) up and back have opposite deterministic works and carry the
   Schur term; flow_gauge_plaquettes (the plaquettes of the moved links only) gives the same protocols,
   flow_gauge and the work to rounding.
3. Pseudofermion estimator against dense matrices: E_xi e^{-flow_pf} = |det D_Lambda(U')|^2 /
   |det D_Lambda(U)|^2 and E flow_pf = tr(A^dag A) - n (A = D_hat(U')^-dag D_hat(U)^dag); the mutant with
   chi drawn at U' (expected separation computed before the code runs) is caught.
4. Jarzynski on exact samples at c = 0.5 (`test_fermions_orex.jarzynski_samples`): <e^-W> of K = 4
   NEO-REX protocols 0.5 -> 0.7 and of K = 1 with the layer against the REX estimate <e^-W1>, paired;
   a closed protocol 0.5 -> 0.5 gives 1. Mutants (log J sign, flow_pf dropped or flipped, Schur dropped)
   are printed (MUTATION lines), not asserted: their size is not known in advance.
5. Distribution: NEO-REX K = 3 against the exact-determinant sampler (plaquette and S_D per rung).
6. 4D adapter: `DefectPatchFlow` from a CNF field (converted in memory) and from the converter's file,
   bitwise equal to the main_pt_obc layer loaded as `NEOREX.load_flow` loads it, forward and inverse;
   moved_links (226 links, the c-dependent ones among them) holds every link the map changes;
   `FermionNEOREX.flow_map` on a mixed batch against `NEOREXProtocolWrapper._run_nf_block` (links and
   work); w_R = -w_F; the plaquette set of the moved links against the whole-lattice gauge change; the
   flags --fused-kernels / --cuda-graphs set on this layer's instances only, and the kernels' CPU
   emulation equal to the torch map (forward, inverse, mixed batch) to rounding.
7. Support checks: a layer moving an inactive link, option 2, a defect whose patch would wrap, another
   defect position are refused; the 8^4 pilot geometry (t = 4, corner 3): the 6^4 block at margin 2
   holds the layer, at margin 3 it does not.
8. Driver (CUDA only): --flow from a CNF field on the 8^4 pilot geometry (outputs, the flow parts zero at
   K = 1 and in the thermalisation, the work identity); --option 2 and margin 3 refused. A paired run
   with every cost option of the layer (the map through the kernels and CUDA graphs,
   --flow-gauge-plaquettes, --flow-cg-kernel) against the plain layer: the same decisions and chains,
   every part of the work to rounding.
1-3 run again with the block updates on the sub-lattice (classes *SubTest).
"""

import importlib.util
import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "main", ROOT / "test"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import test_fermions_orex as T  # noqa: E402  (helpers; a module attribute, its tests are not collected here)
from neoqcd.fermions._gauge import Defect, FlowPars, create_mask  # noqa: E402
from neoqcd.fermions._gauge_cnf import (NEOREXProtocolWrapper, build_cnf, neorex_checkpoint_state,  # noqa: E402
                                        save_cnf_checkpoint)
from neoqcd.fermions.action import QCDAction, bc_plaquette_weights  # noqa: E402
from neoqcd.fermions.algebra import expi, random_algebra  # noqa: E402
from neoqcd.fermions.defect_block import (DefectBlockDecomposition, defect_block_origin,  # noqa: E402
                                          restricted_dirac)
from neoqcd.fermions.hmc import WilsonGaugeAction  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402
from neoqcd.fermions.neorex import DefectPatchFlow, FermionNEOREX, layer_action_change, main_module  # noqa: E402
from neoqcd.fermions.rex import DefectPlaquettes, FermionREX, bc_action_difference  # noqa: E402
from neoqcd.fermions.snf_layers import make_gauge_layers  # noqa: E402

G2, BETA, KAPPA, LADDER, DMASK = T.G2, T.BETA, T.KAPPA, T.LADDER, T.DMASK
ACTIVE = T.make_blocks().active_links  # (2, 4, 4) bool, 12 links


# ---- test layers ---------------------------------------------------------------------------------------
class StoutTestFlow:
    """A signed stout layer (`snf_layers.make_gauge_layers` "smearing_signed") on the links of `moved`
    only (Smearing's dmask), rho = a (dc + d0)(1 + c) per configuration; exact log J and inverse."""

    def __init__(self, moved, a=0.3, d0=0.25, geometry=G2):
        g = geometry
        self.D = g.D
        self.fp = FlowPars(D=g.D, T=g.T, L=g.L, N=g.N, mask=create_mask(g.D, g.T, g.L), protocol=[0.0],
                           batch_size=1, device="cpu")
        self.smearing = make_gauge_layers(self.fp, "smearing_signed", rho=0.0)[0].smearing
        self.dmask = moved.to(torch.int64).reshape((1,) + tuple(moved.shape) + (1, 1))
        self.moved_links = moved.clone()
        self.a, self.d0 = float(a), float(d0)

    def rho(self, c, dc):
        r = self.a * (dc.to(torch.float64) + self.d0) * (1.0 + c.to(torch.float64))
        return r.reshape((1, 1, -1) + (1,) * self.D).expand((1, 2 * self.D, r.numel()) + (1,) * self.D)

    def forward(self, U, c, dc):
        out, _, logJ = self.smearing(U, self.fp.mask, self.rho(c, dc), dmasking=True, dmask=self.dmask)
        return out, logJ

    def inverse(self, U, c, dc):
        out, _, logJ = self.smearing.inverse(U, self.fp.mask, self.rho(c, dc), dmasking=True, dmask=self.dmask)
        return out, logJ


class IdentityFlow:
    """The identity map with log J = 0 on `moved` (counts its calls)."""

    def __init__(self, moved):
        self.moved_links = moved.clone()
        self.calls = 0

    def forward(self, U, c, dc):
        self.calls += 1
        return U, torch.zeros(U.shape[0], dtype=torch.float64, device=U.device)

    inverse = forward


class NoInverseFlow:
    """Mutant: the forward map for a configuration going down."""

    def __init__(self, base):
        self.base, self.moved_links = base, base.moved_links

    def forward(self, U, c, dc):
        return self.base.forward(U, c, dc)

    inverse = forward


class WrongPointFlow:
    """Mutant: the inverse taken at the upper point (c + dc) instead of the partner's lower one."""

    def __init__(self, base):
        self.base, self.moved_links = base, base.moved_links

    def forward(self, U, c, dc):
        return self.base.forward(U, c, dc)

    def inverse(self, U, c, dc):
        return self.base.inverse(U, c + dc, dc)


def make_neo(flow, K=4, n_chains=1, U=None, swap_seed=5, protocol_seed=7, schur_seed=8, flow_seed=9, lattice="full",
             option=1, **kw):
    return FermionNEOREX(G2, BETA, KAPPA, DMASK, LADDER, T.make_blocks(), flow=flow, flow_tol=1e-12,
                         flow_generator=torch.Generator().manual_seed(flow_seed), protocol_steps=K, option=option,
                         block_tau=0.5, block_md_steps=2, block_gauge_substeps=2, block_tol=1e-12, schur_tol=1e-12,
                         protocol_generator=torch.Generator().manual_seed(protocol_seed),
                         schur_generator=torch.Generator().manual_seed(schur_seed), n_chains=n_chains, tau=1.0,
                         n_steps=2, n_gauge_substeps=3, swap_parity="alternating", U=U,
                         swap_generator=torch.Generator().manual_seed(swap_seed), block_lattice=lattice, **kw)


@torch.no_grad()
def round_trip(neo, U, c0, c1):
    """The layer of a step c0 -> c1, then the one of the step back from its output: (max |V - U|,
    max |w_F + w_R|, log J forward), w = jump + layer gauge change - log J."""
    Up, lnF = neo.flow_map(U, c0, c1)
    V, lnR = neo.flow_map(Up, c1, c0)
    wF = bc_action_difference(neo.qcd, U, c0, c1) + layer_action_change(neo.qcd, U, Up, c1) - lnF
    wR = bc_action_difference(neo.qcd, Up, c1, c0) + layer_action_change(neo.qcd, Up, V, c0) - lnR
    return (V - U).abs().max().item(), (wF + wR).abs().max().item(), lnF


# ---- 1. the identity layer ---------------------------------------------------------------------------------
class IdentityLayerTest(unittest.TestCase):
    LATTICE = "full"

    def test_reproduces_orex(self):
        U0 = T.smooth(3 * 4, 21, scale=0.6)
        flow = IdentityFlow(ACTIVE)
        neo = make_neo(flow, n_chains=4, U=U0.clone(), periodic_translation=True, lattice=self.LATTICE)
        orex = T.make_orex(K=4, n_chains=4, U=U0.clone(), periodic_translation=True, block_lattice=self.LATTICE)
        ga, gb = torch.Generator().manual_seed(9), torch.Generator().manual_seed(9)
        max_pf, rounds = 0.0, 0
        for _ in range(6):
            sa, sb = orex.step(ga), neo.step(gb)
            self.assertEqual(sa["link_accepted"], sb["link_accepted"])
            for ra, rb in zip(sa["orex"], sb["orex"]):
                for key in ("gauge", "schur", "schur_S0", "block_accepted", "block_dH", "accepted"):
                    np.testing.assert_array_equal(ra[key], rb[key], err_msg=key)
                self.assertTrue(np.all(rb["lnJ"] == 0) and np.all(rb["flow_gauge"] == 0))
                np.testing.assert_allclose(rb["work"] - ra["work"], rb["flow_pf"], rtol=0, atol=1e-12)
                max_pf = max(max_pf, float(np.abs(rb["flow_pf"]).max()))
                rounds += 1
        self.assertTrue(torch.equal(orex.U, neo.U))
        self.assertTrue(torch.equal(orex.labels, neo.labels))
        self.assertTrue(torch.equal(orex.protocol_generator.get_state(), neo.protocol_generator.get_state()))
        self.assertTrue(torch.equal(orex.schur_generator.get_state(), neo.schur_generator.get_state()))
        self.assertLess(max_pf, 1e-8)
        self.assertEqual(neo.flow_term.stats["solves"], 4 * rounds)  # one batched solve per layer
        print(f"\nidentity layer ({self.LATTICE}): {rounds} rounds equal to O-REX, max |flow_pf| {max_pf:.2e}")

    def test_k1_is_rex(self):
        U0 = T.smooth(3 * 4, 22, scale=0.6)
        flow = IdentityFlow(ACTIVE)
        neo = make_neo(flow, K=1, n_chains=4, U=U0.clone(), periodic_translation=True, lattice=self.LATTICE)
        rex = FermionREX(G2, BETA, KAPPA, DMASK, LADDER, n_chains=4, tau=1.0, n_steps=2, n_gauge_substeps=3,
                         swap_parity="alternating", periodic_translation=True, U=U0.clone(),
                         swap_generator=torch.Generator().manual_seed(5))
        fstate = neo.flow_generator.get_state()
        ga, gb = torch.Generator().manual_seed(9), torch.Generator().manual_seed(9)
        for _ in range(6):
            sa, sb = rex.step(ga), neo.step(gb)
            self.assertEqual(sa["link_accepted"], sb["link_accepted"])
            for r in sb["orex"]:
                self.assertEqual(r["n_updates"], 0)
                for key in ("lnJ", "flow_gauge", "flow_pf", "schur"):
                    self.assertTrue(np.all(r[key] == 0), key)
        self.assertTrue(torch.equal(rex.U, neo.U) and torch.equal(rex.labels, neo.labels))
        self.assertTrue(torch.equal(neo.flow_generator.get_state(), fstate))
        self.assertEqual((flow.calls, neo.flow_term.stats["solves"], neo.schur.stats["solves"]), (0, 0, 0))


# ---- 2. structure --------------------------------------------------------------------------------------------
class FlowStructureTest(unittest.TestCase):
    LATTICE = "full"

    def setUp(self):
        self.U0 = T.smooth(4, 61)
        self.cs = torch.tensor([0.0, 0.5, 1.0, 0.5], dtype=torch.float64)
        self.ct = torch.tensor([0.5, 1.0, 0.5, 0.0], dtype=torch.float64)

    def test_protocol_records_and_inactive_links(self):
        neo = make_neo(StoutTestFlow(ACTIVE), lattice=self.LATTICE)
        U1, r = neo.protocol(self.U0, self.cs, self.ct, 4)
        act = neo.blocks.active_links
        self.assertTrue(torch.equal(U1[:, ~act], self.U0[:, ~act]))
        self.assertFalse(torch.equal(U1[:, act], self.U0[:, act]))
        total = r["gauge"] + r["flow_gauge"] - r["lnJ"] + r["flow_pf"] + r["schur"]
        self.assertLess((r["work"] - total).abs().max().item(), 1e-12 * max(1.0, total.abs().max().item()))
        self.assertGreater(r["lnJ"].abs().min().item(), 1e-4)
        self.assertTrue(bool(torch.isfinite(r["schur_S0"]).all()))
        self.assertEqual(r["n_updates"], 3)
        self.assertEqual(neo.cost["flow_maps"], 4 * 4)
        self.assertEqual(neo.flow_term.stats["solves"], 4)
        print(f"\nK = 4 ({self.LATTICE}): lnJ {r['lnJ'].tolist()}, flow_gauge {r['flow_gauge'].tolist()}, "
              f"flow_pf {r['flow_pf'].tolist()}")

    def test_layer_action_change(self):
        neo = make_neo(StoutTestFlow(ACTIVE), lattice=self.LATTICE)
        c = torch.tensor([0.1, 0.4, 0.7, 1.0], dtype=torch.float64)
        with torch.no_grad():
            U1, _ = neo.flow_map(self.U0, c, c + 0.2)
        dS = layer_action_change(neo.qcd, self.U0, U1, c)
        gauge = WilsonGaugeAction(BETA, G2, bc_plaquette_weights(DMASK, c, G2.D))
        ref = gauge.action(U1) - gauge.action(self.U0)
        self.assertLess((dS - ref).abs().max().item(), 1e-11 * gauge.action(self.U0).abs().max().item())
        self.assertGreater(dS.abs().min().item(), 1e-4)

    def test_gauge_plaquettes(self):
        # the opt-in plaquette set: the same protocols (links, every other record bitwise), flow_gauge and
        # the work to rounding (the decisions: MainDriverTest.test_fast_layer_pair)
        ref = make_neo(StoutTestFlow(ACTIVE), lattice=self.LATTICE)
        opt = make_neo(StoutTestFlow(ACTIVE), lattice=self.LATTICE, flow_gauge_plaquettes=True)
        n_all = G2.volume * G2.D * (G2.D - 1) // 2
        self.assertIsNone(ref.flow_plaquettes)
        self.assertLess(opt.flow_plaquettes.n_plaquettes, n_all)
        c = torch.tensor([0.1, 0.4, 0.7, 1.0], dtype=torch.float64)
        with torch.no_grad():
            U1, _ = ref.flow_map(self.U0, c, c + 0.2)
        dS = layer_action_change(ref.qcd, self.U0, U1, c)
        self.assertLess((opt.flow_plaquettes.change(opt.qcd, self.U0, U1, c) - dS).abs().max().item(),
                        1e-12 * max(1.0, dS.abs().max().item()))
        Ur, rr = ref.protocol(self.U0, self.cs, self.ct, 4)
        Uo, ro = opt.protocol(self.U0, self.cs, self.ct, 4)
        self.assertTrue(torch.equal(Ur, Uo))
        for key in ("gauge", "lnJ", "flow_pf", "schur", "block_accepted"):
            self.assertTrue(torch.equal(torch.as_tensor(rr[key]), torch.as_tensor(ro[key])), key)
        scale = max(1.0, rr["work"].abs().max().item())
        self.assertLess((rr["flow_gauge"] - ro["flow_gauge"]).abs().max().item(), 1e-12 * scale)
        self.assertLess((rr["work"] - ro["work"]).abs().max().item(), 1e-12 * scale)
        self.assertGreater(rr["flow_gauge"].abs().min().item(), 1e-4)
        self.assertGreater(opt.cost["flow_gauge_seconds"], 0.0)
        print(f"\nplaquette set ({self.LATTICE}): {opt.flow_plaquettes.n_plaquettes} of {n_all} plaquettes, "
              f"|d flow_gauge| {(rr['flow_gauge'] - ro['flow_gauge']).abs().max().item():.1e}")

    def test_reverse_work_and_mutants(self):
        c0 = torch.tensor([0.3, 0.3, 0.8, 0.0], dtype=torch.float64)
        c1 = torch.tensor([0.55, 0.45, 0.6, 0.5], dtype=torch.float64)  # three up, one down
        base = StoutTestFlow(ACTIVE)
        neo = make_neo(base, lattice=self.LATTICE)
        lines, results = [], {}
        for name, flow in (("code", base), ("mutant: forward map going down", NoInverseFlow(base)),
                           ("mutant: inverse at the upper point", WrongPointFlow(base))):
            neo.flow = flow
            dU, dw, lnF = round_trip(neo, self.U0, c0, c1)
            results[name] = (dU, dw)
            lines.append(("MUTATION " if name.startswith("mutant") else "") + f"round trip, {name}: max |V - U| "
                         f"{dU:.2e}, max |w_F + w_R| {dw:.2e}; log J forward {lnF.tolist()}")
        print("\n" + "\n".join(lines))
        self.assertLess(results["code"][0], 1e-10, "\n".join(lines))  # the inverse: fixed point at 1e-12
        self.assertLess(results["code"][1], 1e-9, "\n".join(lines))
        for name, (dU, dw) in results.items():
            if name.startswith("mutant"):
                self.assertTrue(dU > 1e-6 or dw > 1e-6, f"{name} not caught\n" + "\n".join(lines))

    def test_k1_round_trip_records(self):
        neo = make_neo(StoutTestFlow(ACTIVE), lattice=self.LATTICE, flow_at_k1=True)
        c0 = torch.full((4,), 0.3, dtype=torch.float64)
        c1 = torch.full((4,), 0.55, dtype=torch.float64)
        U1, rF = neo.protocol(self.U0, c0, c1, 1)
        V, rR = neo.protocol(U1, c1, c0, 1)
        self.assertLess((V - self.U0).abs().max().item(), 1e-10)
        dF = rF["gauge"] + rF["flow_gauge"] - rF["lnJ"]
        dR = rR["gauge"] + rR["flow_gauge"] - rR["lnJ"]
        self.assertLess((dF + dR).abs().max().item(), 1e-9)
        self.assertGreater(rF["lnJ"].abs().min().item(), 1e-4)
        self.assertEqual(rF["n_updates"], 0)
        self.assertTrue(bool(torch.isfinite(rF["schur_S0"]).all()))  # links move at K = 1: the Schur term is on


# ---- 3. the pseudofermion estimator ---------------------------------------------------------------------------
class PseudofermionTest(unittest.TestCase):
    LATTICE = "full"
    N = 16384  # 4096 gave a predicted mutant separation of 4.6 sigma only (job 66838523)

    def test_estimator_against_dense(self):
        blocks = T.make_blocks()
        sites = blocks.block_sites()
        act = blocks.active_links.view((1,) + tuple(blocks.active_links.shape) + (1, 1))
        best = None
        for b in range(3):
            U = T.smooth(1, 700 + b, scale=1.0)
            D0 = restricted_dirac(U, KAPPA, G2, sites)[0]
            for k, eps in enumerate((0.3, 0.6, 1.0)):
                X = random_algebra(G2.link_shape(1), torch.Generator().manual_seed(800 + 10 * b + k))
                Up = torch.where(act, expi(eps * X) @ U, U)
                D1 = restricted_dirac(Up, KAPPA, G2, sites)[0]
                A = torch.linalg.solve(D1.conj().T, D0.conj().T)  # D_hat(U')^-dag D_hat(U)^dag
                a = torch.linalg.eigvalsh(A.conj().T @ A).numpy()
                if a.min() <= 0.55 or a.max() >= 1.8:  # finite variance for the code and for the mutant
                    continue
                ratio = math.exp(2 * (torch.linalg.slogdet(D1)[1] - torch.linalg.slogdet(D0)[1]).item())
                var = T.eta_noise_variance(a[None])[0] + T.eta_noise_variance(1.0 / a[None])[0]
                z_pred = abs(ratio - 1.0 / ratio) / math.sqrt(var / self.N)
                if best is None or z_pred > best[0]:
                    best = (z_pred, U, Up, a, ratio, b, eps)
        self.assertIsNotNone(best)
        z_pred, U, Up, a, ratio, b, eps = best
        lines = [f"pair: base {b}, active links moved by exp(i {eps} X); |det D(U')|^2/|det D(U)|^2 = {ratio:.4f}, "
                 f"n = {a.size}, eigenvalues of A^dag A in [{a.min():.3f}, {a.max():.3f}], tr - n = {a.sum() - a.size:.4f}; "
                 f"expected separation of the mutant {z_pred:.1f} sigma"]
        self.assertGreater(z_pred, 8.0, "\n".join(lines))
        neo = make_neo(IdentityFlow(blocks.active_links), lattice=self.LATTICE)
        Ub = U.expand(self.N, *U.shape[1:]).clone()
        Upb = Up.expand(self.N, *Up.shape[1:]).clone()
        #  [: :]   N fresh draws of xi, one per copy of U
        w = neo.flow_pf(Ub, Upb).numpy()
        e = np.exp(-w)
        m, err = e.mean(), e.std(ddof=1) / math.sqrt(self.N)
        z = abs(m - ratio) / err
        zw = abs(w.mean() - (a.sum() - a.size)) / (w.std(ddof=1) / math.sqrt(self.N))
        wm = np.exp(-neo.flow_pf(Upb, Ub).numpy())
        zm = abs(wm.mean() - ratio) / (wm.std(ddof=1) / math.sqrt(self.N))
        lines += [f"code ({self.LATTICE}): <e^-w> {m:.4f}({err:.4f}), {z:.2f} sigma from the ratio; <w> {w.mean():.4f} "
                  f"against tr(A^dag A) - n, {zw:.2f} sigma; Var w {w.var():.4f} (exact {((a - 1) ** 2).sum():.4f})",
                  f"MUTATION chi drawn at U': <e^-w> {wm.mean():.4f}, {zm:.1f} sigma from the ratio"]
        print("\n" + "\n".join(lines))
        self.assertLess(z, 4.0, "\n".join(lines))
        self.assertLess(zw, 4.0, "\n".join(lines))
        self.assertGreater(zm, 5.0, "\n".join(lines))


# ---- 4. Jarzynski --------------------------------------------------------------------------------------------
class JarzynskiTest(unittest.TestCase):
    C0, C1, K = 0.5, 0.7, 4
    LATTICE = "full"

    @staticmethod
    def _z(x, ref, chains):
        m, e = T.chain_mean_error(np.exp(-x) - np.exp(-ref), chains)
        return m, e, abs(m) / e

    def test_neorex(self):
        U0, chains = T.jarzynski_samples()
        B = U0.shape[0]
        cs = torch.full((B,), self.C0, dtype=torch.float64)
        ct = torch.full((B,), self.C1, dtype=torch.float64)
        # a much weaker layer than the structure tests' (rho <= 0.016): with a = 0.15 (job 66838523) Var log J
        # was 11 and <e^-W> a heavy-tailed average (closed protocol 0.54 from 640 samples, the error of the
        # chain means meaningless); here Var W stays below 1
        neo = make_neo(StoutTestFlow(ACTIVE, a=0.02), protocol_seed=31, schur_seed=32, flow_seed=33,
                       lattice=self.LATTICE)
        W1 = bc_action_difference(neo.qcd, U0, cs, ct).numpy()
        ratio, ratio_err = T.chain_mean_error(np.exp(-W1), chains)
        _, rec = neo.protocol(U0, cs, ct, self.K)
        r = {k: rec[k].cpu().numpy() for k in ("work", "gauge", "flow_gauge", "lnJ", "flow_pf", "schur")}
        lines = [f"{B} samples ({self.LATTICE}); Z({self.C1})/Z({self.C0}) from K = 1: {ratio:.4f}({ratio_err:.4f}); "
                 f"K = {self.K}: " + ", ".join(f"Var {k} {v.var():.4f}" for k, v in r.items())
                 + f"; <lnJ> {r['lnJ'].mean():.4f}, <flow_pf> {r['flow_pf'].mean():.4f}"]
        m, e, z = self._z(r["work"], W1, chains)
        lines.append(f"NEO-REX K = {self.K}: <e^-W> - <e^-W1> = {m:.4f}({e:.4f}), {z:.2f} sigma")
        mutations = {"log J sign": r["work"] + 2 * r["lnJ"], "flow_pf dropped": r["work"] - r["flow_pf"],
                     "flow_pf sign": r["work"] - 2 * r["flow_pf"], "Schur term dropped": r["work"] - r["schur"]}
        for name, Wm in mutations.items():
            mm, em, zm = self._z(Wm, W1, chains)
            lines.append(f"MUTATION Jarzynski, {name}: {mm:.4f}({em:.4f}), {zm:.1f} sigma")
        neo.flow_at_k1 = True
        _, r1 = neo.protocol(U0, cs, ct, 1)
        neo.flow_at_k1 = False
        m1, e1, z1 = self._z(r1["work"].numpy(), W1, chains)
        lines.append(f"one layer at K = 1: {m1:.4f}({e1:.4f}), {z1:.2f} sigma; Var W {r1['work'].numpy().var():.4f}")
        _, rc = neo.protocol(U0, cs, cs, self.K)
        Wc = rc["work"].numpy()
        mc, ec = T.chain_mean_error(np.exp(-Wc), chains)
        lines.append(f"closed {self.C0} -> {self.C0}: <e^-W> = {mc:.4f}({ec:.4f}), {abs(mc - 1) / ec:.2f} sigma; "
                     f"<W> {Wc.mean():.4f} against Var W / 2 = {Wc.var() / 2:.4f} (Gaussian W); "
                     f"Var lnJ {rc['lnJ'].numpy().var():.4f}, Var flow_pf {rc['flow_pf'].numpy().var():.4f}")
        print("\n" + "\n".join(lines))
        self.assertLess(z, 4.0, "\n".join(lines))
        self.assertLess(z1, 4.0, "\n".join(lines))
        self.assertLess(abs(mc - 1.0), 4 * ec, "\n".join(lines))
        self.assertGreater(r["lnJ"].var(), 1e-4, "\n".join(lines))
        self.assertGreater(r["flow_pf"].var(), 1e-6, "\n".join(lines))


# ---- 5. distribution ----------------------------------------------------------------------------------------
class DistributionTest(unittest.TestCase):
    THERM, MEAS, CHAINS = 15, 80, 16

    @classmethod
    def setUpClass(cls):
        c = torch.tensor(LADDER, dtype=torch.float64).repeat_interleave(2 * cls.CHAINS)
        plaq, sd, _, acc = T.exact_sampler(c, c.numel(), 30, 100, seed=203)
        n = 2 * cls.CHAINS
        cls.reference = {"P": [plaq[:, r * n:(r + 1) * n] for r in range(len(LADDER))],
                         "S_D": [sd[:, r * n:(r + 1) * n] for r in range(len(LADDER))]}
        cls.reference_acc = acc

    def test_neorex_k3(self):
        seed = 500
        # weak layer (a = 0.2 gave swap acceptances 0.014 and 0.001 in job 66838523: too few swaps to test)
        neo = make_neo(StoutTestFlow(ACTIVE, a=0.02), K=3, n_chains=self.CHAINS, swap_seed=seed, protocol_seed=seed + 1,
                       schur_seed=seed + 2, flow_seed=seed + 4, periodic_translation=True)
        gen = torch.Generator().manual_seed(seed + 3)
        lnJ = []
        for _ in range(self.THERM + self.MEAS):
            st = neo.step(gen)
            lnJ.extend(np.asarray(r["lnJ"]).tolist() for r in st["orex"])
        labels, plaq, _, _ = neo.history_arrays(start=self.THERM)
        values = {"P": plaq, "S_D": neo.defect_action_array(start=self.THERM)}
        lnJ = np.concatenate([np.asarray(x) for x in lnJ])
        lines = [f"NEO-REX K = 3: {self.CHAINS} chains x {self.MEAS} steps after {self.THERM}; swap acceptance "
                 f"{['%.3f' % a for a in neo.swap_acceptance]}; |lnJ| mean {np.abs(lnJ).mean():.4f}; exact reference "
                 f"{2 * self.CHAINS} chains x 100 trajectories, acceptance {self.reference_acc:.3f}"]
        sig = []
        for r, c in enumerate(LADDER):
            for name, v in values.items():
                m = np.asarray(neo.rung_series(v, labels, r)).mean(axis=0)
                p, e = float(m.mean()), float(m.std(ddof=1) / math.sqrt(m.size))
                mr = self.reference[name][r].mean(axis=0)
                pr, er = float(mr.mean()), float(mr.std(ddof=1) / math.sqrt(mr.size))
                sig.append(abs(p - pr) / math.hypot(e, er))
                lines.append(f"  c={c}: <{name}> NEO-REX {p:.4f}({e:.4f}), exact {pr:.4f}({er:.4f}), {sig[-1]:.2f} sigma")
        print("\n" + "\n".join(lines))
        for s in sig:
            self.assertLess(s, 4.0, "\n".join(lines))
        for a in neo.swap_acceptance:
            self.assertGreater(a, 0.05, "\n".join(lines))
        self.assertGreater(np.abs(lnJ).mean(), 1e-3, "\n".join(lines))


# ---- 3b. the warm start of the layer solve (flow_warm_start) -------------------------------------------------------
class WarmStartTest(unittest.TestCase):
    """flow_warm_start against the solve from zero, the same streams: the links, labels and every other record
    bitwise, flow_pf and the work to the solver tolerance, fewer CG iterations for every replica (up and down);
    an identity layer needs no iteration; K = 1 plain REX untouched; K = 1 with the layer."""
    LATTICE = "full"

    def setUp(self):
        self.U0 = T.smooth(4, 61)
        self.cs = torch.tensor([0.0, 0.5, 1.0, 0.5], dtype=torch.float64)  # two up, two down
        self.ct = torch.tensor([0.5, 1.0, 0.5, 0.0], dtype=torch.float64)

    def _pair(self, flow, K, **kw):
        out = []
        #   [:·:]   the same seeds for both: one draw, two solves
        for warm in (False, True):
            neo = make_neo(flow, K=K, lattice=self.LATTICE, flow_warm_start=warm, **kw)
            U1, rec = neo.protocol(self.U0, self.cs, self.ct, K)
            out.append((neo, U1, rec))
        return out

    def _check_equal(self, ref, warm, label):
        (nr, Ur, rr), (nw, Uw, rw) = ref, warm
        self.assertTrue(torch.equal(Ur, Uw), label)
        for key in ("gauge", "flow_gauge", "lnJ", "schur", "block_accepted"):
            self.assertTrue(torch.equal(torch.as_tensor(rr[key]), torch.as_tensor(rw[key])), f"{label}: {key}")
        self.assertTrue(torch.equal(nr.flow_generator.get_state(), nw.flow_generator.get_state()), label)
        d_pf = (rr["flow_pf"] - rw["flow_pf"]).abs().max().item()
        d_w = (rr["work"] - rw["work"]).abs().max().item()
        self.assertLess(d_pf, 1e-8, label)
        self.assertLess(d_w, 1e-8, label)
        self.assertEqual(nr.flow_term.stats["solves"], nw.flow_term.stats["solves"], label)
        it_r = nr.flow_term.stats["cg_iterations_per_sample"]
        it_w = nw.flow_term.stats["cg_iterations_per_sample"]
        return d_pf, it_r, it_w

    def test_equal_works_fewer_iterations(self):
        # a layer that moves the links little, as a trained one does over one of K steps
        lines = []
        for K in (4, 2):
            ref, warm = self._pair(StoutTestFlow(ACTIVE, a=0.02), K)
            d_pf, it_r, it_w = self._check_equal(ref, warm, f"K = {K}")
            msg = f"K = {K}: iterations {it_r.tolist()} -> {it_w.tolist()}"
            self.assertTrue(bool((it_w <= it_r).all()) and int(it_w.sum()) < int(it_r.sum()), msg)
            self.assertGreater(ref[2]["flow_pf"].abs().min().item(), 1e-8)
            lines.append(f"K = {K}: CG iterations per replica (up, up, down, down) {it_r.tolist()} -> {it_w.tolist()}, "
                         f"max |d flow_pf| {d_pf:.1e}")
        # the test layer of the other tests (rho ~ 0.1-0.2): still equal to the tolerance, iterations printed
        ref, warm = self._pair(StoutTestFlow(ACTIVE), 4)
        d_pf, it_r, it_w = self._check_equal(ref, warm, "strong layer")
        lines.append(f"strong layer, K = 4: {it_r.tolist()} -> {it_w.tolist()}, max |d flow_pf| {d_pf:.1e}")
        print(f"\nwarm start ({self.LATTICE}): " + "; ".join(lines))

    def test_identity_layer_needs_no_iteration(self):
        ref, warm = self._pair(IdentityFlow(ACTIVE), 4)
        _, it_r, it_w = self._check_equal(ref, warm, "identity")
        self.assertTrue(bool((it_r > 0).all()))
        self.assertEqual(int(it_w.sum()), 0)
        self.assertLess(warm[2]["flow_pf"].abs().max().item(), 1e-13)

    def test_k1(self):
        # plain REX at K = 1: no layer, no draw, no solve, with or without the option
        neo = make_neo(StoutTestFlow(ACTIVE), K=1, lattice=self.LATTICE, flow_warm_start=True)
        state = neo.flow_generator.get_state()
        _, rec = neo.protocol(self.U0, self.cs, self.ct, 1)
        self.assertTrue(bool((rec["flow_pf"] == 0).all()) and neo.flow_term.stats["solves"] == 0)
        self.assertTrue(torch.equal(neo.flow_generator.get_state(), state))
        # one layer at K = 1 (flow_at_k1): the same records to the tolerance, fewer iterations
        ref, warm = self._pair(StoutTestFlow(ACTIVE, a=0.02), 1, flow_at_k1=True)
        _, it_r, it_w = self._check_equal(ref, warm, "K = 1 with the layer")
        self.assertEqual(ref[0].flow_term.stats["solves"], 1)
        self.assertTrue(bool((it_w <= it_r).all()) and int(it_w.sum()) < int(it_r.sum()),
                        f"{it_r.tolist()} -> {it_w.tolist()}")

    def test_term_state_restored(self):
        # the term's own state after a warm solve: no right-hand side or guess of the adjoint system left over
        # (chi back in place: the default action solve from zero afterwards gives the same term)
        neo = make_neo(StoutTestFlow(ACTIVE, a=0.02), lattice=self.LATTICE, flow_warm_start=True)
        X = neo.sub.gather_links if neo.sub is not None else (lambda W: W)
        with torch.no_grad():
            U1, _ = neo.flow_map(self.U0, self.cs, self.ct)
            pf = neo.flow_pf(self.U0, U1)
            term = neo.flow_term
            self.assertIsNone(term._X_h)
            self.assertFalse(term.reuse_guess)
            S1 = term.action(X(U1))
        self.assertLess(((S1 - term._refresh_action) - pf).abs().max().item(), 1e-8)


# ---- 1-3 with the block updates on the sub-lattice (Jarzynski not repeated: the sub path is O-REX's
# bitwise with the identity layer, and its flow_pf is checked against the dense matrices) -----------------------
class IdentityLayerSubTest(IdentityLayerTest):
    LATTICE = "sub"
    test_k1_is_rex = None  # no block update at K = 1


class FlowStructureSubTest(FlowStructureTest):
    LATTICE = "sub"


class PseudofermionSubTest(PseudofermionTest):
    LATTICE = "sub"


class WarmStartSubTest(WarmStartTest):
    LATTICE = "sub"


# ---- 6. the 4D defect patch layer of main_pt_obc.py -------------------------------------------------------------
G4 = Geometry(4, 4, 6, 3)
CONFIG4 = dict(architecture="defect-hyper-smearing", domain="defect", D=4, T=4, L=6, beta=6.0, defect_size=2,
               time_slice=2, space_slice=2, parameter_min=0.0, parameter_max=1.0, batch_size=2, hidden_dim=8, depth=1,
               rho_init=1e-3, residual_n_pt=0, residual_mask_mod=2, orsteps=0, hyper_smearing_mode="class")
NET4 = ["--nf-layer-type", "smearing", "--use-hyper-smearing", "--hyper-smearing-mode", "class", "--hyper-hidden-dim",
        "8", "--hyper-depth", "1", "--hyper-scale-by-delta", "--hyper-no-normalize-by-nstep"]
FLAGS4 = ["--D", "4", "--T", "4", "--L", "6", "--N", "3", "--defect-size", "2", "--time-slice", "2", "--space-slice",
          "2", "--beta", "6", "--parameter-min", "0", "--parameter-max", "1", *NET4]


def write_cnf_field(path, config, seed=11, scale=0.05):
    """A defect-hyper-smearing CNF field with its network moved away from the initialisation, saved at epoch 3."""
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        field, _, _ = build_cnf(config)
        with torch.no_grad():
            for p in field.smearing.hyper_smearing.mlp.parameters():
                p.add_(scale * torch.randn_like(p))
    save_cnf_checkpoint(path, field, config, epoch=3)


class GaugeTheory:
    """The defect gauge action as the `theory` of NEOREXProtocolWrapper (action(x, bc))."""

    def __init__(self, qcd):
        self.qcd = qcd

    def action(self, x, parameter, parameter_name="bc"):
        w = bc_plaquette_weights(self.qcd.defect_mask, torch.as_tensor(parameter).cpu(), self.qcd.geometry.D)
        return WilsonGaugeAction(self.qcd.beta, self.qcd.geometry, w).action(x)


class DefectPatchAdapterTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.cnf = root / "cnf.pt"
        write_cnf_field(cls.cnf, CONFIG4)
        converter = main_module("convert_cnf_to_smearing_flow")
        cls.neorex_file = converter.convert("neorex", cls.cnf, root / "flow.pt", ["--neorex-protocol-steps", "1", *FLAGS4])
        cls.from_cnf = DefectPatchFlow(FLAGS4, "cpu", checkpoint=cls.cnf)
        cls.from_file = DefectPatchFlow(FLAGS4, "cpu", checkpoint=cls.neorex_file)
        cls.U = expi(0.4 * random_algebra(G4.link_shape(4), torch.Generator().manual_seed(5)))
        cls.dmask = Defect(4, 4, 6, 2, 2, 2).create_defect_mask().to(torch.double)
        cls.qcd = QCDAction(G4, "bc", beta=6.0, kappa=0.12, bc=1.0, defect_mask=cls.dmask)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _reference_layer(self):
        """The layer as main_pt_obc.py main() builds it, loaded as NEOREX.load_flow loads the file."""
        runner = main_module("main_pt_obc")
        with mock.patch.object(sys, "argv", ["main_pt_obc", "--neorex-protocol-steps", "1", *FLAGS4]):
            args = runner.parse_args()
        defect = runner.Defect(D=4, T=4, L=6, dsize=2, time_slice=2, space_slice=2)
        pars = runner._build_neorex_flow_pars(args, torch.device("cpu"), runner.create_mask(4, 4, 6), defect)
        layer = runner.DefectSNFProtocolLayer(pars)
        payload = torch.load(self.neorex_file, map_location="cpu", weights_only=True)
        state = neorex_checkpoint_state(payload, layer.smearing_jacobian_version, layer.checkpoint_semantics)
        NEOREXProtocolWrapper(layer, None, 1).load_state_dict(state)
        return layer

    def test_equals_main_pt_obc_layer(self):
        ref = self._reference_layer()
        c = torch.tensor([0.1, 0.3, 0.5, 0.9], dtype=torch.float64)
        dc = torch.tensor([0.1, 0.05, 0.2, 0.1], dtype=torch.float64)
        with torch.no_grad():
            Ur, lr = ref(self.U, c, dc)
            for flow in (self.from_cnf, self.from_file):
                Ua, la = flow.forward(self.U, c, dc)
                self.assertTrue(torch.equal(Ua, Ur) and torch.equal(la, lr))
            Vr, mr = ref.inverse(Ur, c, dc)
            Va, ma = self.from_cnf.inverse(Ur, c, dc)
        self.assertTrue(torch.equal(Va, Vr) and torch.equal(ma, mr))
        self.assertLess((Vr - self.U).abs().max().item(), 1e-10)
        self.assertLess((mr + lr).abs().max().item(), 1e-10)
        self.assertGreater(lr.abs().min().item(), 1e-8)
        self.assertEqual((self.from_cnf.source["kind"], self.from_cnf.source["epoch"]), ("cnf", 3))
        self.assertEqual((self.from_file.source["kind"], self.from_file.source["epoch"]), ("neorex_flow", 3))
        print(f"\n4D layer: log J {lr.tolist()}, inverse residual {self.from_cnf.last_inverse_residual:.1e}")

    def test_moved_links(self):
        from measure_orex_schur_fermions import c_dependent_links
        moved = self.from_file.moved_links
        self.assertEqual(int(moved.sum()), 226)
        clinks = c_dependent_links(self.dmask, 4).cpu()
        self.assertEqual(int((clinks & ~moved).sum()), 0)
        c = torch.tensor([0.1, 0.3, 0.5, 0.9], dtype=torch.float64)
        with torch.no_grad():
            Ua, _ = self.from_file.forward(self.U, c, torch.full_like(c, 0.2))
        changed = (Ua != self.U).reshape(Ua.shape[:-2] + (-1,)).any(-1)  # (B, D) + lattice
        self.assertFalse(bool((changed & ~moved).any()))
        self.assertGreater(int(changed.any(0).sum()), 0)
        print(f"\nmoved links {int(moved.sum())} ({int(clinks.sum())} c-dependent among them), changed "
              f"{int(changed.any(0).sum())}")

    def test_gauge_plaquettes_4d(self):
        # the plaquettes of the 226 links the layer can move against the whole-lattice change, mixed batch
        moved = self.from_file.moved_links
        plaq = DefectPlaquettes(self.dmask, 4, links=moved)
        c0 = torch.tensor([0.2, 0.2, 0.6, 0.6], dtype=torch.float64)
        c1 = torch.tensor([0.45, 0.3, 0.35, 0.5], dtype=torch.float64)
        with torch.no_grad():
            Un, _ = FermionNEOREX.flow_map(types.SimpleNamespace(flow=self.from_file), self.U, c0, c1)
        full = layer_action_change(self.qcd, self.U, Un, c1)
        part = plaq.change(self.qcd, self.U, Un, c1)
        self.assertLess((part - full).abs().max().item(), 1e-12 * max(1.0, full.abs().max().item()))
        self.assertGreater(full.abs().min().item(), 1e-8)
        self.assertLess(plaq.n_plaquettes, G4.volume * 6)
        print(f"\n4D plaquette set: {plaq.n_plaquettes} of {G4.volume * 6} plaquettes, "
              f"|difference| {(part - full).abs().max().item():.1e} (change up to {full.abs().max().item():.2e})")

    def test_fused_kernels_emulated(self):
        # --fused-kernels in the flags: this layer's Smearing only (instance attribute), the kernels' CPU
        # emulation (fused_emulate, strict) against the torch map, forward, inverse and a mixed batch
        flow = DefectPatchFlow(FLAGS4 + ["--fused-kernels", "--cuda-graphs"], "cpu", checkpoint=self.neorex_file)
        owner = flow._kernel_owner()
        self.assertTrue(flow.fused_kernels and flow.cuda_graphs and flow.layer.use_cuda_graphs)
        self.assertTrue(owner.use_fused_kernels)
        self.assertFalse(type(owner).use_fused_kernels)
        self.assertFalse(self.from_file._kernel_owner().use_fused_kernels)
        self.assertFalse(self.from_file.cuda_graphs or self.from_file.layer.use_cuda_graphs)
        self.assertEqual((flow.describe()["fused_kernels"], self.from_file.describe()["fused_kernels"]), (True, False))
        owner.fused_emulate = owner.fused_strict = True
        c = torch.tensor([0.1, 0.3, 0.5, 0.9], dtype=torch.float64)
        dc = torch.tensor([0.1, 0.05, 0.2, 0.1], dtype=torch.float64)
        with torch.no_grad():
            Ur, lr = self.from_file.forward(self.U, c, dc)
            Uk, lk = flow.forward(self.U, c, dc)
            self.assertEqual(flow.fused_used, "cpu")
            Vr, mr = self.from_file.inverse(Ur, c, dc)
            Vk, mk = flow.inverse(Ur, c, dc)
            self.assertEqual(flow.fused_used, "cpu")
            c0 = torch.tensor([0.2, 0.2, 0.6, 0.6], dtype=torch.float64)
            c1 = torch.tensor([0.45, 0.3, 0.35, 0.5], dtype=torch.float64)
            Xr, jr = FermionNEOREX.flow_map(types.SimpleNamespace(flow=self.from_file), self.U, c0, c1)
            Xk, jk = FermionNEOREX.flow_map(types.SimpleNamespace(flow=flow), self.U, c0, c1)
        diffs = {"forward links": (Uk - Ur).abs().max().item(), "forward log J": (lk - lr).abs().max().item(),
                 "inverse links": (Vk - Vr).abs().max().item(), "inverse log J": (mk - mr).abs().max().item(),
                 "mixed links": (Xk - Xr).abs().max().item(), "mixed log J": (jk - jr).abs().max().item()}
        for key, value in diffs.items():
            self.assertLess(value, 1e-12 if "links" in key else 1e-10, key)
        self.assertGreater(lr.abs().min().item(), 1e-8)
        print("\nfused map (CPU emulation) against torch: " + ", ".join(f"{k} {v:.1e}" for k, v in diffs.items()))

    def test_mixed_batch_against_wrapper(self):
        wrapper = NEOREXProtocolWrapper(self.from_file.layer, GaugeTheory(self.qcd), 1)
        c0 = torch.tensor([0.2, 0.2, 0.6, 0.6], dtype=torch.float64)
        c1 = torch.tensor([0.45, 0.3, 0.35, 0.5], dtype=torch.float64)
        with torch.no_grad():
            x_next, dwork = wrapper._run_nf_block(self.U, c0, c1)
            Un, lnJ = FermionNEOREX.flow_map(types.SimpleNamespace(flow=self.from_file), self.U, c0, c1)
        dW = bc_action_difference(self.qcd, self.U, c0, c1) + layer_action_change(self.qcd, self.U, Un, c1) - lnJ
        # the wrapper maps the whole batch both ways and picks: the inverse's fixed point can stop elsewhere
        self.assertLess((x_next - Un).abs().max().item(), 1e-10)
        self.assertLess((dwork.to(torch.float64) - dW).abs().max().item(), 1e-8)
        ns = types.SimpleNamespace(flow=self.from_file, qcd=self.qcd,
                                   flow_map=lambda U, a, b: FermionNEOREX.flow_map(ns, U, a, b))
        dU, dw, lnF = round_trip(ns, self.U, c0, c1)
        self.assertLess(dU, 1e-10)
        self.assertLess(dw, 1e-8)
        print(f"\nmixed batch: work against the wrapper {(dwork.to(torch.float64) - dW).abs().max().item():.1e}; "
              f"round trip |V - U| {dU:.1e}, |w_F + w_R| {dw:.1e}")


# ---- 7. support checks -------------------------------------------------------------------------------------
def flags8(t, s):
    return ["--D", "4", "--T", "8", "--L", "8", "--N", "3", "--defect-size", "2", "--time-slice", str(t),
            "--space-slice", str(s), "--beta", "5.6", "--parameter-min", "0", "--parameter-max", "1", *NET4]


class SupportTest(unittest.TestCase):

    def test_layer_outside_the_active_links(self):
        moved = ACTIVE.clone()
        moved[tuple(int(i) for i in (~ACTIVE).nonzero()[0])] = True
        with self.assertRaises(ValueError):
            make_neo(IdentityFlow(moved))
        with self.assertRaises(ValueError):
            make_neo(IdentityFlow(ACTIVE), option=2)
        make_neo(IdentityFlow(ACTIVE))

    def test_patch_cut(self):
        for t, s in ((0, 3), (1, 3), (7, 3), (4, 1), (4, 5)):
            with self.assertRaises(ValueError, msg=f"t={t} s={s}"):
                DefectPatchFlow(flags8(t, s))

    def test_pilot_geometry(self):
        flow = DefectPatchFlow(flags8(4, 3))
        g8 = Geometry(4, 8, 8, 3)
        dmask8 = Defect(4, 8, 8, 2, 4, 3).create_defect_mask().to(torch.double)
        flow.check(g8, dmask8)
        with self.assertRaises(ValueError):
            flow.check(g8, Defect(4, 8, 8, 2, 3, 3).create_defect_mask().to(torch.double))
        blocks = {m: DefectBlockDecomposition(g8, 6, origin=defect_block_origin(dmask8, 6), margin=m) for m in (2, 3)}
        outside = {m: int((flow.moved_links & ~b.active_links).sum()) for m, b in blocks.items()}
        self.assertEqual(outside[2], 0)
        self.assertGreater(outside[3], 0)
        kw = dict(flow=flow, protocol_steps=4, option=1, n_chains=1)
        FermionNEOREX(g8, 5.6, 0.153, dmask8, (0.9, 1.0), blocks[2], **kw)
        with self.assertRaises(ValueError):
            FermionNEOREX(g8, 5.6, 0.153, dmask8, (0.9, 1.0), blocks[3], **kw)
        print(f"\n8^4, t = 4, corner 3: layer links outside the active links of the 6^4 block: {outside}")


# ---- 8. the driver -------------------------------------------------------------------------------------------
def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "main" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(torch.cuda.is_available(), "the 4D driver run needs a GPU")
class MainDriverTest(unittest.TestCase):
    # the pilot geometry: 8^4, defect at t = 4, corner 3; the 6^4 block holds the layer at margin 2, not at 3.
    # A cold start (the driver's default): a stout layer leaves identity links unchanged, so flow_gauge and
    # flow_pf are ~0 on the first steps (job 66838523: Var flow_pf 1.6e-25); this test checks the plumbing
    # --reference: the solver defaults of before 12 December (the new defaults: test_fermions_driver_defaults)
    ARGS = ["--reference",
            "--D", "4", "--T", "8", "--L", "8", "--N", "3", "--beta", "5.6", "--kappa", "0.12", "--tau", "0.5",
            "--n-steps", "2", "--n-gauge-substeps", "2", "--device", "cuda", "--quiet", "--ladder", "0,0.5,1",
            "--defect-shape", "cube", "--defect-size", "2", "--defect-time-slice", "4", "--defect-space-slice", "3",
            "--n-chains", "1", "--therm", "1", "--steps", "4", "--seed", "11", "--block-size", "6", "--block-tau",
            "0.5", "--block-md-steps", "2", "--block-gauge-substeps", "2", "--orex-steps", "1,2", "--save-every", "0",
            "--option", "1",
            "--flow-flags=--nf-layer-type smearing --hyper-smearing-mode class --hyper-hidden-dim 8 --hyper-depth 1"]

    def test_flow_run(self):
        main = _load("main_orex_fermions")
        with tempfile.TemporaryDirectory() as tmp:
            cnf = Path(tmp) / "cnf.pt"
            write_cnf_field(cnf, dict(CONFIG4, T=8, L=8, beta=5.6, time_slice=4, space_slice=3))
            args = self.ARGS + ["--flow", str(cnf)]
            out = Path(tmp) / "run"
            main.main(args + ["--margin", "2", "--out", str(out)])
            meta = json.loads((out / "run_meta.json").read_text())
            self.assertTrue(meta["finished"])
            self.assertEqual(meta["algorithm"], "neorex_fermions_option1")
            flow = meta["run"]["flow"]
            self.assertEqual(flow["moved_links"], 226)
            self.assertEqual((flow["flow"]["source"]["kind"], flow["flow"]["source"]["epoch"]), ("cnf", 3))
            a = np.load(out / "attempts.npz")
            self.assertEqual(set(a.files), set(main.ATTEMPT_KEYS) | set(main.FLOW_ATTEMPT_KEYS))
            k1 = a["n_step"] == 1
            self.assertTrue(np.any(~k1))
            for key in main.FLOW_ATTEMPT_KEYS:
                self.assertTrue(np.all(a[key][k1] == 0), key)
            self.assertTrue(np.all(a["lnJ"][~k1] != 0))
            total = a["gauge"] + a["flow_gauge"] - a["lnJ"] + a["flow_pf"] + a["schur"]
            np.testing.assert_allclose(a["work"], total, rtol=0, atol=1e-9)
            header = (out / "steps.csv").read_text().splitlines()[0].split(",")
            self.assertTrue(set(main.FLOW_STEP_FIELDS) <= set(header))
            with self.assertRaises(SystemExit):
                main.main(args + ["--margin", "2", "--option", "2", "--out", str(Path(tmp) / "o2")])
            with self.assertRaises(ValueError):
                main.main(args + ["--margin", "3", "--out", str(Path(tmp) / "m3")])
            print(f"\ndriver: {a['work'].size} attempts, Var lnJ (K = 2) {a['lnJ'][~k1].var():.3e}, "
                  f"Var flow_pf {a['flow_pf'][~k1].var():.3e}")

    def test_fast_layer_pair(self):
        # a paired run: the block term on the sub-lattice with the fused hop and the CG step kernel, the
        # layer as before against the layer with every cost option (the map through the kernels and CUDA
        # graphs, the plaquette set, the CG kernel in its solves): the same streams, works to rounding,
        # the same decisions, so the same chains
        main = _load("main_orex_fermions")
        #   [s0]->[s1]->[s1]->[s2]   twice, the same chain
        kern = ["--orex-kernel", "cuda", "--orex-block-lattice", "sub", "--orex-md-kernels", "cg", "--margin", "2",
                "--orex-steps", "2,3", "--steps", "6"]
        fast = ["--flow-flags=--nf-layer-type smearing --hyper-smearing-mode class --hyper-hidden-dim 8 --hyper-depth 1 "
                "--fused-kernels --cuda-graphs", "--flow-gauge-plaquettes", "--flow-cg-kernel"]
        with tempfile.TemporaryDirectory() as tmp:
            cnf = Path(tmp) / "cnf.pt"
            write_cnf_field(cnf, dict(CONFIG4, T=8, L=8, beta=5.6, time_slice=4, space_slice=3))
            runs = {}
            for name, extra in (("ref", []), ("fast", fast)):
                out = Path(tmp) / name
                main.main(self.ARGS + ["--flow", str(cnf)] + kern + extra + ["--out", str(out)])
                runs[name] = (np.load(out / "attempts.npz"), json.loads((out / "run_meta.json").read_text()))
            (a, _), (b, meta) = runs["ref"], runs["fast"]
            flow = meta["run"]["flow"]
            self.assertTrue(flow["flow_cg_kernel"])
            self.assertGreater(flow["flow_gauge_plaquettes"], 0)
            self.assertEqual((flow["flow"]["fused_kernels"], flow["flow"]["cuda_graphs"]), (True, True))
            self.assertTrue(flow["flow"]["fused_status"][0], flow["flow"]["fused_status"])
            moved = a["n_step"] > 1
            self.assertTrue(np.any(moved) and np.all(a["lnJ"][moved] != 0))
            for key in ("step", "n_step", "pair", "chain", "up", "c_start", "c_target", "accepted", "block_accepted"):
                np.testing.assert_array_equal(a[key], b[key], err_msg=key)
            diffs = {key: float(np.abs(a[key] - b[key]).max()) for key in ("work", "gauge", "flow_gauge", "lnJ",
                                                                             "flow_pf", "schur")}
            for key, value in diffs.items():
                self.assertLess(value, 1e-7, key)
            print("\nfast layer pair: max |difference| " + ", ".join(f"{k} {v:.1e}" for k, v in diffs.items())
                  + f"; {int(a['accepted'].sum())} of {a['accepted'].size} replicas accepted in both")

    def test_warm_start_pair(self):
        # --flow-warm-start on the production path of the layer solve (sub-lattice, fused hop, mixed precision,
        # the CG step kernel) against the same run without it: the same decisions and chains, every part of
        # the work to the solver tolerance, fewer CG iterations of the layer solves
        main = _load("main_orex_fermions")
        kern = ["--orex-kernel", "cuda", "--orex-block-lattice", "sub", "--orex-md-kernels", "cg", "--orex-precision",
                "mixed", "--flow-cg-kernel", "--margin", "2", "--orex-steps", "2,3", "--steps", "6"]
        with tempfile.TemporaryDirectory() as tmp:
            cnf = Path(tmp) / "cnf.pt"
            write_cnf_field(cnf, dict(CONFIG4, T=8, L=8, beta=5.6, time_slice=4, space_slice=3))
            runs = {}
            for name, extra in (("ref", []), ("warm", ["--flow-warm-start"])):
                out = Path(tmp) / name
                main.main(self.ARGS + ["--flow", str(cnf)] + kern + extra + ["--out", str(out)])
                rows = (out / "steps.csv").read_text().splitlines()
                head = rows[0].split(",")
                it = sum(float(r.split(",")[head.index("flow_cg_iter")] or 0) for r in rows[1:])
                runs[name] = (np.load(out / "attempts.npz"), json.loads((out / "run_meta.json").read_text()), it)
            (a, meta_a, it_a), (b, meta_b, it_b) = runs["ref"], runs["warm"]
            self.assertEqual((meta_a["run"]["flow"]["flow_warm_start"], meta_b["run"]["flow"]["flow_warm_start"]),
                             (False, True))
            moved = a["n_step"] > 1
            self.assertTrue(np.any(moved) and np.all(a["lnJ"][moved] != 0))
            for key in ("step", "n_step", "pair", "chain", "up", "c_start", "c_target", "accepted", "block_accepted",
                        "gauge", "lnJ", "flow_gauge"):
                np.testing.assert_array_equal(a[key], b[key], err_msg=key)
            diffs = {key: float(np.abs(a[key] - b[key]).max()) for key in ("work", "flow_pf", "schur")}
            for key, value in diffs.items():
                self.assertLess(value, 1e-7, key)
            self.assertLess(it_b, it_a)
            with self.assertRaises(SystemExit):
                main.main(self.ARGS + ["--flow-warm-start", "--out", str(Path(tmp) / "noflow")])
            print("\nwarm start pair: max |difference| " + ", ".join(f"{k} {v:.1e}" for k, v in diffs.items())
                  + f"; layer CG iterations {it_a:.0f} -> {it_b:.0f}")


if __name__ == "__main__":
    unittest.main()
