"""Tests of the residual class in NEO-REX with N_f = 2 Wilson fermions (doc/fermions.md 5j, "NEO-REX with
fermions: residual class"): `neorex.DefectPatchFlow` with --nf-layer-type residual, and
main/main_orex_fermions.py --flow with a residual-class field.

2D: the setup of test_fermions_neorex / test_fermions_orex (4 x 4 SU(3), beta 5, kappa 0.18, two defect links at
t = 0, block (4, 2) at margin 1 with 12 active links, ladder (0, 0.5, 1)), with `ResidualTestFlow`: the map of the
4D residual layer (`smearing.ResidualNormalizingFlows`, hyper parameterization: coefficients from the hypernetwork
of c, the generator scaled by the step dc; one frozen-link convolution with hypernetwork weights; exact log J;
fixed-point inverse at a tolerance) on the active links only, its network moved away from the initialisation.
4D: the residual-class patch layer of main_pt_obc.py (`ResidualDefectSNFProtocolLayer`, class mode,
residual_n_pt 1, hyper eta, patch buffer 3) on 6 x 8^3, L_d = 2, t = s = 3 (the patch is the whole lattice, cut
without wrap), from a defect-hyper-residual CNF field.

1. Jacobian (2D): log J of the forward map against log |det| of its differential by central differences on the
   96 coordinates of the active links (left-trivialised, the Haar measure); the mutant with the sign of log J
   flipped is caught.
2. Structure (2D): protocol records on a mixed up/down batch, inactive links bitwise unchanged, the work identity;
   the layer of a step and then the inverse of the step back return the links to the fixed-point tolerance,
   with w_R = -w_F and log J_down = -log J_up; mutants caught (forward map going down, inverse at the upper
   point); an inverse stopped after one iteration raises.
3. Jarzynski (2D, the exact samples at c = 0.5 of test_fermions_orex; a weak layer with step dc + 0.05, so that it
   is not the identity on a closed protocol): <e^-W> of K = 4 protocols up (0.5 -> 0.7, forward maps) and down
   (0.5 -> 0.3, inverse maps) and of one layer at K = 1 against the REX estimate <e^-W1>, paired; a closed
   protocol 0.5 -> 0.5 gives 1. MUTATION
   lines (log J sign, forward map going down) are printed, not asserted (their size is not known in advance;
   the deterministic checks of 1, 2 and 4 catch both).
4. 4D adapter: from the CNF field (converted in memory) and from the converter's file, bitwise equal to the
   main_pt_obc residual layer loaded as NEOREX.load_flow loads it, forward and inverse; inverse(forward) =
   identity to the tolerance and log J_down = -log J_up; the tolerance reaches the layer (a fixed point stopped
   after one iteration raises, a loose tolerance is honoured, an unreported or too large residual raises, the
   smearing class keeps its call); moved_links (226 links, the 104 c-dependent among them) holds every link the
   map changes; `FermionNEOREX.flow_map` on a mixed batch against `NEOREXProtocolWrapper._run_nf_block` (links,
   work) and w_R = -w_F; mutants (sign of log J: the work against the wrapper; forward map going down: the round
   trip).
5. Support: the buffer 3 on 8^4 (3 <= t <= 5, s = 3 only; t = 2 refused for the residual layer and accepted for
   the smearing one); the moved links are those of the smearing class; the 6^4 block holds the layer at margin
   2 and not at 3 (FermionNEOREX); 16^4 with the defect at t = s = 8: the cubic block of side b (4 .. 15) at
   margin m holds every moved link iff b >= 2 m + 2.
6. Driver: the --flow-inverse-* options (parse checks, CPU); CUDA only, --flow with a residual-class CNF field on
   the 8^4 pilot geometry (t = 4, corner 3: buffer 3 fits) with --flow-inverse-tol 1e-13: outputs, the inverse
   statistics in run_meta.json, margin 3 refused.
"""

import json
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

import test_fermions_neorex as N  # noqa: E402  (helpers; module attributes, its tests are not collected here)
import test_fermions_orex as T  # noqa: E402
from neoqcd.fermions._gauge import Defect, FlowPars, create_mask  # noqa: E402
from neoqcd.fermions._gauge_cnf import (NEOREXProtocolWrapper, build_cnf, neorex_checkpoint_state,  # noqa: E402
                                        save_cnf_checkpoint)
from neoqcd.fermions.action import QCDAction  # noqa: E402
from neoqcd.fermions.algebra import (algebra_basis, algebra_components, expi, project_hermitian_traceless,  # noqa: E402
                                     random_algebra)
from neoqcd.fermions.defect_block import DefectBlockDecomposition, defect_block_origin  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402
from neoqcd.fermions.neorex import DefectPatchFlow, FermionNEOREX, layer_action_change, main_module  # noqa: E402
from neoqcd.fermions.rex import bc_action_difference  # noqa: E402
# The residual map itself (the fermion package reaches it only through main_pt_obc.py's layer).
from neoqcd.smearing import ResidualNormalizingFlows  # noqa: E402
from neoqcd.utils import residual_patch_buffer  # noqa: E402

G2, ACTIVE = T.G2, N.ACTIVE
STRONG = dict(coeff=0.8, scale=0.15, seed=17)  # structure and Jacobian: an effective stout rho ~ dc x 0.3
WEAK = dict(coeff=0.4, scale=0.05, seed=29, d0=0.05)  # Jarzynski: rho ~ 0.01 per layer, Var W below 1


# ---- the 2D residual test layer ----------------------------------------------------------------------------
class ResidualTestFlow:
    """`ResidualNormalizingFlows` on the links of `moved` only (its dmask): coefficients lin, quad and the
    convolution weights eta from the hypernetwork of c, the generator scaled by the step dc + d0 (d0 = 0: the
    residual layer's semantics, the identity at dc = 0), exact log J, the inverse by the layer's fixed point at
    tol / max_iter (it raises when it does not converge). The last layer of the network starts at zero with the
    linear coefficients at `coeff`; every parameter is then moved by `scale` x randn (seeded)."""

    def __init__(self, moved, coeff=0.4, scale=0.05, seed=29, d0=0.0, n_pt=1, tol=1e-12, max_iter=100, geometry=G2):
        g = geometry
        # the 2D lattice is periodic, not a cropped patch: the buffer that dmasking asks of a patch is given here;
        # exactness holds as on a patch (the links of a masked update are zeroed before the convolution, and the
        # even extents keep the checkerboard consistent across the wrap)
        fp = FlowPars(D=g.D, T=g.T, L=g.L, N=g.N, mask=create_mask(g.D, g.T, g.L), protocol=[0.0], batch_size=1,
                      device="cpu", residual_parameterization="hyper", residual_n_pt=n_pt, residual_mask_mod=2,
                      residual_eta_mode="hyper" if n_pt else "static", residual_coeff_init=coeff,
                      hyper_hidden_dim=8, hyper_depth=1, hyper_time_embedding_dim=4,
                      patch_buffer=residual_patch_buffer(n_pt))
        self.mask = fp.mask
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.flow = ResidualNormalizingFlows(fp)
            with torch.no_grad():
                for p in self.flow.mlp.parameters():
                    p.add_(scale * torch.randn_like(p))
        self.flow.eval()
        self.dmask = moved.to(torch.int64).reshape((1,) + tuple(moved.shape) + (1, 1))
        self.moved_links = moved.clone()
        self.d0, self.tol, self.max_iter = float(d0), float(tol), int(max_iter)
        self.last_inverse_stats = None

    def _step(self, dc):
        return dc.to(torch.float64) + self.d0

    @torch.no_grad()
    def forward(self, U, c, dc):
        out, _, logJ = self.flow(U, self.mask, dmasking=True, dmask=self.dmask, beta=c, delta_beta=self._step(dc))
        return out, logJ

    @torch.no_grad()
    def inverse(self, U, c, dc):
        out, _, logJ = self.flow.inverse(U, self.mask, dmasking=True, dmask=self.dmask, beta=c,
                                         delta_beta=self._step(dc), tol=self.tol, max_iter=self.max_iter)
        self.last_inverse_stats = self.flow.last_inverse_stats
        return out, logJ


class FlippedLogJFlow:
    """Mutant: the map of `base` with the sign of its log J flipped, both ways."""

    def __init__(self, base):
        self.base, self.moved_links = base, base.moved_links

    def forward(self, U, c, dc):
        V, lnJ = self.base.forward(U, c, dc)
        return V, -lnJ

    def inverse(self, U, c, dc):
        V, lnJ = self.base.inverse(U, c, dc)
        return V, -lnJ


@torch.no_grad()
def fd_log_jacobian(fn, U, c, dc, links, eps=1e-5):
    """log |det| of the differential of U -> fn(U, c, dc)[0] on the links `links` ((n, 1 + D) long: direction,
    then site), one configuration U (1, D, ..., N, N), by central differences: the inputs exp(+-i eps T^a) U_l,
    the outputs in the coordinates tr(T^a H), H the hermitian traceless part of -i dU' U'^dag (left-trivialised
    coordinates at both ends: the Jacobian of the Haar measure). Only valid when the map changes no other link."""
    basis = algebra_basis(U.shape[-1], dtype=U.dtype, device=U.device)
    n, n_gen = links.shape[0], basis.shape[0]
    index = tuple(links.t())
    batch = []
    for k in range(n):
        site = tuple(int(i) for i in links[k])
        for a in range(n_gen):
            for sign in (1.0, -1.0):
                V = U[0].clone()
                V[site] = expi((sign * eps * basis[a]).unsqueeze(0))[0] @ V[site]
                batch.append(V)
    X = torch.stack(batch)
    B = X.shape[0]
    c, dc = (torch.as_tensor(v, dtype=torch.float64).reshape(1) for v in (c, dc))
    Y, _ = fn(X, c.expand(B).clone(), dc.expand(B).clone())
    Y0, lnJ = fn(U, c, dc)
    Y = Y.view((n, n_gen, 2) + tuple(Y.shape[1:]))
    out = Y[(slice(None), slice(None), slice(None)) + index]  # (n_in, gen, 2, n_out, N, N)
    dY = (out[:, :, 0] - out[:, :, 1]) / (2 * eps)
    M = -1j * dY @ Y0[(0,) + index].conj().transpose(-1, -2)  # (n_in, gen, n_out, N, N)
    coords = algebra_components(project_hermitian_traceless(M))  # (n_in, gen_in, n_out, gen_out)
    J = coords.permute(2, 3, 0, 1).reshape(n * n_gen, n * n_gen)
    return float(torch.linalg.slogdet(J)[1]), float(lnJ.reshape(-1)[0])


@torch.no_grad()
def round_trip_parts(neo, U, c0, c1):
    """The layer of a step c0 -> c1, then the one of the step back from its output: (max |V - U|,
    max |w_F + w_R|, max |log J_F + log J_R|, log J_F), w = jump + layer gauge change - log J."""
    Up, lnF = neo.flow_map(U, c0, c1)
    V, lnR = neo.flow_map(Up, c1, c0)
    wF = bc_action_difference(neo.qcd, U, c0, c1) + layer_action_change(neo.qcd, U, Up, c1) - lnF
    wR = bc_action_difference(neo.qcd, Up, c1, c0) + layer_action_change(neo.qcd, Up, V, c0) - lnR
    return (V - U).abs().max().item(), (wF + wR).abs().max().item(), (lnF + lnR).abs().max().item(), lnF


def flow_map_of(flow, qcd):
    """`FermionNEOREX.flow_map` of `flow` without the fermion machinery (4D: no Dirac operator is built)."""
    ns = types.SimpleNamespace(flow=flow, qcd=qcd)
    ns.flow_map = lambda U, a, b: FermionNEOREX.flow_map(ns, U, a, b)
    return ns


# ---- 1. the Jacobian ---------------------------------------------------------------------------------------------
class ResidualJacobianTest(unittest.TestCase):

    def test_log_j_against_finite_differences(self):
        flow = ResidualTestFlow(ACTIVE, **STRONG)
        U = T.smooth(1, 71, scale=0.6)
        links = ACTIVE.nonzero()
        lines, results = [], {}
        for name, f in (("code", flow), ("mutant: sign of log J", FlippedLogJFlow(flow))):
            fd, lnJ = fd_log_jacobian(f.forward, U, 0.3, 0.25, links)
            results[name] = (fd, lnJ)
            lines.append(("MUTATION " if name.startswith("mutant") else "") + f"{name}: log J {lnJ:.10f}, finite "
                         f"differences {fd:.10f}, difference {abs(fd - lnJ):.2e}")
        print("\n" + "\n".join(lines))
        fd, lnJ = results["code"]
        self.assertGreater(abs(lnJ), 1e-3, "\n".join(lines))
        self.assertLess(abs(fd - lnJ), 1e-6, "\n".join(lines))
        fd_m, lnJ_m = results["mutant: sign of log J"]
        self.assertGreater(abs(fd_m - lnJ_m), 1e-3, "mutant not caught\n" + "\n".join(lines))


# ---- 2. structure (2D) -------------------------------------------------------------------------------------------
class ResidualStructureTest(unittest.TestCase):

    def setUp(self):
        self.U0 = T.smooth(4, 61)
        self.cs = torch.tensor([0.0, 0.5, 1.0, 0.5], dtype=torch.float64)
        self.ct = torch.tensor([0.5, 1.0, 0.5, 0.0], dtype=torch.float64)

    def test_protocol_records_and_inactive_links(self):
        neo = N.make_neo(ResidualTestFlow(ACTIVE, **STRONG))
        U1, r = neo.protocol(self.U0, self.cs, self.ct, 4)  # two up, two down
        act = neo.blocks.active_links
        self.assertTrue(torch.equal(U1[:, ~act], self.U0[:, ~act]))
        self.assertFalse(torch.equal(U1[:, act], self.U0[:, act]))
        total = r["gauge"] + r["flow_gauge"] - r["lnJ"] + r["flow_pf"] + r["schur"]
        self.assertLess((r["work"] - total).abs().max().item(), 1e-12 * max(1.0, total.abs().max().item()))
        self.assertGreater(r["lnJ"].abs().min().item(), 1e-4)
        self.assertEqual(r["n_updates"], 3)
        self.assertEqual(neo.cost["flow_maps"], 4 * 4)
        self.assertEqual(neo.flow_term.stats["solves"], 4)
        print(f"\nresidual K = 4: lnJ {r['lnJ'].tolist()}, flow_gauge {r['flow_gauge'].tolist()}, "
              f"flow_pf {r['flow_pf'].tolist()}")

    def test_reverse_work_and_mutants(self):
        c0 = torch.tensor([0.3, 0.3, 0.8, 0.0], dtype=torch.float64)
        c1 = torch.tensor([0.55, 0.45, 0.6, 0.5], dtype=torch.float64)  # three up, one down
        base = ResidualTestFlow(ACTIVE, **STRONG)
        neo = N.make_neo(base)
        lines, results = [], {}
        for name, flow in (("code", base), ("mutant: forward map going down", N.NoInverseFlow(base)),
                           ("mutant: inverse at the upper point", N.WrongPointFlow(base))):
            neo.flow = flow
            dU, dw, dl, lnF = round_trip_parts(neo, self.U0, c0, c1)
            results[name] = (dU, dw, dl)
            if name == "code":
                stats = dict(base.last_inverse_stats)
            lines.append(("MUTATION " if name.startswith("mutant") else "") + f"round trip, {name}: max |V - U| "
                         f"{dU:.2e}, max |w_F + w_R| {dw:.2e}, max |lnJ_F + lnJ_R| {dl:.2e}; log J forward "
                         f"{lnF.tolist()}")
        neo.flow = base
        print("\n" + "\n".join(lines) + f"\nfixed point of the inverse (code): {stats}")
        dU, dw, dl = results["code"]
        self.assertLess(dU, 1e-10, "\n".join(lines))  # the fixed point at 1e-12
        self.assertLess(dw, 1e-9, "\n".join(lines))
        self.assertLess(dl, 1e-9, "\n".join(lines))
        self.assertLessEqual(stats["residual"], 1e-12)
        for name, (dU, dw, dl) in results.items():
            if name.startswith("mutant"):
                self.assertTrue(dU > 1e-6 or dw > 1e-6, f"{name} not caught\n" + "\n".join(lines))

    def test_inverse_stopped_early_raises(self):
        neo = N.make_neo(ResidualTestFlow(ACTIVE, max_iter=1, **STRONG))
        c0 = torch.full((4,), 0.6, dtype=torch.float64)
        c1 = torch.full((4,), 0.35, dtype=torch.float64)
        with torch.no_grad():
            neo.flow_map(self.U0, c1, c0)  # up: the forward map, no fixed point
            with self.assertRaisesRegex(RuntimeError, "did not converge"):
                neo.flow_map(self.U0, c0, c1)


# ---- 3. Jarzynski (2D) -------------------------------------------------------------------------------------------
class ResidualJarzynskiTest(unittest.TestCase):
    C0, K = 0.5, 4

    @staticmethod
    def _z(x, ref, chains):
        m, e = T.chain_mean_error(np.exp(-x) - np.exp(-ref), chains)
        return m, e, abs(m) / e

    def test_up_down_k1_closed(self):
        U0, chains = T.jarzynski_samples()
        B = U0.shape[0]
        c0 = torch.full((B,), self.C0, dtype=torch.float64)
        flow = ResidualTestFlow(ACTIVE, **WEAK)
        neo = N.make_neo(flow, protocol_seed=41, schur_seed=42, flow_seed=43)
        keys = ("work", "gauge", "flow_gauge", "lnJ", "flow_pf", "schur")
        lines, z, lnJ_var = [f"{B} samples at c = {self.C0}"], {}, {}
        for name, c1, K in (("up", 0.7, self.K), ("down", 0.3, self.K), ("one layer at K = 1, up", 0.7, 1)):
            ct = torch.full((B,), c1, dtype=torch.float64)
            W1 = bc_action_difference(neo.qcd, U0, c0, ct).numpy()
            ratio, ratio_err = T.chain_mean_error(np.exp(-W1), chains)
            neo.flow, neo.flow_at_k1 = flow, K == 1
            _, rec = neo.protocol(U0, c0, ct, K)
            r = {k: rec[k].cpu().numpy() for k in keys}
            m, e, z[name] = self._z(r["work"], W1, chains)
            lnJ_var[name] = r["lnJ"].var()
            lines.append(f"{name} ({self.C0} -> {c1}, K = {K}): Z({c1})/Z({self.C0}) from K = 1 "
                         f"{ratio:.4f}({ratio_err:.4f}); " + ", ".join(f"Var {k} {v.var():.4f}" for k, v in r.items())
                         + f"; <e^-W> - <e^-W1> = {m:.4f}({e:.4f}), {z[name]:.2f} sigma; last inverse residual "
                         f"{flow.last_inverse_stats['residual'] if flow.last_inverse_stats else None}")
            mm, em, zm = self._z(r["work"] + 2 * r["lnJ"], W1, chains)
            lines.append(f"MUTATION Jarzynski {name}, log J sign: {mm:.4f}({em:.4f}), {zm:.1f} sigma")
            if name == "down":
                neo.flow = N.NoInverseFlow(flow)
                _, rm = neo.protocol(U0, c0, ct, K)
                mm, em, zm = self._z(rm["work"].numpy(), W1, chains)
                lines.append(f"MUTATION Jarzynski down, forward map going down: {mm:.4f}({em:.4f}), {zm:.1f} sigma")
        neo.flow, neo.flow_at_k1 = flow, False
        _, rc = neo.protocol(U0, c0, c0, self.K)
        Wc = rc["work"].numpy()
        mc, ec = T.chain_mean_error(np.exp(-Wc), chains)
        lines.append(f"closed {self.C0} -> {self.C0}: <e^-W> = {mc:.4f}({ec:.4f}), "
                     f"{abs(mc - 1) / ec:.2f} sigma; <W> {Wc.mean():.4f} against Var W / 2 = {Wc.var() / 2:.4f}; "
                     f"Var lnJ {rc['lnJ'].numpy().var():.4f}, Var flow_pf {rc['flow_pf'].numpy().var():.4f}")
        print("\n" + "\n".join(lines))
        for name, value in z.items():
            self.assertLess(value, 4.0, f"{name}\n" + "\n".join(lines))
        self.assertLess(abs(mc - 1.0), 4 * ec, "\n".join(lines))
        for name, value in lnJ_var.items():
            self.assertGreater(value, 1e-4, f"{name}\n" + "\n".join(lines))
        self.assertGreater(rc["lnJ"].numpy().var(), 1e-4, "\n".join(lines))


# ---- 4. the 4D residual patch layer of main_pt_obc.py ---------------------------------------------------------------
G6 = Geometry(4, 6, 8, 3)
CONFIG_RES = dict(architecture="defect-hyper-residual", domain="defect", D=4, T=6, L=8, beta=6.0, defect_size=2,
                  time_slice=3, space_slice=3, parameter_min=0.0, parameter_max=1.0, batch_size=2, hidden_dim=8,
                  depth=1, rho_init=1e-3, residual_n_pt=1, residual_mask_mod=2, residual_mode="class",
                  residual_eta_mode="hyper", orsteps=0)
NET_RES = ["--nf-layer-type", "residual", "--residual-mode", "class", "--residual-n-pt", "1", "--residual-eta-mode",
           "hyper", "--hyper-hidden-dim", "8", "--hyper-depth", "1"]
FLAGS_RES = ["--D", "4", "--T", "6", "--L", "8", "--N", "3", "--defect-size", "2", "--time-slice", "3",
             "--space-slice", "3", "--beta", "6", "--parameter-min", "0", "--parameter-max", "1", *NET_RES]


def write_residual_cnf_field(path, config, seed=11, scale=0.05):
    """A defect-hyper-residual CNF field with its network moved away from the initialisation, saved at epoch 3."""
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        field, _, _ = build_cnf(config)
        with torch.no_grad():
            for p in field.residual.mlp.parameters():
                p.add_(scale * torch.randn_like(p))
    save_cnf_checkpoint(path, field, config, epoch=3)


class ResidualAdapterTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.cnf = root / "cnf.pt"
        write_residual_cnf_field(cls.cnf, CONFIG_RES)
        converter = main_module("convert_cnf_to_smearing_flow")
        cls.neorex_file = converter.convert("neorex", cls.cnf, root / "flow.pt", ["--neorex-protocol-steps", "1",
                                                                                   *FLAGS_RES])
        cls.from_cnf = DefectPatchFlow(FLAGS_RES, "cpu", checkpoint=cls.cnf)
        cls.from_file = DefectPatchFlow(FLAGS_RES, "cpu", checkpoint=cls.neorex_file)
        cls.U = expi(0.4 * random_algebra(G6.link_shape(4), torch.Generator().manual_seed(5)))
        cls.dmask = Defect(4, 6, 8, 2, 3, 3).create_defect_mask().to(torch.double)
        cls.qcd = QCDAction(G6, "bc", beta=6.0, kappa=0.12, bc=1.0, defect_mask=cls.dmask)
        cls.c = torch.tensor([0.1, 0.3, 0.5, 0.9], dtype=torch.float64)
        cls.dc = torch.tensor([0.1, 0.05, 0.2, 0.1], dtype=torch.float64)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _reference_layer(self):
        """The layer as main_pt_obc.py main() builds it, loaded as NEOREX.load_flow loads the file."""
        runner = main_module("main_pt_obc")
        with mock.patch.object(sys, "argv", ["main_pt_obc", "--neorex-protocol-steps", "1", *FLAGS_RES]):
            args = runner.parse_args()
        defect = runner.Defect(D=4, T=6, L=8, dsize=2, time_slice=3, space_slice=3)
        pars = runner._build_neorex_flow_pars(args, torch.device("cpu"), runner.create_mask(4, 6, 8), defect)
        layer = runner.ResidualDefectSNFProtocolLayer(pars)
        payload = torch.load(self.neorex_file, map_location="cpu", weights_only=True)
        state = neorex_checkpoint_state(payload, layer.smearing_jacobian_version, layer.checkpoint_semantics)
        NEOREXProtocolWrapper(layer, None, 1).load_state_dict(state)
        return layer

    def test_equals_main_pt_obc_residual_layer(self):
        ref = self._reference_layer()
        self.assertEqual((self.from_cnf.kind, self.from_cnf.buffer), ("residual", 3))
        with torch.no_grad():
            Ur, lr = ref(self.U, self.c, self.dc)
            for flow in (self.from_cnf, self.from_file):
                Ua, la = flow.forward(self.U, self.c, self.dc)
                self.assertTrue(torch.equal(Ua, Ur) and torch.equal(la, lr))
            Vr, mr = ref.inverse(Ur, self.c, self.dc)
            Va, ma = self.from_cnf.inverse(Ur, self.c, self.dc)
        self.assertTrue(torch.equal(Va, Vr) and torch.equal(ma, mr))
        self.assertLess((Va - self.U).abs().max().item(), 1e-10)  # inverse(forward): the fixed point at 1e-12
        self.assertLess((ma + la).abs().max().item(), 1e-10)  # log J down = -log J up
        self.assertGreater(lr.abs().min().item(), 1e-8)
        self.assertLessEqual(self.from_cnf.last_inverse_residual, 1e-12)
        self.assertEqual((self.from_cnf.source["kind"], self.from_cnf.source["epoch"]), ("cnf", 3))
        self.assertEqual((self.from_cnf.source["residual_mode"], self.from_cnf.source["residual_n_pt"]), ("class", 1))
        self.assertEqual((self.from_file.source["kind"], self.from_file.source["epoch"]), ("neorex_flow", 3))
        desc = self.from_cnf.describe()
        self.assertEqual(desc["residual"], {"n_pt": 1, "mode": "class", "eta_mode": "hyper", "mask_mod": 2})
        print(f"\n4D residual layer: log J {lr.tolist()}, inverse residual {self.from_cnf.last_inverse_residual:.1e} "
              f"after at most {self.from_cnf.last_inverse_iterations} iterations")

    def test_inverse_tolerance(self):
        with torch.no_grad():
            Up, _ = self.from_file.forward(self.U, self.c, self.dc)
        early = DefectPatchFlow(FLAGS_RES, "cpu", checkpoint=self.neorex_file, inverse_max_iter=1)
        with self.assertRaisesRegex(RuntimeError, "did not reach"):
            with torch.no_grad():
                early.inverse(Up, self.c, self.dc)
        loose = DefectPatchFlow(FLAGS_RES, "cpu", checkpoint=self.neorex_file, inverse_tol=1e-6)
        with torch.no_grad():
            V, _ = loose.inverse(Up, self.c, self.dc)
        self.assertLessEqual(loose.last_inverse_residual, 1e-6)
        self.assertLess((V - self.U).abs().max().item(), 1e-4)
        self.assertEqual((loose.describe()["inverse_tol"], loose.inverse_stats()["calls"]), (1e-6, 1))
        # the adapter's own checks: a layer that reports no residual, or one above the tolerance
        flow = self.from_file

        def silent(U, c, dc, **kw):
            return U.clone(), torch.zeros(U.shape[0], dtype=torch.float64)

        def loud(U, c, dc, **kw):
            flow.layer.layer.last_inverse_stats = {"residual": 1e-9, "iterations": [100]}
            return U.clone(), torch.zeros(U.shape[0], dtype=torch.float64)

        for fake, message in ((silent, "no fixed-point residual"), (loud, "above inverse_tol")):
            with mock.patch.object(flow.layer, "inverse", side_effect=fake) as spy:
                with self.assertRaisesRegex(RuntimeError, message):
                    flow.inverse(Up, self.c, self.dc)
            self.assertEqual(spy.call_args.kwargs, {"tol": 1e-12, "max_iter": 100})
        with self.assertRaises(ValueError):
            DefectPatchFlow(FLAGS_RES, "cpu", inverse_tol=0.0)
        with self.assertRaises(ValueError):
            DefectPatchFlow(FLAGS_RES, "cpu", inverse_max_iter=0)

    def test_moved_links(self):
        from measure_orex_schur_fermions import c_dependent_links
        moved = self.from_file.moved_links
        self.assertEqual(int(moved.sum()), 226)
        clinks = c_dependent_links(self.dmask, 4).cpu()
        self.assertEqual(int((clinks & ~moved).sum()), 0)
        with torch.no_grad():
            Ua, _ = self.from_file.forward(self.U, self.c, torch.full_like(self.c, 0.2))
        changed = (Ua != self.U).reshape(Ua.shape[:-2] + (-1,)).any(-1)  # (B, D) + lattice
        self.assertFalse(bool((changed & ~moved).any()))
        self.assertGreater(int(changed.any(0).sum()), 0)
        print(f"\nresidual class: moved links {int(moved.sum())} ({int(clinks.sum())} c-dependent among them), changed "
              f"{int(changed.any(0).sum())} ({int((changed.any(0) & clinks).sum())} of them c-dependent)")

    def test_mixed_batch_against_wrapper_and_mutants(self):
        wrapper = NEOREXProtocolWrapper(self.from_file.layer, N.GaugeTheory(self.qcd), 1)
        c0 = torch.tensor([0.2, 0.2, 0.6, 0.6], dtype=torch.float64)
        c1 = torch.tensor([0.45, 0.3, 0.35, 0.5], dtype=torch.float64)
        with torch.no_grad():
            x_next, dwork = wrapper._run_nf_block(self.U, c0, c1)
        dwork = dwork.to(torch.float64)
        lines, works = [], {}
        for name, flow in (("code", self.from_file), ("mutant: sign of log J", FlippedLogJFlow(self.from_file))):
            with torch.no_grad():
                Un, lnJ = FermionNEOREX.flow_map(types.SimpleNamespace(flow=flow), self.U, c0, c1)
            dW = bc_action_difference(self.qcd, self.U, c0, c1) + layer_action_change(self.qcd, self.U, Un, c1) - lnJ
            works[name] = ((x_next - Un).abs().max().item(), (dwork - dW).abs().max().item())
            lines.append(("MUTATION " if name.startswith("mutant") else "") + f"mixed batch, {name}: links against "
                         f"the wrapper {works[name][0]:.1e}, work {works[name][1]:.1e}")
        for name, flow in (("code", self.from_file),
                           ("mutant: forward map going down", N.NoInverseFlow(self.from_file))):
            dU, dw, dl, _ = round_trip_parts(flow_map_of(flow, self.qcd), self.U, c0, c1)
            works["round trip " + name] = (dU, dw, dl)
            lines.append(("MUTATION " if name.startswith("mutant") else "") + f"round trip, {name}: max |V - U| "
                         f"{dU:.1e}, max |w_F + w_R| {dw:.1e}, max |lnJ_F + lnJ_R| {dl:.1e}")
        print("\n" + "\n".join(lines))
        # the wrapper maps the whole batch both ways and picks: the inverse's fixed point can stop elsewhere
        self.assertLess(works["code"][0], 1e-10, "\n".join(lines))
        self.assertLess(works["code"][1], 1e-8, "\n".join(lines))
        self.assertGreater(works["mutant: sign of log J"][1], 1e-6, "mutant not caught\n" + "\n".join(lines))
        dU, dw, dl = works["round trip code"]
        self.assertLess(dU, 1e-10, "\n".join(lines))
        self.assertLess(dw, 1e-8, "\n".join(lines))
        self.assertLess(dl, 1e-9, "\n".join(lines))
        dU, dw, _ = works["round trip mutant: forward map going down"]
        self.assertTrue(dU > 1e-6 or dw > 1e-6, "mutant not caught\n" + "\n".join(lines))


# ---- 5. support -----------------------------------------------------------------------------------------------
def flags_res(T_, L_, t, s):
    return ["--D", "4", "--T", str(T_), "--L", str(L_), "--N", "3", "--defect-size", "2", "--time-slice", str(t),
            "--space-slice", str(s), "--beta", "5.6", "--parameter-min", "0", "--parameter-max", "1", *NET_RES]


class ResidualSupportTest(unittest.TestCase):

    def test_patch_buffer_three(self):
        for t, s in ((2, 3), (6, 3), (4, 2), (4, 4)):
            with self.assertRaises(ValueError, msg=f"t={t} s={s}"):
                DefectPatchFlow(flags_res(8, 8, t, s))
        for t in (3, 5):
            self.assertEqual(DefectPatchFlow(flags_res(8, 8, t, 3)).buffer, 3)
        self.assertEqual(DefectPatchFlow(N.flags8(2, 3)).buffer, 2)  # the smearing layer fits at t = 2

    def test_pilot_geometry_and_smearing_support(self):
        res, smear = DefectPatchFlow(flags_res(8, 8, 4, 3)), DefectPatchFlow(N.flags8(4, 3))
        self.assertTrue(torch.equal(res.moved_links, smear.moved_links))
        self.assertEqual(int(res.moved_links.sum()), 226)
        g8 = Geometry(4, 8, 8, 3)
        dmask8 = Defect(4, 8, 8, 2, 4, 3).create_defect_mask().to(torch.double)
        res.check(g8, dmask8)
        origin = defect_block_origin(dmask8, 6)
        blocks = {m: DefectBlockDecomposition(g8, 6, origin=origin, margin=m) for m in (2, 3)}
        kw = dict(flow=res, protocol_steps=4, option=1, n_chains=1)
        FermionNEOREX(g8, 5.6, 0.153, dmask8, (0.9, 1.0), blocks[2], **kw)
        with self.assertRaises(ValueError):
            FermionNEOREX(g8, 5.6, 0.153, dmask8, (0.9, 1.0), blocks[3], **kw)
        # the smearing class: its call to the layer's inverse is unchanged (no arguments) unless a tolerance is given
        U8 = expi(0.3 * random_algebra(g8.link_shape(1), torch.Generator().manual_seed(9)))
        c, dc = torch.tensor([0.4], dtype=torch.float64), torch.tensor([0.1], dtype=torch.float64)
        for flow, kwargs in ((smear, {}), (DefectPatchFlow(N.flags8(4, 3), inverse_tol=1e-11),
                                           {"tol": 1e-11, "max_iter": 100})):
            with mock.patch.object(flow.layer, "inverse", wraps=flow.layer.inverse) as spy:
                with torch.no_grad():
                    flow.inverse(U8, c, dc)
            self.assertEqual(spy.call_args.kwargs, kwargs)

    def test_blocks_at_16(self):
        flow = DefectPatchFlow(flags_res(16, 16, 8, 8))
        g16 = Geometry(4, 16, 16, 3)
        dmask16 = Defect(4, 16, 16, 2, 8, 8).create_defect_mask().to(torch.double)
        flow.check(g16, dmask16)
        moved = flow.moved_links
        self.assertEqual(int(moved.sum()), 226)
        largest = {}
        # o---o---o
        # |   |   |    cubic blocks of side b around the defect, margin m
        # o---o---o
        for b in range(4, 16):
            origin = defect_block_origin(dmask16, b)
            for m in range(1, b // 2 + 1):
                active = DefectBlockDecomposition(g16, b, origin=origin, margin=m).active_links
                holds = not bool((moved & ~active).any())
                self.assertEqual(holds, b >= 2 * m + 2, f"block {b}, margin {m}")
                if holds:
                    largest[b] = m
        print(f"\n16^4, L_d = 2, defect at t = s = 8: largest margin holding the 226 layer links, by block side: "
              f"{largest}")


# ---- 6. the driver -----------------------------------------------------------------------------------------------
FLOW_FLAGS_RES = ("--flow-flags=--nf-layer-type residual --residual-mode class --residual-n-pt 1 --residual-eta-mode "
                  "hyper --hyper-hidden-dim 8 --hyper-depth 1")
ARGS_RES = [a for a in N.MainDriverTest.ARGS if not a.startswith("--flow-flags=")] + [FLOW_FLAGS_RES]


class ResidualDriverOptionsTest(unittest.TestCase):

    def test_parse(self):
        main = N._load("main_orex_fermions")
        base = ARGS_RES + ["--margin", "2"]
        args = main.parse_args(base + ["--flow", "f.pt", "--flow-inverse-tol", "1e-10", "--flow-inverse-max-iter",
                                       "50"])
        self.assertEqual((args.flow_inverse_tol, args.flow_inverse_max_iter), (1e-10, 50))
        args = main.parse_args(base + ["--flow", "f.pt"])
        self.assertEqual((args.flow_inverse_tol, args.flow_inverse_max_iter), (None, None))
        for extra in (["--flow-inverse-tol", "1e-10"], ["--flow", "f.pt", "--flow-inverse-tol", "0"],
                      ["--flow", "f.pt", "--flow-inverse-max-iter", "0"]):
            with self.assertRaises(SystemExit, msg=str(extra)):
                main.parse_args(base + extra)


@unittest.skipUnless(torch.cuda.is_available(), "the 4D driver run needs a GPU")
class ResidualDriverTest(unittest.TestCase):

    def test_residual_flow_run(self):
        main = N._load("main_orex_fermions")
        with tempfile.TemporaryDirectory() as tmp:
            cnf = Path(tmp) / "cnf.pt"
            write_residual_cnf_field(cnf, dict(CONFIG_RES, T=8, L=8, beta=5.6, time_slice=4, space_slice=3))
            args = ARGS_RES + ["--flow", str(cnf), "--flow-inverse-tol", "1e-13"]
            out = Path(tmp) / "run"
            main.main(args + ["--margin", "2", "--out", str(out)])
            meta = json.loads((out / "run_meta.json").read_text())
            self.assertTrue(meta["finished"])
            self.assertEqual(meta["algorithm"], "neorex_fermions_option1")
            flow = meta["run"]["flow"]
            self.assertEqual(flow["moved_links"], 226)
            layer = flow["flow"]
            self.assertEqual((layer["kind"], layer["patch_buffer"], layer["inverse_tol"]), ("residual", 3, 1e-13))
            self.assertEqual((layer["source"]["kind"], layer["source"]["epoch"]), ("cnf", 3))
            inv = meta["flow_inverse"]
            self.assertGreater(inv["calls"], 0)
            self.assertLessEqual(inv["max_residual"], 1e-13)
            a = np.load(out / "attempts.npz")
            k1 = a["n_step"] == 1
            self.assertTrue(np.any(~k1))
            for key in main.FLOW_ATTEMPT_KEYS:
                self.assertTrue(np.all(a[key][k1] == 0), key)
            self.assertTrue(np.all(a["lnJ"][~k1] != 0))
            total = a["gauge"] + a["flow_gauge"] - a["lnJ"] + a["flow_pf"] + a["schur"]
            np.testing.assert_allclose(a["work"], total, rtol=0, atol=1e-9)
            with self.assertRaises(ValueError):
                main.main(args + ["--margin", "3", "--out", str(Path(tmp) / "m3")])
            print(f"\nresidual driver: {a['work'].size} attempts, Var lnJ (K = 2) {a['lnJ'][~k1].var():.3e}, "
                  f"Var flow_pf {a['flow_pf'][~k1].var():.3e}; inverse {inv}")


if __name__ == "__main__":
    unittest.main()
