"""Tests of the difference form of the O-REX Schur actions (`FastSchurTwoFlavour(difference=True)`,
`FermionOREX(schur_difference=True)`, main_orex_fermions.py --schur-difference; doc/fermions.md 5j,
"Schur solves").

The identity: for links U' that differ from the refresh links U only on links inside Lambda,
    |R(U')^-1 R(U) eta|^2 = |eta + P D(U')^-1 (D(U') - D(U)) y|^2,    y = D_Lambda(U)^-1 D_d eta,
so the difference form must give the default path's number for the same eta, to the solver tolerance.

CPU, complex128, SU(3), the blocks and helpers of test_fermions_orex_sublattice (2D 8 x 8 and 4D 8 x 6^3).
1. The term against the default `FastSchurTwoFlavour` on the same draw (double and mixed precision, the
   fused loop kernel): the same eta^dag eta, S(U) = eta^dag eta bitwise with no solve, S(U') equal to the
   default to 1e-8 (relative) after a move of the active links, after a move of every link inside Lambda
   (the identity does not need the margin), and with some configurations not moved (those keep
   eta^dag eta bitwise and are not solved: the batch of the moved ones only); one solve in the refresh
   instead of two. A moved cut link or rest link raises (the identity needs them fixed: this is also the
   mutant check of the precondition), and so does the force.
2. Protocols (`FermionOREX`, K = 3, options 1 and 2, 2D and 4D): the sub path with the difference form and
   the D_Lambda solve on the sub-lattice, and the full path with the difference form, against the full
   default path: works to 1e-8, the same block and Schur decisions, end links, generator states, the
   inactive links bitwise, fewer Schur solves.
3. The driver: --schur-difference (full and sub) reproduces the attempts of the default run (both options).
4. CUDA (skipped without a GPU): 8^4, 6^4 block at margin 2, fused cuda hop in mixed precision, every
   exact option on and the difference form, against the full default path.
The dense checks (W_Schur against the dense R, Jarzynski, the option-2 step with its mutants and the
distribution) run with the difference form in test_fermions_orex (*DifferenceTest classes).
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
for _p in (ROOT / "src", ROOT / "main", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from neoqcd.fermions.algebra import expi, random_algebra  # noqa: E402
from neoqcd.fermions.defect_block import DefectBlockDecomposition, defect_block_origin  # noqa: E402
from neoqcd.fermions.fast_ddhmc import FastSchurTwoFlavour  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402
from neoqcd.fermions.orex import FermionOREX  # noqa: E402
import test.test_fermions_orex_sublattice as SL  # noqa: E402

KAPPA = SL.KAPPA


def move(U, mask, seed, eps=0.3):
    """U with the links of `mask` ((D,) + lattice bool) multiplied by exp(i eps X), X random."""
    X = random_algebra(U.shape, torch.Generator().manual_seed(seed)).to(U.device)
    m = mask.view((1,) + tuple(mask.shape) + (1, 1)).to(U.device)
    return torch.where(m, expi(eps * X) @ U, U)


def inside_links(blocks):
    return blocks.inblock_links & blocks.black.unsqueeze(0)


# ---- 1. the term ---------------------------------------------------------------------------------------------
class TermTest(unittest.TestCase):

    def _pair(self, blocks, **kw):
        common = dict(solver_tol=1e-11, action_tol=1e-11, **kw)
        return FastSchurTwoFlavour(KAPPA, blocks, **common), FastSchurTwoFlavour(KAPPA, blocks, difference=True, **common)

    def _check(self, name, tol=1e-8, **kw):
        blocks = SL.blocks_of(name)
        U = SL.links(blocks.geometry, 3, 71, scale=0.35)
        moves = {"active": move(U, blocks.active_links, 72),
                 "inside": move(U, inside_links(blocks), 73)}
        partial = torch.tensor([True, False, True])
        moves["partial"] = torch.where(partial.view(3, *([1] * (U.dim() - 1))), moves["active"], U)
        ref, diff = self._pair(blocks, **kw)
        ref.refresh(U, torch.Generator().manual_seed(4))
        diff.refresh(U, torch.Generator().manual_seed(4))
        self.assertTrue(torch.equal(ref._refresh_action, diff._refresh_action))  # the same draw
        self.assertEqual((ref.stats["solves"], diff.stats["solves"]), (2, 1))  # no D_rest solve
        self.assertIsNone(diff.phi)
        S0 = diff._refresh_action
        self.assertTrue(torch.equal(diff.action(U), S0))  # nothing moved: eta^dag eta, bitwise
        self.assertEqual(diff.stats["solves"], 1)
        out = {}
        for key, U2 in moves.items():
            n0, m0 = diff.stats["solves"], diff.stats["sample_solves"]
            per0 = diff.stats["cg_iterations_per_sample"].clone()
            S_ref, S_diff = ref.action(U2), diff.action(U2)
            out[key] = SL.rel(S_diff, S_ref)
            self.assertEqual(diff.stats["solves"] - n0, 1, key)  # one full solve per action
            solved = diff.stats["sample_solves"] - m0
            # per-sample counters in batch indices, accumulated also after a subset solve (review 02#4)
            last = diff.stats["last_iterations"]
            self.assertEqual(tuple(last.shape), (3,), key)
            self.assertEqual(tuple(diff.stats["last_residual"].shape), (3,), key)
            self.assertTrue(torch.equal(diff.stats["cg_iterations_per_sample"], per0 + last), key)
            if key == "partial":
                self.assertEqual(solved, 2)  # the moved configurations only
                self.assertTrue(torch.equal(S_diff[~partial], S0[~partial]))
                self.assertEqual(last[~partial].tolist(), [0])
                self.assertTrue(bool((last[partial] > 0).all()))
            else:
                self.assertEqual(solved, 3)
            self.assertLess(out[key], tol, (name, key, kw))
        line = (f"\n{name} {kw}: S(U') - eta^2 (default) {np.round((S_ref - S0).numpy(), 5).tolist()}; |S_diff - S_ref| / "
                f"|S_ref|: " + ", ".join(f"{k} {v:.1e}" for k, v in out.items())
                + f"; solves default {ref.stats['solves']}, difference {diff.stats['solves']}; CG iterations "
                f"default {ref.stats['cg_iterations']}, difference {diff.stats['cg_iterations']}")
        print(line)
        # the precondition: a moved cut link or rest link raises; no force
        for mask in (blocks.cut_links, blocks.inblock_links & blocks.white.unsqueeze(0)):
            with self.assertRaises(ValueError):
                diff.action(move(moves["active"], mask, 74))
        with self.assertRaises(RuntimeError):
            diff.force(U)

    def test_double(self):
        for name in ("wrap", "odd_ext", "4d"):
            self._check(name)

    def test_mixed(self):
        self._check("wrap", precision="mixed")
        self._check("4d_span", precision="mixed")

    def test_fused_loop_kernel(self):
        self._check("wrap", kernel="loop")
        self._check("4d", kernel="loop", precision="mixed")


# ---- 2. protocols ---------------------------------------------------------------------------------------------
DIFF_SUB = {"schur_difference": True, "schur_lambda_sub": True}


def full_pair(name, option, B=4, **kw):
    """Full default path against the full path with the difference form: (records, the two runs)."""
    g, dm, b, margin, beta, kappa = SL.PROTO[name]
    out = []
    for extra in ({}, {"schur_difference": True}):
        blocks = DefectBlockDecomposition(g, b, origin=defect_block_origin(dm, b), margin=margin)
        args = dict(protocol_steps=3, option=option, block_tau=0.5, block_md_steps=2, block_gauge_substeps=2,
                    block_tol=1e-12, schur_tol=1e-12, protocol_seed=7, schur_seed=8, n_chains=1, tau=1.0,
                    n_steps=2, n_gauge_substeps=2, swap_parity="alternating", **kw, **extra)
        out.append(FermionOREX(g, beta, kappa, dm, (0.0, 0.5, 1.0), blocks, **args))
    U0 = SL.links(g, B, 61, scale=0.3)
    cs = torch.tensor([0.0, 0.5, 1.0, 0.5] * (B // 4), dtype=torch.float64)
    ct = torch.tensor([0.5, 1.0, 0.5, 0.0] * (B // 4), dtype=torch.float64)
    return [o.protocol(U0, cs, ct, 3) for o in out], out


class ProtocolTest(unittest.TestCase):

    def _fewer(self, of, od, option):
        line = (f"Schur solves (batched, configurations) default {of.schur.stats['solves']}, "
                f"{of.cost['schur_replica_solves']}; difference {od.schur.stats['solves']}, {od.cost['schur_replica_solves']}")
        print(line)
        self.assertLess(od.schur.stats["solves"], of.schur.stats["solves"], line)
        self.assertLess(od.cost["schur_replica_solves"], of.cost["schur_replica_solves"], line)
        if option == 1:  # refresh: y (and z); one action (none if no configuration moved)
            self.assertEqual(of.schur.stats["solves"], 3, line)
            self.assertLessEqual(od.schur.stats["solves"], 2, line)

    def test_sub(self):
        for name, option in (("2d", 1), ("2d", 2), ("2d_halo", 2), ("4d", 1), ("4d", 2)):
            _, _, (of, od) = SL.check_protocol(self, name, option, sub_kw=DIFF_SUB)
            self._fewer(of, od, option)

    def test_full(self):
        for name, option in (("2d", 1), ("2d", 2), ("4d", 2)):
            ((Uf, rf), (Ud, rd)), (of, od) = full_pair(name, option)
            dW = (rd["work"] - rf["work"]).abs().max().item()
            print(f"\nfull {name} option {option}: |W_diff - W| {dW:.2e}, |U_end| {(Ud - Uf).abs().max().item():.2e}")
            self.assertLess(dW, 1e-8)
            self.assertLess((Ud - Uf).abs().max().item(), 1e-8)
            for key in ("block_accepted", "schur_accepted"):
                self.assertTrue(torch.equal(rf[key], rd[key]), key)
            for gen in ("protocol_generator", "schur_generator"):
                self.assertTrue(torch.equal(getattr(of, gen).get_state(), getattr(od, gen).get_state()), gen)
            self._fewer(of, od, option)


# ---- 3. the driver --------------------------------------------------------------------------------------------
def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "main" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DriverTest(unittest.TestCase):

    def test_difference_reproduces_default(self):
        main = _load("main_orex_fermions")
        runs = {"full": [], "full_diff": ["--schur-difference"],
                "sub_diff": ["--orex-block-lattice", "sub", "--schur-lambda-sub", "--schur-difference"]}
        #    (o<
        #    //\     three runs, one set of attempts
        #    V_/_
        with tempfile.TemporaryDirectory() as tmp:
            for option in (1, 2):
                res = {}
                for name, extra in runs.items():
                    out = Path(tmp) / f"{name}_o{option}"
                    main.main(SL.DriverTest.ARGS + ["--option", str(option), "--out", str(out)] + extra)
                    res[name] = (np.load(out / "attempts.npz"), json.loads((out / "run_meta.json").read_text()))
                a = res["full"][0]
                for name in ("full_diff", "sub_diff"):
                    b, meta = res[name]
                    self.assertTrue(meta["parameters"]["schur_difference"])
                    self.assertLess(np.abs(a["work"] - b["work"]).max(), 1e-8, name)
                    for k in ("accepted", "block_accepted", "schur_accepted"):
                        self.assertTrue(np.array_equal(a[k], b[k]), (name, k))
                    print(f"\ndriver option {option} {name}: {a['work'].size} protocol replicas, |W - W_default| "
                          f"{np.abs(a['work'] - b['work']).max():.2e}, accepted {int(a['accepted'].sum())} (identical)")


# ---- 4. CUDA ----------------------------------------------------------------------------------------------------
@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class CudaTest(unittest.TestCase):
    """8^4, 6^4 block at margin 2, fused cuda hop, mixed precision: the sub path with every exact option and the
    difference form against the full default path (as test_fermions_orex_sublattice.CudaTest)."""

    def setUp(self):
        g = Geometry(4, 8, 8, 3)
        SL.PROTO["8^4"] = (g, SL.time_link_defect(g, 0, [(0, 0, 0), (1, 0, 0)]), (6, 6, 6, 6), 2, 5.6, 0.153)

    def tearDown(self):
        SL.PROTO.pop("8^4", None)

    def test_8x4_all_exact_options_and_difference(self):
        opts = {"orex_md_kernels": "all", "schur_lambda_sub": True, "block_action_guess": True,
                "schur_difference": True}
        for option in (1, 2):
            _, _, (of, od) = SL.check_protocol(self, "8^4", option, B=8, tol=1e-6, device=torch.device("cuda"),
                                               orex_kernel="cuda", orex_precision="mixed", block_tol=1e-10,
                                               schur_tol=1e-10, sub_kw=opts)
            self.assertLess(od.schur.stats["solves"], of.schur.stats["solves"])


if __name__ == "__main__":
    unittest.main()
