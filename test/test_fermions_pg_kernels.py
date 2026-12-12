"""The opt-in fast sampler of the PG trainers: `FermionCNFREXTrainer(..., fast=True, kernel=...,
md_kernels=...)` (the fused kernels of the O-REX driver, `fused_hmc.FusedHMC`) and
main/main_pg_fermions.py --kernel / --md-kernels.

- dispatch: the fused-kernel terms are PG terms of kind "wilson_fast" (exact type; a generic fast
  subclass is still refused, test_fermions_pg_fast.py);
- the loss at equal links and phi (kernel "loop": no build): the joint and the quenched loss, xi,
  S_pf and the parameter gradients with the fused term equal those with the --fast term bitwise;
- the sampler (host build "cpu", skipped when it cannot be built; CUDA twin on a GPU): from the same
  Haar start and seed, a trainer with every MD kernel follows the --fast trainer and the reference
  trainer: the same HMC accept and swap decisions, dH to 1e-8, links to 1e-10, losses to 1e-6
  (relative); with force solves from zero at a loose tolerance (the production setting) the same
  against the --fast trainer with the same settings, to that tolerance;
- resume: a kernel trainer resumed from a checkpoint round trip repeats the uninterrupted run
  bitwise (metrics, field, links), host build and CUDA;
- the driver: --kernel cpu --md-kernels all --force-guess zero --force-tol trains, records the request
  and its resolution (config.json, run_info.json), resumes bitwise, refuses a resume without --kernel
  or with another force tolerance, and refuses --kernel with --phase evaluate.
"""

import copy
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from neoqcd.fermions import fused as F
from neoqcd.fermions import fused_hmc as M
from neoqcd.fermions._gauge import SUN_haar
from neoqcd.fermions._gauge_cnf import load_cnf_checkpoint
from neoqcd.fermions.action import ParametricFusedTwoFlavourWilson, QCDAction
from neoqcd.fermions.pg import (
    fermion_path_gradient_loss,
    loss_actions,
    pg_fermion_kind,
    quenched_path_gradient_loss,
)
from neoqcd.fermions.rex import FermionREXTarget
from test.test_fermions_pg_loss import small_field
from test.test_fermions_pg_training import G2, comparable, line_defect, make_field, roundtrip, single_trainer

ROOT = Path(__file__).resolve().parents[1]
CPU_KERNELS = dict(fast=True, precision="double", kernel="cpu", strict=True, md_kernels="all", md_target="cpu",
                   md_strict=True)
LOOSE = dict(force_guess="zero", force_tol=1e-6)  # force solves from zero at their own tolerance (production)
CHAIN_KEYS = ("losses_by_rung", "pinn_fermion_by_rung", "spf_per_component_by_rung", "plaquette_by_rung")

_SAVED_CACHE = None
_TMP = None


def setUpModule():
    global _SAVED_CACHE, _TMP
    _SAVED_CACHE = os.environ.get("NEOQCD_KERNEL_CACHE")
    if _SAVED_CACHE is None:
        _TMP = tempfile.TemporaryDirectory(prefix="neoqcd_pg_kernels_")
        os.environ["NEOQCD_KERNEL_CACHE"] = _TMP.name


def tearDownModule():
    if _SAVED_CACHE is None:
        os.environ.pop("NEOQCD_KERNEL_CACHE", None)
        _TMP.cleanup()


def _unavailable(target):
    """None when the hop and MD kernels of `target` can be used, else the reason."""
    for ok, why in (F.backend_status(target), M.md_backend_status(target)):
        if not ok:
            return why
    return None


def cuda_kernels(device):
    return dict(CPU_KERNELS, kernel="cuda", md_target="cuda", device=device)


def run_trainer(steps=3, seed=6, device="cpu", spy=None, **kw):
    """A trainer (2D 4 x 4, 3 rungs x 2 chains, Haar start) after one thermalisation trajectory and
    `steps` epochs; (trainer, metrics). `spy` collects the integrators built by the target."""
    field = make_field(4).to(device)
    trainer = single_trainer(field, seed=seed, device=device, **kw)
    original = FermionREXTarget.hmc

    def hmc(target):
        h = original(target)
        if spy is not None:
            spy.append(h)
        return h
    #   [:·:]
    with mock.patch.object(FermionREXTarget, "hmc", hmc):
        trainer.thermalize(1)
        metrics = [trainer.step() for _ in range(steps)]
    return trainer, metrics


class DispatchAndLossTest(unittest.TestCase):
    """The fused-kernel terms are PG terms; their loss is the --fast loss bitwise (no build needed)."""

    def test_fused_terms_are_fast_pg_terms(self):
        for term in (F.FusedTwoFlavourWilson(0.2, G2, kernel="loop"), M.FusedForceTwoFlavourWilson(0.2, G2, kernel="loop"),
                     QCDAction(G2, "bc", beta=5.0, kappa=0.2, defect_mask=line_defect(G2), fast=True,
                               kernel="loop").fermion):
            with self.subTest(term=type(term).__name__):
                self.assertEqual(pg_fermion_kind(term), "wilson_fast")
        self.assertIs(type(term), ParametricFusedTwoFlavourWilson)

    def test_losses_equal_the_fast_ones_bitwise(self):
        U = SUN_haar(G2.link_shape(2)[:-1], generator=torch.Generator().manual_seed(21))
        t = torch.tensor([0.3, 0.8], dtype=torch.float64)
        field = small_field(scale=0.05)
        params = list(field.parameters())
        actions = loss_actions(field, G2, 5.0, line_defect(G2), local=False, loss_beta=5.6)
        common = dict(beta=5.0, kappa=0.2, bc=t, defect_mask=line_defect(G2), fast=True, solver_tol=1e-12)
        for precision in ("double", "mixed"):
            fast = QCDAction(G2, "bc", **common, precision=precision)
            fused = QCDAction(G2, "bc", **common, precision=precision, kernel="loop")
            fast.fermion.refresh(U, torch.Generator().manual_seed(9))
            fused.fermion.set_phi(fast.fermion.phi)
            out = []
            for term in (fast.fermion, fused.fermion):
                joint = fermion_path_gradient_loss(field, actions.action, term, U, t)
                g_joint = torch.autograd.grad(joint["loss"].mean(), params, allow_unused=True)
                quenched = quenched_path_gradient_loss(field, actions.loss_action, actions.action, term, U, t)
                g_quenched = torch.autograd.grad(quenched["loss"].mean(), params, allow_unused=True)
                out.append((joint, g_joint, quenched, g_quenched))
            (ja, ga, qa, gqa), (jb, gb, qb, gqb) = out
            for name, a, b in (("joint", ja, jb), ("quenched", qa, qb)):
                for key in ("loss", "xi", "xi_fermion", "S_pf"):
                    with self.subTest(precision=precision, loss=name, key=key):
                        self.assertTrue(torch.equal(a[key].detach(), b[key].detach()))
            for x, y in list(zip(ga, gb)) + list(zip(gqa, gqb)):
                if x is not None:
                    self.assertTrue(torch.equal(x, y))
            self.assertGreater(float(ja["xi_fermion"].abs().max()), 0.0)


class _ChainChecks:
    def assert_same_chain(self, a, b, dh_tol, link_tol, rtol=1e-6):
        (ta, ma), (tb, mb) = a, b
        self.assertEqual(len(ta.rex.exp_minus_dH_history), len(tb.rex.exp_minus_dH_history))
        for x, y in zip(ta.rex.exp_minus_dH_history, tb.rex.exp_minus_dH_history):
            self.assertLess(float((torch.log(x) - torch.log(y)).abs().max()), dh_tol)
        for x, y in zip(ta.rex.labels_history, tb.rex.labels_history):
            self.assertTrue(torch.equal(x, y))
        self.assertEqual([m["hmc_acceptance"] for m in ma], [m["hmc_acceptance"] for m in mb])
        self.assertEqual([m["swap_acceptance_by_edge"] for m in ma], [m["swap_acceptance_by_edge"] for m in mb])
        self.assertLess(float((ta.x - tb.x.to(ta.x.device)).abs().max()), link_tol)
        for x, y in zip(ma, mb):
            for key in CHAIN_KEYS:
                torch.testing.assert_close(torch.tensor(y[key]), torch.tensor(x[key]), rtol=rtol, atol=1e-10, msg=key)
            self.assertEqual(y["loss_solves"], x["loss_solves"])

    def assert_kernels_ran(self, trainer, made, target):
        self.assertTrue(made and all(isinstance(h, M.FusedHMC) for h in made))
        self.assertEqual(made[-1].kernel_used, target)
        self.assertEqual(trainer.fermion.force_kernel_used, target)
        self.assertGreater(sum(step.calls for step in trainer.fermion._cg_steps.values()), 0)
        self.assertIsInstance(trainer.rex.qcd.gauge_term(), M.FusedWilsonGaugeAction)


class HostKernelSamplerTest(_ChainChecks, unittest.TestCase):
    """The sampler on the host build of the kernels against the --fast and the reference samplers."""

    @classmethod
    def setUpClass(cls):
        reason = _unavailable("cpu")
        if reason is not None:
            raise unittest.SkipTest(f"host build unavailable: {reason}")

    def test_same_trajectories_and_decisions(self):
        made = []
        fused = run_trainer(spy=made, **CPU_KERNELS)
        self.assert_kernels_ran(fused[0], made, "cpu")
        accepted = [m["hmc_acceptance"] for m in fused[1]]
        self.assertGreater(sum(sum(m["swap_acceptance_by_edge"]) for m in fused[1]), 0.0)  # swaps happen
        self.assertGreater(min(accepted), 0.0)
        for name, other in (("fast", run_trainer(fast=True, precision="double")), ("reference", run_trainer())):
            with self.subTest(against=name):
                self.assert_same_chain(other, fused, dh_tol=1e-8, link_tol=1e-10)

    def test_loose_force_solves(self):
        """Force solves from zero at 1e-6 (as the O-REX driver's --force-guess zero --force-tol): the
        kernel sampler against the --fast one with the same settings."""
        fast = run_trainer(fast=True, precision="double", **LOOSE)
        fused = run_trainer(**CPU_KERNELS, **LOOSE)
        self.assertEqual(fused[0].fermion.force_guess, "zero")
        self.assert_same_chain(fast, fused, dh_tol=1e-6, link_tol=1e-6)

    def test_bitwise_resume(self):
        resume_check(self, "cpu", CPU_KERNELS)


def resume_check(test, device, kernels):
    """A kernel trainer resumed from a checkpoint round trip repeats the uninterrupted run bitwise."""
    kw = dict(kernels, **LOOSE, rung_weight="lambda")
    kw.pop("device", None)
    field = make_field(1).to(device)
    trainer = single_trainer(field, device=device, **kw)
    trainer.thermalize(1)
    trainer.warmup(1)
    first = trainer.step()
    test.assertEqual(first["unconverged_solves"], 0)
    test.assertTrue(first["optimizer_updated"])
    snapshot = roundtrip({"field": field.state_dict(), "state": trainer.state_dict(),
                          "shard": trainer.shard_state_dict()})
    rest = [comparable(trainer.step()) for _ in range(2)]
    final = copy.deepcopy(field.state_dict())
    other = make_field(99).to(device)
    resumed = single_trainer(other, device=device, **kw)
    other.load_state_dict(snapshot["field"])
    resumed.load_state_dict(snapshot["state"], snapshot["shard"])
    again = [comparable(resumed.step()) for _ in range(2)]
    test.assertEqual(rest, again)
    for name, value in other.state_dict().items():
        test.assertTrue(torch.equal(value, final[name]), name)
    test.assertTrue(torch.equal(resumed.x, trainer.x))


class CudaKernelSamplerTest(_ChainChecks, unittest.TestCase):
    """CUDA twin: --kernel cuda with every MD kernel against the --fast sampler on the GPU; resume."""

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("no CUDA device")
        reason = _unavailable("cuda")
        if reason is not None:
            raise unittest.SkipTest(f"cuda kernels unavailable: {reason}")
        cls.device = torch.device("cuda", torch.cuda.current_device())

    def test_same_trajectories_and_decisions(self):
        made = []
        fused = run_trainer(spy=made, **cuda_kernels(self.device))
        self.assert_kernels_ran(fused[0], made, "cuda")
        fast = run_trainer(fast=True, precision="double", device=self.device)
        self.assert_same_chain(fast, fused, dh_tol=1e-8, link_tol=1e-10)
        loose = (run_trainer(fast=True, precision="double", device=self.device, **LOOSE),
                 run_trainer(**cuda_kernels(self.device), **LOOSE))
        self.assert_same_chain(*loose, dh_tol=1e-6, link_tol=1e-6)

    def test_bitwise_resume(self):
        resume_check(self, self.device, cuda_kernels(self.device))


def _load_driver():
    spec = importlib.util.spec_from_file_location("main_pg_fermions_kernels", ROOT / "main" / "main_pg_fermions.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DriverKernelTest(unittest.TestCase):
    """main_pg_fermions.py --kernel / --md-kernels (host build)."""

    @classmethod
    def setUpClass(cls):
        cls.driver = _load_driver()

    def test_argument_rules(self):
        from test.test_fermions_pg_driver import BASE
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "x")
            for extra, message in ((["--kernel", "cpu"], "--fast"),
                                   (["--fast", "--md-kernels", "all"], "compiled kernel"),
                                   (["--fast", "--link-layout", "soa"], "--kernel"),
                                   (["--fast", "--kernel", "loop", "--phase", "evaluate", "--fields", "a=b"],
                                    "training option")):
                with self.subTest(extra=extra), self.assertRaisesRegex(SystemExit, message):
                    self.driver.parse_args([*BASE, "--replicas", "2", "--output-dir", out, *extra])
            args = self.driver.parse_args([*BASE, "--replicas", "2", "--output-dir", out, "--fast"])
            self.assertEqual(args.kernel, "off")
            self.assertNotIn("kernels", self.driver.build_config(args)["fermions"])
            self.assertNotIn("force_tol", self.driver.build_config(args)["fermions"]["solver"])

    def test_train_records_and_bitwise_resume(self):
        reason = _unavailable("cpu")
        if reason is not None:
            self.skipTest(f"host build unavailable: {reason}")
        from test.test_fermions_pg_driver import BASE, metrics
        fast = ["--fast", "--precision", "double", "--force-guess", "zero", "--force-tol", "1e-9"]
        kern = ["--kernel", "cpu", "--md-kernels", "all"]
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            self.driver.main([*BASE, "--replicas", "2", "--epochs", "2", *fast, *kern, "--output-dir", str(a)])
            config = json.loads((a / "config.json").read_text())
            self.assertEqual(config["fermions"]["kernels"]["md_kernels"], list(M.MD_COMPONENTS))
            self.assertEqual(config["fermions"]["kernels"]["resolved_kernels"]["hop"], "cpu")
            self.assertEqual(config["fermions"]["solver"]["force_guess"], "zero")
            self.assertEqual(config["fermions"]["solver"]["force_tol"], 1e-9)
            info = json.loads((a / "run_info.json").read_text())
            self.assertEqual(info["fused_kernel"]["resolved"], "cpu")
            self.assertEqual(info["md_kernels"]["target"], "cpu")
            for extra, message in ((fast, "kernels"), ([*fast[:-1], "1e-8", *kern], "force_tol")):
                with self.subTest(extra=extra), self.assertRaisesRegex(SystemExit, message):
                    self.driver.main([*BASE, "--replicas", "2", "--epochs", "3", *extra, "--output-dir", str(a),
                                      "--resume"])
            self.driver.main([*BASE, "--replicas", "2", "--epochs", "3", *fast, *kern, "--output-dir", str(a),
                              "--resume"])
            self.driver.main([*BASE, "--replicas", "2", "--epochs", "3", *fast, *kern, "--output-dir", str(b)])
            self.assertEqual(metrics(a), metrics(b))
            self.assertEqual([m["epoch"] for m in metrics(a)], [1, 2, 3])
            field_a = load_cnf_checkpoint(a / "cnf_checkpoint.pt")[0]
            field_b = load_cnf_checkpoint(b / "cnf_checkpoint.pt")[0]
            for (name, x), (_, y) in zip(field_a.state_dict().items(), field_b.state_dict().items()):
                self.assertTrue(torch.equal(x, y), name)


if __name__ == "__main__":
    unittest.main()
