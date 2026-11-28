"""Options of the fermionic PG trainers inherited from the pure-gauge ones (9c5d708, 8eae43f), and the
quenched-loss baseline (neoqcd.fermions.pg).

- patch-local gauge action (`loss_actions`, `--pg-action local`): for a defect-hyper-smearing field on
  4D 4 x 6^3 the joint loss's xi (gauge and fermion parts), loss and parameter gradients equal those
  of the whole-lattice action; the trainers pick it only for a field on a patch;
- the contracted fermionic loss (generator coordinates, chunk by chunk) equals the velocity form
  Re <grad xi_f, i F U> per chain, with and without chunks;
- rung weights (`rung_weight="lambda"`): the gradient of `_backward` is the label-weighted sum of
  the per-rung loss gradients on permuted labels; `step` records the weights and feeds the
  measured variance (the quenched loss's own with `pg_loss="quenched"`);
- the quenched model action S_g(U; beta, c) + S_g(U; dbeta, 1): c-independent shift equal to the
  ladder action at dbeta and c = 1, the same d_c S, F . grad S shifted by that of the shift, the
  patch-local model equal to the whole-lattice one;
- `quenched_path_gradient_loss`: the loss and its parameter gradients are bitwise the pure-gauge
  `path_gradient_loss`, the dynamical residual (xi_f with the replica's phi) that of the joint
  loss, one solve per chunk; the trainer's metrics and refusals;
- driver flags: --pg-rung-weight, --pg-action (run control), --residual-eta-mode hyper, --quenched-loss
  with --loss-beta (config, metrics, resume check, refusals), cnf_initial.pt.
CPU, complex128.
"""

import functools
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from neoqcd.fermions._gauge import SUN_haar, Defect
from neoqcd.fermions._gauge_cnf import (
    CloverChairLinkDrift,
    DefectLocalAction,
    build_cnf,
    ladder_action,
    lie_tangent,
    load_cnf_checkpoint,
    path_gradient_loss,
    path_gradient_xi,
)
from neoqcd.fermions.lattice import Geometry
from neoqcd.fermions.pg import (
    FermionCNFREXTrainer,
    _fermion_loss,
    QuenchedModelAction,
    fermion_path_gradient_loss,
    frozen_parameters,
    loss_actions,
    pseudofermion_pg_term,
    quenched_path_gradient_loss,
)
from neoqcd.fermions.pseudofermion import TwoFlavourWilson

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "main"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

G2 = Geometry(2, 4, 4, 3)
G4 = Geometry(4, 4, 6, 3)
PHYSICS = dict(geometry=G2, beta=5.0, kappa=0.18, tau=0.5, n_steps=2, n_gauge_substeps=2, solver_tol=1e-12)
PATCH_CONFIG = dict(architecture="defect-hyper-smearing", domain="defect", D=4, T=4, L=6, beta=5.6, defect_size=1,
                    time_slice=2, space_slice=2, parameter_min=0.0, parameter_max=1.0, batch_size=2, hidden_dim=8,
                    depth=1, rho_init=1e-3, residual_n_pt=0, residual_mask_mod=2, orsteps=0,
                    hyper_smearing_mode="per_link", time_normalization="unit_interval")


def line_defect(geometry, size=2, time_slice=1, space_slice=1):
    m = torch.zeros((geometry.D,) + geometry.lattice, dtype=torch.float64)
    m[(0, time_slice, slice(space_slice, space_slice + size)) + (space_slice,) * (geometry.D - 2)] = 1.0
    return torch.stack((1.0 - m, m))


def clover_field(seed, scale=0.05):
    torch.manual_seed(seed)
    field = CloverChairLinkDrift(2, hidden_dim=4, depth=1, loop_max=1, zero_init=False, time_range=(0.0, 1.0))
    field = field.to(dtype=torch.float64)
    with torch.no_grad():
        field.output_layer.weight.mul_(scale)
    return field


def patch_field(seed=1, scale=0.05):
    torch.manual_seed(seed)
    field, _, mask = build_cnf(PATCH_CONFIG)
    with torch.no_grad():  # away from its (near-identity) start
        for p in field.parameters():
            p.add_(scale * torch.randn_like(p))
    return field, mask


def grads(field):
    return [None if p.grad is None else p.grad.clone() for p in field.parameters()]


def assert_close_lists(test, a, b, rtol, atol):
    for x, y in zip(a, b):
        if x is None or y is None:
            test.assertTrue(x is None and y is None)
            continue
        torch.testing.assert_close(x, y, rtol=rtol, atol=atol)


class LocalActionTest(unittest.TestCase):
    #   o-->--o
    #   ^     |   the plaquettes that hold a defect link or a link of the patch
    #   |  P  v
    #   o--<--o
    def test_patch_local_joint_loss_equals_the_whole_lattice_one(self):
        field, mask = patch_field()
        gen = torch.Generator().manual_seed(3)
        U = SUN_haar(G4.link_shape(2)[:-1], generator=gen)
        term = TwoFlavourWilson(0.153, G4, solver_tol=1e-13)
        term.refresh(U, gen)
        t = torch.tensor([0.25, 0.8], dtype=torch.float64)
        local = loss_actions(field, G4, 5.6, mask, local=True)
        full = loss_actions(field, G4, 5.6, mask, local=False)
        self.assertTrue(local.local and isinstance(local.action, DefectLocalAction))
        self.assertFalse(full.local)
        self.assertIs(full.action, full.full)
        out = {}
        for name, actions in (("local", local), ("full", full)):
            field.zero_grad(set_to_none=True)
            result = fermion_path_gradient_loss(field, actions.action, term, U, t, chunk_size=1)
            result["loss"].sum().backward()
            out[name] = (result, grads(field))
        a, b = out["local"][0], out["full"][0]
        self.assertGreater(float(a["xi_gauge"].abs().max()), 1e-6)
        self.assertGreater(float(a["loss_gauge"].abs().max()), 1e-8)
        for key in ("xi_gauge", "xi_fermion", "loss_gauge", "loss_fermion"):
            torch.testing.assert_close(a[key], b[key], rtol=1e-10, atol=1e-13, msg=key)
        assert_close_lists(self, out["local"][1], out["full"][1], rtol=1e-9, atol=1e-14)

    def test_trainers_pick_the_local_action_only_for_a_patch_field(self):
        clover = clover_field(1)
        self.assertFalse(loss_actions(clover, G2, 5.0, line_defect(G2), local=True).local)
        trainer = FermionCNFREXTrainer(clover, None, defect_mask=line_defect(G2), ladder=[0.0, 1.0], **PHYSICS)
        self.assertIs(trainer.action, trainer.full_action)
        field, mask = patch_field()
        for local in (True, False):
            trainer = FermionCNFREXTrainer(field, None, geometry=G4, beta=5.6, kappa=0.12, defect_mask=mask,
                                           ladder=[0.0, 1.0], field_defect_mask=mask, local_action=local)
            self.assertEqual(isinstance(trainer.action, DefectLocalAction), local)
            self.assertEqual(trainer.full_action is trainer.action, not local)


class ContractedLossTest(unittest.TestCase):
    def test_contracted_fermion_loss_equals_the_velocity_form(self):
        field = clover_field(4, scale=0.2)
        gen = torch.Generator().manual_seed(5)
        U = SUN_haar(G2.link_shape(3)[:-1], generator=gen)
        term = TwoFlavourWilson(0.2, G2, solver_tol=1e-13)
        term.refresh(U, gen)
        t = torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64)
        action = loss_actions(field, G2, 5.0, line_defect(G2)).action
        tangent = lambda value: lie_tangent(value, field.drift(value, t))
        with frozen_parameters(field):
            part = pseudofermion_pg_term(U, term, tangent, volume=G2.volume)
        velocity = lie_tangent(U, field.drift(U, t))
        expected = (part["gradient"].conj() * velocity).real.flatten(1).sum(1)
        field.zero_grad(set_to_none=True)
        expected.sum().backward()
        expected_grads = grads(field)
        self.assertGreater(float(expected.abs().max()), 1e-8)
        for chunk in (None, 2):
            with self.subTest(chunk=chunk):
                result = fermion_path_gradient_loss(field, action, term, U, t, chunk_size=chunk)
                torch.testing.assert_close(result["loss_fermion"], expected.detach(), rtol=1e-11, atol=1e-15)
                field.zero_grad(set_to_none=True)
                loss_f, xi_f, _ = _fermion_loss(field, term, U, t, term.phi, volume=G2.volume, chunk_size=chunk)
                torch.testing.assert_close(xi_f, part["xi"], rtol=1e-12, atol=1e-15)
                loss_f.sum().backward()
                assert_close_lists(self, grads(field), expected_grads, rtol=1e-10, atol=1e-15)


class RungWeightTest(unittest.TestCase):
    def trainer(self, field, **kw):
        optimizer = torch.optim.Adam(field.parameters(), lr=0.0)  # no update: gradients stay comparable
        return FermionCNFREXTrainer(field, optimizer, defect_mask=line_defect(G2), ladder=[0.0, 0.4, 1.0], batch_size=2,
                                    seed=7, rung_weight="lambda", **PHYSICS, **kw)

    def test_backward_weights_every_chain_as_its_label(self):
        field = clover_field(2)
        trainer = self.trainer(field)
        trainer.thermalize(1)
        # labels permuted by hand (chain 0: rungs reversed), every configuration keeps its links and phi
        trainer.rex.labels[:, 0] = torch.tensor([2, 1, 0])
        trainer.rex.target.set_parameter(trainer.rex.parameters())
        trainer.rung_weights.update([4.0, 1.0, 16.0])
        w = trainer.rung_weights.weights()
        self.assertGreater(float(w.max() / w.min()), 2.0)
        trainer.optimizer.zero_grad(set_to_none=True)
        trainer._backward()
        got = grads(field)
        labels = trainer.labels()
        field.zero_grad(set_to_none=True)
        B = labels.numel()
        for r in range(3):
            sel = (labels == r).nonzero().flatten()
            term = TwoFlavourWilson(PHYSICS["kappa"], G2, solver_tol=PHYSICS["solver_tol"])
            term.phi = trainer.fermion.phi[sel]
            loss = fermion_path_gradient_loss(field, trainer.action, term, trainer.x[sel],
                                              trainer.ladder_values()[r])["loss"]
            (float(w[r]) * loss.sum() / B).backward()
        assert_close_lists(self, got, grads(field), rtol=1e-10, atol=1e-15)

    def test_step_records_and_updates_the_weights(self):
        for pg_loss in ("joint", "quenched"):
            with self.subTest(pg_loss=pg_loss):
                trainer = self.trainer(clover_field(3), pg_loss=pg_loss)
                trainer.thermalize(1)
                first = trainer.step()
                self.assertEqual(first["rung_weights"], [1.0, 1.0, 1.0])
                key = "pinn_loss_by_rung" if pg_loss == "quenched" else "pinn_by_rung"
                torch.testing.assert_close(trainer.rung_weights.var, torch.tensor(first[key], dtype=torch.float64))
                second = trainer.step()
                self.assertNotEqual(second["rung_weights"], [1.0, 1.0, 1.0])
                self.assertAlmostEqual(sum(second["rung_weights"]) / 3, 1.0, places=5)
                state = trainer.state_dict()["rung_weights"]
                self.assertEqual(state["mode"], "lambda")


class QuenchedModelTest(unittest.TestCase):
    def test_model_shifts_the_bulk_and_not_the_defect(self):
        mask = line_defect(G2)
        field = clover_field(5, scale=0.3)
        gen = torch.Generator().manual_seed(9)
        U = SUN_haar(G2.link_shape(2)[:-1], generator=gen)
        actions = loss_actions(field, G2, 5.0, mask, loss_beta=5.3)
        model, bare = actions.loss_action, actions.action
        self.assertIsInstance(model, QuenchedModelAction)
        self.assertAlmostEqual(actions.beta_shift, 0.3, places=14)
        shift = functools.partial(ladder_action, SimpleNamespace(D=2, N=3), "defect", 0.3, mask, G2.volume)
        for c in (0.0, 0.4, 1.0):
            torch.testing.assert_close(model(U, c) - bare(U, c), shift(U, 1.0), rtol=1e-12, atol=1e-10)
        t = torch.tensor([0.3, 0.6], dtype=torch.float64)
        _, d_model = torch.func.jvp(lambda c: model(U, c), (t,), (torch.ones_like(t),))
        _, d_bare = torch.func.jvp(lambda c: bare(U, c), (t,), (torch.ones_like(t),))
        torch.testing.assert_close(d_model, d_bare, rtol=1e-13, atol=1e-12)
        xi_model = path_gradient_xi(field, model, U, t)
        xi_bare = path_gradient_xi(field, bare, U, t)
        with torch.no_grad():
            velocity = lie_tangent(U, field.drift(U, t))
        _, f_shift = torch.func.jvp(lambda value: shift(value, 1.0), (U,), (velocity,))
        self.assertGreater(float(f_shift.abs().max()), 1e-6)
        torch.testing.assert_close(xi_model - xi_bare, f_shift / G2.volume, rtol=1e-9, atol=1e-13)

    def test_patch_local_model_equals_the_whole_lattice_model(self):
        field, mask = patch_field(seed=2)
        U = SUN_haar(G4.link_shape(2)[:-1], generator=torch.Generator().manual_seed(4))
        t = torch.tensor([0.2, 0.7], dtype=torch.float64)
        xis = [path_gradient_xi(field, loss_actions(field, G4, 5.6, mask, local=local, loss_beta=5.85).loss_action, U, t)
               for local in (True, False)]
        torch.testing.assert_close(xis[0], xis[1], rtol=1e-10, atol=1e-13)

    def test_loss_beta_needs_the_quenched_loss(self):
        with self.assertRaisesRegex(ValueError, "quenched"):
            FermionCNFREXTrainer(clover_field(1), None, defect_mask=line_defect(G2), ladder=[0.0, 1.0],
                                 loss_beta=5.3, **PHYSICS)
        with self.assertRaisesRegex(ValueError, "pg_loss"):
            FermionCNFREXTrainer(clover_field(1), None, defect_mask=line_defect(G2), ladder=[0.0, 1.0],
                                 pg_loss="marginal", **PHYSICS)


class QuenchedLossTest(unittest.TestCase):
    def test_loss_is_the_pure_gauge_one_and_the_metrics_the_dynamical_residual(self):
        field = clover_field(6, scale=0.2)
        gen = torch.Generator().manual_seed(11)
        U = SUN_haar(G2.link_shape(3)[:-1], generator=gen)
        term = TwoFlavourWilson(0.2, G2, solver_tol=1e-13)
        term.refresh(U, gen)
        t = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
        actions = loss_actions(field, G2, 5.0, line_defect(G2))
        field.zero_grad(set_to_none=True)
        q = quenched_path_gradient_loss(field, actions.loss_action, actions.action, term, U, t)
        q["loss"].sum().backward()
        q_grads = grads(field)
        field.zero_grad(set_to_none=True)
        pure = path_gradient_loss(field, actions.action, U, t)
        pure["loss"].sum().backward()
        self.assertTrue(torch.equal(q["loss"].detach(), pure["loss"].detach()))
        for a, b in zip(q_grads, grads(field)):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(q["solves"]["solves"], 1)
        joint = fermion_path_gradient_loss(field, actions.action, term, U, t)
        torch.testing.assert_close(q["xi_fermion"], joint["xi_fermion"], rtol=1e-12, atol=1e-15)
        torch.testing.assert_close(q["xi_gauge"], joint["xi_gauge"], rtol=1e-12, atol=1e-15)
        torch.testing.assert_close(q["S_pf"], joint["S_pf"], rtol=1e-12, atol=1e-10)
        self.assertTrue(torch.equal(q["xi_loss"], q["xi_gauge"]))
        self.assertTrue(bool((q["loss_fermion"] == 0).all()))
        self.assertGreater(float(q["xi_fermion"].abs().max()), 1e-8)
        # with a shifted beta the loss trains the model's residual, the metrics keep the bare gauge one
        shifted = loss_actions(field, G2, 5.0, line_defect(G2), loss_beta=5.4)
        q2 = quenched_path_gradient_loss(field, shifted.loss_action, shifted.action, term, U, t)
        torch.testing.assert_close(q2["xi_gauge"], joint["xi_gauge"], rtol=1e-12, atol=1e-15)
        torch.testing.assert_close(q2["xi_loss"], path_gradient_xi(field, shifted.loss_action, U, t), rtol=1e-12,
                                   atol=1e-15)
        self.assertGreater(float((q2["xi_loss"] - q2["xi_gauge"]).abs().max()), 1e-8)

    def test_quenched_trainer_epoch(self):
        field = clover_field(7)
        trainer = FermionCNFREXTrainer(field, torch.optim.Adam(field.parameters(), lr=1e-2), defect_mask=line_defect(G2),
                                       ladder=[0.0, 0.5, 1.0], batch_size=2, seed=3, pg_loss="quenched",
                                       loss_beta=5.2, **PHYSICS)
        self.assertIsInstance(trainer.loss_action, QuenchedModelAction)
        trainer.thermalize(1)
        m = trainer.step()
        self.assertEqual(m["loss_solves"], 1)
        self.assertTrue(m["optimizer_updated"])
        for key in ("pinn_loss_by_rung", "residuals_loss_by_rung", "pinn_fermion_by_rung"):
            self.assertEqual(len(m[key]), 3, key)
        self.assertGreater(max(m["pinn_fermion_by_rung"]), 0.0)
        self.assertNotEqual(m["pinn_loss_by_rung"], m["pinn_gauge_by_rung"])


# ---- driver ---------------------------------------------------------------------------------------
BASE = ["--D", "2", "--T", "4", "--L", "4", "--N", "3", "--beta", "5.0", "--kappa", "0.18", "--tau", "0.5",
        "--n-steps", "2", "--n-gauge-substeps", "2", "--device", "cpu", "--quiet", "--defect-size", "2",
        "--time-slice", "1", "--space-slice", "1", "--architecture", "clover-chair", "--hidden-dim", "4",
        "--depth", "1", "--loop-max", "1", "--batch-size", "2", "--warmup", "1", "--therm", "1",
        "--save-every", "1", "--lr", "1e-2", "--seed", "3", "--replicas", "3"]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "main" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def metrics(out):
    return [json.loads(line) for line in (Path(out) / "metrics.jsonl").read_text().splitlines()]


class DriverOptionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.driver = _load("main_pg_fermions")

    def test_quenched_loss_rung_weights_and_resume_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a"
            self.driver.main([*BASE, "--epochs", "2", "--output-dir", str(a), "--quenched-loss", "--loss-beta", "5.2",
                              "--pg-rung-weight", "lambda"])
            config = json.loads((a / "config.json").read_text())
            self.assertEqual(config["fermions"]["pg_loss"], "quenched")
            self.assertEqual(config["fermions"]["loss_beta"], 5.2)
            self.assertEqual(config["pg_rung_weight"], "lambda")
            lines = metrics(a)
            self.assertEqual(lines[0]["rung_weights"], [1.0, 1.0, 1.0])
            self.assertNotEqual(lines[1]["rung_weights"], [1.0, 1.0, 1.0])
            self.assertEqual(lines[0]["loss_solves"], 1)
            self.assertIn("pinn_loss_by_rung", lines[0])
            initial, _, _, payload = load_cnf_checkpoint(a / "cnf_initial.pt")
            self.assertEqual(payload["epoch"], 0)
            final = load_cnf_checkpoint(a / "cnf_checkpoint.pt")[0]
            self.assertTrue(any(not torch.equal(x, y) for x, y in zip(initial.parameters(), final.parameters())))
            # --pg-action is run control and --therm / --warmup act on a fresh start only; the loss and its
            # beta are compared
            fresh = [v if v != "1" or BASE[i - 1] not in ("--warmup", "--therm") else "4" for i, v in enumerate(BASE)]
            self.assertNotEqual(fresh, BASE)
            self.driver.main([*fresh, "--epochs", "3", "--output-dir", str(a), "--resume", "--quenched-loss",
                              "--loss-beta", "5.2", "--pg-rung-weight", "lambda", "--pg-action", "full"])
            config = json.loads((a / "config.json").read_text())
            self.assertEqual((config["warmup"], config["fermions"]["hmc"]["therm"]), (1, 1))  # the saved ones
            self.assertEqual([m["epoch"] for m in metrics(a)], [1, 2, 3])
            for extra, message in ((["--quenched-loss", "--loss-beta", "5.3", "--pg-rung-weight", "lambda"], "loss_beta"),
                                   (["--loss-beta", "5.2", "--pg-rung-weight", "lambda"], "loss-beta"),
                                   (["--quenched-loss", "--loss-beta", "5.2"], "pg_rung_weight")):
                with self.subTest(extra=extra):
                    with self.assertRaisesRegex(SystemExit, message):
                        self.driver.main([*BASE, "--epochs", "4", "--output-dir", str(a), "--resume", *extra])

    def test_residual_eta_mode_reaches_the_field(self):
        argv = ["--D", "4", "--T", "6", "--L", "8", "--defect-size", "1", "--time-slice", "3", "--space-slice", "3",
                "--architecture", "defect-hyper-residual", "--residual-mode", "class", "--residual-n-pt", "1",
                "--output-dir", "unused"]
        with self.assertRaisesRegex(SystemExit, "residual-eta-mode"):
            self.driver.parse_args([*argv[:-2], "--architecture", "defect-hyper-smearing", "--residual-eta-mode",
                                    "hyper", "--output-dir", "unused"])
        configs = {}
        for mode in ("static", "hyper"):
            args = self.driver.parse_args([*argv, "--residual-eta-mode", mode])
            configs[mode] = self.driver.build_config(args)
            self.assertEqual(configs[mode]["residual_eta_mode"], mode)
        static = set(build_cnf(configs["static"])[0].state_dict())
        hyper = set(build_cnf(configs["hyper"])[0].state_dict())
        self.assertNotEqual(static, hyper)


if __name__ == "__main__":
    unittest.main()
