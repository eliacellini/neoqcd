"""Measurements of the fermionic PG pilot (neoqcd.fermions.pg; main_pg_fermions.py --phase evaluate).

- `draw_pseudofermions`: phi = D_hat^dagger eta, so S_pf(U, phi) = |eta_e|^2 (replayed draw); the
  term's phi and stats are untouched; `pseudofermion_action` of the fast term equals the reference;
- `flowed_works`: a zero field gives the plain REX differences (W = dS, log J = 0); for a chain at
  c0 between rungs c0 -/+ h, (W_up - W_down) / 2h = V xi(U, c0) + O(h^2) with the joint residual
  (gauge + fermion at the chain's phi; the gauge part alone does not match);
- `flowed_swap_summary`: the all-pairs acceptance by hand;
- `phi_noise_sample`: the per-chain mean and variance over draws equal a replay with
  `fermion_residual`, the gradient statistics a replay with per-rung backward passes;
- `phi_noise_summary`: the finite-draw bias is subtracted (synthetic Gaussian data, 20000 chains),
  var_joint = var_marginal + noise;
- `fixed_phi_trajectory`: phi untouched, dH second order in the step; `floor_sample` leaves the
  chains and phi alone, equals d_c S at the start, and with no trajectory gives floor = variance;
  `phi_floor_summary` by hand;
- `measure_fields` leaves the trainer bitwise alone (links, labels, phi, generators, stats);
- the driver's evaluate phase (single process and two Gloo ranks; NEOQCD_SKIP_GLOO=1 skips): outputs
  (pinn.csv, phi_floor.csv, flowed swaps, phi noise), the untrained (zero) clover-chair field has
  gain 1, no phi noise and no fermionic PINN part, the trained one has all three.
CPU, complex128, 2D 4 x 4 SU(3).
"""

import copy
import csv
import math
import importlib.util
import json
import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.multiprocessing as mp

from neoqcd.fermions._gauge import SUN_haar
from neoqcd.fermions._gauge_cnf import CloverChairLinkDrift, path_gradient_loss, path_gradient_xi
from neoqcd.fermions.dirac import WilsonDirac
from neoqcd.fermions.fast import FastTwoFlavourWilson
from neoqcd.fermions.lattice import Geometry
from neoqcd.fermions.pg import (
    FLOOR_KEYS,
    FermionCNFREXTrainer,
    _fermion_loss,
    draw_pseudofermions,
    fermion_path_gradient_loss,
    fermion_residual,
    flowed_swap_summary,
    fixed_phi_trajectory,
    flowed_works,
    loss_actions,
    measure_fields,
    phi_floor_summary,
    phi_noise_sample,
    phi_noise_summary,
    pseudofermion_action,
)
from neoqcd.fermions.pseudofermion import TwoFlavourWilson
from neoqcd.fermions.rex import FermionREXTarget, defect_action

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "main"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

G2 = Geometry(2, 4, 4, 3)
PHYSICS = dict(geometry=G2, beta=5.0, kappa=0.18, tau=0.5, n_steps=2, n_gauge_substeps=2, solver_tol=1e-12)


def line_defect(geometry, size=2, time_slice=1, space_slice=1):
    m = torch.zeros((geometry.D,) + geometry.lattice, dtype=torch.float64)
    m[(0, time_slice, slice(space_slice, space_slice + size)) + (space_slice,) * (geometry.D - 2)] = 1.0
    return torch.stack((1.0 - m, m))


def clover_field(seed, scale=0.2, zero=False):
    torch.manual_seed(seed)
    field = CloverChairLinkDrift(2, hidden_dim=4, depth=1, loop_max=1, zero_init=zero, time_range=(0.0, 1.0))
    field = field.to(dtype=torch.float64)
    if not zero:
        with torch.no_grad():
            field.output_layer.weight.mul_(scale)
    return field


def setup(batch=4, seed=3, kappa=0.2):
    gen = torch.Generator().manual_seed(seed)
    U = SUN_haar(G2.link_shape(batch)[:-1], generator=gen)
    term = TwoFlavourWilson(kappa, G2, solver_tol=1e-13)
    term.refresh(U, gen)
    return U, term


class DrawTest(unittest.TestCase):
    def test_fresh_pseudofermion_has_action_eta_squared_and_leaves_the_term_alone(self):
        U, term = setup()
        phi0, stats0 = term.phi.clone(), dict(term.stats)
        phi = draw_pseudofermions(U, term, torch.Generator().manual_seed(21))
        eta = torch.randn(G2.wilson_shape(U.shape[0]), generator=torch.Generator().manual_seed(21), dtype=U.dtype)
        eta = WilsonDirac(U, term.kappa, G2, term.time_sign).even_odd().even(eta)
        expected = (eta.conj() * eta).real.flatten(1).sum(1)
        torch.testing.assert_close(pseudofermion_action(U, term, phi), expected, rtol=1e-10, atol=1e-10)
        self.assertTrue(torch.equal(term.phi, phi0))
        self.assertEqual(term.stats, stats0)
        self.assertFalse(torch.equal(phi, phi0))
        fast = FastTwoFlavourWilson(term.kappa, G2, solver_tol=1e-13)
        torch.testing.assert_close(pseudofermion_action(U, fast, phi), expected, rtol=1e-10, atol=1e-10)


class FlowedWorkTest(unittest.TestCase):
    def test_zero_field_gives_the_plain_differences(self):
        U, term = setup()
        action = loss_actions(None, G2, 5.0, line_defect(G2)).full
        labels = torch.tensor([0, 1, 1, 2])
        works = flowed_works(clover_field(1, zero=True), term, action, U, labels, [0.0, 0.4, 1.0], 2)
        up, down = labels < 2, labels > 0
        # S_pf(U', phi) - S_pf(U, phi) with U' = U: two solves of one system (tol 1e-13, S_pf ~ 100)
        torch.testing.assert_close(works["W_up"][up], works["dS_up"][up], rtol=0, atol=1e-9)
        torch.testing.assert_close(works["W_down"][down], works["dS_down"][down], rtol=0, atol=1e-9)
        self.assertTrue(bool(works["W_up"][~up].isnan().all()) and bool(works["W_down"][~down].isnan().all()))
        self.assertTrue(bool((works["logJ_up"][up] == 0).all()))
        self.assertGreater(float(works["dS_up"][up].abs().max()), 1e-3)
        rows = flowed_swap_summary(works, labels, 3)
        for row in rows:
            self.assertAlmostEqual(row["acceptance_flow"], row["acceptance_plain"], delta=1e-9)

    def test_small_steps_integrate_the_joint_residual(self):
        U, term = setup(batch=3, seed=8)
        field = clover_field(2, scale=0.3)
        action = loss_actions(field, G2, 5.0, line_defect(G2)).full
        c0, h = 0.5, 1e-2
        labels = torch.ones(3, dtype=torch.long)
        works = flowed_works(field, term, action, U, labels, [c0 - h, c0, c0 + h], 2)
        estimate = (works["W_up"] - works["W_down"]) / (2 * h)
        result = fermion_path_gradient_loss(field, action, term, U, torch.full((3,), c0, dtype=torch.float64))
        joint = G2.volume * result["xi"].detach()
        gauge_only = G2.volume * result["xi_gauge"].detach()
        scale = float(joint.abs().max())
        self.assertLess(float((estimate - joint).abs().max()), 2e-3 * scale)
        self.assertGreater(float((estimate - gauge_only).abs().max()), 0.05 * scale)  # the S_pf term matters
        self.assertLess(float((works["W_up"] + works["W_down"]).abs().max()), 0.05 * h * scale)

    def test_all_pairs_acceptance(self):
        nan = float("nan")
        works = {"W_up": torch.tensor([0.1, -0.3, nan, nan], dtype=torch.float64),
                 "W_down": torch.tensor([nan, nan, 0.5, -0.2], dtype=torch.float64),
                 "dS_up": torch.tensor([1.0, 2.0, nan, nan], dtype=torch.float64),
                 "dS_down": torch.tensor([nan, nan, -0.5, 0.0], dtype=torch.float64)}
        row = flowed_swap_summary(works, torch.tensor([0, 0, 1, 1]), 2)[0]
        pairs = [(0.1, 0.5), (0.1, -0.2), (-0.3, 0.5), (-0.3, -0.2)]
        expected = sum(min(1.0, math.exp(-(a + b))) for a, b in pairs) / 4
        self.assertAlmostEqual(row["acceptance_flow"], expected, places=14)
        plain = [(1.0, -0.5), (1.0, 0.0), (2.0, -0.5), (2.0, 0.0)]
        expected = sum(min(1.0, math.exp(-(a + b))) for a, b in plain) / 4
        self.assertAlmostEqual(row["acceptance_plain"], expected, places=14)
        self.assertEqual(row["n_pairs"], 4)


class PhiNoiseTest(unittest.TestCase):
    # ['·.]  the same draws twice
    def test_draws_replay(self):
        U, term = setup()
        field = clover_field(3)
        action = loss_actions(field, G2, 5.0, line_defect(G2)).full
        labels, ladder = torch.tensor([0, 1, 1, 0]), [0.2, 0.7]
        sample = phi_noise_sample(field, term, action, U, labels, ladder, 3, torch.Generator().manual_seed(5))
        t = torch.tensor(ladder, dtype=torch.float64)[labels]
        replay = torch.Generator().manual_seed(5)
        draws = torch.stack([fermion_residual(field, term, U, t, phi=draw_pseudofermions(U, term, replay))[0]
                             for _ in range(3)])
        torch.testing.assert_close(sample["xi_fermion_mean"], draws.mean(0), rtol=1e-12, atol=1e-15)
        torch.testing.assert_close(sample["xi_fermion_var"], draws.var(0, unbiased=True), rtol=1e-10, atol=1e-18)
        torch.testing.assert_close(sample["xi_gauge"], path_gradient_xi(field, action, U, t), rtol=1e-12, atol=1e-15)
        self.assertGreater(float(sample["xi_fermion_var"].min()), 0.0)
        self.assertIsNone(sample["gradient"])

    def test_gradient_noise_replay(self):
        U, term = setup()
        field = clover_field(4)
        action = loss_actions(field, G2, 5.0, line_defect(G2)).full
        labels, ladder = torch.tensor([0, 1, 1, 0]), [0.2, 0.7]
        t = torch.tensor(ladder, dtype=torch.float64)[labels]
        n = 3
        sample = phi_noise_sample(field, term, action, U, labels, ladder, n, torch.Generator().manual_seed(6),
                                  gradient=True)

        def flat_grad(loss):
            field.zero_grad(set_to_none=True)
            loss.backward()
            return torch.cat([p.grad.reshape(-1) for p in field.parameters()])

        replay = torch.Generator().manual_seed(6)
        phis = [draw_pseudofermions(U, term, replay) for _ in range(n)]
        for r in range(2):
            sel = (labels == r).nonzero().flatten()
            Ur, tr = U[sel], t[sel]
            g = torch.stack([flat_grad(_fermion_loss(field, term, Ur, tr, phi[sel], volume=G2.volume)[0].mean())
                             for phi in phis])
            gauge = flat_grad(path_gradient_loss(field, action, Ur, tr)["loss"].mean())
            noise = float(g.var(0, unbiased=True).sum())
            mean = g.mean(0)
            stats = sample["gradient"]
            self.assertGreater(noise, 0.0)
            self.assertAlmostEqual(stats["noise"][r] / noise, 1.0, places=9)
            self.assertAlmostEqual(stats["mean_sq"][r], float(mean.square().sum()) - noise / n, delta=1e-9 * noise)
            self.assertAlmostEqual(stats["gauge_sq"][r] / float(gauge.square().sum()), 1.0, places=9)
            self.assertAlmostEqual(stats["total_sq"][r], float((gauge + mean).square().sum()) - noise / n,
                                   delta=1e-9 * float(gauge.square().sum()))
            self.assertEqual(stats["chains"][r], 2.0)

    def test_summary_subtracts_the_finite_draw_bias(self):
        gen = torch.Generator().manual_seed(0)
        N, n, V = 20000, 4, 16.0
        sg, sm, sn = 1.0, 0.5, 2.0
        g = sg * torch.randn(N, generator=gen, dtype=torch.float64)
        m_true = sm * torch.randn(N, generator=gen, dtype=torch.float64)
        draws = m_true[:, None] + sn * torch.randn(N, n, generator=gen, dtype=torch.float64)
        measurement = torch.arange(N) % 5
        labels = torch.zeros(N, dtype=torch.long)
        row = phi_noise_summary(measurement, labels, g / V ** 0.5, draws.mean(1) / V ** 0.5,
                                draws.var(1, unbiased=True) / V, n, V, 1)[0]
        self.assertAlmostEqual(row["noise"], sn ** 2, delta=0.05 * sn ** 2)
        self.assertAlmostEqual(row["var_fermion"], sm ** 2, delta=0.05)
        self.assertAlmostEqual(row["var_gauge"], sg ** 2, delta=0.05)
        self.assertAlmostEqual(row["var_marginal"], sg ** 2 + sm ** 2, delta=0.06)
        self.assertAlmostEqual(row["var_joint"], row["var_marginal"] + row["noise"], places=10)
        self.assertAlmostEqual(row["cov"], 0.0, delta=0.03)
        self.assertEqual(row["measurements"], 5)
        self.assertTrue(0 < row["noise_err"] < 0.1)


def same(a, b):
    """Equality of tensors, numbers, lists and dicts of them (bitwise for tensors)."""
    if torch.is_tensor(a) or torch.is_tensor(b):
        return torch.is_tensor(a) and torch.is_tensor(b) and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


class FloorTest(unittest.TestCase):
    def trainer(self):
        trainer = FermionCNFREXTrainer(clover_field(1), None, defect_mask=line_defect(G2), ladder=[0.0, 0.5, 1.0],
                                       batch_size=2, seed=2, U=SUN_haar(G2.link_shape(6)[:-1],
                                                                       generator=torch.Generator().manual_seed(1)),
                                       **PHYSICS)
        trainer.thermalize(1)
        return trainer

    def test_fixed_phi_trajectory_keeps_phi_and_conserves_the_hamiltonian(self):
        trainer = self.trainer()
        phi, U = trainer.fermion.phi.clone(), trainer.x.clone()
        dH = []
        for n in (4, 8):
            hmc = FermionREXTarget(trainer.rex.qcd, tau=0.5, n_steps=n).hmc()
            _, _, d = fixed_phi_trajectory(hmc, U.clone(), torch.Generator().manual_seed(3))
            dH.append(d.abs())
            self.assertTrue(torch.equal(trainer.fermion.phi, phi))
        self.assertTrue(torch.equal(trainer.x, U))
        self.assertGreater(float(dH[0].max()), 1e-6)
        self.assertLess(float(dH[1].max()), float(dH[0].max()) / 2.5)  # second order: ~1/4

    def test_floor_sample_and_summary(self):
        trainer = self.trainer()
        U, phi = trainer.x.clone(), trainer.fermion.phi.clone()
        rows = trainer.floor_sample(2, torch.Generator().manual_seed(4))
        self.assertTrue(torch.equal(trainer.x, U) and torch.equal(trainer.fermion.phi, phi))
        self.assertEqual(tuple(rows.shape), (6, len(FLOOR_KEYS)))
        torch.testing.assert_close(rows[:, 0], defect_action(trainer.rex.qcd, U, trainer.rex.parameters()))
        self.assertFalse(torch.equal(rows[:, 1], rows[:, 2]))  # independent momenta
        # replay: both replicas start from U, the second with the generator where the first left it
        replay, hmc, params = torch.Generator().manual_seed(4), trainer.rex.target.hmc(), trainer.rex.parameters()
        for column in (1, 2):
            V = U.clone()
            for _ in range(2):
                V, _, _ = fixed_phi_trajectory(hmc, V, replay)
            torch.testing.assert_close(rows[:, column], defect_action(trainer.rex.qcd, V, params), rtol=1e-8, atol=1e-8)
        self.assertTrue(bool(((rows[:, 3] >= 0) & (rows[:, 3] <= 1)).all()))
        # zero trajectories: both replicas are U itself, the floor is the whole variance
        rows0 = trainer.floor_sample(0, torch.Generator().manual_seed(4))
        labels = trainer.labels()
        summary = phi_floor_summary(labels, rows0[:, 0], rows0[:, 1], rows0[:, 2], G2.volume, 3)
        for row in summary:
            self.assertAlmostEqual(row["floor_fraction"], 1.0, places=12)
        # the summary's arithmetic
        a = torch.tensor([1.0, 2.0, 4.0], dtype=torch.float64)
        b = torch.tensor([2.0, 1.0, 5.0], dtype=torch.float64)
        row = phi_floor_summary(torch.zeros(3), a, a, b, 2.0, 1)[0]
        mean = 0.5 * (a.mean() + b.mean())
        self.assertAlmostEqual(row["floor"], float(((a - mean) * (b - mean)).sum() / 2) / 2.0, places=12)
        self.assertAlmostEqual(row["var_dcS"], float(a.var()) / 2.0, places=12)


class MeasureFieldsTest(unittest.TestCase):
    def test_measurement_leaves_the_trainer_alone(self):
        field = clover_field(5)
        trainer = FermionCNFREXTrainer(field, torch.optim.Adam(field.parameters(), lr=1e-2),
                                       defect_mask=line_defect(G2), ladder=[0.0, 0.5, 1.0], batch_size=2, seed=4,
                                       **PHYSICS)
        trainer.thermalize(2)
        trainer.warmup(1)
        zero = clover_field(1, zero=True)  # (seeds the global generator: before the snapshot)
        before = (trainer.x.clone(), trainer.labels().clone(), trainer.fermion.phi.clone(),
                  trainer.generator.get_state(), trainer.rex.swap_generator.get_state(),
                  copy.deepcopy(trainer.fermion.stats), torch.get_rng_state())
        results, labels, counter = measure_fields(trainer, [field, zero], flow_steps=2,
                                                  phi_draws=2, phi_gradient=True,
                                                  generator=torch.Generator().manual_seed(9))
        after = (trainer.x, trainer.labels(), trainer.fermion.phi, trainer.generator.get_state(),
                 trainer.rex.swap_generator.get_state(), trainer.fermion.stats, torch.get_rng_state())
        for name, a, b in zip(("links", "labels", "phi", "generator", "swap generator", "stats", "global rng"),
                              before, after):
            self.assertTrue(same(a, b), name)
        self.assertTrue(torch.equal(labels, trainer.labels()))
        self.assertEqual(len(results), 2)
        trained, zero = results
        for e in zero["edges"]:
            self.assertAlmostEqual(e["acceptance_flow"], e["acceptance_plain"], delta=1e-8)
        self.assertTrue(any(abs(e["acceptance_flow"] - e["acceptance_plain"]) > 1e-5 for e in trained["edges"]))
        self.assertEqual(float(zero["phi"]["xi_fermion_var"].abs().max()), 0.0)
        self.assertGreater(float(trained["phi"]["xi_fermion_var"].min()), 0.0)
        self.assertEqual(len(trained["phi_gradient"]["noise"]), 3)
        # S_pf once, 2 flowed moves per interior chain, 2 draws x 2 solves with gradient, per field
        self.assertGreater(counter.solves, 0)
        self.assertEqual(counter.unconverged_solves, 0)


# ---- driver ---------------------------------------------------------------------------------------
BASE = ["--D", "2", "--T", "4", "--L", "4", "--N", "3", "--beta", "5.0", "--kappa", "0.18", "--tau", "0.5",
        "--n-steps", "2", "--n-gauge-substeps", "2", "--device", "cpu", "--quiet", "--defect-size", "2",
        "--time-slice", "1", "--space-slice", "1", "--batch-size", "2", "--warmup", "1", "--therm", "1",
        "--seed", "3"]
TRAIN = ["--architecture", "clover-chair", "--hidden-dim", "4", "--depth", "1", "--loop-max", "1",
         "--save-every", "1", "--lr", "5e-2"]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "main" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_csv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def evaluation_flags(run, out, measurements=2):
    return ["--phase", "evaluate", "--fields", f"init={run / 'cnf_initial.pt'},trained={run / 'cnf_checkpoint.pt'}",
            "--measurements", str(measurements), "--flow-steps", "2", "--phi-noise-draws", "2",
            "--phi-floor-trajectories", "1", "--output-dir", str(out)]


class EvaluateDriverTest(unittest.TestCase):
    def check_outputs(self, out, replicas):
        summary = json.loads((out / "evaluation.json").read_text())
        self.assertEqual(summary["measurements"], 2)  # rewritten after every measurement: the last count
        names = [f["name"] for f in summary["fields"]]
        self.assertEqual(names, ["init", "trained"])
        init, trained = summary["fields"]
        self.assertEqual(init["epoch"], 0)
        for edge in init["edges"]:  # the zero field: the plain swap, up to the solver tolerance of S_pf
            self.assertAlmostEqual(edge["gain"], 1.0, delta=1e-6)
        self.assertTrue(any(abs(edge["gain"] - 1.0) > 1e-4 for edge in trained["edges"]))
        self.assertEqual(len(trained["edges"]), replicas - 1)
        rows = read_csv(out / "phi_noise.csv")
        self.assertEqual(len(rows), 2 * replicas)
        for row in rows:
            if row["field"] == "init":  # zero field: xi_f = 0 for every phi
                self.assertEqual(float(row["noise"]), 0.0)
            else:
                self.assertGreater(float(row["noise"]), 0.0)
        self.assertEqual(len(read_csv(out / "flowed_swaps.csv")), 2 * 2 * (replicas - 1))
        pinn = read_csv(out / "pinn.csv")
        self.assertEqual(len(pinn), 2 * replicas)
        for row in pinn:
            if row["field"] == "init":
                self.assertEqual(float(row["pinn_fermion"]), 0.0)
                self.assertEqual(float(row["pinn"]), float(row["pinn_gauge"]))
            else:
                self.assertGreater(float(row["pinn_fermion"]), 0.0)
        floor = read_csv(out / "phi_floor.csv")
        self.assertEqual(len(floor), replicas)
        self.assertTrue(all(float(r["var_dcS"]) > 0 for r in floor))
        self.assertEqual(summary["phi_floor_trajectories"], 1)
        self.assertTrue((out / "phi_noise_chains.csv").exists() and (out / "flowed_work_chains.csv").exists())
        self.assertGreater(summary["cost"]["solves"], 0)
        self.assertLess(summary["cost"]["max_residual"], 1e-8)

    def test_single_process(self):
        driver = _load("main_pg_fermions")
        with tempfile.TemporaryDirectory() as tmp:
            run, out = Path(tmp) / "run", Path(tmp) / "eval"
            driver.main([*BASE, *TRAIN, "--replicas", "3", "--epochs", "2", "--output-dir", str(run)])
            driver.main([*BASE, "--replicas", "3", *evaluation_flags(run, out), "--phi-noise-gradient"])
            self.check_outputs(out, 3)
            self.assertEqual(len(read_csv(out / "phi_noise_gradient.csv")), 2 * 2 * 3)
            with self.assertRaisesRegex(SystemExit, "evaluation"):
                driver.main([*BASE, "--replicas", "3", *evaluation_flags(run, out)])
            # a run killed during its second measurement keeps the tables of the first
            original, calls = driver.measure_fields, []

            def dies_second(*a, **k):
                calls.append(1)
                if len(calls) == 2:
                    raise RuntimeError("killed")
                return original(*a, **k)

            killed = Path(tmp) / "killed"
            with mock.patch.object(driver, "measure_fields", dies_second):
                with self.assertRaisesRegex(RuntimeError, "killed"):
                    driver.main([*BASE, "--replicas", "3", *evaluation_flags(run, killed, measurements=3)])
            self.assertEqual(json.loads((killed / "evaluation.json").read_text())["measurements"], 1)
            self.assertTrue((killed / "pinn.csv").exists())
            with self.assertRaisesRegex(SystemExit, "phase evaluate"):
                driver.main([*BASE, *TRAIN, "--replicas", "3", "--epochs", "1", "--output-dir", str(Path(tmp) / "x"),
                             "--phi-noise-draws", "2"])
            with self.assertRaisesRegex(SystemExit, "differ"):  # another defect than the fields'
                driver.main([*BASE, "--replicas", "3", *evaluation_flags(run, Path(tmp) / "eval2"), "--time-slice", "2"])


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _worker(rank, world_size, port, argv):
    # CPU workers on a GPU node: hide the GPUs before the first backward pass, or the autograd engine
    # starts its CUDA device threads then and a worker can abort at exit while they initialise
    # ("CUDA error: driver shutting down", seen on Leonardo under load)
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), LOCAL_RANK=str(rank),
                      WORLD_SIZE=str(world_size), LOCAL_WORLD_SIZE=str(world_size), OMP_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if os.uname().sysname == "Darwin" else "lo")
    torch.set_num_threads(1)
    _load("main_pg_fermions").main(argv)


@unittest.skipIf(os.environ.get("NEOQCD_SKIP_GLOO"), "NEOQCD_SKIP_GLOO set")
class DistributedEvaluateTest(EvaluateDriverTest):
    def test_single_process(self):  # the parent's test, not repeated here
        pass

    def test_two_ranks(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, out = Path(tmp) / "run", Path(tmp) / "eval"
            common = [*BASE, "--replicas", "2", "--parameter-min", "0.5"]
            mp.spawn(_worker, args=(2, _free_port(), [*common, *TRAIN, "--epochs", "2", "--output-dir", str(run)]),
                     nprocs=2)
            mp.spawn(_worker, args=(2, _free_port(), [*common, *evaluation_flags(run, out), "--phi-noise-gradient"]),
                     nprocs=2)
            self.check_outputs(out, 2)


if __name__ == "__main__":
    unittest.main()
