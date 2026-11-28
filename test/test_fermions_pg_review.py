"""Tests of the review of the fermionic PG code (reviewer `revpg`, against fermions 3b58a36), adopted.

- `SurvivorTest`, `DistributedSurvivorTest`: each kills one mutation that the other PG tests let
  through (ids of the review's mutation_harness.py): M01 --loss-tol reaches the loss solves, M02
  updates_per_replica trajectories, M03 swap parity, M04 per-sample kappa in chunks, M05 the
  trajectory solve watch, M06 gradient clipping, M08 loss at the post-swap labels, M10 a non-finite
  xi vetoes the update; on three Gloo ranks (NEOQCD_SKIP_GLOO=1 skips) M07 rank-distinct run
  streams, M09 the MIN reduction of the finite flag, M11 an explicit uneven ladder.
- `FindingTest`: regression tests of the findings fixed after the review: M1 the job script always
  resumes (a run killed before its first checkpoint), m1 every drift evaluation is chunk-sized, m3 a
  truncated last metrics line is dropped on resume, m7 the driver stops after consecutive epochs
  without an update.
- `NumbersTest`: the agreement with the dense reference (printed with NEOQCD_TEST_VERBOSE=1),
  asserted at 1e-11 (measured ~1e-13 on the Mac on 20 November).
CPU, complex128, 2D 4 x 4 SU(3).
"""

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from neoqcd.fermions._gauge import SUN_haar
from neoqcd.fermions.pg import (
    DistributedFermionCNFREXTrainer,
    FermionCNFREXTrainer,
    defect_ladder_action,
    fermion_path_gradient_loss,
    pseudofermion_pg_term,
)
from neoqcd.fermions.pseudofermion import TwoFlavourWilson
from test.test_fermions_pg import CASES, dense_xi_and_gradient, make_term, haar, u_dependent_tangent
from test.test_fermions_pg_driver import BASE, metrics
from test.test_fermions_pg_loss import setup, small_field
from test.test_fermions_pg_training import G2, PHYSICS, _environment, _free_port, line_defect, make_field

ROOT = Path(__file__).resolve().parents[1]
VERBOSE = bool(os.environ.get("NEOQCD_TEST_VERBOSE"))


def build(optimizer=None, field_seed=1, **overrides):
    """(field, single-process trainer) on the 3-rung ladder of test_fermions_pg_training, from Haar
    links (at the cold start U = 1 the field and its parameter gradient vanish: a rejected first
    trajectory would make the assertions below depend on the acceptance)."""
    field = make_field(field_seed)
    if optimizer is None:
        optimizer = torch.optim.Adam(field.parameters(), lr=1e-2)
    else:
        optimizer = optimizer(field.parameters())
    options = dict(defect_mask=line_defect(G2), ladder=[0.0, 0.5, 1.0], batch_size=2, seed=5)
    options.update(PHYSICS)
    options.update(overrides)
    batch = len(options["ladder"]) * options["batch_size"]
    options.setdefault("U", SUN_haar(G2.link_shape(batch)[:-1], generator=torch.Generator().manual_seed(77)))
    return field, FermionCNFREXTrainer(field, optimizer, **options)


def poison_xi(trainer):
    """Make the trainer's loss return a NaN xi on its first chain (the loss itself stays finite)."""
    original = trainer._loss

    def poisoned(U, t):
        result = original(U, t)
        xi = result["xi"].clone()
        xi[0] = float("nan")
        return dict(result, xi=xi)

    trainer._loss = poisoned


class SurvivorTest(unittest.TestCase):
    """Each test kills one surviving mutation of the single-process trainer or of the loss."""

    def test_loss_tol_reaches_the_two_loss_solves(self):
        # M01: pg.py `_TrainerBase._loss` passes tol=self.loss_tol; no existing test sets it
        _, tight = build()
        _, loose = build(loss_tol=1e-4)
        for trainer in (tight, loose):
            trainer.thermalize(2)
        a, b = tight.step(), loose.step()
        self.assertLess(a["loss_max_residual"], 1e-10)
        self.assertGreater(b["loss_max_residual"], 1e-8)  # stopped at 1e-4, not at the term's 1e-12
        self.assertLess(b["loss_max_residual"], 1e-3)  # within convergence_limit(1e-4)
        self.assertLess(b["loss_cg_iter"], a["loss_cg_iter"])
        self.assertLess(b["trajectory_max_residual"], 1e-10)  # the HMC keeps the term's tolerances

    def test_updates_per_replica_is_the_number_of_trajectories(self):
        # M02: `_sweep` runs updates_per_replica - 1 trajectories before the REX step; always 1 in the tests
        _, one = build()
        _, three = build(updates_per_replica=3)
        a, b = one.step(), three.step()
        self.assertEqual(b["trajectory_solves"], 3 * a["trajectory_solves"])

    def test_even_odd_swap_parity_reaches_the_rex(self):
        # M03: swap_parity is forwarded to FermionREX; always "alternating" in the tests
        _, alternating = build()
        _, both = build(swap_parity="even_odd")
        alternating.step()
        both.step()
        self.assertEqual(alternating.rex.link_proposed.tolist(), [2, 0])
        self.assertEqual(both.rex.link_proposed.tolist(), [2, 2])

    def test_chunks_with_a_per_sample_kappa(self):
        # M04: `_slice_kappa` slices a (B,) kappa with the chunk; the only chunked test has a scalar kappa
        gen = torch.Generator().manual_seed(3)
        U = SUN_haar(G2.link_shape(2)[:-1], generator=gen)
        term = TwoFlavourWilson(torch.tensor([0.20, 0.17], dtype=torch.float64), G2, solver_tol=1e-13)
        term.refresh(U, gen)
        field = small_field(scale=0.05)
        action = defect_ladder_action(G2, 5.0, line_defect(G2))
        t = torch.tensor([0.3, 0.7], dtype=torch.float64)
        whole = fermion_path_gradient_loss(field, action, term, U, t)
        parts = fermion_path_gradient_loss(field, action, term, U, t, chunk_size=1)
        torch.testing.assert_close(parts["xi_fermion"], whole["xi_fermion"], rtol=1e-10, atol=1e-14)
        torch.testing.assert_close(parts["loss"], whole["loss"], rtol=1e-9, atol=1e-13)
        # the second kappa matters: the same chain at the first one has another xi_f
        common = TwoFlavourWilson(0.20, G2, solver_tol=1e-13)
        common.phi = term.phi
        other = fermion_path_gradient_loss(field, action, common, U, t)["xi_fermion"]
        self.assertGreater(float((other[1] - whole["xi_fermion"][1]).abs()), 1e-6 * float(whole["xi_fermion"][1].abs()))

    def test_trajectory_watch_sees_the_hmc_solves(self):
        # M05: TrajectorySolveWatch feeds trajectory_max_residual / trajectory_unconverged_solves
        _, trainer = build()
        trainer.thermalize(1)
        m = trainer.step()
        self.assertIsNotNone(m["trajectory_max_residual"])
        self.assertGreater(m["trajectory_max_residual"], 0.0)
        self.assertLess(m["trajectory_max_residual"], 1e-10)
        _, starved = build(max_iter=2, on_unconverged="ignore")
        m = starved.step()
        self.assertGreater(m["trajectory_unconverged_solves"], 0)
        self.assertEqual(m["loss_unconverged_solves"], 2)
        self.assertGreater(m["trajectory_max_residual"], 1e-9)
        self.assertEqual(m["unconverged_solves"], m["trajectory_unconverged_solves"] + 2)

    def test_gradient_clipping_bounds_the_update(self):
        # M06: grad_clip_norm; plain SGD with lr 1 moves the parameters by the clipped gradient
        max_norm = 1e-8
        field, trainer = build(optimizer=lambda p: torch.optim.SGD(p, lr=1.0), grad_clip_norm=max_norm)
        trainer.thermalize(2)
        before = [p.detach().clone() for p in field.parameters()]
        m = trainer.step()
        moved = float(torch.sqrt(sum((p.detach() - b).square().sum() for p, b in zip(field.parameters(), before))))
        self.assertTrue(m["optimizer_updated"])
        self.assertGreater(m["grad_norm"], 10.0 * max_norm)  # the norm before clipping is reported
        self.assertGreater(moved, 0.0)
        self.assertLessEqual(moved, max_norm * (1.0 + 1e-9))

    def test_loss_is_evaluated_at_the_post_swap_labels(self):
        # M08: nothing pins that the single-process loss uses the labels after the swaps
        field, trainer = build(batch_size=4)
        trainer.thermalize(3)
        for _ in range(20):
            trainer._sweep()
            pre = trainer.rex.trajectory_labels_history[-1]
            post = trainer.rex.labels.clone()
            if bool((pre != post).any()):
                break
        else:
            self.fail("no swap was accepted in 20 sweeps")
        trainer.optimizer.zero_grad(set_to_none=True)
        loss = trainer._backward()["loss"].detach()

        def loss_at(labels):
            t = trainer.rex.ladder[labels].reshape(-1)
            return fermion_path_gradient_loss(field, trainer.action, trainer.fermion, trainer.x, t)["loss"].detach()

        torch.testing.assert_close(loss, loss_at(post), rtol=1e-10, atol=1e-14)
        self.assertFalse(torch.allclose(loss, loss_at(pre), rtol=1e-6, atol=0.0))

    def test_a_non_finite_xi_vetoes_the_update(self):
        # M10: `finite` includes xi (xi is not in the graph: the loss and the gradients stay finite)
        field, trainer = build()
        trainer.thermalize(1)
        poison_xi(trainer)
        before = [p.detach().clone() for p in field.parameters()]
        m = trainer.step()
        self.assertFalse(m["optimizer_updated"])
        for p, b in zip(field.parameters(), before):
            self.assertTrue(torch.equal(p.detach(), b))


# ---- three Gloo ranks ----------------------------------------------------------------------------
def _review_worker(rank, world_size, port):
    _environment(rank, world_size, port)  # (hides the GPUs: see test_fermions_pg_training._environment)
    dist.init_process_group("gloo")
    try:
        field = make_field(7)
        optimizer = torch.optim.SGD(field.parameters(), lr=1e-2)
        ladder = torch.tensor([0.0, 0.3, 1.0], dtype=torch.float64)  # not evenly spaced
        trainer = DistributedFermionCNFREXTrainer(
            field, optimizer, rank=rank, world_size=world_size, defect_mask=line_defect(G2), ladder=ladder,
            batch_size=2, seed=11, **PHYSICS)
        # M11: the explicit ladder reaches ParallelTempering
        assert torch.allclose(trainer.parameters.cpu(), ladder, rtol=0, atol=1e-12), trainer.parameters
        local = trainer.pt.local_parameters.cpu().to(torch.float64)
        assert torch.allclose(local, ladder[rank].expand(2), rtol=0, atol=1e-12), local
        # M07: the run streams (momenta, eta, Metropolis) differ between the ranks
        # [: :]
        clone = torch.Generator()
        clone.set_state(trainer.generator.get_state())
        draws = trainer._gather(torch.randn(4, generator=clone, dtype=torch.float64)).view(world_size, 4)
        for a in range(world_size):
            for b in range(a + 1, world_size):
                assert not torch.equal(draws[a], draws[b]), f"ranks {a} and {b} share the run stream"
        # M09: a non-finite xi on rank 1 alone vetoes the update on every rank (identical fields)
        trainer.thermalize(1)
        if rank == 1:
            poison_xi(trainer)
        before = [p.detach().clone() for p in field.parameters()]
        m = trainer.step()
        assert not m["optimizer_updated"], f"rank {rank} updated the field"
        for p, b in zip(field.parameters(), before):
            assert torch.equal(p.detach(), b), f"rank {rank}: the field moved"
    finally:
        dist.destroy_process_group()


@unittest.skipIf(os.environ.get("NEOQCD_SKIP_GLOO"), "NEOQCD_SKIP_GLOO set")
class DistributedSurvivorTest(unittest.TestCase):
    def test_ladder_streams_and_finite_flag_on_three_ranks(self):
        mp.spawn(_review_worker, args=(3, _free_port()), nprocs=3, join=True)


# ---- findings fixed after the review --------------------------------------------------------------
def _driver():
    for path in (ROOT / "src", ROOT / "main"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    spec = importlib.util.spec_from_file_location("main_pg_fermions", ROOT / "main" / "main_pg_fermions.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FindingTest(unittest.TestCase):
    def test_finding_m1_chunk_size_bounds_every_drift_evaluation(self):
        # finding m1: pg.py:478 evaluates the live drift on the whole batch whatever chunk_size is
        U, term, _ = setup(kappa=0.2)
        field = small_field(scale=0.05)
        action = defect_ladder_action(G2, 5.0, line_defect(G2))
        t = torch.tensor([0.3, 0.7], dtype=torch.float64)
        seen = []
        original = field.drift

        def recording(value, time):
            seen.append(int(value.shape[0]))
            return original(value, time)

        field.drift = recording
        fermion_path_gradient_loss(field, action, term, U, t, chunk_size=1)
        self.assertEqual(max(seen), 1, f"batch sizes of the drift evaluations: {seen}")

    def test_finding_m3_resume_drops_a_truncated_last_metrics_line(self):
        # finding m3: main_pg_fermions.py:411-412 json.loads every line; a line cut by a kill raises
        driver = _driver()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "a"
            driver.main([*BASE, "--replicas", "2", "--epochs", "1", "--output-dir", str(out)])
            with open(out / "metrics.jsonl", "a") as handle:
                handle.write('{"epoch": 2, "losses_by_r')  # the job was killed inside the write
            driver.main([*BASE, "--replicas", "2", "--epochs", "2", "--output-dir", str(out), "--resume"])
            self.assertEqual([m["epoch"] for m in metrics(out)], [1, 2])

    def test_finding_M1_job_script_resumes_a_run_killed_before_its_first_checkpoint(self):
        # finding M1: the job script passes --resume only when the checkpoint exists; the driver then
        # refuses the directory (metrics.jsonl of the killed run) although --resume would start afresh
        driver = _driver()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "a"
            out.mkdir()
            (out / "metrics.jsonl").write_text(json.dumps({"epoch": 1}) + "\n")  # killed before save-every
            flags = [*BASE, "--replicas", "2", "--epochs", "1", "--output-dir", str(out)]
            with self.assertRaisesRegex(SystemExit, "previous run"):  # what the script runs today
                driver.main(flags)
            driver.main([*flags, "--resume"])  # what it should run: a fresh start
            self.assertEqual([m["epoch"] for m in metrics(out)], [1])
        script = (ROOT / "job" / "debug_pg_fermions.sh").read_text()
        self.assertNotIn('if [[ -f "${OUT}/cnf_checkpoint.pt" ]]', script)
        self.assertIn("--resume", script)

    def test_finding_m7_driver_stops_after_consecutive_skipped_updates(self):
        driver = _driver()
        original = driver.FermionCNFREXTrainer._loss

        def poisoned(trainer, U, t):
            result = original(trainer, U, t)
            xi = result["xi"].clone()
            xi[0] = float("nan")
            return dict(result, xi=xi)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "a"
            with mock.patch.object(driver.FermionCNFREXTrainer, "_loss", poisoned):
                with self.assertRaisesRegex(SystemExit, "2 consecutive epochs without an optimizer update"):
                    driver.main([*BASE, "--replicas", "2", "--epochs", "5", "--output-dir", str(out),
                                 "--max-skipped-updates", "2"])
            self.assertEqual([m["optimizer_updated"] for m in metrics(out)], [False, False])


# ---- numbers --------------------------------------------------------------------------------------
class NumbersTest(unittest.TestCase):
    def test_measured_agreement_with_the_dense_reference(self):
        # the plan quotes 1e-13 (Mac, 20 November); asserted with a margin of 100
        worst_xi, worst_g = 0.0, 0.0
        for geometry, kappa in CASES:
            for time_sign in (-1.0, 1.0):
                U, gen = haar(geometry, 2, 11)
                term = make_term(geometry, kappa, time_sign, U, gen)
                velocity = u_dependent_tangent(geometry, 2, 5)
                out = pseudofermion_pg_term(U, term, velocity, tol=1e-14)
                xi, g = dense_xi_and_gradient(U, term.phi, term.kappa, geometry, time_sign, velocity)
                dxi = float(((out["xi"] - xi).abs() / xi.abs()).max())
                dg = float((out["gradient"] - g).abs().max() / g.abs().max())
                worst_xi, worst_g = max(worst_xi, dxi), max(worst_g, dg)
                if VERBOSE:
                    print(f"D={geometry.D} time_sign={time_sign:+.0f}: relative deviation of xi {dxi:.2e}, "
                          f"of the gradient (max entry) {dg:.2e}")
        self.assertLess(worst_xi, 1e-11)
        self.assertLess(worst_g, 1e-11)


if __name__ == "__main__":
    unittest.main()
