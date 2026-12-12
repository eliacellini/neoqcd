"""Regression tests of the driver findings of the review of 12 December 2026 (reports in
reports/review_2026-12-12/ of the fermions worktree; ids as there).

- B3: `io.write_npz` is atomic (a failing write keeps the previous file, no temporary left).
- B10 / 05#5: `io.source_info`, the commit in the shared `run_info` and its launch segments, the PG
  run_info.json launches after a resume (04#5).
- 05#6: a resume with another --seed is refused (main_hmc.py; the shared `refuse_other_seed`).
- 02#6: the RHMC solve key ignores --no-reuse-guess.
- B9 / 04#1 / 04#6: the PG resume comparison: another --force-tol is refused, --max-iter and an
  equivalent --action-tol are not.
- B8 / 04#2: training epoch m and evaluation measurement m are on different links at the same --seed
  (and were on the same ones with the training's seed: the test sees the finding).
- 04#4, 04#9: --checkpoint PATH outside --output-dir, options of the other phase.
- 03#3, 03#4: O-REX --flow-* without --flow, --schur-guess under --schur-difference, --overwrite
  removing region_plaquette.npz and final_config.*.
CPU, complex128, 2D 4 x 4 SU(3); a few seconds.
"""

import contextlib
import importlib.util
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "main"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from neoqcd.fermions import io as fio  # noqa: E402
from neoqcd.fermions.pg import FermionCNFREXTrainer  # noqa: E402

PG_BASE = ["--D", "2", "--T", "4", "--L", "4", "--N", "3", "--beta", "5.0", "--kappa", "0.18", "--tau", "0.5",
           "--n-steps", "2", "--n-gauge-substeps", "2", "--device", "cpu", "--quiet", "--defect-size", "2",
           "--time-slice", "1", "--space-slice", "1", "--batch-size", "2", "--warmup", "1", "--therm", "1",
           "--seed", "3", "--replicas", "3"]
PG_TRAIN = ["--architecture", "clover-chair", "--hidden-dim", "4", "--depth", "1", "--loop-max", "1",
            "--save-every", "1", "--lr", "5e-2"]
# --reference: the solver defaults of before 12 December (the new defaults: test_fermions_driver_defaults)
HMC_ARGS = ["--reference",
            "--D", "2", "--T", "4", "--L", "4", "--N", "3", "--beta", "2.0", "--batch", "2", "--tau", "0.5",
            "--n-steps", "3", "--n-gauge-substeps", "2", "--device", "cpu", "--seed", "7", "--start", "hot",
            "--quiet"]
OREX_ARGS = ["--reference",
             "--D", "2", "--T", "4", "--L", "4", "--N", "3", "--beta", "5.0", "--kappa", "0.18", "--tau", "0.5",
             "--n-steps", "2", "--n-gauge-substeps", "2", "--device", "cpu", "--quiet", "--ladder", "0,0.5,1",
             "--defect-shape", "line", "--defect-size", "2", "--n-chains", "1", "--therm", "1", "--steps", "1",
             "--seed", "11", "--block-size", "2", "--margin", "1", "--orex-steps", "1,3"]


def _load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_review", ROOT / "main" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class AtomicWriteTest(unittest.TestCase):
    def test_failed_write_keeps_the_previous_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "attempts.npz"
            fio.write_npz(path, {"work": np.arange(3.0)})

            def dies(handle, **arrays):  # a kill in the middle of the write
                handle.write(b"PK\x03\x04 partial")
                raise KeyboardInterrupt("killed")
            with mock.patch.object(fio.np, "savez", dies), self.assertRaises(KeyboardInterrupt):
                fio.write_npz(path, {"work": np.arange(5.0)})
            with np.load(path) as z:
                np.testing.assert_array_equal(z["work"], np.arange(3.0))
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["attempts.npz"])
            fio.write_npz(path, {"work": np.arange(5.0)})
            with np.load(path) as z:
                self.assertEqual(z["work"].size, 5)


class SourceInfoTest(unittest.TestCase):
    def test_commit_of_the_checkout_and_none_outside_git(self):
        info = fio.source_info()
        self.assertEqual(set(info), {"commit", "dirty", "uncommitted_changes"})
        if info["commit"] is None:
            self.skipTest("not run from a git checkout")
        self.assertRegex(info["commit"], r"^[0-9a-f]{40}$")
        self.assertIsInstance(info["dirty"], bool)
        self.assertEqual(info["dirty"], bool(info["uncommitted_changes"]))
        with tempfile.TemporaryDirectory() as tmp:
            outside = fio.source_info(tmp)
            if outside["commit"] is None:  # (unless the temporary directory lies in some repository)
                self.assertEqual(outside, {"commit": None, "dirty": None, "uncommitted_changes": None})

    def test_shared_run_info_records_the_commit_and_appends_launches(self):
        snf = _load("main_snf_fermions")
        info = snf.run_info("main/x.py", [], torch.device("cpu"))
        self.assertEqual(info["commit"], fio.source_info()["commit"])
        self.assertEqual(len(info["segments"]), 1)
        self.assertEqual(info["segments"][0]["commit"], info["commit"])
        with tempfile.TemporaryDirectory() as tmp:
            meta = Path(tmp) / "run_meta.json"
            meta.write_text(json.dumps({"run": {"started": "2026-12-01T00:00:00", "device": "cuda:0"}}))
            info = snf.run_info("main/x.py", [], torch.device("cpu"), resumed_meta=meta)
            self.assertEqual([s["started"] for s in info["segments"]][0], "2026-12-01T00:00:00")
            meta.write_text(json.dumps({"run": info}))
            again = snf.run_info("main/x.py", [], torch.device("cpu"), resumed_meta=meta)
            self.assertEqual(len(again["segments"]), 3)
            self.assertEqual(snf.run_info("main/x.py", [], torch.device("cpu"),
                                          resumed_meta=Path(tmp) / "absent.json")["segments"][0]["device"], "cpu")
        with self.assertRaisesRegex(SystemExit, "seed"):
            snf.refuse_other_seed(5, 6)
        snf.refuse_other_seed(None, 6)  # a checkpoint without a recorded seed resumes
        snf.refuse_other_seed(6, 6)


class HMCResumeTest(unittest.TestCase):
    def test_seed_refused_on_resume_and_commit_recorded(self):
        hmc = _load("main_hmc")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            args = HMC_ARGS + ["--fermions", "none", "--n-traj", "1", "--out", str(out)]
            hmc.main(args)
            run = json.loads((out / "run_meta.json").read_text())["run"]
            self.assertEqual(run["commit"], fio.source_info()["commit"])
            self.assertEqual(run["segments"][0]["commit"], run["commit"])
            other = [a if a != "7" else "8" for a in args]
            with self.assertRaisesRegex(SystemExit, "seed: 7 -> 8"):
                hmc.main(other[:-4] + ["--n-traj", "2", "--out", str(out), "--resume"])
            hmc.main(args[:-4] + ["--n-traj", "2", "--out", str(out), "--resume"])
            self.assertEqual(len(json.loads((out / "run_meta.json").read_text())["run"]["segments"]), 2)

    def test_rhmc_solve_key_ignores_no_reuse_guess(self):
        hmc = _load("main_hmc")
        rooted = HMC_ARGS + ["--fermions", "staggered", "--mass", "0.3", "--staggered-flavours", "1"]
        keys = [hmc.physics_key(hmc.parse_args(rooted + extra))["solves"] for extra in ([], ["--no-reuse-guess"])]
        self.assertEqual(keys[0], keys[1])
        self.assertFalse(keys[0]["reuse_guess"])
        plain = HMC_ARGS + ["--fermions", "staggered", "--mass", "0.3"]
        self.assertTrue(hmc.physics_key(hmc.parse_args(plain))["solves"]["reuse_guess"])


class PGConfigTest(unittest.TestCase):
    def config(self, *extra):
        pg = _load("main_pg_fermions")
        return pg, pg.build_config(pg.parse_args([*PG_BASE, *PG_TRAIN, "--fast", "--output-dir", "x", *extra]))

    def test_force_tol_refused_max_iter_and_action_tol_not(self):
        pg, saved = self.config("--force-tol", "1e-6")
        _, other = self.config("--force-tol", "1e-5")
        self.assertTrue(any("force_tol" in d for d in pg.config_differences(saved, other)))
        _, without = self.config()
        self.assertTrue(pg.config_differences(saved, without))
        _, raised = self.config("--force-tol", "1e-6", "--max-iter", "20000", "--on-unconverged", "warn")
        self.assertEqual(pg.config_differences(saved, raised), [])
        _, explicit = self.config("--force-tol", "1e-6", "--action-tol", "1e-12")  # --solver-tol 1e-10: the same
        self.assertEqual(pg.config_differences(saved, explicit), [])
        _, looser = self.config("--force-tol", "1e-6", "--action-tol", "1e-10")
        self.assertTrue(pg.config_differences(saved, looser))

    def test_options_of_the_other_phase_refused(self):
        pg = _load("main_pg_fermions")
        with self.assertRaisesRegex(SystemExit, "ignores --measurements"):
            pg.parse_args([*PG_BASE, *PG_TRAIN, "--measurements", "3", "--output-dir", "x"])
        evaluate = [*PG_BASE, "--phase", "evaluate", "--fields", "a=b", "--output-dir", "x"]
        pg.parse_args(evaluate)
        for extra in (["--lr", "1e-2"], ["--architecture", "smearing"], ["--resume"], ["--pg-action", "full"]):
            with self.subTest(extra=extra), self.assertRaisesRegex(SystemExit, "ignores"):
                pg.parse_args(evaluate + extra)


class PGRunTest(unittest.TestCase):
    """One training (two launches) and two evaluations on 2D 4 x 4: B8, 04#4, 04#5."""

    def test_evaluation_chains_launches_and_checkpoint_guard(self):
        pg = _load("main_pg_fermions")
        original = FermionCNFREXTrainer._sweep
        seen = []

        def spy(self):
            result = original(self)
            seen.append(self.rex.U.detach().clone())
            return result

        def sweeps(argv, seed_rule=None):
            seen.clear()
            with contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch.object(FermionCNFREXTrainer, "_sweep", spy))
                if seed_rule is not None:  # the evaluation's chains from another seed rule
                    stack.enter_context(mock.patch.object(pg, "evaluation_seed", seed_rule))
                pg.main(argv)
            return list(seen)

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            # [: :]  warmup sweep, then one sweep per epoch / per measurement
            train = sweeps([*PG_BASE, *PG_TRAIN, "--epochs", "2", "--output-dir", str(run)])
            evaluate = [*PG_BASE, "--phase", "evaluate", "--fields", f"trained={run / 'cnf_checkpoint.pt'}",
                        "--measurements", "2", "--flow-steps", "1"]
            new = sweeps([*evaluate, "--output-dir", str(Path(tmp) / "eval")])
            old = sweeps([*evaluate, "--output-dir", str(Path(tmp) / "eval_old")], seed_rule=lambda seed: seed)
            self.assertEqual((len(train), len(new), len(old)), (3, 3, 3))
            for m, (a, b, c) in enumerate(zip(train, new, old)):
                self.assertTrue(torch.equal(a, c), f"sweep {m}: the training's seed gives the training's links")
                self.assertFalse(torch.equal(a, b), f"sweep {m}: evaluation on the training's links")
                self.assertGreater(float((a - b).abs().max()), 1e-3)
            summary = json.loads((Path(tmp) / "eval" / "evaluation.json").read_text())
            self.assertEqual(summary["config"]["chain_seed"], pg.evaluation_seed(3))
            self.assertNotEqual(pg.evaluation_seed(3), 3)

            # run_info.json: one launch, then a resume appends a second
            info = json.loads((run / "run_info.json").read_text())
            self.assertEqual(info["commit"], fio.source_info()["commit"])
            self.assertEqual(len(info["launches"]), 1)
            pg.main([*PG_BASE, *PG_TRAIN, "--epochs", "3", "--output-dir", str(run), "--resume"])
            info = json.loads((run / "run_info.json").read_text())
            self.assertEqual(len(info["launches"]), 2)
            self.assertEqual(info["launches"][-1]["started"], info["started"])

            # --checkpoint PATH outside --output-dir, which holds a run: refused without --overwrite
            other = Path(tmp) / "other"
            other.mkdir()
            (other / "metrics.jsonl").write_text(json.dumps({"epoch": 1}) + "\n")
            with self.assertRaisesRegex(SystemExit, "outside --output-dir"):
                pg.main([*PG_BASE, *PG_TRAIN, "--epochs", "4", "--output-dir", str(other),
                         "--checkpoint", str(run / "cnf_checkpoint.pt")])


class OREXDriverTest(unittest.TestCase):
    def test_flow_options_need_flow_and_schur_guess_dropped(self):
        orex = _load("main_orex_fermions")
        for extra in (["--flow-tol", "1e-8"], ["--flow-seed", "3"], ["--flow-k1"],
                      ["--flow-flags=--nf-layer-type residual"]):
            with self.subTest(extra=extra), self.assertRaisesRegex(SystemExit, "need --flow"):
                orex.parse_args(OREX_ARGS + extra)
        self.assertTrue(orex.parse_args(OREX_ARGS + ["--schur-guess"]).schur_guess)
        args = orex.parse_args(OREX_ARGS + ["--schur-guess", "--schur-difference"])
        self.assertFalse(args.schur_guess)
        self.assertTrue(args.schur_difference)

    def test_overwrite_removes_the_optional_outputs(self):
        orex = _load("main_orex_fermions")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            out.mkdir()
            names = ("steps.csv", "region_plaquette.npz", "final_config.pt", "final_config.json")
            for name in names[1:]:
                (out / name).write_text("old")
            with self.assertRaisesRegex(SystemExit, re.escape("region_plaquette.npz")):
                orex.main(OREX_ARGS + ["--out", str(out)])
            (out / "steps.csv").write_text("old")

            class Stop(Exception):
                pass
            with mock.patch.object(orex, "build_orex", side_effect=Stop), self.assertRaises(Stop):
                orex.main(OREX_ARGS + ["--out", str(out), "--overwrite"])
            self.assertEqual([n for n in names if (out / n).exists()], [])


if __name__ == "__main__":
    unittest.main()
