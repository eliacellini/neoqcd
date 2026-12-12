"""main/main_hmc.py --start-config: a run started from the gauge field of another run's checkpoint
(2D 8x8 SU(3), N_f = 2 Wilson, plain HMC source; a DD-HMC run from it; a few seconds per test)."""

import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SPEC = importlib.util.spec_from_file_location("main_hmc_start", ROOT / "main" / "main_hmc.py")
MAIN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MAIN)

from neoqcd.fermions.hmc import HMC  # noqa: E402
from neoqcd.fermions.io import load_state, read_observables  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402
from neoqcd.fermions.pseudofermion import TwoFlavourHamiltonian  # noqa: E402

LATTICE = ["--D", "2", "--T", "8", "--L", "8", "--N", "3"]
# --reference: the solver defaults of before 12 December (the new defaults: test_fermions_driver_defaults)
PHYSICS = ["--beta", "5.0", "--fermions", "wilson", "--kappa", "0.2", "--tau", "0.5", "--n-steps", "2",
           "--n-gauge-substeps", "2", "--device", "cpu", "--quiet", "--reference"]
SOURCE = LATTICE + PHYSICS + ["--batch", "4", "--seed", "3", "--start", "hot", "--n-traj", "2"]
DETERMINISTIC = ("traj", "replica", "therm", "plaquette", "dH", "accepted", "exp_mdH", "solves", "cg_iter",
                 "cg_iter_replica", "max_residual", "shift_0", "shift_1")


def _rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


class StartConfigTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.src = self.tmp / "source_run"
        MAIN.main(SOURCE + ["--out", str(self.src)])
        self.U_src, self.meta_src, _ = load_state(self.src / "checkpoint")

    def tearDown(self):
        self._tmp.cleanup()

    # [' .]  its own seed, someone else's links
    def start(self, *extra, batch=4, seed=5):
        return LATTICE + PHYSICS + ["--batch", str(batch), "--seed", str(seed), "--start-config", str(self.src),
                                    *extra]

    def test_loaded_field_is_the_saved_one(self):
        """The links of the new run are the source's, bitwise (the whole batch, or the replicas picked
        in the order given), whatever form of the path; the origin is in run_meta.json and the
        checkpoint; the first trajectory starts from those links (equal to HMC.trajectory on them
        with the run's own seed)."""
        out = self.tmp / "all"
        MAIN.main(self.start("--n-traj", "0", "--out", str(out)))
        U, meta, _ = load_state(out / "checkpoint")
        self.assertTrue(torch.equal(U, self.U_src))
        run = json.loads((out / "run_meta.json").read_text())
        origin = run["run"]["start"]
        prefix = str((self.src / "checkpoint").resolve())
        self.assertEqual((origin["checkpoint"], origin["trajectory"], origin["source_batch"], origin["replicas"]),
                         (prefix, 2, 4, [0, 1, 2, 3]))
        self.assertEqual(origin["sha256_pt"], hashlib.sha256((self.src / "checkpoint.pt").read_bytes()).hexdigest())
        self.assertEqual((origin["source"]["seed"], origin["source"]["kappa"]), (3, 0.2))
        self.assertEqual(run["parameters"]["start"], "checkpoint")
        self.assertEqual(meta["extra"]["start"], {"checkpoint": prefix, "replicas": None})
        self.assertEqual(meta["extra"]["start_origin"], origin)
        # replicas picked from the source batch, in the given order; the path as a prefix or a file
        for path in (self.src / "checkpoint", self.src / "checkpoint.pt", self.src / "checkpoint.json"):
            with self.subTest(path=path.name):
                out = self.tmp / f"pick_{path.name}"
                argv = LATTICE + PHYSICS + ["--batch", "2", "--seed", "5", "--start-config", str(path),
                                            "--start-replicas", "3,1", "--n-traj", "0", "--out", str(out)]
                MAIN.main(argv)
                U = load_state(out / "checkpoint")[0]
                self.assertTrue(torch.equal(U, self.U_src[[3, 1]]))
                self.assertEqual(MAIN.start_key(MAIN.parse_args(argv)), {"checkpoint": prefix, "replicas": [3, 1]})
        # the chain starts from the loaded links
        out = self.tmp / "one"
        MAIN.main(self.start("--n-traj", "1", "--out", str(out)))
        got = read_observables(out / "observables.csv")
        G = Geometry(2, 8, 8, 3)
        ham = TwoFlavourHamiltonian(5.0, 0.2, G, n_gauge_substeps=2, solver_tol=1e-10, max_iter=5000)
        _, _, dH, st = HMC(G, ham, tau=0.5, n_steps=2).trajectory(self.U_src.clone(), torch.Generator().manual_seed(5))
        self.assertEqual(got["dH"].tolist(), dH.tolist())
        self.assertEqual(got["plaquette"].tolist(), st["plaquette"].tolist())

    def test_mismatches_raise(self):
        cases = {
            "lattice and gauge group": LATTICE[:4] + ["--L", "4"] + LATTICE[6:] + PHYSICS
            + ["--batch", "4", "--start-config", str(self.src)],
            "lattice and gauge group ": LATTICE[:6] + ["--N", "2"] + PHYSICS + ["--batch", "4", "--start-config",
                                                                               str(self.src)],
            "the checkpoint has batch 4, the run --batch 3": self.start(batch=3),
            "out of range": self.start("--start-replicas", "0,4", batch=2),
            "no checkpoint": LATTICE + PHYSICS + ["--start-config", str(self.tmp / "nowhere")],
        }
        for pattern, argv in cases.items():
            with self.subTest(pattern=pattern.strip()), self.assertRaisesRegex(SystemExit, pattern.strip()):
                MAIN.main(argv + ["--n-traj", "0", "--out", str(self.tmp / "x")])
        parse = {
            "replaces --start": self.start("--start", "cold"),
            "needs --start-config": LATTICE + PHYSICS + ["--start-replicas", "0"],
            "2 replicas for --batch 3": self.start("--start-replicas", "0,1", batch=3),
            "distinct": self.start("--start-replicas", "1,1", batch=2),
            "distinct ": self.start("--start-replicas=-1,1", batch=2),
            "integers": self.start("--start-replicas", "a,b", batch=2),
        }
        for pattern, argv in parse.items():
            with self.subTest(pattern=pattern.strip()), self.assertRaisesRegex(SystemExit, pattern.strip()):
                MAIN.parse_args(argv)
        # --out whose checkpoint is the source: refused before anything is touched
        before = (self.src / "checkpoint.pt").read_bytes()
        with self.assertRaisesRegex(SystemExit, "overwrite its own source"):
            MAIN.main(self.start("--n-traj", "0", "--out", str(self.src), "--overwrite"))
        self.assertEqual((self.src / "checkpoint.pt").read_bytes(), before)
        self.assertTrue((self.src / "observables.csv").exists())

    def test_resume_and_keys(self):
        """A DD-HMC run started from two replicas of the source resumes bitwise; its resume key holds
        the start, so it resumes only with the same --start-config / --start-replicas and the source
        run never resumes with them; the default --out differs from the source run's."""
        dd = ["--dd-blocks", "4,4", "--dd-translation", "luscher", "--checkpoint-every", "2", "--start-replicas", "0,2"]
        full, part = self.tmp / "full", self.tmp / "part"
        MAIN.main(self.start(*dd, "--n-traj", "4", "--out", str(full), batch=2))
        MAIN.main(self.start(*dd, "--n-traj", "1", "--out", str(part), batch=2))
        MAIN.main(self.start(*dd, "--n-traj", "4", "--out", str(part), "--resume", batch=2))
        a, b = _rows(full / "observables.csv"), _rows(part / "observables.csv")
        self.assertEqual(len(a), 4 * 2)
        for ra, rb in zip(a, b):
            for key in DETERMINISTIC:
                self.assertEqual(ra[key], rb[key], (ra["traj"], ra["replica"], key))
        self.assertTrue(torch.equal(load_state(full / "checkpoint")[0], load_state(part / "checkpoint")[0]))
        meta = json.loads((part / "run_meta.json").read_text())
        self.assertEqual(meta["run"]["start"]["replicas"], [0, 2])  # the origin survives the resume
        self.assertEqual(meta["trajectories_done"], 4)
        # the key: without the start, with other replicas, and the source with the new run's start
        others = {"no start": LATTICE + PHYSICS + ["--batch", "2", "--seed", "5", "--start", "hot", *dd[:6]],
                  "other replicas": self.start(*dd[:6], "--start-replicas", "1,2", batch=2)}
        for name, argv in others.items():
            with self.subTest(case=name), self.assertRaisesRegex(SystemExit, "differ"):
                MAIN.main(argv + ["--n-traj", "5", "--out", str(part), "--resume"])
        with self.assertRaisesRegex(SystemExit, "differ"):
            MAIN.main(LATTICE + PHYSICS + ["--batch", "4", "--seed", "3", "--start-config", str(self.src),
                                           "--n-traj", "3", "--out", str(self.src), "--resume"])
        self.assertIsNone(load_state(self.src / "checkpoint")[1]["extra"].get("start"))  # cold/hot: no entry
        new = MAIN.parse_args(self.start(*dd, "--n-traj", "4", batch=2))
        self.assertTrue(MAIN.default_name(new).endswith("_from-source_run"))
        same_as_source = MAIN.parse_args(LATTICE + PHYSICS + ["--batch", "4", "--seed", "3", "--start-config",
                                                              str(self.src)])
        self.assertNotEqual(MAIN.default_name(same_as_source), MAIN.default_name(MAIN.parse_args(SOURCE)))
        # a note in the log when the source has other couplings (accepted: only the links are taken)
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            MAIN.main(LATTICE + ["--beta", "5.0", "--fermions", "wilson", "--kappa", "0.19", "--tau", "0.5",
                                 "--n-steps", "2", "--n-gauge-substeps", "2", "--device", "cpu", "--batch", "4",
                                 "--start-config", str(self.src), "--n-traj", "0", "--out", str(self.tmp / "k019")])
        self.assertIn("note: --start-config a run at", log.getvalue())


if __name__ == "__main__":
    unittest.main()
