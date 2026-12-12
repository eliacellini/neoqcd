"""main/main_hmc.py --csw (clover Wilson fermions, reference path) on 2D 4 x 4 and 2^4 SU(3), CPU.

What is checked: the option's refusals; --csw 0 is the plain Wilson run bitwise (same rows, same
checkpoint); a clover run is the trajectory of `CloverHamiltonian` built by hand from the same seed
(so kappa, c_sw, the substeps and the boundary phase reach the Hamiltonian); --exact-logdet measures
the clover determinant; c_sw is in the resume key (old checkpoints count as c_sw = 0).
"""

import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SPEC = importlib.util.spec_from_file_location("main_hmc", ROOT / "main" / "main_hmc.py")
MAIN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MAIN)

from neoqcd.fermions._gauge import SUN_haar  # noqa: E402
from neoqcd.fermions.clover import (  # noqa: E402
    CloverDeterminantTerm,
    CloverHamiltonian,
    TwoFlavourClover,
    log_det_clover_two_flavour,
)
from neoqcd.fermions.hmc import HMC, WilsonGaugeAction  # noqa: E402
from neoqcd.fermions.io import load_state  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402
from neoqcd.fermions.pseudofermion import TwoFlavourHamiltonian  # noqa: E402

# --reference: the solver defaults of before 12 December (the new defaults: test_fermions_driver_defaults)
COMMON = ["--reference", "--D", "2", "--T", "4", "--L", "4", "--N", "3", "--beta", "2.0", "--batch", "2",
          "--tau", "0.5", "--n-steps", "3", "--n-gauge-substeps", "2", "--device", "cpu",
          "--seed", "7", "--start", "hot", "--quiet"]
WILSON = COMMON + ["--fermions", "wilson", "--kappa", "0.12"]
CLOVER = WILSON + ["--csw", "1.3"]
DETERMINISTIC = ("traj", "replica", "therm", "plaquette", "dH", "accepted", "exp_mdH", "logdet",
                 "solves", "cg_iter", "cg_iter_replica")


def _rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


class MainHMCCloverTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_refusals(self):
        cases = ((["--fast"], "reference torch path"),
                 (["--fast", "--kernel", "loop"], "--kernel"),
                 (["--fast", "--kernel", "cpu", "--md-kernels", "all"], "--md-kernels"),
                 (["--kernel", "cuda"], "--kernel"),
                 (["--kappa-heavy", "0.08"], "--kappa-heavy"),
                 (["--dd-blocks", "4"], "--dd-blocks"))
        for extra, text in cases:
            with self.subTest(extra=extra), self.assertRaisesRegex(SystemExit, text):
                MAIN.parse_args(CLOVER + extra)
        for bad in ("-0.5", "nan", "inf"):
            with self.subTest(csw=bad), self.assertRaisesRegex(SystemExit, "finite and >= 0"):
                MAIN.parse_args(WILSON + ["--csw", bad])
        with self.assertRaisesRegex(SystemExit, "--fermions wilson"):
            MAIN.parse_args(COMMON + ["--fermions", "staggered", "--mass", "0.3", "--csw", "1"])
        with self.assertRaisesRegex(SystemExit, "--fermions wilson"):
            MAIN.parse_args(COMMON + ["--fermions", "none", "--csw", "1"])
        # c_sw = 0 is plain Wilson: accepted with every path
        args = MAIN.parse_args(WILSON + ["--csw", "0", "--fast"])
        self.assertEqual(args.csw, 0.0)
        self.assertEqual(MAIN.parse_args(WILSON).csw, 0.0)

    def test_csw_zero_is_the_wilson_run_bitwise(self):
        a, b = self.tmp / "a", self.tmp / "b"
        MAIN.main(WILSON + ["--n-traj", "3", "--exact-logdet", "--out", str(a)])
        MAIN.main(WILSON + ["--csw", "0", "--n-traj", "3", "--exact-logdet", "--out", str(b)])
        ra, rb = _rows(a / "observables.csv"), _rows(b / "observables.csv")
        self.assertEqual(len(ra), 6)
        for x, y in zip(ra, rb):
            for key in DETERMINISTIC:
                self.assertEqual(x[key], y[key], key)
        self.assertEqual(json.loads((a / "checkpoint.json").read_text())["extra"],
                         json.loads((b / "checkpoint.json").read_text())["extra"])
        self.assertNotIn("csw", json.loads((b / "checkpoint.json").read_text())["extra"])
        self.assertIsNone(json.loads((b / "run_meta.json").read_text())["run"]["clover"])
        ham, fermion = MAIN.build_hamiltonian(MAIN.parse_args(WILSON + ["--csw", "0"]), Geometry(2, 4, 4, 3))
        self.assertIs(type(ham), TwoFlavourHamiltonian)
        self.assertNotIn("_csw", MAIN.default_name(MAIN.parse_args(WILSON + ["--csw", "0"])))

    def test_clover_run_is_the_clover_hamiltonian(self):
        out = self.tmp / "clover"
        MAIN.main(CLOVER + ["--n-traj", "4", "--exact-logdet", "--out", str(out)])
        args = MAIN.parse_args(CLOVER)
        geo = Geometry(2, 4, 4, 3)
        ham, fermion = MAIN.build_hamiltonian(args, geo)
        self.assertIs(type(ham), CloverHamiltonian)
        self.assertIs(fermion, ham.fermion)
        self.assertEqual([[type(t) for t in terms] for terms, _ in ham.levels],
                         [[TwoFlavourClover], [WilsonGaugeAction, CloverDeterminantTerm]])
        self.assertIn("_csw1.3_", MAIN.default_name(args))
        # the same chain by hand: hot start and trajectories from the run's generator
        gen = torch.Generator().manual_seed(7)
        U = SUN_haar(geo.link_shape(2)[:-1], dtype=torch.cdouble, generator=gen)
        ref = CloverHamiltonian(2.0, 0.12, 1.3, geo, n_gauge_substeps=2, time_sign=-1.0, solver_tol=1e-10,
                                max_iter=5000)
        hmc = HMC(geo, ref, tau=0.5, n_steps=3, integrator=["omelyan", "omelyan"])
        rows = _rows(out / "observables.csv")
        for t in range(4):
            U, acc, dH, stats = hmc.trajectory(U, gen)
            ld = log_det_clover_two_flavour(U, 0.12, 1.3, geo, method="dense_matrix")
            for b in range(2):
                r = rows[2 * t + b]
                self.assertAlmostEqual(float(r["plaquette"]), stats["plaquette"][b].item(), places=12)
                self.assertAlmostEqual(float(r["dH"]), dH[b].item(), delta=1e-9 * max(1.0, abs(dH[b].item())))
                self.assertEqual(int(r["accepted"]), int(acc[b]))
                self.assertAlmostEqual(float(r["logdet"]), ld[b].item(), places=9)
        meta = json.loads((out / "run_meta.json").read_text())
        self.assertEqual(meta["run"]["clover"]["csw"], 1.3)
        self.assertEqual(meta["run"]["clover"]["levels"][1][0], ["WilsonGaugeAction", "CloverDeterminantTerm"])
        self.assertEqual(json.loads((out / "checkpoint.json").read_text())["extra"]["csw"], 1.3)
        #   (o<
        #   //\
        #   V_/_
        # the plain Wilson chain from the same seed is another chain
        w = self.tmp / "wilson"
        MAIN.main(WILSON + ["--n-traj", "1", "--out", str(w)])
        self.assertNotEqual(_rows(w / "observables.csv")[0]["dH"], rows[0]["dH"])

    def test_resume_key(self):
        out = self.tmp / "r"
        MAIN.main(CLOVER + ["--n-traj", "2", "--checkpoint-every", "1", "--out", str(out)])
        with self.assertRaisesRegex(SystemExit, "differ"):
            MAIN.main(WILSON + ["--csw", "1.2", "--n-traj", "3", "--resume", "--out", str(out)])
        with self.assertRaisesRegex(SystemExit, "differ"):
            MAIN.main(WILSON + ["--n-traj", "3", "--resume", "--out", str(out)])
        MAIN.main(CLOVER + ["--n-traj", "3", "--resume", "--out", str(out)])
        self.assertEqual(json.loads((out / "run_meta.json").read_text())["trajectories_done"], 3)
        full = self.tmp / "full"
        MAIN.main(CLOVER + ["--n-traj", "3", "--out", str(full)])
        for x, y in zip(_rows(full / "observables.csv"), _rows(out / "observables.csv")):
            for key in DETERMINISTIC:
                self.assertEqual(x[key], y[key], key)
        self.assertTrue(torch.equal(load_state(full / "checkpoint")[0], load_state(out / "checkpoint")[0]))
        # a Wilson checkpoint (no csw in extra) resumes as c_sw = 0 only
        wil = self.tmp / "w"
        MAIN.main(WILSON + ["--n-traj", "1", "--out", str(wil)])
        with self.assertRaisesRegex(SystemExit, "differ"):
            MAIN.main(CLOVER + ["--n-traj", "2", "--resume", "--out", str(wil)])
        MAIN.main(WILSON + ["--n-traj", "2", "--resume", "--out", str(wil)])

    def test_4d_exact_logdet(self):
        """2^4 SU(3): the driver's logdet column is the dense clover log det(D^+ D) of the links."""
        out = self.tmp / "d4"
        argv = ["--D", "4", "--T", "2", "--L", "2", "--N", "3", "--beta", "5.6", "--kappa", "0.13", "--csw", "1.0",
                "--batch", "2", "--tau", "0.5", "--n-steps", "4", "--n-gauge-substeps", "2", "--device", "cpu",
                "--seed", "11", "--quiet", "--n-traj", "2", "--exact-logdet", "--out", str(out)]
        MAIN.main(argv)
        U = load_state(out / "checkpoint")[0]
        ld = log_det_clover_two_flavour(U, 0.13, 1.0, Geometry(4, 2, 2, 3), method="dense_matrix")
        rows = _rows(out / "observables.csv")[-2:]
        for b in range(2):
            self.assertAlmostEqual(float(rows[b]["logdet"]), ld[b].item(), places=9)
        meta = json.loads((out / "run_meta.json").read_text())
        self.assertGreater(meta["summary"]["acceptance"]["value"], 0.0)


if __name__ == "__main__":
    unittest.main()
