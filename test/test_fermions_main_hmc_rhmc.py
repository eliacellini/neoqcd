"""main/main_hmc.py --staggered-flavours (rooted staggered RHMC, neoqcd.fermions.rhmc) on 2D 4 x 4
SU(3), where 2^(D/2) = 2 and --staggered-flavours 1 is gamma = 1/2 (CPU, a few seconds; the CUDA
case runs only with a GPU).

Checked: outputs and run_meta.json "run"."rhmc" (resolved approximations, certified errors, bias
bound), the first trajectory against RootedStaggeredHamiltonian with the library defaults (same
seed: dH bitwise), bitwise resume, the resume key (flavours and approximation settings), the
argument checks, and that the unrooted staggered run is unchanged (N_f = 2^(D/2) given or not:
bitwise the same CSV, no extra.rhmc in the checkpoint, no "rhmc" in run_meta.json).
"""

import csv
import importlib.util
import json
import math
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SPEC = importlib.util.spec_from_file_location("main_hmc_rhmc", ROOT / "main" / "main_hmc.py")
MAIN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MAIN)

from neoqcd.fermions._gauge import SUN_haar  # noqa: E402
from neoqcd.fermions.hmc import HMC  # noqa: E402
from neoqcd.fermions.io import load_state, read_observables  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402
from neoqcd.fermions.rhmc import RootedStaggeredHamiltonian, RootedStaggeredPseudofermion  # noqa: E402
from neoqcd.fermions.staggered_pseudofermion import StaggeredHamiltonian  # noqa: E402

#   (o<
#   //\     2D, N_f = 1 of 2: the smallest rooted case
#   V_/_
COMMON = ["--D", "2", "--T", "4", "--L", "4", "--N", "3", "--beta", "2.0", "--batch", "2",
          "--tau", "0.5", "--n-steps", "3", "--n-gauge-substeps", "2", "--device", "cpu",
          "--seed", "7", "--start", "hot", "--quiet"]
STAG = COMMON + ["--fermions", "staggered", "--mass", "0.3"]
RHMC = STAG + ["--staggered-flavours", "1"]
DETERMINISTIC = ("traj", "replica", "therm", "plaquette", "dH", "accepted", "exp_mdH", "logdet",
                 "solves", "cg_iter", "cg_iter_replica")


def _rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


class MainHMCRHMCTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_outputs_metadata_and_bitwise_resume(self):
        full = self.tmp / "full"
        MAIN.main(RHMC + ["--therm", "1", "--n-traj", "5", "--checkpoint-every", "3", "--exact-logdet",
                          "--out", str(full)])
        cols = read_observables(full / "observables.csv")
        self.assertEqual(cols["traj"].size, 6 * 2)
        self.assertTrue(np.all(cols["solves"] > 0) and np.all(cols["cg_iter"] > 0))
        self.assertTrue(np.all(cols["cg_iter_replica"] > 0))
        self.assertTrue(np.all(cols["solve_s"] > 0))  # the SolveTimer wraps RootedStaggeredPseudofermion._solve
        self.assertTrue(np.all(cols["max_residual"] > 0) and np.all(cols["max_residual"] < 1e-9))
        self.assertTrue(np.all(np.isfinite(cols["logdet"])))
        meta = json.loads((full / "run_meta.json").read_text())
        run = meta["run"]
        self.assertEqual(run["n_flavours"], 1)
        self.assertEqual(run["fermion_operator"], "reference")
        r = run["rhmc"]
        self.assertEqual((r["exponent"], r["n_flavours"], r["n_pf"], r["multishift_guess"]), ("1/2", "1", 1, "zero"))
        self.assertEqual((r["action"]["power"], r["heatbath"]["power"], r["force"]["power"]), ("-1/2", "1/4", "-1/2"))
        self.assertEqual((r["action"]["method"], r["heatbath"]["method"]), ("zolotarev", "remez"))
        self.assertLessEqual(r["action"]["error"], 1e-12)
        self.assertLessEqual(r["heatbath"]["error"], 1e-12)
        self.assertLessEqual(r["force"]["error"], 1e-7)
        self.assertLess(r["force"]["degree"], r["action"]["degree"])
        lo, hi = r["spectral_bounds"]
        self.assertAlmostEqual(lo, 0.09 / 1.01, places=14)
        self.assertAlmostEqual(hi, (0.09 + 4.0) * 1.01, places=12)
        n_c = 16 * 3 // 2
        self.assertAlmostEqual(r["log_weight_error_bound"], -n_c * math.log1p(-r["action"]["error"]), places=20)
        self.assertEqual((r["solver_tol"], r["action_solver_tol"]), (1e-10, 1e-12))
        self.assertEqual(meta["parameters"]["staggered_flavours"], 1)
        state = load_state(full / "checkpoint")[1]
        self.assertEqual(state["extra"]["rhmc"], MAIN.rhmc_key(MAIN.parse_args(RHMC)))
        self.assertEqual(state["extra"]["rhmc"]["exponent"], "1/2")
        self.assertIn("_nf1_", MAIN.default_name(MAIN.parse_args(RHMC)))

        part = self.tmp / "part"
        MAIN.main(RHMC + ["--therm", "1", "--n-traj", "2", "--checkpoint-every", "3", "--exact-logdet",
                          "--out", str(part)])
        MAIN.main(RHMC + ["--therm", "1", "--n-traj", "5", "--checkpoint-every", "3", "--exact-logdet",
                          "--out", str(part), "--resume"])
        a, b = _rows(full / "observables.csv"), _rows(part / "observables.csv")
        self.assertEqual(len(a), len(b))
        for ra, rb in zip(a, b):
            for key in DETERMINISTIC:
                self.assertEqual(ra[key], rb[key], (ra["traj"], key))
        self.assertTrue(torch.equal(load_state(full / "checkpoint")[0], load_state(part / "checkpoint")[0]))

    def test_first_trajectory_is_the_library_rhmc(self):
        """The driver builds RootedStaggeredHamiltonian with the library defaults: same seed, same
        hot start, same dH and plaquette (repr-exact)."""
        out = self.tmp / "one"
        MAIN.main(RHMC + ["--n-traj", "1", "--out", str(out)])
        rows = _rows(out / "observables.csv")
        geo = Geometry(2, 4, 4, 3)
        gen = torch.Generator().manual_seed(7)
        U = SUN_haar(geo.link_shape(2)[:-1], dtype=torch.cdouble, generator=gen)
        ham = RootedStaggeredHamiltonian(2.0, 0.3, geo, exponent=Fraction(1, 2), n_gauge_substeps=2)
        hmc = HMC(geo, ham, tau=0.5, n_steps=3, integrator=["omelyan", "omelyan"])
        _, accepted, dH, stats = hmc.trajectory(U, gen)
        for b in range(2):
            self.assertEqual(rows[b]["dH"], repr(float(dH[b])))
            self.assertEqual(rows[b]["plaquette"], repr(float(stats["plaquette"][b])))
            self.assertEqual(int(rows[b]["accepted"]), int(accepted[b]))

    def test_resume_key(self):
        out = self.tmp / "key"
        MAIN.main(RHMC + ["--n-traj", "2", "--out", str(out)])
        for other in (STAG, RHMC + ["--rhmc-force-approx-tol", "1e-6"], RHMC + ["--rhmc-n-pf", "2"],
                      RHMC + ["--rhmc-action-degree", "9"], RHMC + ["--rhmc-margin", "0.1"]):
            with self.subTest(resume_with=other[len(STAG):]), self.assertRaisesRegex(SystemExit, "differ"):
                MAIN.main(other + ["--n-traj", "3", "--resume", "--out", str(out)])
        MAIN.main(RHMC + ["--n-traj", "3", "--resume", "--out", str(out)])
        self.assertEqual(json.loads((out / "run_meta.json").read_text())["trajectories_done"], 3)
        # an unrooted checkpoint does not resume as RHMC
        out = self.tmp / "unrooted"
        MAIN.main(STAG + ["--n-traj", "2", "--out", str(out)])
        with self.assertRaisesRegex(SystemExit, "differ"):
            MAIN.main(RHMC + ["--n-traj", "3", "--resume", "--out", str(out)])

    def test_arguments(self):
        for argv in (STAG + ["--rhmc-n-pf", "2"],  # --rhmc-* need the rooted run
                     STAG + ["--staggered-flavours", "2", "--rhmc-force-approx-tol", "1e-6"],  # 2 = 2^(D/2): unrooted
                     COMMON + ["--fermions", "wilson", "--kappa", "0.12", "--staggered-flavours", "1"],
                     STAG + ["--staggered-flavours", "0"], STAG + ["--staggered-flavours", "3"],
                     RHMC + ["--fast"], RHMC + ["--rhmc-n-pf", "0"], RHMC + ["--rhmc-force-degree", "0"],
                     RHMC + ["--rhmc-action-approx-tol", "0"], RHMC + ["--rhmc-margin", "-0.1"],
                     RHMC + ["--on-unconverged", "warn"]):
            with self.subTest(argv=argv[len(COMMON):]), self.assertRaises(SystemExit):
                MAIN.parse_args(argv)
        # --md-kernels (staggered: gauge_force, update, 4D) is refused by the rooted run only
        stag4 = COMMON[:1] + ["4"] + COMMON[2:] + ["--fermions", "staggered", "--mass", "0.3"]
        for md in ("gauge_force", "update", "all"):
            with self.subTest(md_kernels=md), self.assertRaisesRegex(SystemExit, "RHMC runs the torch MD"):
                MAIN.parse_args(stag4 + ["--staggered-flavours", "2", "--md-kernels", md])
        self.assertEqual(MAIN.parse_args(stag4 + ["--staggered-flavours", "4", "--md-kernels", "gauge_force"]).md_kernels,
                         ["gauge_force"])
        args = MAIN.parse_args(RHMC)
        self.assertEqual((args.rhmc_n_pf, args.rhmc_action_approx_tol, args.rhmc_force_approx_tol, args.rhmc_margin),
                         (1, 1e-12, 1e-7, 0.01))
        self.assertEqual(MAIN.rhmc_key(args), {"n_flavours": 1, "exponent": "1/2", "n_pf": 1, "action_approx_tol": 1e-12,
                                               "force_approx_tol": 1e-7, "margin": 0.01, "action_degree": None,
                                               "heatbath_degree": None, "force_degree": None})
        ham, fermion = MAIN.build_hamiltonian(MAIN.parse_args(RHMC + ["--rhmc-n-pf", "2", "--rhmc-force-degree", "4",
                                                                      "--solver-tol", "1e-9", "--action-tol", "1e-11"]),
                                              Geometry(2, 4, 4, 3))
        self.assertIsInstance(fermion, RootedStaggeredPseudofermion)
        self.assertEqual((fermion.n_pf, fermion.exponent, fermion.force_approx.degree), (2, Fraction(1, 2), 4))
        self.assertEqual((fermion.solver_tol, fermion.action_solver_tol), (1e-9, 1e-11))
        self.assertEqual(ham.levels[1][1], 2)  # gauge substeps
        # N_f = 2^(D/2) given explicitly is the unrooted run
        args = MAIN.parse_args(STAG + ["--staggered-flavours", "2"])
        self.assertIsNone(args.staggered_flavours)
        self.assertIsNone(MAIN.rhmc_key(args))
        self.assertIsInstance(MAIN.build_hamiltonian(args, Geometry(2, 4, 4, 3))[0], StaggeredHamiltonian)
        # 4D: N_f = 2 is gamma = 1/2, N_f = 4 the unrooted run
        four = ["--D", "4", "--T", "4", "--L", "4", "--fermions", "staggered", "--mass", "0.1", "--device", "cpu"]
        self.assertEqual(MAIN.rhmc_key(MAIN.parse_args(four + ["--staggered-flavours", "2"]))["exponent"], "1/2")
        self.assertIsNone(MAIN.parse_args(four + ["--staggered-flavours", "4"]).staggered_flavours)

    def test_unrooted_staggered_unchanged(self):
        """No option and --staggered-flavours 2^(D/2): the same run, bitwise, with the checkpoint and
        run_meta.json of an unrooted run (no rhmc entries)."""
        outs = {}
        for name, extra in (("plain", []), ("explicit", ["--staggered-flavours", "2"])):
            outs[name] = self.tmp / name
            MAIN.main(STAG + extra + ["--n-traj", "3", "--out", str(outs[name])])
        a, b = _rows(outs["plain"] / "observables.csv"), _rows(outs["explicit"] / "observables.csv")
        self.assertEqual([[r[k] for k in DETERMINISTIC] for r in a], [[r[k] for k in DETERMINISTIC] for r in b])
        state = load_state(outs["plain"] / "checkpoint")[1]
        self.assertNotIn("rhmc", state["extra"])
        self.assertEqual(state["n_flavours"], 2)
        meta = json.loads((outs["plain"] / "run_meta.json").read_text())
        self.assertNotIn("rhmc", meta["run"])
        self.assertEqual(meta["run"]["n_flavours"], 2)
        self.assertIsNone(MAIN.physics_key(MAIN.parse_args(STAG))["rhmc"])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_cuda_run(self):
        out = self.tmp / "cuda"
        argv = [a if a != "cpu" else "cuda" for a in RHMC]
        MAIN.main(argv + ["--n-traj", "3", "--exact-logdet", "--out", str(out)])
        meta = json.loads((out / "run_meta.json").read_text())
        self.assertTrue(meta["run"]["device"].startswith("cuda"))
        cols = read_observables(out / "observables.csv")
        self.assertTrue(np.all(np.isfinite(cols["dH"])) and np.all(cols["max_residual"] < 1e-9))
        self.assertGreater(meta["summary"]["acceptance"]["value"], 0.0)


if __name__ == "__main__":
    unittest.main()
