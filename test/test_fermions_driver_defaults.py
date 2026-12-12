"""The driver defaults of 12 December 2026 (main/main_hmc.py and main/main_orex_fermions.py, module docs,
"Defaults"): the validated fast options without flags, --reference for the defaults of before.

CPU, complex128, 2D SU(3), seconds:
- `HmcResolutionTest`: what plain Wilson HMC resolves to on the CPU (fast, mixed, rucg, zero guess, force
  tolerance 1e-5, no compiled kernel); the other runs (staggered, quenched, clover, Hasenbusch, DD-HMC, odd
  extents, --reference) keep the reference set; an option given wins and pulls its dependants (--no-fast,
  --precision double, --force-guess last, --kernel auto, --md-kernels without cg); with `kernel_probe`
  mocked, a CUDA device where the hop, the MD or the CG library is missing gets the parts that load and a
  note; the log line (stdout on the CPU, a WARNING for a GPU run without kernels) and run_meta.json.
- `HmcRunTest`: --reference against the explicit old flags, and the defaults against the explicit new flags:
  the same resolved options and bitwise the same observables and links.
- `HmcResumeTest`: a checkpoint of a reference run, of a --fast run of before and of a run with the new
  defaults: a launch whose defaults resolve otherwise is refused, and the message gives the flags that
  resume it (they do); another difference gets no hint.
- `OrexResolutionTest`, `OrexRunTest`: the same for main_orex_fermions.py (no --resume there): the O-REX
  defaults (sub-lattice, compact MD, gauge box, defect plaquettes, block action guess, block force
  tolerance 1e-6, the Schur difference form at 1e-5), the LOREX Schur options with --flow or an explicit
  --schur-guess, the sub-lattice options dropped with --orex-block-lattice full, and bitwise runs.
- `CudaResolutionTest` (skipped without a GPU): what the defaults resolve to on the device, from the probe.
"""

import contextlib
import importlib.util
import io
import json
import os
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

from neoqcd.fermions.io import load_state, read_observables  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "main" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MAIN = _load("main_hmc")
DRV = _load("main_orex_fermions")

BASE = ["--D", "2", "--T", "4", "--L", "4", "--N", "3", "--beta", "2.0", "--batch", "2", "--tau", "0.5",
        "--n-steps", "3", "--n-gauge-substeps", "2", "--device", "cpu", "--seed", "7", "--start", "hot", "--quiet",
        "--fermions", "wilson", "--kappa", "0.12"]
# the defaults spelled out (on the CPU: no compiled kernel), and the defaults of before (--force-guess cannot
# be given without --fast; its reference value is filled in)
NEW_FLAGS = ["--fast", "--kernel", "off", "--md-kernels", "none", "--cg-kernel", "step", "--precision", "mixed",
             "--solver", "rucg", "--force-guess", "zero", "--force-tol", "1e-5"]
OLD_FLAGS = ["--no-fast", "--kernel", "off", "--md-kernels", "none", "--cg-kernel", "step", "--precision", "double",
             "--solver", "cg"]
DETERMINISTIC = ("traj", "replica", "therm", "plaquette", "dH", "accepted", "exp_mdH", "solves", "cg_iter",
                 "cg_iter_replica", "max_residual")
RESOLVED = ("fast", "kernel", "md_kernels", "cg_kernel", "precision", "solver", "force_guess", "force_tol")
ALL = {"hop": True, "md": True, "cg": True, "reason": None}

OREX = ["--D", "2", "--T", "8", "--L", "8", "--N", "3", "--beta", "5.0", "--kappa", "0.18", "--tau", "0.5",
        "--n-steps", "2", "--n-gauge-substeps", "2", "--device", "cpu", "--quiet", "--ladder", "0,0.5,1",
        "--defect-shape", "line", "--defect-size", "2", "--n-chains", "2", "--therm", "1", "--steps", "4",
        "--seed", "11", "--block-size", "6", "--margin", "3", "--block-tau", "0.5", "--block-md-steps", "2",
        "--block-gauge-substeps", "2", "--orex-steps", "3", "--save-every", "0", "--block-tol", "1e-12"]
OREX_NEW = ["--fast", "--kernel", "off", "--md-kernels", "none", "--precision", "mixed", "--force-guess", "zero",
            "--force-tol", "1e-5", "--orex-kernel", "off", "--orex-precision", "mixed", "--orex-block-lattice", "sub",
            "--orex-md-kernels", "none", "--schur-lambda-sub", "--orex-compact-md", "--orex-gauge-box",
            "--wgauge-defect-plaquettes", "--block-action-guess", "--block-force-tol", "1e-6", "--schur-difference",
            "--schur-tol", "1e-5"]
# --block-force-tol at --block-tol is the force tolerance of the reference (None: block_tol)
OREX_OLD = ["--no-fast", "--kernel", "off", "--md-kernels", "none", "--precision", "double", "--orex-kernel", "off",
            "--orex-precision", "double", "--orex-block-lattice", "full", "--orex-md-kernels", "none",
            "--no-schur-lambda-sub", "--no-orex-compact-md", "--no-orex-gauge-box", "--no-wgauge-defect-plaquettes",
            "--no-block-action-guess", "--block-force-tol", "1e-12", "--no-schur-difference", "--schur-tol", "1e-10",
            "--no-schur-guess"]
OREX_TIMES = ("wall_s", "protocol_s", "block_s", "schur_s")

_SAVED_CACHE = None
_TMP = None


def setUpModule():
    global _SAVED_CACHE, _TMP
    _SAVED_CACHE = os.environ.get("NEOQCD_KERNEL_CACHE")
    if _SAVED_CACHE is None:
        _TMP = tempfile.TemporaryDirectory(prefix="neoqcd_kernels_")
        os.environ["NEOQCD_KERNEL_CACHE"] = _TMP.name


def tearDownModule():
    if _SAVED_CACHE is None:
        os.environ.pop("NEOQCD_KERNEL_CACHE", None)
        _TMP.cleanup()


def resolved(args):
    return {k: getattr(args, k) for k in RESOLVED}


class HmcResolutionTest(unittest.TestCase):
    def test_plain_wilson_on_the_cpu(self):
        args = MAIN.parse_args(BASE)
        self.assertEqual(resolved(args), {"fast": True, "kernel": "off", "md_kernels": [], "cg_kernel": None,
                                          "precision": "mixed", "solver": "rucg", "force_guess": "zero",
                                          "force_tol": 1e-5})
        d = args.defaults
        self.assertEqual(d["set"], "fast")
        self.assertEqual(d["filled"], {"fast": True, "precision": "mixed", "solver": "rucg", "force_guess": "zero",
                                       "force_tol": 1e-5, "kernel": "off", "md_kernels": "none", "cg_kernel": "step"})
        self.assertEqual(len(d["notes"]), 1)
        self.assertIn("no compiled kernels by default on cpu", d["notes"][0])
        # the key holds the resolved values (the fast path, mixed, rucg, zero guess, 1e-5)
        self.assertEqual(MAIN.physics_key(args)["solver"],
                         {"fast": True, "precision": "mixed", "colour_product": "auto", "check_every": 10,
                          "inner_tol": 1e-6, "max_outer": 30, "force_guess": "zero", "force_tol": 1e-5,
                          "solver": "rucg"})

    def test_reference_runs(self):
        reference = {"fast": False, "kernel": "off", "md_kernels": [], "cg_kernel": None, "precision": "double",
                     "solver": "cg", "force_guess": "last", "force_tol": None}
        common = BASE[:-4]
        cases = {"--reference": BASE + ["--reference"], "--no-fast": BASE + ["--no-fast"],
                 "staggered": common + ["--fermions", "staggered", "--mass", "0.3"],
                 "quenched": common + ["--fermions", "none"], "clover": BASE + ["--csw", "1.0"],
                 "hasenbusch": BASE + ["--kappa-heavy", "0.08"],
                 "dd": BASE + ["--T", "8", "--L", "8", "--dd-blocks", "4"], "odd": BASE + ["--T", "5"]}
        for name, argv in cases.items():
            with self.subTest(case=name):
                args = MAIN.parse_args(argv)
                self.assertEqual(resolved(args), reference)
                self.assertEqual(args.defaults["set"], "reference")
                line = MAIN.defaults_log_line(args, torch.device("cpu"))
                if name == "odd":  # the one reference run that says so: plain Wilson that cannot be fast
                    self.assertIn("odd extents", line[0])
                    self.assertFalse(line[1])
                else:
                    self.assertIsNone(line)
        # an explicit fast-only option still wins under --reference (as before 12 December)
        args = MAIN.parse_args(BASE + ["--reference", "--fast", "--precision", "mixed"])
        self.assertEqual((args.fast, args.precision, args.solver, args.force_guess), (True, "mixed", "cg", "last"))

    def test_options_given_pull_their_dependants(self):
        cases = {
            ("--precision", "double"): {"precision": "double", "solver": "cg", "force_guess": "zero", "force_tol": 1e-5},
            ("--force-guess", "last"): {"force_guess": "last", "force_tol": None, "solver": "rucg"},
            ("--force-tol", "1e-7"): {"force_guess": "zero", "force_tol": 1e-7},
            ("--kernel", "auto"): {"kernel": "auto", "md_kernels": [], "cg_kernel": None},
        }
        for extra, want in cases.items():
            with self.subTest(extra=extra), mock.patch.object(MAIN, "kernel_probe", lambda *a: dict(ALL)):
                args = MAIN.parse_args(BASE + list(extra))
                self.assertEqual({k: getattr(args, k) for k in want}, want)
        with mock.patch.object(MAIN, "kernel_probe", lambda *a: dict(ALL)):
            args = MAIN.parse_args(BASE + ["--md-kernels", "gauge_force,update"])
        self.assertEqual((args.kernel, args.md_kernels, args.cg_kernel), ("cuda", ["gauge_force", "update"], None))

    def test_missing_libraries_on_a_gpu(self):
        """kernel_probe mocked: the parts that load, a note, and a WARNING for a run on a CUDA device."""
        cases = (({"hop": False, "md": False, "cg": False, "reason": "hop: forced"}, ("off", [], None)),
                 ({"hop": True, "md": False, "cg": False, "reason": "md: forced"}, ("cuda", [], None)),
                 ({"hop": True, "md": True, "cg": False, "reason": "cg: forced"},
                  ("cuda", ["cg", "fermion_force", "gauge_force", "update"], None)),
                 (ALL, ("cuda", ["cg", "fermion_force", "gauge_force", "update"], "iter12_c3")))
        for probe, want in cases:
            with self.subTest(probe=probe), mock.patch.object(MAIN, "kernel_probe", lambda *a: dict(probe)):
                args = MAIN.parse_args(BASE)
                self.assertEqual((args.kernel, sorted(args.md_kernels), args.cg_kernel), want)
                self.assertEqual(args.defaults["notes"], [] if probe["reason"] is None else [probe["reason"]])
                line, warning = MAIN.defaults_log_line(args, torch.device("cuda"))
                self.assertEqual(warning, probe["reason"] is not None)
                self.assertEqual(line.startswith("WARNING: "), warning)

    def test_log_line_and_run_meta(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, std, err = Path(tmp) / "run", io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(std), contextlib.redirect_stderr(err):
                MAIN.main([a for a in BASE if a != "--quiet"] + ["--n-traj", "1", "--out", str(out)])
            lines = [x for x in std.getvalue().splitlines() if x.startswith("defaults")]
            self.assertEqual(len(lines), 1, std.getvalue())
            self.assertIn("--fast --precision mixed --solver rucg --force-guess zero --force-tol 1e-05 --kernel off",
                          lines[0])
            self.assertNotIn("WARNING", err.getvalue())
            meta = json.loads((out / "run_meta.json").read_text())
            self.assertEqual(meta["run"]["defaults"]["set"], "fast")
            self.assertEqual({k: meta["parameters"][k] for k in RESOLVED},
                             {"fast": True, "kernel": "off", "md_kernels": [], "cg_kernel": None, "precision": "mixed",
                              "solver": "rucg", "force_guess": "zero", "force_tol": 1e-5})


class HmcRunTest(unittest.TestCase):
    def test_reference_and_defaults_against_explicit_flags(self):
        # ['·.]   one seed for the four runs
        run = ["--therm", "1", "--n-traj", "3"]
        with tempfile.TemporaryDirectory() as tmp:
            res = {}
            for name, extra in (("reference", ["--reference"]), ("old", OLD_FLAGS), ("new", []), ("new_x", NEW_FLAGS)):
                out = Path(tmp) / name
                MAIN.main(BASE + extra + run + ["--out", str(out)])
                meta = json.loads((out / "run_meta.json").read_text())
                res[name] = (read_observables(out / "observables.csv"), load_state(out / "checkpoint")[0],
                             {k: meta["parameters"][k] for k in RESOLVED})
            for a, b in (("reference", "old"), ("new", "new_x")):
                with self.subTest(pair=(a, b)):
                    self.assertEqual(res[a][2], res[b][2])
                    for col in DETERMINISTIC:
                        np.testing.assert_array_equal(res[a][0][col], res[b][0][col], err_msg=col)
                    self.assertTrue(torch.equal(res[a][1], res[b][1]))
            self.assertEqual(res["reference"][2]["fast"], False)
            self.assertEqual(res["new"][2]["solver"], "rucg")
            # the defaults do change the run (another solver path: equal to the solver tolerance only)
            self.assertFalse(np.array_equal(res["new"][0]["dH"], res["reference"][0]["dH"]))


class HmcResumeTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def refused(self, argv):
        with self.assertRaises(SystemExit) as ctx:
            MAIN.main(argv)
        msg = str(ctx.exception)
        self.assertIn("12 December 2026", msg)
        return msg, re.search(r"`([^`]+)`", msg).group(1).split()

    def resumes(self, argv, out, n):
        MAIN.main(argv + ["--n-traj", str(n), "--resume", "--out", str(out)])
        self.assertEqual(json.loads((out / "run_meta.json").read_text())["trajectories_done"], n)

    def test_reference_checkpoint(self):
        out = self.tmp / "ref"
        MAIN.main(BASE + ["--reference", "--n-traj", "2", "--out", str(out)])
        msg, flags = self.refused(BASE + ["--n-traj", "3", "--resume", "--out", str(out)])
        self.assertEqual(flags, ["--reference"])
        self.assertIn("solver.fast: False -> True", msg)
        self.resumes(BASE + flags, out, 3)

    def test_fast_checkpoint_of_before(self):
        out = self.tmp / "fast"
        MAIN.main(BASE + ["--reference", "--fast", "--n-traj", "2", "--out", str(out)])
        _, flags = self.refused(BASE + ["--n-traj", "3", "--resume", "--out", str(out)])
        self.assertEqual(" ".join(flags), "--fast --kernel off --md-kernels none --cg-kernel step --precision double "
                                          "--colour-product auto --check-every 10 --force-guess last")
        self.resumes(BASE + flags, out, 3)

    def test_new_defaults_checkpoint(self):
        out = self.tmp / "new"
        MAIN.main(BASE + ["--n-traj", "2", "--out", str(out)])
        self.resumes(BASE, out, 3)
        _, flags = self.refused(BASE + ["--reference", "--n-traj", "4", "--resume", "--out", str(out)])
        self.assertEqual(" ".join(flags), "--fast --kernel off --md-kernels none --cg-kernel step --precision mixed "
                                          "--colour-product auto --check-every 10 --inner-tol 1e-06 --max-outer 30 "
                                          "--solver rucg --force-guess zero --force-tol 1e-05")
        self.resumes(BASE + ["--reference"] + flags, out, 4)

    def test_other_differences_have_no_hint(self):
        out = self.tmp / "kappa"
        MAIN.main(BASE + ["--n-traj", "2", "--out", str(out)])
        with self.assertRaises(SystemExit) as ctx:
            MAIN.main(BASE + ["--kappa", "0.11", "--n-traj", "3", "--resume", "--out", str(out)])
        self.assertIn("kappa", str(ctx.exception))
        self.assertNotIn("12 December", str(ctx.exception))


class OrexResolutionTest(unittest.TestCase):
    NEW = {"fast": True, "kernel": "off", "md_kernels": [], "precision": "mixed", "force_guess": "zero",
           "force_tol": 1e-5, "orex_kernel": "off", "orex_precision": "mixed", "orex_block_lattice": "sub",
           "orex_md_kernels": (), "schur_lambda_sub": True, "orex_compact_md": True, "orex_gauge_box": True,
           "wgauge_defect_plaquettes": True, "block_action_guess": True, "block_force_tol": 1e-6,
           "schur_difference": True, "schur_tol": 1e-5, "schur_guess": False}
    OLD = {"fast": False, "kernel": "off", "md_kernels": [], "precision": "double", "force_guess": "last",
           "force_tol": None, "orex_kernel": "off", "orex_precision": "double", "orex_block_lattice": "full",
           "orex_md_kernels": (), "schur_lambda_sub": False, "orex_compact_md": False, "orex_gauge_box": False,
           "wgauge_defect_plaquettes": False, "block_action_guess": False, "block_force_tol": None,
           "schur_difference": False, "schur_tol": 1e-10, "schur_guess": False}

    def options(self, args):
        return {k: getattr(args, k) for k in self.NEW}

    def test_defaults_and_reference(self):
        args = DRV.parse_args(OREX)
        self.assertEqual(self.options(args), self.NEW)
        self.assertEqual(args.defaults["set"], "fast")
        self.assertIn("no compiled kernels by default on cpu", args.defaults["notes"][0])
        self.assertEqual(self.options(DRV.parse_args(OREX + ["--reference"])), self.OLD)
        self.assertEqual(self.options(DRV.parse_args(OREX + OREX_OLD)), dict(self.OLD, block_force_tol=1e-12))
        self.assertIsNone(DRV.defaults_log_line(DRV.parse_args(OREX + ["--reference"]), torch.device("cpu")))

    def test_options_given(self):
        cases = {
            ("--orex-block-lattice", "full"): {"orex_block_lattice": "full", "schur_lambda_sub": False,
                                               "orex_compact_md": False, "orex_gauge_box": False,
                                               "schur_difference": True, "block_action_guess": True},
            ("--schur-guess",): {"schur_guess": True, "schur_difference": False, "schur_tol": 1e-6},
            ("--no-schur-difference",): {"schur_guess": True, "schur_tol": 1e-6},
            ("--no-orex-compact-md",): {"orex_compact_md": False, "orex_gauge_box": False},
            ("--no-fast",): {"fast": False, "precision": "double", "force_guess": "last", "force_tol": None,
                             "orex_precision": "mixed", "orex_block_lattice": "sub"},
        }
        for extra, want in cases.items():
            with self.subTest(extra=extra):
                args = DRV.parse_args(OREX + list(extra))
                self.assertEqual({k: getattr(args, k) for k in want}, want)
        with mock.patch.object(DRV, "kernel_probe", lambda *a: dict(ALL)):
            args = DRV.parse_args(OREX)
        self.assertEqual((args.kernel, args.orex_kernel), ("cuda", "cuda"))
        self.assertEqual(sorted(args.md_kernels), sorted(args.orex_md_kernels))
        self.assertEqual(len(args.orex_md_kernels), 4)

    def test_flow_keeps_the_lorex_schur_options(self):
        """NEO-REX: the difference form is untested with a layer, so the Schur options of LOREX."""
        neo = [a for a in OREX if a not in ("--defect-shape", "line")] + ["--D", "4", "--T", "8", "--L", "8",
                                                                            "--defect-shape", "cube"]
        args = DRV.parse_args(neo + ["--orex-steps", "1,3", "--option", "1", "--flow", "f.pt"])
        self.assertEqual((args.schur_difference, args.schur_guess, args.schur_tol), (False, True, 1e-6))
        self.assertEqual(args.orex_block_lattice, "sub")


class OrexRunTest(unittest.TestCase):
    def test_defaults_and_reference_against_explicit_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            for option, pairs in (("2", (([], OREX_NEW), (["--reference"], OREX_OLD))), ("1", (([], OREX_NEW),))):
                for a, b in pairs:
                    res = []
                    for i, extra in enumerate((a, b)):
                        out = Path(tmp) / f"o{option}_{'-'.join(a) or 'new'}_{i}"
                        DRV.main(OREX + ["--option", option] + extra + ["--out", str(out)])
                        steps = read_observables(out / "steps.csv")
                        meta = json.loads((out / "run_meta.json").read_text())
                        res.append((dict(np.load(out / "attempts.npz")), steps, meta["parameters"]))
                    with self.subTest(option=option, pair=a or "defaults"):
                        (att_a, steps_a, par_a), (att_b, steps_b, par_b) = res
                        self.assertEqual(sorted(att_a), sorted(att_b))
                        for k in att_a:
                            np.testing.assert_array_equal(att_a[k], att_b[k], err_msg=k)
                        for k in steps_a:
                            if k not in OREX_TIMES:
                                np.testing.assert_array_equal(steps_a[k], steps_b[k], err_msg=k)
                        keys = [k for k in OrexResolutionTest.NEW if k != "block_force_tol"]
                        self.assertEqual({k: par_a[k] for k in keys}, {k: par_b[k] for k in keys})
                        self.assertGreater(att_a["work"].size, 0)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class CudaResolutionTest(unittest.TestCase):
    """On the GPU the defaults are the compiled kernels the probe finds (all of them on the test node)."""

    def test_hmc_and_orex(self):
        device = torch.device("cuda")
        probe = MAIN.kernel_probe(device, 4, 4, 4, 3)
        cuda = BASE + ["--D", "4", "--T", "4", "--L", "4", "--device", "cuda"]
        args = MAIN.parse_args(cuda)
        self.assertEqual(args.kernel, "cuda" if probe["hop"] else "off")
        self.assertEqual(bool(args.md_kernels), probe["hop"] and probe["md"])
        self.assertEqual(args.cg_kernel, "iter12_c3" if probe["hop"] and probe["md"] and probe["cg"] else None)
        print(f"\ncuda probe {probe}: main_hmc --kernel {args.kernel} --md-kernels {args.md_kernels} "
              f"--cg-kernel {args.cg_kernel}")
        self.assertEqual(resolved(MAIN.parse_args(cuda + ["--reference"]))["kernel"], "off")
        neo = [a for a in OREX if a not in ("--defect-shape", "line", "--device", "cpu")]
        args = DRV.parse_args(neo + ["--D", "4", "--defect-shape", "cube", "--device", "cuda", "--option", "1"])
        self.assertEqual(args.orex_kernel, "cuda" if probe["hop"] else "off")
        self.assertEqual(len(args.orex_md_kernels), 4 if probe["hop"] and probe["md"] else 0)


if __name__ == "__main__":
    unittest.main()
