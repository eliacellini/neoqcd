"""Fused kernels in the fermionic REX (`QCDAction(fast=True, kernel=..., md_kernels=...)`,
`rex.FermionREXTarget.hmc` -> `fused_hmc.FusedHMC`, main/main_rex_fermions.py --kernel / --md-kernels),
and the start / time-limit options of main/main_rex_fermions.py (--start-repeat, --max-run-minutes).

The kernel chains run on the CPU emulation (host build of the same source, "cpu" target; skipped when
it cannot be built) against the same REX with the fused hop alone: dH within 1e-9, the same swap and
accept decisions, plaquettes within 1e-10 (the MD kernels agree with the torch code to rounding, not
bitwise; doc/fermions.md 5b). The CUDA twin runs the same comparison on a GPU (skipped without one).
"""

import contextlib
import importlib.util
import io
import json
import os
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

from neoqcd.fermions import fused as F  # noqa: E402
from neoqcd.fermions import fused_hmc as M  # noqa: E402
from neoqcd.fermions._gauge import SUN_haar  # noqa: E402
from neoqcd.fermions.action import (ParametricFastTwoFlavourWilson, ParametricFusedTwoFlavourWilson,  # noqa: E402
                                    QCDAction)
from neoqcd.fermions.hmc import HMC, WilsonGaugeAction  # noqa: E402
from neoqcd.fermions.io import read_observables, save_state  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402
from neoqcd.fermions.rex import FermionREX, FermionREXTarget  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name + "_kernels_test", ROOT / "main" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


REX = _load("main_rex_fermions")

G2 = Geometry(2, 4, 4, 3)
G4 = Geometry(4, 4, 2, 3)  # 2^3 x 4
BETA, KAPPA = 5.0, 0.18
LADDER = (0.0, 0.5, 1.0)
TOL = dict(solver_tol=1e-12, action_tol=1e-13)
LATTICE = ["--D", "2", "--T", "4", "--L", "4", "--N", "3", "--beta", "5.0", "--kappa", "0.18",
           "--tau", "0.5", "--n-steps", "2", "--n-gauge-substeps", "2", "--device", "cpu", "--quiet",
           "--solver-tol", "1e-12", "--action-tol", "1e-13"]
REXARGS = ["--ladder", "0,0.5,1", "--defect-shape", "line", "--defect-size", "2", "--n-chains", "2", "--seed", "5"]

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


def _cpu_reason():
    for status in (F.backend_status("cpu"), M.md_backend_status("cpu")):
        if not status[0]:
            return status[1]
    return None


def defect_mask(g):
    """Two time links at t = 0 (as test_fermions_rex.py), layout of utils.Defect."""
    d = torch.zeros((g.D,) + g.lattice, dtype=torch.double)
    d[(0, 0, slice(0, 2)) + (0,) * (g.D - 2)] = 1.0
    return torch.stack((1.0 - d, d), dim=0)


class QCDActionFusedOptionsTest(unittest.TestCase):
    """The fused options of QCDAction: guards, and which terms they select (no compiled kernel needed)."""

    def test_guards(self):
        g = G2
        base = dict(beta=BETA, kappa=KAPPA, defect_mask=defect_mask(g))
        for kw in (dict(kernel="loop"),  # needs fast
                   dict(fast=True, md_kernels="all"),  # needs a kernel
                   dict(fast=True, link_layout="soa"),  # needs a kernel
                   dict(fast=True, kernel="loop", md_kernels="all"),  # needs a compiled kernel
                   dict(fast=True, kernel="cpu", md_kernels="gauge")):  # unknown component
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                QCDAction(g, "bc", **base, **kw)
        plain = QCDAction(g, "bc", **base, fast=True, kernel="off")
        self.assertIs(type(plain.fermion), ParametricFastTwoFlavourWilson)
        self.assertIs(type(plain.gauge_term()), WilsonGaugeAction)
        self.assertIsNone(plain.md_hmc_target())
        self.assertIs(type(FermionREXTarget(plain).hmc()), HMC)

    def test_selected_terms(self):
        """kernel="loop" (torch, no build): the fused parametric term, a plain gauge term and HMC;
        md components pick the fused gauge term, the fused integrator and the force / CG targets."""
        g = G2
        base = dict(beta=BETA, kappa=KAPPA, defect_mask=defect_mask(g), fast=True)
        loop = QCDAction(g, "bc", **base, kernel="loop")
        self.assertIsInstance(loop.fermion, ParametricFusedTwoFlavourWilson)
        self.assertIsInstance(loop.fermion, ParametricFastTwoFlavourWilson)  # same cache rules (action.py)
        self.assertEqual(loop.fermion.kernel, "loop")
        self.assertIs(type(loop.gauge_term()), WilsonGaugeAction)
        self.assertIs(type(FermionREXTarget(loop).hmc()), HMC)
        qcd = QCDAction(g, "bc", **base, kernel="cpu", md_kernels="gauge_force,update", md_target="cpu",
                        link_layout="site")
        self.assertEqual(qcd.fermion.link_layout, "site")
        self.assertIsInstance(qcd.gauge_term(), M.FusedWilsonGaugeAction)
        self.assertEqual(qcd.gauge_term()._choice.target, "cpu")
        self.assertEqual(qcd.md_hmc_target(), "cpu")
        h = FermionREXTarget(qcd).hmc()
        self.assertIsInstance(h, M.FusedHMC)
        self.assertEqual(h._choice.target, "cpu")
        self.assertIsNone(qcd.fermion._force_choice.target)  # fermion_force not requested
        self.assertIsNone(qcd.fermion._cg_choice.target)
        full = QCDAction(g, "bc", **base, kernel="cpu", md_kernels="all", md_target="cpu")
        self.assertEqual(full.fermion._force_choice.target, "cpu")
        self.assertEqual(full.fermion._cg_choice.target, "cpu")
        torch_md = QCDAction(g, "bc", **base, kernel="cpu", md_kernels="all", md_target=None)  # auto fallback
        self.assertIs(type(torch_md.gauge_term()), WilsonGaugeAction)
        self.assertIs(type(FermionREXTarget(torch_md).hmc()), HMC)


def _run_rex(g, steps, device="cpu", **kw):
    """A FermionREX of 2 chains on LADDER from Haar links (seeded), `steps` steps; the REX, the step
    stats and the Hamiltonian-holding integrators built in the last step."""
    gen = torch.Generator(device=device).manual_seed(17)
    U = SUN_haar(g.link_shape(len(LADDER) * 2)[:-1], generator=torch.Generator().manual_seed(3)).to(device)
    rex = FermionREX(g, BETA, KAPPA, defect_mask(g).to(device), LADDER, n_chains=2, tau=0.5, n_steps=3,
                     n_gauge_substeps=2, U=U, swap_seed=9, fast=True, **TOL, **kw)
    made = []
    original = FermionREXTarget.hmc

    def spy(target):
        h = original(target)
        made.append(h)
        return h
    stats = []
    with mock.patch.object(FermionREXTarget, "hmc", spy):
        for _ in range(steps):
            stats.append(rex.step(gen))
    return rex, stats, made


class FusedREXChainTest(unittest.TestCase):
    """REX with md_kernels (each component and all) reproduces the REX with the fused hop alone, on the
    host build: dH to 1e-9, the same swap and accept decisions, plaquettes to 1e-10; the kernels ran."""

    @classmethod
    def setUpClass(cls):
        reason = _cpu_reason()
        if reason is not None:
            raise unittest.SkipTest(f"host build unavailable: {reason}")

    def assert_same_chain(self, ref, out):
        (a, sa, _), (b, sb, _) = ref, out
        for x, y in zip(a.exp_minus_dH_history, b.exp_minus_dH_history):
            dh_a, dh_b = -torch.log(x), -torch.log(y)
            self.assertLess(float((dh_a - dh_b).abs().max()), 1e-9)
        for x, y in zip(a.labels_history, b.labels_history):
            self.assertTrue(torch.equal(x, y))
        for x, y in zip(a.plaquette_history, b.plaquette_history):
            self.assertLess(float((x - y).abs().max()), 1e-10)
        self.assertEqual([s["hmc_acceptance"] for s in sa], [s["hmc_acceptance"] for s in sb])
        self.assertEqual([s["link_accepted"] for s in sa], [s["link_accepted"] for s in sb])

    def test_components_reproduce_the_fused_hop_chain(self):
        for g in (G2, G4):
            ref = _run_rex(g, 4, kernel="cpu")
            self.assertGreater(sum(sum(s["link_accepted"]) for s in ref[1]), 0)  # swaps happen
            for md in ["all"] + list(M.MD_COMPONENTS):
                with self.subTest(geometry=g, md=md):
                    out = _run_rex(g, 4, kernel="cpu", md_kernels=md, md_target="cpu", md_strict=True)
                    self.assert_same_chain(ref, out)
                    rex, _, made = out
                    want = set(M.MD_COMPONENTS) if md == "all" else {md}
                    h = made[-1]
                    self.assertEqual(isinstance(h, M.FusedHMC), "update" in want)
                    if "update" in want:
                        self.assertEqual(h.kernel_used, "cpu")
                        self.assertGreater(h.last_counts["move_fused"] + h.last_counts["move_kernel"], 0)
                    gauge = h.hamiltonian.levels[1][0][0]
                    self.assertEqual(isinstance(gauge, M.FusedWilsonGaugeAction), "gauge_force" in want)
                    if "gauge_force" in want:
                        self.assertEqual(gauge.kernel_used, "cpu")
                        self.assertEqual(tuple(gauge.plaquette_weights[(0, 1)].shape)[0], rex.B)  # per-rung bc
                    self.assertEqual(rex.qcd.fermion.force_kernel_used,
                                     "cpu" if "fermion_force" in want else "torch")
                    # CG iterations through FusedCGStep over the run (cg_kernel_used describes the last
                    # solve only, which may start converged from the reused guess: 0 iterations)
                    cg_calls = sum(step.calls for step in rex.qcd.fermion._cg_steps.values())
                    self.assertEqual(cg_calls > 0, "cg" in want)

    def test_fused_hop_agrees_with_the_fast_operator(self):
        """The fused hop (host build) against the --fast operator: the same chain to the solver
        tolerance (dH to 1e-8, same decisions)."""
        ref = _run_rex(G2, 3)
        out = _run_rex(G2, 3, kernel="cpu", md_kernels="all", md_target="cpu")
        for x, y in zip(ref[0].exp_minus_dH_history, out[0].exp_minus_dH_history):
            self.assertLess(float((torch.log(x) - torch.log(y)).abs().max()), 1e-8)
        for x, y in zip(ref[0].labels_history, out[0].labels_history):
            self.assertTrue(torch.equal(x, y))


class CudaREXChainTest(unittest.TestCase):
    """CUDA twin: REX on 4^4 with --kernel cuda and every MD kernel against the fused hop alone."""

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("no CUDA device")
        for ok, why in (F.backend_status("cuda"), M.md_backend_status("cuda")):
            if not ok:
                raise unittest.SkipTest(f"cuda kernels unavailable: {why}")

    def test_cuda_md_kernels_reproduce_the_fused_hop_chain(self):
        g = Geometry(4, 4, 4, 3)
        dev = torch.device("cuda", torch.cuda.current_device())
        ref = _run_rex(g, 3, device=dev, kernel="cuda")
        out = _run_rex(g, 3, device=dev, kernel="cuda", md_kernels="all", md_target="cuda", md_strict=True)
        for x, y in zip(ref[0].exp_minus_dH_history, out[0].exp_minus_dH_history):
            self.assertLess(float((torch.log(x) - torch.log(y)).abs().max()), 1e-9)
        for x, y in zip(ref[0].labels_history, out[0].labels_history):
            self.assertTrue(torch.equal(x, y))
        self.assertEqual(out[2][-1].kernel_used, "cuda")
        self.assertEqual(out[0].qcd.fermion.force_kernel_used, "cuda")


def _rows(path):
    return read_observables(Path(path) / "observables.csv")


class DriverKernelsTest(unittest.TestCase):
    """main_rex_fermions.py --kernel / --md-kernels: argument rules, records, resume key, chain."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_argument_checks_and_old_key(self):
        for extra in (["--kernel", "cpu"],  # needs --fast
                      ["--fast", "--md-kernels", "all"],  # needs --kernel
                      ["--fast", "--link-layout", "soa"],  # needs --kernel
                      ["--fast", "--kernel", "loop", "--md-kernels", "all"],  # needs a compiled kernel
                      ["--fast", "--kernel", "cpu", "--md-kernels", "gauge"]):  # unknown component
            with self.subTest(extra=extra), self.assertRaises(SystemExit), \
                    contextlib.redirect_stderr(io.StringIO()):
                REX.parse_args(LATTICE + REXARGS + extra)
        args = REX.parse_args(LATTICE + REXARGS + ["--fast", "--kernel", "cpu", "--md-kernels", "cg,update"])
        self.assertEqual(args.md_kernels, ["update", "cg"])
        self.assertEqual(args.link_layout, F.DEFAULT_LINK_LAYOUT)
        key = REX.physics_key(args, {"resolved": "cpu"}, "cpu")
        self.assertEqual(key["resolved_kernels"], {"hop": "cpu", "md": "cpu"})
        self.assertEqual(key["md_kernels"], ["update", "cg"])
        plain = REX.parse_args(LATTICE + REXARGS + ["--fast"])
        self.assertFalse({"kernel", "link_layout", "md_kernels", "resolved_kernels"} & set(REX.physics_key(plain)))
        self.assertEqual(REX.kernel_kwargs(plain, None), {})

    def test_md_kernels_run_records_and_resume_key(self):
        reason = _cpu_reason()
        if reason is not None:
            self.skipTest(f"host build unavailable: {reason}")
        base = LATTICE + REXARGS + ["--fast", "--kernel", "cpu", "--therm", "1", "--checkpoint-every", "2"]
        ref, out = self.tmp / "ref", self.tmp / "md"
        REX.main(base + ["--steps", "4", "--out", str(ref)])
        REX.main(base + ["--md-kernels", "all", "--steps", "4", "--out", str(out)])
        a, b = _rows(ref), _rows(out)
        np.testing.assert_allclose(a["plaquette"], b["plaquette"], rtol=0, atol=1e-10)
        np.testing.assert_array_equal(a["swap_accepted"], b["swap_accepted"])
        np.testing.assert_array_equal(a["hmc_acceptance"], b["hmc_acceptance"])
        run = json.loads((out / "run_meta.json").read_text())["run"]
        self.assertEqual(run["fused_kernel"]["resolved"], "cpu")
        self.assertEqual(run["md_kernels"]["target"], "cpu")
        self.assertEqual(run["md_kernels"]["requested"], list(M.MD_COMPONENTS))
        self.assertIsNone(json.loads((ref / "run_meta.json").read_text())["run"]["md_kernels"])
        side = json.loads((out / "checkpoint.json").read_text())
        self.assertEqual(side["extra"]["physics"]["resolved_kernels"], {"hop": "cpu", "md": "cpu"})
        self.assertGreater(json.loads((out / "run_meta.json").read_text())["summary"]
                           ["seconds_per_step_per_configuration"], 0)
        for other in (["--md-kernels", "gauge_force"], [], ["--kernel", "off"]):  # the last --kernel wins
            with self.subTest(other=other), self.assertRaises(SystemExit):
                REX.main(base + other + ["--steps", "6", "--out", str(out), "--resume"])
        REX.main(base + ["--md-kernels", "all", "--steps", "6", "--out", str(out), "--resume"])
        self.assertEqual(int(_rows(out)["step"].max()), 6)


class DriverStartAndTimeLimitTest(unittest.TestCase):
    """--start-repeat (a checkpoint with fewer configurations than the batch) and --max-run-minutes."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_start_repeat(self):
        src = SUN_haar(G2.link_shape(2)[:-1], generator=torch.Generator().manual_seed(1))
        prefix = self.tmp / "source" / "checkpoint"
        prefix.parent.mkdir()
        save_state(prefix, src, geometry=G2, beta=BETA, fermions="wilson", kappa=KAPPA, trajectory=7)
        argv = LATTICE + REXARGS + ["--start-config", str(prefix), "--steps", "0"]  # B = 6 > 2
        with self.assertRaises(SystemExit) as caught:
            REX.main(argv + ["--out", str(self.tmp / "refused")])
        self.assertIn("2 configurations, 6 needed", str(caught.exception))
        with self.assertRaises(SystemExit):
            REX.parse_args(LATTICE + REXARGS + ["--start-repeat"])  # needs --start-config
        out = self.tmp / "repeat"
        REX.main(argv + ["--start-repeat", "--out", str(out)])
        U = torch.load(out / "checkpoint.pt")
        U = U["U"] if isinstance(U, dict) else U
        self.assertEqual(U.shape[0], 6)
        for b in range(6):
            self.assertTrue(torch.equal(U[b], src[b % 2]), b)
        self.assertIn("repeated", json.loads((out / "run_meta.json").read_text())["run"]["start_source"])

    def test_max_run_minutes_stops_with_a_checkpoint_and_resumes(self):
        # [:·:]  a tiny time limit: the first step always runs, then the run stops
        common = LATTICE + REXARGS + ["--therm", "1", "--steps", "3", "--checkpoint-every", "0"]
        full, part = self.tmp / "full", self.tmp / "part"
        REX.main(common + ["--out", str(full)])
        result = REX.main(common + ["--max-run-minutes", "1e-9", "--out", str(part)])
        self.assertEqual(torch.load(part / "rex_state.pt")["n_steps_done"], 1)
        meta = json.loads((part / "run_meta.json").read_text())
        self.assertFalse(meta["finished"])
        self.assertEqual(meta["steps_done"], 1)
        self.assertEqual(result["summary"]["steps_total"], 1)
        REX.main(common + ["--out", str(part), "--resume"])
        self.assertTrue(json.loads((part / "run_meta.json").read_text())["finished"])
        a, b = _rows(full), _rows(part)
        # as test_fermions_main_snf_rex: the CG initial guess is not checkpointed (solver-tolerance level)
        np.testing.assert_allclose(a["plaquette"], b["plaquette"], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(a["swap_accepted"], b["swap_accepted"])
        with self.assertRaises(SystemExit):
            REX.parse_args(LATTICE + REXARGS + ["--max-run-minutes", "-1"])


if __name__ == "__main__":
    unittest.main()
