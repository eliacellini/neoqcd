"""Tests of neoqcd.fermions.fused_hasenbusch (Hasenbusch terms on the fused kernels) against the torch code.

Targets as in test_fermions_fused_hmc: "cpu" (the kernel source built for the host, run as a loop over
the CUDA thread index; skipped without a C++ compiler) and "cuda" (the twins, skipped without a CUDA
device or nvcc). The ground truth is `fast_terms.FastRatioWilsonTerm` / `FastHeavyWilsonTerm` /
`FastHasenbuschHamiltonian` with the torch molecular dynamics, and the reference full-lattice
`hasenbusch.RatioWilsonTerm` / `HeavyWilsonTerm`. Equality is to rounding (the kernels sum in another
order); with every component off and the torch hop ("auto" on the CPU) the fused Hamiltonian is the
fast one bitwise.
Then main_hmc.py --kappa-heavy with --kernel cpu --md-kernels (CPU emulation).
"""

import contextlib
import csv
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neoqcd.fermions import fused as F  # noqa: E402
from neoqcd.fermions import fused_hmc as M  # noqa: E402
from neoqcd.fermions._gauge import SUN_haar, SUN_mul  # noqa: E402
from neoqcd.fermions.algebra import expi, random_algebra  # noqa: E402
from neoqcd.fermions.fast_terms import FastHasenbuschHamiltonian, FastHeavyWilsonTerm, FastRatioWilsonTerm  # noqa: E402
from neoqcd.fermions.fused_hasenbusch import (  # noqa: E402
    FusedHeavyWilsonTerm,
    FusedMDHasenbuschHamiltonian,
    FusedRatioWilsonTerm,
)
from neoqcd.fermions.hasenbusch import HeavyWilsonTerm, RatioWilsonTerm  # noqa: E402
from neoqcd.fermions.hmc import HMC  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402

SPEC = importlib.util.spec_from_file_location("main_hmc_hasen", ROOT / "main" / "main_hmc.py")
MAIN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MAIN)

G46 = Geometry(4, 6, 4, 3)  # 4^3 x 6, SU(3)
G42 = Geometry(4, 4, 2, 2)  # 2^3 x 4, SU(2)
G2 = Geometry(2, 6, 4, 3)  # 2D 6 x 4, SU(3)
VERBOSE = bool(os.environ.get("NEOQCD_TEST_VERBOSE"))

_SAVED_CACHE = None
_TMP = None


def setUpModule():
    """Build the kernel libraries in a temporary cache unless NEOQCD_KERNEL_CACHE is set."""
    global _SAVED_CACHE, _TMP
    _SAVED_CACHE = os.environ.get("NEOQCD_KERNEL_CACHE")
    if _SAVED_CACHE is None:
        _TMP = tempfile.TemporaryDirectory(prefix="neoqcd_kernels_")
        os.environ["NEOQCD_KERNEL_CACHE"] = _TMP.name


def tearDownModule():
    if _SAVED_CACHE is None:
        os.environ.pop("NEOQCD_KERNEL_CACHE", None)
        _TMP.cleanup()


def links(geometry, batch, seed):
    return SUN_haar(geometry.link_shape(batch)[:-1], generator=torch.Generator().manual_seed(seed))


def momenta(geometry, batch, seed):
    return random_algebra(geometry.link_shape(batch), generator=torch.Generator().manual_seed(seed))


def moved(U, seed, eps=0.2):
    return SUN_mul(expi(eps * random_algebra(U.shape, generator=torch.Generator().manual_seed(seed))), U)


def rel(a, b):
    return ((a - b).abs().max() / b.abs().max()).item()


def reason_of(target):
    if target == "cuda" and not torch.cuda.is_available():
        return "no CUDA device"
    for ok, why in (F.backend_status(target), M.md_backend_status(target)):
        if not ok:
            return why
    return None


class _Target:
    target = "cpu"
    device = "cpu"

    @classmethod
    def setUpClass(cls):
        reason = reason_of(cls.target)
        if reason is not None:
            raise unittest.SkipTest(f"{cls.target} kernels unavailable: {reason}")

    def dev(self, t):
        return t.to(self.device)

    def gen(self, seed):
        return torch.Generator(device=self.device).manual_seed(seed)

    def fused_kw(self, md=True):
        """Fused hop of the target, and every MD kernel of the terms (md=True) or none."""
        t = self.target if md else None
        return dict(kernel=self.target, strict=True, md_target=t, cg_target=t, md_strict=True)


# ---- terms ---------------------------------------------------------------------------------------
class _TermEquality(_Target):
    def test_ratio_term_equals_the_fast_and_reference_terms(self):
        """FusedRatioWilsonTerm (fused hop, CG step and force kernel) against FastRatioWilsonTerm (same
        draws) and the reference RatioWilsonTerm: phi_2, the action, its difference, the force and the
        fused kick P - c F; 4D SU(3) with per-sample kappa and 2D with per-sample kappa', both time
        signs, double and mixed precision. Solves from zero (reuse_guess=False): with the guess the force
        solve after the action solves at the same links converges before its first iteration, and
        cg_kernel_used then reports "torch" for a solve that ran no iteration."""
        for geo in (G46, G2):
            kappa = torch.tensor([0.12, 0.13], dtype=torch.float64) if geo.D == 4 else 0.20
            kh = 0.09 if geo.D == 4 else torch.tensor([0.15, 0.12], dtype=torch.float64)
            U = self.dev(links(geo, 2, 11))
            U2 = self.dev(moved(links(geo, 2, 11), 12))
            for ts in (-1.0, 1.0):
                for precision in ("double", "mixed"):
                    with self.subTest(geo=geo.lattice, time_sign=ts, precision=precision):
                        kw = dict(time_sign=ts, solver_tol=1e-12, action_tol=1e-13, reuse_guess=False)
                        fast = FastRatioWilsonTerm(kappa, kh, geo, precision=precision, **kw)
                        fused = FusedRatioWilsonTerm(kappa, kh, geo, precision=precision, **kw, **self.fused_kw())
                        fast.refresh(U, self.gen(5))
                        fused.refresh(U, self.gen(5))
                        self.assertEqual(fused.cg_kernel_used, self.target)  # the heavy refresh solve
                        self.assertLess(rel(fused.phi, fast.phi), 1e-11)
                        self.assertLess(rel(fused._refresh_action, fast._refresh_action), 1e-14)
                        self.assertLess(rel(fused.action(U2), fast.action(U2)), 1e-10)
                        self.assertLess(rel(fused.action_difference(U, U2), fast.action_difference(U, U2)), 1e-8)
                        F_fast = fast.force(U2)
                        F_fused = fused.force(U2)
                        self.assertEqual(fused.force_kernel_used, self.target)
                        self.assertEqual(fused.cg_kernel_used, self.target)
                        self.assertLess(rel(F_fused, F_fast), 1e-9)
                        P = self.dev(momenta(geo, 2, 13))
                        solves, calls = fused.stats["solves"], fused.stats["force_calls"]
                        kicked = fused.force_kick(U2, P, 0.25)
                        self.assertTrue(fused.last_kick_fused)
                        self.assertEqual(fused.stats["solves"], solves + 1)
                        self.assertEqual(fused.stats["force_calls"], calls + 1)
                        self.assertLess((kicked - (P - 0.25 * F_fast)).abs().max().item(),
                                        1e-9 * F_fast.abs().max().item())
                        if precision == "double":
                            ref = RatioWilsonTerm(kappa, kh, geo, **kw)
                            ref.refresh(U, self.gen(5))
                            self.assertLess(rel(fused.phi, ref.phi), 1e-11)
                            self.assertLess(rel(fused.action(U2), ref.action(U2)), 1e-10)
                            self.assertLess(rel(fused.force(U2), ref.force(U2)), 1e-9)
                        self.assertEqual(fused.stats["refresh_solves"], 1)

    def test_heavy_term_equals_the_fast_and_reference_terms(self):
        """FusedHeavyWilsonTerm against FastHeavyWilsonTerm and HeavyWilsonTerm (same draws): action,
        force, fused kick; inside the Hamiltonian it uses the ratio term's heavy operator, which shares
        the light operator's gathered links and their site-fastest copy. Solves from zero, as above."""
        geo = G46
        U = self.dev(links(geo, 2, 21))
        U2 = self.dev(moved(links(geo, 2, 21), 22))
        kw = dict(solver_tol=1e-12, action_tol=1e-13, reuse_guess=False)
        fast = FastHeavyWilsonTerm(0.10, geo, **kw)
        ref = HeavyWilsonTerm(0.10, geo, **kw)
        fused = FusedHeavyWilsonTerm(0.10, geo, **kw, **self.fused_kw())
        for t in (fast, ref, fused):
            t.refresh(U, self.gen(23))
        self.assertLess(rel(fused.action(U2), fast.action(U2)), 1e-10)
        self.assertLess(rel(fused.action(U2), ref.action(U2)), 1e-10)
        F_fast = fast.force(U2)
        self.assertLess(rel(fused.force(U2), F_fast), 1e-9)
        self.assertLess(rel(fused.force(U2), ref.force(U2)), 1e-9)
        self.assertEqual((fused.force_kernel_used, fused.cg_kernel_used), (self.target, self.target))
        P = self.dev(momenta(geo, 2, 24))
        kicked = fused.force_kick(U2, P, -0.5)
        self.assertTrue(fused.last_kick_fused)
        self.assertLess((kicked - (P + 0.5 * F_fast)).abs().max().item(), 1e-9 * F_fast.abs().max().item())
        # the shared operator
        ham = FusedMDHasenbuschHamiltonian(5.6, 0.13, 0.10, geo, md_kernels="all", md_target=self.target,
                                           md_strict=True, kernel=self.target, strict=True, **kw)
        light = ham.ratio.operator(U)
        heavy = ham.ratio.heavy_operator(U)
        self.assertIs(ham.heavy.operator(U), heavy)
        self.assertIs(heavy._links[0], light._links[0])
        self.assertTrue(light.compiled)
        self.assertIs(heavy._links_soa, light._links_soa)
        self.assertAlmostEqual(heavy.kappa.item(), 0.10)
        self.assertAlmostEqual(light.kappa.item(), 0.13)
        # another hop for the heavy term: it builds its own operator at kappa'
        own = FusedMDHasenbuschHamiltonian(5.6, 0.13, 0.10, geo, md_kernels="all", md_target=self.target,
                                           md_strict=True, kernel=self.target, strict=True,
                                           heavy_kwargs={"link_layout": "site"}, **kw)
        op = own.heavy.operator(U)
        self.assertIsNot(op, own.ratio.heavy_operator(U))
        self.assertEqual(op.link_layout, "site")
        self.assertAlmostEqual(op.kappa.item(), 0.10)

    def test_light_solves_run_the_cg_step_and_report_it(self):
        """Every light solve of the ratio term (action, force, force_kick) runs its iterations through
        the fused CG step (its call count grows), each force call is counted once, and cg_kernel_used
        says whether the last solve ran an iteration there: with reuse_guess the force solve after the
        action solve at the same links starts converged (guess at action_tol 1e-13, force tolerance
        1e-12), runs none and reports "torch"."""
        geo = G46
        U = self.dev(links(geo, 2, 71))
        U2 = self.dev(moved(links(geo, 2, 71), 72))
        U3 = self.dev(moved(links(geo, 2, 71), 74))
        fused = FusedRatioWilsonTerm(0.13, 0.09, geo, solver_tol=1e-12, action_tol=1e-13, reuse_guess=True,
                                     **self.fused_kw())
        fused.refresh(U, self.gen(73))
        #    __
        # <(o )___   counts the calls, not the claims
        #  ( ._> /
        #   `---'
        step = fused._cg_steps[str(U.device)]
        calls = step.calls
        self.assertGreater(calls, 0)  # the heavy solve of the heat bath
        fused.action(U2)
        self.assertGreater(step.calls, calls)
        self.assertEqual(fused.cg_kernel_used, self.target)
        calls, forces = step.calls, fused.stats["force_calls"]
        F = fused.force(U2)
        self.assertEqual(step.calls, calls)  # converged guess: no iteration
        self.assertEqual(fused.cg_kernel_used, "torch")
        self.assertEqual(fused.stats["force_calls"], forces + 1)
        self.assertTrue(bool(torch.isfinite(F).all()))
        fused.force(U3)
        self.assertGreater(step.calls, calls)
        self.assertEqual(fused.cg_kernel_used, self.target)
        calls = step.calls
        fused.force_kick(U2, self.dev(momenta(geo, 2, 75)), 0.5)
        self.assertGreater(step.calls, calls)
        self.assertEqual((fused.cg_kernel_used, fused.stats["force_calls"]), (self.target, forces + 3))

    def test_force_kernel_after_a_torch_hop(self):
        """The force kernel with a hop that is not compiled (kernel "loop": Y = X - kappa^2 H W in torch,
        the other branch of _force_fields) gives the fast term's force."""
        geo = G46
        U = self.dev(links(geo, 2, 61))
        U2 = self.dev(moved(links(geo, 2, 61), 62))
        kw = dict(solver_tol=1e-12, action_tol=1e-13, reuse_guess=False)
        fast = FastRatioWilsonTerm(0.13, 0.09, geo, **kw)
        fused = FusedRatioWilsonTerm(0.13, 0.09, geo, kernel="loop", md_target=self.target, md_strict=True, **kw)
        for term in (fast, fused):
            term.refresh(U, self.gen(63))
        self.assertLess(rel(fused.force(U2), fast.force(U2)), 1e-9)
        self.assertEqual(fused.force_kernel_used, self.target)
        self.assertFalse(fused.operator(U2).compiled)

    def test_components_off_take_the_torch_paths(self):
        """Without md targets the terms run the torch force and CG (paths reported), equal to the fast terms."""
        geo = G46
        U = self.dev(links(geo, 2, 31))
        kw = dict(solver_tol=1e-12, action_tol=1e-13)
        fused = FusedRatioWilsonTerm(0.13, 0.09, geo, **kw, **self.fused_kw(md=False))
        fast = FastRatioWilsonTerm(0.13, 0.09, geo, **kw)
        fused.refresh(U, self.gen(32))
        fast.refresh(U, self.gen(32))
        self.assertLess(rel(fused.force(U), fast.force(U)), 1e-9)
        self.assertEqual((fused.force_kernel_used, fused.cg_kernel_used), ("torch", "torch"))
        self.assertFalse(fused.fuses_kicks)


# ---- Hamiltonian and HMC -------------------------------------------------------------------------
# [' .]  one generator seed per comparison, both sides draw the same momenta and eta
def _trajectories(hmc, U, gen, n):
    dHs, accs = [], []
    for _ in range(n):
        U, acc, dH, _ = hmc.trajectory(U, gen)
        dHs.append(dH)
        accs.append(acc)
    return U, torch.stack(dHs), torch.stack(accs)


class _HMCEquality(_Target):
    KW = dict(solver_tol=1e-13, action_tol=1e-13, reuse_guess=False)

    def fused_hmc(self, layout, md_kernels="all", tau=0.5, n_steps=2, kappa=0.14, kh=0.10, geo=G46, **kw):
        sub = dict(n_heavy_substeps=2) if layout == "nested" else {}
        ham = FusedMDHasenbuschHamiltonian(5.6, kappa, kh, geo, layout=layout, n_gauge_substeps=2, md_kernels=md_kernels,
                                           md_target=self.target, md_strict=True, kernel=kw.pop("kernel", self.target),
                                           strict=True, **sub, **self.KW, **kw)
        target = ham.md_hmc_target()
        return M.FusedHMC(geo, ham, tau=tau, n_steps=n_steps, target=target, strict=target is not None)

    def fast_hmc(self, layout, tau=0.5, n_steps=2, kappa=0.14, kh=0.10, geo=G46, **kw):
        sub = dict(n_heavy_substeps=2) if layout == "nested" else {}
        ham = FastHasenbuschHamiltonian(5.6, kappa, kh, geo, layout=layout, n_gauge_substeps=2, **sub, **self.KW, **kw)
        return HMC(geo, ham, tau=tau, n_steps=n_steps)

    def test_trajectories_equal_the_fast_hamiltonian(self):
        """Nested and shared layouts, every MD kernel on, against FastHasenbuschHamiltonian with the torch
        integrator from the same seed: dH within 1e-9, the same accept decisions, links within 1e-10;
        nested: every kick fused into a force kernel, no torch kick or move."""
        for layout in ("nested", "shared"):
            with self.subTest(layout=layout):
                U0 = self.dev(links(G46, 2, 41))
                hmc = self.fused_hmc(layout)
                U1, dH1, acc1 = _trajectories(hmc, U0, self.gen(42), 2)
                U0f, dH0, acc0 = _trajectories(self.fast_hmc(layout), U0, self.gen(42), 2)
                diff = (dH1 - dH0).abs().max().item()
                if VERBOSE:
                    print(f"\nfused Hasenbusch {layout} ({self.target}): max |dH - dH(fast)| {diff:.1e}, dH {dH0.tolist()}")
                self.assertLess(diff, 1e-9)
                self.assertTrue(torch.equal(acc1, acc0))
                self.assertLess((U1 - U0f).abs().max().item(), 1e-10)
                counts = hmc.last_counts
                self.assertEqual(counts["kick_torch"] + counts["move_torch"], 0, counts)
                if layout == "nested":
                    self.assertEqual(counts["kick_kernel"], 0, counts)
                    self.assertGreater(counts["kick_fused"], 0)
                else:  # the [ratio, heavy] level: two kernel forces summed, kicked by the update kernel
                    self.assertGreater(counts["kick_kernel"], 0)
                ham = hmc.hamiltonian
                for name, path in (("ratio force", ham.ratio.force_kernel_used), ("ratio cg", ham.ratio.cg_kernel_used),
                                   ("heavy force", ham.heavy.force_kernel_used), ("heavy cg", ham.heavy.cg_kernel_used),
                                   ("gauge force", ham.gauge.kernel_used), ("update", hmc.kernel_used)):
                    self.assertEqual(path, self.target, name)

    def test_each_component_alone(self):
        """Every MD component alone (nested layout, one trajectory) gives the fast trajectory to rounding,
        and only that component runs on the target (the paths reported by the terms and the integrator)."""
        U0 = self.dev(links(G46, 2, 43))
        _, dH0, acc0 = _trajectories(self.fast_hmc("nested"), U0, self.gen(44), 1)
        for comp in M.MD_COMPONENTS:
            with self.subTest(component=comp):
                hmc = self.fused_hmc("nested", md_kernels=comp)
                _, dH1, acc1 = _trajectories(hmc, U0, self.gen(44), 1)
                self.assertLess((dH1 - dH0).abs().max().item(), 1e-9)
                self.assertTrue(torch.equal(acc1, acc0))
                ham = hmc.hamiltonian
                self.assertEqual(ham.md_hmc_target(), self.target if comp == "update" else None)
                for owner, name, path in (("fermion_force", "ratio force", ham.ratio.force_kernel_used),
                                          ("fermion_force", "heavy force", ham.heavy.force_kernel_used),
                                          ("cg", "ratio cg", ham.ratio.cg_kernel_used),
                                          ("cg", "heavy cg", ham.heavy.cg_kernel_used),
                                          ("gauge_force", "gauge force", ham.gauge.kernel_used),
                                          ("update", "update", hmc.kernel_used)):
                    self.assertEqual(path, self.target if comp == owner else "torch", name)

    def test_reversibility(self):
        """Forward then backward (P -> -P) with every kernel, solves from zero at 1e-13: U and P return
        to the start within 1e-10."""
        hmc = self.fused_hmc("nested")
        U = self.dev(links(G46, 2, 45))
        P = self.dev(momenta(G46, 2, 46))
        hmc.hamiltonian.refresh(U, self.gen(47))
        U1, P1, _ = hmc.integrate(U, P)
        U2, P2, _ = hmc.integrate(U1, -P1)
        if VERBOSE:
            print(f"\nfused Hasenbusch reversibility ({self.target}): |U2 - U| {(U2 - U).abs().max().item():.1e}, "
                  f"|P2 + P| {(P2 + P).abs().max().item():.1e}")
        self.assertLess((U2 - U).abs().max().item(), 1e-10)
        self.assertLess((P2 + P).abs().max().item(), 1e-10)

    def test_su2_and_mixed_precision(self):
        """SU(2) 2^3 x 4 and mixed precision: the fast trajectory to rounding."""
        for geo, extra in ((G42, {}), (G46, {"precision": "mixed"})):
            with self.subTest(geo=geo.lattice, **extra):
                U0 = self.dev(links(geo, 2, 48))
                _, dH0, acc0 = _trajectories(self.fast_hmc("nested", geo=geo, kappa=0.12, kh=0.09, **extra), U0,
                                             self.gen(49), 1)
                _, dH1, acc1 = _trajectories(self.fused_hmc("nested", geo=geo, kappa=0.12, kh=0.09, **extra), U0,
                                             self.gen(49), 1)
                self.assertLess((dH1 - dH0).abs().max().item(), 1e-9)
                self.assertTrue(torch.equal(acc1, acc0))


class CpuTermTest(_TermEquality, unittest.TestCase):
    target, device = "cpu", "cpu"


class CudaTermTest(_TermEquality, unittest.TestCase):
    target, device = "cuda", "cuda"


class CpuHMCTest(_HMCEquality, unittest.TestCase):
    target, device = "cpu", "cpu"


class CudaHMCTest(_HMCEquality, unittest.TestCase):
    target, device = "cuda", "cuda"


class BitwiseOffTest(unittest.TestCase):
    def test_everything_off_with_the_fast_hop_is_the_fast_hamiltonian(self):
        """md_kernels none and kernel "auto" on the CPU (the --fast hop): the trajectories of
        FastHasenbuschHamiltonian bitwise (nested and shared, double precision)."""
        kw = dict(n_gauge_substeps=2, solver_tol=1e-12, action_tol=1e-13)
        for layout in ("nested", "shared"):
            with self.subTest(layout=layout):
                sub = dict(n_heavy_substeps=2) if layout == "nested" else {}
                out = []
                for ham in (FastHasenbuschHamiltonian(5.6, 0.14, 0.10, G46, layout=layout, **sub, **kw),
                            FusedMDHasenbuschHamiltonian(5.6, 0.14, 0.10, G46, layout=layout, md_kernels="none",
                                                         kernel="auto", **sub, **kw)):
                    out.append(_trajectories(HMC(G46, ham, tau=0.5, n_steps=2), links(G46, 2, 51),
                                             torch.Generator().manual_seed(52), 2))
                self.assertTrue(torch.equal(out[0][0], out[1][0]))
                self.assertTrue(torch.equal(out[0][1], out[1][1]))

    def test_argument_validation(self):
        args = (5.0, 0.12, 0.09, G46)
        for kwargs, pattern in ((dict(heavy_kwargs={"geometry": G2}), "geometry"),
                                (dict(layout="shared", n_heavy_substeps=2), "n_heavy_substeps"),
                                (dict(md_kernels="gauge"), "unknown")):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, pattern):
                FusedMDHasenbuschHamiltonian(*args, **kwargs)
        ham = FusedMDHasenbuschHamiltonian(*args, precision="mixed", kernel="auto",
                                           heavy_kwargs={"solver_tol": 1e-8, "precision": "double"},
                                           layout="shared", n_ratio_substeps=2, n_gauge_substeps=3)
        self.assertEqual(ham.heavy.solver_tol, 1e-8)
        self.assertEqual((ham.ratio.precision, ham.heavy.precision), ("mixed", "double"))
        self.assertEqual([[type(t).__name__ for t in terms] for terms, _ in ham.levels],
                         [["FusedRatioWilsonTerm", "FusedHeavyWilsonTerm"], ["FusedWilsonGaugeAction"]])
        self.assertIsNone(ham.md_hmc_target())
        self.assertEqual(FusedMDHasenbuschHamiltonian(*args, md_kernels="all", md_target="cpu").md_hmc_target(), "cpu")

    def test_force_solve_options_refused(self):
        """force_guess "zero", force_tol and freeze=True (fast.FastTwoFlavourWilson) are refused by
        both terms and the Hamiltonian (also in heavy_kwargs); their defaults are accepted."""
        bad = (dict(force_guess="zero"), dict(force_tol=1e-7), dict(freeze=True))
        for kw in bad:
            with self.subTest(**kw):
                for build in (lambda: FusedRatioWilsonTerm(0.12, 0.09, G46, kernel="auto", **kw),
                              lambda: FusedHeavyWilsonTerm(0.09, G46, kernel="auto", **kw),
                              lambda: FusedMDHasenbuschHamiltonian(5.0, 0.12, 0.09, G46, kernel="auto", **kw),
                              lambda: FusedMDHasenbuschHamiltonian(5.0, 0.12, 0.09, G46, kernel="auto",
                                                                   heavy_kwargs=kw)):
                    with self.assertRaisesRegex(ValueError, "not supported by the Hasenbusch terms"):
                        build()
        ok = dict(force_guess="last", force_tol=None, freeze=False)
        ham = FusedMDHasenbuschHamiltonian(5.0, 0.12, 0.09, G46, kernel="auto", heavy_kwargs=dict(ok), **ok)
        for term in (ham.ratio, ham.heavy, FusedRatioWilsonTerm(0.12, 0.09, G46, kernel="auto", **ok)):
            self.assertEqual((term.force_guess, term.force_tolerance, term.freeze), ("last", term.solver_tol, False))

    def test_ratio_solver_and_cg_kernel_refused(self):
        """Review 2026-12-12, 01#1 / 02#3: the ratio term's solves ignore solver, reliable_delta and
        cg_kernel; anything but their defaults is refused, the defaults build."""
        for kw, pattern in ((dict(solver="rucg", precision="mixed"), "solver='rucg'"),
                            (dict(reliable_delta=0.2), "reliable_delta=0.2"),
                            (dict(cg_kernel="iter", cg_target="cpu"), "cg_kernel='iter'")):
            with self.subTest(**kw), self.assertRaisesRegex(ValueError, pattern):
                FusedRatioWilsonTerm(0.12, 0.09, G46, kernel="auto", **kw)
        term = FusedRatioWilsonTerm(0.12, 0.09, G46, kernel="auto", solver="cg", reliable_delta=0.01, cg_kernel="step")
        self.assertEqual((term.solver, term.cg_kernel), ("cg", "step"))


# ---- main_hmc.py ---------------------------------------------------------------------------------
# --reference: the solver defaults of before 12 December (the new defaults: test_fermions_driver_defaults)
COMMON = ["--reference", "--D", "2", "--T", "4", "--L", "4", "--N", "3", "--beta", "2.0", "--batch", "2",
          "--tau", "0.5", "--n-steps", "2", "--n-gauge-substeps", "2", "--device", "cpu",
          "--seed", "7", "--start", "hot", "--quiet", "--fermions", "wilson", "--kappa", "0.12",
          "--solver-tol", "1e-12", "--action-tol", "1e-13", "--fast", "--kappa-heavy", "0.08"]


def _rows(path):
    with open(Path(path) / "observables.csv", newline="") as handle:
        return list(csv.DictReader(handle))


def _paired_rows(test, a, b):
    """The observables.csv rows of two runs, paired, after asserting the same nonzero row count (a zip
    alone passes when one run wrote nothing; review 2026-12-12, 06a8)."""
    ra, rb = _rows(a), _rows(b)
    test.assertEqual(len(ra), len(rb), f"row counts of {a} and {b}")
    test.assertGreater(len(ra), 0, f"no rows in {a}")
    return zip(ra, rb)


class DriverTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def run_main(self, argv, name):
        out = self.tmp / name
        MAIN.main(argv + ["--out", str(out)])
        return out

    def test_kernel_and_md_kernels_reproduce_the_fast_run(self):
        """--kappa-heavy with --kernel cpu (with and without --md-kernels all; nested and shared) gives
        the --fast chain: dH within 1e-9, the same accept decisions and solves, CG counts within one
        per solve (rounding at a convergence boundary); run_meta records the fused operator, the MD
        target and the fused term classes."""
        reason = reason_of("cpu")
        if reason is not None:
            self.skipTest(f"host build unavailable: {reason}")
        for layout in (["--n-heavy-substeps", "2"], ["--hasenbusch-layout", "shared", "--n-ratio-substeps", "2"]):
            base = COMMON + layout + ["--n-traj", "3"]
            ref = self.run_main(base, f"fast_{len(layout)}_{layout[-1]}")
            for extra in (["--kernel", "cpu"], ["--kernel", "cpu", "--md-kernels", "all"]):
                with self.subTest(layout=layout, extra=extra):
                    out = self.run_main(base + extra, f"fused_{len(layout)}_{layout[-1]}_{len(extra)}")
                    for x, y in _paired_rows(self, ref, out):
                        self.assertLess(abs(float(x["dH"]) - float(y["dH"])), 1e-9)
                        self.assertLess(abs(float(x["plaquette"]) - float(y["plaquette"])), 1e-10)
                        for col in ("accepted", "solves"):
                            self.assertEqual(x[col], y[col], col)
                        for col in ("cg_iter", "cg_iter_replica"):
                            self.assertLessEqual(abs(int(x[col]) - int(y[col])), int(x["solves"]), col)
                    meta = json.loads((out / "run_meta.json").read_text())
                    self.assertEqual(meta["run"]["fermion_operator"], "half_lattice_fused")
                    names = [n for terms, _ in meta["run"]["hasenbusch"]["levels"] for n in terms]
                    self.assertIn("FusedRatioWilsonTerm", names)
                    self.assertIn("FusedHeavyWilsonTerm", names)
                    if "--md-kernels" in extra:
                        self.assertEqual(meta["run"]["md_kernels"]["target"], "cpu")
                    else:
                        self.assertIsNone(meta["run"]["md_kernels"])

    def test_build_hamiltonian_passes_the_kernel_options(self):
        """build_hamiltonian hands --kernel, --link-layout and the MD target of --md-kernels to both fused
        fermion terms, the gauge term and the integrator target (nothing is compiled here)."""
        geo = Geometry(2, 4, 4, 3)  # COMMON's lattice
        args = MAIN.parse_args(COMMON + ["--kernel", "cpu", "--link-layout", "site", "--md-kernels", "all"])
        for md_target in ("cpu", None):  # None: the MD library unavailable on an "auto" run
            with self.subTest(md_target=md_target):
                ham, fermion = MAIN.build_hamiltonian(args, geo, md_target=md_target)
                self.assertIsInstance(ham, FusedMDHasenbuschHamiltonian)
                self.assertEqual(fermion.terms, [ham.ratio, ham.heavy])
                self.assertEqual((ham.md_hmc_target(), ham.gauge._choice.target), (md_target, md_target))
                for term in (ham.ratio, ham.heavy):
                    self.assertEqual((term.kernel, term.link_layout, term.strict), ("cpu", "site", True))
                    self.assertEqual((term._force_choice.target, term._cg_choice.target), (md_target, md_target))

    def test_arguments_and_resume_key(self):
        """--kernel with --kappa-heavy parses now; the components are in the resume key: a run resumes
        bitwise with them and is refused with others; the plain --fast Hasenbusch run is unchanged."""
        args = MAIN.parse_args(COMMON + ["--kernel", "cpu", "--md-kernels", "all"])
        self.assertEqual(args.md_kernels, list(M.MD_COMPONENTS))
        self.assertEqual(MAIN.physics_key(args)["kernel"], "cpu")
        self.assertEqual(MAIN.physics_key(args)["kappa_heavy"], 0.08)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            MAIN.parse_args(COMMON + ["--md-kernels", "all"])  # needs --kernel
        for force in (["--force-guess", "zero"], ["--force-tol", "1e-7"]):  # not with --kappa-heavy
            with self.subTest(force=force), self.assertRaisesRegex(SystemExit, "kappa-heavy"):
                MAIN.parse_args(COMMON + ["--kernel", "cpu", "--md-kernels", "all"] + force)
        reason = reason_of("cpu")
        if reason is not None:
            self.skipTest(f"host build unavailable: {reason}")
        base = COMMON + ["--kernel", "cpu", "--md-kernels", "all", "--checkpoint-every", "2"]
        full = self.run_main(base + ["--n-traj", "4"], "full")
        part = self.tmp / "part"
        MAIN.main(base + ["--n-traj", "2", "--out", str(part)])
        MAIN.main(base + ["--n-traj", "4", "--out", str(part), "--resume"])
        keep = ("traj", "replica", "plaquette", "dH", "accepted", "solves", "cg_iter", "cg_iter_replica")
        for a, b in _paired_rows(self, full, part):
            self.assertEqual([a[c] for c in keep], [b[c] for c in keep])
        for other in (["--kernel", "cpu", "--md-kernels", "cg"], ["--kernel", "cpu"], []):
            argv = COMMON + other + ["--n-traj", "5", "--out", str(part), "--resume"]
            with self.subTest(other=other), self.assertRaises(SystemExit):
                MAIN.main(argv)


if __name__ == "__main__":
    unittest.main()
