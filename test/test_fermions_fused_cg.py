"""Tests of neoqcd.fermions.fused_cg (one CG iteration of the half-lattice Wilson normal equation in
one library call) against the reference operators and fast.lean_cg.

Targets: "cpu" (the CUDA source built for the host: the same index arithmetic, per-sample blocks and
fixed reduction order, run as loops) and "cuda" (skipped without a device or nvcc). Covered: the
hop with full and 12-real links and 1 or N colours per thread against HalfLatticeWilson.hop, and the
normal operator as four such hops against the full-lattice even-odd reference (WilsonDirac), both
time signs; one iteration of every variant against the reference arithmetic; the 12-real check
(SU(3) accepted, the time boundary phase as det = -1, Gaussian links refused and run in full);
lean_cg and mixed_precision_cg with every variant against the torch iteration (same counts to one,
the same double true residual); krylov.reliable_cg (--solver rucg) through every variant; a sample's arithmetic independent of its batch-mates (bitwise, NaN
isolated); declines to the fallback; autograd refused; HMC trajectories and main_hmc --cg-kernel
against the default step; and source mutations (third-row sign, time determinant, projector and
reconstruction signs, beta, the fused residual update) that these comparisons must catch
(`MutationTest`).
"""

import contextlib
import csv
import importlib.util
import io
import itertools
import os
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neoqcd.fermions import fused as F  # noqa: E402
from neoqcd.fermions import fused_cg as G  # noqa: E402
from neoqcd.fermions import fused_hmc as M  # noqa: E402
from neoqcd.fermions._gauge import SUN_haar  # noqa: E402
from neoqcd.fermions.dirac import WilsonDirac  # noqa: E402
from neoqcd.fermions.fast import HalfLatticeWilson, lean_cg, mixed_precision_cg, to_half  # noqa: E402
from neoqcd.fermions.fused import FusedHalfLatticeWilson  # noqa: E402
from neoqcd.fermions.krylov import reliable_cg  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402

G4s = Geometry(4, 4, 2, 3)  # 2^3 x 4, SU(3)
G46 = Geometry(4, 6, 4, 3)  # 4^3 x 6, SU(3): 5 hop blocks per sample, the last one partial
G2 = Geometry(2, 4, 4, 3)  # 2D 4 x 4, SU(3)
G42 = Geometry(4, 4, 2, 2)  # 2^3 x 4, SU(2)
G22 = Geometry(2, 4, 6, 2)  # 2D 4 x 6, SU(2)
GEOMETRIES = (G4s, G2, G42, G22)
C, C64 = torch.complex128, torch.complex64
TOL = {C: 1e-14, C64: 1e-6}  # hop with full links (the arithmetic of fused.py)
TOL12 = {C: 1e-13, C64: 5e-6}  # hop with the third row rebuilt
VARIANTS = tuple(G.CG_KERNELS[1:])  # every one-call variant ("step" is fused_hmc.FusedCGStep)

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
    g = torch.Generator().manual_seed(seed)
    return SUN_haar(geometry.link_shape(batch)[:-1], generator=g)


def field(geometry, batch, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(geometry.wilson_shape(batch), dtype=C, generator=g)


def rel(a, b):
    return ((a.to(b.dtype) - b).abs().max() / b.abs().max()).item()


def kappas(*values):
    return torch.tensor(values, dtype=torch.float64)


def norm2(v):
    """Per-sample |v|^2 in the real dtype of v, one reduction per sample (the same for a sample
    alone and in a batch)."""
    return torch.stack([v[i].abs().pow(2).sum() for i in range(v.shape[0])])


def reason(target):
    if target == "cuda" and not torch.cuda.is_available():
        return "no CUDA device"
    for ok, why in (F.backend_status(target), G.cg_backend_status(target), M.md_backend_status(target)):
        if not ok:
            return why
    return None


class _Target:
    target = "cpu"
    device = "cpu"

    @classmethod
    def setUpClass(cls):
        why = reason(cls.target)
        if why is not None:
            raise unittest.SkipTest(f"{cls.target} kernels unavailable: {why}")

    def dev(self, t):
        return t.to(self.device)

    def make(self, U, k, geo, ts=-1.0, layout="soa", cls=FusedHalfLatticeWilson):
        op = cls(self.dev(U), k, geo, time_sign=ts, kernel=self.target, strict=True, link_layout=layout)
        self.assertEqual(op.kernel, self.target)
        return op

    def state(self, b):
        """(x, r, p, rr, target, converged, iterations) of a CG from x = 0."""
        rr = norm2(b)
        return (torch.zeros_like(b), b.clone(), b.clone(), rr, torch.zeros_like(rr),
                torch.zeros(b.shape[0], dtype=torch.bool, device=b.device),
                torch.zeros(b.shape[0], dtype=torch.long, device=b.device))


class _OperatorTests(_Target):
    def test_hop_matches_operator(self):
        """The library's hop (both target parities, dagger, plain and with scale and add; full and
        12-real links; 1 and N colours per thread) equals HalfLatticeWilson.hop: complex128 1e-14
        (12-real 1e-13), complex64 1e-6 (12-real 5e-6); per-batch kappa, both time signs."""
        k = kappas(0.11, 0.13)
        for geo in GEOMETRIES:
            U = self.dev(links(geo, 2, 1))
            psi = self.dev(field(geo, 2, 2))
            halves = (to_half(psi, geo, 0), to_half(psi, geo, 1))
            modes = ("full", "12") if geo.N == 3 else ("full",)
            for ts in (-1.0, 1.0):
                ref0, op0 = HalfLatticeWilson(U, k, geo, time_sign=ts), self.make(U, k, geo, ts)
                for dtype in (C, C64):
                    ref, op = ref0.to(dtype), op0.to(dtype)
                    for mode, cpt, t, dagger, axpy in itertools.product(modes, (1, 0), (0, 1), (False, True),
                                                                        (False, True)):
                        src = halves[1 - t].to(dtype)
                        add = halves[t].to(dtype) if axpy else None
                        scale = op._scale_neg_k2 if axpy else None
                        want = ref.hop(src, t, dagger)
                        if axpy:
                            want = want * scale.view(-1, 1, 1, 1) + add
                        with self.subTest(lattice=geo.lattice, N=geo.N, time_sign=ts, dtype=dtype, links=mode,
                                          cpt=cpt, t=t, dagger=dagger, axpy=axpy):
                            got = G.hop(op, src, t, dagger, scale=scale, add=add, links=mode, cpt=cpt)
                            self.assertEqual(got.dtype, dtype)
                            self.assertLess(rel(got, want), (TOL12 if mode == "12" else TOL)[dtype])

    def test_shared_links(self):
        """Links of batch 1 on a field of batch 3 (link batch stride 0), scalar kappa."""
        geo = G4s
        U = self.dev(links(geo, 1, 3))
        o = to_half(self.dev(field(geo, 3, 4)), geo, 1)
        ref, op = HalfLatticeWilson(U, 0.12, geo), self.make(U, 0.12, geo)
        for mode, cpt in itertools.product(("full", "12"), (1, 0)):
            with self.subTest(links=mode, cpt=cpt):
                self.assertLess(rel(G.hop(op, o, 0, links=mode, cpt=cpt), ref.hop(o, 0)), 1e-13)

    def test_normal_matches_even_odd_reference(self):
        """The normal operator as four hops of each hop variant equals the full-lattice even-odd
        reference (WilsonDirac(...).even_odd().normal) to 1e-13, both time signs, per-batch kappa."""
        k = kappas(0.11, 0.13)
        for geo in GEOMETRIES:
            U = self.dev(links(geo, 2, 5))
            psi = self.dev(field(geo, 2, 6))
            e = to_half(psi, geo, 0)
            names = ("soa_c3", "soa12", "soa12_c3") if geo.N == 3 else ("soa_c3",)
            for ts in (-1.0, 1.0):
                op = self.make(U, k, geo, ts)
                want = to_half(WilsonDirac(U, k, geo, time_sign=ts).even_odd().normal(psi), geo)
                for name in names:
                    with self.subTest(lattice=geo.lattice, N=geo.N, time_sign=ts, variant=name):
                        _, normal, _ = G.bench_hop_variant(name, op, e)
                        self.assertLess(rel(normal(), want), 1e-13)

    def test_one_iteration_against_reference(self):
        """One iteration of every variant from x = 0, r = p = b: x, r, p, |r|^2 and the counters equal
        alpha b, b - alpha A b, r + beta b, ... with A b of the even-odd reference (complex128 1e-12,
        complex64 2e-5); both time signs, 4D and 2D, SU(3) and SU(2) (where the 12-real variants run
        with full links and say so)."""
        k = kappas(0.11, 0.13)
        for geo in (G4s, G2, G42):
            U = self.dev(links(geo, 2, 7))
            psi = self.dev(field(geo, 2, 8))
            b128 = to_half(psi, geo, 0)
            for ts in (-1.0, 1.0):
                Ab = to_half(WilsonDirac(U, k, geo, time_sign=ts).even_odd().normal(psi), geo)
                rr = norm2(b128)
                alpha = (rr / (b128.conj() * Ab).real.reshape(2, -1).sum(1)).view(-1, 1, 1, 1)
                r_want = b128 - alpha * Ab
                rn = norm2(r_want)
                want = {"x": alpha * b128, "r": r_want, "p": r_want + (rn / rr).view(-1, 1, 1, 1) * b128}
                op0 = self.make(U, k, geo, ts)
                for name, dtype in itertools.product(VARIANTS, (C, C64)):
                    with self.subTest(lattice=geo.lattice, N=geo.N, time_sign=ts, variant=name, dtype=dtype):
                        op = op0.to(dtype)
                        x, r, p, rr_in, target, conv, its = self.state(b128.to(dtype))
                        step = G.make_cg_step(name, self.device)
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            out = step(op.normal, x, r, p, rr_in, target, conv, its)
                        self.assertIsNotNone(out)
                        full = geo.N != 3 and "12" in name
                        self.assertEqual(step.full_link_operators, int(full))
                        self.assertEqual(sum("12-real" in str(w.message) for w in caught), int(full))
                        tol = 1e-12 if dtype == C else 2e-5
                        for key, got in (("x", x), ("r", r), ("p", p)):
                            self.assertLess(rel(got, want[key]), tol, key)
                        self.assertLess(((out[0].double() - rn).abs() / rn).max().item(), tol)
                        self.assertEqual(out[0].dtype, rr_in.dtype)
                        self.assertEqual(its.tolist(), [1, 1])
                        self.assertFalse(bool(out[1].any()))
                        self.assertEqual(step.own_calls, 1)

    def test_12_real_check(self):
        """SU(3) links pass the check in both precisions; the time boundary phase is det = -1 of the
        two time terms on the boundary sites only for time sign -1 (+1 everywhere else); a determinant
        -1 on a space term, or Gaussian links, are refused, and the 12-real step then runs the operator
        with full links (one RuntimeWarning, `full_link_operators`), bitwise as the full-link variant."""
        geo = G4s
        U = self.dev(links(geo, 2, 90))
        for ts in (-1.0, 1.0):
            op0 = self.make(U, kappas(0.11, 0.12), geo, ts)
            for dtype in (C, C64):
                with self.subTest(time_sign=ts, dtype=dtype):
                    op = op0.to(dtype)
                    self.assertTrue(G.uses_12_real_links(op))
                    self.assertLess(op.__dict__["_cg12_deviation"], {C: 1e-13, C64: 5e-6}[dtype])
                    for t in (0, 1):
                        full = op._links[t]
                        rows, det, _ = G.compress_links(full, geo.D, 1e-5)
                        self.assertEqual(tuple(rows.shape), (2, 2 * geo.D, 2, 3, full.shape[1]))
                        self.assertEqual(tuple(det.shape), (2, 2, full.shape[1]))
                        self.assertTrue(bool(((det == 1) | (det == -1)).all()))
                        self.assertEqual(bool((det == -1).any()), ts < 0)
                        bad = full.clone()
                        bad[0, 0, 1] = -bad[0, 0, 1]  # a space term with determinant -1
                        self.assertIsNone(G.compress_links(bad, geo.D, 1e-5)[0])
        g = torch.Generator().manual_seed(91)
        Ug = torch.randn(U.shape, dtype=C, generator=g)
        opg = self.make(Ug, kappas(0.01, 0.02), geo)
        self.assertFalse(G.uses_12_real_links(opg))
        b = self.dev(to_half(field(geo, 2, 92), geo))
        with self.assertRaises(ValueError):
            G.hop(opg, b, 0, links="12")
        res = {}
        for name in ("fused", "fused12"):
            step = G.make_cg_step(name, self.device)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res[name] = lean_cg(opg.normal, b, tol=1e-10, max_iter=300, step=step)
            self.assertEqual(sum("12-real" in str(w.message) for w in caught), int(name == "fused12"))
            self.assertEqual(step.full_link_operators, int(name == "fused12"))
            self.assertGreater(step.own_calls, 0)
        self.assertTrue(torch.equal(res["fused"].x, res["fused12"].x))


class _CGTests(_Target):
    def _system(self, geo=G46, B=3, seed=60, dtype=C, ts=-1.0):
        U = links(geo, B, seed)
        op = self.make(U, kappas(0.11, 0.12, 0.13)[:B], geo, ts).to(dtype)
        b = self.dev(to_half(field(geo, B, seed + 1), geo)).to(dtype)
        return op, b

    def test_lean_cg_equal(self):
        """lean_cg with every variant against the torch iteration: every loop iteration in the library,
        per-sample counts within one and loop counts within one check interval, x equal to the
        solver's accuracy (complex128 1e-10 at tol 1e-12, complex64 1e-3 at 1e-5), converged, true
        residual within the bound; check intervals 1 and 10."""
        for dtype, tol, xtol in ((C, 1e-12, 1e-10), (C64, 1e-5, 1e-3)):
            op, b = self._system(dtype=dtype)
            for every in (1, 10):
                i0 = {}
                r0 = lean_cg(op.normal, b, tol=tol, max_iter=400, check_every=every, info=i0)
                for name in VARIANTS:
                    with self.subTest(dtype=dtype, check_every=every, variant=name):
                        i1 = {}
                        step = G.make_cg_step(name, self.device)
                        r1 = lean_cg(op.normal, b, tol=tol, max_iter=400, check_every=every, info=i1, step=step)
                        self.assertEqual(step.own_calls, i1["loop_iterations"])
                        self.assertEqual(step.full_link_operators, 0)
                        self.assertLessEqual((r0.iterations - r1.iterations).abs().max().item(), 1)
                        self.assertLessEqual(abs(i0["loop_iterations"] - i1["loop_iterations"]), every)
                        self.assertLess(rel(r1.x, r0.x), xtol)
                        self.assertTrue(bool(i1["converged"].all()))
                        self.assertLess(r1.residual.max().item(),
                                        10 * max(tol, 1e3 * torch.finfo(r1.residual.dtype).eps))

    def test_mixed_precision_reaches_the_double_residual(self):
        """mixed_precision_cg (complex64 inner solves through the step, the 12-real variants with
        12-real complex64 links) ends at the same complex128 true residual as without the step."""
        op, b = self._system()
        low = op.to(C64)
        i0 = {}
        r0 = mixed_precision_cg(op, low, b, tol=1e-12, max_iter=2000, info=i0)
        for name in VARIANTS:
            with self.subTest(variant=name):
                i1 = {}
                step = G.make_cg_step(name, self.device)
                r1 = mixed_precision_cg(op, low, b, tol=1e-12, max_iter=2000, info=i1, step=step)
                self.assertGreater(step.own_calls, 0)
                self.assertEqual(step.uses_12_real_links(low), "12" in name)
                self.assertEqual(step.full_link_operators, 0)
                self.assertTrue(bool(i1["converged"].all()))
                self.assertLess(r1.residual.max().item(), 1e-11)
                self.assertLess(rel(r1.x, r0.x), 1e-10)

    def test_reliable_cg_through_the_step(self):
        """krylov.reliable_cg (main_hmc --solver rucg: complex64 iterations, complex128 reliable
        updates) with every variant as its step: every complex64 iteration in the library, every
        sample converged with its complex128 true residual within the tolerance, x as the double CG
        solution to 200 tol (the bound of test_fermions_krylov)."""
        op, b = self._system()
        low = op.to(C64)
        ref = lean_cg(op.normal, b, tol=1e-13, max_iter=4000)
        for name in VARIANTS:
            with self.subTest(variant=name):
                info = {}
                step = G.make_cg_step(name, self.device)
                res = reliable_cg(op.normal, low.normal, b, tol=1e-10, max_iter=4000, info=info, step=step)
                self.assertGreater(step.own_calls, 0)
                self.assertEqual(step.own_calls, info["loop_iterations"])
                self.assertEqual(step.uses_12_real_links(low), "12" in name)
                self.assertTrue(bool(info["converged"].all()))
                self.assertLessEqual(res.residual.max().item(), 1e-10 * (1 + 1e-6))
                self.assertLess(rel(res.x, ref.x), 200 * 1e-10)

    def test_sample_independent_of_batch_mates(self):
        """Seven iterations of a batch (sample 1: other links, other kappa, a NaN in b) leave samples 0
        and 2 bitwise as the same sample alone (per-sample blocks and fixed reduction order), on both
        targets; sample 1 is non-finite and does not leak."""
        geo = G46
        U1 = links(geo, 1, 70)
        b1 = to_half(field(geo, 1, 71), geo)
        U3 = torch.cat([U1, links(geo, 1, 72), U1])
        b3 = torch.cat([b1, to_half(field(geo, 1, 73), geo), b1])
        b3[1, 0, 0, 0] = float("nan")
        for name, dtype in itertools.product(VARIANTS, (C, C64)):
            with self.subTest(variant=name, dtype=dtype):
                one = self.make(U1, 0.12, geo).to(dtype)
                three = self.make(U3, kappas(0.12, 0.13, 0.12), geo).to(dtype)
                s1, s3 = list(self.state(self.dev(b1).to(dtype))), list(self.state(self.dev(b3).to(dtype)))
                step = G.make_cg_step(name, self.device)
                for _ in range(7):
                    for op, s in ((one, s1), (three, s3)):
                        s[3], s[5] = step(op.normal, *s)  # |r|^2 and the converged flags
                for k in (0, 1, 2):  # x, r, p
                    self.assertTrue(torch.equal(s3[k][0], s1[k][0]))
                    self.assertTrue(torch.equal(s3[k][2], s1[k][0]))
                self.assertTrue(torch.equal(s3[3][[0, 2]], s1[3][[0, 0]]))
                self.assertFalse(bool(torch.isfinite(s3[3][1])))
                self.assertEqual(s3[6].tolist(), [7, 7, 7])

    def test_zero_and_nonfinite_samples_with_freeze(self):
        """lean_cg with freeze: a zero right-hand side stays zero with 0 iterations; with a NaN sample
        the healthy samples end as alone (CPU: bitwise; CUDA: 1e-12, torch's initial and final sums of a
        batch may run in another order)."""
        op, b = self._system(B=3)
        zero = b.clone()
        zero[1] = 0
        step = G.make_cg_step("fused12", self.device)
        r = lean_cg(op.normal, zero, tol=1e-12, max_iter=400, step=step, freeze=True)
        self.assertEqual(int(r.iterations[1]), 0)
        self.assertEqual(r.x[1].abs().max().item(), 0.0)
        U = links(G46, 1, 60)
        alone_op = self.make(U, 0.11, G46)
        nan = b.clone()
        nan[0] = b[0]
        nan[2] = b[0]
        nan[1, 0, 0, 0] = float("nan")
        batch_op = self.make(torch.cat([U, U, U]), 0.11, G46)
        for name in VARIANTS:
            with self.subTest(variant=name):
                got = lean_cg(batch_op.normal, nan, tol=1e-12, max_iter=400, step=G.make_cg_step(name, self.device),
                              freeze=True)
                alone = lean_cg(alone_op.normal, b[:1], tol=1e-12, max_iter=400,
                                step=G.make_cg_step(name, self.device), freeze=True)
                for k in (0, 2):
                    if self.device == "cpu":
                        self.assertTrue(torch.equal(got.x[k], alone.x[0]))
                    else:
                        self.assertLess(rel(got.x[k], alone.x[0]), 1e-12)
                self.assertFalse(bool(torch.isfinite(got.residual[1])))

    def test_declines_and_fallback(self):
        """The step runs only the unmodified normal of a compiled "soa" FusedHalfLatticeWilson of its
        target and dtype: a "site" operator, the torch operator, a wrapper, a subclass that overrides
        normal or a dtype mismatch return None without touching the state (own_calls 0); with a
        fallback (FusedCGStep) the iteration runs there and lean_cg ends as the torch iteration."""
        geo = G4s
        U = links(geo, 2, 80)
        k = kappas(0.11, 0.12)
        b = self.dev(to_half(field(geo, 2, 81), geo))
        op = self.make(U, k, geo)

        class Sub(FusedHalfLatticeWilson):
            def normal(self, x):
                return super().normal(x)

        site = self.make(U, k, geo, layout="site")
        cases = {"site": site.normal, "torch": HalfLatticeWilson(self.dev(U), k, geo).normal,
                 "wrapper": lambda v: op.normal(v), "subclass": self.make(U, k, geo, cls=Sub).normal,
                 "dtype": op.to(C64).normal}
        for what, apply in cases.items():
            with self.subTest(case=what):
                step = G.make_cg_step("fused12", self.device)
                s = self.state(b)
                before = [t.clone() for t in s[:3]]
                self.assertIsNone(step(apply, *s))
                self.assertEqual(step.own_calls, 0)
                for t0, t1 in zip(before, s[:3]):
                    self.assertTrue(torch.equal(t0, t1))
        fallback = M.FusedCGStep(M.load_md_backend(self.target, self.device), self.device)
        step = G.make_cg_step("fused", self.device, fallback=fallback)
        i0, i1 = {}, {}
        r0 = lean_cg(site.normal, b, tol=1e-12, max_iter=300, info=i0)
        r1 = lean_cg(site.normal, b, tol=1e-12, max_iter=300, info=i1, step=step)
        self.assertEqual(step.own_calls, 0)
        self.assertEqual(step.calls, i1["loop_iterations"])
        self.assertEqual(fallback.calls, i1["loop_iterations"])
        self.assertLess(rel(r1.x, r0.x), 1e-12)

    def test_autograd_refused(self):
        geo = G4s
        op = self.make(links(geo, 2, 82), kappas(0.11, 0.12), geo)
        x, r, p, rr, target, conv, its = self.state(self.dev(to_half(field(geo, 2, 83), geo)))
        x.requires_grad_(True)
        with self.assertRaisesRegex(RuntimeError, "not differentiable"):
            G.make_cg_step("fused", self.device)(op.normal, x, r, p, rr, target, conv, its)

    def test_trajectory_matches_the_default_step(self):
        """FusedMDHamiltonian with every cg_kernel against the default ("step"), double and mixed
        precision, from the same links and seed: dH within 1e-8, the same accept decisions, links
        within 1e-10; the variant ran iterations itself, with 12-real links where asked."""
        geo, B = G4s, 2
        for precision in ("double", "mixed"):
            out = {}
            for name in ("step",) + VARIANTS:
                ham = M.FusedMDHamiltonian(5.6, 0.13, geo, n_gauge_substeps=2, md_kernels="all",
                                           md_target=self.target, md_strict=True, kernel=self.target, strict=True,
                                           solver_tol=1e-12, action_tol=1e-13, precision=precision, cg_kernel=name)
                hmc = M.FusedHMC(geo, ham, tau=0.5, n_steps=3, target=ham.md_hmc_target(), strict=True)
                gen = torch.Generator(device=self.device).manual_seed(40)
                U, acc, dH, _ = hmc.trajectory(self.dev(links(geo, B, 41)), gen)
                out[name] = (U, acc, dH, ham.fermion)
            U0, acc0, dH0, _ = out["step"]
            for name in VARIANTS:
                with self.subTest(precision=precision, variant=name):
                    U1, acc1, dH1, term = out[name]
                    self.assertLess((dH1 - dH0).abs().max().item(), 1e-8)
                    self.assertTrue(torch.equal(acc1, acc0))
                    self.assertLess((U1 - U0).abs().max().item(), 1e-10)
                    (step,) = term._cg_steps.values()
                    self.assertIsInstance(step, G.FusedCGIteration)
                    self.assertGreater(step.own_calls, 0)
                    self.assertEqual(step.full_link_operators, 0)
                    self.assertEqual(step._op_state[3].layout, 2 if "12" in name else 1)  # the last operator's links
                    # the path of the last solve, as the default step reports it (its last solve may
                    # need no iteration, then both say "torch")
                    self.assertEqual(term.cg_kernel_used, out["step"][3].cg_kernel_used)
        with self.assertRaises(ValueError):
            M.FusedMDHamiltonian(5.6, 0.13, geo, md_kernels="fermion_force", md_target=self.target,
                                 kernel=self.target, cg_kernel="fused")  # needs the cg component
        with self.assertRaises(ValueError):
            M.FusedMDHamiltonian(5.6, 0.13, geo, md_kernels="all", md_target=self.target, kernel=self.target,
                                 cg_kernel="nope")


class CpuOperatorTest(_OperatorTests, unittest.TestCase):
    target, device = "cpu", "cpu"


class CudaOperatorTest(_OperatorTests, unittest.TestCase):
    target, device = "cuda", "cuda"


class CpuCGTest(_CGTests, unittest.TestCase):
    target, device = "cpu", "cpu"


class CudaCGTest(_CGTests, unittest.TestCase):
    target, device = "cuda", "cuda"


# ---- main_hmc.py --cg-kernel ------------------------------------------------------------------------
SPEC = importlib.util.spec_from_file_location("main_hmc_cg", ROOT / "main" / "main_hmc.py")
MAIN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MAIN)
# --reference: the solver defaults of before 12 December (the new defaults: test_fermions_driver_defaults)
COMMON = ["--reference", "--D", "2", "--T", "4", "--L", "4", "--N", "3", "--beta", "2.0", "--batch", "2",
          "--tau", "0.5", "--n-steps", "3", "--n-gauge-substeps", "2", "--device", "cpu",
          "--seed", "7", "--start", "hot", "--quiet", "--fermions", "wilson", "--kappa", "0.12",
          "--solver-tol", "1e-12", "--action-tol", "1e-13", "--fast"]


def _rows(path):
    with open(Path(path) / "observables.csv", newline="") as handle:
        return list(csv.DictReader(handle))


class MainCGKernelTest(unittest.TestCase):
    def test_argument_checks(self):
        for extra in (["--cg-kernel", "fused"],  # needs --md-kernels with cg
                      ["--kernel", "cpu", "--md-kernels", "fermion_force", "--cg-kernel", "fused"],
                      ["--kernel", "cpu", "--md-kernels", "all", "--cg-kernel", "nope"]):
            with self.subTest(extra=extra), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                MAIN.parse_args(COMMON + extra)
        args = MAIN.parse_args(COMMON + ["--kernel", "cpu", "--md-kernels", "all", "--cg-kernel", "fused12"])
        self.assertEqual(args.cg_kernel, "fused12")
        self.assertEqual(MAIN.physics_key(args)["cg_kernel"], "fused12")
        args = MAIN.parse_args(COMMON + ["--kernel", "cpu", "--md-kernels", "all", "--cg-kernel", "step"])
        self.assertIsNone(args.cg_kernel)  # the default, spelled out
        self.assertIsNone(MAIN.physics_key(MAIN.parse_args(COMMON + ["--kernel", "cpu"]))["cg_kernel"])

    def test_run_matches_the_default_and_resume_key(self):
        """--cg-kernel fused12 (double and mixed) reproduces the run without it (dH 1e-8, plaquette
        1e-10, the same accept decisions); the checkpoint records it and a resume without it is
        refused, like the MD components."""
        why = reason("cpu")
        if why is not None:
            self.skipTest(f"host build unavailable: {why}")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for prec in ("double", "mixed"):
                base = COMMON + ["--kernel", "cpu", "--md-kernels", "all", "--precision", prec, "--n-traj", "3",
                                 "--checkpoint-every", "1"]
                MAIN.main(base + ["--out", str(tmp / f"step_{prec}")])
                MAIN.main(base + ["--cg-kernel", "fused12", "--out", str(tmp / f"cg_{prec}")])
                ra, rb = _rows(tmp / f"step_{prec}"), _rows(tmp / f"cg_{prec}")
                self.assertEqual(len(ra), len(rb))
                for x, y in zip(ra, rb):
                    with self.subTest(precision=prec, traj=x["traj"], replica=x.get("replica")):
                        self.assertLess(abs(float(x["dH"]) - float(y["dH"])), 1e-8)
                        self.assertLess(abs(float(x["plaquette"]) - float(y["plaquette"])), 1e-10)
                        self.assertEqual(x["accepted"], y["accepted"])
            with self.assertRaises(SystemExit):
                MAIN.main(COMMON + ["--kernel", "cpu", "--md-kernels", "all", "--precision", "mixed", "--n-traj", "4",
                                    "--checkpoint-every", "1", "--out", str(tmp / "cg_mixed"), "--resume"])


# ---- mutations that the comparisons above must catch ------------------------------------------------
#    __
# <(o )___     a wrong sign must not slip through:
#  ( ._> /     each mutant fails the check named with it
#   `---'
_MUTATIONS = (
    # (name, original text, mutated text, the check that must fail)
    ("third_row_sign", "m[2][cc] = cg_scale<T>(det, cg_conj(cross));",
     "m[2][cc] = cg_scale<T>(-det, cg_conj(cross));", "hop12"),
    ("time_det_ignored", "if (k == 0 || k == K / 2) det = (T)sign[", "if (false) det = (T)sign[", "hop12"),
    ("projector_sign", "h[j][col] = cg_add(src[j * N + col],", "h[j][col] = cg_sub(src[j * N + col],", "hop"),
    ("reconstruction_sign", "acc[H + j][cc] = cg_add(acc[H + j][cc], cg_mul(",
     "acc[H + j][cc] = cg_sub(acc[H + j][cc], cg_mul(", "hop"),
    ("beta_zero", "const T beta = rr > (T)a.tiny ? rn / rr : (T)0;", "const T beta = (T)0;", "cg"),
    ("fused_residual_update_sign", "const C rv = cg_sub(out[s * N + cc], cg_scale(alpha, v));",
     "const C rv = cg_add(out[s * N + cc], cg_scale(alpha, v));", "cg"),
)


def _checks(backend):
    """The largest relative errors of the comparisons of the tests above, with the library `backend`
    (host build): "hop" (full links, both parities and dagger, time sign -1) and "hop12" (12-real
    links) against HalfLatticeWilson.hop; "cg": three iterations of the iter, fused and fused12 steps
    against the torch iteration of lean_cg."""
    geo = G4s
    U = links(geo, 2, 95)
    k = kappas(0.11, 0.13)
    psi = field(geo, 2, 96)
    halves = (to_half(psi, geo, 0), to_half(psi, geo, 1))
    ref = HalfLatticeWilson(U, k, geo, time_sign=-1.0)
    op = FusedHalfLatticeWilson(U, k, geo, time_sign=-1.0, kernel="cpu", strict=True, link_layout="soa")
    err = {}
    for mode, key in (("full", "hop"), ("12", "hop12")):
        err[key] = max(rel(G.hop(op, halves[1 - t], t, dagger, links=mode, backend=backend),
                           ref.hop(halves[1 - t], t, dagger)) for t in (0, 1) for dagger in (False, True))
    want = lean_cg(op.normal, halves[0], tol=0.0, max_iter=3, check_every=1).x
    err["cg"] = max(rel(lean_cg(op.normal, halves[0], tol=0.0, max_iter=3, check_every=1,
                                step=G.make_cg_step(name, "cpu", backend=backend)).x, want)
                    for name in ("iter", "fused", "fused12"))
    return err


class MutationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        why = reason("cpu")
        if why is not None:
            raise unittest.SkipTest(f"host build unavailable: {why}")

    def test_mutations_fail_the_reference_checks(self):
        """The unmodified host library passes every check (1e-12); each mutation of the source (built as
        its own library) makes its named check fail by far (> 1e-3)."""
        good = _checks(G.load_cg_backend("cpu"))
        for key, value in good.items():
            self.assertLess(value, 1e-12, key)
        for name, old, new, check in _MUTATIONS:
            with self.subTest(mutation=name, check=check):
                self.assertEqual(G.CG_KERNEL_SOURCE.count(old), 1)
                cls = type(f"_Mutant_{name}", (G._CGBackend,),
                           {"SOURCE": G.CG_KERNEL_SOURCE.replace(old, new), "NAME": f"neoqcd_cgmut_{name}"})
                err = _checks(G.load_cg_backend("cpu", backend_class=cls))
                self.assertGreater(err[check], 1e-3, err)


class HostSourceTest(unittest.TestCase):
    def test_host_compiler_has_no_warnings(self):
        """The host build of CG_KERNEL_SOURCE compiles with -Wall -Wextra without a warning."""
        cxx = F._find_cxx()
        if cxx is None:
            self.skipTest("no host C++ compiler")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "cg.cpp"
            src.write_text(G.CG_KERNEL_SOURCE)
            res = subprocess.run([cxx, "-std=c++14", "-Wall", "-Wextra", "-fsyntax-only", str(src)],
                                 capture_output=True, text=True, timeout=300)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertNotIn("warning", res.stderr, res.stderr)


if __name__ == "__main__":
    unittest.main()
