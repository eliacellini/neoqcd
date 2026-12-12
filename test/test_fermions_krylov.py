"""Alternative Krylov solvers of the Wilson fast path (`neoqcd.fermions.krylov`,
doc/fermions_solver_profile.md section 9): `reliable_cg` and the term option
`FastTwoFlavourWilson(solver="rucg")` / main_hmc.py --solver, and the measured-only solvers
(`bicgstab`, `cr`, `fgcr`, `SchwarzPreconditioner`, `normal_solve`, `cg_spectrum`).

Paths as in test_fermions_force_solve_options: the torch code ("torch"), the fused kernels on their
host build ("cpu") and on the GPU ("cuda"), each skipped when unavailable. Lattice 4^3 x 6 SU(3),
Haar-random links, per-sample kappa 0.08 / 0.11 / 0.13 so that the samples of a batch converge at
different iterations (an easy and a hard sample: the freeze is exercised). "Alone" is the same
sample in a batch of one. The reference solution is `fast.lean_cg` in complex128 at tolerance 1e-13.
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

import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "main"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from neoqcd.fermions import fused as F  # noqa: E402
from neoqcd.fermions import fused_hmc as M  # noqa: E402
from neoqcd.fermions._gauge import SUN_haar  # noqa: E402
from neoqcd.fermions.algebra import random_algebra  # noqa: E402
from neoqcd.fermions.fast import (  # noqa: E402
    FastTwoFlavourHamiltonian,
    FastTwoFlavourWilson,
    HalfLatticeWilson,
    lean_cg,
    mixed_precision_cg,
    to_half,
)
from neoqcd.fermions.hmc import HMC  # noqa: E402
from neoqcd.fermions.krylov import (  # noqa: E402
    SOLVERS,
    SchwarzPreconditioner,
    bicgstab,
    cg_spectrum,
    cr,
    fgcr,
    lanczos_ritz,
    normal_solve,
    reliable_cg,
)
from neoqcd.fermions.lattice import Geometry  # noqa: E402
from neoqcd.fermions.solver import _norm2  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name + "_krylov_test", ROOT / "main" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MAIN = _load("main_hmc")

G46 = Geometry(4, 6, 4, 3)
G44 = Geometry(4, 4, 4, 3)
C, C64 = torch.complex128, torch.complex64
KAPPAS = (0.08, 0.11, 0.13)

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


def say(msg):
    print(f"[krylov] {msg}", flush=True)


def links(geometry, batch, seed):
    return SUN_haar(geometry.link_shape(batch)[:-1], generator=torch.Generator().manual_seed(seed))


def momenta(geometry, batch, seed):
    return random_algebra(geometry.link_shape(batch), generator=torch.Generator().manual_seed(seed))


def rel(a, b):
    return ((a - b).abs().max() / b.abs().max()).item()


def true_residual(apply, b, x):
    return torch.sqrt(_norm2(b - apply(x)) / _norm2(b))


def path_reason(target):
    if target is None:
        return None
    if target == "cuda" and not torch.cuda.is_available():
        return "no CUDA device"
    for ok, why in (F.backend_status(target), M.md_backend_status(target)):
        if not ok:
            return why
    return None


class _Path:
    target = None
    device = "cpu"
    round_mixed = 1e-12  # batch vs alone with complex64 iterations (relative)

    @classmethod
    def setUpClass(cls):
        reason = path_reason(cls.target)
        if reason is not None:
            raise unittest.SkipTest(f"{cls.target} kernels unavailable: {reason}")

    def dev(self, t):
        return t.to(self.device)

    def gen(self, seed):
        return torch.Generator(device=self.device).manual_seed(seed)

    def name(self):
        return self.target or "torch"

    def step(self):
        if self.target is None:
            return None
        return M.FusedCGStep(M.load_md_backend(self.target, self.device), self.device)

    def op(self, U, k, geometry=G46):
        if self.target is None:
            return HalfLatticeWilson(U, k, geometry)
        return F.FusedHalfLatticeWilson(U, k, geometry, kernel=self.target, strict=True)

    def system(self, B=3, kappas=KAPPAS, seed=60):
        U = self.dev(links(G46, B, seed))
        k = torch.tensor(kappas[:B], dtype=torch.float64)
        eta = torch.randn(G46.wilson_shape(B), dtype=C, generator=torch.Generator().manual_seed(seed + 1))
        op = self.op(U, k)
        return U, k, op, op.apply_dagger(self.dev(to_half(eta, G46)))

    def term(self, kappa, **kw):
        if self.target is None:
            return FastTwoFlavourWilson(kappa, G46, **kw)
        return M.FusedForceTwoFlavourWilson(kappa, G46, md_target=self.target, cg_target=self.target, md_strict=True,
                                            kernel=self.target, strict=True, **kw)

    def hmc(self, kappa, tau=0.5, n_steps=3, **kw):
        if self.target is None:
            ham = FastTwoFlavourHamiltonian(5.6, kappa, G46, n_gauge_substeps=2, **kw)
            return HMC(G46, ham, tau=tau, n_steps=n_steps)
        ham = M.FusedMDHamiltonian(5.6, kappa, G46, n_gauge_substeps=2, md_kernels="all", md_target=self.target,
                                   md_strict=True, kernel=self.target, strict=True, **kw)
        return M.FusedHMC(G46, ham, tau=tau, n_steps=n_steps, target=ham.md_hmc_target(), strict=True)


# ---- reliable_cg -------------------------------------------------------------------------------------
class _Reliable(_Path):
    def rucg(self, op, b, **kw):
        kw.setdefault("max_iter", 4000)
        return reliable_cg(op.normal, op.to(C64).normal, b, step=self.step(), **kw)

    def test_true_residual_and_solution(self):
        """Tolerances 1e-7, 1e-10 and 1e-12, check intervals 1 and 10: every sample's complex128 true
        residual is within the tolerance (the returned residual is that true residual), x agrees with
        the double CG solution, and the complex64 loop count stays within 30% (+ one check interval)
        of the double CG's (the Krylov space is kept), below the defect correction's."""
        U, k, op, b = self.system()
        ref = lean_cg(op.normal, b, tol=1e-13, max_iter=4000)
        for every in (1, 10):
            for tol in (1e-7, 1e-10, 1e-12):
                with self.subTest(check_every=every, tol=tol):
                    info, cg_info, dc_info = {}, {}, {}
                    res = self.rucg(op, b, tol=tol, check_every=every, info=info)
                    true = true_residual(op.normal, b, res.x)
                    self.assertTrue(bool(info["converged"].all()))
                    self.assertTrue(bool((true <= tol * (1 + 1e-6)).all()), (true, tol))
                    self.assertLess((res.residual - true).abs().max().item(), 1e-6 * tol)
                    self.assertLess(rel(res.x, ref.x), 200 * tol)
                    lean_cg(op.normal, b, tol=tol, max_iter=4000, check_every=every, info=cg_info, step=self.step(),
                            freeze=True)
                    mixed_precision_cg(op, op.to(C64), b, tol=tol, max_iter=4000, check_every=every, info=dc_info,
                                       step=self.step(), freeze=True)
                    say(f"{self.name()} rucg tol {tol:g} every {every}: loops {info['loop_iterations']} c64 + "
                        f"{info['double_applications']} c128 ({info['updates']} updates); double CG "
                        f"{cg_info['loop_iterations']}; defect correction {dc_info['loop_iterations']} c64 + "
                        f"{dc_info['double_applications']} c128; true residual max {true.max().item():.2e}")
                    self.assertLessEqual(info["loop_iterations"], 1.3 * cg_info["loop_iterations"] + every)

    def test_frozen_samples_are_their_own_solve(self):
        """Batch of 3 with an easy and a hard sample: each sample's x, count and residual are those of
        the sample alone (to rounding), at check intervals 1 and 10."""
        U, k, op, b = self.system()
        for every in (1, 10):
            with self.subTest(check_every=every):
                info = {}
                res = self.rucg(op, b, tol=1e-8, check_every=every, info=info)
                for i in range(3):
                    single = self.op(U[i:i + 1], k[i:i + 1])
                    a = self.rucg(single, b[i:i + 1], tol=1e-8, check_every=every)
                    self.assertLess(rel(res.x[i], a.x[0]), self.round_mixed)
                    self.assertLess(abs(res.residual[i].item() - a.residual[0].item()), 1e-6 * a.residual[0].item())
                    if self.device == "cpu":
                        self.assertEqual(int(res.iterations[i]), int(a.iterations[0]))
                say(f"{self.name()} rucg freeze every {every}: counts {res.iterations.tolist()}, loops "
                    f"{info['loop_iterations']}")
                if every == 1:  # at interval 10 the counts are rounded up to the check
                    self.assertLess(int(res.iterations[0]), int(res.iterations[2]))  # easy and hard sample

    #   ><(((('>   a NaN swims in the batch: the others must not notice
    def test_initial_guess_and_nan_sample(self):
        """From a guess (the 1e-6 solution) the solve to 1e-12 takes fewer loops than from zero; a sample
        with a NaN right-hand side ends unconverged with a non-finite residual and leaves the others as
        in a batch without it."""
        U, k, op, b = self.system()
        rough = self.rucg(op, b, tol=1e-6)
        i0, i1 = {}, {}
        zero = self.rucg(op, b, tol=1e-12, info=i0)
        warm = self.rucg(op, b, x0=rough.x, tol=1e-12, info=i1)
        self.assertLess(i1["loop_iterations"], i0["loop_iterations"])
        self.assertTrue(bool((true_residual(op.normal, b, warm.x) <= 1e-12 * (1 + 1e-6)).all()))
        bad = b.clone()
        bad[1] = float("nan")
        info = {}
        res = self.rucg(op, bad, tol=1e-10, info=info)
        self.assertFalse(bool(info["converged"][1]))
        self.assertFalse(bool(torch.isfinite(res.residual[1])))
        two = self.op(U[[0, 2]], k[[0, 2]])
        ref = self.rucg(two, b[[0, 2]], tol=1e-10)
        for i, j in ((0, 0), (2, 1)):
            self.assertLess(rel(res.x[i], ref.x[j]), self.round_mixed)

    def test_floor_stops(self):
        """A tolerance below the attainable residual (1e-18) ends at the double-precision floor:
        stagnated or converged on the eps |r_0| part of the target, well before the budget."""
        U, k, op, b = self.system(B=2)
        info = {}
        res = self.rucg(op, b, tol=1e-18, info=info, max_iter=3000)
        self.assertLess(info["loop_iterations"], 3000)
        self.assertTrue(bool((info["converged"] | info["stagnated"]).all()))
        self.assertLess(res.residual.max().item(), 1e-13)


class TorchReliableTest(_Reliable, unittest.TestCase):
    pass


class CpuReliableTest(_Reliable, unittest.TestCase):
    target = "cpu"


class CudaReliableTest(_Reliable, unittest.TestCase):
    target, device = "cuda", "cuda"
    round_mixed = 1e-9


# ---- the term option --------------------------------------------------------------------------------
class _Term(_Path):
    def test_options(self):
        """solver "cg" is the default; "rucg" needs precision "mixed"; bad values are refused."""
        self.assertEqual(SOLVERS, ("cg", "rucg"))
        t = self.term(0.13)
        self.assertEqual((t.solver, t.reliable_delta), ("cg", 0.01))
        self.assertEqual(self.term(0.13, precision="mixed", solver="rucg").solver, "rucg")
        for bad in (dict(solver="rucg"), dict(solver="bicgstab", precision="mixed"),
                    dict(solver="rucg", precision="mixed", reliable_delta=1.0)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.term(0.13, **bad)

    def test_force_and_action_agree_with_cg(self):
        """Same refresh: force (zero guess, tolerance 1e-10) and action (1e-12, from the force solution)
        of solver "rucg" agree with the defect-correction term to the tolerance; the counters are
        filled (complex64 loops, complex128 applications)."""
        U = self.dev(links(G46, 2, 90))
        k = torch.tensor((0.11, 0.13), dtype=torch.float64)
        out = {}
        for solver in ("cg", "rucg"):
            t = self.term(k, precision="mixed", solver=solver, force_guess="zero", force_tol=1e-10)
            t.refresh(U, self.gen(91))
            F_ = t.force(U)
            self.assertLess(t.stats["last_residual"].max().item(), 1e-10 * (1 + 1e-6))
            S = t.action(U)
            self.assertLess(t.stats["last_residual"].max().item(), 1e-12 * (1 + 1e-6))
            out[solver] = (F_, S, dict(t.stats))
        self.assertLess(rel(out["rucg"][0], out["cg"][0]), 1e-7)
        self.assertLess(rel(out["rucg"][1], out["cg"][1]), 1e-10)
        st = out["rucg"][2]
        self.assertGreater(st["double_applications"], 0)
        self.assertGreater(st["outer_iterations"], 0)
        say(f"{self.name()} term: loops rucg {st['cg_loop_iterations']} + {st['double_applications']} c128, "
            f"cg (defect correction) {out['cg'][2]['cg_loop_iterations']} + {out['cg'][2]['double_applications']}")

    def test_trajectory_reversible_and_replica_independent(self):
        """Zero guess at force tolerance 1e-7 with "rucg": forward then backward MD returns U0 to
        rounding (the force is a function of U), dH agrees with the defect-correction trajectory to
        1e-5, and each configuration's trajectory equals that of the configuration alone."""
        k = torch.tensor(KAPPAS, dtype=torch.float64)
        U, P = self.dev(links(G46, 3, 70)), self.dev(momenta(G46, 3, 71))
        dH = {}
        for solver in ("cg", "rucg"):
            hmc = self.hmc(k, precision="mixed", solver=solver, force_guess="zero", force_tol=1e-7)
            ham = hmc.hamiltonian
            ham.refresh(U, self.gen(72))
            U1, P1, _ = hmc.integrate(U, P)
            dH[solver] = ham.energy_difference(U, P, U1, P1)
            if solver == "rucg":
                U2, P2, _ = hmc.integrate(U1, -P1)
                dU = (U2 - U).abs().max().item()
                say(f"{self.name()} rucg reversibility max|U2 - U0| {dU:.1e}")
                self.assertLess(dU, 1e-11)
                for i in range(3):
                    one = self.hmc(k[i:i + 1], precision="mixed", solver=solver, force_guess="zero", force_tol=1e-7)
                    one.hamiltonian.fermion.refresh(U[i:i + 1], None)
                    one.hamiltonian.fermion._phi_h = ham.fermion._phi_h[i:i + 1].clone()
                    Ui, _, _ = one.integrate(U[i:i + 1], P[i:i + 1])
                    self.assertLess(rel(Ui[0], U1[i]), 1e-9)
        diff = (dH["rucg"] - dH["cg"]).abs().max().item()
        say(f"{self.name()} dH cg {dH['cg'].tolist()} rucg {dH['rucg'].tolist()} max diff {diff:.1e}")
        self.assertLess(diff, 1e-5)


class TorchTermTest(_Term, unittest.TestCase):
    pass


class CpuTermTest(_Term, unittest.TestCase):
    target = "cpu"


class CudaTermTest(_Term, unittest.TestCase):
    target, device = "cuda", "cuda"


# ---- measured-only solvers (torch, CPU) --------------------------------------------------------------
class OtherSolversTest(unittest.TestCase):
    def setUp(self):
        self.U = links(G44, 3, 30)
        self.k = torch.tensor(KAPPAS, dtype=torch.float64)
        self.op = HalfLatticeWilson(self.U, self.k, G44)
        eta = torch.randn(G44.wilson_shape(3), dtype=C, generator=torch.Generator().manual_seed(31))
        self.b = self.op.apply_dagger(to_half(eta, G44))
        self.ref = lean_cg(self.op.normal, self.b, tol=1e-13, max_iter=4000)

    def alone(self, i):
        return HalfLatticeWilson(self.U[i:i + 1], self.k[i:i + 1], G44)

    def test_square_solvers(self):
        """bicgstab and fgcr (with and without SAP) on D_hat and D_hat^dag: true residual within tol,
        solution of the even-odd system, each sample as alone; cr on M."""
        op, b = self.op, self.b
        x_d = lean_cg(lambda v: op.apply(op.apply_dagger(v)), b, tol=1e-13, max_iter=4000).x
        x_d = op.apply_dagger(x_d)  # D_hat x = b  (CGNE)
        sap = SchwarzPreconditioner(op, 2, ncycles=1, nmr=3, dtype=C)
        solvers = {"bicgstab": lambda A, rhs, o: bicgstab(A, rhs, tol=1e-10, max_iter=2000, info=o),
                   "gcr": lambda A, rhs, o: fgcr(A, rhs, tol=1e-10, max_iter=2000, nkv=8, info=o),
                   "sap_fgcr": lambda A, rhs, o: fgcr(A, rhs, tol=1e-10, max_iter=2000, nkv=8, info=o,
                                                      precond=lambda r: sap(r, dagger=A == op.apply_dagger))}
        for name, solve in solvers.items():
            with self.subTest(solver=name):
                info = {}
                res = solve(op.apply, b, info)
                self.assertTrue(bool(info["converged"].all()))
                self.assertTrue(bool((true_residual(op.apply, b, res.x) <= 1e-10 * (1 + 1e-6)).all()))
                self.assertLess(rel(res.x, x_d), 1e-8)
                resd = solve(op.apply_dagger, b, {})
                self.assertTrue(bool((true_residual(op.apply_dagger, b, resd.x) <= 1e-10 * (1 + 1e-6)).all()))
                if name != "sap_fgcr":  # SAP: the block operator differs per batch, checked below
                    a = solve(self.alone(0).apply, b[:1], {})
                    self.assertLess(rel(res.x[0], a.x[0]), 1e-12)
                say(f"{name}: loops {info['loop_iterations']}, counts {res.iterations.tolist()}")
        info = {}
        res = cr(op.normal, b, tol=1e-10, max_iter=2000, info=info)
        self.assertTrue(bool((true_residual(op.normal, b, res.x) <= 1e-10 * (1 + 1e-6)).all()))
        self.assertLess(rel(res.x, self.ref.x), 1e-7)
        a = cr(self.alone(2).normal, b[2:], tol=1e-10, max_iter=2000)
        self.assertLess(rel(res.x[2], a.x[0]), 1e-12)
        say(f"cr: loops {info['loop_iterations']}, counts {res.iterations.tolist()}, sap counts {sap.counts}")

    def test_normal_solve(self):
        """M x = b through two square solves (bicgstab; SAP-preconditioned fgcr in complex64 blocks):
        the true residual of M is within tol and x is the CG solution."""
        sap = SchwarzPreconditioner(self.op, 2, ncycles=1, nmr=3)
        square = {
            "bicgstab": lambda A, rhs, tol, mi, o: bicgstab(A, rhs, tol=tol, max_iter=mi, info=o),
            "sap_fgcr": lambda A, rhs, tol, mi, o: fgcr(A, rhs, tol=tol, max_iter=mi, nkv=8, info=o,
                                                        precond=lambda r: sap(r, dagger=A == self.op.apply_dagger)),
        }
        for name, sq in square.items():
            for tol in (1e-7, 1e-12):
                with self.subTest(solver=name, tol=tol):
                    info = {}
                    res = normal_solve(sq, self.op, self.b, tol=tol, max_iter=3000, info=info)
                    true = true_residual(self.op.normal, self.b, res.x)
                    self.assertTrue(bool(info["converged"].all()))
                    self.assertTrue(bool((true <= tol * (1 + 1e-6)).all()), true)
                    self.assertLess((res.residual - true).abs().max().item(), 1e-6 * tol)
                    self.assertLess(rel(res.x, self.ref.x), 1000 * tol)
                    say(f"normal_solve {name} tol {tol:g}: loops {info['loop_iterations']}, passes {info['passes']}")

    def test_cg_spectrum(self):
        """The extreme Ritz values of the CG-Lanczos matrix bound the dense eigenvalues of M from inside
        and are within 1% of them (4^4 SU(3), one configuration, 1536 x 1536). They are estimates: CG
        stops at 1e-12 after a few tens of steps, before the edge is resolved from its neighbours
        (eigenvalue spacing ~1e-3 here)."""
        op = self.alone(2)
        n = G44.volume // 2 * G44.spin * G44.N
        eye = torch.eye(n, dtype=C).reshape(n, G44.volume // 2, G44.spin, G44.N)
        dense = op.normal(eye).reshape(n, n).transpose(0, 1)
        ev = torch.linalg.eigvalsh(0.5 * (dense + dense.conj().T))
        sp = cg_spectrum(op.normal, self.b[2:], tol=1e-12, max_iter=2000)
        m = int(sp["iterations"][0])
        ritz = lanczos_ritz(sp["alpha"][0], sp["beta"][0], m)
        say(f"cg_spectrum: {m} steps, Ritz min {ritz[0].item():.6e} max {ritz[-1].item():.6e}; dense "
            f"{ev[0].item():.6e} {ev[-1].item():.6e}")
        self.assertGreaterEqual(ritz[0].item(), ev[0].item() * (1 - 1e-10))
        self.assertLessEqual(ritz[-1].item(), ev[-1].item() * (1 + 1e-10))
        self.assertLess(abs(ritz[0].item() / ev[0].item() - 1), 1e-2)
        self.assertLess(abs(ritz[-1].item() / ev[-1].item() - 1), 1e-2)
        self.assertLess(rel(sp["x"], self.ref.x[2:]), 1e-9)


# ---- main_hmc.py --solver ----------------------------------------------------------------------------
# --reference: the solver defaults of before 12 December (the new defaults: test_fermions_driver_defaults)
COMMON = ["--reference", "--D", "2", "--T", "4", "--L", "4", "--N", "3", "--beta", "2.0", "--batch", "2",
          "--tau", "0.5", "--n-steps", "3", "--n-gauge-substeps", "2", "--device", "cpu",
          "--seed", "7", "--start", "hot", "--quiet", "--fermions", "wilson", "--kappa", "0.12"]
RUCG = ["--fast", "--precision", "mixed", "--solver", "rucg"]


class DriverTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_arguments_key_and_run(self):
        """--solver rucg needs --fast --precision mixed with Wilson plain HMC; the key and the term
        carry it only when given; a run records it and is not resumed without it."""
        refused = (["--fast", "--solver", "rucg"], ["--solver", "rucg"],
                   RUCG + ["--kappa-heavy", "0.1"], RUCG + ["--dd-blocks", "2"])
        for extra in refused:
            with self.subTest(extra=extra), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                MAIN.parse_args(COMMON + extra)
        geo = Geometry(2, 4, 4, 3)
        mixed = MAIN.parse_args(COMMON + ["--fast", "--precision", "mixed"])
        self.assertNotIn("solver", MAIN.solver_key(vars(mixed)))
        self.assertEqual(MAIN.solver_key(vars(MAIN.parse_args(COMMON + ["--fast", "--precision", "mixed", "--solver",
                                                                         "cg"]))), MAIN.solver_key(vars(mixed)))
        args = MAIN.parse_args(COMMON + RUCG + ["--force-guess", "zero", "--force-tol", "1e-7"])
        self.assertEqual(MAIN.solver_key(vars(args))["solver"], "rucg")
        _, f = MAIN.build_hamiltonian(args, geo)
        self.assertEqual((f.solver, f.precision, f.force_guess), ("rucg", "mixed", "zero"))
        out = self.tmp / "run"
        base = COMMON + RUCG + ["--force-guess", "zero", "--force-tol", "1e-7", "--checkpoint-every", "1"]
        MAIN.main(base + ["--n-traj", "2", "--out", str(out)])
        meta = json.loads((out / "run_meta.json").read_text())
        self.assertEqual(meta["run"]["force_solves"]["solver"], "rucg")
        with self.assertRaises(SystemExit):
            MAIN.main(COMMON + ["--fast", "--precision", "mixed", "--force-guess", "zero", "--force-tol", "1e-7",
                                "--checkpoint-every", "1", "--n-traj", "3", "--out", str(out), "--resume"])
        MAIN.main(base + ["--n-traj", "3", "--out", str(out), "--resume"])


if __name__ == "__main__":
    unittest.main()
