"""Force-solve options of the N_f = 2 Wilson fast path (doc/fermions_solver_profile.md, items 1-2):
`lean_cg(freeze=True)`, `FastTwoFlavourWilson(force_guess=..., force_tol=..., freeze=...)` and
--force-guess / --force-tol of main/main_hmc.py and main/main_rex_fermions.py.

Three paths: the torch code ("torch": `FastTwoFlavourWilson` / `HMC`), the fused kernels on their
host build ("cpu": fused hop, CG, force and update kernels, `FusedMDHamiltonian` + `FusedHMC`;
skipped without a C++ compiler) and on the GPU ("cuda"; skipped without a CUDA device or nvcc).
Lattice 4^3 x 6 SU(3), Haar-random links, per-sample kappa 0.08 / 0.11 / 0.13 so that the samples
of a batch converge at different CG iterations. "Alone" is the same sample run in a batch of one.
Batch and alone agree bitwise on the CPU here; on the GPU torch's reductions of a (3, n) and a
(1, n) tensor may sum in another order, hence the rounding tolerances `round` and `round_mixed`.
The measured numbers are printed (unit log).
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
for _p in (ROOT / "src", ROOT / "main"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from neoqcd.fermions import fused as F  # noqa: E402
from neoqcd.fermions import fused_hmc as M  # noqa: E402
from neoqcd.fermions._gauge import SUN_haar  # noqa: E402
from neoqcd.fermions.action import QCDAction  # noqa: E402
from neoqcd.fermions.algebra import random_algebra  # noqa: E402
from neoqcd.fermions.fast import (  # noqa: E402
    FORCE_GUESSES,
    FastTwoFlavourHamiltonian,
    FastTwoFlavourWilson,
    HalfLatticeWilson,
    lean_cg,
    mixed_precision_cg,
    to_half,
)
from neoqcd.fermions.hmc import HMC  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402
from neoqcd.fermions.rex import FermionREX  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name + "_force_solves_test", ROOT / "main" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MAIN = _load("main_hmc")
REX = _load("main_rex_fermions")

G46 = Geometry(4, 6, 4, 3)  # 4^3 x 6, SU(3)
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
    print(f"[force-solves] {msg}", flush=True)


def links(geometry, batch, seed):
    return SUN_haar(geometry.link_shape(batch)[:-1], generator=torch.Generator().manual_seed(seed))


def momenta(geometry, batch, seed):
    return random_algebra(geometry.link_shape(batch), generator=torch.Generator().manual_seed(seed))


def rel(a, b):
    return ((a - b).abs().max() / b.abs().max()).item()


def path_reason(target):
    """None if the path can run here, else why not."""
    if target is None:
        return None
    if target == "cuda" and not torch.cuda.is_available():
        return "no CUDA device"
    for ok, why in (F.backend_status(target), M.md_backend_status(target)):
        if not ok:
            return why
    return None


class _Path:
    target = None  # None: the torch code; "cpu" / "cuda": every fused kernel on that target
    device = "cpu"
    round = 1e-13  # batch vs alone, double precision (relative)
    round_mixed = 1e-13  # the same with mixed precision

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
        """The CG iteration of the path for lean_cg (None: the torch body)."""
        if self.target is None:
            return None
        return M.FusedCGStep(M.load_md_backend(self.target, self.device), self.device)

    def term(self, kappa, **kw):
        if self.target is None:
            return FastTwoFlavourWilson(kappa, G46, **kw)
        return M.FusedForceTwoFlavourWilson(kappa, G46, md_target=self.target, cg_target=self.target, md_strict=True,
                                            kernel=self.target, strict=True, **kw)

    def hmc(self, kappa, tau=0.5, n_steps=3, **kw):
        """Two-level HMC (fermion outside, gauge inside, 2 substeps) of the path."""
        if self.target is None:
            ham = FastTwoFlavourHamiltonian(5.6, kappa, G46, n_gauge_substeps=2, **kw)
            return HMC(G46, ham, tau=tau, n_steps=n_steps)
        ham = M.FusedMDHamiltonian(5.6, kappa, G46, n_gauge_substeps=2, md_kernels="all", md_target=self.target,
                                   md_strict=True, kernel=self.target, strict=True, **kw)
        return M.FusedHMC(G46, ham, tau=tau, n_steps=n_steps, target=ham.md_hmc_target(), strict=True)

    def assert_kernels_ran(self, hmc):
        if self.target is not None:
            self.assertEqual(hmc.hamiltonian.fermion.cg_kernel_used, self.target)
            self.assertEqual(hmc.kernel_used, self.target)


# ---- lean_cg / mixed_precision_cg -------------------------------------------------------------------
class _CGFreeze(_Path):
    def system(self, B=3, kappas=KAPPAS, seed=60):
        U = self.dev(links(G46, B, seed))
        k = torch.tensor(kappas[:B], dtype=torch.float64)
        eta = torch.randn(G46.wilson_shape(B), dtype=C, generator=torch.Generator().manual_seed(seed + 1))
        return U, k, HalfLatticeWilson(U, k, G46), self.dev(to_half(eta, G46))

    @staticmethod
    def single(U, k, i):
        return HalfLatticeWilson(U[i:i + 1], k[i:i + 1], G46)

    def test_batch_of_one_is_bitwise(self):
        """One sample: freeze=True is the same arithmetic as freeze=False (x, counts, residual, loop
        and check counts bitwise), lean_cg at check intervals 1 and 10 and mixed precision."""
        U, k, _, b = self.system()
        op = self.single(U, k, 2)
        for every in (1, 10):
            with self.subTest(check_every=every):
                i0, i1 = {}, {}
                r0 = lean_cg(op.normal, b[2:], tol=1e-10, max_iter=600, check_every=every, info=i0, step=self.step())
                r1 = lean_cg(op.normal, b[2:], tol=1e-10, max_iter=600, check_every=every, info=i1, step=self.step(),
                             freeze=True)
                for a, c in ((r0.x, r1.x), (r0.iterations, r1.iterations), (r0.residual, r1.residual)):
                    self.assertTrue(torch.equal(a, c))
                self.assertEqual([i0[n] for n in ("loop_iterations", "checks", "restarts")],
                                 [i1[n] for n in ("loop_iterations", "checks", "restarts")])
        m0 = mixed_precision_cg(op, op.to(C64), b[2:], tol=1e-10, max_iter=3000, step=self.step())
        m1 = mixed_precision_cg(op, op.to(C64), b[2:], tol=1e-10, max_iter=3000, step=self.step(), freeze=True)
        self.assertTrue(torch.equal(m0.x, m1.x))
        self.assertTrue(torch.equal(m0.iterations, m1.iterations))

    def test_frozen_samples_are_their_own_solve(self):
        """Batch of 3 at tolerance 1e-6: with the freeze each sample's x and iteration count are those
        of the sample alone (to rounding), the loop count and the counts are those without the freeze;
        without it the fastest sample iterates on with the batch and differs at the tolerance level."""
        U, k, op, b = self.system()
        for every in (1, 10):
            with self.subTest(check_every=every):
                info = {False: {}, True: {}}
                res = {f: lean_cg(op.normal, b, tol=1e-6, max_iter=600, check_every=every, info=info[f],
                                  step=self.step(), freeze=f) for f in (False, True)}
                self.assertEqual(info[True]["loop_iterations"], info[False]["loop_iterations"])
                self.assertTrue(torch.equal(res[True].iterations, res[False].iterations))
                alone = [lean_cg(self.single(U, k, i).normal, b[i:i + 1], tol=1e-6, max_iter=600, check_every=every,
                                 step=self.step()) for i in range(3)]
                first_stop = -(-int(alone[0].iterations[0]) // every) * every
                self.assertLess(first_stop, info[True]["loop_iterations"])  # else this test proves nothing
                for i, a in enumerate(alone):
                    self.assertEqual(int(res[True].iterations[i]), int(a.iterations[0]))
                    self.assertLess(rel(res[True].x[i], a.x[0]), self.round)
                    self.assertLess(abs(res[True].residual[i].item() - a.residual[0].item()), 1e-8 * a.residual[0].item())
                d = rel(res[False].x[0], alone[0].x[0])
                say(f"{self.name()} lean_cg check_every {every}: loops {info[True]['loop_iterations']}, counts "
                    f"{res[True].iterations.tolist()}; sample 0 vs alone: frozen {rel(res[True].x[0], alone[0].x[0]):.1e}, "
                    f"not frozen {d:.1e}")
                self.assertGreater(d, 1e-9)

    def test_mixed_precision_frozen_samples(self):
        """mixed_precision_cg(freeze=True): the inner complex64 solves freeze too, so each sample's
        solution is that of the sample alone (to rounding)."""
        U, k, op, b = self.system()
        r = mixed_precision_cg(op, op.to(C64), b, tol=1e-8, max_iter=4000, step=self.step(), freeze=True)
        for i in range(3):
            single = self.single(U, k, i)
            a = mixed_precision_cg(single, single.to(C64), b[i:i + 1], tol=1e-8, max_iter=4000, step=self.step(),
                                   freeze=True)
            self.assertLess(rel(r.x[i], a.x[0]), self.round_mixed)
            if self.device == "cpu":
                self.assertEqual(int(r.iterations[i]), int(a.iterations[0]))
        self.assertLess(r.residual.max().item(), 1e-7)

    def test_restart_moves_only_the_offending_sample(self):
        """A residual replacement triggered by one sample (its operator is off by 1e-3 in the first
        application, so its recursive residual converges and its true one does not) leaves a frozen
        sample bitwise where it stopped, i.e. equal to the sample alone; without the freeze that
        sample iterates on through the restart round."""
        U, k, op, b = self.system(B=2, kappas=(0.12, 0.12))

        class Perturbed:
            def __init__(self, normal, calls):
                self.normal, self.calls, self.n = normal, calls, 0

            def __call__(self, v):
                out = self.normal(v)
                self.n += 1
                if self.n <= self.calls:
                    out = out.clone()
                    out[1] = out[1] * 1.001
                return out

        alone = lean_cg(self.single(U, k, 0).normal, b[:1], tol=1e-8, max_iter=1500, step=self.step())
        for freeze in (False, True):
            with self.subTest(freeze=freeze):
                info = {}
                res = lean_cg(Perturbed(op.normal, 1), b, tol=1e-8, max_iter=1500, info=info, step=self.step(),
                              freeze=freeze)
                self.assertGreaterEqual(info["restarts"], 1)
                self.assertTrue(bool(info["converged"].all()))
                d = rel(res.x[0], alone.x[0])
                say(f"{self.name()} restart (freeze {freeze}): restarts {info['restarts']}, sample 0 vs alone {d:.1e}")
                if freeze:
                    self.assertLess(d, self.round)
                    self.assertEqual(int(res.iterations[0]), int(alone.iterations[0]))
                else:
                    self.assertGreater(d, 1e-12)


# ---- the fermion term and HMC -----------------------------------------------------------------------
class _ForceSolves(_Path):
    def test_options_and_defaults(self):
        """Defaults are the old behaviour (last guess, force tolerance = solver_tol, no freeze); a zero
        guess turns the freeze on unless freeze=False; bad values are refused; QCDAction takes the
        options only on the fast path."""
        t = self.term(0.13)
        self.assertEqual((t.force_guess, t.force_tol, t.freeze, t.force_tolerance), ("last", None, False, 1e-10))
        z = self.term(0.13, force_guess="zero", force_tol=1e-7)
        self.assertEqual((z.freeze, z.force_tolerance, z.solver_tol, z.action_tol), (True, 1e-7, 1e-10, 1e-12))
        self.assertFalse(self.term(0.13, force_guess="zero", freeze=False).freeze)
        self.assertTrue(self.term(0.13, freeze=True).freeze)
        for bad in (dict(force_guess="mre3"), dict(force_tol=0.0), dict(force_tol=-1e-7)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.term(0.13, **bad)
        self.assertEqual(FORCE_GUESSES, ("last", "zero"))
        with self.assertRaises(ValueError):
            QCDAction(G46, "kappa", beta=5.6, kappa=0.13, force_guess="zero")
        qcd = QCDAction(G46, "kappa", beta=5.6, kappa=0.13, fast=True, force_guess="zero", force_tol=1e-7)
        self.assertEqual((qcd.fermion.force_guess, qcd.fermion.force_tolerance, qcd.fermion.freeze), ("zero", 1e-7, True))

    def test_force_guess_and_tolerance(self):
        """force_guess "zero": every force solve starts from zero (a repeated force solve repeats the
        first bitwise), "last" from the last solution; both stop at force_tol (true residual in
        (1e-9, 1e-6) at 1e-7, not at solver_tol), and the action solve keeps the last solution as its
        guess and action_tol (fewer iterations than from zero, residual below 1e-11). The fused
        force_kick solves from zero at force_tol too (the same solution as `force`)."""
        U = self.dev(links(G46, 2, 90))
        ref = self.term(0.13, reuse_guess=False)
        ref.refresh(U, self.gen(91))
        ref.action(U)
        action_from_zero = ref.stats["last_iterations"].clone()
        for guess in FORCE_GUESSES:
            with self.subTest(force_guess=guess):
                t = self.term(0.13, force_guess=guess, force_tol=1e-7)
                t.refresh(U, self.gen(91))
                t.force(U)
                n1, X1 = t.stats["last_iterations"].clone(), t._X_h.clone()
                res = t.stats["last_residual"].max().item()
                say(f"{self.name()} force solve {guess} 1e-7: iterations {n1.tolist()}, true residual {res:.1e}")
                self.assertTrue(1e-10 < res < 1e-6, res)
                t.force(U)
                n2 = t.stats["last_iterations"].clone()
                if guess == "zero":
                    self.assertTrue(torch.equal(n2, n1))
                    self.assertTrue(torch.equal(t._X_h, X1))
                else:
                    self.assertTrue(bool((n2 < n1).all()), (n1, n2))
                t.action(U)
                self.assertTrue(bool((t.stats["last_iterations"] < action_from_zero).all()))
                self.assertLess(t.stats["last_residual"].max().item(), 1e-11)
                if guess == "zero" and hasattr(t, "force_kick"):  # the fused kick solves from zero at force_tol
                    t.force_kick(U, self.dev(momenta(G46, 2, 92)), 0.1)
                    self.assertTrue(t.last_kick_fused)
                    self.assertTrue(torch.equal(t._X_h, X1))
                    res = t.stats["last_residual"].max().item()
                    self.assertTrue(1e-10 < res < 1e-6, res)

    def test_replica_independence(self):
        """Zero guess at force tolerance 1e-6 with the freeze: each configuration's MD trajectory and
        final action in a batch of 3 equal those of the configuration alone (same phi and momenta),
        double and mixed precision; with one configuration the freeze changes nothing (bitwise);
        without the freeze the batch-mates move the result at the tolerance level."""
        k = torch.tensor(KAPPAS, dtype=torch.float64)
        U, P = self.dev(links(G46, 3, 70)), self.dev(momenta(G46, 3, 71))
        for precision in ("double", "mixed"):
            tol = self.round if precision == "double" else self.round_mixed
            runs = {}
            for freeze in ((True, False) if precision == "double" else (True,)):
                hmc = self.hmc(k, precision=precision, force_guess="zero", force_tol=1e-6, freeze=freeze)
                f = hmc.hamiltonian.fermion
                hmc.hamiltonian.refresh(U, self.gen(72))
                phi = f.phi
                U1, P1, _ = hmc.integrate(U, P)
                self.assert_kernels_ran(hmc)
                runs[freeze] = (U1, P1, f.action(U1), f.stats["cg_iterations_per_sample"].clone())
            U1, P1, S1, its = runs[True]
            alone = []
            for i in range(3):
                h = self.hmc(k[i:i + 1], precision=precision, force_guess="zero", force_tol=1e-6)
                g = h.hamiltonian.fermion
                g.phi = phi[i:i + 1]
                Ua, Pa, _ = h.integrate(U[i:i + 1], P[i:i + 1])
                Sa = g.action(Ua)
                alone.append(Ua)
                du, dp = rel(U1[i], Ua[0]), rel(P1[i], Pa[0])
                ds = abs((S1[i] - Sa[0]).item()) / abs(Sa[0].item())
                say(f"{self.name()} {precision} replica {i} (kappa {KAPPAS[i]}): batch vs alone U {du:.1e}, P {dp:.1e}, "
                    f"S_pf {ds:.1e}; CG iterations {int(its[i])} vs {int(g.stats['cg_iterations_per_sample'][0])}")
                self.assertLess(du, tol)
                self.assertLess(dp, tol)
                self.assertLess(ds, tol)
                if self.device == "cpu":
                    self.assertEqual(int(its[i]), int(g.stats["cg_iterations_per_sample"][0]))
                if i == 0:  # one configuration: the freeze is the same arithmetic
                    h0 = self.hmc(k[:1], precision=precision, force_guess="zero", force_tol=1e-6, freeze=False)
                    h0.hamiltonian.fermion.phi = phi[:1]
                    U0, _, _ = h0.integrate(U[:1], P[:1])
                    self.assertTrue(torch.equal(U0, Ua))
            if False in runs:
                d = max(rel(runs[False][0][i], alone[i][0]) for i in range(3))
                say(f"{self.name()} {precision} without the freeze: max batch vs alone U {d:.1e}")
                self.assertGreater(d, 1e-10)

    def test_reversibility_with_zero_guess(self):
        """Forward then backward (P -> -P) at force tolerance 1e-7: with the zero guess U and P return
        to the start to rounding (double and mixed precision); with the last guess only to about the
        tolerance."""
        U, P = self.dev(links(G46, 2, 42)), self.dev(momenta(G46, 2, 43))
        for precision, guess, bound in (("double", "zero", 1e-11), ("mixed", "zero", 1e-10), ("double", "last", None)):
            with self.subTest(precision=precision, force_guess=guess):
                hmc = self.hmc(0.13, precision=precision, force_guess=guess, force_tol=1e-7)
                hmc.hamiltonian.refresh(U, self.gen(44))
                U1, P1, _ = hmc.integrate(U, P)
                U2, P2, _ = hmc.integrate(U1, -P1)
                du, dp = (U2 - U).abs().max().item(), (P2 + P).abs().max().item()
                say(f"{self.name()} reversibility {precision} {guess} 1e-7: max|U2 - U0| {du:.1e}, max|P2 + P0| {dp:.1e}")
                if bound is not None:
                    self.assertLess(du, bound)
                    self.assertLess(dp, 10 * bound)
                else:
                    self.assertGreater(du, 1e-10)

    # [s0]->[s1]->[s1]->[s2]
    #  each chain its own chain
    def test_dH_shift_against_production(self):
        """One trajectory from the same start and seed: zero guess at 1e-10 moves dH by < 1e-6 and at
        1e-7 by < 3e-4 (the shift of doc/fermions_solver_profile.md 5.4), also with mixed precision;
        the looser force tolerance costs fewer CG loops; the action tolerance stays 1e-12."""
        U = self.dev(links(G46, 2, 80))
        variants = (("production", {}), ("zero 1e-10", dict(force_guess="zero")),
                    ("zero 1e-7", dict(force_guess="zero", force_tol=1e-7)),
                    ("zero 1e-7 mixed", dict(force_guess="zero", force_tol=1e-7, precision="mixed")))
        out = {}
        for name, kw in variants:
            hmc = self.hmc(0.13, **kw)
            _, _, dH, _ = hmc.trajectory(U, self.gen(81))
            f = hmc.hamiltonian.fermion
            self.assertEqual(f.action_tol, 1e-12)
            out[name] = (dH, f.stats["cg_loop_iterations"])
        base = out["production"][0]
        shift = {name: (dH - base).abs().max().item() for name, (dH, _) in out.items()}
        say(f"{self.name()} dH production {base.tolist()}; max|dH - dH(production)| "
            + ", ".join(f"{n} {s:.1e}" for n, s in shift.items() if n != "production")
            + "; CG loops " + ", ".join(f"{n} {c}" for n, (_, c) in out.items()))
        self.assertLess(shift["zero 1e-10"], 1e-6)
        self.assertLess(shift["zero 1e-7"], 3e-4)
        self.assertLess(shift["zero 1e-7 mixed"], 3e-4)
        self.assertLess(out["zero 1e-7"][1], out["zero 1e-10"][1])


class TorchCGFreezeTest(_CGFreeze, unittest.TestCase):
    pass


class CpuCGFreezeTest(_CGFreeze, unittest.TestCase):
    target = "cpu"


class CudaCGFreezeTest(_CGFreeze, unittest.TestCase):
    target, device = "cuda", "cuda"
    round, round_mixed = 1e-11, 1e-9


class TorchForceSolvesTest(_ForceSolves, unittest.TestCase):
    pass


class CpuForceSolvesTest(_ForceSolves, unittest.TestCase):
    target = "cpu"


class CudaForceSolvesTest(_ForceSolves, unittest.TestCase):
    target, device = "cuda", "cuda"
    round, round_mixed = 1e-10, 1e-9


# ---- drivers ----------------------------------------------------------------------------------------
# --reference: the solver defaults of before 12 December (the new defaults: test_fermions_driver_defaults)
COMMON = ["--reference", "--D", "2", "--T", "4", "--L", "4", "--N", "3", "--beta", "2.0", "--batch", "2",
          "--tau", "0.5", "--n-steps", "3", "--n-gauge-substeps", "2", "--device", "cpu",
          "--seed", "7", "--start", "hot", "--quiet", "--fermions", "wilson", "--kappa", "0.12"]
ZERO = ["--force-guess", "zero", "--force-tol", "1e-8"]
DETERMINISTIC = ("traj", "replica", "therm", "plaquette", "dH", "accepted", "exp_mdH", "solves", "cg_iter",
                 "cg_iter_replica", "max_residual")
REX_ARGS = ["--D", "2", "--T", "4", "--L", "4", "--N", "3", "--beta", "5.0", "--kappa", "0.18",
            "--tau", "0.5", "--n-steps", "2", "--n-gauge-substeps", "2", "--device", "cpu", "--quiet",
            "--solver-tol", "1e-12", "--action-tol", "1e-13",
            "--ladder", "0,0.5,1", "--defect-shape", "line", "--defect-size", "2", "--n-chains", "2", "--seed", "5"]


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

    def test_main_hmc_arguments_and_key(self):
        """--force-guess / --force-tol need --fast with Wilson fermions and plain HMC; without them the
        solver key and the term are as before; with them both carry the options, on the --fast,
        fused-hop and fused-MD paths."""
        refused = (ZERO,  # needs --fast
                   ["--fast", "--kappa-heavy", "0.1"] + ZERO,
                   ["--fast", "--dd-blocks", "4", "--T", "8", "--L", "8"] + ZERO,
                   ["--fast", "--force-tol", "0"],
                   ["--fast", "--force-guess", "mre3"])
        for extra in refused:
            with self.subTest(extra=extra), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                MAIN.parse_args(COMMON + extra)
        stag = [a for a in COMMON if a not in ("--kappa", "0.12")]
        stag[stag.index("wilson")] = "staggered"
        with self.assertRaises(SystemExit):
            MAIN.parse_args(stag + ["--mass", "0.3", "--fast"] + ZERO)
        geo = Geometry(2, 4, 4, 3)
        plain = MAIN.parse_args(COMMON + ["--fast"])
        self.assertEqual(MAIN.solver_key(vars(plain)), {"fast": True, "precision": "double", "colour_product": "auto",
                                                        "check_every": 10})
        self.assertEqual(MAIN.force_solve_kwargs(plain), {})
        _, f = MAIN.build_hamiltonian(plain, geo)
        self.assertEqual((f.force_guess, f.force_tol, f.freeze), ("last", None, False))
        self.assertEqual(MAIN.solver_key(vars(MAIN.parse_args(COMMON + ["--fast", "--force-guess", "last"]))),
                         MAIN.solver_key(vars(plain)))
        kernels = [[], ["--kernel", "loop"]]
        if path_reason("cpu") is None:
            kernels.append(["--kernel", "cpu", "--md-kernels", "all"])
        for kernel in kernels:
            with self.subTest(kernel=kernel):
                args = MAIN.parse_args(COMMON + ["--fast"] + kernel + ZERO)
                key = MAIN.solver_key(vars(args))
                self.assertEqual((key["force_guess"], key["force_tol"]), ("zero", 1e-8))
                _, f = MAIN.build_hamiltonian(args, geo, md_target="cpu" if args.md_kernels else None)
                self.assertEqual((f.force_guess, f.force_tolerance, f.freeze, f.action_tol), ("zero", 1e-8, True, 1e-12))

    def test_main_hmc_run_and_resume(self):
        """A --force-guess zero --force-tol run records the options (run_meta.json, checkpoint key),
        refuses a resume with another force tolerance or without the options, and resumes bitwise
        with the same ones."""
        base = COMMON + ["--fast", "--checkpoint-every", "1"] + ZERO
        full, part = self.tmp / "full", self.tmp / "part"
        MAIN.main(base + ["--n-traj", "3", "--out", str(full)])
        meta = json.loads((full / "run_meta.json").read_text())
        self.assertEqual(meta["run"]["force_solves"], {"guess": "zero", "tol": 1e-8, "freeze": True, "action_tol": 1e-12})
        solver = json.loads((full / "checkpoint.json").read_text())["extra"]["solver"]
        self.assertEqual((solver["force_guess"], solver["force_tol"]), ("zero", 1e-8))
        MAIN.main(base + ["--n-traj", "2", "--out", str(part)])
        others = (COMMON + ["--fast", "--checkpoint-every", "1", "--force-guess", "zero", "--force-tol", "1e-9"],
                  COMMON + ["--fast", "--checkpoint-every", "1"])
        for other in others:
            with self.subTest(other=other), self.assertRaises(SystemExit):
                MAIN.main(other + ["--n-traj", "3", "--out", str(part), "--resume"])
        MAIN.main(base + ["--n-traj", "3", "--out", str(part), "--resume"])
        for a, b in _paired_rows(self, full, part):
            self.assertEqual([a[c] for c in DETERMINISTIC], [b[c] for c in DETERMINISTIC])
        default = self.tmp / "default"
        MAIN.main(COMMON + ["--fast", "--n-traj", "1", "--out", str(default)])
        meta = json.loads((default / "run_meta.json").read_text())
        self.assertEqual(meta["run"]["force_solves"], {"guess": "last", "tol": 1e-10, "freeze": False, "action_tol": 1e-12})
        self.assertNotIn("force_guess", json.loads((default / "checkpoint.json").read_text())["extra"]["solver"])

    def test_main_rex_fermions(self):
        """main_rex_fermions.py: the options need --fast, reach every replica's term through
        QCDAction, are in the physics key only when given, and a resume with another force
        tolerance is refused."""
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            REX.parse_args(REX_ARGS + ZERO)
        plain = REX.parse_args(REX_ARGS + ["--fast"])
        self.assertFalse({"force_guess", "force_tol"} & set(REX.physics_key(plain)))
        args = REX.parse_args(REX_ARGS + ["--fast"] + ZERO)
        key = REX.physics_key(args)
        self.assertEqual((key["force_guess"], key["force_tol"]), ("zero", 1e-8))
        akw = REX.action_kwargs(args)
        mask = torch.stack((torch.ones((2, 4, 4)), torch.zeros((2, 4, 4))))
        rex = FermionREX(Geometry(2, 4, 4, 3), 5.0, akw.pop("kappa"), mask, [0.0, 1.0], **akw, **REX.fermion_kwargs(args))
        f = rex.qcd.fermion
        self.assertEqual((f.force_guess, f.force_tolerance, f.freeze, f.action_tol), ("zero", 1e-8, True, 1e-13))
        out = self.tmp / "rex"
        base = REX_ARGS + ["--fast", "--checkpoint-every", "1"] + ZERO
        REX.main(base + ["--steps", "2", "--out", str(out)])
        with self.assertRaises(SystemExit):
            REX.main(REX_ARGS + ["--fast", "--checkpoint-every", "1", "--force-guess", "zero", "--force-tol", "1e-9",
                                 "--steps", "3", "--out", str(out), "--resume"])
        REX.main(base + ["--steps", "3", "--out", str(out), "--resume"])


if __name__ == "__main__":
    unittest.main()
