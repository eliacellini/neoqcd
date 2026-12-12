"""Staggered HMC with the fermion-independent fused MD kernels of neoqcd.fermions.fused_hmc:
"gauge_force" (`fuse_gauge_force`: the gauge term of the staggered Hamiltonian through the kernel)
and "update" (`FusedHMC`: kicks and link moves), against the torch integrator.

Targets: "cpu" (the host build of the kernel source; skipped without a C++ compiler) and "cuda" (the
twins; skipped without a CUDA device or nvcc). Equality is to rounding (the kernels sum in another
order): dH within 1e-10 (CPU) / 1e-9 (CUDA, absolute), the same accept decisions, links and momenta
within 1e-11. Also: `parse_md_kernels(..., fermions="staggered")` ("all" = gauge_force, update;
fermion_force and cg refused), `QCDAction(fermions="staggered", md_kernels=...)`, and main_hmc.py
--fermions staggered --md-kernels (records, refusals, resume key, defaults unchanged). The numbers
are printed behind NEOQCD_TEST_VERBOSE.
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
SPEC = importlib.util.spec_from_file_location("main_hmc_stag_md", ROOT / "main" / "main_hmc.py")
MAIN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MAIN)

from neoqcd.fermions import fused_hmc as M  # noqa: E402
from neoqcd.fermions.action import QCDAction  # noqa: E402
from neoqcd.fermions.algebra import expi, random_algebra, unitarize  # noqa: E402
from neoqcd.fermions.fast_terms import FastStaggeredHamiltonian  # noqa: E402
from neoqcd.fermions.hmc import HMC, Hamiltonian, WilsonGaugeAction, defect_plaquette_weights  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402
from neoqcd.fermions.rex import FermionREXTarget  # noqa: E402
from neoqcd.fermions.staggered_pseudofermion import StaggeredHamiltonian  # noqa: E402

G46 = Geometry(4, 6, 4, 3)  # 4^3 x 6, SU(3)
G42 = Geometry(4, 4, 2, 2)  # 2^3 x 4, SU(2)
G2 = Geometry(2, 4, 4, 3)  # 2D 4 x 4, SU(3)
C = torch.complex128
VERBOSE = bool(os.environ.get("NEOQCD_TEST_VERBOSE"))
KINDS = ("fast", "reference")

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


def md_reason(target):
    if target == "cuda" and not torch.cuda.is_available():
        return "no CUDA device"
    ok, why = M.md_backend_status(target)
    return None if ok else why


def smooth_links(geo, B, seed, eps=0.35):
    """exp(i eps X) U_cold: rough enough to be generic, smooth enough that trajectories are accepted."""
    g = torch.Generator().manual_seed(seed)
    # [:·:]
    X = random_algebra(geo.link_shape(B), generator=g, dtype=C)
    return unitarize(expi(eps * X))


def staggered_ham(kind, geo, mass=0.3, beta=5.6, n_gauge=3, weights=None, **kw):
    kw = dict(dict(solver_tol=1e-12, action_tol=1e-13), **kw)
    cls = FastStaggeredHamiltonian if kind == "fast" else StaggeredHamiltonian
    return cls(beta, mass, geo, n_gauge_substeps=n_gauge, plaquette_weights=weights, **kw)


def staggered_hmc(kind, geo, target, components=M.GAUGE_MD_COMPONENTS, tau=0.5, n_steps=4, integrator="omelyan",
                  **kw):
    """The staggered HMC of `kind` with the MD components on `target` (None: the torch HMC)."""
    ham = staggered_ham(kind, geo, **kw)
    if target is not None and "gauge_force" in components:
        M.fuse_gauge_force(ham, target, strict=True)
    if target is not None and "update" in components:
        return M.FusedHMC(geo, ham, tau=tau, n_steps=n_steps, integrator=integrator, target=target, strict=True)
    return HMC(geo, ham, tau=tau, n_steps=n_steps, integrator=integrator)


def _say(*a):
    if VERBOSE:
        print(*a, file=sys.stderr, flush=True)


class _Target:
    target = "cpu"
    device = "cpu"
    dh_tol = 1e-10

    @classmethod
    def setUpClass(cls):
        reason = md_reason(cls.target)
        if reason is not None:
            raise unittest.SkipTest(f"{cls.target} MD kernels unavailable: {reason}")

    def dev(self, t):
        return t.to(self.device)


class _StaggeredIntegratorTest(_Target):
    def _compare(self, make, geo, B=2, seed=40, n_traj=2):
        """n_traj trajectories with the kernels and with the torch HMC from the same seed and links:
        dH to dh_tol, identical accept decisions, links within 1e-11; then one integration from a
        fixed (U, P, phi): U', P' within 1e-11 and the energy difference to dh_tol."""
        out = {}
        for target in (None, self.target):
            hmc = make(target)
            gen = torch.Generator(device=self.device).manual_seed(seed)
            U = self.dev(smooth_links(geo, B, seed + 1))
            dHs, accs = [], []
            for _ in range(n_traj):
                U, acc, dH, _ = hmc.trajectory(U, gen)
                dHs.append(dH)
                accs.append(acc)
            U0 = self.dev(smooth_links(geo, B, seed + 2))
            P0 = self.dev(random_algebra(geo.link_shape(B), generator=torch.Generator().manual_seed(seed + 3)))
            hmc.hamiltonian.refresh(U0, torch.Generator(device=self.device).manual_seed(seed + 4))
            U1, P1, evals = hmc.integrate(U0, P0)
            dE = hmc.hamiltonian.energy_difference(U0, P0, unitarize(U1), P1)
            out[target] = (U, torch.stack(dHs), torch.stack(accs), U1, P1, dE, evals, hmc)
        (Ua, dHa, acca, U1a, P1a, dEa, ea, _), (Ub, dHb, accb, U1b, P1b, dEb, eb, hmc) = out[None], out[self.target]
        diffs = {"dH": (dHb - dHa).abs().max().item(), "links": (Ub - Ua).abs().max().item(),
                 "U'": (U1b - U1a).abs().max().item(), "P'": (P1b - P1a).abs().max().item(),
                 "dE": (dEb - dEa).abs().max().item()}
        _say(f"  {type(hmc.hamiltonian).__name__} {geo} on {self.target}: |dH| up to "
             f"{dHa.abs().max().item():.3e}, acceptance {acca.double().mean().item():.2f}; differences {diffs}")
        self.assertLess(diffs["dH"], self.dh_tol)
        self.assertTrue(torch.equal(accb, acca))
        self.assertLess(diffs["links"], 1e-11)
        self.assertLess(diffs["U'"], 1e-11)
        self.assertLess(diffs["P'"], 1e-11)
        self.assertLess(diffs["dE"], self.dh_tol)
        self.assertEqual(eb, ea)  # force evaluations per level
        self.assertTrue(bool(acca.any()), "no trajectory accepted: the comparison would be vacuous")
        return hmc, eb

    def test_trajectories_equal_torch(self):
        """Fast and reference staggered Hamiltonians, 4D SU(3) and SU(2), both time signs, omelyan
        and leapfrog (4 outer steps, 3 gauge substeps): the gauge_force and update kernels give the
        torch trajectory to rounding. Every fermion kick goes through the update kernel and every
        gauge kick through the force kernel, each position update together with the gauge kick
        before it: no torch kick or move, no separate move."""
        cases = [("fast", G46, "omelyan", -1.0), ("reference", G46, "omelyan", -1.0), ("fast", G46, "leapfrog", 1.0),
                 ("reference", G42, "omelyan", -1.0)]
        for kind, geo, integ, ts in cases:
            with self.subTest(kind=kind, geo=geo, integrator=integ, time_sign=ts):
                hmc, evals = self._compare(lambda t: staggered_hmc(kind, geo, t, integrator=integ, time_sign=ts), geo)
                counts = hmc.last_counts  # of the last integration (fixed U, P)
                per_step = 2 if integ == "omelyan" else 1  # position updates per step of a level
                self.assertEqual(counts["move_fused"], 4 * per_step * 3 * per_step)
                self.assertEqual(counts["kick_torch"] + counts["move_torch"] + counts["move_kernel"], 0)
                self.assertEqual(counts["kick_kernel"], evals[0])  # fermion kicks
                self.assertEqual(counts["kick_fused"], evals[1])  # gauge kicks
                self.assertEqual(hmc.hamiltonian.gauge.kernel_used, self.target)
                self.assertEqual(hmc.kernel_used, self.target)

    def test_each_component_alone(self):
        """gauge_force alone (torch integrator, kernel force) and update alone (plain gauge term, kicks
        and moves in the update kernel) give the torch trajectory to rounding."""
        for comp in M.GAUGE_MD_COMPONENTS:
            with self.subTest(component=comp):
                hmc, _ = self._compare(lambda t: staggered_hmc("fast", G46, t, components=(comp,)), G46, n_traj=1)
                gauge = hmc.hamiltonian.gauge
                if comp == "gauge_force":
                    self.assertIs(type(hmc), HMC)
                    self.assertEqual(gauge.kernel_used, self.target)
                else:
                    self.assertIs(type(gauge), WilsonGaugeAction)
                    self.assertEqual(hmc.last_counts["kick_fused"] + hmc.last_counts["move_fused"], 0)
                    self.assertGreater(hmc.last_counts["move_kernel"], 0)

    def test_defect_weights(self):
        """Plaquette weights of a gauge-only defect go to the kernel with the staggered term: the same
        trajectory as the torch HMC with the weights, and a different one without them."""
        geo = G46
        g = torch.Generator().manual_seed(5)
        on = (torch.rand((geo.D,) + tuple(geo.lattice), generator=g) < 0.25).to(torch.float64)
        w = defect_plaquette_weights(self.dev(torch.stack([1.0 - on, on])), 0.3, geo.D)
        hmc, _ = self._compare(lambda t: staggered_hmc("fast", geo, t, weights=w), geo, n_traj=1)
        self.assertIs(hmc.hamiltonian.gauge.plaquette_weights, w)
        plain = staggered_hmc("fast", geo, None)
        U = self.dev(smooth_links(geo, 2, 41))
        _, _, dH_plain, _ = plain.trajectory(U, torch.Generator(device=self.device).manual_seed(40))
        _, _, dH_w, _ = staggered_hmc("fast", geo, None, weights=w).trajectory(
            U, torch.Generator(device=self.device).manual_seed(40))
        self.assertGreater((dH_w - dH_plain).abs().max().item(), 1e-6)

    def test_reversibility(self):
        """Forward, momenta flipped, backward (CG from zero at 1e-13): U and P return to the start
        within 1e-10, and dH_fwd + dH_back within 1e-9."""
        geo = G46
        for kind in KINDS:
            with self.subTest(kind=kind):
                hmc = staggered_hmc(kind, geo, self.target, reuse_guess=False, solver_tol=1e-13)
                U = self.dev(smooth_links(geo, 2, 42))
                P = self.dev(random_algebra(geo.link_shape(2), generator=torch.Generator().manual_seed(43)))
                hmc.hamiltonian.refresh(U, torch.Generator(device=self.device).manual_seed(44))
                U1, P1, _ = hmc.integrate(U, P)
                U2, P2, _ = hmc.integrate(U1, -P1)
                ham = hmc.hamiltonian
                closure = (ham.energy_difference(U, P, U1, P1) + ham.energy_difference(U1, -P1, U2, P2)).abs().max()
                _say(f"  reversibility {kind} on {self.target}: |U2 - U| {(U2 - U).abs().max().item():.1e}, "
                     f"|P2 + P| {(P2 + P).abs().max().item():.1e}, |dH_fwd + dH_back| {closure.item():.1e}")
                self.assertLess((U2 - U).abs().max().item(), 1e-10)
                self.assertLess((P2 + P).abs().max().item(), 1e-10)
                self.assertLess(closure.item(), 1e-9)

    def test_qcd_action_staggered(self):
        """QCDAction(fermions="staggered", md_kernels="all", md_target): the fused gauge term (defect
        weights at bc = 0.4) and FusedHMC through FermionREXTarget give the torch REX trajectory."""
        geo = G2
        d = torch.zeros((geo.D,) + geo.lattice, dtype=torch.double)
        d[0, 0, 0:2] = 1.0
        base = dict(beta=5.0, bc=0.4, defect_mask=torch.stack((1.0 - d, d)), fermions="staggered", mass=0.3,
                    n_gauge_substeps=3, solver_tol=1e-12, action_tol=1e-13)
        out = {}
        for target in (None, self.target):
            md = dict(md_kernels="all", md_target=target, md_strict=True) if target is not None else {}
            qcd = QCDAction(geo, "bc", **base, **md)
            rex = FermionREXTarget(qcd, tau=0.5, n_steps=3)
            U = self.dev(smooth_links(geo, 3, 50))
            gen = torch.Generator(device=self.device).manual_seed(51)
            out[target] = rex.trajectory(U, gen) + (rex.hmc(), qcd)
        (Ua, acca, dHa, _, _, _), (Ub, accb, dHb, _, hmc, qcd) = out[None], out[self.target]
        self.assertEqual(qcd.md_kernels, M.GAUGE_MD_COMPONENTS)
        self.assertIsInstance(hmc, M.FusedHMC)
        self.assertIsInstance(hmc.hamiltonian.gauge, M.FusedWilsonGaugeAction)
        self.assertLess((dHb - dHa).abs().max().item(), self.dh_tol)
        self.assertTrue(torch.equal(accb, acca))
        self.assertLess((Ub - Ua).abs().max().item(), 1e-11)


class CpuStaggeredIntegratorTest(_StaggeredIntegratorTest, unittest.TestCase):
    target, device = "cpu", "cpu"


class CudaStaggeredIntegratorTest(_StaggeredIntegratorTest, unittest.TestCase):
    target, device, dh_tol = "cuda", "cuda", 1e-9


class PartsTest(unittest.TestCase):
    """No compiled kernel needed: parsing, the swap of the gauge term, QCDAction guards."""

    def test_parse_md_kernels(self):
        self.assertEqual(M.parse_md_kernels("all", fermions="staggered"), ("gauge_force", "update"))
        self.assertEqual(M.parse_md_kernels("update, gauge_force", fermions="staggered"), ("gauge_force", "update"))
        self.assertEqual(M.parse_md_kernels("none", fermions="staggered"), ())
        self.assertEqual(M.parse_md_kernels(None, fermions="staggered"), ())
        self.assertEqual(M.parse_md_kernels("all"), M.MD_COMPONENTS)  # Wilson: unchanged
        self.assertEqual(M.parse_md_kernels("all", fermions="wilson"), M.MD_COMPONENTS)
        for spec in ("fermion_force", "cg", "gauge_force,cg", "all,cg"):
            with self.subTest(spec=spec), self.assertRaises(ValueError) as caught:
                M.parse_md_kernels(spec, fermions="staggered")
            if spec != "all,cg":
                self.assertIn("Wilson only", str(caught.exception))
        for spec, fermions in (("gauge", "staggered"), ("all", "domain_wall")):
            with self.subTest(spec=spec, fermions=fermions), self.assertRaises(ValueError):
                M.parse_md_kernels(spec, fermions=fermions)

    def test_fuse_gauge_force(self):
        geo = G2
        w = defect_plaquette_weights(torch.stack([torch.ones((geo.D,) + geo.lattice, dtype=torch.float64),
                                                  torch.zeros((geo.D,) + geo.lattice, dtype=torch.float64)]),
                                     0.5, geo.D)
        for kind in KINDS:
            with self.subTest(kind=kind):
                ham = staggered_ham(kind, geo, weights=w)
                fermion, old = ham.fermion, ham.gauge
                self.assertIs(M.fuse_gauge_force(ham, None), ham)
                self.assertIs(ham.gauge, old)  # target None: unchanged
                self.assertIs(M.fuse_gauge_force(ham, "cpu", strict=True), ham)
                self.assertIsInstance(ham.gauge, M.FusedWilsonGaugeAction)
                self.assertIs(ham.gauge.plaquette_weights, w)
                self.assertEqual(ham.gauge.beta, old.beta)
                self.assertEqual(ham.gauge._choice.target, "cpu")
                self.assertTrue(ham.gauge._choice.strict)
                self.assertEqual([[t for t in terms] for terms, _ in ham.levels], [[fermion], [ham.gauge]])
                self.assertEqual([n for _, n in ham.levels], [1, 3])
                with self.assertRaises(TypeError):  # already fused
                    M.fuse_gauge_force(ham, "cpu")
        gauge = WilsonGaugeAction(5.0, geo)
        twice = Hamiltonian([([gauge], 1), ([gauge], 2)])
        twice.gauge = gauge
        with self.assertRaises(ValueError):  # held twice
            M.fuse_gauge_force(twice, "cpu")
        with self.assertRaises(TypeError):  # no gauge attribute
            M.fuse_gauge_force(Hamiltonian([([gauge], 1)]), "cpu")

    def test_qcd_action_guards(self):
        geo = G2
        base = dict(beta=5.0, fermions="staggered", mass=0.3)
        plain = QCDAction(geo, "mass", **base)
        self.assertEqual(plain.md_kernels, ())
        self.assertIs(type(plain.gauge_term()), WilsonGaugeAction)
        self.assertIsNone(plain.md_hmc_target())
        qcd = QCDAction(geo, "mass", **base, md_kernels="all", md_target="cpu")
        self.assertEqual(qcd.md_kernels, ("gauge_force", "update"))
        self.assertIsInstance(qcd.gauge_term(), M.FusedWilsonGaugeAction)
        self.assertIsInstance(qcd.hamiltonian().gauge, M.FusedWilsonGaugeAction)
        self.assertEqual(qcd.md_hmc_target(), "cpu")
        upd = QCDAction(geo, "mass", **base, md_kernels="update", md_target="cpu")
        self.assertIs(type(upd.gauge_term()), WilsonGaugeAction)
        self.assertEqual(upd.md_hmc_target(), "cpu")
        no_target = QCDAction(geo, "mass", **base, md_kernels="all")  # no target: the torch code
        self.assertIs(type(no_target.gauge_term()), WilsonGaugeAction)
        self.assertIsNone(no_target.md_hmc_target())
        for kw in (dict(md_kernels="fermion_force", md_target="cpu"), dict(md_kernels="cg", md_target="cpu"),
                   dict(kernel="cpu"), dict(kernel="cpu", md_kernels="all", md_target="cpu"),
                   dict(link_layout="soa", md_kernels="all"), dict(strict=True, md_kernels="all"),
                   dict(fast=True, md_kernels="all")):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                QCDAction(geo, "mass", **base, **kw)


# ---- main_hmc.py --fermions staggered --md-kernels ----------------------------------------------------
STAG = ["--D", "2", "--T", "4", "--L", "4", "--N", "3", "--beta", "2.0", "--batch", "2", "--tau", "0.5",
        "--n-steps", "3", "--n-gauge-substeps", "2", "--device", "cpu", "--seed", "7", "--start", "hot", "--quiet",
        "--fermions", "staggered", "--mass", "0.3", "--solver-tol", "1e-12", "--action-tol", "1e-13"]
G4 = ["--D", "4", "--T", "4", "--L", "2"]  # 2^3 x 4 (later flags win)
DETERMINISTIC = ("traj", "replica", "therm", "plaquette", "dH", "accepted", "exp_mdH", "solves", "cg_iter",
                 "cg_iter_replica", "max_residual")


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


class StaggeredDriverTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def run_main(self, argv, name):
        out = self.tmp / name
        MAIN.main(argv + ["--out", str(out)])
        return out

    def assert_same_chain(self, a, b, dh_tol=1e-10):
        ra, rb = _rows(a), _rows(b)
        self.assertEqual(len(ra), len(rb))
        worst = 0.0
        for x, y in zip(ra, rb):
            worst = max(worst, abs(float(x["dH"]) - float(y["dH"])))
            self.assertLess(abs(float(x["dH"]) - float(y["dH"])), dh_tol)
            self.assertLess(abs(float(x["plaquette"]) - float(y["plaquette"])), 1e-12)
            for col in ("accepted", "solves"):
                self.assertEqual(x[col], y[col], col)
            # rounding may move a solve's iteration count by one at the convergence boundary
            self.assertLessEqual(abs(int(x["cg_iter"]) - int(y["cg_iter"])), int(x["solves"]))
        return worst

    def test_md_kernels_reproduce_the_torch_run(self):
        """--md-kernels all, gauge_force, update (reference and --fast, 2D and 4D) give the chain of the
        run without them to rounding; run_meta.json and the checkpoint record the resolved list."""
        reason = md_reason("cpu")
        if reason is not None:
            self.skipTest(f"host build unavailable: {reason}")
        for geo, fast in (([], []), ([], ["--fast"]), (G4, ["--fast"])):
            base = STAG + geo + fast + ["--n-traj", "3"]
            ref = self.run_main(base, f"ref_{len(geo)}_{len(fast)}")
            meta = json.loads((ref / "run_meta.json").read_text())
            self.assertIsNone(meta["run"]["md_kernels"])
            self.assertNotIn("resolved_kernels", json.loads((ref / "checkpoint.json").read_text())["extra"])
            for md in ("all", "gauge_force", "update"):
                with self.subTest(geometry=geo, fast=fast, md=md):
                    out = self.run_main(base + ["--md-kernels", md], f"md_{len(geo)}_{len(fast)}_{md}")
                    worst = self.assert_same_chain(ref, out)
                    _say(f"  main_hmc staggered {geo or '2D'} {fast or 'reference'} --md-kernels {md}: "
                         f"max |dH - dH(torch)| {worst:.1e}")
                    meta = json.loads((out / "run_meta.json").read_text())
                    want = list(M.GAUGE_MD_COMPONENTS) if md == "all" else [md]
                    self.assertEqual(meta["parameters"]["md_kernels"], want)
                    info = meta["run"]["md_kernels"]
                    self.assertEqual(info["requested"], want)
                    self.assertEqual(info["target"], "cpu")
                    self.assertIsNone(info["fallback_reason"])
                    self.assertIn("neoqcd_md_cpu_", info["backend_status"])
                    self.assertIsNone(meta["run"]["fused_kernel"])
                    extra = json.loads((out / "checkpoint.json").read_text())["extra"]
                    self.assertEqual(extra["md_kernels"], want)
                    self.assertEqual(extra["resolved_kernels"], {"hop": None, "md": "cpu"})

    def test_argument_checks(self):
        for extra in (["--md-kernels", "fermion_force"], ["--md-kernels", "cg"], ["--md-kernels", "gauge_force,cg"],
                      ["--md-kernels", "all,cg"], ["--md-kernels", "gauge"],
                      ["--fast", "--kernel", "cpu", "--md-kernels", "all"],  # --kernel stays Wilson only
                      ["--D", "3", "--md-kernels", "all"]):  # D = 3: no kernel
            with self.subTest(extra=extra), self.assertRaises(SystemExit) as caught, \
                    contextlib.redirect_stderr(io.StringIO()):
                MAIN.parse_args(STAG + extra)
            if extra[-1] in ("fermion_force", "cg", "gauge_force,cg"):
                self.assertIn("Wilson only", str(caught.exception.code))
        for fast in ([], ["--fast"]):
            args = MAIN.parse_args(STAG + fast + ["--md-kernels", "all"])
            self.assertEqual(args.md_kernels, ["gauge_force", "update"])
            self.assertEqual(MAIN.physics_key(args)["md_kernels"], ["gauge_force", "update"])
            self.assertEqual(MAIN.parse_args(STAG + fast + ["--md-kernels", "update, gauge_force"]).md_kernels,
                             ["gauge_force", "update"])
            self.assertEqual(MAIN.parse_args(STAG + fast).md_kernels, [])
            self.assertEqual(MAIN.parse_args(STAG + fast + ["--md-kernels", "none"]).md_kernels, [])

    def test_defaults_unchanged(self):
        """Without --md-kernels (and with none) the staggered Hamiltonians and the integrator are the
        torch ones and the chain is bitwise the same; the checkpoint has no kernel entries."""
        for fast in ([], ["--fast"]):
            with self.subTest(fast=fast):
                args = MAIN.parse_args(STAG + fast)
                ham, fermion = MAIN.build_hamiltonian(args, Geometry(2, 4, 4, 3), md_target="cpu")
                self.assertIs(type(ham), FastStaggeredHamiltonian if fast else StaggeredHamiltonian)
                self.assertIs(type(ham.gauge), WilsonGaugeAction)
                self.assertIs(fermion, ham.fermion)
                plain = self.run_main(STAG + fast + ["--n-traj", "2"], f"plain_{len(fast)}")
                none = self.run_main(STAG + fast + ["--n-traj", "2", "--md-kernels", "none"], f"none_{len(fast)}")
                extra = json.loads((none / "checkpoint.json").read_text())["extra"]
                self.assertNotIn("md_kernels", extra)
                self.assertNotIn("resolved_kernels", extra)
                for a, b in _paired_rows(self, plain, none):
                    self.assertEqual([a[c] for c in DETERMINISTIC], [b[c] for c in DETERMINISTIC])

    def test_resume_key(self):
        """A run with --md-kernels all resumes bitwise with all or the same explicit list; resuming it
        without them or with another list is refused, and so is adding them to a run without."""
        reason = md_reason("cpu")
        if reason is not None:
            self.skipTest(f"host build unavailable: {reason}")
        base = STAG + ["--fast", "--checkpoint-every", "2"]
        full = self.run_main(base + ["--md-kernels", "all", "--n-traj", "4"], "full")
        part = self.tmp / "part"
        MAIN.main(base + ["--md-kernels", "all", "--n-traj", "2", "--out", str(part)])
        MAIN.main(base + ["--md-kernels", "gauge_force,update", "--n-traj", "4", "--out", str(part), "--resume"])
        for a, b in _paired_rows(self, full, part):
            self.assertEqual([a[c] for c in DETERMINISTIC], [b[c] for c in DETERMINISTIC])
        for other in (["--md-kernels", "gauge_force"], ["--md-kernels", "update"], []):
            argv = base + other + ["--n-traj", "5", "--out", str(part), "--resume"]
            with self.subTest(other=other), self.assertRaisesRegex(SystemExit, r"^--resume: .*md_kernels: "):
                MAIN.main(argv)
        old = self.run_main(base + ["--n-traj", "1"], "old")
        with self.assertRaisesRegex(SystemExit, r"md_kernels: \[\] -> \['gauge_force', 'update'\]"):
            MAIN.main(base + ["--md-kernels", "all", "--n-traj", "2", "--out", str(old), "--resume"])


class CudaStaggeredDriverTest(unittest.TestCase):
    """CUDA twin: main_hmc.py --device cuda --fermions staggered --fast --md-kernels all on 4^4, batch
    4, against the same run without the kernels: dH within 1e-9, the same accept decisions."""

    @classmethod
    def setUpClass(cls):
        reason = md_reason("cuda")
        if reason is not None:
            raise unittest.SkipTest(f"cuda MD kernels unavailable: {reason}")

    def test_cuda_md_kernels_reproduce_the_torch_run(self):
        base = [a for a in STAG if a != "cpu"]
        base[base.index("--device") + 1:base.index("--device") + 1] = ["cuda"]
        base += ["--D", "4", "--T", "4", "--L", "4", "--beta", "5.6", "--batch", "4", "--fast", "--n-traj", "3",
                 "--start", "cold"]  # accepted trajectories (a Haar start at 4^4 rejects them all)
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "ref"
            MAIN.main(base + ["--out", str(ref)])
            for md in ("all", "gauge_force", "update"):
                with self.subTest(md=md):
                    out = Path(tmp) / md
                    MAIN.main(base + ["--md-kernels", md, "--out", str(out)])
                    worst = 0.0
                    for x, y in _paired_rows(self, ref, out):
                        worst = max(worst, abs(float(x["dH"]) - float(y["dH"])))
                        self.assertLess(abs(float(x["dH"]) - float(y["dH"])), 1e-9)
                        for col in ("accepted", "solves"):
                            self.assertEqual(x[col], y[col], col)
                        self.assertLessEqual(abs(int(x["cg_iter"]) - int(y["cg_iter"])), int(x["solves"]))
                    _say(f"  main_hmc staggered 4^4 cuda --md-kernels {md}: max |dH - dH(torch)| {worst:.1e}")
                    info = json.loads((out / "run_meta.json").read_text())["run"]["md_kernels"]
                    self.assertEqual(info["target"], "cuda")


if __name__ == "__main__":
    unittest.main()
