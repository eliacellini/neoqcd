"""Tests of neoqcd.fermions.mesons: point-source propagators, C_PP and C_AP, effective and PCAC masses.

- Free field (unit links, 8 x 4^3, SU(3), antiperiodic time): the correlators and the local trace
  against an independent numpy evaluation from the momentum-space propagator on the same finite
  lattice and boundary conditions, written in physical coordinates (x = -n, plane waves exp(i p.x),
  literal gamma matrices), at kappa = 0.1 and 0.12, with a source at the origin and one off it on
  the other parity; at kappa = 0.12 the PCAC mass at tau = T/2 is within 10% of m0 = 1/6 (a check
  of the A_0 sign and of the time orientation that does not rest on the numpy reference).
- The free-field comparison detects wrong contractions: A_0 with the wrong sign (gamma_5 gamma_0),
  A_0 built with the Dirac-basis gamma_0 (= diag(1, 1, -1, -1), the chiral gamma_5) and the time axis
  read in array order (job/debug_mesons_fermions.sh MODE=mutants mutates the module itself).
- Random Haar fields (4^4, SU(3), two fields): gamma_5-hermiticity S(y; x) = gamma_5 S(x; y)^dagger
  gamma_5 against a second inversion, gauge covariance of S and invariance of the correlators,
  exact covariance under lattice translations (an odd time shift included: the antiperiodic
  boundary cancels in a meson correlator), C_PP > 0, reference = fast (double), mixed = double,
  CUDA (fused hop, mixed precision) = CPU when a GPU is present.
- Analysis: cosh effective mass of an exact cosh, PCAC mass of an exact cosh / sinh pair, the
  jackknife of a mean = the standard error, symmetrise, analyse_correlators on synthetic data.
"""

import itertools
import math
import unittest

import numpy as np
import torch

from neoqcd.fermions._gauge import SUN_haar, SUN_identity
from neoqcd.fermions.lattice import Geometry, gauge_transform_links
from neoqcd.fermions.mesons import (
    PointPropagator,
    analyse_correlators,
    bilinear_gammas,
    cosh_effective_mass,
    jackknife,
    local_trace,
    meson_correlator,
    meson_correlators,
    pcac_mass,
    symmetrise,
)

C = torch.complex128
FREE = Geometry(4, 8, 4, 3)
RAND = Geometry(4, 4, 4, 3)


# ---- independent numpy reference (physical coordinates) -----------------------------------------
def np_gammas():
    """openQCD chiral basis written out (doc/fermions.md section 2), gamma_5 = g0 g1 g2 g3."""
    s = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]], complex),
         np.array([[1, 0], [0, -1]], complex)]
    Z, I2 = np.zeros((2, 2), complex), np.eye(2, dtype=complex)
    g = [np.block([[Z, -I2], [-I2, Z]])] + [np.block([[Z, -1j * sk], [1j * sk, Z]]) for sk in s]
    return g, g[0] @ g[1] @ g[2] @ g[3]


def np_free(T, L, kappa, Nc):
    """Free Wilson correlators C_PP(tau), C_AP(tau) and tr S(y; y), numpy, from
        S(x; 0) = (1/V) sum_p exp(i p.x) D(p)^-1,  D(p) = 1 - 2 kappa sum cos p + 2 i kappa sum gamma sin p,
    p_0 = (2 n + 1) pi / T, p_k = 2 pi n / L, x the physical coordinate; with
    f(tau, pvec) = (1/T) sum_p0 exp(i p0 tau) D(p)^-1 the spatial sum gives
        C_XY(tau) = Nc / L^3 sum_pvec tr[Gamma_X f Gamma_Y g5 f^dagger g5]."""
    g, g5 = np_gammas()
    p0 = (2 * np.arange(T) + 1) * np.pi / T
    pk = 2 * np.pi * np.arange(L) / L
    pv = np.array(list(itertools.product(pk, pk, pk)))  # (P, 3)
    mom = np.concatenate([np.broadcast_to(p0[:, None, None], (T, len(pv), 1)),
                          np.broadcast_to(pv[None], (T, len(pv), 3))], axis=-1)  # (T, P, 4)
    Dp = (1 - 2 * kappa * np.cos(mom).sum(-1))[..., None, None] * np.eye(4) + 2j * kappa * np.einsum(
        "tpm,mab->tpab", np.sin(mom), np.array(g))
    Di = np.linalg.inv(Dp)
    tau = np.arange(T)
    f = np.einsum("uq,qpab->upab", np.exp(1j * tau[:, None] * p0[None, :]) / T, Di)
    P5, A0 = g5, g[0] @ g5

    def corr(GX, GY):
        c = np.einsum("ab,upbc,cd,de,upfe,fa->u", GX, f, GY, g5, f.conj(), g5)
        return Nc * c / L ** 3

    trace = Nc * np.trace(Di, axis1=-2, axis2=-1).sum() / (T * L ** 3)
    return {"PP": corr(P5, P5), "AP": corr(A0, P5), "trace": trace}


def unit_links(geometry, batch=1):
    return SUN_identity(geometry.link_shape(batch)[:-1], dtype=C)


def random_links(geometry, batch, seed):
    g = torch.Generator().manual_seed(seed)
    return SUN_haar(geometry.link_shape(batch)[:-1], generator=g)


def rel(a, b):
    a, b = torch.as_tensor(a), torch.as_tensor(b)
    return float((a - b).abs().max() / b.abs().max())


def as_matrix(block):
    """(S, N, S, N) -> (S N, S N)."""
    n = block.shape[0] * block.shape[1]
    return block.reshape(n, n)


def gamma5_full(geometry):
    g5 = bilinear_gammas(geometry.D)["P"]
    return torch.kron(g5, torch.eye(geometry.N, dtype=C))


class FreeFieldTest(unittest.TestCase):
    SOURCES = ((0, 0, 0, 0), (3, 1, 2, 1))  # even and odd site

    @classmethod
    def setUpClass(cls):
        cls.data = {}
        U = unit_links(FREE)
        for kappa in (0.1, 0.12):
            P = PointPropagator(U, kappa, FREE, method="fast", precision="double", tol=1e-12)
            for site in cls.SOURCES:
                prop, info = P.propagator(site)
                cls.data[kappa, site] = (prop, info)

    def test_correlators_against_momentum_sum(self):
        T, L = FREE.T, FREE.L
        for kappa in (0.1, 0.12):
            ref = np_free(T, L, kappa, FREE.N)
            for site in self.SOURCES:
                with self.subTest(kappa=kappa, site=site):
                    prop, info = self.data[kappa, site]
                    self.assertLess(info["residual"].max().item(), 1e-10)
                    c = meson_correlators(prop, site)
                    self.assertLess(c["imag"], 1e-12)
                    for name in ("PP", "AP"):
                        self.assertLess(rel(c[name][0], torch.from_numpy(ref[name].real)), 1e-9, name)
                    self.assertLess(abs(ref["PP"].imag).max(), 1e-12)
                    tr = local_trace(prop, site)[0].item()
                    self.assertLess(abs(tr - ref["trace"]) / abs(ref["trace"]), 1e-9)
                    self.assertTrue(bool((c["PP"] > 0).all()))

    def test_reference_solver_agrees(self):
        site = self.SOURCES[1]
        P = PointPropagator(unit_links(FREE), 0.12, FREE, method="reference", tol=1e-12)
        prop, _ = P.propagator(site)
        self.assertLess(rel(prop, self.data[0.12, site][0]), 1e-9)

    def test_pcac_mass_near_m0(self):
        # tree level: m_PCAC -> m0 (1 + O(m0)); 0.1604 at tau = T/2 on 8 x 4^3 for m0 = 1/6
        kappa = 0.12
        m0 = 1 / (2 * kappa) - 4
        site = self.SOURCES[1]
        c = meson_correlators(self.data[kappa, site][0], site)
        m = pcac_mass(symmetrise(c["AP"][0].numpy(), odd=True), symmetrise(c["PP"][0].numpy()))
        self.assertLess(abs(m[-1] / m0 - 1), 0.1, m)
        self.assertTrue(all(v > 0 for v in m[1:]), m)

    def test_wrong_contractions_are_detected(self):
        kappa, site = 0.12, self.SOURCES[1]
        prop = self.data[kappa, site][0]
        ref = torch.from_numpy(np_free(FREE.T, FREE.L, kappa, FREE.N)["AP"].real)
        gam = bilinear_gammas(4)
        g5 = gam["P"]
        dirac_g0 = torch.diag(torch.tensor([1, 1, -1, -1], dtype=C))
        good = meson_correlator(prop, site, gam["A0"], g5)[0].real
        self.assertLess(rel(good, ref), 1e-9)
        mutants = {
            "A0 sign (gamma_5 gamma_0)": meson_correlator(prop, site, g5 @ gam["A0"] @ g5, g5)[0].real,
            "A0 from the Dirac-basis gamma_0": meson_correlator(prop, site, dirac_g0 @ g5, g5)[0].real,
            "array time order": good[(-torch.arange(FREE.T)) % FREE.T],
        }
        for name, c in mutants.items():
            with self.subTest(mutant=name):
                self.assertGreater(rel(c, ref), 0.5)


class RandomFieldTest(unittest.TestCase):
    KAPPA = 0.15
    Y = (0, 1, 2, 3)  # even
    X = (3, 0, 2, 2)  # odd

    @classmethod
    def setUpClass(cls):
        cls.U = random_links(RAND, 2, seed=8101)
        cls.P = PointPropagator(cls.U, cls.KAPPA, RAND, tol=1e-12)
        cls.prop_y, cls.info_y = cls.P.propagator(cls.Y)

    def test_gamma5_hermiticity_second_inversion(self):
        prop_x, _ = self.P.propagator(self.X)
        G5 = gamma5_full(RAND)
        for b in range(2):
            with self.subTest(field=b):
                back = as_matrix(prop_x[(b,) + self.Y])  # S(y; x): second inversion, source x
                fwd = as_matrix(self.prop_y[(b,) + self.X])  # S(x; y)
                self.assertLess(rel(back, G5 @ fwd.conj().T @ G5), 1e-9)
                self.assertGreater(rel(back, fwd), 1e-2)  # not trivially equal

    def test_gauge_covariance(self):
        g = torch.Generator().manual_seed(8102)
        omega = SUN_haar((2,) + RAND.lattice + (RAND.N,), generator=g)
        Pg = PointPropagator(gauge_transform_links(self.U, omega), self.KAPPA, RAND, tol=1e-12)
        prop_g, _ = Pg.propagator(self.Y)
        om_y = omega[(slice(None),) + self.Y]  # (B, N, N)
        expected = torch.einsum("b...ad,b...sdte,bce->b...satc", omega, self.prop_y, om_y.conj())
        self.assertLess(rel(prop_g, expected), 1e-9)
        self.assertGreater(rel(prop_g, self.prop_y), 1e-2)
        c, cg = meson_correlators(self.prop_y, self.Y), meson_correlators(prop_g, self.Y)
        for name in ("PP", "AP"):
            self.assertLess(rel(cg[name], c[name]), 1e-9, name)
        self.assertLess(rel(local_trace(prop_g, self.Y), local_trace(self.prop_y, self.Y)), 1e-9)
        self.assertTrue(bool((c["PP"] > 0).all()))

    def test_translation_covariance(self):
        # o---o---o   the field and the source move together by a lattice vector;
        # |   |   |   the boundary phase stays on the array t = 0 links, which only
        # o---o---o   flips the sign of S on some time slices: it cancels in C(tau)
        c = meson_correlators(self.prop_y, self.Y)
        for a in ((1, 2, 3, 1), (2, 0, 0, 0)):
            with self.subTest(shift=a):
                Ut = torch.roll(self.U, shifts=a, dims=(2, 3, 4, 5))
                site = tuple((y + s) % n for y, s, n in zip(self.Y, a, RAND.lattice))
                prop_t, _ = PointPropagator(Ut, self.KAPPA, RAND, tol=1e-12).propagator(site)
                ct = meson_correlators(prop_t, site)
                for name in ("PP", "AP"):
                    self.assertLess(rel(ct[name], c[name]), 1e-9, name)
        # a different source on the same field gives a different correlator (the test is not empty)
        other = meson_correlators(self.P.propagator(self.X)[0], self.X)
        self.assertGreater(rel(other["PP"], c["PP"]), 1e-3)

    def test_reference_and_mixed_precision(self):
        ref, info = PointPropagator(self.U, self.KAPPA, RAND, method="reference", tol=1e-12).propagator(self.Y)
        self.assertLess(info["residual"].max().item(), 1e-10)
        self.assertLess(rel(ref, self.prop_y), 1e-9)
        mixed, info = PointPropagator(self.U, self.KAPPA, RAND, precision="mixed", tol=1e-10).propagator(self.Y)
        self.assertLess(info["residual"].max().item(), 1e-7)
        c, cm = meson_correlators(self.prop_y, self.Y), meson_correlators(mixed, self.Y)
        for name in ("PP", "AP"):
            self.assertLess(rel(cm[name], c[name]), 1e-7, name)

    def test_batch_independence(self):
        # each field's propagator is that of the field solved alone (freeze=True in lean_cg)
        alone, _ = PointPropagator(self.U[1:], self.KAPPA, RAND, tol=1e-12).propagator(self.Y)
        self.assertLess(rel(alone[0], self.prop_y[1]), 1e-10)

    def test_unconverged_solve_raises(self):
        with self.assertRaises(RuntimeError):
            PointPropagator(self.U, self.KAPPA, RAND, tol=1e-12, max_iter=3).propagator(self.Y)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_cuda_fused_mixed_equals_cpu(self):
        P = PointPropagator(self.U.cuda(), self.KAPPA, RAND, precision="mixed", kernel="auto", tol=1e-10)
        prop, info = P.propagator(self.Y)
        self.assertLess(info["residual"].max().item(), 1e-7)
        c, cc = meson_correlators(self.prop_y, self.Y), meson_correlators(prop, self.Y)
        for name in ("PP", "AP"):
            self.assertLess(rel(cc[name].cpu(), c[name]), 1e-7, name)


class AnalysisTest(unittest.TestCase):
    def test_cosh_effective_mass_exact(self):
        for T, m in ((8, 0.6), (16, 0.35), (16, 2.5)):
            tau = np.arange(T)
            c = 3.0 * np.cosh(m * (tau - T / 2))
            meff = cosh_effective_mass(c)
            self.assertEqual(meff.shape, (T // 2,))
            self.assertLess(np.abs(meff - m).max(), 1e-12 * max(1.0, m))
        self.assertTrue(np.isnan(cosh_effective_mass(np.array([1.0, 1.0, 2.0, 1.0]))).all())

    def test_pcac_mass_formula(self):
        # c_ap = sinh(m (T/2 - tau)), c_pp = cosh(m (tau - T/2)): [c_ap(tau+1) - c_ap(tau-1)] / (4 c_pp) = -sinh(m) / 2
        T, m = 16, 0.4
        tau = np.arange(T)
        mp = pcac_mass(np.sinh(m * (T / 2 - tau)), np.cosh(m * (tau - T / 2)))
        self.assertEqual(mp.shape, (T // 2,))
        self.assertLess(np.abs(mp + math.sinh(m) / 2).max(), 1e-13)

    def test_jackknife_and_symmetrise(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(12, 3))
        v, e = jackknife(lambda a: a, x)
        self.assertLess(np.abs(v - x.mean(0)).max(), 1e-15)
        self.assertLess(np.abs(e - x.std(0, ddof=1) / math.sqrt(12)).max(), 1e-14)
        c = np.arange(6.0)
        self.assertEqual(symmetrise(c).tolist(), [0.0, 3.0, 3.0, 3.0, 3.0, 3.0])
        self.assertEqual(symmetrise(c, odd=True).tolist(), [0.0, -2.0, -1.0, 0.0, 1.0, 2.0])

    def test_analyse_synthetic(self):
        rng = np.random.default_rng(7)
        T, m, mq = 16, 0.5, 0.05
        tau = np.arange(T)
        pp = np.cosh(m * (tau - T / 2)) * (1 + 0.01 * rng.normal(size=(20, 4, T)))
        # C_AP with d~_0 C_AP = 2 mq C_PP for a cosh / sinh pair: C_AP = -(2 mq / sinh m) sinh(m (T/2 - tau))
        ap = -(2 * mq / math.sinh(m)) * np.sinh(m * (T / 2 - tau)) * (1 + 0.01 * rng.normal(size=(20, 4, T)))
        out = analyse_correlators(pp, ap, trace=rng.normal(size=(20, 4)))
        self.assertEqual((out["chains"], out["sources_per_chain"], out["T"]), (20, 4, T))
        self.assertLess(abs(out["m_eff_window"]["value"] - m), 5 * out["m_eff_window"]["err"] + 1e-3)
        self.assertLess(abs(out["m_pcac_window"]["value"] - mq), 5 * out["m_pcac_window"]["err"] + 1e-4)
        self.assertLess(out["reflection"]["PP_even"]["max_abs_pull"], 5.0)
        self.assertIn("m_eff_window_diff", out["source_groups"])
        self.assertGreater(out["C_PP_min"], 0)


if __name__ == "__main__":
    unittest.main()
