"""Tests of neoqcd.fermions.pf_noise (measurement of the pseudofermion noise in the work, the design note
doc/pseudofermion_flow.md, section 4), against dense matrices on tiny lattices:

- the filter series exp(+-(a1 K^dag + a2 K^dag^2)) v against the dense matrix exponential;
- the fixed-field works of every estimator (plain, UV filter, Hasenbusch heavy + ratio) for given eta
  against eta^dag (Z^dag Z - 1) eta with the dense transfer matrices, for a kappa jump and a link change;
- the exact factor S_ex = 2 a2 Re tr_e K^2 = -log |det P|^2 and the invariance of the marginal work
  (sum log a^R + dS_ex = sum log a); the zero gain of the heavy split for a kappa jump at fixed kappa_h;
- the loop count of Re tr_e K^2 (plaquettes and the L = 4 winding lines) and tr[(H + H^dag)^2] = 384 V
  against the dense 4^4 matrices, antiperiodic and periodic;
- the exact law of the fixed-field work (mean, variance, E exp(-nu) = 1) by sampling;
- the maps (stout layer, link rotation, block-distance masks) and the block split at a zero map;
- the statistics (variances, V_U, ESS(N), the ESS fit, the exact-spectrum branch) on synthetic data.
"""

import math
import unittest

import numpy as np
import torch

from neoqcd.fermions.algebra import expi, random_algebra
from neoqcd.fermions.ddhmc import BlockDecomposition
from neoqcd.fermions.lattice import Geometry
from neoqcd.fermions.pf_noise import (Variant, appendix_counts, block_link_distance, block_split_works,
                                      dense_dhat, dense_filter_matrix, dense_work, even_odd_operator,
                                      filter_exponential, fit_ess, fixed_field_works, link_rotation, noise_spectrum,
                                      noise_statistics, spectrum_statistics, stout_layer, trace_k2_analytic,
                                      transfer_matrix, winding_retr_sum)

G = Geometry(4, 4, 2, 3)  # 4 x 2^3: n = 192 on the even sites
G4 = Geometry(4, 4, 4, 3)  # 4^4: n = 1536, every extent 4 (winding lines in all directions)
TOL = 1e-13


def random_links(g, batch, seed, scale=0.5):
    return expi(scale * random_algebra(g.link_shape(batch), torch.Generator().manual_seed(seed)))


def random_half(g, batch, seed):
    return torch.randn((batch, g.volume // 2, g.spin, g.N), generator=torch.Generator().manual_seed(seed),
                       dtype=torch.complex128)


def dense_P_pair(D, a1, a2):
    """(P, P^-1) dense."""
    return dense_filter_matrix(D, a1, a2, -1.0), dense_filter_matrix(D, a1, a2, +1.0)


class FilterSeriesTest(unittest.TestCase):
    """filter_exponential against the dense exp(sign X)^dagger, X = a1 K + a2 K^2 (kills: K instead of
    K^dagger, a wrong sign or 1/n, a dropped a2 term)."""

    def test_series_matches_dense(self):
        U = random_links(G, 2, 1)
        op = even_odd_operator(U, 0.15, G)
        D = dense_dhat(U, 0.15, G)
        v = random_half(G, 2, 2)
        flat = v.reshape(2, -1, 1)
        for a1, a2 in ((1.0, 0.0), (1.0, 0.5), (0.7, -0.3)):
            for sign in (-1.0, 1.0):
                got = filter_exponential(op, v, a1, a2, sign).reshape(2, -1, 1)
                ref = torch.matmul(dense_filter_matrix(D, a1, a2, sign), flat)
                err = ((got - ref).abs().max() / ref.abs().max()).item()
                with self.subTest(a1=a1, a2=a2, sign=sign):
                    self.assertLess(err, 1e-12)
        P, Pinv = dense_P_pair(D, 1.0, 0.5)
        eye = torch.eye(D.shape[-1], dtype=D.dtype)
        self.assertLess((torch.matmul(P, Pinv) - eye).abs().max().item(), 1e-12)
        back = filter_exponential(op, filter_exponential(op, v, 1.0, 0.5, 1.0), 1.0, 0.5, -1.0)
        self.assertLess((back - v).abs().max().item(), 1e-12)


class WorkTest(unittest.TestCase):
    """Per-sample works of every estimator against the dense formulas (module doc of pf_noise)."""

    KAPPA = 0.15
    KAPPA_H = 0.11
    VARIANTS = [Variant("plain"), Variant("filter", 1.0, 0.0), Variant("filter", 1.0, 0.5),
                Variant("filter", 0.6, 0.2), Variant("heavy", kappa_heavy=KAPPA_H)]

    def maps(self):
        U0 = random_links(G, 2, 11)
        U1 = link_rotation(U0, 0.4, torch.Generator().manual_seed(12))
        return {"kappa": (U0, U0, self.KAPPA, self.KAPPA + 0.01), "link": (U0, U1, self.KAPPA, self.KAPPA)}

    def dense_Z(self, U0, U1, k0, k1, variant):
        D0, D1 = dense_dhat(U0, k0, G), dense_dhat(U1, k1, G)
        if variant.kind == "plain":
            return {"": transfer_matrix(D0, D1)}
        if variant.kind == "filter":
            P1 = dense_filter_matrix(D1, variant.a1, variant.a2, -1.0)
            P0inv = dense_filter_matrix(D0, variant.a1, variant.a2, +1.0)
            return {"": transfer_matrix(D0, D1, torch.matmul(P1, P0inv))}
        H0, H1 = dense_dhat(U0, variant.kappa_heavy, G), dense_dhat(U1, variant.kappa_heavy, G)
        Zh = transfer_matrix(H0, H1)
        Zr = torch.linalg.solve(D1.mH, torch.matmul(H1.mH, torch.linalg.solve(H0.mH, D0.mH)))
        return {":heavy": Zh, ":ratio": Zr}

    def test_works_match_dense(self):
        for name, (U0, U1, k0, k1) in self.maps().items():
            cols, first = fixed_field_works(U0, U1, k0, k1, G, self.VARIANTS, K=2,
                                            generator=torch.Generator().manual_seed(13), tol=TOL, keep_first=True)
            for v in self.VARIANTS:
                for suffix, Z in self.dense_Z(U0, U1, k0, k1, v).items():
                    eta = first["eta_heavy"][v.kappa_heavy] if suffix == ":heavy" else first["eta"]
                    ref = dense_work(Z, eta).numpy()
                    got = cols[v.name + suffix][:, 0]
                    with self.subTest(map=name, variant=v.name + suffix):
                        if suffix == ":heavy" and name == "kappa":
                            self.assertTrue(np.all(got == 0.0))  # M_h unchanged: exactly zero, no solve
                        self.assertGreater(np.abs(ref).max(), 1e-3 if suffix != ":heavy" or name != "kappa" else -1)
                        self.assertLess(np.abs(got - ref).max(), 1e-8)

    def test_exact_factor_and_invariance(self):
        """S_ex = -log |det P|^2 = 2 Re tr_e (a1 K + a2 K^2) (dense; tr_e K = 0 needs extents >= 4, which
        this 4 x 2^3 lattice does not have, so the a1 term is kept here), and the invariance
        sum log a^R + dS_ex = sum log a."""
        for name, (U0, U1, k0, k1) in self.maps().items():
            D0, D1 = dense_dhat(U0, k0, G), dense_dhat(U1, k1, G)
            log_a = spectrum_statistics(noise_spectrum(transfer_matrix(D0, D1)))["log_a"]
            for a1, a2 in ((1.0, 0.0), (1.0, 0.5), (0.6, 0.2)):
                S_ex = []
                for D in (D0, D1):
                    P, _ = dense_P_pair(D, a1, a2)
                    eye = torch.eye(D.shape[-1], dtype=D.dtype)
                    K = eye - D
                    trK = torch.diagonal(K, dim1=-2, dim2=-1).sum(-1).real
                    trK2 = (K * K.transpose(-1, -2)).sum((-1, -2)).real
                    s_ex = 2.0 * (a1 * trK + a2 * trK2)
                    logdetP2 = 2.0 * torch.linalg.slogdet(P)[1]
                    with self.subTest(map=name, a1=a1, a2=a2):
                        self.assertLess((-logdetP2 - s_ex).abs().max().item(), 1e-10)
                    S_ex.append(s_ex)
                P1, _ = dense_P_pair(D1, a1, a2)
                _, P0inv = dense_P_pair(D0, a1, a2)
                log_aR = spectrum_statistics(noise_spectrum(transfer_matrix(D0, D1, torch.matmul(P1, P0inv))))["log_a"]
                inv = log_aR + (S_ex[1] - S_ex[0]).numpy()
                with self.subTest(map=name, a1=a1, a2=a2, check="invariance"):
                    self.assertLess(np.abs(inv - log_a).max(), 1e-9)

    def test_spectrum_and_heavy_identity(self):
        """noise_spectrum = eigenvalues of M'^-1 M; sum log a = log det M - log det M'. Kappa jump at fixed
        kappa_h: heavy spectrum identically 1, ratio spectrum = plain spectrum, and the stochastic ratio
        work equals the plain one sample by sample (same eta): zero gain (note, 2.5 (1))."""
        U0, _, k0, k1 = self.maps()["kappa"]
        D0, D1 = dense_dhat(U0, k0, G), dense_dhat(U0, k1, G)
        a = noise_spectrum(transfer_matrix(D0, D1))
        M0, M1 = torch.matmul(D0.mH, D0), torch.matmul(D1.mH, D1)
        ref = torch.sort(torch.linalg.eigvals(torch.linalg.solve(M1, M0)).real, dim=-1).values
        self.assertLess((a - ref).abs().max().item(), 1e-10)
        logdet = 2.0 * (torch.linalg.slogdet(D0)[1] - torch.linalg.slogdet(D1)[1])
        self.assertLess(np.abs(spectrum_statistics(a)["log_a"] - logdet.numpy()).max(), 1e-10)
        Z = self.dense_Z(U0, U0, k0, k1, Variant("heavy", kappa_heavy=self.KAPPA_H))
        self.assertLess((noise_spectrum(Z[":heavy"]) - 1.0).abs().max().item(), 1e-12)
        self.assertLess((noise_spectrum(Z[":ratio"]) - a).abs().max().item(), 1e-10)
        variants = [Variant("plain"), Variant("heavy", kappa_heavy=self.KAPPA_H)]
        cols, _ = fixed_field_works(U0, U0, k0, k1, G, variants, K=3, generator=torch.Generator().manual_seed(14),
                                    tol=TOL)
        name = variants[1].name
        self.assertLess(np.abs(cols[name + ":ratio"] - cols["plain"]).max(), 1e-9)
        self.assertTrue(np.all(cols[name + ":heavy"] == 0.0))


class LoopCountTest(unittest.TestCase):
    """Re tr_e K^2 = -32 kappa^4 sum_p Re tr U_p + 128 kappa^4 sum s_mu Re tr L_mu on 4^4 (every direction
    winds) and tr[(H + H^dag)^2] = 384 V, against the dense matrices, antiperiodic and periodic in time
    (kills: a wrong winding coefficient, the boundary sign, the 1/4 per line, a plaquette factor)."""

    def test_counts_4x4(self):
        kappa = 0.153
        U = random_links(G4, 1, 21, scale=0.35)
        for time_sign in (-1.0, 1.0):
            c = appendix_counts(U, kappa, G4, time_sign, full_hopping=True)
            with self.subTest(time_sign=time_sign):
                self.assertGreater(abs(c["winding"][0]), 1.0)  # the winding term matters here
                self.assertLess(abs(c["K2_dense"][0] - c["K2_analytic"][0]), 1e-10 * abs(c["K2_dense"][0]))
                self.assertGreater(abs(c["K2_dense"][0] - c["K2_plaquette"][0]), 1e-6)
                self.assertLess(c["trK_abs"][0], 1e-12)
                self.assertLess(abs(c["HH_per_site"][0] - 384.0), 1e-9)
                print(f"\n4^4 time_sign {time_sign:+.0f}: P = {c['plaquette'][0]:.4f}, tr_e KK^dag/(k^4 V/2) = "
                      f"{c['KKd_per_site'][0]:.6f} (3072 + 1152 P = {3072 + 1152 * c['plaquette'][0]:.6f}), "
                      f"tr_e (K + K^dag)^2/(k^4 V/2) = {c['KpKd2_per_site'][0]:.6f}, 6144 + 256 w/(V/2) = "
                      f"{6144 + 256 * c['winding'][0] / 128:.6f}")
        # the winding lines change sign with the time boundary condition in the time direction only
        w_ap, w_p = winding_retr_sum(U, G4, -1.0), winding_retr_sum(U, G4, 1.0)
        self.assertGreater((w_p - w_ap).abs().item(), 1e-3)
        with self.assertRaises(ValueError):
            trace_k2_analytic(random_links(G, 1, 22), kappa, G)


class SamplingLawTest(unittest.TestCase):
    """The fixed-field work of a kappa jump sampled 2400 times at one configuration: mean sum (a-1),
    variance sum (a-1)^2, mean exp(-nu) = 1, within 5 standard errors from the exact cumulants (kills a
    wrong eta normalisation, phi = D_hat eta instead of D_hat^dag eta, the wrong kappa in the action)."""

    def test_law(self):
        U1 = random_links(G, 1, 31, scale=0.5)
        U = U1.expand((240,) + tuple(U1.shape[1:])).clone()
        k0, k1 = 0.15, 0.16
        a = noise_spectrum(transfer_matrix(dense_dhat(U[:1], k0, G), dense_dhat(U[:1], k1, G)))[0].numpy()
        self.assertGreater(a.min(), 0.5)  # the weight has a finite variance
        d = a - 1.0
        cols, _ = fixed_field_works(U, U, k0, k1, G, [Variant("plain")], K=10,
                                    generator=torch.Generator().manual_seed(32), tol=TOL)
        x = cols["plain"].reshape(-1)
        n = x.size
        mean, var = d.sum(), (d ** 2).sum()
        kappa4 = 6.0 * (d ** 4).sum()  # fourth cumulant (k - 1)! sum (a - 1)^k
        self.assertGreater(var, 0.05)
        self.assertLess(abs(x.mean() - mean), 5.0 * math.sqrt(var / n))
        self.assertLess(abs(x.var(ddof=1) - var), 5.0 * math.sqrt((kappa4 + 2.0 * var ** 2) / n))
        nu = x - np.log(a).sum()
        second = np.exp((2.0 * np.log(a) - np.log(2.0 * a - 1.0)).sum())
        self.assertLess(abs(np.exp(-nu).mean() - 1.0), 5.0 * math.sqrt((second - 1.0) / n))
        print(f"\nsampling law: mean {x.mean():.4f} (exact {mean:.4f}), variance {x.var(ddof=1):.4f} (exact {var:.4f}), "
              f"mean exp(-nu) {np.exp(-nu).mean():.4f}")


class MapTest(unittest.TestCase):

    def test_stout_layer(self):
        U = random_links(G, 2, 41)
        U0, lj0 = stout_layer(U, 0.0, G)
        self.assertLess((U0 - U).abs().max().item(), 1e-14)
        self.assertLess(lj0.abs().max().item(), 1e-12)
        U1, lj = stout_layer(U, 0.05, G)
        self.assertGreater((U1 - U).abs().max().item(), 1e-3)
        eye = torch.eye(3, dtype=U.dtype)
        self.assertLess((torch.matmul(U1, U1.mH) - eye).abs().max().item(), 1e-12)
        self.assertEqual(tuple(lj.shape), (2,))
        self.assertTrue(bool(torch.isfinite(lj).all()) and lj.abs().max().item() > 1e-3)

    def test_link_rotation(self):
        U = random_links(G, 3, 42)
        theta = 1e-3
        U1 = link_rotation(U, theta, torch.Generator().manual_seed(43))
        changed = (U1 - U).abs().reshape(3, G.D, -1, 9).amax(-1) > 0
        self.assertEqual(int(changed.sum()), 3)  # one link per configuration
        self.assertTrue(bool(changed[:, 1, 0].all()))
        R = torch.matmul(U1[:, 1, 0, 0, 0, 0], U[:, 1, 0, 0, 0, 0].mH)  # exp(i X)
        retr = torch.diagonal(R, dim1=-2, dim2=-1).sum(-1).real
        # Re tr exp(iX) = 3 - tr X^2 / 2 + O(theta^4), tr X^2 = theta^2
        self.assertLess((3.0 - retr - theta ** 2 / 2).abs().max().item(), 1e-11)

    def test_block_distance_counts(self):
        g = Geometry(4, 8, 8, 3)
        d = block_link_distance(BlockDecomposition(g, 4))
        counts = [int((d == k).sum()) for k in range(3)]
        # per 4^4 block: 256 cut links, 32 links inside the 2^4 core, 736 others; 16 blocks
        self.assertEqual(counts, [16 * 256, 16 * 736, 16 * 32])
        self.assertEqual(int(d.numel()), sum(counts))


class BlockSplitTest(unittest.TestCase):
    """block_split_works at the identity map: both factors' works vanish (refresh and action of the
    same term at the same links and kappa); for a kappa jump both are nonzero."""

    def test_zero_and_jump(self):
        U = random_links(G4, 1, 51, scale=0.4)
        blocks = BlockDecomposition(G4, 2)
        out = block_split_works(U, U, 0.13, 0.13, blocks, K=1, generator=torch.Generator().manual_seed(52), tol=TOL)
        for name in ("block", "schur"):
            self.assertLess(np.abs(out[name]).max(), 1e-8, name)
        out = block_split_works(U, U, 0.13, 0.135, blocks, K=1, generator=torch.Generator().manual_seed(53), tol=TOL)
        for name in ("block", "schur"):
            self.assertGreater(np.abs(out[name]).max(), 1e-4, name)


class StatisticsTest(unittest.TestCase):
    """noise_statistics on synthetic Gaussian works (g_c ~ N(0, 0.3), dS ~ N(0, 0.5)): sigma^2_phi, V_U,
    ESS(1) = exp(-0.8), ESS_inf = exp(-0.3), C = e^0.5 - 1 within 5 bootstrap errors (kills a ddof or a
    sigma^2/K slip, a wrong group average in ESS(N)); fit_ess on exact data; the exact-spectrum branch."""

    def test_gaussian(self):
        rng = np.random.default_rng(61)
        n_c, K = 3000, 16
        g = rng.normal(0.0, math.sqrt(0.3), n_c)
        dS = rng.normal(0.0, math.sqrt(0.5), (n_c, K))
        st = noise_statistics(dS, g, n_boot=40, seed=62)
        v, e = st["value"], st["error"]
        for key, ref in (("sigma2_phi", 0.5), ("V_U", 0.3), ("ess_1", math.exp(-0.8)), ("ess_inf", math.exp(-0.3)),
                         ("C", math.exp(0.5) - 1.0), ("r", 0.5 / 0.3), ("V_tot", 0.8)):
            with self.subTest(key=key):
                self.assertLess(abs(v[key] - ref), 5.0 * e[key] + 1e-12, f"{key}: {v[key]} +- {e[key]} vs {ref}")

    def test_fit_exact(self):
        Ns = [1, 2, 4, 8, 16]
        ess_inf, C = fit_ess(Ns, [0.5 / (1.0 + 0.7 / N) for N in Ns])
        self.assertAlmostEqual(ess_inf, 0.5, places=12)
        self.assertAlmostEqual(C, 0.7, places=12)

    def test_exact_branch(self):
        rng = np.random.default_rng(63)
        n_c, K, n = 1500, 16, 40
        a = 1.0 + 0.08 * rng.normal(size=(n_c, n))
        dS = ((a[:, None, :] - 1.0) * rng.exponential(size=(n_c, K, n))).sum(-1)
        ex = spectrum_statistics(torch.as_tensor(a))
        st = noise_statistics(dS, None, n_boot=40, seed=64, exact=ex)
        v, e = st["value"], st["error"]
        self.assertLess(abs(v["mean_exp_minus_nu"] - 1.0), 5.0 * e["mean_exp_minus_nu"])
        self.assertLess(abs(v["mean_nu"] - v["mean_nu_exact"]), 5.0 * e["mean_nu"])
        self.assertLess(abs(v["sigma2_phi"] - v["sigma2_exact"]), 5.0 * e["sigma2_phi"])
        self.assertLess(abs(v["ess_joint"] - v["ess_joint_pred"]), 5.0 * (e["ess_joint"] + e["ess_joint_pred"]))


#   o---o---o
#   |   |   |   dense 4^4 below, 4 x 2^3 above
#   o---o---o

if __name__ == "__main__":
    unittest.main()
