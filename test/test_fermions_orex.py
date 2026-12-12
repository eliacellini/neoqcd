"""Tests of neoqcd.fermions.orex (O-REX with N_f = 2 Wilson fermions: block-only protocols, options 1
and 2, doc/fermions.md section 5j) and of main/main_orex_fermions.py.

CPU, complex128, fixed seeds. 2D 4 x 4 SU(3), beta 5, kappa 0.18, the defect of two time links at
t = 0 (x = 0, 1) of test_fermions_rex, ladder (0, 0.5, 1). The block Lambda has extents (4, 2) around
the defect (all t, x = 0, 1) at margin 1: 12 active links (the 2 defect links among them); P is the 8
sites of the rest, R has dimension 48, so every determinant can be taken densely.

1. Protocol points: palindromic (bitwise), exact endpoints, K = 0 taken as 1; the K cycle.
2. K = 0 and K = 1 are plain REX: the same links, labels, swap decisions and histories as
   `rex.FermionREX` with the same seeds (periodic translation on), no draw and no solve of the
   protocol terms.
3. Protocol structure (deterministic): option 2 with every Schur step accepted follows the option-1
   path bitwise (links and W_gauge) and has W = W_gauge; inactive links bitwise unchanged; a closed
   protocol has W_gauge = 0; the option-1 W_Schur equals the dense |R(U_end)^-1 R(U_0) eta|^2 - |eta|^2
   for the eta of the draw (eta^dag eta recorded), and the R^dag variant differs; the option-2 floor.
4. Jarzynski: U_0 from the exact-determinant sampler at c = 0.5; <e^{-W}> of K = 4 protocols
   0.5 -> 0.7 against the Z ratio Z(0.7)/Z(0.5) = <e^{-dS_g}> on the same samples (the determinant
   does not depend on c), paired, error from the spread of the chain means; option 1 and option 2;
   a closed protocol 0.5 -> 0.5 gives <e^{-W_Schur}> = 1 (option 1). The mutations (sign of the Schur
   term, R -> R^dag, eta^dag eta forgotten, option 2 without its Schur step) are evaluated on the
   same samples and printed (`MUTATION` lines). The R -> R^dag of option 1 here is the consistent
   one (phi = R^dag(U_0) eta and S = |R^-dag phi|^2), an exact algorithm: Jarzynski cannot see it.
4b. The option-2 Schur step on hot links (beta 1, kappa 0.22, the same block at margin 1, so that
   |det R|^2 changes by large factors under a block move), against the dense R of test code, with
   two mutants injected into the code under test: the Schur step left out (every block proposal
   kept) and R -> R^dag in S_Schur (phi = R(U) eta still, S(U', phi) = |R(U')^-dag phi|^2: not
   exact). The code and a dense control (the same step with S_Schur from the dense R) must pass
   every check. Each mutant must fail the deterministic check and one statistical check (asserted).
   - Deterministic: one `update` of 16 configurations with spies. The Schur term must be refreshed at
     U and evaluated at the block proposal U', once each. S(U', phi) must equal the dense
     |R(U')^-1 R(U) eta|^2 for the eta of the draw. Each decision must be log u < -dS, i.e. accepted
     with probability min(1, exp(-[S(U', phi) - S(U, phi)])), with the uniforms u of the same stream.
     The links afterwards must be U' where accepted and U, bitwise, where rejected. The Schur seed is
     the first of 40 whose batch has both a proposal the block HMC accepted and the Schur step
     rejected, and one that both accepted.
   - Statistical, N = 8192 independent eta per acceptance, expected sizes from the dense matrices
     printed before the code runs:
     (i) detailed balance. For a fixed pair (U, U'), with U' = U and the active links moved, the
     acceptances p_f of U -> U' and p_r of U' -> U obey p_f = rho p_r, where
     rho = |det R(U')|^2 / |det R(U)|^2 (heat bath of phi plus Metropolis). Without the Schur step,
     p_f - rho p_r = 1 - rho; the pair is the one of 12 candidates with the largest predicted
     |1 - rho| / sigma, which must be above 10.
     (ii) a null move (U' = U) is kept with probability 1 (dS = 0 for every eta). The R^dag mutant
     keeps it with probability E_eta min(1, exp(-[|R^-dag R eta|^2 - |eta|^2])) < 1 (dense Monte Carlo).
     The R^dag mutant is close to exact. Its violation of (i) vanishes when R is normal, and R is
     nearly normal here (|R R^dag - R^dag R| at most about 0.02), so (i) cannot see it at any
     affordable N (numpy estimate: |p_f - rho p_r| below 0.005; the dense MC of the test: 0.0000).
     Only its acceptance formula is wrong, and (ii) and the deterministic check see that.
5. Distribution: O-REX with K = 3, each option, against the exact-determinant sampler: plaquette
   and defect action S_D = dS/dc on every rung within 4 sigma (errors from the spread of the chain
   means), swaps accepted.
6. The driver end to end (outputs, the K cycle, the records).
3-5 run again with the block updates on the sub-lattice (`block_lattice="sub"`, classes *SubTest; the
4 x 4 lattice is the whole sub-lattice here, so this checks the code path; the cut itself is tested in
test_fermions_orex_sublattice). The statistical part of 4b only calls the Schur step and is not repeated.
3-5 run once more with the Schur actions in the difference form (`schur_difference`, classes
*DifferenceTest: 3 and 4 on the sub path with the D_Lambda solve there, 4b and 5 on the full path, the
statistical part of 4b included); its own tests are in test_fermions_orex_difference.

The exact-determinant sampler is HMC with the gauge force only and -log det(D^dag D) (dense) in the
Hamiltonian: the molecular dynamics stays reversible and volume preserving, so the Metropolis step
on the full H makes it exact (it only lowers the acceptance).
"""

import importlib.util
import json
import math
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

from neoqcd.fermions.action import QCDAction, bc_plaquette_weights  # noqa: E402
from neoqcd.fermions.algebra import expi, random_algebra  # noqa: E402
from neoqcd.fermions.defect_block import DefectBlockDecomposition, defect_block_origin, dense_schur_complement  # noqa: E402
from neoqcd.fermions.exact import log_det_two_flavour  # noqa: E402
from neoqcd.fermions.hmc import HMC, ActionTerm, Hamiltonian, WilsonGaugeAction  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402
import neoqcd.fermions.orex as orex_module  # noqa: E402
from neoqcd.fermions.orex import FermionOREX, protocol_points  # noqa: E402
from neoqcd.fermions.rex import FermionREX, bc_action_difference, defect_action  # noqa: E402

G2 = Geometry(2, 4, 4, 3)
BETA, KAPPA = 5.0, 0.18
LADDER = (0.0, 0.5, 1.0)
BLOCK = (4, 2)


def defect_mask(g):
    """Two time links at t = 0 (x = 0, 1), layout of utils.Defect (as test_fermions_rex)."""
    d = torch.zeros((g.D,) + g.lattice, dtype=torch.double)
    d[(0, 0, slice(0, 2)) + (0,) * (g.D - 2)] = 1.0
    return torch.stack((1.0 - d, d), dim=0)


DMASK = defect_mask(G2)


def make_blocks():
    return DefectBlockDecomposition(G2, BLOCK, origin=defect_block_origin(DMASK, BLOCK), margin=1)


def smooth(batch, seed, scale=0.5):
    return expi(scale * random_algebra(G2.link_shape(batch), torch.Generator().manual_seed(seed)))


def make_orex(option=1, K=4, n_chains=1, U=None, swap_seed=5, protocol_seed=7, schur_seed=8, **kw):
    return FermionOREX(G2, BETA, KAPPA, DMASK, LADDER, make_blocks(), protocol_steps=K, option=option,
                       block_tau=0.5, block_md_steps=2, block_gauge_substeps=2, block_tol=1e-12, schur_tol=1e-12,
                       protocol_generator=torch.Generator().manual_seed(protocol_seed),
                       schur_generator=torch.Generator().manual_seed(schur_seed), n_chains=n_chains, tau=1.0,
                       n_steps=2, n_gauge_substeps=3, swap_parity="alternating", U=U,
                       swap_generator=torch.Generator().manual_seed(swap_seed), **kw)


def chain_mean_error(values, chains):
    """Mean of `values` and its error from the spread of the per-chain means."""
    values, chains = np.asarray(values, dtype=np.float64), np.asarray(chains)
    means = np.array([values[chains == c].mean() for c in np.unique(chains)])
    return float(values.mean()), float(means.std(ddof=1) / math.sqrt(means.size))


def dense_schur_works(orex, U0, U_end, gen_state, extra=False):
    """(W_Schur, W_Schur with R -> R^dag, eta^dag eta) of the option-1 draw made from a generator in
    `gen_state`: |A eta|^2 - |eta|^2 with A = R(U_end)^-1 R(U_0) (A' = R(U_end)^-dag R(U_0)^dag).
    With `extra`, also the eta average E_eta e^{-W_Schur} = |det R(U_end)|^2 / |det R(U_0)|^2 and the
    eigenvalues a of A^dag A (B, n): Var_eta e^{-W_Schur} = prod 1/(2a - 1) - prod 1/a^2, infinite
    when some a <= 1/2."""
    gen = torch.Generator()
    gen.set_state(gen_state)
    B = U0.shape[0]
    eta = orex.schur._draw_eta(U0, gen)
    eta_P = eta.reshape(B, G2.volume, -1)[:, orex.blocks.boundary_sites()].reshape(B, -1)
    R0 = dense_schur_complement(U0, KAPPA, orex.blocks)
    R1 = dense_schur_complement(U_end, KAPPA, orex.blocks)
    S0 = (eta_P.abs() ** 2).sum(1)
    x = torch.linalg.solve(R1, torch.einsum("bij,bj->bi", R0, eta_P))
    y = torch.linalg.solve(R1.conj().transpose(-1, -2), torch.einsum("bji,bj->bi", R0.conj(), eta_P))
    out = ((x.abs() ** 2).sum(1) - S0, (y.abs() ** 2).sum(1) - S0, S0)
    if not extra:
        return out
    ratio = torch.exp(2 * (torch.linalg.slogdet(R1)[1] - torch.linalg.slogdet(R0)[1]))
    A = torch.linalg.solve(R1, R0)
    return out + (ratio, torch.linalg.eigvalsh(A.conj().transpose(-1, -2) @ A))


def eta_noise_variance(a):
    """Var_eta e^{-W_Schur} per gauge field from the eigenvalues a (B, n) of A^dag A (inf if a <= 1/2)."""
    a = np.asarray(a)
    with np.errstate(divide="ignore", invalid="ignore"):
        second = np.where(np.all(a > 0.5, axis=1), np.exp(-np.log(np.clip(2 * a - 1, 1e-300, None)).sum(1)), np.inf)
    return second - np.exp(-2 * np.log(a).sum(1))


# ---- the exact-determinant sampler ------------------------------------------------------------------
class DenseLogDet(ActionTerm):
    """-log det(D^dag D) from the dense even-odd matrix, no force (module doc)."""

    def action(self, U):
        return -log_det_two_flavour(U, KAPPA, G2, method="assembled")

    def force(self, U):
        return torch.zeros_like(U)


def exact_sampler(c, n_chains, n_therm, n_meas, seed, every=1, tau=0.5, n_steps=5):
    """Exact HMC chains at the couplings c (scalar or (n_chains,)): (plaquette and defect action
    S_D = dS/dc, both (n_meas, n_chains), snapshots (list of every-th measured link fields),
    acceptance)."""
    c = torch.as_tensor(c, dtype=torch.float64).reshape(-1)
    c = c.expand(n_chains).clone() if c.numel() == 1 else c
    gauge = WilsonGaugeAction(BETA, G2, bc_plaquette_weights(DMASK, c, G2.D))
    hmc = HMC(G2, Hamiltonian([([gauge, DenseLogDet()], 1)]), tau, n_steps, integrator="omelyan")
    qcd = QCDAction(G2, "bc", beta=BETA, kappa=KAPPA, bc=1.0, defect_mask=DMASK)
    gen = torch.Generator().manual_seed(seed)
    U = torch.eye(G2.N, dtype=torch.cdouble).expand(G2.link_shape(n_chains)).clone()
    plaq, sd, snaps, acc = [], [], [], []
    for i in range(n_therm + n_meas):
        U, a, _, st = hmc.trajectory(U, gen)
        if i >= n_therm:
            plaq.append(st["plaquette"].numpy())
            sd.append(defect_action(qcd, U, c).numpy())
            acc.append(a.to(torch.float64).mean().item())
            if (i - n_therm) % every == every - 1:
                snaps.append(U.clone())
    return np.stack(plaq), np.stack(sd), snaps, float(np.mean(acc))


_CACHE = {}


def jarzynski_samples():
    """64 exact chains at c = 0.5: 40 trajectories of thermalisation, then 10 snapshots 3 apart."""
    if "U0" not in _CACHE:
        _, _, snaps, acc = exact_sampler(0.5, 64, 40, 30, seed=101, every=3)
        _CACHE["U0"] = torch.cat(snaps)
        _CACHE["chains"] = np.tile(np.arange(64), len(snaps))
        _CACHE["acc"] = acc
    return _CACHE["U0"], _CACHE["chains"]


# ---- 1. protocol points -----------------------------------------------------------------------------
class ProtocolPointsTest(unittest.TestCase):

    def test_palindrome_and_endpoints(self):
        lo, hi = torch.tensor([0.0, 0.155, 0.62]), torch.tensor([0.155, 0.29, 0.7117])
        for K in (1, 2, 3, 7):
            up = protocol_points(lo, hi, K)
            down = protocol_points(hi, lo, K)
            self.assertEqual(len(up), K + 1)
            self.assertTrue(torch.equal(up[0], lo.double()) and torch.equal(up[-1], hi.double()))
            for n in range(K + 1):
                self.assertTrue(torch.equal(up[n], down[K - n]), f"K={K} n={n}")
        self.assertEqual(len(protocol_points(lo, hi, 0)), 2)

    def test_cycle(self):
        o = make_orex(K=[1, 4])
        self.assertEqual([o.n_step_of(s) for s in range(8)], [1, 1, 4, 4, 1, 1, 4, 4])
        o = make_orex(K=0)
        self.assertEqual(o.protocol_steps, [1])


# ---- 2. K <= 1 is plain REX ----------------------------------------------------------------------------
class ZeroStepIsREXTest(unittest.TestCase):

    def test_same_decisions_as_rex(self):
        U0 = smooth(3 * 4, 21, scale=0.6)
        for K in (0, 1):
            rex = FermionREX(G2, BETA, KAPPA, DMASK, LADDER, n_chains=4, tau=1.0, n_steps=2, n_gauge_substeps=3,
                             swap_parity="alternating", periodic_translation=True, U=U0.clone(),
                             swap_generator=torch.Generator().manual_seed(5))
            orex = make_orex(K=K, n_chains=4, U=U0.clone(), periodic_translation=True)
            pstate, sstate = orex.protocol_generator.get_state(), orex.schur_generator.get_state()
            ga, gb = torch.Generator().manual_seed(9), torch.Generator().manual_seed(9)
            for _ in range(8):
                sa, sb = rex.step(ga), orex.step(gb)
                self.assertEqual(sa["link_accepted"], sb["link_accepted"])
                for k, dS in sa["swap_dS"].items():
                    self.assertLess((dS - sb["swap_dS"][k]).abs().max().item(), 1e-10)
                self.assertTrue(all((r["n_updates"] == 0 and np.all(r["schur"] == 0)) for r in sb["orex"]))
            self.assertTrue(torch.equal(rex.U, orex.U))
            self.assertTrue(torch.equal(rex.labels, orex.labels))
            self.assertTrue(torch.equal(ga.get_state(), gb.get_state()))
            for name in ("labels_history", "plaquette_history", "defect_action_history"):
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(getattr(rex, name), getattr(orex, name))), name)
            self.assertTrue(torch.equal(orex.protocol_generator.get_state(), pstate))
            self.assertTrue(torch.equal(orex.schur_generator.get_state(), sstate))
            self.assertEqual(orex.schur.stats["solves"], 0)
            self.assertEqual(orex.cost["updates"], 0)
            print(f"\nK={K}: swaps accepted {rex.link_accepted.tolist()} of {rex.link_proposed.tolist()}, "
                  "REX and O-REX identical")


# ---- 3. protocol structure ----------------------------------------------------------------------------
class ProtocolStructureTest(unittest.TestCase):
    LATTICE = "full"
    EXTRA = {}  # more FermionOREX options (the difference-form classes below)

    def setUp(self):
        self.U0 = smooth(4, 61)
        self.cs = torch.tensor([0.0, 0.5, 1.0, 0.5], dtype=torch.float64)
        self.ct = torch.tensor([0.5, 1.0, 0.5, 0.0], dtype=torch.float64)

    def test_option2_all_accepted_is_option1_path(self):
        o1 = make_orex(option=1, block_lattice=self.LATTICE, **self.EXTRA)
        o2 = make_orex(option=2, block_lattice=self.LATTICE, **self.EXTRA)
        o2.force_schur_accept = True
        U1, r1 = o1.protocol(self.U0, self.cs, self.ct, 4)
        U2, r2 = o2.protocol(self.U0, self.cs, self.ct, 4)
        self.assertTrue(torch.equal(U1, U2))
        self.assertTrue(torch.equal(r1["gauge"], r2["gauge"]))
        self.assertTrue(torch.equal(r2["work"], r2["gauge"]))
        self.assertTrue(bool((r2["schur"] == 0).all()))
        self.assertEqual(r1["n_updates"], 3)
        self.assertTrue(torch.equal(r2["schur_accepted"], r2["block_accepted"]))
        self.assertTrue(bool((r1["schur_accepted"] == -1).all()))
        # inactive links never move, active ones do
        act = o1.blocks.active_links
        self.assertEqual(int(act.sum()), 12)
        self.assertTrue(torch.equal(U1[:, ~act], self.U0[:, ~act]))
        self.assertFalse(torch.equal(U1[:, act], self.U0[:, act]))
        # option 2 with the real Schur step: W = W_gauge, kept moves <= accepted block moves
        o3 = make_orex(option=2, block_lattice=self.LATTICE, **self.EXTRA)
        U3, r3 = o3.protocol(self.U0, self.cs, self.ct, 4)
        self.assertTrue(torch.equal(r3["work"], r3["gauge"]))
        self.assertTrue(bool((r3["schur_accepted"] <= r3["block_accepted"]).all()))
        self.assertTrue(torch.equal(U3[:, ~act], self.U0[:, ~act]))
        print(f"\noption 2: block accepted {r3['block_accepted'].tolist()}, kept {r3['schur_accepted'].tolist()}")

    def test_closed_protocol_and_dense_schur_work(self):
        o1 = make_orex(option=1, block_lattice=self.LATTICE, **self.EXTRA)
        _, rc = o1.protocol(self.U0, self.cs, self.cs, 4)
        self.assertTrue(bool((rc["gauge"] == 0).all()))
        self.assertTrue(torch.equal(rc["work"], rc["schur"]))
        state = o1.schur_generator.get_state()
        U1, r1 = o1.protocol(self.U0, self.cs, self.ct, 4)
        W_S, W_dag, S0 = dense_schur_works(o1, self.U0, U1, state)
        scale = S0.max().item()
        self.assertLess((r1["schur"] - W_S).abs().max().item(), 1e-9 * scale)
        self.assertLess((r1["schur_S0"] - S0).abs().max().item(), 1e-10 * scale)
        self.assertGreater((W_dag - W_S).abs().max().item(), 1e-3)  # R is not normal: R^dag is another number
        self.assertTrue(torch.allclose(r1["work"], r1["gauge"] + r1["schur"], rtol=0, atol=1e-12))
        print(f"\nW_Schur {r1['schur'].tolist()} (dense {W_S.tolist()}), R^dag variant {W_dag.tolist()}")

    def test_option2_floor(self):
        o2 = make_orex(option=2, block_lattice=self.LATTICE, **self.EXTRA)
        o2.schur.refresh(self.U0, torch.Generator().manual_seed(3))
        S = o2.schur.action(self.U0)
        self.assertLess((S - o2.schur._refresh_action).abs().max().item(), 1e-9 * S.max().item())


# ---- 4. Jarzynski --------------------------------------------------------------------------------------
class JarzynskiTest(unittest.TestCase):
    C0, C1, K = 0.5, 0.7, 4
    LATTICE = "full"
    EXTRA = {}  # more FermionOREX options (the difference-form classes below)

    def _z(self, x, ref, chains):
        m, e = chain_mean_error(np.exp(-x) - np.exp(-ref), chains)
        return m, e, abs(m) / e

    def test_option1(self):
        U0, chains = jarzynski_samples()
        B = U0.shape[0]
        cs, ct = torch.full((B,), self.C0, dtype=torch.float64), torch.full((B,), self.C1, dtype=torch.float64)
        o = make_orex(option=1, protocol_seed=31, schur_seed=32, block_lattice=self.LATTICE, **self.EXTRA)
        W1 = bc_action_difference(o.qcd, U0, cs, ct).numpy()
        state = o.schur_generator.get_state()
        U_end, rec = o.protocol(U0, cs, ct, self.K)
        W, Wg, WS = rec["work"].numpy(), rec["gauge"].numpy(), rec["schur"].numpy()
        W_S, W_dag, S0, det_ratio, a_eig = (x.numpy() for x in dense_schur_works(o, U0, U_end, state, extra=True))
        self.assertLess(np.abs(W_S - WS).max(), 1e-8 * S0.max())
        ratio, ratio_err = chain_mean_error(np.exp(-W1), chains)
        lines = [f"samples {B} (64 chains x 10, exact sampler acceptance {_CACHE['acc']:.3f}); "
                 f"Z({self.C1})/Z({self.C0}) from K = 1: {ratio:.4f}({ratio_err:.4f}); Var W_gauge(K=1) "
                 f"{W1.var():.4f}, K={self.K}: Var W_gauge {Wg.var():.4f}, Var W_Schur {WS.var():.4f}, "
                 f"<W_Schur> {WS.mean():.4f}; smallest eigenvalue of A^dag A {a_eig[:, 0].min():.3f}"]
        m, e, z = self._z(W, W1, chains)
        lines.append(f"option 1: <e^-W> - <e^-W1> = {m:.4f}({e:.4f}), {z:.2f} sigma")
        # the eta average done exactly: e^{-W_gauge} |det R(U_end)|^2 / |det R(U_0)|^2
        md, ed, zd = self._z(Wg - np.log(det_ratio), W1, chains)
        lines.append(f"option 1, eta average from dense det R: {md:.4f}({ed:.4f}), {zd:.2f} sigma")
        mutations = {"sign of the Schur term": Wg - WS, "R -> R^dag": Wg + W_dag, "eta^dag eta forgotten": W + S0}
        for name, Wm in mutations.items():
            mm, em, zm = self._z(Wm, W1, chains)
            lines.append(f"MUTATION option 1 Jarzynski, {name}: {mm:.4f}({em:.4f}), {zm:.1f} sigma")
        # closed protocol: <e^-W_Schur> = 1
        state = o.schur_generator.get_state()
        U_c, rc = o.protocol(U0, cs, cs, self.K)
        Wc = rc["work"].numpy()
        self.assertEqual(np.abs(rc["gauge"].numpy()).max(), 0.0)
        Wc_S, Wc_dag, Sc0, ratio_c, a_c = (x.numpy() for x in dense_schur_works(o, U0, U_c, state, extra=True))
        mc, ec = chain_mean_error(np.exp(-Wc), chains)
        lines.append(f"closed {self.C0} -> {self.C0}: <e^-W_Schur> = {mc:.4f}({ec:.4f}), {abs(mc - 1) / ec:.2f} sigma; "
                     f"<W_Schur> {Wc.mean():.4f}, Var {Wc.var():.4f}; smallest eigenvalue of A^dag A {a_c[:, 0].min():.3f}")
        mr, er = chain_mean_error(ratio_c, chains)
        md, ed = chain_mean_error(np.exp(-Wc) - ratio_c, chains)
        # the eta noise e^{-W_Schur} - ratio has mean zero and the exact variance below (independent eta per field)
        var_eta = eta_noise_variance(a_c)
        ed_exact = math.sqrt(var_eta.sum()) / B
        lines.append(f"closed, eta average from dense det R: <|det R_end|^2/|det R_0|^2> = {mr:.4f}({er:.4f}), "
                     f"{abs(mr - 1) / er:.2f} sigma; eta noise <e^-W_Schur - ratio> = {md:.4f}({ed:.4f} from the "
                     f"chains, {ed_exact:.4f} exact), {abs(md) / ed_exact:.2f} sigma; Var_eta e^-W_Schur per field: "
                     f"median {np.median(var_eta):.3f}, largest {var_eta.max():.3g}")
        for name, Wm in {"sign of the Schur term": -Wc, "R -> R^dag": Wc_dag, "eta^dag eta forgotten": Wc + Sc0}.items():
            mm, em = chain_mean_error(np.exp(-Wm), chains)
            lines.append(f"MUTATION option 1 closed, {name}: {mm:.4f}({em:.4f}), {abs(mm - 1) / max(em, 1e-300):.1f} sigma")
        print("\n" + "\n".join(lines))
        self.assertLess(z, 4.0, "\n".join(lines))
        self.assertLess(zd, 4.0, "\n".join(lines))
        self.assertLess(abs(mc - 1.0), 4 * ec, "\n".join(lines))
        self.assertLess(abs(mr - 1.0), 4 * er, "\n".join(lines))
        self.assertLess(abs(md), 4 * ed_exact, "\n".join(lines))
        self.assertGreater(WS.var(), 1e-3)  # the Schur part is not empty
        # the mutations the statistical checks must catch (sign of the Schur term, eta^dag eta forgotten)
        self.assertGreater(self._z(Wg - WS, W1, chains)[2], 5.0, "\n".join(lines))
        self.assertGreater(self._z(W + S0, W1, chains)[2], 5.0, "\n".join(lines))

    def test_option2(self):
        U0, chains = jarzynski_samples()
        B = U0.shape[0]
        cs, ct = torch.full((B,), self.C0, dtype=torch.float64), torch.full((B,), self.C1, dtype=torch.float64)
        o = make_orex(option=2, protocol_seed=41, schur_seed=42, block_lattice=self.LATTICE, **self.EXTRA)
        W1 = bc_action_difference(o.qcd, U0, cs, ct).numpy()
        _, rec = o.protocol(U0, cs, ct, self.K)
        W = rec["work"].numpy()
        m, e, z = self._z(W, W1, chains)
        moved = rec["block_accepted"].sum().item()
        lines = [f"option 2: <e^-W> - <e^-W1> = {m:.4f}({e:.4f}), {z:.2f} sigma; block acceptance "
                 f"{moved / (3 * B):.3f}, Schur acceptance of real moves {rec['schur_accepted'].sum().item() / moved:.3f}"]
        # mutation: the Schur step left out (every block proposal kept)
        o.force_schur_accept = True
        _, rf = o.protocol(U0, cs, ct, self.K)
        mm, em, zm = self._z(rf["work"].numpy(), W1, chains)
        lines.append(f"MUTATION option 2 Jarzynski, Schur step left out: {mm:.4f}({em:.4f}), {zm:.1f} sigma")
        print("\n" + "\n".join(lines))
        self.assertLess(z, 4.0, "\n".join(lines))


# ---- 4b. the option-2 Schur step on hot links -----------------------------------------------------------
BETA_HOT, KAPPA_HOT = 1.0, 0.22
VARIANTS = ("code", "dense R", "mutant: Schur step left out", "mutant: R -> R^dag in S_Schur")


def hot(batch, seed, scale=3.0):
    """Nearly Haar-random links: |det R|^2 changes by large factors under a block move."""
    return expi(scale * random_algebra(G2.link_shape(batch), torch.Generator().manual_seed(seed)))


def make_hot_orex(schur_seed, protocol_seed=77, block_lattice="full", **kw):
    """Option 2 at beta 1, kappa 0.22 with the block of `make_blocks` (margin 1, 12 active links); `kw` more
    `FermionOREX` options."""
    return FermionOREX(G2, BETA_HOT, KAPPA_HOT, DMASK, LADDER, make_blocks(), protocol_steps=4, option=2,
                       block_tau=0.5, block_md_steps=4, block_gauge_substeps=2, block_tol=1e-12, schur_tol=1e-12,
                       protocol_generator=torch.Generator().manual_seed(protocol_seed),
                       schur_generator=torch.Generator().manual_seed(schur_seed), n_chains=1, tau=1.0,
                       n_steps=2, n_gauge_substeps=3, swap_parity="alternating",
                       swap_generator=torch.Generator().manual_seed(5), block_lattice=block_lattice, **kw)


def eta_on_P(term, blocks, U, generator):
    """The eta of one refresh of `term` drawn from `generator`, on P in the order of `dense_schur_complement`."""
    B = U.shape[0]
    eta = term._draw_eta(U, generator)
    return eta.reshape(B, G2.volume, -1)[:, blocks.boundary_sites()].reshape(B, -1)


def dense_R(U, blocks):
    """Dense R per configuration, (B, n, n); a batch of copies of one configuration gives (1, n, n)."""
    if U.shape[0] > 1 and torch.equal(U, U[:1].expand_as(U)):
        return dense_schur_complement(U[:1], KAPPA_HOT, blocks)
    return dense_schur_complement(U, KAPPA_HOT, blocks)


def apply_R(R, v, solve=False):
    """R v (or R^-1 v) per configuration, v (B, n); R (B, n, n) or (1, n, n) for all B."""
    if R.shape[0] == 1 and v.shape[0] > 1:
        return (torch.linalg.solve(R[0], v.transpose(0, 1)) if solve else R[0] @ v.transpose(0, 1)).transpose(0, 1)
    return torch.linalg.solve(R, v) if solve else torch.einsum("bij,bj->bi", R, v)


class DenseSchur:
    """S_Schur from the dense R of test code behind the interface the option-2 step uses (refresh,
    _refresh_action, action): eta from `term._draw_eta` (the stream of the code), phi = R(U) eta on P,
    _refresh_action = eta^dag eta, action(U') = |R(U')^-1 phi|^2. dagger=True is the mutant
    |R(U')^-dag phi|^2, phi still R(U) eta."""

    def __init__(self, term, blocks, dagger=False):
        self.term, self.blocks, self.dagger = term, blocks, dagger
        self.stats = {"solves": 0}
        self.phi_P = None
        self._refresh_action = None

    def refresh(self, U, generator=None):
        eta_P = eta_on_P(self.term, self.blocks, U, generator)
        self.phi_P = apply_R(dense_R(U, self.blocks), eta_P)
        self._refresh_action = (eta_P.abs() ** 2).sum(1)

    def action(self, U):
        R = dense_R(U, self.blocks)
        if self.dagger:
            R = R.conj().transpose(-1, -2)
        return (apply_R(R, self.phi_P, solve=True).abs() ** 2).sum(1)


def inject(o, variant):
    """`o` as it is ("code"), with S_Schur from the dense R ("dense R"), or with a mutation."""
    if variant == "dense R":
        o.schur = DenseSchur(o.schur, o.blocks)
    elif variant == "mutant: R -> R^dag in S_Schur":
        o.schur = DenseSchur(o.schur, o.blocks, dagger=True)
    elif variant == "mutant: Schur step left out":
        o.schur_step = lambda U, U_prop: torch.ones(U.shape[0], dtype=torch.bool, device=U.device)
    elif variant != "code":
        raise ValueError(variant)
    return o


class RecordingDDHMC(orex_module.DDHMC):
    """`ddhmc.DDHMC` keeping what each trajectory returns (the block proposal and its acceptance)."""
    proposals = []

    def trajectory(self, U, generator=None):
        out = super().trajectory(U, generator)
        RecordingDDHMC.proposals.append((out[0].clone(), out[1].clone()))
        return out


class RecordingSubHMC(orex_module.SubLatticeBlockHMC):
    """The same spy on the block HMC of `block_lattice="sub"` (into `RecordingDDHMC.proposals`)."""

    def trajectory(self, U, generator=None):
        out = super().trajectory(U, generator)
        RecordingDDHMC.proposals.append((out[0].clone(), out[1].clone()))
        return out


def schur_step_check(o, U, c):
    """One option-2 `update` of o at the couplings c, with spies on the Schur term and the block HMC,
    against the dense expectation from the same random numbers (class doc of SchurStepTest).
    Returns (failures, cases, info)."""
    term = o.schur
    fast = term.term if isinstance(term, DenseSchur) else term
    calls = {"refresh": [], "action": []}
    real_refresh, real_action = term.refresh, term.action

    def refresh(V, generator=None):
        real_refresh(V, generator)
        calls["refresh"].append((V.clone(), term._refresh_action.clone()))

    def action(V):
        S = real_action(V)
        calls["action"].append((V.clone(), S.clone()))
        return S

    term.refresh, term.action = refresh, action
    gen_state = o.schur_generator.get_state()
    state = {"block_accepted": [], "schur_accepted": [], "dH": [], "force": False}
    RecordingDDHMC.proposals = []
    try:
        with mock.patch.object(orex_module, "DDHMC", RecordingDDHMC), \
                mock.patch.object(orex_module, "SubLatticeBlockHMC", RecordingSubHMC):
            U_out = o.update(U, c, state)
    finally:
        del term.refresh, term.action
    failures = []
    if len(RecordingDDHMC.proposals) != 1:
        failures.append(f"{len(RecordingDDHMC.proposals)} block trajectories, expected 1")
    U_prop, block_acc = RecordingDDHMC.proposals[0]
    # the dense expectation: eta and then u from the Schur stream, S from the dense R
    gen = torch.Generator()
    gen.set_state(gen_state)
    eta_P = eta_on_P(fast, o.blocks, U, gen)
    u = torch.rand(U.shape[0], generator=gen, dtype=torch.float64)
    R0, R1 = dense_R(U, o.blocks), dense_R(U_prop, o.blocks)
    S_old = (eta_P.abs() ** 2).sum(1)
    S_new = (apply_R(R1, apply_R(R0, eta_P), solve=True).abs() ** 2).sum(1)
    dS = S_new - S_old
    ok = torch.log(u) < -dS
    scale = S_new.abs().max().item()
    n_calls = (len(calls["refresh"]), len(calls["action"]))
    if n_calls != (1, 1):
        failures.append(f"Schur term calls (refresh, action) {n_calls}, expected (1, 1)")
    else:
        (V0, S0_code), (V1, S1_code) = calls["refresh"][0], calls["action"][0]
        if not torch.equal(V0, U):
            failures.append("refresh not at the current links")
        if not torch.equal(V1, U_prop):
            failures.append("action not at the block proposal")
        if (S0_code - S_old).abs().max().item() > 1e-10 * scale:
            failures.append("S(U, phi) is not eta^dag eta")
        err = (S1_code - S_new).abs().max().item()
        if err > 1e-8 * scale:
            failures.append(f"S(U', phi) differs from the dense |R(U')^-1 R(U) eta|^2 by up to {err:.3g}")
    ok_code = state["schur_accepted"][0].cpu() if state["schur_accepted"] else None
    if ok_code is None or not torch.equal(ok_code, ok):
        n_diff = "all" if ok_code is None else int((ok_code != ok).sum())
        failures.append(f"decisions differ from log u < -dS (dense) in {n_diff} of {ok.numel()}")
    expected = torch.where(ok.view((-1,) + (1,) * (U.dim() - 1)), U_prop, U)
    wrong = [i for i in range(U.shape[0]) if not torch.equal(U_out[i], expected[i])]
    if wrong:
        failures.append(f"links after the step are not U' (accepted) or U bitwise (rejected) for configurations {wrong}")
    cases = {"block accepted, Schur rejected": int((block_acc & ~ok).sum()),
             "both accepted": int((block_acc & ok).sum()), "block rejected": int((~block_acc).sum())}
    info = {"p": torch.exp(-dS).clamp(max=1.0)[block_acc], "margin": (torch.log(u) + dS).abs().min().item(),
            "restored": [i for i in range(U.shape[0]) if bool(block_acc[i]) and not bool(ok[i])]}
    return failures, cases, info


def mc_acceptance(R0, R1, n_eta, generator, dagger=False):
    """Dense Monte Carlo of E_eta min(1, exp(-[|M eta|^2 - |eta|^2])), M = R1^-1 R0 (dagger: R1^-dag R0),
    eta complex Gaussian with E|eta_i|^2 = 1 as `_draw_eta`: (mean, error)."""
    A = R1.conj().transpose(-1, -2) if dagger else R1
    M = torch.linalg.solve(A, R0)
    eta = torch.randn(n_eta, R0.shape[-1], generator=generator, dtype=torch.cdouble)
    dS = ((eta @ M.transpose(0, 1)).abs() ** 2).sum(1) - (eta.abs() ** 2).sum(1)
    a = torch.exp(-dS).clamp(max=1.0)
    return a.mean().item(), a.std().item() / math.sqrt(n_eta)


def balance(pf, pr, rho, n):
    """p_f - rho p_r and its binomial error for n draws in each direction."""
    return pf - rho * pr, math.sqrt(max(pf * (1 - pf) + rho ** 2 * pr * (1 - pr), 0.0) / n)


class SchurStepTest(unittest.TestCase):
    B, SEEDS, N = 16, 40, 8192
    LATTICE = "full"
    EXTRA = {}  # more FermionOREX options (the difference-form classes below)

    def test_deterministic(self):
        U = hot(self.B, 71)
        c = torch.full((self.B,), 0.5, dtype=torch.float64)
        found = None
        for s in range(self.SEEDS):
            o = make_hot_orex(1000 + s, block_lattice=self.LATTICE, **self.EXTRA)
            failures, cases, info = schur_step_check(o, U, c)
            if cases["block accepted, Schur rejected"] and cases["both accepted"]:
                found = 1000 + s
                break
        lines = [f"Schur seed {found}: {cases}; min(1, e^-dS) of the block-accepted proposals "
                 f"{np.round(info['p'].numpy(), 3).tolist()}; restored bitwise: configurations {info['restored']}; "
                 f"smallest |log u + dS| {info['margin']:.3g}; code: failures {failures}"]
        self.assertIsNotNone(found, "\n".join(lines))
        caught = {}
        for variant in VARIANTS[1:]:
            o = inject(make_hot_orex(found, block_lattice=self.LATTICE, **self.EXTRA), variant)
            caught[variant], _, _ = schur_step_check(o, U, c)
            lines.append(("MUTATION " if variant.startswith("mutant") else "") + f"deterministic, {variant}: "
                         + ("caught by: " + "; ".join(caught[variant]) if caught[variant] else "passes"))
        print("\n" + "\n".join(lines))
        self.assertEqual(failures, [], "\n".join(lines))
        self.assertGreater(info["margin"], 1e-7, "\n".join(lines))
        self.assertEqual(caught["dense R"], [], "\n".join(lines))
        for variant in VARIANTS[2:]:
            self.assertTrue(caught[variant], f"{variant} not caught\n" + "\n".join(lines))

    #     __
    #  <(o )___     a mutant left alone in the tests
    #   ( ._> /
    #    `---'
    def test_acceptance_statistics(self):
        blocks = make_blocks()
        act = blocks.active_links.view((1,) + tuple(blocks.active_links.shape) + (1, 1))
        gen = torch.Generator().manual_seed(9)
        best = None
        for b in range(4):
            U = hot(1, 500 + b)
            R0 = dense_R(U, blocks)[0]
            for k, eps in enumerate((0.5, 1.0, 2.0)):
                X = random_algebra(G2.link_shape(1), torch.Generator().manual_seed(600 + 10 * b + k))
                Up = torch.where(act, expi(eps * X) @ U, U)
                R1 = dense_R(Up, blocks)[0]
                rho = math.exp(2 * (torch.linalg.slogdet(R1)[1] - torch.linalg.slogdet(R0)[1]).item())
                pf, pr = mc_acceptance(R0, R1, 16384, gen)[0], mc_acceptance(R1, R0, 16384, gen)[0]
                z1 = abs(1 - rho) / max(balance(pf, pr, rho, self.N)[1], 1e-12)
                if best is None or z1 > best[0]:
                    best = (z1, U, Up, b, eps, rho)
        _, U, Up, b, eps, rho = best
        R0, R1 = dense_R(U, blocks)[0], dense_R(Up, blocks)[0]
        gen = torch.Generator().manual_seed(19)
        M = 1 << 17
        pf, epf = mc_acceptance(R0, R1, M, gen)
        pr, epr = mc_acceptance(R1, R0, M, gen)
        pf2, pr2 = mc_acceptance(R0, R1, M, gen, dagger=True)[0], mc_acceptance(R1, R0, M, gen, dagger=True)[0]
        p_null2 = mc_acceptance(R0, R0, M, gen, dagger=True)[0]
        d_mc, _ = balance(pf, pr, rho, M)
        _, s_pred = balance(pf, pr, rho, self.N)
        z1_pred = abs(1 - rho) / s_pred
        z2_pred = math.sqrt(self.N * (1 - p_null2) / p_null2)
        d2_mc, _ = balance(pf2, pr2, rho, M)
        lines = [f"pair: base {b}, active links moved by exp(i {eps} X); rho = |det R(U')|^2/|det R(U)|^2 = {rho:.4f}; "
                 f"dense Monte Carlo ({M} eta): p_f {pf:.4f}({epf:.4f}), p_r {pr:.4f}({epr:.4f}), p_f - rho p_r "
                 f"{d_mc:+.4f}",
                 f"expected before running, N = {self.N}: (i) code 0({s_pred:.4f}); Schur step left out 1 - rho = "
                 f"{1 - rho:+.4f}, {z1_pred:.1f} sigma; R^dag {d2_mc:+.4f} (dense MC, p_f {pf2:.4f}, p_r {pr2:.4f}). "
                 f"(ii) null move: code 1; R^dag {p_null2:.4f}, {z2_pred:.1f} sigma"]
        Ub, Upb = U.expand(self.N, *U.shape[1:]).clone(), Up.expand(self.N, *Up.shape[1:]).clone()
        res = {}
        for variant in VARIANTS:
            o = inject(make_hot_orex(2000, block_lattice=self.LATTICE, **self.EXTRA), variant)
            mf = o.schur_step(Ub, Upb).double().mean().item()
            mr = o.schur_step(Upb, Ub).double().mean().item()
            m0 = o.schur_step(Ub, Ub.clone()).double().mean().item()
            res[variant] = (mf, mr, m0) + balance(mf, mr, rho, self.N)
        dc, sc = res["code"][3:]
        z = {}
        for variant, (mf, mr, m0, d, s) in res.items():
            z_i = abs(d - dc) / max(math.hypot(s, sc), 1e-300)
            z_ii = (1 - m0) / max(math.sqrt(max(m0 * (1 - m0), 0.0) / self.N), 1.0 / self.N)
            z_pf = abs(mf - pf) / math.hypot(math.sqrt(pf * (1 - pf) / self.N), epf)
            z[variant] = (abs(d) / max(s, 1e-300), z_i, z_ii, z_pf)
            lines.append(("MUTATION " if variant.startswith("mutant") else "") + f"statistical, {variant}: p_f {mf:.4f}, "
                         f"p_r {mr:.4f}, (i) p_f - rho p_r = {d:+.4f}({s:.4f}), {z_i:.1f} sigma from the code; "
                         f"(ii) null move kept {m0:.4f}, {z_ii:.1f} sigma from 1; p_f against the dense MC {z_pf:.1f} sigma")
        print("\n" + "\n".join(lines))
        self.assertGreater(z1_pred, 10.0, "\n".join(lines))
        self.assertGreater(z2_pred, 10.0, "\n".join(lines))
        for variant in ("code", "dense R"):
            zd, _, _, z_pf = z[variant]
            self.assertLess(zd, 4.0, "\n".join(lines))
            self.assertEqual(res[variant][2], 1.0, "\n".join(lines))
            self.assertLess(z_pf, 4.0, "\n".join(lines))
        self.assertGreater(z["mutant: Schur step left out"][1], 5.0, "\n".join(lines))
        self.assertGreater(z["mutant: R -> R^dag in S_Schur"][2], 5.0, "\n".join(lines))


# ---- 5. distribution -----------------------------------------------------------------------------------
class DistributionTest(unittest.TestCase):
    THERM, MEAS, CHAINS = 15, 80, 16
    LATTICE = "full"
    EXTRA = {}  # more FermionOREX options (the difference-form classes below)

    @classmethod
    def setUpClass(cls):
        c = torch.tensor(LADDER, dtype=torch.float64).repeat_interleave(2 * cls.CHAINS)
        plaq, sd, _, acc = exact_sampler(c, c.numel(), 30, 100, seed=202)
        n = 2 * cls.CHAINS
        cls.reference = {"P": [plaq[:, r * n:(r + 1) * n] for r in range(len(LADDER))],
                         "S_D": [sd[:, r * n:(r + 1) * n] for r in range(len(LADDER))]}
        cls.reference_acc = acc

    #  [' .]   one seed per option, the reference has its own
    def _run(self, option, seed):
        o = make_orex(option=option, K=3, n_chains=self.CHAINS, swap_seed=seed, protocol_seed=seed + 1,
                      schur_seed=seed + 2, periodic_translation=True, block_lattice=self.LATTICE, **self.EXTRA)
        gen = torch.Generator().manual_seed(seed + 3)
        for _ in range(self.THERM + self.MEAS):
            o.step(gen)
        labels, plaq, _, _ = o.history_arrays(start=self.THERM)
        values = {"P": plaq, "S_D": o.defect_action_array(start=self.THERM)}
        lines = [f"option {option}: {self.CHAINS} chains x {self.MEAS} steps after {self.THERM}; swap acceptance "
                 f"{['%.3f' % a for a in o.swap_acceptance]}; exact reference {2 * self.CHAINS} chains x 100 "
                 f"trajectories, acceptance {self.reference_acc:.3f}"]
        sig = []
        for r, c in enumerate(LADDER):
            for name, v in values.items():
                m = np.asarray(o.rung_series(v, labels, r)).mean(axis=0)
                p, e = float(m.mean()), float(m.std(ddof=1) / math.sqrt(m.size))
                mr = self.reference[name][r].mean(axis=0)
                pr, er = float(mr.mean()), float(mr.std(ddof=1) / math.sqrt(mr.size))
                sig.append(abs(p - pr) / math.hypot(e, er))
                lines.append(f"  c={c}: <{name}> O-REX {p:.4f}({e:.4f}), exact {pr:.4f}({er:.4f}), {sig[-1]:.2f} sigma")
        print("\n" + "\n".join(lines))
        for s in sig:
            self.assertLess(s, 4.0, "\n".join(lines))
        for a in o.swap_acceptance:
            self.assertGreater(a, 0.05, "\n".join(lines))
            self.assertLess(a, 0.95, "\n".join(lines))

    def test_option1(self):
        self._run(1, 300)

    def test_option2(self):
        self._run(2, 400)


# ---- 3-5 with the block updates on the sub-lattice --------------------------------------------------------
class ProtocolStructureSubTest(ProtocolStructureTest):
    LATTICE = "sub"


class JarzynskiSubTest(JarzynskiTest):
    LATTICE = "sub"


class SchurStepSubTest(SchurStepTest):
    LATTICE = "sub"
    test_acceptance_statistics = None  # Schur step only: nothing of the block updates


class DistributionSubTest(DistributionTest):
    LATTICE = "sub"


# ---- 3-5 with the Schur actions in the difference form (schur_difference; doc 5j "Schur solves") ---------------
# The same numbers as the default path to the Schur tolerance: the dense checks of 3 and 4 (W_Schur against
# |R(U_end)^-1 R(U_0) eta|^2 - |eta|^2), the option-2 step of 4b with its mutants and statistics, and 5.
# On the sub path with the D_Lambda solve there (as the production options), and on the full path.
class ProtocolStructureDifferenceTest(ProtocolStructureTest):
    LATTICE, EXTRA = "sub", {"schur_difference": True, "schur_lambda_sub": True}


class JarzynskiDifferenceTest(JarzynskiTest):
    LATTICE, EXTRA = "sub", {"schur_difference": True, "schur_lambda_sub": True}


class SchurStepDifferenceTest(SchurStepTest):
    EXTRA = {"schur_difference": True}


class DistributionDifferenceTest(DistributionTest):
    EXTRA = {"schur_difference": True}


# ---- 6. the driver ---------------------------------------------------------------------------------------
def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "main" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MainDriverTest(unittest.TestCase):
    # --reference: the solver defaults of before 12 December (the new defaults: test_fermions_driver_defaults)
    ARGS = ["--reference",
            "--D", "2", "--T", "4", "--L", "4", "--N", "3", "--beta", "5.0", "--kappa", "0.18", "--tau", "0.5",
            "--n-steps", "2", "--n-gauge-substeps", "2", "--device", "cpu", "--quiet", "--ladder", "0,0.5,1",
            "--defect-shape", "line", "--defect-size", "2", "--n-chains", "2", "--therm", "2", "--steps", "6",
            "--seed", "11", "--block-size", "2", "--margin", "1", "--block-tau", "0.5", "--block-md-steps", "2",
            "--block-gauge-substeps", "2", "--orex-steps", "1,3", "--save-every", "3"]

    def test_outputs(self):
        main = _load("main_orex_fermions")
        with tempfile.TemporaryDirectory() as tmp:
            for option in (1, 2):
                out = Path(tmp) / f"o{option}"
                main.main(self.ARGS + ["--option", str(option), "--out", str(out)])
                meta = json.loads((out / "run_meta.json").read_text())
                self.assertTrue(meta["finished"])
                self.assertEqual(meta["run"]["block"]["n_active"], 4)
                self.assertEqual(meta["run"]["block"]["defect_links_active"], 2)
                a = np.load(out / "attempts.npz")
                self.assertEqual(set(a.files), set(main.ATTEMPT_KEYS))
                # alternating parity, 3 rungs: one pair per step, 2 chains, 2 protocol replicas each
                self.assertEqual(a["work"].size, 8 * 2 * 2)
                therm = a["therm"] == 1
                self.assertTrue(np.all(a["n_step"][therm] == 1))
                self.assertEqual(sorted(set(a["n_step"][~therm].tolist())), [1, 3])
                k1 = a["n_step"] == 1
                self.assertTrue(np.all(a["schur"][k1] == 0) and np.all(a["n_updates"][k1] == 0))
                self.assertTrue(np.all(a["n_updates"][~k1] == 2))
                if option == 1:
                    self.assertTrue(np.all(np.isfinite(a["schur_S0"][~k1])))
                else:
                    self.assertTrue(np.all(a["work"] == a["gauge"]))
                self.assertEqual(set(meta["summary"]["pairs"]), {"1", "3"})
                self.assertEqual(len(meta["summary"]["plaquette_per_rung"]), 3)
                rows = (out / "steps.csv").read_text().strip().splitlines()
                self.assertEqual(len(rows), 1 + 8)
                h = np.load(out / "replica_history.npz")
                self.assertEqual(h["labels"].shape, (6, 3, 2))
                with self.assertRaises(SystemExit):
                    main.main(self.ARGS + ["--option", str(option), "--out", str(out)])


if __name__ == "__main__":
    unittest.main()
