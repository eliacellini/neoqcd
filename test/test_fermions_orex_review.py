"""O-REX / REX checks added by the review of 2026-12-12 (reports/review_2026-12-12/06_tests.md, 03).

CPU, complex128, the 2D 4 x 4 SU(3) setup of test_fermions_orex (`make_orex`, block 4 x 2 at margin 1,
ladder 0, 0.5, 1), seconds per test.
1. `orex_round` keep/replace, bitwise (06a6): a spy on `protocol` records the end points of one K = 3
   round; accepted pairs must hold exactly those end points (and swap labels), rejected pairs and the
   configurations outside the round their old links, bitwise. Rounds are repeated until both an
   accepted and a rejected pair were seen (asserted).
2. `swap_parity="even_odd"` (production, job/debug_orex_fermions.sh): a REX and an O-REX step run the
   even and then the odd round, with the odd round on the labels (and, for O-REX, the links) left by
   the even one: equal bitwise to an "alternating" step followed by its odd round by hand; the K cycle
   advances every step.
3. Schur tolerances of production (1e-5, 1e-6) against 1e-12, default and difference form: option 1
   end links bitwise, W within 1e-2 (the bench, doc 5j, measured at most 7.6e-4 at 16^4) but not
   bitwise (the tolerance is used), the same swap decisions; option 2 (hot links, real Schur
   rejections) the same Schur decisions, hence bitwise the same links and works.
4. `updates_per_step = 2` (03 unconfirmed#2): option 2 with every Schur step forced to accept is the
   option-1 path bitwise (links, gauge work, block decisions), with 2 (K - 1) updates per replica in
   the counters; with the real Schur step (hot links) at least one proposal is rejected and the kept
   moves never exceed the accepted block moves.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "main", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from neoqcd.fermions.rex import FermionREX  # noqa: E402
import test.test_fermions_orex as O  # noqa: E402


def rex_pair(U0, **kw):
    """(even_odd, alternating) `FermionREX` objects with the same links and seeds."""
    return tuple(FermionREX(O.G2, O.BETA, O.KAPPA, O.DMASK, O.LADDER, n_chains=4, tau=1.0, n_steps=2,
                            n_gauge_substeps=3, swap_parity=p, U=U0.clone(),
                            swap_generator=torch.Generator().manual_seed(5), **kw)
                 for p in ("even_odd", "alternating"))


# ---- 1. orex_round keep/replace -------------------------------------------------------------------------
class OrexRoundSpyTest(unittest.TestCase):

    def test_keep_and_replace_bitwise(self):
        C = 8
        o = O.make_orex(K=3, n_chains=C, U=O.smooth(3 * C, 91, scale=0.6))
        spy = []
        original = o.protocol

        def recorded(U0, c_start, c_target, n_step, *a, **k):
            U_end, rec = original(U0, c_start, c_target, n_step, *a, **k)
            spy.append((U0.clone(), U_end.clone()))
            return U_end, rec

        o.protocol = recorded
        seen = set()
        U = o.U.clone()
        for r in range(8):
            parity = ("even", "odd")[r % 2]
            pos = o._slot_of_rung()
            pairs = list(range(0 if parity == "even" else 1, o.n_rungs - 1, 2))
            chains = torch.arange(C)
            index = torch.cat([torch.stack([pos[k] * C + chains for k in pairs]).reshape(-1),
                               torch.stack([pos[k + 1] * C + chains for k in pairs]).reshape(-1)])
            labels0, n0 = o.labels.clone(), len(spy)
            U_new, acc, prop, _ = o.orex_round(U, parity, 3)
            self.assertEqual(len(spy), n0 + 1)
            U_in, U_end = spy[-1]
            self.assertTrue(torch.equal(U_in, U.index_select(0, index)))  # the protocol starts from the slots
            take = torch.as_tensor(o._records[-1]["accepted"])
            self.assertEqual(int(take.sum()), 2 * int(acc.sum()))
            self.assertEqual(int(prop.sum()), C * len(pairs))
            for j, b in enumerate(index.tolist()):
                expect = U_end[j] if bool(take[j]) else U[b]
                self.assertTrue(torch.equal(U_new[b], expect), (r, j, bool(take[j])))
                seen.add(bool(take[j]))
            outside = torch.ones(U.shape[0], dtype=torch.bool)
            outside[index] = False
            self.assertTrue(torch.equal(U_new[outside], U[outside]))
            # labels: accepted pairs exchanged, rejected ones kept
            n = len(index) // 2
            for j in range(n):
                lo, hi = index[j], index[n + j]
                s_lo, c_lo = divmod(int(lo), C)
                s_hi, c_hi = divmod(int(hi), C)
                swapped = bool(take[j])
                self.assertEqual(int(o.labels[s_lo, c_lo]), int(labels0[s_hi, c_hi] if swapped else labels0[s_lo, c_lo]))
                self.assertEqual(int(o.labels[s_hi, c_hi]), int(labels0[s_lo, c_lo] if swapped else labels0[s_hi, c_hi]))
            U = U_new
            if seen == {True, False} and r >= 1:
                break
        self.assertEqual(seen, {True, False}, "need both an accepted and a rejected pair")
        print(f"\norex_round spy: {r + 1} rounds, accepted and rejected pairs checked bitwise")


# ---- 2. swap_parity even_odd ----------------------------------------------------------------------------
class EvenOddParityTest(unittest.TestCase):

    def test_rex(self):
        E, A = rex_pair(O.smooth(3 * 4, 21, scale=0.6))
        tables = []
        original = E.swap_round

        def recorded(table, parity, generator=None):
            tables.append((parity, table.clone()))
            return original(table, parity, generator)

        E.swap_round = recorded
        for step in range(3):
            tables.clear()
            sE = E.step(torch.Generator().manual_seed(40 + step))
            sA = A.step(torch.Generator().manual_seed(40 + step))
            self.assertEqual([p for p, _ in tables], ["even", "odd"])
            self.assertTrue(torch.equal(tables[0][1], tables[1][1]))  # one table for both rounds
            self.assertEqual(sE["link_proposed"], [4, 4])
            # the alternating step ran one round; its missing round by hand gives the even_odd step
            missing = "odd" if step % 2 == 0 else "even"
            if missing == "odd":
                a, p, _ = A.swap_round(tables[1][1], "odd")
                self.assertEqual((np.add(sA["link_accepted"], a.tolist())).tolist(), sE["link_accepted"])
                self.assertTrue(torch.equal(A.labels, E.labels))
                self.assertTrue(torch.equal(A.swap_generator.get_state(), E.swap_generator.get_state()))
                self.assertTrue(torch.equal(A.U, E.U))
            # resynchronise the two objects for the next step
            A.labels.copy_(E.labels)
            A.swap_generator.set_state(E.swap_generator.get_state())
            A.n_steps_done = E.n_steps_done
            A.target.set_parameter(A.parameters())

    def test_orex(self):
        U0 = O.smooth(3 * 4, 22, scale=0.6)
        E = O.make_orex(K=[1, 3], n_chains=4, U=U0.clone())
        E.swap_parity = "even_odd"  # make_orex fixes "alternating" in its call; read at every step
        A = O.make_orex(K=[1, 3], n_chains=4, U=U0.clone())
        self.assertEqual([E.n_step_of(s) for s in range(4)], [1, 3, 1, 3])  # the cycle advances every step
        self.assertEqual([A.n_step_of(s) for s in range(4)], [1, 1, 3, 3])
        gE, gA = torch.Generator().manual_seed(9), torch.Generator().manual_seed(9)
        sE = E.step(gE, n_step=3)
        sA = A.step(gA, n_step=3)
        self.assertEqual([r["parity"] for r in sE["orex"]], ["even", "odd"])
        self.assertEqual(sE["link_proposed"], [4, 4])
        U2, a, p, _ = A.orex_round(A.U, "odd", 3)  # the odd round the alternating step did not run
        self.assertTrue(torch.equal(U2, E.U))
        self.assertTrue(torch.equal(A.labels, E.labels))
        self.assertEqual((np.add(sA["link_accepted"], a.tolist())).tolist(), sE["link_accepted"])
        for name in ("swap_generator", "protocol_generator", "schur_generator"):
            self.assertTrue(torch.equal(getattr(A, name).get_state(), getattr(E, name).get_state()), name)


# ---- 3. Schur tolerances of production ------------------------------------------------------------------
HOT_B = 16


def hot_run(schur_seed, tol=1e-12, **kw):
    """One option-2 protocol c 0 -> 1, K = 4, on 16 hot configurations (`test_fermions_orex.make_hot_orex`)
    with the Schur solves at `tol`: (U_end, record)."""
    o = O.make_hot_orex(schur_seed, **kw)
    o.schur.solver_tol = o.schur.action_tol = tol
    cs = torch.zeros(HOT_B, dtype=torch.float64)
    return o, o.protocol(O.hot(HOT_B, 12), cs, torch.ones_like(cs), 4)


def rejecting_seed(**kw):
    """The first Schur seed (of 20) whose hot protocol has a block proposal rejected by the Schur step."""
    for seed in range(300, 320):
        _, (U, rec) = hot_run(seed, **kw)
        if int(rec["schur_accepted"].sum()) < int(rec["block_accepted"].sum()):
            return seed, U, rec
    raise AssertionError(f"no Schur rejection in 20 seeds ({kw})")


class SchurToleranceTest(unittest.TestCase):
    """Production tolerances: the default path at 1e-6, the difference form at 1e-6 and 1e-5 (doc 5j
    recommends --schur-difference --schur-tol 1e-5; the default path at 1e-5 changed 2 of 2240 Schur
    decisions on the bench, so it is not asserted here)."""
    CASES = (({}, 1e-6), ({"schur_difference": True}, 1e-6), ({"schur_difference": True}, 1e-5))

    def test_option1(self):
        U0 = O.smooth(4, 61)
        cs = torch.tensor([0.0, 0.5, 1.0, 0.5], dtype=torch.float64)
        ct = torch.tensor([0.5, 1.0, 0.5, 0.0], dtype=torch.float64)
        u = torch.rand(4, generator=torch.Generator().manual_seed(3), dtype=torch.float64)

        def run(tol, extra):
            o = O.make_orex(option=1, **extra)
            o.schur.solver_tol = o.schur.action_tol = tol
            return o.protocol(U0, cs, ct, 3)

        for extra, tol in self.CASES:
            with self.subTest(tol=tol, **extra):
                U_ref, r_ref = run(1e-12, extra)
                U_t, r_t = run(tol, extra)
                self.assertTrue(torch.equal(U_t, U_ref))  # the block updates do not see the Schur tol
                dW = (r_t["work"] - r_ref["work"]).abs().max().item()
                print(f"\noption 1 {extra} schur tol {tol:g}: max |W - W(1e-12)| = {dW:.2e}")
                self.assertLess(dW, 1e-2)
                self.assertGreater(dW, 0.0)  # the tolerance reaches the solves
                self.assertTrue(torch.equal(torch.log(u) < -r_t["work"], torch.log(u) < -r_ref["work"]))

    def test_option2_hot(self):
        for extra, tol in self.CASES:
            with self.subTest(tol=tol, **extra):
                seed, U_ref, r_ref = rejecting_seed(**extra)
                _, (U_t, r_t) = hot_run(seed, tol, **extra)
                self.assertTrue(torch.equal(r_t["schur_accepted"], r_ref["schur_accepted"]))
                self.assertTrue(torch.equal(U_t, U_ref))
                self.assertTrue(torch.equal(r_t["work"], r_ref["work"]))


# ---- 4. updates_per_step = 2 ----------------------------------------------------------------------------
#  [s0]->[s1]->[s1]->[s2]   two block updates per point, each kept or restored
class TwoUpdatesPerStepTest(unittest.TestCase):

    def test_forced_option2_is_option1(self):
        U0 = O.smooth(4, 61)
        cs = torch.tensor([0.0, 0.5, 1.0, 0.5], dtype=torch.float64)
        ct = torch.tensor([0.5, 1.0, 0.5, 0.0], dtype=torch.float64)
        o1 = O.make_orex(option=1, updates_per_step=2)
        o2 = O.make_orex(option=2, updates_per_step=2)
        o2.force_schur_accept = True
        U1, r1 = o1.protocol(U0, cs, ct, 4)
        U2, r2 = o2.protocol(U0, cs, ct, 4)
        self.assertTrue(torch.equal(U1, U2))
        self.assertTrue(torch.equal(r1["gauge"], r2["gauge"]))
        self.assertTrue(torch.equal(r1["block_accepted"], r2["block_accepted"]))
        self.assertTrue(torch.equal(r2["schur_accepted"], r2["block_accepted"]))
        self.assertEqual((r1["n_updates"], r2["n_updates"]), (6, 6))  # 2 (K - 1)
        self.assertEqual(tuple(r2["block_dH"].shape), (4, 6))
        self.assertEqual((o1.cost["updates"], o2.cost["updates"]), (4 * 6, 4 * 6))
        # one update per step is another path: the second update really runs
        U1b, r1b = O.make_orex(option=1).protocol(U0, cs, ct, 4)
        self.assertEqual(r1b["n_updates"], 3)
        self.assertFalse(torch.equal(U1b, U1))

    def test_real_schur_step(self):
        seed, U, rec = rejecting_seed(updates_per_step=2)
        self.assertEqual(rec["n_updates"], 6)
        self.assertTrue(bool((rec["schur_accepted"] <= rec["block_accepted"]).all()))
        self.assertTrue(torch.equal(rec["work"], rec["gauge"]))
        act = O.make_blocks().active_links
        U0 = O.hot(HOT_B, 12)
        self.assertTrue(torch.equal(U[:, ~act], U0[:, ~act]))
        print(f"\nupdates_per_step 2, Schur seed {seed}: block accepted {rec['block_accepted'].tolist()}, "
              f"kept {rec['schur_accepted'].tolist()}")
if __name__ == "__main__":
    unittest.main()
