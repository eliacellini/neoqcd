"""Tests of main/measure_orex_schur_fermions.py (the noise of the Schur term along a block-only
protocol, orex_neorex_fermions_plan.md step 1): the c-dependent links of the L_d = 2 defect against the
6^4 / 4^4 block cores, the block-only HMC update (inactive links bitwise unchanged), end-to-end runs
on a 2D 8x8 SU(3) toy ensemble (outputs and bookkeeping, not physics; the default options, and
--block-pf lambda --precision mixed --dense-max-dim --chunk), the merge of chunked protocol passes,
and the noise-vector scan statistics against direct numpy. CPU, complex128.
"""

import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "main"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from neoqcd.fermions._gauge import Defect  # noqa: E402
from neoqcd.fermions.algebra import expi, random_algebra  # noqa: E402
from neoqcd.fermions.defect_block import DefectBlockDecomposition, defect_block_origin, defect_link_mask  # noqa: E402
from neoqcd.fermions.fast_ddhmc import FastBlockTwoFlavour  # noqa: E402
from neoqcd.fermions.io import save_state  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "main" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MEAS = _load("measure_orex_schur_fermions")

G2 = Geometry(2, 8, 8, 3)
G8 = Geometry(4, 8, 8, 3)


def smooth(geometry, batch, seed, scale=0.4):
    return expi(scale * random_algebra(geometry.link_shape(batch), torch.Generator().manual_seed(seed)))


class CDependentLinksTest(unittest.TestCase):

    def test_block_cores_and_the_c_dependent_plaquettes(self):
        """8^4, L_d = 2 at t = 0, x = 0: 104 links belong to plaquettes whose weight depends on c (the
        count of test_protocol_patch); the 6^4 block's core holds all of them, the 4^4 block's core 32
        (the 8 defect links and the 24 spatial links between their endpoints)."""
        dmask = Defect(4, 8, 8, 2, time_slice=0, space_slice=0).create_defect_mask().to(torch.float64)
        clinks = MEAS.c_dependent_links(dmask, 4)
        self.assertEqual(int(clinks.sum()), 104)
        self.assertFalse(bool((defect_link_mask(dmask) & ~clinks).any()))
        for b, inside in ((4, 32), (6, 104)):
            bd = DefectBlockDecomposition(G8, b, origin=defect_block_origin(dmask, b))
            self.assertEqual(int((clinks & bd.active_links).sum()), inside)

    def test_copy_shifts(self):
        self.assertEqual(MEAS.copy_shifts(G8, 4), [(0, 0, 0, 0), (0, 0, 4, 4), (0, 4, 0, 4), (0, 4, 4, 0)])
        self.assertEqual(MEAS.copy_shifts(G2, 2), [(0, 0), (4, 4)])
        with self.assertRaises(SystemExit):
            MEAS.copy_shifts(G2, 3)


class BlockOnlyUpdateTest(unittest.TestCase):

    def test_inactive_links_unchanged(self):
        dmask = Defect(2, 8, 8, 2, time_slice=0, space_slice=0).create_defect_mask().to(torch.float64)
        bd = DefectBlockDecomposition(G2, 4, origin=defect_block_origin(dmask, 4), margin=1)
        self.assertEqual(int((defect_link_mask(dmask) & bd.active_links).sum()), 2)
        U = smooth(G2, 2, 45)
        args = MEAS.parse_args(["--tau", "0.5", "--md-steps", "2", "--gauge-substeps", "2", "--device", "cpu"])
        block = FastBlockTwoFlavour(0.2, bd, solver_tol=1e-11, action_tol=1e-11, reuse_guess=False,
                                    force_guess="zero")
        gen = torch.Generator().manual_seed(46)
        U1, acc, dH = MEAS.block_only_update(U, G2, bd, block, 5.0, dmask, 0.5, args, gen)
        changed = (U1 != U).reshape(2, 2, -1, 9).any(-1)
        inactive = ~bd.active_links.reshape(1, 2, -1)
        self.assertFalse(bool((changed & inactive).any()))
        self.assertTrue(bool(torch.isfinite(dH).all()))
        self.assertLess(dH.abs().max().item(), 1.0)
        # per configuration (review 06a9: the old check ran only if every trajectory was accepted):
        # an accepted one moved every active link, a rejected one no link at all
        for b in range(acc.shape[0]):
            if bool(acc[b]):
                self.assertTrue(bool(changed[b][bd.active_links.reshape(2, -1)].all()), b)
            else:
                self.assertFalse(bool(changed[b].any()), b)


class MeasurementScriptTest(unittest.TestCase):

    def test_end_to_end_2d(self):
        with tempfile.TemporaryDirectory() as tmp:
            U = smooth(G2, 2, 47, scale=0.3)
            save_state(Path(tmp) / "ens" / "checkpoint", U, geometry=G2, beta=5.0, fermions="wilson",
                       trajectory=0, kappa=0.18)
            out = Path(tmp) / "out"
            res = MEAS.main(["--config", str(Path(tmp) / "ens" / "checkpoint"), "--n-configs", "2", "--copies", "2",
                             "--block-sizes", "4", "--n-steps", "2,3", "--noise", "3", "--c-end", "0.5",
                             "--tau", "0.5", "--md-steps", "2", "--gauge-substeps", "2", "--margin", "1",
                             "--n-boot", "20", "--device", "cpu", "--out", str(out)])
            stored = json.loads((out / "results.json").read_text())
            self.assertEqual(stored["ensemble"]["n_configs"], 2)
            info = res["blocks"]["4"]
            self.assertEqual(info["defect_links_active"], 2)
            for n in (2, 3):
                entry = info["runs"][str(n)]
                self.assertNotIn("failed", entry, entry.get("failed"))
                self.assertIn("value", entry)
                self.assertEqual(entry["moved_inactive_links"], 0)
                for key in ("var_schur", "var_gauge", "var_total", "option2_acceptance", "var_dlogdet_block"):
                    self.assertTrue(math.isfinite(entry["value"][key]), key)
                    self.assertTrue(math.isfinite(entry["error"][key]), key)
                raw = np.load(out / f"raw_b4_n{n}.npz")
                self.assertEqual(raw["W_schur"].shape, (2, 2, 3))
                self.assertEqual(raw["schur_path"].shape, (2, 2, 3, n - 1))
                self.assertTrue(np.array_equal(raw["W_schur"], raw["schur_path"][..., -1]))
                self.assertGreater(entry["value"]["var_gauge"], 0.0)
                self.assertGreater(entry["schur_stats"]["solves"], 0)
            self.assertLess(info["runs"]["2"]["floor_max_abs"], 1e-6)
            self.assertIn("pf_noise_statistics", info["runs"]["2"])
        with self.assertRaises(SystemExit):
            MEAS.parse_args(["--n-steps", "1"])

    def test_end_to_end_2d_options(self):
        """--block-pf lambda, --precision mixed, --dense-max-dim (dense determinant skipped), --chunk 1
        (two passes of one gauge field) and the noise-vector scan with K = 4."""
        with tempfile.TemporaryDirectory() as tmp:
            U = smooth(G2, 2, 48, scale=0.3)
            save_state(Path(tmp) / "ens" / "checkpoint", U, geometry=G2, beta=5.0, fermions="wilson",
                       trajectory=0, kappa=0.18)
            out = Path(tmp) / "out"
            res = MEAS.main(["--config", str(Path(tmp) / "ens" / "checkpoint"), "--n-configs", "2", "--copies", "1",
                             "--block-sizes", "4", "--n-steps", "3", "--noise", "4", "--c-end", "0.5",
                             "--tau", "0.5", "--md-steps", "2", "--gauge-substeps", "2", "--margin", "1",
                             "--block-pf", "lambda", "--precision", "mixed", "--dense-max-dim", "1", "--chunk", "1",
                             "--n-boot", "20", "--device", "cpu", "--out", str(out)])
            info = res["blocks"]["4"]
            self.assertFalse(info["dense_block_determinant"])
            entry = info["runs"]["3"]
            self.assertNotIn("failed", entry, entry.get("failed"))
            self.assertEqual(entry["moved_inactive_links"], 0)
            self.assertGreater(entry["moved_active_fraction"], 0.0)
            v = entry["value"]
            self.assertNotIn("var_dlogdet_block", v)
            self.assertAlmostEqual(v["scan1_var"], v["var_schur"], places=9)
            for m in (1, 2, 4):
                for key in ("mean", "var", "var_total", "swap_gauss_total", "var_mean_w"):
                    self.assertTrue(math.isfinite(v[f"scan{m}_{key}"]), (m, key))
            raw = np.load(out / "raw_b4_n3.npz")
            self.assertNotIn("L0", raw.files)
            self.assertEqual(raw["W_schur"].shape, (2, 1, 4))
            self.assertEqual(raw["accepted"].shape, (2, 2))
            self.assertTrue(np.all(np.isfinite(raw["W_schur"])))
            self.assertGreater(entry["block_stats"]["solves"], 0)
            self.assertLess(entry["floor_max_abs"], 1e-6)

    def test_merge_protocols(self):
        def part(B, offset):
            return {"U_last": torch.full((B, 2), float(offset)), "W_gauge": torch.arange(B) + offset,
                    "schur_path": torch.ones(B, 3, 2) * offset, "accepted": torch.ones(B, 1),
                    "dH": torch.zeros(B, 1), "floor": torch.zeros(B, 3), "moved_inactive": 0,
                    "moved_active_fraction": 0.5 * offset, "times": {"schur": 1.0, "update": 2.0},
                    "schur_stats": {"solves": 3, "last_iterations": offset},
                    "block_stats": {"solves": 4, "cg_iterations": 10}}
        res = MEAS.merge_protocols([part(1, 1), part(3, 2)])
        self.assertEqual(res["W_gauge"].tolist(), [1, 2, 3, 4])
        self.assertEqual(tuple(res["schur_path"].shape), (4, 3, 2))
        self.assertEqual(tuple(res["floor"].shape), (4, 3))
        self.assertAlmostEqual(res["moved_active_fraction"], (0.5 + 3 * 1.0) / 4)
        self.assertEqual(res["times"], {"schur": 2.0, "update": 4.0})
        self.assertEqual(res["schur_stats"], {"solves": 6, "last_iterations": 2})
        self.assertEqual(res["block_stats"], {"solves": 8, "cg_iterations": 20})
        single = part(2, 1)
        self.assertIs(MEAS.merge_protocols([single]), single)


class NoiseVectorScanTest(unittest.TestCase):

    #  [' .]   two fields per estimate, then four, then eight
    def test_groups_and_values(self):
        self.assertEqual(MEAS.scan_groups(8), [1, 2, 4, 8])
        self.assertEqual(MEAS.scan_groups(12), [1, 2, 4])
        self.assertEqual(MEAS.scan_groups(3), [1])
        rng = np.random.default_rng(5)
        Ws = rng.normal(0.3, 0.8, size=(5, 2, 4))
        Wg = rng.normal(1.0, 0.5, size=(5, 2))
        out = MEAS.noise_vector_scan(Ws, Wg)
        self.assertAlmostEqual(out["scan1_var"], Ws.var(ddof=1), places=12)
        self.assertAlmostEqual(out["scan1_var_total"], (Wg[..., None] + Ws).var(ddof=1), places=12)
        W4 = -np.log(np.exp(-Ws).mean(axis=2))
        self.assertAlmostEqual(out["scan4_mean"], W4.mean(), places=12)
        self.assertAlmostEqual(out["scan4_var"], W4.var(ddof=1), places=12)
        pairs = Ws.reshape(5, 2, 2, 2)
        W2 = -np.log(np.exp(-pairs).mean(axis=3))
        self.assertAlmostEqual(out["scan2_var_total"], (Wg[..., None] + W2).var(ddof=1), places=12)
        self.assertAlmostEqual(out["scan2_var_mean_w"], pairs.mean(axis=3).var(ddof=1), places=12)
        self.assertAlmostEqual(out["scan2_swap_gauss_total"], math.erfc(math.sqrt(out["scan2_var_total"]) / 2))


if __name__ == "__main__":
    unittest.main()
