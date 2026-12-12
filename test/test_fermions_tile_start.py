"""main/tile_start_fermions.py (tiled start configurations and the tiling-memory check) and
main/main_hmc.py --max-minutes. CPU, complex128, a few seconds:
- tiling: U'(n) = U(n mod L) for every link, the plaquette density repeated, the selection by cooled
  charge (`pick`), the checkpoint and its provenance, the cooled charge of the tiled field equal to
  tile^4 times the source's (4^4 -> 8^4 SU(3), one cooling sweep), the translation correlation 1 at
  the tile period, the Polyakov loop of a tiled field (the square of the source's loop), refusals;
- main_hmc.py started from a tiled 2D checkpoint (the links bitwise), stopped by --max-minutes after
  one trajectory with the final checkpoint and run_meta.json written, then resumed to the end.
"""

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_tile_test", ROOT / "main" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TILE = _load("tile_start_fermions")
HMC = _load("main_hmc")

from neoqcd.fermions.algebra import expi, random_algebra  # noqa: E402
from neoqcd.fermions.io import load_state, save_state  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402

G4 = Geometry(4, 4, 4, 3)
G2 = Geometry(2, 4, 4, 3)


def smooth(geometry, batch, seed, scale=0.5):
    return expi(scale * random_algebra(geometry.link_shape(batch), torch.Generator().manual_seed(seed)))


def quiet(fn, *a):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a)


class TileTest(unittest.TestCase):

    def test_links_and_plaquette_density(self):
        U = smooth(G4, 2, 1)
        T = TILE.tile_links(U, 2)
        self.assertEqual(tuple(T.shape), Geometry(4, 8, 8, 3).link_shape(2))
        for shift in ((0, 0, 0, 0), (4, 0, 0, 0), (0, 4, 4, 0), (4, 4, 4, 4)):
            part = T[:, :, shift[0]:shift[0] + 4, shift[1]:shift[1] + 4, shift[2]:shift[2] + 4, shift[3]:shift[3] + 4]
            self.assertTrue(torch.equal(part, U))
        p_small = TILE.plaquette_density(U, 4, 3)
        p_big = TILE.plaquette_density(T, 4, 3)
        self.assertLess((p_big - p_small.repeat(1, 2, 2, 2, 2)).abs().max().item(), 1e-14)
        C = TILE.translation_correlation(p_big, 4)
        self.assertLess(np.abs(C - 1.0).max(), 1e-12)
        self.assertLess(TILE.translation_correlation(p_big, 1).max(), 0.99)

    def test_polyakov_loop(self):
        """1 on the unit field; on a tiled field the loop along mu is (1/N) tr L(x)^2 of the source's
        loop L(x) (an explicit ordered product), averaged over the source's slice."""
        cold = torch.eye(3, dtype=torch.complex128).expand(*G4.link_shape(1)).clone()
        np.testing.assert_allclose(TILE.polyakov_loops(cold, 4, 3), np.ones((1, 4)), atol=1e-14)
        U = smooth(G4, 2, 5, scale=0.7)
        P = TILE.polyakov_loops(TILE.tile_links(U, 2), 4, 3)
        for mu in range(4):
            loop = U[:, mu].select(1 + mu, 0)
            for t in range(1, 4):
                loop = loop @ U[:, mu].select(1 + mu, t)
            expect = torch.diagonal(loop @ loop, dim1=-2, dim2=-1).sum(-1).reshape(2, -1).mean(1) / 3
            np.testing.assert_allclose(P[:, mu], expect.numpy(), atol=1e-13)
        self.assertGreater(np.abs(P - 1).max(), 1e-3)

    def test_pick(self):
        self.assertEqual(TILE.pick(None, 3, "first"), [0, 1, 2])
        self.assertEqual(TILE.pick([0.1, 1.2, -0.3, 2.0, -0.9], 3, "zero-charge"), [0, 2, 1])
        self.assertEqual(TILE.pick([1.0, -1.1, 0.4], 3, "zero-charge"), [2, 0, 1])

    def test_tile_checkpoints_by_charge(self):
        """Two sources pooled (3 configurations), two picked by |Q| with one cooling sweep; the tiled
        8^4 checkpoint holds the picks repeated, its provenance, and cooled charges 16 times the
        sources' (cooling and the clover charge are local and translation covariant)."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            Ua, Ub = smooth(G4, 2, 2, scale=0.9), smooth(G4, 1, 3, scale=0.9)
            for name, U in (("a", Ua), ("b", Ub)):
                save_state(tmp / name / "checkpoint", U, geometry=G4, beta=5.6, fermions="wilson", trajectory=7,
                           kappa=0.153)
            out = tmp / "tiled" / "checkpoint"
            res = quiet(TILE.main, ["tile", "--source", str(tmp / "a"), str(tmp / "b" / "checkpoint.pt"),
                                    "--batch", "2", "--select", "zero-charge", "--cooling-steps", "1",
                                    "--out", str(out), "--device", "cpu"])
            U, meta, _ = load_state(out)
            self.assertEqual(meta["lattice"], [8, 8, 8, 8])
            self.assertEqual((meta["beta"], meta["kappa"], meta["fermions"], meta["trajectory"]),
                             (5.6, 0.153, "wilson", 0))
            tiled = meta["extra"]["tiled"]
            self.assertEqual(tiled, res["tiled"])
            self.assertEqual([s["trajectory"] for s in tiled["sources"]], [7, 7])
            pool = [Ua[0], Ua[1], Ub[0]]
            Q = np.array(tiled["pool_charges"])
            order = [int(i) for i in np.argsort(np.abs(np.rint(Q)), kind="stable")[:2]]
            index = {(0, 0): 0, (0, 1): 1, (1, 0): 2}
            self.assertEqual([index[tuple(p)] for p in tiled["picks"]], order)
            for b, i in enumerate(order):
                self.assertTrue(torch.equal(U[b], TILE.tile_links(pool[i][None], 2)[0]))
            info = quiet(TILE.main, ["inspect", "--config", str(out.parent), "--cooling-steps", "1",
                                     "--json", str(tmp / "inspect.json"), "--device", "cpu"])
            self.assertEqual(info["period"], 4)
            self.assertLess(np.abs(np.array(info["translation_correlation"]) - 1.0).max(), 1e-12)
            np.testing.assert_allclose(info["charge"], 16.0 * np.array(tiled["charges"]), rtol=1e-9, atol=1e-9)
            self.assertEqual(json.loads((tmp / "inspect.json").read_text())["charge"], info["charge"])
            self.assertEqual(np.array(info["polyakov_re"]).shape, (2, 4))
            # refusals: other couplings, too large a batch
            save_state(tmp / "c" / "checkpoint", Ub, geometry=G4, beta=5.7, fermions="wilson", trajectory=1,
                       kappa=0.153)
            with self.assertRaises(SystemExit):
                quiet(TILE.main, ["tile", "--source", str(tmp / "a"), str(tmp / "c"), "--batch", "1",
                                  "--out", str(tmp / "x"), "--device", "cpu"])
            with self.assertRaises(SystemExit):
                quiet(TILE.main, ["tile", "--source", str(tmp / "a"), "--batch", "3", "--out", str(tmp / "x"),
                                  "--device", "cpu"])


class MaxMinutesTest(unittest.TestCase):
    # --reference: the solver defaults of before 12 December (the new defaults: test_fermions_driver_defaults)
    LATTICE = ["--reference", "--D", "2", "--T", "8", "--L", "8", "--N", "3", "--beta", "5.0", "--fermions", "wilson",
               "--kappa", "0.2", "--tau", "0.5", "--n-steps", "2", "--n-gauge-substeps", "2", "--device", "cpu",
               "--quiet", "--batch", "2", "--seed", "11"]

    def test_tiled_start_time_limit_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            save_state(tmp / "src" / "checkpoint", smooth(G2, 2, 4), geometry=G2, beta=5.0, fermions="wilson",
                       trajectory=3, kappa=0.2)
            quiet(TILE.main, ["tile", "--source", str(tmp / "src"), "--batch", "2", "--out",
                              str(tmp / "tiled" / "checkpoint"), "--device", "cpu"])
            U_tiled, _, _ = load_state(tmp / "tiled" / "checkpoint")
            start = ["--start-config", str(tmp / "tiled")]
            zero = tmp / "zero"
            HMC.main(self.LATTICE + start + ["--n-traj", "0", "--out", str(zero)])
            U0, _, _ = load_state(zero / "checkpoint")
            self.assertTrue(torch.equal(U0, U_tiled))
            out = tmp / "run"
            HMC.main(self.LATTICE + start + ["--n-traj", "4", "--max-minutes", "1e-6", "--out", str(out)])
            run = json.loads((out / "run_meta.json").read_text())
            self.assertEqual(run["trajectories_done"], 1)
            self.assertFalse(run["finished"])
            self.assertEqual(run["run"]["time_limit"]["stopped_at_trajectory"], 1)
            self.assertEqual(run["run"]["start"]["checkpoint"], str((tmp / "tiled" / "checkpoint").resolve()))
            _, meta, _ = load_state(out / "checkpoint")
            self.assertEqual(meta["trajectory"], 1)
            self.assertTrue((out / "observables.npz").exists())
            #  ><(((('>   back upstream: the resumed run picks up where the clock stopped it
            HMC.main(self.LATTICE + start + ["--n-traj", "2", "--resume", "--out", str(out)])
            run = json.loads((out / "run_meta.json").read_text())
            self.assertEqual(run["trajectories_done"], 2)
            self.assertTrue(run["finished"])
            self.assertNotIn("time_limit", run["run"])
            with self.assertRaises(SystemExit):
                HMC.parse_args(self.LATTICE + ["--max-minutes", "0"])


if __name__ == "__main__":
    unittest.main()
