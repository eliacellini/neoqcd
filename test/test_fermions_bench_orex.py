"""main/bench_orex_fermions.py, the NEO-REX layer parts: the gauge action change of a layer summed over
the box of the moved links (`box_action_change`, the profile's shadow flow_gauge_change_box) equals the
whole-lattice `neorex.layer_action_change` to rounding, on 8^4 SU(3) with a defect and per-configuration
couplings, for moved links inside the lattice and next to an edge of the box rule (an axis that would
wrap is kept whole). CPU, a few seconds.
"""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "main"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from neoqcd.fermions._gauge import SUN_haar  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402
from neoqcd.fermions.neorex import layer_action_change  # noqa: E402

SPEC = importlib.util.spec_from_file_location("bench_orex_fermions_test", ROOT / "main" / "bench_orex_fermions.py")
BENCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCH)

G = Geometry(4, 8, 8, 3)


def defect_mask(t=4, s=3, size=2):
    """Time links at time slice t on a size^3 cube at corner s (the utils.Defect layout)."""
    d = torch.zeros((G.D,) + G.lattice, dtype=torch.float64)
    d[0, t, s:s + size, s:s + size, s:s + size] = 1.0
    return torch.stack((1.0 - d, d))


class BoxActionChangeTest(unittest.TestCase):
    def check(self, moved, t=4, s=3):
        B = 3
        gen = torch.Generator().manual_seed(5)
        U = SUN_haar(G.link_shape(B)[:-1], generator=gen)
        new = SUN_haar(G.link_shape(B)[:-1], generator=gen)
        U_new = torch.where(moved.reshape((1,) + tuple(moved.shape) + (1, 1)), new, U)
        qcd = SimpleNamespace(geometry=G, defect_mask=defect_mask(t, s), beta=5.6)
        c = torch.tensor([0.0, 0.37, 0.9], dtype=torch.float64)
        box = BENCH.moved_box(moved, tuple(G.lattice))
        full = layer_action_change(qcd, U, U_new, c)
        part = BENCH.box_action_change(qcd, U, U_new, c, box)
        self.assertGreater(float(full.abs().min()), 1e-3)
        torch.testing.assert_close(part, full, rtol=1e-12, atol=1e-11)
        return box

    def test_inner_patch(self):
        moved = torch.zeros((G.D,) + G.lattice, dtype=torch.bool)
        moved[:, 3:5, 3:5, 3:5, 3:5] = True
        moved[0, 4, 3:5, 3:5, 3:5] = True  # the defect links among them
        box = self.check(moved)
        self.assertEqual(box, (slice(2, 6),) * 4)

    def test_axis_kept_whole_where_the_box_would_wrap(self):
        moved = torch.zeros((G.D,) + G.lattice, dtype=torch.bool)
        moved[1:, 0, 2:4, 2:4, 2:4] = True  # at t = 0: the box would wrap in time
        moved[2, 7, 3, 3, 3] = True
        box = self.check(moved, t=0, s=2)
        self.assertEqual(box[0], slice(None))
        self.assertEqual(box[1:], (slice(1, 5),) * 3)


if __name__ == "__main__":
    unittest.main()
