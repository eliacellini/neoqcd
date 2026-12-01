"""job/bprod_scheduler.py in --dry-run: the runs of the phase-C plan in turns over the nodes of one job.

No run uses a node another run holds, every run fits before the deadline, a run that starts after time 0
inherits the export of a run that ended on its nodes, and the main_pt_obc flags of each method are the right ones.
"""

import contextlib
import importlib.util
import io
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("bprod_scheduler", ROOT / "job" / "bprod_scheduler.py")
SCHED = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCHED)


def _dry_run(*extra):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = SCHED.main(["--dry-run", *extra])
    return code, out.getvalue()


class DryRunTest(unittest.TestCase):
    def test_whole_plan_fits_in_its_nodes_and_turns_inherit(self):
        code, log = _dry_run()
        self.assertEqual(code, 0)
        self.assertIn("0 not started", log)
        starts = re.findall(r"start (\S+) on (\S+) \((cold|init from (\S+)), equil (\d+)", log)
        self.assertEqual(len(starts), 112)
        cold = [s for s in starts if s[2] == "cold"]
        self.assertTrue(all(s[4] in ("6000", "10000") for s in cold))
        self.assertTrue(all(s[4] == "1000" for s in starts if s[2] != "cold"))
        # an inherited export comes from a run that has already ended
        ended = []
        for line in log.splitlines():
            m = re.search(r"start (\S+) on \S+ \(init from (\S+),", line)
            if m:
                self.assertIn(m.group(2), ended, line)
            m = re.search(r"end (\S+): exit 0", line)
            if m:
                ended.append(m.group(1))

    def test_nodes_are_never_shared(self):
        _, log = _dry_run()
        busy = {}
        for line in log.splitlines():
            m = re.search(r"start (\S+) on (\S+) ", line) or re.search(r"extend \S+ as (\S+) on (\S+) ", line)
            if m:
                for node in m.group(2).split(","):
                    self.assertNotIn(node, busy, line)
                    busy[node] = m.group(1)
            m = re.search(r"end (\S+):", line)
            if m:
                for node in [n for n, r in busy.items() if r == m.group(1)]:
                    del busy[node]

    def test_free_nodes_continue_completed_runs_after_the_list(self):
        _, log = _dry_run()
        lines = log.splitlines()
        last_start = max(i for i, line in enumerate(lines) if re.search(r"\bstart \S+ on ", line))
        ended = set()
        extensions = 0
        for i, line in enumerate(lines):
            m = re.search(r"end (\S+): exit 0", line)
            if m:
                ended.add(m.group(1))
            m = re.search(r"extend (\S+) as (\S+)_ext(\d+) on", line)
            if m:
                extensions += 1
                self.assertGreater(i, last_start, line)  # only once every run of the list has started
                self.assertIn(m.group(1), ended, line)   # only runs that have completed
                self.assertEqual(m.group(1), m.group(2))
        self.assertGreater(extensions, 30)
        self.assertRegex(log, r"extend rex_n12 as rex_n12_ext1")  # REX first
        self.assertRegex(log, r"all done: 112 runs and \d+ extensions ended \(0 with errors")

    def test_too_few_nodes_leave_runs_for_the_next_job(self):
        code, log = _dry_run("--dry-run-nodes", "40")
        self.assertEqual(code, 0)
        self.assertNotIn(" 0 not started", log)

    def test_method_flags(self):
        rex, _ = SCHED.algorithm_flags({"method": "rex", "K": None})
        self.assertEqual(rex[:4], ["--algorithm", "orex", "--orex-protocol-steps", "1"])
        res, flow = SCHED.algorithm_flags({"method": "res", "K": 8})
        self.assertEqual(flow, "res")
        self.assertIn("--neorex-heatbath-steps-per-step", res)
        self.assertEqual(res[res.index("--residual-eta-mode") + 1], "hyper")
        trex, flow = SCHED.algorithm_flags({"method": "trex-res", "K": 1})
        self.assertEqual((trex[1], flow), ("trex", "res"))
        self.assertNotIn("--neorex-heatbath-steps-per-step", trex)
        cls, flow = SCHED.algorithm_flags({"method": "class", "K": 15})
        self.assertEqual(cls[cls.index("--hyper-smearing-mode") + 1], "class")


if __name__ == "__main__":
    unittest.main()
