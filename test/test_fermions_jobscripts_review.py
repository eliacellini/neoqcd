"""Job-script findings of the review of 12 December 2026 (reports/review_2026-12-12), checked on the scripts
themselves (no GPU, no torch: bash and the python of the summaries, seconds).

- `OrexSummaryTest`: B4 (05#1, 03#7) the closing summary of job/debug_orex_fermions.sh (its python heredoc,
  run as it is) prints the run_meta.json of a one-ladder O-REX and NEO-REX run, whose chain errors are null
  (NaN written as null by clean_json), as nan instead of stopping with a TypeError.
- `SqueueParserTest`: 05#11 the squeue time-left parsers of the three job scripts read MM:SS, HH:MM:SS and
  D-HH:MM:SS (1800 s otherwise).
- `GpuCountTest`: B2 (05#3) need_gpus of job/debug_orex_fermions.sh stops (exit 2, nothing run) when the
  job has fewer GPUs than the mode needs, counted from CUDA_VISIBLE_DEVICES.
- `SyntaxTest`: bash -n of the job scripts edited for B1 (exit code of the runs).
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OREX = ROOT / "job" / "debug_orex_fermions.sh"
BASH = shutil.which("bash")


def heredoc(script, opener):
    """The body of the heredoc that starts on the line containing `opener` and ends at the line EOF."""
    lines = Path(script).read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if opener in line)
    end = next(i for i in range(start + 1, len(lines)) if lines[i] == "EOF")
    return "\n".join(lines[start + 1:end]) + "\n"


def pair_entry(flow):
    e = {"attempts": 12, "acceptance": 0.5, "acceptance_error_chains": None, "acceptance_error_binomial": 0.14,
         "acceptance_gamma": {"value": 0.5, "error": None, "tau_int": None},
         "min1_exp_minus_W": 0.6, "min1_exp_minus_W_error_chains": None, "W_pair_mean": 0.4, "W_pair_var": 1.2,
         "W_mean_up": 0.2, "W_mean_down": 0.2, "replica_work_var": 0.6, "replica_gauge_var": 0.5,
         "replica_schur_var": 0.1, "replica_schur_mean": 0.0, "block_hmc_acceptance": 0.9}
    if flow:
        e.update(replica_flow_gauge_var=0.1, replica_lnJ_var=0.01, replica_flow_pf_var=0.2,
                 replica_flow_gauge_mean_up=0.3, replica_lnJ_mean_up=-0.02, replica_flow_pf_mean_up=0.1,
                 replica_flow_gauge_mean_down=-0.3, replica_lnJ_mean_down=0.02, replica_flow_pf_mean_down=-0.1,
                 exp_minus_W_pair=0.8, exp_minus_W_pair_error_chains=None)
    return e


def run_meta(flow):
    cost = {"steps": 6, "attempts": 12, "seconds_per_step": 1.5, "protocol_seconds_per_attempt": 0.2,
            "schur_replica_solves_per_attempt": 4.0, "block_replica_solves_per_attempt": 30.0,
            "schur_cg_iter_per_attempt": 100.0, "block_cg_iter_per_attempt": 900.0, "hmc_seconds_per_step": 1.0}
    if flow:
        cost.update(flow_seconds_per_attempt=0.3, flow_replica_solves_per_attempt=2.0)
    meta = {"parameters": {"option": 1, "ladder_values": [0.8, 0.9, 1.0]},
            "run": {"block": {"size": 6, "margin": 3}},
            "finished": True,
            "summary": {"steps_total": 8, "steps_measured": 6, "hmc_acceptance": 0.9, "seconds_per_step": 1.5,
                        "plaquette_per_rung": [{"value": 0.56, "error": None}, {"value": None, "error": None},
                                               {"value": 0.57, "error": 0.001}],
                        "pairs": {"4": {"0": pair_entry(flow), "1": pair_entry(flow)}},
                        "cost": {"4": cost}}}
    if flow:
        meta["run"]["flow"] = {"flow": {"source": "cnf_checkpoint.pt"}}
    return meta


#    _
#  <(o )___    one ladder, one chain error: nan
#   ( ._> /
#    `---'
class OrexSummaryTest(unittest.TestCase):
    def test_one_ladder_summary_prints_nan(self):
        code = heredoc(OREX, "python - \"$OUT\" \"${NAMES[@]}\" <<'EOF'")
        with tempfile.TemporaryDirectory() as tmp:
            for name, flow in (("one_orex", False), ("one_neorex", True)):
                (Path(tmp) / name).mkdir()
                (Path(tmp) / name / "run_meta.json").write_text(json.dumps(run_meta(flow)))
            res = subprocess.run([sys.executable, "-c", code, tmp, "one_orex", "one_neorex", "missing"],
                                 capture_output=True, text=True, timeout=60)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("--- missing: no run_meta.json", res.stdout)
        self.assertIn("(chains)", res.stdout)
        self.assertRegex(res.stdout, r"acc 0\.500 \+- nan \(chains\)")
        self.assertRegex(res.stdout, r"<e\^-W_pair> 0\.800 \+- nan")
        self.assertIn("flow cnf_checkpoint.pt", res.stdout)


@unittest.skipUnless(BASH, "bash not found")
class SqueueParserTest(unittest.TestCase):
    CASES = {"12:34": 754, "01:02:03": 3723, "1-02:03:04": 93784, "2-00:00:00": 172800, "UNLIMITED": 1800,
             "": 1800}

    def test_parsers(self):
        for script in ("debug_orex_fermions.sh", "debug_rex_fermions_ladder.sh", "debug_pg_fermions.sh"):
            text = (ROOT / "job" / script).read_text()
            match = re.search(r'^\s*if \[\[ "\$left" =~ .*?else left=1800; fi$', text, re.M | re.S)
            self.assertIsNotNone(match, script)
            for left, seconds in self.CASES.items():
                with self.subTest(script=script, left=left):
                    res = subprocess.run([BASH, "-c", f'left="{left}"\n{match.group(0)}\necho "$left"'],
                                         capture_output=True, text=True, timeout=30)
                    self.assertEqual(res.returncode, 0, res.stderr)
                    self.assertEqual(int(res.stdout.strip()), seconds)


@unittest.skipUnless(BASH, "bash not found")
class GpuCountTest(unittest.TestCase):
    def check(self, visible, need):
        text = OREX.read_text()
        functions = text[text.index("gpu_count() {"):text.index("\nJOB_RC=0")]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=visible, MODE="plaq16")
        return subprocess.run([BASH, "-c", f"{functions}\nneed_gpus {need}\necho started"], env=env,
                              capture_output=True, text=True, timeout=30)

    def test_too_few_gpus_stop_before_any_run(self):
        res = self.check("0,1", 4)
        self.assertEqual(res.returncode, 2)
        self.assertNotIn("started", res.stdout)
        self.assertIn("needs 4 GPUs, this job has 2", res.stderr)

    def test_enough_gpus_go_on(self):
        for visible, need in (("0,1", 2), ("0,1,2,3", 4), ("0", 1)):
            with self.subTest(visible=visible, need=need):
                res = self.check(visible, need)
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertIn("started", res.stdout)


@unittest.skipUnless(BASH, "bash not found")
class SyntaxTest(unittest.TestCase):
    SCRIPTS = ("debug_orex_fermions.sh", "debug_rex_fermions_ladder.sh", "debug_pg_fermions.sh",
               "debug_gpu_tests_fermions.sh", "debug_plaquette_8x8_fermions.sh", "debug_openqcd_clover_fermions.sh")

    def test_bash_n(self):
        for script in self.SCRIPTS:
            with self.subTest(script=script):
                res = subprocess.run([BASH, "-n", str(ROOT / "job" / script)], capture_output=True, text=True,
                                     timeout=30)
                self.assertEqual(res.returncode, 0, res.stderr)

    def test_exit_with_the_collected_code(self):
        for script in self.SCRIPTS:
            with self.subTest(script=script):
                self.assertRegex((ROOT / "job" / script).read_text(), r'exit "\$JOB_RC"\n$')


if __name__ == "__main__":
    unittest.main()
