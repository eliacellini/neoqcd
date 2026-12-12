"""Test package. Every unit of job/debug_tests_fermions.sh imports its module as test.<name>, so this
file runs first in each of them.

NEOQCD_REQUIRE_CUDA=1 (opt-in, review 2026-12-12 06c): a skip whose reason says that CUDA, the GPU
or the compiled CUDA kernels are not available is reported as a FAILURE instead. A setUpClass
SkipTest hides a whole Cuda* class as one skip, so without this a job whose GPU or nvcc build went
missing still ends green. The structural skips (two GPUs needed, CUDA present, no clang++ CUDA front
end, host builds, misaligned buffers) stay skips. Enable it per job, e.g.
    sbatch --export=ALL,NEOQCD_REQUIRE_CUDA=1 ... job/debug_tests_fermions.sh
or NEOQCD_REQUIRE_CUDA=1 python -m unittest test.test_fermions_fused.
"""

import os
import re
import sys
import unittest

# the reasons of the "CUDA not available" skips of the test_fermions_* files (matched at the start)
_NO_CUDA = re.compile(r"(needs CUDA|CUDA not available|no CUDA device|needs a CUDA device|the 4D driver run needs a GPU"
                      r"|cuda (MD )?kernels? (unavailable|not testable here))")


def _require_cuda(classes=(unittest.TestResult, unittest.TextTestResult)):
    """Patch addSkip of `classes` (default: unittest's result classes) as described above."""
    def wrap(cls):
        original = cls.addSkip

        def addSkip(self, test, reason):
            if _NO_CUDA.match(str(reason)):
                try:
                    raise AssertionError(f"NEOQCD_REQUIRE_CUDA=1: this skip is a failure: {reason}")
                except AssertionError:
                    self.addFailure(test, sys.exc_info())
                return
            original(self, test, reason)

        cls.addSkip = addSkip

    for cls in classes:
        wrap(cls)


if os.environ.get("NEOQCD_REQUIRE_CUDA") == "1":
    _require_cuda()
