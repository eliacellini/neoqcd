"""The opt-in NEOQCD_REQUIRE_CUDA=1 of test/__init__.py (review 2026-12-12, 06c): the "CUDA not
available" skips become failures, the structural ones stay skips. Patched on a local TestResult
subclass only, whatever the environment of this process."""

import unittest

import test as T


class RequireCudaTest(unittest.TestCase):

    NO_CUDA = ("needs CUDA", "CUDA not available", "no CUDA device", "needs a CUDA device (run on the cluster)",
               "the 4D driver run needs a GPU", "cuda kernels unavailable: nvcc missing",
               "cuda MD kernels unavailable: x", "cuda kernel not testable here: y")
    STRUCTURAL = ("needs two CUDA devices", "CUDA present", "clang++ has no CUDA front end: z",
                  "host build unavailable: w", "compiled kernels only", "cpu MD kernels unavailable: v",
                  "set NEOQCD_SLOW=1: ...")

    def test_patterns(self):
        for reason in self.NO_CUDA:
            self.assertTrue(T._NO_CUDA.match(reason), reason)
        for reason in self.STRUCTURAL:
            self.assertFalse(T._NO_CUDA.match(reason), reason)

    def test_skip_becomes_failure(self):
        class Result(unittest.TestResult):
            pass

        T._require_cuda((Result,))
        result = Result()
        result.addSkip(self, "no CUDA device")
        result.addSkip(self, "needs two CUDA devices")
        self.assertEqual(len(result.failures), 1)
        self.assertIn("NEOQCD_REQUIRE_CUDA=1", result.failures[0][1])
        self.assertEqual([r for _, r in result.skipped], ["needs two CUDA devices"])
        self.assertFalse(result.wasSuccessful())


if __name__ == "__main__":
    unittest.main()
