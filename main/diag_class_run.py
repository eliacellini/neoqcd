"""main/main_pt_obc.py with the graph replays of the class-flow layer counted, for the debug validation of the
class-inverse fix (job/debug_classfix.py). Same arguments as main_pt_obc.py. Lines starting with DIAG on stdout,
per rank: the calls of DefectSNFProtocolLayer._graphed by kind and those whose deferred check failed (returned
None: the call is repeated eagerly), every DIAG_EVERY calls and at the end, and the delta of every failed inverse
(up to DIAG_FAILED_MAX of them).

CLASSFIX_FIXED_ONLY=1 restores the inverse before the fix in this process: the fused kernel runs the fixed count
alone (no continuation of the links above the tolerance), for a side-by-side comparison.
"""
import atexit
import importlib.util
import os
import sys
from pathlib import Path

import neoqcd.fused_smearing as fs

ROOT = Path(__file__).resolve().parents[1]
RANK = os.environ.get("RANK", "0")
EVERY = int(os.environ.get("DIAG_EVERY", "2000"))
FAILED_MAX = int(os.environ.get("DIAG_FAILED_MAX", "20"))
FIXED_ONLY = os.environ.get("CLASSFIX_FIXED_ONLY", "0") == "1"
S = {"forward": [0, 0], "inverse": [0, 0], "failed_delta": []}


def say(text):
    print(f"DIAG r{RANK} {text}", flush=True)


def _summary(final=False):
    f, i = S["forward"], S["inverse"]
    say(f"{'final' if final else 'running'} summary: forward calls {f[0]} eager {f[1]}, inverse calls {i[0]} eager "
        f"{i[1]} ({i[1] / max(i[0], 1):.4f}); fixed_only {FIXED_ONLY}")


def _instrument(M):
    cls = M.DefectSNFProtocolLayer
    graphed = cls._graphed

    def counted(self, kind, x, bc, delta_bc):
        out = graphed(self, kind, x, bc, delta_bc)
        S[kind][0] += 1
        if out is None:
            S[kind][1] += 1
            if len(S["failed_delta"]) < FAILED_MAX:
                S["failed_delta"].append(float(delta_bc.max()))
                say(f"{kind} replay {S[kind][0]} failed its deferred check (delta max {S['failed_delta'][-1]:.4f}):"
                    " eager repeat")
        if sum(S[k][0] for k in ("forward", "inverse")) % EVERY == 0:
            _summary()
        return out

    cls._graphed = counted


def main():
    spec = importlib.util.spec_from_file_location("main_pt_obc", ROOT / "main" / "main_pt_obc.py")
    M = importlib.util.module_from_spec(spec)
    sys.modules["main_pt_obc"] = M
    spec.loader.exec_module(M)
    if FIXED_ONLY:
        fixed = fs.inverse_smearing_step

        def fixed_only(Up, C, fixed_iterations, backend=None, tol=None, max_iter=None):
            return fixed(Up, C, fixed_iterations, backend)
        fs.inverse_smearing_step = fixed_only  # smearing.py calls it through the module
    _instrument(M)
    atexit.register(_summary, True)
    say(f"instrumented: graph replays counted, fixed_only {FIXED_ONLY}")
    M.main(M.parse_args())


if __name__ == "__main__":
    main()
