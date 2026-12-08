"""Diagnostic counters of the NEO-REX/TREX flow calls, for the operation count of the cost function.

Off unless NEOQCD_FLOW_STATS is set (and not "0"): then every eager flow call records how many links it changed
per configuration (forward calls, active chains only) and how many fixed-point iterations its inverse took per link
(residual layer: active chains only; class layer: all chains, the fixed part included). Each process prints its
totals at exit. The hooks read device tensors, so they sync and do not work inside CUDA-graph captures: run without
--cuda-graphs.
"""
import atexit
import os
from collections import Counter

import torch

ENABLED = os.environ.get("NEOQCD_FLOW_STATS", "") not in ("", "0")
_ITERS = {}     # kind -> [sum of iterations, number of links, max, Counter of iterations]
_CHANGED = {}   # kind -> Counter of links changed per configuration
_NOTES = []
_REGISTERED = False


def _register():
    global _REGISTERED
    if not _REGISTERED:
        atexit.register(report)
        _REGISTERED = True


def note(text: str) -> None:
    """A line printed with the report (e.g. a geometry count)."""
    if ENABLED:
        _register()
        _NOTES.append(text)


def add_iterations(kind: str, its: torch.Tensor, delta=None) -> None:
    """Iterations per link of one inverse call, its (batch, links); with delta (batch,), only chains with delta != 0."""
    if not ENABLED or its is None or its.numel() == 0:
        return
    _register()
    its = its.detach().reshape(its.shape[0], -1)
    if delta is not None:
        active = delta.detach().reshape(-1)[: its.shape[0]] != 0
        its = its[active]
    if its.numel() == 0:
        return
    values = its.to(torch.int64).flatten().cpu()
    entry = _ITERS.setdefault(kind, [0, 0, 0, Counter()])
    entry[0] += int(values.sum())
    entry[1] += int(values.numel())
    entry[2] = max(entry[2], int(values.max()))
    entry[3].update(values.tolist())


def add_changed(kind: str, before: torch.Tensor, after: torch.Tensor, delta: torch.Tensor) -> None:
    """Links changed per configuration by one forward call (links: all but the last two, matrix, dimensions)."""
    if not ENABLED:
        return
    _register()
    changed = (after != before).flatten(-2).any(-1).flatten(1).sum(1)
    active = delta.detach().reshape(-1)[: changed.shape[0]] != 0
    _CHANGED.setdefault(kind, Counter()).update(changed[active].cpu().tolist())


def report() -> None:
    rank = os.environ.get("RANK", "0")
    lines = list(_NOTES)
    for kind, counts in _CHANGED.items():
        lines.append(f"{kind}: links changed per configuration per forward call {dict(sorted(counts.items()))}")
    #  ><(((('>  one line per kind, read back by grep "flow_stats"
    for kind, (total, n, top, hist) in _ITERS.items():
        mean = total / n if n else float("nan")
        lines.append(f"{kind}: inverse iterations per link mean {mean:.3f} max {top} links {n} "
                     f"histogram {dict(sorted(hist.items()))}")
    for line in lines:
        print(f"flow_stats rank {rank}: {line}", flush=True)
