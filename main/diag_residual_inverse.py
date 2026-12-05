"""main/main_pt_obc.py with the residual-flow inverse instrumented, for the debug test of the TREX inverse fix
(job/debug_trexfix.py). Same arguments as main_pt_obc.py. Lines starting with DIAG on stdout, per rank:

- graphed inverse: the largest iteration count and residual over every link and mask of each replay, read from
  the outputs of the kernels inside the captured graph, and the replays whose deferred check failed (the eager
  repeat of DefectSNFProtocolLayer._graphed);
- eager calls of fused_residual.residual_links_inverse outside a capture (capture warm-up, eager repeats);
- traces: every DIAG_TRACE_EVERY-th graphed inverse (and every failed one) runs once more eagerly, and every
  mask of it first runs the fixed point with tol = 0 for K = 0, 5, 10, ..., 1280 iterations. The contraction
  rate of a link comes from the last two K whose residual is above round-off. A trace changes no chain.
- round trips: every DIAG_RT_EVERY-th graphed forward x -> y is followed by the eager inverse of y, compared
  with x on the patch: a fixed point other than x (a second preimage of y) shows as an O(1) difference.
DIAG_MAX_ITER overrides the iteration cap of the inverse (RESIDUAL_INVERSE_MAX_ITER) in this process.
"""
import atexit
import importlib.util
import os
import sys
from pathlib import Path

import torch

import neoqcd.fused_residual as fr
import neoqcd.smearing as smearing

ROOT = Path(__file__).resolve().parents[1]
RANK = os.environ.get("RANK", "0")
TRACE_EVERY = int(os.environ.get("DIAG_TRACE_EVERY", "10"))
TRACE_MAX = int(os.environ.get("DIAG_TRACE_MAX", "40"))
RT_EVERY = int(os.environ.get("DIAG_RT_EVERY", "10"))
RT_MAX = int(os.environ.get("DIAG_RT_MAX", "40"))
RESIDUAL_INVERSE_MAX_ITER = int(os.environ.get("DIAG_MAX_ITER", smearing.RESIDUAL_INVERSE_MAX_ITER))
TRACE_K = (0, 5, 10, 20, 40, 80, 160, 320, 640, 1280)
FLOOR = 1e-13  # residuals below it are round-off: no rate from them
TOL = 1e-12    # the tolerance of the inverse (ResidualNormalizingFlows.inverse, _graphed)
BINS = (25, 50, 100, 200, 400, RESIDUAL_INVERSE_MAX_ITER)

_inverse = fr.residual_links_inverse
S = {"graphed": 0, "graphed_failed": 0, "its_max": 0, "res_max": 0.0, "hist": {}, "eager": 0, "eager_failed": 0,
     "eager_its_max": 0, "eager_res_max": 0.0, "traces": 0, "trace_errors": 0, "rho_by_delta": {}, "forwards": 0,
     "round_trips": 0, "rt_errors": 0, "rt_by_delta": {}}
_capture = {"outputs": None}   # outputs of the inverse kernels while a graph is captured
_trace = {"on": False, "masks": [], "quiet": False}
_static = {}                   # (id(layer), shape of x) -> [(residual, iterations, delta)] of the captured inverse


def say(text):
    print(f"DIAG r{RANK} {text}", flush=True)


def _capturing():
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _bin(its, res):
    if not res <= TOL:
        return "failed"
    return next(f"<={b}" for b in BINS if its <= b)


def _trace_mask(Up, staples, lin, quad, delta, cls, backend):
    """Residual of every link after K iterations of the fixed point, and the contraction rate per link."""
    R = torch.stack([_inverse(Up, staples, lin, quad, delta, cls, tol=0.0, max_iter=k, jacobian=False,
                              backend=backend)[2] for k in TRACE_K]).double()   # (K, batch, links)
    rho = torch.full(R.shape[1:], float("nan"), dtype=R.dtype, device=R.device)
    for i in range(1, len(TRACE_K) - 1):  # later pairs overwrite earlier ones: the asymptotic rate
        k0, k1 = TRACE_K[i], TRACE_K[i + 1]
        ok = (R[i + 1] > FLOOR) & (R[i] > 0)
        rate = (R[i + 1] / R[i].clamp(min=1e-300)) ** (1.0 / (k1 - k0))
        rho = torch.where(ok, rate, rho)
    return {"delta": float(delta.max()), "rmax": R.flatten(1).amax(1).tolist(), "rho": rho.flatten().cpu(),
            "nonconv": int((R[-1] > TOL).sum()), "links": int(R[0].numel())}


def residual_links_inverse(Up, staples, lin, quad, delta, cls, tol=1e-12, max_iter=100, jacobian=True,
                           backend=None):
    if _trace["quiet"]:  # a round trip: no statistics of its own
        return _inverse(Up, staples, lin, quad, delta, cls, tol=tol, max_iter=max_iter, jacobian=jacobian,
                        backend=backend)
    if _capturing():
        out = _inverse(Up, staples, lin, quad, delta, cls, tol=tol, max_iter=max_iter, jacobian=jacobian,
                       backend=backend)
        if _capture["outputs"] is not None:
            _capture["outputs"].append((out[2], out[3], delta))
        return out
    trace = _trace_mask(Up, staples, lin, quad, delta, cls, backend) if _trace["on"] else None
    out = _inverse(Up, staples, lin, quad, delta, cls, tol=tol, max_iter=max_iter, jacobian=jacobian,
                   backend=backend)
    its = int(out[3].max()) if out[3].numel() else 0
    res = float(out[2].max()) if out[2].numel() else 0.0
    if trace is not None:
        trace.update(its=its, over100=int((out[3] > 100).sum()))
        _trace["masks"].append(trace)
        return out
    S["eager"] += 1
    S["eager_its_max"], S["eager_res_max"] = max(S["eager_its_max"], its), max(S["eager_res_max"], res)
    if not res <= tol:
        S["eager_failed"] += 1
        say(f"eager inverse call {S['eager']} not converged: residual {res:.3e} after {its} iterations "
            f"(cap {max_iter}), delta {float(delta.max()):.4f}")
    return out


def _run_trace(layer, x, bc, delta_bc, call):
    small = layer._frame().defect.cut_defect(x, buffer=layer.flow_pars.patch_buffer)
    _trace["on"], _trace["masks"] = True, []
    try:
        layer._inverse_small(small, bc, delta_bc)
    except RuntimeError as err:
        S["trace_errors"] += 1
        say(f"trace of graphed inverse {call}: the eager inverse raised: {err}")
    finally:
        _trace["on"] = False
    masks = _trace["masks"]
    if not masks:
        return
    rho = torch.cat([m["rho"] for m in masks])
    rho = rho[torch.isfinite(rho)]
    rho_max = float(rho.max()) if rho.numel() else float("nan")
    rho_q = float(torch.quantile(rho, 0.999)) if rho.numel() else float("nan")
    delta = max(m["delta"] for m in masks)
    rmax = [max(m["rmax"][j] for m in masks) for j in range(len(TRACE_K))]
    S["traces"] += 1
    key = f"{delta:.4f}"
    S["rho_by_delta"][key] = max(S["rho_by_delta"].get(key, 0.0), rho_max)
    say(f"trace {S['traces']} (graphed inverse {call}): delta {delta:.4f}, masks {len(masks)}, "
        f"links {sum(m['links'] for m in masks)}, rho max {rho_max:.4f} q99.9 {rho_q:.4f}, "
        f"links >1e-12 after 1280 {sum(m['nonconv'] for m in masks)}, iterations (cap {RESIDUAL_INVERSE_MAX_ITER}) "
        f"max {max(m['its'] for m in masks)}, links over 100 {sum(m['over100'] for m in masks)}; max residual "
        "after K: " + " ".join(f"{k}:{r:.1e}" for k, r in zip(TRACE_K, rmax)))


def _round_trip(layer, x, out, bc, delta_bc, call):
    buffer = layer.flow_pars.patch_buffer
    cut = layer._frame().defect.cut_defect
    x_small, y_small = cut(x, buffer=buffer), cut(out[0], buffer=buffer)
    _trace["quiet"] = True
    try:
        back, _, ld_inverse = layer._inverse_small(y_small, bc, delta_bc)
    except RuntimeError as err:
        S["rt_errors"] += 1
        say(f"round trip of graphed forward {call}: the inverse raised: {err}")
        return
    finally:
        _trace["quiet"] = False
    links = (back - x_small).abs().amax(dim=(-1, -2))  # per link of the patch
    err, bad = float(links.max()), int((links > 1e-8).sum())
    dld = float((ld_inverse.to(out[1].dtype) + out[1]).abs().max())
    delta = float(delta_bc.max())
    S["round_trips"] += 1
    key = f"{delta:.4f}"
    S["rt_by_delta"][key] = max(S["rt_by_delta"].get(key, 0.0), err)
    say(f"round trip {S['round_trips']} (graphed forward {call}): delta {delta:.4f}, max |inverse(forward(x)) - x| "
        f"{err:.1e}, links > 1e-8 {bad} of {links.numel()}, max |log J forward + log J inverse| {dld:.1e}")


def _summary(final=False):
    hist = " ".join(f"{b}:{S['hist'][b]}" for b in [f"<={b}" for b in BINS] + ["failed"] if b in S["hist"])
    rho = " ".join(f"{d}:{r:.3f}" for d, r in sorted(S["rho_by_delta"].items()))
    say(f"{'final' if final else 'running'} summary: graphed inverses {S['graphed']} (failed deferred check "
        f"{S['graphed_failed']}), slowest link per replay {hist or '-'}, iterations max {S['its_max']}, residual max "
        f"{S['res_max']:.2e}; eager inverse calls {S['eager']} (not converged {S['eager_failed']}, iterations max "
        f"{S['eager_its_max']}); traces {S['traces']} (raised {S['trace_errors']}), rho max by delta {rho or '-'}; round "
        f"trips {S['round_trips']} (raised {S['rt_errors']}), max error by delta "
        + (" ".join(f"{d}:{e:.1e}" for d, e in sorted(S["rt_by_delta"].items())) or "-"))


def _instrument(M):
    cls = M.DefectSNFProtocolLayer
    capture, graphed = cls._capture, cls._graphed

    def _capture_wrapped(self, kind, x, bc, delta_bc):
        _capture["outputs"] = []
        try:
            out = capture(self, kind, x, bc, delta_bc)
        finally:
            outputs, _capture["outputs"] = _capture["outputs"], None
        if out is not None and kind == "inverse":
            _static[(id(self), tuple(x.shape))] = outputs
            say(f"captured the inverse graph of {tuple(x.shape)}: {len(outputs)} inverse kernels")
        return out

    def _graphed_wrapped(self, kind, x, bc, delta_bc):
        out = graphed(self, kind, x, bc, delta_bc)
        if kind == "forward" and out is not None:
            S["forwards"] += 1
            if S["forwards"] % RT_EVERY == 1 and S["round_trips"] + S["rt_errors"] < RT_MAX:
                _round_trip(self, x, out, bc, delta_bc, S["forwards"])
            return out
        outputs = _static.get((id(self), tuple(x.shape)))
        if kind != "inverse" or outputs is None:
            return out
        S["graphed"] += 1
        call = S["graphed"]
        its = max(int(i.max()) for _, i, _ in outputs if i.numel())
        res = max(float(r.max()) for r, _, _ in outputs if r.numel())
        delta = max(float(d.max()) for _, _, d in outputs)
        S["its_max"], S["res_max"] = max(S["its_max"], its), max(S["res_max"], res)
        b = _bin(its, res)
        S["hist"][b] = S["hist"].get(b, 0) + 1
        if out is None:
            # the replay failed its check: report and trace it; main_pt_obc then repeats it eagerly, and raises
            # there if the fixed point does not converge
            #    __
            # <(o )___
            #  ( ._> /
            #   `---'
            S["graphed_failed"] += 1
            say(f"graphed inverse {call} failed its deferred check: residual {res:.3e}, iterations {its}, "
                f"delta {delta:.4f}: eager repeat")
        if out is None or (call % TRACE_EVERY == 1 and S["traces"] < TRACE_MAX):
            _run_trace(self, x, bc, delta_bc, call)
        if call % 100 == 0:
            _summary()
        return out

    cls._capture, cls._graphed = _capture_wrapped, _graphed_wrapped


def main():
    spec = importlib.util.spec_from_file_location("main_pt_obc", ROOT / "main" / "main_pt_obc.py")
    M = importlib.util.module_from_spec(spec)
    sys.modules["main_pt_obc"] = M
    spec.loader.exec_module(M)
    fr.residual_links_inverse = residual_links_inverse  # smearing calls it through the module
    if RESIDUAL_INVERSE_MAX_ITER != smearing.RESIDUAL_INVERSE_MAX_ITER:
        for f in (smearing.ResidualNormalizingFlows.inverse, smearing.ResidualNormalizingFlows._update_mask):
            names = f.__code__.co_varnames[f.__code__.co_argcount - len(f.__defaults__):f.__code__.co_argcount]
            f.__defaults__ = tuple(RESIDUAL_INVERSE_MAX_ITER if n == "max_iter" else v
                                   for n, v in zip(names, f.__defaults__))
    _instrument(M)
    atexit.register(_summary, True)
    say(f"instrumented: inverse cap {RESIDUAL_INVERSE_MAX_ITER}, trace every {TRACE_EVERY} graphed inverses "
        f"(at most {TRACE_MAX}), K {TRACE_K}")
    M.main(M.parse_args())


if __name__ == "__main__":
    main()
