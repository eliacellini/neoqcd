"""Alternative Krylov solvers for the even-odd Wilson operator of the fast path (opt-in).

`fast.lean_cg` (CG on M = D_hat^dag D_hat) and `fast.mixed_precision_cg` (defect correction with
complex64 inner CG) stay the default solvers of `FastTwoFlavourWilson`. This module holds the
alternatives measured in doc/fermions_solver_profile.md, section 9; only `reliable_cg` is wired into
the pseudofermion term (`FastTwoFlavourWilson(solver="rucg")`, `main_hmc.py --solver rucg`).

Conventions (as `fast.lean_cg`): fields (B, ...) complex, B independent systems; tolerances relative to
|b| per sample (a float or a (B,) tensor), the target |r| <= max(tol |b|, eps |r_0|) of `solver.cg`;
the host checks convergence every `check_every` iterations, and a sample converged at a check stops
moving (per-sample freeze: its step sizes enter as zero, so its x and r stay bitwise). Each sample's
result is then that of the sample solved alone, to the rounding of the batched operator and
reductions, whenever the batch converges. Every solver returns `SolverResult(x, iterations, residual)`
with the TRUE relative residual |b - A x| / |b| recomputed at the end (in the dtype of b: complex128
for the production fields; the correction loop of bicgstab / cr / fgcr works in that dtype too), and
fills `info` with "loop_iterations" (applications of the operator of the iteration, the cost),
"converged" ((B,) bool) and solver-specific counters. Exception: `cg_spectrum` returns a dict (the
Lanczos coefficients per sample), not a SolverResult.

Solvers
-------
reliable_cg   CG on a hermitian positive operator with the iterations in complex64 and reliable
              updates in complex128 (Sleijpen and van der Vorst, Computing 56 (1996) 141; Clark et al.,
              arXiv:0911.3191): x is accumulated in complex128; at a check, a sample whose complex64
              residual has dropped below `delta` times its largest value since the last update, or
              below the target, gets x += x_low and r = b - A x computed in complex128 (one complex128
              application for the batch), and its search direction becomes p + (r_true - r_rec), the
              direction the recursion builds from the true residual (p = r + beta p_old): while the two
              residuals agree p is kept, and a recursion that ran below its complex64 floor within one
              check interval (r_rec << r_true) restarts from r_true instead of blowing up. A sample is
              converged only when its complex128 true residual is below the target; if the complex64
              residual said converged but the true one does not, or grew by 100 since the last update,
              its p restarts from r. Unlike the defect correction of `mixed_precision_cg` the Krylov
              space is not thrown away, so the complex64 iteration count stays that of a double CG.
bicgstab      BiCGStab (van der Vorst 1992) for a general operator (D_hat or D_hat^dag), two operator
              applications per iteration, torch linear algebra.
cr            conjugate residual on a hermitian positive operator (minimises |r| over the Krylov
              space), one application per iteration, torch linear algebra.
fgcr          flexible GCR(nkv) with an optional right preconditioner, restarted after nkv directions.
SchwarzPreconditioner
              the multiplicative Schwarz alternating procedure (SAP, Luescher hep-lat/0310048) on
              Dirichlet blocks of the even-odd operator: the links leaving a block are set to zero
              (`ddhmc.BlockDecomposition`), the blocks of one colour are solved approximately by `nmr`
              minimal-residual steps with per-block coefficients (complex64 by default), then the
              residual on the other colour is updated with the full operator.
normal_solve  M x = b as two solves D_hat^dag y = b and D_hat x = y with one of the square solvers
              above, then correction passes on the true residual of M until it is within tol.
cg_spectrum   CG on M recording alpha_k, beta_k and |r_k|: the CG-Lanczos tridiagonal matrix gives the
              extreme eigenvalues of M (Ritz values) for free, and the convergence history.
"""

import math

import torch

from neoqcd.fermions.solver import SolverResult, _dot, _norm2, _target

__all__ = ["reliable_cg", "bicgstab", "cr", "fgcr", "SchwarzPreconditioner", "normal_solve", "cg_spectrum",
           "lanczos_ritz", "SOLVERS"]

SOLVERS = ("cg", "rucg")  # FastTwoFlavourWilson(solver=...): "cg" = lean_cg / mixed_precision_cg (default)


def _bview(c, field):
    return c.view((-1,) + (1,) * (field.dim() - 1))


def _where(mask, a, b):
    """Per-sample select of two fields (mask (B,))."""
    return torch.where(_bview(mask, a), a, b)


def _rdot(a, b):
    """Per-sample Re <a, b>, shape (B,), accumulated in the field's real dtype."""
    return (torch.view_as_real(a) * torch.view_as_real(b)).reshape(a.shape[0], -1).sum(dim=1)


def _tolerance(tol, like):
    return tol.to(device=like.device, dtype=like.dtype) if torch.is_tensor(tol) else tol


def _relative(rr, b2):
    return torch.sqrt(rr / torch.where(b2 > 0, b2, torch.ones_like(b2)))


# ---- reliable-update CG -----------------------------------------------------------------------------
def reliable_cg(apply_high, apply_low, b, x0=None, tol=1e-10, max_iter=1000, check_every=10, delta=0.01, info=None,
                step=None, max_stalls=3):
    """CG for A x = b with complex64 iterations and complex128 reliable updates (module docstring).

    Args:
        apply_high, apply_low: A in complex128 and in complex64 (callables, e.g. `op.normal` and
            `op.to(torch.complex64).normal`).
        b: complex128 right-hand side (B, ...); x0: complex128 initial guess (default zero).
        tol: relative tolerance (float or (B,)); the convergence test is on the complex128 true
            residual |b - A x| <= max(tol |b|, eps |r_0|).
        max_iter: budget of complex64 loop iterations.
        check_every: host check interval (the reliable updates happen only at checks, so every
            decision of a sample depends on its own history alone).
        delta: a sample is updated when its complex64 |r| has dropped below delta times its largest
            value at the checks since its last update (or below the target). 0.01 measured faster
            than 0.1 at 8^4 and 16^4 (fewer complex128 applications, the same complex64 count).
        step: optional fused iteration (`fused_hmc.FusedCGStep`, the `step` of `fast.lean_cg`), run on
            the complex64 vectors.
        max_stalls: a sample whose true residual failed to drop by 2 over this many consecutive
            updates is stopped unconverged (a true-residual floor above the target).
    Returns SolverResult(x complex128, iterations (B,) = complex64 iterations while not converged,
    residual = true relative residual). `info`: "loop_iterations" (complex64 applications of A),
    "double_applications" (complex128 applications: the updates and the start/exit residuals),
    "updates" (update rounds of the batch), "checks", "converged", "stagnated" ((B,) bool).
    """
    if b.dtype != torch.complex128:
        raise TypeError(f"reliable_cg needs a complex128 right-hand side, got {b.dtype}")
    check_every = max(1, int(check_every))
    max_iter = int(max_iter)
    low = torch.complex64
    b = b.resolve_conj()
    B = b.shape[0]
    doubles = 0
    if x0 is None:
        x = torch.zeros_like(b)
        r_high = b.clone()
    else:
        x = x0.resolve_conj().clone()
        r_high = b - apply_high(x)
        doubles += 1
    rr_true = _norm2(r_high)  # float64: the true |r|^2 at each sample's last update
    tol = _tolerance(tol, rr_true)
    target = _target(b, r_high, tol)
    b2 = _norm2(b)
    converged = rr_true <= target
    dead = ~torch.isfinite(rr_true)
    stagnated = torch.zeros_like(converged)
    stalls = torch.zeros(B, dtype=torch.long, device=b.device)
    r = r_high.to(low)
    del r_high
    x_low = torch.zeros_like(r)
    p = r.clone()
    rr = _norm2(r)  # float32 recursive |r|^2
    target_low = target.to(rr.dtype)
    rmax = rr_true.clone()  # float64, largest |r|^2 at the checks since the last update
    iterations = torch.zeros(B, dtype=torch.long, device=b.device)
    zero = torch.zeros_like(rr)
    one = torch.ones_like(rr)
    tiny = torch.finfo(rr.dtype).tiny
    delta2 = float(delta) ** 2
    stop = converged | dead
    n_total, checks, updates = 0, 0, 0
    while True:
        if n_total % check_every == 0 or n_total >= max_iter:
            checks += 1
            rr_c = rr.to(torch.float64)
            fin = torch.isfinite(rr_c)
            rmax = torch.where(fin, torch.maximum(rmax, rr_c), rmax)
            newly_dead = ~stop & ~fin
            dead = dead | newly_dead
            stop = stop | newly_dead
            blown = rr_c > 1e4 * rr_true  # the recursion diverged since the last update
            want = ~stop & fin & ((rr_c <= target) | (rr_c <= delta2 * rmax) | blown)
            if n_total >= max_iter:  # budget spent: the last update of every running sample, then exit
                want = ~stop
            done, any_update = torch.stack((stop.all(), want.any())).tolist()
            if done:
                break
            if any_update:
                x_new = x + x_low.to(b.dtype)
                r_new = b - apply_high(x_new)
                doubles += 1
                updates += 1
                rr_new = _norm2(r_new)
                x = _where(want, x_new, x)
                x_low = _where(want, torch.zeros_like(x_low), x_low)
                r_new_low = r_new.to(low)
                del r_new, x_new
                good = want & (rr_new <= target)
                # the recursion said converged and the truth did not, or it diverged: restart p from r
                restart = want & (((rr_c <= target) & ~good) | blown)
                # p = r + beta p_old with r_true in place of r_rec (module docstring)
                p = _where(restart, r_new_low, _where(want, p + (r_new_low - r), p))
                r = _where(want, r_new_low, r)
                rr = torch.where(want, rr_new.to(rr.dtype), rr)
                # stagnation: the true residual did not halve since the last update (floor above target)
                slow = want & ~good & ~(rr_new * 4.0 <= rr_true)
                stalls = torch.where(want, torch.where(slow, stalls + 1, torch.zeros_like(stalls)), stalls)
                rr_true = torch.where(want, rr_new, rr_true)
                rmax = torch.where(want, rr_new, rmax)
                converged = converged | good
                bad = want & ~torch.isfinite(rr_new)
                dead = dead | bad
                stuck = want & ~good & (stalls >= int(max_stalls))
                stagnated = stagnated | stuck
                stop = converged | dead | stagnated
                if n_total >= max_iter or bool(stop.all()):
                    break
        rr_in = torch.where(stop, zero, rr)  # a stopped sample: alpha = beta = 0, x_low and r stay
        fused = None if step is None else step(apply_low, x_low, r, p, rr_in, target_low, stop, iterations)
        if fused is not None:
            rr = fused[0]
        else:
            Ap = apply_low(p)
            pAp = _rdot(p, Ap)
            ok = pAp > tiny
            alpha = torch.where(ok, rr_in / torch.where(ok, pAp, one), zero)
            a = _bview(alpha.to(r.dtype), r)
            x_low.addcmul_(p, a)
            r.addcmul_(Ap, a, value=-1)
            rr_new_low = _norm2(r)
            ok = rr_in > tiny
            beta = torch.where(ok, rr_new_low / torch.where(ok, rr_in, one), zero)
            p.mul_(_bview(beta.to(p.dtype), p)).add_(r)
            iterations += (~stop).long()
            rr = rr_new_low
        n_total += 1
    # every converged or stagnated sample had its last update (x_low = 0); a dead one keeps its NaN
    x = x + x_low.to(b.dtype)
    rr_true = torch.where(dead, torch.full_like(rr_true, float("nan")), rr_true)
    if info is not None:
        info.update(loop_iterations=n_total, double_applications=doubles, updates=updates, checks=checks,
                    converged=converged.clone(), stagnated=stagnated & ~converged)
    return SolverResult(x, iterations, _relative(rr_true, b2))


# ---- BiCGStab, CR, GCR (torch linear algebra) -------------------------------------------------------
def _correction_loop(single_pass, apply, b, x0, tol, max_iter, info, accept_factor=1.0, max_passes=6):
    """Run `single_pass(rhs, tol_rel, budget) -> (e, loops, iterations)` on b - A x until every
    sample's TRUE residual is within accept_factor * tol (correction passes from zero on the
    residual, per-sample relative tolerance, finished samples get a zero right-hand side so their x
    stays bitwise). Returns SolverResult and fills info ("loop_iterations", "passes", "converged",
    "applications_check": the applications of A spent on the true residuals)."""
    b = b.resolve_conj()
    B = b.shape[0]
    x = torch.zeros_like(b) if x0 is None else x0.resolve_conj().clone()
    r = b.clone() if x0 is None else b - apply(x)
    checks = 0 if x0 is None else 1
    rr = _norm2(r)
    tol = _tolerance(tol, rr)
    target = _target(b, r, tol)
    accept = target * float(accept_factor) ** 2
    b2 = _norm2(b)
    loops, passes = 0, 0
    iterations = torch.zeros(B, dtype=torch.long, device=b.device)
    done = (rr <= accept) | ~torch.isfinite(rr)
    while not bool(done.all()) and loops < max_iter and passes < max_passes:
        scale = torch.sqrt(torch.where(done, torch.ones_like(rr), rr))
        rhs = _where(done, torch.zeros_like(r), r / _bview(scale, r).to(r.dtype))
        rel = torch.clamp(torch.sqrt(target) / scale, max=0.5)
        rel = torch.where(done, torch.full_like(rel, 0.5), rel)
        e, n, its = single_pass(rhs, rel, max_iter - loops)
        loops += n
        passes += 1
        iterations += its
        x = x + e * _bview(scale, e).to(e.dtype)
        r = b - apply(x)
        checks += 1
        rr = _norm2(r)
        done = (rr <= accept) | ~torch.isfinite(rr)
    if info is not None:
        info.update(loop_iterations=loops, passes=passes, applications_check=checks,
                    converged=(rr <= accept) & torch.isfinite(rr))
    return SolverResult(x, iterations, _relative(rr, b2))


def _bicgstab_pass(apply, b, tol, max_iter, check_every):
    """One BiCGStab run from zero with per-sample freeze; returns (x, loops, iterations). Loops count
    iterations (two applications each)."""
    B = b.shape[0]
    x = torch.zeros_like(b)
    r = b.clone()
    r_hat = b.clone()
    p = torch.zeros_like(b)
    v = torch.zeros_like(b)
    cz = torch.zeros(B, dtype=b.dtype, device=b.device)
    rho = torch.ones_like(cz)
    alpha = torch.ones_like(cz)
    omega = torch.ones_like(cz)
    rr = _norm2(r)
    target = _target(b, r, tol)
    tiny = torch.finfo(rr.dtype).tiny
    converged = rr <= target
    dead = ~torch.isfinite(rr)
    frozen = converged | dead
    iterations = torch.zeros(B, dtype=torch.long, device=b.device)
    n = 0
    while True:
        if n % check_every == 0:
            frozen = converged | dead
            if bool(frozen.all()) or n >= max_iter:
                break
        act = ~frozen
        rho_new = _dot(r_hat, r)
        ok = act & (rho.abs() > tiny) & (omega.abs() > tiny)
        beta = torch.where(ok, (rho_new / torch.where(ok, rho, torch.ones_like(rho)))
                           * (alpha / torch.where(ok, omega, torch.ones_like(omega))), cz)
        p = r + _bview(beta, p) * (p - _bview(omega, v) * v)
        v = apply(p)
        rv = _dot(r_hat, v)
        ok_a = act & (rv.abs() > tiny)
        alpha = torch.where(ok_a, rho_new / torch.where(ok_a, rv, torch.ones_like(rv)), cz)
        s = r - _bview(alpha, v) * v
        t = apply(s)
        tt = _norm2(t)
        ok_w = ok_a & (tt > tiny)
        omega = torch.where(ok_w, _dot(t, s) / torch.where(ok_w, tt, torch.ones_like(tt)).to(b.dtype), cz)
        x = x + _bview(alpha, x) * p + _bview(omega, x) * s
        r = s - _bview(omega, t) * t
        rr = _norm2(r)
        rho = torch.where(act, rho_new, rho)
        iterations += act.long()
        dead = dead | (act & (~ok_a | ~torch.isfinite(rr)))  # breakdown: left as it is
        converged = converged | (act & (rr <= target))
        n += 1
    return x, n, iterations


def bicgstab(apply, b, x0=None, tol=1e-10, max_iter=1000, check_every=10, info=None, accept_factor=1.0):
    """Batched BiCGStab for A x = b (A general, e.g. `op.apply` or `op.apply_dagger`), per-sample freeze
    at the checks, then correction passes until the true residual is within accept_factor * tol.
    `info["loop_iterations"]` counts BiCGStab iterations: 2 applications of A each."""
    def single(rhs, rel, budget):
        return _bicgstab_pass(apply, rhs, rel, budget, check_every)
    return _correction_loop(single, apply, b, x0, tol, max_iter, info, accept_factor)


def _cr_pass(apply, b, tol, max_iter, check_every):
    B = b.shape[0]
    x = torch.zeros_like(b)
    r = b.clone()
    Ar = apply(r)
    p = r.clone()
    Ap = Ar.clone()
    rAr = _rdot(r, Ar)
    rr = _norm2(r)
    target = _target(b, r, tol)
    tiny = torch.finfo(rr.dtype).tiny
    zero = torch.zeros_like(rr)
    one = torch.ones_like(rr)
    converged = rr <= target
    frozen = converged
    iterations = torch.zeros(B, dtype=torch.long, device=b.device)
    n = 0
    while True:
        if n % check_every == 0:
            frozen = converged | ~torch.isfinite(rr)
            if bool(frozen.all()) or n >= max_iter:
                break
        ApAp = _norm2(Ap)
        ok = ~frozen & (ApAp > tiny)
        alpha = torch.where(ok, rAr / torch.where(ok, ApAp, one), zero)
        a = _bview(alpha.to(b.dtype), b)
        x = x + a * p
        r = r - a * Ap
        Ar = apply(r)
        rAr_new = _rdot(r, Ar)
        okb = ~frozen & (rAr.abs() > tiny)
        beta = torch.where(okb, rAr_new / torch.where(okb, rAr, one), zero)
        bb = _bview(beta.to(b.dtype), b)
        p = r + bb * p
        Ap = Ar + bb * Ap
        rAr = torch.where(frozen, rAr, rAr_new)
        rr = _norm2(r)
        iterations += (~frozen).long()
        converged = converged | (~frozen & (rr <= target))
        n += 1
    return x, n + 1, iterations  # + the first application A r


def cr(apply, b, x0=None, tol=1e-10, max_iter=1000, check_every=10, info=None, accept_factor=1.0):
    """Conjugate residual for a hermitian positive A (one application per iteration), with the
    per-sample freeze and correction passes on the true residual."""
    def single(rhs, rel, budget):
        return _cr_pass(apply, rhs, rel, budget, check_every)
    return _correction_loop(single, apply, b, x0, tol, max_iter, info, accept_factor)


def _fgcr_pass(apply, b, tol, max_iter, check_every, nkv, precond):
    """Flexible GCR(nkv) from zero with per-sample coefficients and freeze; loops = outer iterations
    (one application of A and one of the preconditioner each, + one A per restart)."""
    B = b.shape[0]
    x = torch.zeros_like(b)
    r = b.clone()
    rr = _norm2(r)
    target = _target(b, r, tol)
    tiny = torch.finfo(rr.dtype).tiny
    converged = rr <= target
    frozen = converged
    iterations = torch.zeros(B, dtype=torch.long, device=b.device)
    Z, W, WW = [], [], []
    n = 0
    while True:
        if n % check_every == 0:
            frozen = converged | ~torch.isfinite(rr)
            if bool(frozen.all()) or n >= max_iter:
                break
        if len(Z) >= nkv:  # restart from the true residual
            r = _where(frozen, r, b - apply(x))
            Z, W, WW = [], [], []
        z = r if precond is None else precond(r)
        w = apply(z)
        for zj, wj, wwj in zip(Z, W, WW):
            c = _dot(wj, w) / wwj
            z = z - _bview(c, z) * zj
            w = w - _bview(c, w) * wj
        ww = _norm2(w)
        ok = ~frozen & (ww > tiny)
        wws = torch.where(ok, ww, torch.ones_like(ww)).to(b.dtype)
        alpha = torch.where(ok, _dot(w, r) / wws, torch.zeros_like(wws))
        x = x + _bview(alpha, x) * z
        r = r - _bview(alpha, r) * w
        Z.append(z)
        W.append(w)
        WW.append(wws)
        rr = _norm2(r)
        iterations += (~frozen).long()
        converged = converged | (~frozen & (rr <= target))
        n += 1
    return x, n, iterations


def fgcr(apply, b, x0=None, tol=1e-10, max_iter=1000, nkv=16, precond=None, check_every=1, info=None,
         accept_factor=1.0):
    """Flexible GCR(nkv) for A x = b with an optional right preconditioner `precond(r)` (any
    approximate inverse, also a nonlinear one such as SAP), per-sample freeze, correction passes on the
    true residual. `info["loop_iterations"]` counts outer iterations."""
    def single(rhs, rel, budget):
        return _fgcr_pass(apply, rhs, rel, budget, check_every, nkv, precond)
    return _correction_loop(single, apply, b, x0, tol, max_iter, info, accept_factor)


# ---- Schwarz alternating procedure ------------------------------------------------------------------
#    +---+---+---+---+
#    | B | W | B | W |     the black blocks are solved first, then the residual
#    +---+---+---+---+     on the white ones is updated and they are solved
#    | W | B | W | B |
class SchwarzPreconditioner:
    """Multiplicative SAP on Dirichlet blocks of the even-odd operator D_hat (module docstring).

    Args:
        op: the full operator (`fast.HalfLatticeWilson` or `fused.FusedHalfLatticeWilson`).
        block: block extent (int or per direction; even, an even number of blocks per direction).
        ncycles: SAP cycles (each: black blocks, residual update, white blocks).
        nmr: minimal-residual steps per block solve.
        dtype: precision of the block solves and residual updates (complex64 by default).
    `__call__(r, dagger=False)` returns an approximation of D_hat^-1 r (D_hat^dag with dagger) in r's
    dtype. `counts` holds the block and full operator applications (each a full-lattice application
    with the links of the other blocks cut, i.e. an upper bound of the cost of an optimised one).
    """

    def __init__(self, op, block, ncycles=1, nmr=4, dtype=torch.complex64):
        from neoqcd.fermions.ddhmc import BlockDecomposition
        from neoqcd.fermions.fast import site_tables

        geo = op.geometry
        dev = op.device
        blocks = BlockDecomposition(geo, block)
        cut = op.U * blocks.inblock_links.to(dev).view((1,) + tuple(blocks.inblock_links.shape) + (1, 1)).to(op.U.dtype)
        kwargs = {}
        if hasattr(op, "kernel"):
            # the kernel asked for, not the resolved one: a fused operator that fell back to "fast"
            # (not in fused.KERNELS) must rebuild its block operator the same way
            kwargs = dict(kernel=getattr(op, "kernel_requested", op.kernel), link_layout=op.link_layout)
        self.block_op = type(op)(cut, op.kappa, geo, op.time_sign, colour_product=op.colour_product,
                                 **kwargs).to(dtype)
        self.full_op = op.to(dtype)
        even = site_tables(geo)["sites"][0]
        self.bid = blocks.block_index.reshape(-1)[even].to(dev)
        colour = blocks.colour.reshape(-1)[even].to(dev)
        real = torch.float32 if dtype == torch.complex64 else torch.float64
        self.masks = [(colour == c).to(real).view(1, -1, 1, 1) for c in (0, 1)]
        self.n_blocks = int(math.prod(blocks.n_blocks))
        self.ncycles, self.nmr, self.dtype = int(ncycles), int(nmr), dtype
        self.counts = {"block": 0, "full": 0, "calls": 0}

    def _block_sum(self, s):
        return torch.zeros((s.shape[0], self.n_blocks), dtype=s.dtype, device=s.device).index_add_(1, self.bid, s)

    def _mr(self, r, dagger):
        """nmr minimal-residual steps on every block at once (per-block coefficients); r supported on
        the blocks of one colour, so is the result."""
        B, V2 = r.shape[:2]
        x = torch.zeros_like(r)
        for _ in range(self.nmr):
            Ar = self.block_op.apply(r, dagger)
            self.counts["block"] += 1
            num = self._block_sum((Ar.conj() * r).sum((2, 3)))
            den = self._block_sum((Ar.conj() * Ar).real.sum((2, 3)))
            ok = den > 0
            om = torch.where(ok, num / torch.where(ok, den, torch.ones_like(den)).to(num.dtype), torch.zeros_like(num))
            w = om[:, self.bid].view(B, V2, 1, 1)
            x = x + w * r
            r = r - w * Ar
        return x

    def __call__(self, r, dagger=False):
        self.counts["calls"] += 1
        rl = r.to(self.dtype)
        x = torch.zeros_like(rl)
        res = rl
        for cy in range(self.ncycles):
            for c, mask in enumerate(self.masks):
                x = x + self._mr(res * mask, dagger)
                if not (cy == self.ncycles - 1 and c == 1):
                    res = rl - self.full_op.apply(x, dagger)
                    self.counts["full"] += 1
        return x.to(r.dtype)


# ---- normal equations through two square solves -----------------------------------------------------
def normal_solve(square_solve, op, b, tol=1e-10, max_iter=1000, info=None, norm_bound=1.5, max_passes=4):
    """M x = b (M = D_hat^dag D_hat) as y = D_hat^-dag b, x = D_hat^-1 y with `square_solve(apply, rhs,
    tol, max_iter, info) -> SolverResult` (e.g. a closure over `bicgstab` or `fgcr`), the second solve
    to tol |b| / (2 norm_bound |y|) so that |b - M x| <= tol |b| when |D_hat^dag| <= norm_bound; then
    correction passes (the same two solves on the true residual of M) until |b - M x| <= tol |b|.
    `info`: "applications" (D_hat or D_hat^dag applications as reported by the square solver's loop
    counter times `per_loop`, plus the residual checks), "passes", "converged"."""
    b = b.resolve_conj()
    B = b.shape[0]
    x = torch.zeros_like(b)
    r = b.clone()
    rr = _norm2(r)
    tol_t = _tolerance(tol, rr)
    target = _target(b, r, tol_t)
    b2 = _norm2(b)
    loops, checks, passes = 0, 0, 0
    iterations = torch.zeros(B, dtype=torch.long, device=b.device)
    done = rr <= target
    while not bool(done.all()) and passes < max_passes:
        scale = torch.sqrt(torch.where(done, torch.ones_like(rr), rr))
        rhs = _where(done, torch.zeros_like(r), r / _bview(scale, r).to(r.dtype))
        rel = torch.clamp(torch.sqrt(target) / scale, max=0.5)
        rel = torch.where(done, torch.full_like(rel, 0.5), rel)
        i1 = {}
        y = square_solve(op.apply_dagger, rhs, 0.5 * rel, max_iter, i1)
        ny = torch.sqrt(_norm2(y.x))
        nr = torch.sqrt(_norm2(rhs))
        rel2 = 0.5 * rel * nr / (float(norm_bound) * torch.where(ny > 0, ny, torch.ones_like(ny)))
        i2 = {}
        e = square_solve(op.apply, y.x, torch.clamp(rel2, max=0.5), max_iter, i2)
        loops += i1["loop_iterations"] + i2["loop_iterations"]
        checks += i1.get("applications_check", 0) + i2.get("applications_check", 0)
        iterations += y.iterations + e.iterations
        x = x + e.x * _bview(scale, e.x).to(e.x.dtype)
        r = b - op.normal(x)
        checks += 2
        rr = _norm2(r)
        passes += 1
        done = (rr <= target) | ~torch.isfinite(rr)
    if info is not None:
        info.update(loop_iterations=loops, applications_check=checks, passes=passes,
                    converged=(rr <= target) & torch.isfinite(rr))
    return SolverResult(x, iterations, _relative(rr, b2))


# ---- spectrum from the CG coefficients ---------------------------------------------------------------
def cg_spectrum(apply, b, tol=1e-12, max_iter=2000):
    """Plain CG on a hermitian positive A (torch linear algebra, the whole batch until the slowest
    sample converges) recording per sample alpha_k, beta_k and |r_k|^2 (k = 0 .. n). Returns a dict
    with "alpha", "beta" (B, n) float64 on the CPU, "rr" (B, n + 1) relative |r_k|^2 / |b|^2, and
    "iterations" (B,) the first k with |r_k| <= tol |b|. Use `lanczos_ritz` for the Ritz values."""
    B = b.shape[0]
    x = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    rr = _norm2(r)
    b2 = rr.clone()
    target = (tol ** 2) * b2
    alphas, betas, hist = [], [], [rr / b2]
    for _ in range(int(max_iter)):
        Ap = apply(p)
        pAp = _rdot(p, Ap)
        alpha = rr / pAp
        a = _bview(alpha.to(b.dtype), b)
        x.addcmul_(p, a)
        r.addcmul_(Ap, a, value=-1)
        rr_new = _norm2(r)
        beta = rr_new / rr
        p.mul_(_bview(beta.to(b.dtype), p)).add_(r)
        alphas.append(alpha)
        betas.append(beta)
        hist.append(rr_new / b2)
        rr = rr_new
        if len(alphas) % 10 == 0 and bool((rr <= target).all()):
            break
    al = torch.stack(alphas, 1).double().cpu()
    be = torch.stack(betas, 1).double().cpu()
    h = torch.stack(hist, 1).double().cpu()
    reached = h <= tol ** 2
    its = torch.where(reached.any(1), reached.double().argmax(1), torch.full((B,), h.shape[1] - 1, dtype=torch.long))
    return {"alpha": al, "beta": be, "rr": h, "iterations": its, "x": x}


def lanczos_ritz(alpha, beta, m):
    """Ritz values (ascending) of the CG-Lanczos tridiagonal matrix of the first m CG steps of one
    sample: T_kk = 1/alpha_k + beta_{k-1}/alpha_{k-1}, T_{k,k+1} = sqrt(beta_k)/alpha_k. In finite
    precision converged extreme Ritz values reappear as copies ("ghosts"); the extremes are accurate."""
    a = alpha[:m].double()
    bt = beta[:m].double()
    diag = 1.0 / a
    diag[1:] += bt[:-1] / a[:-1]
    off = torch.sqrt(bt[:-1]) / a[:-1]
    T = torch.diag(diag) + torch.diag(off, 1) + torch.diag(off, -1)
    return torch.linalg.eigvalsh(T)
