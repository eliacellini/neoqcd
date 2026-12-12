"""Point-source quark propagators and zero-momentum meson two-point functions, N_f = 2 Wilson.

The pseudoscalar and axial correlators C_PP(tau), C_AP(tau), the cosh effective mass and the
(bare, unimproved) PCAC quark mass, measured on stored configurations by
main/measure_mesons_fermions.py (doc/fermions.md section 5i; tests in test/test_fermions_mesons.py).

Conventions (those of `dirac.py` and doc/fermions.md section 2)
---------------------------------------------------------------
- Operator D = 1 - kappa H (Hasenbusch / Luescher normalisation), gamma matrices of
  `dirac.gamma_matrices` (openQCD chiral basis in D = 4, gamma_5 = diag(1, 1, -1, -1)), quarks
  antiperiodic in time by default (`time_sign` -1 on the t = 0 time links).
- Propagator. S(x; y) = D^-1(x, y) is an (S N) x (S N) matrix for each pair of sites; arrays hold
  it with the sink indices first, prop[b, x, alpha, a, beta, c] = (D^-1)_{(x alpha a), (y beta c)}
  for gauge field b and the point source y. Column (beta, c) is one solve of D psi = delta_y, so a
  source costs S N solves (12 in 4D SU(3)), each batched over the gauge fields. In the standard
  normalisation (D_std = D / (2 kappa)) the propagator is 2 kappa S and every correlator below
  carries a factor (2 kappa)^2, which cancels in the masses.
- Orientation. The code's "x + mu" is the array index n - 1 (`lattice.shift`), so the physical
  coordinate of array index n is x = -n (mod the extent): the plane waves exp(-i p.n) of `dirac.py`
  are exp(i p.x). Correlators are returned as functions of the physical separation
  tau = x_0 - y_0 = (t_y - t) mod T, t and t_y the array times of sink and source. C_PP is even under
  tau -> T - tau and C_AP is odd: with the array time instead, C_AP and the PCAC mass change sign
  (the free-field test pins this).
- Correlators. For two degenerate flavours 1 != 2 and bilinears X_12 = psibar_1 Gamma_X psi_2,
  Y_21 = psibar_2 Gamma_Y psi_1, with P: Gamma = gamma_5 and A_0: Gamma = gamma_0 gamma_5,
      C_XY(tau) = - sum_xvec < X_12(x) Y_21(y) >,       x_0 - y_0 = tau.
  Wick's theorem (one closed quark loop: a factor -1) and gamma_5-hermiticity,
  S(y; x) = gamma_5 S(x; y)^dagger gamma_5, give on each gauge field
      C_XY(tau) = sum_xvec tr[Gamma_X S(x; y) Gamma_Y gamma_5 S(x; y)^dagger gamma_5]
                = sum_xvec tr[(gamma_5 Gamma_X) S (Gamma_Y gamma_5) S^dagger],
  so C_PP = sum_xvec tr[S S^dagger] > 0 on every configuration and
  C_AP = -sum_xvec tr[gamma_0 S S^dagger], real since S S^dagger is hermitian. The overall sign is
  a convention; it cancels in both masses.
- Time boundary. S is antiperiodic in each time argument (S(x + T e_0; y) = -S(x; y)); a meson
  correlator holds one S(x; y) and one S(y; x), so the signs cancel and C(tau + T) = C(tau): the
  meson correlator is periodic (in the transfer-matrix picture antiperiodic fermions give the
  plain thermal trace Tr exp(-T H)). For T large against the inverse gap,
      C_PP(tau) = sum_n |<0|P|n>|^2 / (2 E_n) [exp(-E_n tau) + exp(-E_n (T - tau))],
  up to terms of order exp(-E T); the ground state gives A cosh(m (tau - T/2)) and C_AP the
  matching sinh. The cosh effective mass m_eff(tau), tau = 0 .. T/2 - 1, solves
      C(tau) / C(tau + 1) = cosh(m (tau - T/2)) / cosh(m (tau + 1 - T/2))     (`cosh_effective_mass`).
- PCAC mass. From the axial Ward identity d_mu A_mu = 2 m P summed over the time slice,
      m_PCAC(tau) = d~_0 C_AP(tau) / (2 C_PP(tau)),   d~_0 f(tau) = [f(tau + 1) - f(tau - 1)] / 2,
  the symmetric lattice derivative in the physical time, tau = 1 .. T/2 (`pcac_mass`). Bare,
  unimproved (local currents, c_A = 0; c_sw = 0 anyway) and unrenormalised (Z_A = Z_P = 1): it is
  the bare current quark mass of the local currents, m_PCAC = (Z_P / Z_A) m_R + O(a). At tree level
  it approaches m0 = 1/(2 kappa) - 4 up to O(m0^2) (e.g. 0.157 for m0 = 1/6 on a long free lattice).
- Before the masses, C_PP is symmetrised and C_AP antisymmetrised under tau -> T - tau
  (`symmetrise`): both are exact symmetries of the ensemble average, not of one configuration.
- Local trace: tr S(y; y) at the source (sum over the S N diagonal entries) comes for free; the bare
  condensate per flavour in the standard normalisation is <psibar psi> = -2 kappa tr S(y; y), power
  divergent with Wilson fermions (no subtraction here).

Errors (`jackknife`, `analyse_correlators`): the configurations are single gauge fields of
independent chains, so the errors come from the spread over chains: delete-one jackknife over the
chains for every derived quantity, the sources of a chain averaged first. No Gamma analysis (there
is no time series).
"""

import math
import time

import numpy as np
import torch

from neoqcd.fermions.dirac import WilsonDirac, gamma_matrices
from neoqcd.fermions.fast import HalfLatticeWilson, lean_cg, mixed_precision_cg, to_full, to_half
from neoqcd.fermions.lattice import Geometry
from neoqcd.fermions.solver import _norm2, solve

__all__ = [
    "METHODS",
    "PRECISIONS",
    "CHANNELS",
    "bilinear_gammas",
    "point_source",
    "PointPropagator",
    "meson_correlator",
    "meson_correlators",
    "local_trace",
    "symmetrise",
    "cosh_effective_mass",
    "pcac_mass",
    "jackknife",
    "analyse_correlators",
]

METHODS = ("fast", "reference")
PRECISIONS = ("double", "mixed")
# channel name -> (sink bilinear, source bilinear), names of `bilinear_gammas`
CHANNELS = {"PP": ("P", "P"), "AP": ("A0", "P")}


def bilinear_gammas(D, dtype=torch.complex128, device=None):
    """Spin matrices of the bilinears, in the basis of `dirac.gamma_matrices`:
    {"P": gamma_5, "A0": gamma_0 gamma_5}."""
    gammas, g5 = gamma_matrices(D, dtype=dtype, device=device)
    g0 = gammas[0]
    return {"P": g5, "A0": g0 @ g5}


def point_source(geometry, batch, site, spin, colour, dtype=torch.complex128, device=None):
    """Full-lattice field (batch, lattice, S, N) equal to 1 at (site, spin, colour), 0 elsewhere."""
    b = torch.zeros(geometry.wilson_shape(batch), dtype=dtype, device=device)
    b[(slice(None),) + tuple(int(s) for s in site) + (int(spin), int(colour))] = 1.0
    return b


def _check_site(geometry, site):
    site = tuple(int(s) for s in site)
    if len(site) != geometry.D:
        raise ValueError(f"a site needs {geometry.D} coordinates, got {site}")
    return tuple(s % n for s, n in zip(site, geometry.lattice))


class PointPropagator:
    """Point-source propagators S(x; y) = D^-1(x, y) on a batch of gauge fields.

    Args:
        U: links (B, D, lattice, N, N), complex128; every batch entry is an independent gauge field.
        kappa: float or (B,) tensor.
        geometry: `Geometry` (inferred from U if omitted); even extents (even-odd solves).
        time_sign: -1 antiperiodic (default) or +1 periodic quarks in time.
        method: "fast" (default): `fast.HalfLatticeWilson` (or the fused hop of `fused.py` with
            `kernel` "auto", "cuda" or "cpu"), CG on the even-odd normal equation
            D_hat^dagger D_hat x_e = D_hat^dagger (b_e + kappa H_eo b_o) with `lean_cg` (precision
            "double") or `mixed_precision_cg` ("mixed": complex64 inner solves, complex128
            residuals), both with freeze=True so that each gauge field's solution does not depend on
            the others of the batch; "reference": `solver.solve` on `EvenOddWilsonDirac` (cgne, the
            ground truth of the tests).
        tol: relative residual of the CG on the normal equation (the true residual of D x = b,
            recomputed after every solve, is reported; it is larger by up to the condition number
            of D_hat).
        residual_limit: a solve whose true relative residual |b - D x| / |b| is above this, or not
            finite, raises RuntimeError (a propagator that did not converge is not a measurement).
    `stats` accumulates "solves" (batched solves), "iterations" (sum over solves of the largest
    per-field CG count), "loop_iterations" (operator applications of the fast solvers) and "seconds".
    """

    def __init__(self, U, kappa, geometry=None, time_sign=-1.0, method="fast", precision="double", kernel="fast",
                 tol=1e-10, max_iter=20000, check_every=10, inner_tol=1e-6, max_outer=30, colour_product="auto",
                 residual_limit=1e-6):
        if geometry is None:
            D = U.shape[1]
            geometry = Geometry(D, U.shape[2], U.shape[3] if D > 1 else 1, U.shape[-1])
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {method!r}")
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
        if U.dtype != torch.complex128:
            raise TypeError(f"PointPropagator needs complex128 links, got {U.dtype}")
        if method == "reference" and (precision != "double" or kernel != "fast"):
            raise ValueError("method 'reference' runs in double precision with the torch operator only "
                             "(precision='double', kernel='fast')")
        self.geometry = geometry
        self.U = U
        self.time_sign = float(time_sign)
        self.method = method
        self.precision = precision
        self.kernel = kernel
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.check_every = int(check_every)
        self.inner_tol = float(inner_tol)
        self.max_outer = int(max_outer)
        self.residual_limit = float(residual_limit)
        if method == "reference":
            self._eo = WilsonDirac(U, kappa, geometry, self.time_sign).even_odd()
            self.kappa = self._eo.kappa
        else:
            if kernel == "fast":
                op = HalfLatticeWilson(U, kappa, geometry, self.time_sign, colour_product=colour_product)
            else:
                from neoqcd.fermions.fused import FusedHalfLatticeWilson
                op = FusedHalfLatticeWilson(U, kappa, geometry, self.time_sign, colour_product=colour_product,
                                            kernel=kernel)
            self._op = op
            self._low = op.to(torch.complex64) if precision == "mixed" else None
            self.kappa = op.kappa
        self.stats = {"solves": 0, "iterations": 0, "loop_iterations": 0, "seconds": 0.0}

    @property
    def resolved_kernel(self):
        """The hop actually used: "reference", "fast" or the fused kernel's resolved name."""
        if self.method == "reference":
            return "reference"
        return getattr(self._op, "kernel", "fast")

    def _solve_fast(self, b):
        op, geo = self._op, self.geometry
        b_e, b_o = to_half(b, geo, 0), to_half(b, geo, 1)
        rhs = op.prepare_rhs_half(b_e, b_o)  # b_e + kappa H_eo b_o
        nrhs = op.apply_dagger(rhs)
        info = {}
        if self.precision == "double":
            res = lean_cg(op.normal, nrhs, tol=self.tol, max_iter=self.max_iter, check_every=self.check_every,
                          info=info, freeze=True)
        else:
            res = mixed_precision_cg(op, self._low, nrhs, tol=self.tol, inner_tol=self.inner_tol,
                                     max_outer=self.max_outer, max_iter=self.max_iter,
                                     check_every=self.check_every, info=info, freeze=True)
        x_e = res.x
        x_o = op.reconstruct_odd(x_e, b_o)  # b_o + kappa H_oe x_e
        # true residual of the full system: (D x)_e = x_e - kappa H_eo x_o, (D x)_o = x_o - kappa H_oe x_e
        k = self.kappa.to(b.real.dtype).view(-1, 1, 1, 1)
        r_e = b_e - x_e + k * op.hop(x_o, 0)
        r_o = b_o - x_o + k * op.hop(x_e, 1)
        b2 = _norm2(b)
        residual = torch.sqrt((_norm2(r_e) + _norm2(r_o)) / torch.where(b2 > 0, b2, torch.ones_like(b2)))
        self.stats["loop_iterations"] += int(info.get("loop_iterations", 0))
        return to_full(x_e, geo, 0, odd=x_o), residual, res.iterations

    def solve(self, b):
        """Solve D x = b for a full-lattice b (B, lattice, S, N): returns (x, residual (B,), iterations (B,))."""
        t0 = time.perf_counter()
        if self.method == "reference":
            res = solve(self._eo, b, method="cgne", tol=self.tol, max_iter=self.max_iter)
            x, residual, iterations = res.x, res.residual, res.iterations
        else:
            x, residual, iterations = self._solve_fast(b)
        bad = ~torch.isfinite(residual) | (residual > self.residual_limit)
        if bool(bad.any()):
            raise RuntimeError(f"propagator solve not converged: true relative residuals "
                               f"{residual.tolist()} (limit {self.residual_limit:g}, CG tol {self.tol:g}, "
                               f"max_iter {self.max_iter})")
        self.stats["solves"] += 1
        self.stats["iterations"] += int(iterations.max().item())
        self.stats["seconds"] += time.perf_counter() - t0
        return x, residual, iterations

    def propagator(self, site):
        """S(x; y) for the point source y = `site` (array coordinates (t, x_1, ...)).

        Returns (prop, info): prop of shape (B, lattice, S, N, S, N) (sink spin, sink colour, source
        spin, source colour), info {"residual": (S N, B), "iterations": (S N, B)} in the order of the
        source components (spin major)."""
        geo = self.geometry
        site = _check_site(geo, site)
        B = self.U.shape[0]
        S, N = geo.spin, geo.N
        prop = torch.empty((B,) + geo.lattice + (S, N, S, N), dtype=self.U.dtype, device=self.U.device)
        residuals, iterations = [], []
        for s in range(S):
            for c in range(N):
                b = point_source(geo, B, site, s, c, dtype=self.U.dtype, device=self.U.device)
                x, residual, it = self.solve(b)
                prop[..., s, c] = x
                residuals.append(residual)
                iterations.append(it)
        return prop, {"residual": torch.stack(residuals), "iterations": torch.stack(iterations)}


# ---- contractions --------------------------------------------------------------------------------
def meson_correlator(prop, source_site, gamma_sink, gamma_source):
    """C(tau) = sum_xvec tr[Gamma_sink S(x; y) Gamma_source gamma_5 S(x; y)^dagger gamma_5] (module doc).

    prop: (B, lattice, S, N, S, N) from `PointPropagator.propagator` for the source `source_site`;
    gamma_sink, gamma_source: (S, S) spin matrices (`bilinear_gammas`). Returns a complex (B, T)
    tensor indexed by the physical separation tau = (t_y - t) mod T."""
    B, T = prop.shape[0], prop.shape[1]
    S, N = prop.shape[-2], prop.shape[-1]
    D = prop.dim() - 5
    g5 = gamma_matrices(D, dtype=prop.dtype, device=prop.device)[1]
    G1 = g5 @ gamma_sink.to(prop)  # gamma_5 Gamma_sink
    G2 = gamma_source.to(prop) @ g5  # Gamma_source gamma_5
    per_t = torch.empty((B, T), dtype=prop.dtype, device=prop.device)
    #    \       /     quark lines from the source to the sink and back:
    #     >~~~~~<      tr[G1 S G2 S^dagger], one gauge field at a time
    #    /       \     (keeps the temporaries at one field's propagator)
    for b in range(B):
        M = prop[b].reshape((T, -1, S, N, S, N))
        A = torch.einsum("ij,txjakc,kl->txialc", G1, M, G2)
        per_t[b] = (A * M.conj()).sum(dim=(1, 2, 3, 4, 5))
    t_y = int(source_site[0]) % T
    order = torch.remainder(t_y - torch.arange(T), T).to(prop.device)
    return per_t.index_select(1, order)


def meson_correlators(prop, source_site, channels=("PP", "AP")):
    """{channel: real (B, T) float64 tensor} for the names of CHANNELS, plus "imag": the largest
    |Im C| / max |C| over the channels (zero up to rounding: both correlators are real per field)."""
    D = prop.dim() - 5
    gam = bilinear_gammas(D, dtype=prop.dtype, device=prop.device)
    out, imag = {}, 0.0
    for name in channels:
        sink, source = CHANNELS[name]
        c = meson_correlator(prop, source_site, gam[sink], gam[source])
        scale = float(c.abs().max().item())
        if scale > 0:
            imag = max(imag, float(c.imag.abs().max().item()) / scale)
        out[name] = c.real.clone()
    out["imag"] = imag
    return out


def local_trace(prop, source_site):
    """tr S(y; y) at the source (trace over spin and colour), complex (B,)."""
    B = prop.shape[0]
    S, N = prop.shape[-2], prop.shape[-1]
    at = prop[(slice(None),) + tuple(int(s) for s in source_site)].reshape(B, S, N, S, N)
    return torch.einsum("biaia->b", at)


# ---- analysis (numpy) ----------------------------------------------------------------------------
def symmetrise(c, odd=False):
    """(c(tau) + c(T - tau)) / 2 (odd: (c(tau) - c(T - tau)) / 2) along the last axis, tau mod T."""
    c = np.asarray(c, dtype=np.float64)
    T = c.shape[-1]
    refl = c[..., (-np.arange(T)) % T]
    return 0.5 * (c - refl) if odd else 0.5 * (c + refl)


def _logcosh(x):
    a = np.abs(x)
    return a + np.log1p(np.exp(-2.0 * a)) - math.log(2.0)


def cosh_effective_mass(c, n_iter=80):
    """m_eff(tau), tau = 0 .. T/2 - 1, from c(tau) / c(tau + 1) = cosh(m (tau - T/2)) / cosh(m (tau + 1 - T/2)).

    Along the last axis of c (length T, even). With u = T/2 - tau >= 1 the right-hand side is
    f(m) = logcosh(m u) - logcosh(m (u - 1)) in logs, increasing in m with m - log 2 <= f(m) <= m, so
    the root lies in [log r, log r + log 2] (r = c(tau) / c(tau + 1)) and bisection finds it to
    rounding; nan where r <= 1 or is not finite (no cosh solution)."""
    c = np.asarray(c, dtype=np.float64)
    T = c.shape[-1]
    if T % 2:
        raise ValueError(f"the cosh effective mass needs an even time extent, got {T}")
    h = T // 2
    with np.errstate(divide="ignore", invalid="ignore"):
        logr = np.log(c[..., :h] / c[..., 1:h + 1])
    ok = np.isfinite(logr) & (logr > 0)
    logr = np.where(ok, logr, 1.0)
    u = (h - np.arange(h)).astype(np.float64)
    lo, hi = logr.copy(), logr + math.log(2.0)
    for _ in range(int(n_iter)):
        mid = 0.5 * (lo + hi)
        below = _logcosh(mid * u) - _logcosh(mid * (u - 1.0)) < logr
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return np.where(ok, 0.5 * (lo + hi), np.nan)


def pcac_mass(c_ap, c_pp):
    """m_PCAC(tau) = [c_ap(tau + 1) - c_ap(tau - 1)] / (4 c_pp(tau)), tau = 1 .. T/2 (indices mod T)."""
    c_ap = np.asarray(c_ap, dtype=np.float64)
    c_pp = np.asarray(c_pp, dtype=np.float64)
    T = c_pp.shape[-1]
    tau = np.arange(1, T // 2 + 1)
    return (c_ap[..., (tau + 1) % T] - c_ap[..., tau - 1]) / (4.0 * c_pp[..., tau])


def jackknife(fn, *samples):
    """Delete-one jackknife over the first axis (independent samples, here chains) of every array.

    fn maps the sample means (first axis removed) to an array. Returns (fn at the full means, error);
    a nan in any delete-one value gives a nan error."""
    samples = [np.asarray(s, dtype=np.float64) for s in samples]
    n = samples[0].shape[0]
    if n < 2 or any(s.shape[0] != n for s in samples):
        raise ValueError("the jackknife needs at least two samples, the same number in every array")
    totals = [s.sum(axis=0) for s in samples]
    value = np.asarray(fn(*[t / n for t in totals]), dtype=np.float64)
    jk = np.stack([np.asarray(fn(*[(t - s[i]) / (n - 1) for t, s in zip(totals, samples)]), dtype=np.float64)
                   for i in range(n)])
    err = np.sqrt((n - 1) / n * ((jk - jk.mean(axis=0)) ** 2).sum(axis=0))
    return value, err


def _listify(a):
    a = np.asarray(a, dtype=np.float64)
    return [None if not np.isfinite(v) else float(v) for v in a.reshape(-1)] if a.ndim else (
        None if not np.isfinite(a) else float(a))


def _window(fn, lo, hi, offset):
    """The mean of fn(...)[tau] over tau = lo .. hi (inclusive), fn indexed from tau = offset."""
    return lambda *a: np.mean(fn(*a)[..., lo - offset:hi - offset + 1], axis=-1)


def analyse_correlators(pp, ap, trace=None, meff_window=None, pcac_window=None):
    """Statistics of C_PP and C_AP measured on independent chains (module doc, "Errors").

    pp, ap: (n_chains, n_sources, T) in the physical time tau of the source; trace: optional
    (n_chains, n_sources) real parts of tr S(y; y). Windows (inclusive tau ranges) for the averaged
    masses: m_eff over meff_window (default T/4 .. T/2 - 1), m_PCAC over pcac_window (default
    T/4 .. T/2). Returns a JSON-ready dict: correlators (raw means and errors), m_eff(tau),
    m_PCAC(tau), window averages, the reflection checks (C_PP(tau) - C_PP(T - tau) and
    C_AP(tau) + C_AP(T - tau) per tau, in units of their errors), the source-group check (sources
    split into a first and a second half, paired by chain) and the smallest C_PP value."""
    pp = np.asarray(pp, dtype=np.float64)
    ap = np.asarray(ap, dtype=np.float64)
    n_chains, n_src, T = pp.shape
    h = T // 2
    meff_window = (max(T // 4, 0), h - 1) if meff_window is None else tuple(int(v) for v in meff_window)
    pcac_window = (max(T // 4, 1), h) if pcac_window is None else tuple(int(v) for v in pcac_window)
    if not (0 <= meff_window[0] <= meff_window[1] <= h - 1):
        raise ValueError(f"m_eff window {meff_window} outside 0 .. {h - 1}")
    if not (1 <= pcac_window[0] <= pcac_window[1] <= h):
        raise ValueError(f"m_PCAC window {pcac_window} outside 1 .. {h}")

    def meff(p):
        return cosh_effective_mass(symmetrise(p))

    def mpcac(a, p):
        return pcac_mass(symmetrise(a, odd=True), symmetrise(p))

    pp_c, ap_c = pp.mean(axis=1), ap.mean(axis=1)
    out = {"chains": n_chains, "sources_per_chain": n_src, "T": T,
           "meff_window": list(meff_window), "pcac_window": list(pcac_window)}
    for name, c in (("C_PP", pp_c), ("C_AP", ap_c)):
        v, e = jackknife(lambda x: x, c)
        out[name] = {"mean": _listify(v), "err": _listify(e)}
    v, e = jackknife(meff, pp_c)
    out["m_eff"] = {"tau": list(range(h)), "value": _listify(v), "err": _listify(e)}
    v, e = jackknife(mpcac, ap_c, pp_c)
    out["m_pcac"] = {"tau": list(range(1, h + 1)), "value": _listify(v), "err": _listify(e)}
    w_meff = _window(meff, meff_window[0], meff_window[1], 0)
    w_pcac = _window(mpcac, pcac_window[0], pcac_window[1], 1)
    v, e = jackknife(w_meff, pp_c)
    out["m_eff_window"] = {"value": _listify(v), "err": _listify(e)}
    v, e = jackknife(w_pcac, ap_c, pp_c)
    out["m_pcac_window"] = {"value": _listify(v), "err": _listify(e)}

    # reflection: C_PP(tau) - C_PP(T - tau) and C_AP(tau) + C_AP(T - tau), tau = 1 .. T/2 - 1
    tau = np.arange(1, h)
    refl = {}
    for name, c, sign in (("PP_even", pp_c, -1.0), ("AP_odd", ap_c, 1.0)):
        d = c[:, tau] + sign * c[:, T - tau]
        v, e = jackknife(lambda x: x, d)
        scale = np.abs(c[:, tau]).mean(axis=0)
        pull = np.where(e > 0, v / np.where(e > 0, e, 1.0), 0.0)
        refl[name] = {"tau": tau.tolist(), "diff": _listify(v), "err": _listify(e),
                      "relative": _listify(v / scale), "pull": _listify(pull),
                      "max_abs_pull": float(np.max(np.abs(pull))) if pull.size else 0.0}
    out["reflection"] = refl

    # source groups: first half of the sources against the second half, paired by chain
    if n_src >= 2:
        g = n_src // 2
        p1, p2 = pp[:, :g].mean(axis=1), pp[:, g:].mean(axis=1)
        a1, a2 = ap[:, :g].mean(axis=1), ap[:, g:].mean(axis=1)
        v, e = jackknife(lambda x, y: (x - y) / (0.5 * (x + y)), p1[:, :h + 1], p2[:, :h + 1])
        pull = np.where(e > 0, v / np.where(e > 0, e, 1.0), 0.0)
        groups = {"sources": [list(range(g)), list(range(g, n_src))],
                  "C_PP_rel_diff": {"tau": list(range(h + 1)), "value": _listify(v), "err": _listify(e),
                                    "pull": _listify(pull), "max_abs_pull": float(np.max(np.abs(pull)))}}
        for name, f, args in (("m_eff_window", lambda x, y: w_meff(x) - w_meff(y), (p1, p2)),
                              ("m_pcac_window", lambda a, b, x, y: w_pcac(a, x) - w_pcac(b, y), (a1, a2, p1, p2))):
            v, e = jackknife(f, *args)
            groups[name + "_diff"] = {"value": _listify(v), "err": _listify(e)}
        for k, (pg, ag) in enumerate(((p1, a1), (p2, a2))):
            v, e = jackknife(w_meff, pg)
            groups[f"group{k}_m_eff_window"] = {"value": _listify(v), "err": _listify(e)}
            v, e = jackknife(w_pcac, ag, pg)
            groups[f"group{k}_m_pcac_window"] = {"value": _listify(v), "err": _listify(e)}
        out["source_groups"] = groups
    out["C_PP_min"] = float(pp.min())
    if trace is not None:
        tr = np.asarray(trace, dtype=np.float64).mean(axis=1)
        v, e = jackknife(lambda x: x, tr)
        out["trace_S_yy"] = {"value": _listify(v), "err": _listify(e)}
    return out
