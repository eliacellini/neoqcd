"""Exact tests of the 4D rooted staggered RHMC (N_f = 2) against dense linear algebra and against the
exact-determinant reference HMC of job/debug_rhmc_validation_fermions.sh (doc/fermions.md 5g).

On 4^4 the even-site operator M_ee = m^2 + K_eo K_eo^dagger is 384 x 384: it is built densely by
applying the RHMC term's own operator to the unit vectors (`staggered_dense_matrix`) and diagonalised
in float64. The RHMC term is built as in the validation runs: the job's `rhmc_hamiltonian`, i.e.
main_hmc.build_hamiltonian with --staggered-flavours 2, beta 5.2, 3 gauge substeps and the default
approximations and tolerances. The reference objects (`ExactDetTerm`, `dense_M`,
`exact_observables`, the exact HMC's Hamiltonian) are the job's own Python code, extracted from the
heredoc of the job script, so the reference is tested as it ran.

Checks, at am = 0.05 and (control) am = 0.1:
  A. spectrum inside [m^2, m^2 + D^2]; the code's dense M equals the reference's dense_M;
     S_pf = phi^dagger r_S(M) phi from `action` against the dense phi^dagger M^-1/2 phi;
     sum_i log(r_S(lambda_i) lambda_i^1/2) within the bound b of `approximation_info`;
     max_i |r_H^2 r_S - 1|; the reference's Cholesky log det against sum log lambda.
  B. the heat-bath map R_H (refresh's multishift solve and partial-fraction sum applied to the
     unit vectors e_j) against M^1/4, R_H^2 and R_H R_H^dagger against M^1/2, and
     R_H R_H^dagger R_S = 1 (R_S: the same path with r_S), i.e. the heat bath draws phi with the
     covariance r_S(M)^-1 that the Metropolis action assumes; then the refresh of the driver term:
     phi = R_H eta, S_pf = |eta|^2 at the refresh links, and the moments of eta (density
     pi^-n exp(-eta^dagger eta): <|eta|^2> = 1, <eta^2> = 0, <|eta|^4> = 2, zero on odd sites).
  C. the force averaged over the noise: sum_j F(phi_j = R_H e_j) against the force of
     -1/2 log det M_ee (`ExactDetTerm.force`), with the MD force function r_F and with r_S.
  D. the reference: ExactDetTerm.action against -1/2 sum log lambda; ExactDetTerm.force against the
     exact directional derivative -Re tr(K^dagger M^-1 dK) and a 4th-order finite difference; the
     gauge action, beta, gauge substeps, boundary phase, mass and exponent of the two Hamiltonians;
     forward / momentum flip / forward reversibility of the exact HMC (8 Omelyan steps); one RHMC
     trajectory (HMC.trajectory, the driver's path) whose dH and new links are recomputed from the
     replayed draws with dense M^-1/2.

Fields: a Haar-random (hot) field and two short-thermalised ones (20 quenched HMC trajectories at
beta 5.2 from a cold start, then two trajectories of the exact HMC at am = 0.05), fixed seeds.
SpectrumActionTest and ReferenceTest: 4^4 on the CPU. HeatbathForceSmallTest: B and C on 2^3 x 4
(the rational approximations depend only on D and m, so they are the same as on 4^4). HeatbathForceTest:
B and C on 4^4 (384 right-hand sides per solve), on CUDA if available, on the CPU only with
NEOQCD_SLOW=1; two of the six (field, mass) pairs, all six with NEOQCD_SLOW=1.
SavedLinksTest: NEOQCD_RHMC_EXACT_LINKS="<links.pt> ..." (as saved by the validation job, shape
(B, 4, 4, 4, 4, 4, 3, 3)) runs A-D on NEOQCD_RHMC_EXACT_PER_FILE (default 2) fields of each file and
two hot fields, at both masses, on CUDA if available, with the validation's step numbers, and prints
every number. Prints of the other classes behind NEOQCD_TEST_VERBOSE.
"""

import importlib.util
import math
import os
import sys
import tempfile
import time
import traceback
import unittest
from argparse import Namespace
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
JOB = ROOT / "job" / "debug_rhmc_validation_fermions.sh"
for _sub in ("src", "main"):  # the job's module imports main_hmc from main/
    if str(ROOT / _sub) not in sys.path:
        sys.path.insert(0, str(ROOT / _sub))

from neoqcd.fermions import rhmc as R  # noqa: E402
from neoqcd.fermions._gauge import SUN_dagger, SUN_haar, SUN_identity, SUN_mul, mean_plaquette, plaquette_fields  # noqa: E402
from neoqcd.fermions.algebra import expi, random_algebra, trace_product, unitarize  # noqa: E402
from neoqcd.fermions.exact import _site_tables  # noqa: E402
from neoqcd.fermions.hmc import HMC, WilsonGaugeHamiltonian, link_sum, random_momenta  # noqa: E402
from neoqcd.fermions.lattice import Geometry  # noqa: E402
from neoqcd.fermions.staggered import StaggeredDirac, staggered_dense_matrix  # noqa: E402
from neoqcd.fermions.staggered_exact import assemble_staggered_even_odd, assemble_staggered_hopping  # noqa: E402

G44 = Geometry(4, 4, 4, 3)  # 4^4 SU(3): M_ee is 384 x 384
G24 = Geometry(4, 4, 2, 3)  # 2^3 x 4: 48 x 48, same rational approximations
C = torch.complex128
BETA = 5.2
N_GAUGE = 3
MASSES = (0.05, 0.1)
N_STEPS_RHMC = {0.05: 16, 0.1: 12}  # the validation runs (tau = 1, Omelyan)
N_STEPS_EXACT = 8
HALF = Fraction(1, 2)

VERBOSE = bool(os.environ.get("NEOQCD_TEST_VERBOSE"))
SLOW = bool(os.environ.get("NEOQCD_SLOW"))
SAVED = os.environ.get("NEOQCD_RHMC_EXACT_LINKS", "").replace(",", " ").split()
PER_FILE = int(os.environ.get("NEOQCD_RHMC_EXACT_PER_FILE", "2"))
CUDA = torch.cuda.is_available()


def say(msg, always=False):
    if VERBOSE or always:
        print("\n" + msg, flush=True)


# ---- the reference: the validation job's own Python module ---------------------------------
_REFERENCE = {}


def reference():
    """The Python program of job/debug_rhmc_validation_fermions.sh (its heredoc), imported as a
    module: ExactDetTerm, dense_M, exact_observables, rhmc_hamiltonian, and the HMC classes it uses."""
    if "module" not in _REFERENCE:
        text = JOB.read_text(encoding="utf-8")
        head = "cat > \"$PY\" <<'PYEOF'\n"
        start = text.index(head) + len(head)
        end = text.index("\nPYEOF\n", start)
        tmp = tempfile.TemporaryDirectory(prefix="rhmc_exact4d_")
        path = Path(tmp.name) / "validate_rhmc_reference.py"
        path.write_text(text[start:end] + "\n", encoding="utf-8")
        spec = importlib.util.spec_from_file_location("validate_rhmc_reference", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _REFERENCE.update(module=module, tmp=tmp)
    return _REFERENCE["module"]


def driver_rhmc(mass, geo=G44):
    """(RootedStaggeredHamiltonian, its fermion term) as the validation job builds them (main_hmc
    options of its rhmc4 part with every approximation option at its default)."""
    args = Namespace(mass=float(mass), beta=BETA, flavours=2, n_gauge=N_GAUGE, solver_tol=1e-10, action_tol=None,
                     max_iter=5000, n_pf=None, action_approx_tol=None, force_approx_tol=None, action_degree=None,
                     heatbath_degree=None, force_degree=None, margin=None)
    return reference().rhmc_hamiltonian(args, geo)


def exact_hamiltonian(mass, geo=G44):
    """The reference HMC's Hamiltonian, as in the job's part exact4: -1/2 log det M_ee outside, gauge inside."""
    ref = reference()
    return ref.Hamiltonian([([ref.ExactDetTerm(mass, geo, HALF)], 1), ([ref.WilsonGaugeAction(BETA, geo)], N_GAUGE)])


# ---- dense helpers ----------------------------------------------------------------------------
class Report:
    """Named numbers of one case: checked rows (value <= or >= a limit; NaN fails) and information
    rows. `text` lists them all, `failures` the failed checks."""

    def __init__(self, label):
        self.label = label
        self.rows = []

    def le(self, name, value, limit):
        value = float(value)
        self.rows.append((name, value, "<=", float(limit), value <= float(limit)))

    def ge(self, name, value, limit):
        value = float(value)
        self.rows.append((name, value, ">=", float(limit), value >= float(limit)))

    def info(self, name, value):
        self.rows.append((name, value, "", None, True))

    def error(self, where):
        """Record the exception being handled as a failed row (the other cases still run)."""
        self.rows.append((f"exception in {where}", float("nan"), "<=", 0.0, False))
        self.info("traceback", traceback.format_exc())

    def text(self):
        out = [f"--- {self.label}"]
        for name, value, op, limit, ok in self.rows:
            if op:
                out.append(f"  {'ok  ' if ok else 'FAIL'} {name}: {value:.3e} ({op} {limit:.1e})")
            else:
                out.append(f"       {name}: {value if isinstance(value, str) else f'{float(value):.6g}'}")
        return "\n".join(out)

    def failures(self):
        return [f"{self.label}: {name} = {value:.3e}, limit {op} {limit:.1e}"
                for name, value, op, limit, ok in self.rows if op and not ok]


def even_index(geo, device):
    """Flat indices site * N + colour of the even components, in the order of staggered_dense_matrix."""
    eo = StaggeredDirac(SUN_identity(geo.link_shape(1)[:-1], dtype=C, device=device), 1.0, geo).even_odd()
    sites = eo.support.reshape(-1).nonzero().squeeze(-1)
    return (sites[:, None] * geo.N + torch.arange(geo.N, device=device)[None, :]).reshape(-1)


def to_dense(fields, index):
    """(B, lattice, N) even-site fields as (B, n) vectors."""
    return fields.reshape(fields.shape[0], -1)[:, index]


def unit_fields(geo, index, device):
    """The n unit vectors e_j of the even components as a batch of n fields."""
    n = index.numel()
    E = torch.zeros((n, geo.volume * geo.N), dtype=C, device=device)
    E[torch.arange(n, device=device), index] = 1.0
    return E.reshape((n,) + geo.lattice + (geo.N,))


def matrix_function(V, values):
    """V diag(values) V^dagger."""
    return (V * values.to(V.dtype)[None, :]) @ V.conj().transpose(-1, -2)


def _coefficients(approx, device):
    a = torch.tensor(np.array(approx.residues, dtype=np.float64), device=device)
    b = torch.tensor(np.array(approx.shifts, dtype=np.float64), device=device)
    return float(approx.constant), a, b


def rational_values(approx, lam):
    """r(lambda) = a_0 + sum_k a_k / (lambda + b_k), float64."""
    a0, a, b = _coefficients(approx, lam.device)
    return a0 + (a[None, :] / (lam[:, None] + b[None, :])).sum(1)


def rational_derivative(approx, lam):
    _, a, b = _coefficients(approx, lam.device)
    return -(a[None, :] / (lam[:, None] + b[None, :]) ** 2).sum(1)


def rel_fro(A, B):
    return float((A - B).norm() / B.norm())


def spectrum(fermion, U, geo):
    """(M, lambda, V): the dense M_ee of the term's own operator at the single field U, and its eigensystem."""
    M = staggered_dense_matrix(fermion.operator(U), geo, batch_index=0)
    lam, V = torch.linalg.eigh(M)
    return M, lam, V


def rational_map(fermion, U, eta, approx, tol, where):
    """r(M_ee) eta through the term's own multishift solve and partial-fraction sum. With the heat-bath
    function at action_solver_tol this is RootedStaggeredPseudofermion.refresh without the draw."""
    op = fermion.operator(U)
    res = fermion._solve(op, eta, approx, tol, where)
    return op.even(R._rational_sum(approx, eta, res.x))


def det_directional_derivative(U, X, mass, geo):
    """d/dt S_det(exp(i t X) U) at t = 0 for S_det = -1/2 log det M_ee, exactly: M = m^2 + K K^dagger with
    K = K_eo linear in the links, dK = K_eo(i X U), dM = dK K^dagger + K dK^dagger, so
    dS_det = -1/2 tr(M^-1 dM) = -Re tr(K^dagger M^-1 dK). Shape (B,)."""
    _, _, par = _site_tables(geo, U.device)
    even = (par == 0).nonzero().squeeze(-1)
    odd = (par == 1).nonzero().squeeze(-1)
    K = assemble_staggered_hopping(U, geo, even, odd)
    dK = assemble_staggered_hopping(1j * SUN_mul(X, U), geo, even, odd)
    eye = torch.eye(K.shape[-1], dtype=C, device=U.device)
    M = float(mass) ** 2 * eye + K @ K.conj().transpose(-1, -2)
    return -(K.conj() * torch.linalg.solve(M, dK)).sum((-2, -1)).real


# ---- checks ------------------------------------------------------------------------------------
def check_action(rep, fermion, U, mass, geo, spec, gen):
    """A (module docstring)."""
    ref = reference()
    M, lam, V = spec
    m2, dev = float(mass) ** 2, U.device
    lo, hi = fermion.spectral_bounds
    rep.info("A lambda_min, lambda_max", f"{lam.min().item():.6g}, {lam.max().item():.6g} (approximation "
             f"interval [{lo:.6g}, {hi:.6g}])")
    rep.ge("A lambda_min - m^2", lam.min() - m2, -1e-12)
    rep.le("A lambda_max - (m^2 + D^2)", lam.max() - m2 - geo.D ** 2, 0.0)
    scale = M.abs().max()
    rep.le("A max |M - dense_M of the reference| / max |M|", (M - ref.dense_M(U, mass, geo)[0]).abs().max() / scale,
           1e-13)
    rep.le("A max |M - assemble_staggered_even_odd| / max |M|",
           (M - assemble_staggered_even_odd(U, mass, geo)[0]).abs().max() / scale, 1e-13)
    index = even_index(geo, dev)
    phi = fermion.operator(U).even(torch.randn(geo.staggered_shape(8), generator=gen, dtype=C, device=dev))
    w = V.conj().transpose(0, 1) @ to_dense(phi, index).transpose(0, 1)
    dense = (w.abs() ** 2 * lam.rsqrt()[:, None]).sum(0)
    fermion.phi = [phi]
    S = fermion.action(U)
    rep.le("A max |S_pf(r_S) - phi^dag M^-1/2 phi| / S (8 Gaussian phi)", ((S - dense).abs() / dense).max(), 1e-10)
    S_F = fermion.action(U, "force")
    rep.le("A max |S_F(r_F) - phi^dag M^-1/2 phi| / S", ((S_F - dense).abs() / dense).max(),
           fermion.force_approx.error + 1e-9)
    a, h, f = fermion.action_approx, fermion.heatbath_approx, fermion.force_approx
    rS, rH, rF = (rational_values(x, lam) for x in (a, h, f))
    bound = fermion.approximation_info()["log_weight_error_bound"]
    rep.le("A |sum_i log(r_S(lam_i) lam_i^1/2)| (bound b + rounding)", (torch.log(rS) + 0.5 * torch.log(lam)).sum().abs(),
           bound + lam.numel() * a.rounding)
    rep.le("A max_i |r_S(lam_i) lam_i^1/2 - 1|", (rS * lam.sqrt() - 1).abs().max(), a.error + a.rounding)
    rep.le("A max_i |r_H(lam_i)^2 r_S(lam_i) - 1|", (rH ** 2 * rS - 1).abs().max(),
           2 * (h.error + h.rounding) + a.error + a.rounding)
    rep.le("A max_i |r_F(lam_i) lam_i^1/2 - 1|", (rF * lam.sqrt() - 1).abs().max(), f.error + f.rounding)
    ld = ref.exact_observables(U, mass, geo)[0][0]
    rep.le("A |log det M (reference Cholesky) - sum_i log lam_i|", (ld - torch.log(lam).sum()).abs(), 1e-9)


def check_heatbath(rep, fermion, U, geo, spec, gen, n_draws=64, tight=False):
    """B (module docstring). Returns the fields R_H e_j (batch n) for check_force."""
    M, lam, V = spec
    dev = U.device
    index = even_index(geo, dev)
    n = index.numel()
    E = unit_fields(geo, index, dev)
    Phi = rational_map(fermion, U, E, fermion.heatbath_approx, fermion.action_solver_tol, "heat bath on e_j")
    R_H = to_dense(Phi, index).transpose(0, 1)  # column j = r_H(M) e_j
    R_S = to_dense(rational_map(fermion, U, E, fermion.action_approx, fermion.action_solver_tol, "r_S on e_j"),
                   index).transpose(0, 1)
    M14, M12 = matrix_function(V, lam ** 0.25), matrix_function(V, lam.sqrt())
    rep.le("B |R_H - R_H^dag| / |R_H|", rel_fro(R_H.conj().transpose(0, 1), R_H), 1e-10)
    rep.le("B |R_H - M^1/4| / |M^1/4|", rel_fro(R_H, M14), 1e-10)
    rep.le("B |R_H^2 - M^1/2| / |M^1/2|", rel_fro(R_H @ R_H, M12), 1e-10)
    rep.le("B |R_H R_H^dag - M^1/2| / |M^1/2|", rel_fro(R_H @ R_H.conj().transpose(0, 1), M12), 1e-10)
    rep.le("B |R_S - M^-1/2| / |M^-1/2|", rel_fro(R_S, matrix_function(V, lam.rsqrt())), 1e-10)
    rep.le("B |R_H R_H^dag R_S - 1| / |1| (heat-bath covariance times the Metropolis r_S)",
           rel_fro(R_H @ R_H.conj().transpose(0, 1) @ R_S, torch.eye(n, dtype=C, device=dev)), 1e-10)
    rH = matrix_function(V, rational_values(fermion.heatbath_approx, lam))
    rep.info("B solver part |R_H - r_H(M)| / |M^1/4|", float((R_H - rH).norm() / M14.norm()))
    rep.info("B approximation part |r_H(M) - M^1/4| / |M^1/4|", rel_fro(rH, M14))
    if tight:  # localises a solver contribution; information only
        try:
            R_T = to_dense(rational_map(fermion, U, E, fermion.heatbath_approx, 1e-14, "heat bath on e_j, tol 1e-14"),
                           index).transpose(0, 1)
            rep.info("B |R_H(solver tol 1e-14) - M^1/4| / |M^1/4|", rel_fro(R_T, M14))
        except RuntimeError as exc:
            rep.info("B heat bath at solver tol 1e-14", f"not converged: {exc}")
    # the refresh of the driver term (HMC.trajectory calls exactly this)
    Ur = U.expand((n_draws,) + tuple(U.shape[1:])).contiguous()
    fermion.refresh(Ur, gen)
    eta, phi = fermion.eta[0], fermion.phi[0]
    e, p = to_dense(eta, index), to_dense(phi, index)
    rep.le("B max_b |phi_b - R_H eta_b| / |phi_b| (refresh)",
           ((p - e @ R_H.transpose(0, 1)).norm(dim=1) / p.norm(dim=1)).max(), 1e-10)
    S0 = fermion.action(Ur)
    eta2 = (eta.abs() ** 2).reshape(n_draws, -1).sum(1)
    rep.le("B max_b |S_pf at the refresh links - |eta_b|^2| / |eta_b|^2", ((S0 - eta2).abs() / eta2).max(), 1e-10)
    rep.le("B max |eta| on odd sites", fermion.operator(Ur).odd(eta).abs().max(), 0.0)
    x = e.reshape(-1)
    k = x.numel()
    rep.le(f"B |<|eta|^2> - 1| over {k} even components (limit 5 sigma)", ((x.abs() ** 2).mean() - 1).abs(),
           5 / math.sqrt(k))
    rep.le("B |<eta^2>| (circular: 0; limit 5 sigma)", (x ** 2).mean().abs(), 5 * math.sqrt(2 / k))
    rep.le("B |<|eta|^4> - 2| (limit 5 sigma)", ((x.abs() ** 4).mean() - 2).abs(), 5 * math.sqrt(20 / k))
    rep.le(f"B |<S_pf> - n| over {n_draws} draws (limit 5 sigma)", (S0.mean() - n).abs(), 5 * math.sqrt(n / n_draws))
    return Phi


def check_force(rep, fermion, U, mass, geo, spec, Phi):
    """C (module docstring). Gaussian average: eta has density pi^-n exp(-eta^dagger eta), so
    E[eta eta^dagger] = 1, and the force at fixed U is a real quadratic form in phi = R_H eta; hence
    E_eta[F(R_H eta)] = sum_j F(R_H e_j), the SUM over the n unit vectors (not their mean). Its exact
    value is tr(dr(M) R_H R_H^dagger) ~ tr(d M^-1/2 M^1/2) = -1/2 d log det M, the force of
    -1/2 log det M_ee."""
    M, lam, V = spec
    F_det = reference().ExactDetTerm(mass, geo, HALF).force(U)
    norm = F_det.norm()
    rep.info("C |F_det| (Frobenius over all links)", float(norm))
    fermion.phi = [Phi]
    for name, approx, limit in (("r_F, MD force", "force", 1e-5), ("r_S", "action", 1e-8)):
        F = fermion.force(U, approx).sum(0, keepdim=True)
        rep.le(f"C |sum_j F[{name}](R_H e_j) - F_det| / |F_det|", (F - F_det).norm() / norm, limit)
        rep.info(f"C <sum_j F[{name}], F_det> / |F_det|^2", float((F.conj() * F_det).real.sum() / norm ** 2))
    g = rational_derivative(fermion.force_approx, lam) * rational_values(fermion.heatbath_approx, lam) ** 2 * (-2 * lam)
    rep.info("C max_i |r_F'(lam_i) r_H(lam_i)^2 / (-1/(2 lam_i)) - 1| (per-eigenvalue deviation of the r_F average)",
             float((g - 1).abs().max()))


def check_reference(rep, ham, fermion, U, mass, geo, spec, gen):
    """D on one field: the reference's determinant action and force, and the gauge action of both."""
    ref = reference()
    M, lam, V = spec
    term = ref.ExactDetTerm(mass, geo, HALF)
    rep.le("D |S_det(reference) + 1/2 sum_i log lam_i|", (term.action(U)[0] + 0.5 * torch.log(lam).sum()).abs(), 1e-9)
    sg = ref.WilsonGaugeAction(BETA, geo).action(U)[0]
    rep.le("D |S_g(RHMC Hamiltonian) - S_g(reference)| / S_g", (ham.gauge.action(U)[0] - sg).abs() / sg, 1e-14)
    X = random_algebra(U.shape, generator=gen, dtype=C, device=U.device)
    pred = link_sum(trace_product(term.force(U), X))[0]
    exact = det_directional_derivative(U, X, mass, geo)[0]
    rep.le("D |tr(F_det X) - d/dt S_det (exact)| / |d/dt S_det|", (pred - exact).abs() / exact.abs(), 1e-10)
    t = 1e-4
    f = [term.action(SUN_mul(expi(s * t * X), U))[0] for s in (2, 1, -1, -2)]
    fd = (-f[0] + 8 * f[1] - 8 * f[2] + f[3]) / (12 * t)
    rep.le("D |tr(F_det X) - 4th-order difference (t = 1e-4)| / |.|", (pred - fd).abs() / fd.abs(), 1e-7)


def structure_problems(ham, fermion, mass):
    """Differences between the RHMC Hamiltonian of the driver and the reference HMC's (empty if none)."""
    ref_ham = exact_hamiltonian(mass)
    det = ref_ham.levels[0][0][0]
    out = []
    pairs = (("levels (n_substeps)", [n for _, n in ham.levels], [n for _, n in ref_ham.levels]),
             ("gauge beta", float(ham.gauge.beta), float(ref_ham.levels[1][0][0].beta)),
             ("gauge plaquette weights", ham.gauge.plaquette_weights, ref_ham.levels[1][0][0].plaquette_weights),
             ("fermion term outside, gauge inside", [ham.levels[0][0], ham.levels[1][0]], [[fermion], [ham.gauge]]),
             ("mass", float(fermion.mass), float(det.mass)),
             ("exponent", float(fermion.exponent), det.gamma),
             ("time sign", fermion.time_sign, -1.0),
             ("n_pf", fermion.n_pf, 1))
    for name, a, b in pairs:
        if a != b:
            out.append(f"{name}: RHMC {a} against reference {b}")
    return out


def check_exact_reversibility(rep, U, mass, geo, gen):
    """D: forward, momenta flipped, forward with the exact HMC of the job (8 Omelyan steps, tau 1)."""
    ham = exact_hamiltonian(mass, geo)
    hmc = HMC(geo, ham, tau=1.0, n_steps=N_STEPS_EXACT, integrator="omelyan")
    P = random_momenta(U.shape, generator=gen, dtype=C, device=U.device)
    U1, P1, _ = hmc.integrate(U, P)
    U2, P2, _ = hmc.integrate(U1, -P1)
    dHf = ham.energy_difference(U, P, U1, P1)
    dHb = ham.energy_difference(U1, -P1, U2, P2)
    rep.ge("D exact HMC: max |U1 - U| (the trajectory moves)", (U1 - U).abs().max(), 0.05)
    rep.le("D exact HMC: max |U2 - U| (forward, momenta flipped, forward)", (U2 - U).abs().max(), 1e-11)
    rep.le("D exact HMC: max |P2 + P|", (P2 + P).abs().max(), 1e-10)
    rep.le("D exact HMC: max |dH_fwd + dH_back|", (dHf + dHb).abs().max(), 1e-9)
    rep.info("D exact HMC: dH_fwd", " ".join(f"{v:.3e}" for v in dHf.tolist()))


def check_rhmc_trajectory(rep, ham, U, geo, gen, n_steps, tau=1.0):
    """D: one HMC.trajectory of the driver's RHMC; its draws are replayed (refresh, then the momenta,
    as in HMC.trajectory) and dH = H(U1, P1) - H(U, P) is recomputed with dense M^-1/2."""
    fermion = ham.fermion
    hmc = HMC(geo, ham, tau=tau, n_steps=n_steps, integrator="omelyan")
    state = gen.get_state()
    U_new, accepted, dH, _ = hmc.trajectory(U, gen)
    replay = torch.Generator(device=U.device)
    replay.set_state(state)
    ham.refresh(U, replay)
    phi = fermion.phi[0]
    P = random_momenta(U.shape, generator=replay, dtype=U.dtype, device=U.device)
    U1, P1, _ = hmc.integrate(U, P)
    U1 = unitarize(U1)
    expect = torch.where(accepted.reshape((-1,) + (1,) * (U.dim() - 1)), U1, U)
    rep.le("D RHMC trajectory: max |U_new - (U1 if accepted else U)| (replayed draws)", (U_new - expect).abs().max(),
           1e-12)
    v = to_dense(phi, even_index(geo, U.device))
    dS = []
    for b in range(U.shape[0]):
        s = []
        for links in (U, U1):
            lam, V = torch.linalg.eigh(staggered_dense_matrix(fermion.operator(links), geo, batch_index=b))
            s.append(((V.conj().transpose(0, 1) @ v[b]).abs() ** 2 * lam.rsqrt()).sum())
        dS.append(s[1] - s[0])
    gauge = reference().WilsonGaugeAction(BETA, geo)
    dense = (0.5 * link_sum(trace_product(P1, P1) - trace_product(P, P)) + gauge.action(U1) - gauge.action(U)
             + torch.stack(dS))
    rep.le("D RHMC trajectory: max |dH - dH(dense M^-1/2)|", (dH - dense).abs().max(), 1e-8)
    rep.info(f"D RHMC trajectory ({n_steps} steps, tau {tau}): dH", " ".join(f"{v:.3e}" for v in dH.tolist()))


# ---- fields ------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def generated_fields(D, T, L):
    """(label, links (1, ...)) pairs: one Haar-random field and two short-thermalised ones (module
    docstring), CPU."""
    geo = Geometry(D, T, L, 3)
    # [: :]   fixed seeds: the hot field, then two chains from a cold start (20 quenched trajectories,
    #         then two trajectories of the reference exact HMC at am = 0.05)
    gen = torch.Generator().manual_seed(5204 + L)
    hot = SUN_haar(geo.link_shape(1)[:-1], generator=gen)
    U = SUN_identity(geo.link_shape(2)[:-1], dtype=C)
    quenched = HMC(geo, WilsonGaugeHamiltonian(BETA, geo), tau=1.0, n_steps=10, integrator="omelyan")
    for _ in range(20):
        U, _, _, _ = quenched.trajectory(U, gen)
    exact = HMC(geo, exact_hamiltonian(0.05, geo), tau=1.0, n_steps=N_STEPS_EXACT, integrator="omelyan")
    for _ in range(2):
        U, _, _, _ = exact.trajectory(U, gen)
    return (("hot", hot), ("thermalised0", U[:1].clone()), ("thermalised1", U[1:].clone()))


def describe(U, geo):
    N = geo.N
    eye = torch.eye(N, dtype=C, device=U.device)
    unit = (SUN_mul(U, SUN_dagger(U)) - eye).abs().max().item()
    P = mean_plaquette(plaquette_fields(U, geo.D), N)
    return f"plaquette {float(P.reshape(-1)[0]):.5f}, max |U U^dag - 1| {unit:.1e}"


def run_single(cases, geo, parts, gen, tight=False, always=False):
    """Checks `parts` (subset of "ABCD") on each (label, U, mass) of `cases`; returns failure strings."""
    failures = []
    hams = {}
    for label, U, mass in cases:
        if mass not in hams:
            hams[mass] = driver_rhmc(mass, geo)
        ham, fermion = hams[mass]
        t0 = time.perf_counter()
        rep = Report(f"{label} am={mass} ({describe(U, geo)})")
        try:
            spec = spectrum(fermion, U, geo)
            if "A" in parts:
                check_action(rep, fermion, U, mass, geo, spec, gen)
            if "B" in parts or "C" in parts:
                Phi = check_heatbath(rep, fermion, U, geo, spec, gen, tight=tight)
                if "C" in parts:
                    check_force(rep, fermion, U, mass, geo, spec, Phi)
            if "D" in parts:
                check_reference(rep, ham, fermion, U, mass, geo, spec, gen)
        except Exception:  # recorded as a failure; the other cases still run
            rep.error(parts)
        rep.info("seconds", time.perf_counter() - t0)
        say(rep.text(), always)
        failures += rep.failures()
    return failures


def run_batch(label, batch, mass, gen, n_steps, tau, always=False):
    """D on a batch of fields: structure of both Hamiltonians, the exact HMC's reversibility and one
    RHMC trajectory with dense dH; returns failure strings."""
    ham, fermion = driver_rhmc(mass)
    rep = Report(f"{label}, am={mass}")
    t0 = time.perf_counter()
    for problem in structure_problems(ham, fermion, mass):
        rep.le(f"D structure: {problem}", 1.0, 0.0)
    try:
        check_exact_reversibility(rep, batch, mass, G44, gen)
        check_rhmc_trajectory(rep, ham, batch, G44, gen, n_steps=n_steps, tau=tau)
    except Exception:  # recorded as a failure
        rep.error("the batched checks")
    rep.info("seconds", time.perf_counter() - t0)
    say(rep.text(), always)
    return rep.failures()


class SpectrumActionTest(unittest.TestCase):
    """A on 4^4 (CPU), three fields at both masses."""

    def test_spectrum_and_action(self):
        gen = torch.Generator().manual_seed(11)
        cases = [(label, U, m) for m in MASSES for label, U in generated_fields(4, 4, 4)]
        failures = run_single(cases, G44, "A", gen)
        self.assertFalse(failures, "\n".join(failures))


class HeatbathForceSmallTest(unittest.TestCase):
    """B and C on 2^3 x 4 (CPU, 48 unit vectors), three fields at both masses."""

    def test_heatbath_and_force(self):
        gen = torch.Generator().manual_seed(12)
        cases = [(label, U, m) for m in MASSES for label, U in generated_fields(4, 4, 2)]
        failures = run_single(cases, G24, "BC", gen)
        self.assertFalse(failures, "\n".join(failures))


@unittest.skipUnless(CUDA or SLOW, "B and C on 4^4: CUDA, or NEOQCD_SLOW=1 on the CPU (384 right-hand sides per solve)")
class HeatbathForceTest(unittest.TestCase):
    """B and C on 4^4: (thermalised0, 0.05) and (hot, 0.1); all six pairs with NEOQCD_SLOW=1."""

    def test_heatbath_and_force(self):
        dev = torch.device("cuda" if CUDA else "cpu")
        gen = torch.Generator(device=dev).manual_seed(13)
        fields = [(label, U.to(dev)) for label, U in generated_fields(4, 4, 4)]
        cases = [(label, U, m) for m in MASSES for label, U in fields]
        if not SLOW:
            cases = [c for c in cases if (c[0], c[2]) in (("thermalised0", 0.05), ("hot", 0.1))]
        failures = run_single(cases, G44, "BC", gen)
        self.assertFalse(failures, "\n".join(failures))


class ReferenceTest(unittest.TestCase):
    """D on 4^4 (CPU): the reference term on three fields at both masses, the structure of both
    Hamiltonians, the exact HMC's reversibility and one short RHMC trajectory (tau 0.5, 4 steps) per
    mass on the three fields as one batch."""

    def test_reference(self):
        gen = torch.Generator().manual_seed(14)
        fields = generated_fields(4, 4, 4)
        cases = [(label, U, m) for m in MASSES for label, U in fields]
        failures = run_single(cases, G44, "D", gen)
        batch = torch.cat([U for _, U in fields])
        for mass in MASSES:
            failures += run_batch(", ".join(label for label, _ in fields), batch, mass, gen, n_steps=4, tau=0.5)
        self.assertFalse(failures, "\n".join(failures))


@unittest.skipUnless(SAVED, "NEOQCD_RHMC_EXACT_LINKS=<links .pt files>: A-D on saved thermalised links")
class SavedLinksTest(unittest.TestCase):
    """A-D on saved links (module docstring); the validation's step numbers for the trajectories."""

    def test_saved_links(self):
        dev = torch.device("cuda" if CUDA else "cpu")
        fields = []
        for path in SAVED:
            U = torch.load(path, map_location="cpu")
            B = U.shape[0]
            for i in sorted({(k * B) // PER_FILE for k in range(PER_FILE)}):
                fields.append((f"{Path(path).name}[{i}]", U[i:i + 1].clone().to(dev)))
        gen_cpu = torch.Generator().manual_seed(4242)
        fields += [(f"hot{k}", SUN_haar(G44.link_shape(1)[:-1], generator=gen_cpu).to(dev)) for k in range(2)]
        gen = torch.Generator(device=dev).manual_seed(15)
        say(f"saved links on {dev}: {len(fields)} fields: " + ", ".join(label for label, _ in fields), True)
        cases = [(label, U, m) for m in MASSES for label, U in fields]
        failures = run_single(cases, G44, "ABCD", gen, tight=True, always=True)
        batch = torch.cat([U for _, U in fields])
        for mass in MASSES:
            failures += run_batch(f"all {len(fields)} fields as one batch", batch, mass, gen,
                                  n_steps=N_STEPS_RHMC[mass], tau=1.0, always=True)
        say(f"saved links: {len(failures)} failed checks", True)
        self.assertFalse(failures, "\n".join(failures))


if __name__ == "__main__":
    unittest.main()
