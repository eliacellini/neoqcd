"""Measurement of the pseudofermion noise in the work (doc/pseudofermion_flow.md, sections 1.3, 2.1,
2.3, 2.5 and 4): measurement code only, nothing here enters a sampler.

Conventions of neoqcd.fermions.dirac / fast: D_hat = 1 - kappa^2 H_eo H_oe on the even sites,
K = 1 - D_hat = kappa^2 H_eo H_oe, M = D_hat^dagger D_hat; half-lattice fields (B, V/2, S, N) in the
site order of `fast.to_half`, which is also the row order of `exact.assemble_even_odd`, so a
half-lattice field flattened in C order is the dense vector of the even-site matrices.

Fixed-field work of a map (U, kappa) -> (U', kappa')
-----------------------------------------------------
eta complex Gaussian on the even sites (<|eta_i|^2> = 1), phi = D_hat^dagger(U) eta, so
S_pf(U, phi) = |eta|^2, and

    dS = S_pf(U', phi; kappa') - |eta|^2 = eta^dagger (A - 1) eta,      A = Z^dagger Z,
    Z  = D_hat'^-dagger D_hat^dagger                                    (`transfer_matrix`),

one solve of M' per refresh. The eigenvalues a_i of A (those of M'^-1 M) give the exact law
(note, 1.3): E[dS] = sum (a_i - 1), Var[dS] = sum (a_i - 1)^2 = sigma^2, the marginal value
-log det M'/det M = sum log a_i, the noise nu = dS - sum log a_i with E[exp(-nu)] = 1,
E[nu] = sum (a_i - 1 - log a_i), and E[exp(-2 nu)] = prod a_i^2 / (2 a_i - 1) (finite iff
min a_i > 1/2). The work of the map is W = dS_g - log J_T + dS, the gauge part dS_g - log J_T
being the same for every refresh.

UV filter (note, 2.3), measured, not built into any term
---------------------------------------------------------
P(U) = [exp(-X)]^dagger, X = a_1 K + a_2 K^2, so P v = exp(-X^dagger) v and P^-1 v = exp(+X^dagger) v,
both functions of K^dagger = 1 - D_hat^dagger only (`filter_exponential`: Taylor series to rounding,
no solve). With psi = P(U)^-1 phi held fixed, phi' = P(U') psi (P' at U' and kappa'),

    dS^R = S_pf(U', phi'; kappa') - |eta|^2 = eta^dagger (Z_R^dagger Z_R - 1) eta,
    Z_R  = D_hat'^-dagger G D_hat^dagger,   G = P(U') P(U)^-1,

and the exact factor S_ex = -log |det P|^2 = 2 Re tr_e X = 2 a_2 Re tr_e K^2 (tr_e K = 0 for every
extent >= 4: a backtracking hop carries (1 - gamma)(1 + gamma) = 0). In 4D with extents >= 4
(`trace_k2_analytic`, note Appendix A):

    Re tr_e K^2 = -32 kappa^4 sum_p Re tr U_p + 128 kappa^4 sum_{mu: L_mu = 4} sum_lines s_mu Re tr L_mu,

L_mu the straight Wilson line of length 4 that closes around an extent-4 direction (s_mu the fermion
boundary sign, absorbed in the links by `fermion_boundary_links`). Then
E[exp(-dS^R - dS_ex)] = det M' / det M for every (a_1, a_2): the filter moves part of the
fermion work into the exact term dS_ex = S_ex(U', kappa') - S_ex(U, kappa) and leaves the rest
stochastic. a_2 = 0 (level 1): |det P| = 1, no exact term; a_2 = 1/2 (level 2): beta -> beta +
96 kappa^4.

Hasenbusch split (note, 2.5)
----------------------------
det M = det M_h det(A_r^dagger A_r), A_r = D_hat D_hat_h^-1, D_hat_h at kappa_h (fixed along the map),
two independent fields: heavy phi_h = D_hat_h^dagger eta_h, dS_h = |D_hat_h'^-dagger phi_h|^2 - |eta_h|^2
(exactly 0 when U' = U); ratio phi_r = A_r^dagger eta = D_hat_h M_h^-1 D_hat^dagger eta (one heavy
solve), dS_r = chi^dagger M'^-1 chi - |eta|^2 with chi = D_hat_h'^dagger phi_r (one light solve), as
`hasenbusch.RatioWilsonTerm`. Dense: Z_h = D_hat_h'^-dagger D_hat_h^dagger and
Z_r = D_hat'^-dagger D_hat_h'^dagger D_hat_h^-dagger D_hat^dagger. Its noise is Var dS_h + Var dS_r.

Statistics (`noise_statistics`, numpy)
--------------------------------------
dS[c, k] for configurations c = 1..N_c and refreshes k = 1..K, g[c] = the deterministic part of W:
sigma^2_phi = mean_c of the unbiased variance over k; V_U = Var_c[mean_k W_ck] - sigma^2_phi / K
(the variance of the conditional mean of W); r = sigma^2_phi / V_U; V_tot = Var_{c,k} W;
ESS(N) = <w>^2 / <w^2> of w_c(N) = exp(-g_c) mean_{k in a group of N} exp(-dS_ck), every disjoint
group of N refreshes of every configuration a sample (N = 1 is the joint ESS); the fit
1/ESS(N) = 1/ESS_inf + (C/ESS_inf)/N (least squares in 1/N) of ESS(N) = ESS_inf/(1 + C/N);
errors by bootstrap over configurations. With the dense spectrum (`exact`): ESS_marg from
W_ex = g + sum log a, the predicted 1 + C = <w_ex^2 prod a^2/(2a-1)> / <w_ex^2>, mean exp(-nu) and
mean nu against sigma^2/2.
"""

import numpy as np
import torch

from neoqcd.fermions._gauge import FlowPars, create_mask, mean_plaquette, plaquette_fields
from neoqcd.fermions.algebra import algebra_basis, expi
from neoqcd.fermions.exact import assemble_even_odd, assemble_hopping
from neoqcd.fermions.fast import HalfLatticeWilson, lean_cg
from neoqcd.fermions.fused import FusedHalfLatticeWilson
from neoqcd.fermions.lattice import fermion_boundary_links, shift
from neoqcd.fermions.pseudofermion import convergence_limit

__all__ = ["even_odd_operator", "gaussian_eta", "norm2", "real_dot", "Counter", "normal_solve", "pf_action",
           "k_dagger", "filter_exponential", "plaquette_retr_sum", "winding_retr_sum", "trace_k2_analytic",
           "filter_exact_action", "stout_layer", "link_rotation", "block_link_distance", "masked_links",
           "Variant", "fixed_field_works", "block_split_works", "dense_dhat", "dense_filter_matrix",
           "transfer_matrix", "noise_spectrum", "spectrum_statistics", "sigma2_frobenius", "dense_work",
           "appendix_counts", "log_mean_exp", "ess_from_log_weights", "fit_ess", "noise_statistics",
           "SERIES_RTOL", "MAX_SERIES_TERMS"]

# The Taylor series of the filter stops when two consecutive terms are below SERIES_RTOL times the
# partial sum (per sample): at that point the remainder is at the level of double rounding (the
# terms decrease factorially once n > |X|), so the Jacobian |det G|^2 is exact to rounding.
SERIES_RTOL = 1e-16
# |X| <= (a_1 + a_2 |K|) |K| with |K| <= 64 kappa^2 (about 1.5 at kappa = 0.153): 2.6 for the Taylor
# values, i.e. ~25 terms in the worst case; 80 covers |a| up to ~3 with margin.
MAX_SERIES_TERMS = 80


# ---- operators and solves ------------------------------------------------------------------------
def even_odd_operator(U, kappa, geometry, time_sign=-1.0, kernel="auto"):
    """D_hat at (U, kappa) on half-lattice fields: `FusedHalfLatticeWilson` (kernel "auto": the CUDA hop
    on a GPU, the torch hop of `HalfLatticeWilson` elsewhere; "cuda", "cpu", "loop" as in `fused`) or
    `HalfLatticeWilson` itself (kernel "fast")."""
    if kernel == "fast":
        return HalfLatticeWilson(U, kappa, geometry, time_sign)
    return FusedHalfLatticeWilson(U, kappa, geometry, time_sign, kernel=kernel)


def gaussian_eta(batch, geometry, generator=None, device=None, dtype=torch.complex128):
    """eta on the even sites, (B, V/2, S, N), complex Gaussian with <|eta_i|^2> = 1 (real and imaginary
    parts of variance 1/2, the `TwoFlavourWilson.refresh` convention)."""
    #  [:·:]   one draw per refresh, shared by every variant of that refresh
    shape = (int(batch), geometry.volume // 2, geometry.spin, geometry.N)
    return torch.randn(shape, generator=generator, dtype=dtype, device=device)


def norm2(x):
    """Per-sample |x|^2, (B,) real."""
    return (x.conj() * x).real.reshape(x.shape[0], -1).sum(1)


def real_dot(a, b):
    """Per-sample Re <a, b> = Re sum conj(a) b, (B,)."""
    return (a.conj() * b).real.reshape(a.shape[0], -1).sum(1)


class Counter:
    """Cost bookkeeping: solves, CG loop iterations (normal-operator applications), applications of
    K or K^dagger in the filter series, and filter evaluations (one exponential each)."""

    def __init__(self):
        self.solves = 0
        self.cg_loop_iterations = 0
        self.k_applications = 0
        self.exponentials = 0

    def as_dict(self):
        return {"solves": self.solves, "cg_loop_iterations": self.cg_loop_iterations,
                "k_applications": self.k_applications, "exponentials": self.exponentials}


def normal_solve(op, b, tol=1e-12, max_iter=5000, counter=None):
    """x = (D_hat^dagger D_hat)^-1 b by `lean_cg`; RuntimeError if any sample's true relative residual is
    above `convergence_limit(tol)` (an unconverged solve would bias the work without a visible sign)."""
    info = {}
    res = lean_cg(op.normal, b, tol=tol, max_iter=max_iter, check_every=10, info=info)
    limit = convergence_limit(tol, res.residual.dtype)
    bad = ~(res.residual <= limit)
    if bool(bad.any()):
        raise RuntimeError(f"pf_noise: CG not converged, relative residual {res.residual.max().item():.3e} > "
                           f"{limit:.1e} for samples {bad.nonzero().flatten().tolist()} (max_iter {max_iter})")
    if counter is not None:
        counter.solves += 1
        counter.cg_loop_iterations += int(info["loop_iterations"])
    return res.x


def pf_action(op, phi, tol=1e-12, max_iter=5000, counter=None):
    """S_pf = Re phi^dagger (D_hat^dagger D_hat)^-1 phi per sample (one solve)."""
    return real_dot(phi, normal_solve(op, phi, tol, max_iter, counter))


# ---- UV filter --------------------------------------------------------------------------------------
def k_dagger(op, x):
    """K^dagger x = x - D_hat^dagger x (K = 1 - D_hat = kappa^2 H_eo H_oe on the even sites)."""
    return x - op.apply(x, dagger=True)


def filter_exponential(op, v, a1, a2, sign, counter=None, rtol=SERIES_RTOL, max_terms=MAX_SERIES_TERMS):
    """exp(sign (a1 K^dagger + a2 K^dagger^2)) v by its Taylor series (module doc): sign = -1 gives
    P v, sign = +1 gives P^-1 v, P = [exp(-a1 K - a2 K^2)]^dagger. Stops after two consecutive terms
    below rtol |partial sum| in every sample; RuntimeError after max_terms (never silently truncated)."""
    a1, a2, sign = float(a1), float(a2), float(sign)
    if sign not in (1.0, -1.0):
        raise ValueError(f"sign must be +1 or -1, got {sign}")
    if a1 == 0.0 and a2 == 0.0:
        return v.clone()
    out = v.clone()
    term = v
    small = 0
    for n in range(1, int(max_terms) + 1):
        y = k_dagger(op, term)
        x = a1 * y
        applications = 1
        if a2 != 0.0:
            x = x + a2 * k_dagger(op, y)
            applications = 2
        term = x * (sign / n)
        out = out + term
        if counter is not None:
            counter.k_applications += applications
        ratio = (norm2(term) / norm2(out).clamp_min(torch.finfo(out.real.dtype).tiny)).max().item()
        small = small + 1 if ratio <= rtol ** 2 else 0
        if small == 2:
            if counter is not None:
                counter.exponentials += 1
            return out
    raise RuntimeError(f"filter_exponential: series not converged after {max_terms} terms "
                       f"(a1 = {a1}, a2 = {a2}; last |term|^2/|sum|^2 = {ratio:.2e})")


def plaquette_retr_sum(U, D):
    """sum over all plaquettes of Re tr U_p, (B,)."""
    total = sum(plaquette_fields(U, D))
    return total.reshape(U.shape[0], -1).sum(1)


def winding_retr_sum(U, geometry, time_sign=-1.0):
    """sum over the directions of extent 4 and over the straight lines of that direction of
    s_mu Re tr L_mu, L_mu(x) = U_mu(x) U_mu(x + mu) U_mu(x + 2 mu) U_mu(x + 3 mu), s_mu the fermion
    boundary sign (time_sign for mu = 0, +1 in space; absorbed by `fermion_boundary_links`). Each line
    is found at its 4 sites, hence the 1/4. (B,); zero if no extent is 4."""
    links = fermion_boundary_links(U, time_sign)
    out = torch.zeros(U.shape[0], dtype=U.real.dtype, device=U.device)
    for mu in range(geometry.D):
        if geometry.lattice[mu] != 4:
            continue
        L = links[:, mu]
        P = L
        for s in range(1, 4):
            P = torch.matmul(P, shift(L, mu, s))  # L_mu at x + s mu
        retr = torch.diagonal(P, dim1=-2, dim2=-1).sum(-1).real
        out = out + retr.reshape(U.shape[0], -1).sum(1) / 4.0
    return out


def trace_k2_analytic(U, kappa, geometry, time_sign=-1.0):
    """Re tr_e K^2 from the loops (module doc, note Appendix A), 4D, every extent >= 4, (B,):
    -32 kappa^4 sum_p Re tr U_p + 128 kappa^4 (winding lines of the extent-4 directions)."""
    if geometry.D != 4:
        raise ValueError("trace_k2_analytic is the 4D count (spin traces -8 and 32)")
    if any(n < 4 for n in geometry.lattice):
        raise ValueError(f"trace_k2_analytic needs every extent >= 4 (extent 2 adds other closed paths), "
                         f"got {geometry.lattice}")
    k4 = torch.as_tensor(kappa, dtype=U.real.dtype, device=U.device) ** 4
    return k4 * (-32.0 * plaquette_retr_sum(U, 4) + 128.0 * winding_retr_sum(U, geometry, time_sign))


def filter_exact_action(U, kappa, a2, geometry, time_sign=-1.0):
    """S_ex = -log |det P|^2 = 2 a2 Re tr_e K^2 (tr_e K = 0), (B,)."""
    return 2.0 * float(a2) * trace_k2_analytic(U, kappa, geometry, time_sign)


# ---- maps -----------------------------------------------------------------------------------------
@torch.no_grad()
def stout_layer(U, rho, geometry):
    """One signed stout layer of the SNF (`snf_layers.make_gauge_layers(..., "smearing_signed")`): every
    link updated once (2D masked sub-updates, one per direction and parity) with the same rho.
    Returns (U', log J) with the exact Haar log-Jacobian, (B,)."""
    from neoqcd.fermions.snf_layers import make_gauge_layers  # lazy: the layers pull the pure-gauge flow
    g = geometry
    fp = FlowPars(D=g.D, T=g.T, L=g.L, N=g.N, mask=create_mask(g.D, g.T, g.L).to(U.device), protocol=[0.0],
                  batch_size=U.shape[0], device=str(U.device))
    layer = make_gauge_layers(fp, "smearing_signed", rho=float(rho))[0].to(U.device)
    U1, dQ, logJ = layer(U, fp, None)
    if not bool(torch.as_tensor(dQ == 0).all()):
        raise RuntimeError("the stout layer returned a nonzero dQ")
    logJ = torch.as_tensor(logJ, dtype=torch.float64, device=U.device) * torch.ones(
        U.shape[0], dtype=torch.float64, device=U.device)
    return U1.detach(), logJ


def link_rotation(U, theta, generator=None, mu=1, site=None):
    """U' = U except U'_mu(site) = exp(i X) U_mu(site), X = theta n_a T^a with a random unit vector n per
    configuration and the orthonormal basis of `algebra_basis` (tr T^a T^b = delta_ab), so tr X^2 = theta^2.
    site: lattice index tuple (default the origin)."""
    B, N = U.shape[0], U.shape[-1]
    site = (0,) * (U.dim() - 4) if site is None else tuple(site)
    T = algebra_basis(N, dtype=U.dtype, device=U.device)
    n = torch.randn((B, T.shape[0]), generator=generator, dtype=torch.float64, device=U.device)
    n = n / n.norm(dim=1, keepdim=True)
    X = float(theta) * torch.einsum("ba,aij->bij", n.to(U.dtype), T)
    U1 = U.clone()
    index = (slice(None), int(mu)) + site
    U1[index] = torch.matmul(expi(X), U[index])
    return U1


def block_link_distance(blocks):
    """Per link (D, lattice) int: 0 for the cut links, else the smallest number of hops from an endpoint
    of the link to a site outside its block, min over the two endpoints (1 on the interior boundary;
    2 in the 2^4 core of a 4^4 block). The masked maps of the block measurement act on d = 1 or d = 2."""
    g = blocks.geometry
    grids = torch.meshgrid(*[torch.arange(n, device=blocks.device) for n in g.lattice], indexing="ij")
    local = [x % b for x, b in zip(grids, blocks.block_size)]
    exit_hops = torch.stack([torch.minimum(y, b - 1 - y) for y, b in zip(local, blocks.block_size)]).min(0).values + 1
    out = []
    for mu in range(g.D):
        other = torch.roll(exit_hops, 1, mu)  # the endpoint x + mu = array index n - 1 along mu
        d = torch.minimum(exit_hops, other)
        out.append(torch.where(blocks.cut_links[mu], torch.zeros_like(d), d))
    return torch.stack(out)


def masked_links(U, U_full, mask):
    """U' = U_full on the links of `mask` ((D,) + lattice bool), U elsewhere."""
    m = mask.reshape((1,) + tuple(mask.shape) + (1, 1)).to(U.device)
    return torch.where(m, U_full, U)


# ---- stochastic works -----------------------------------------------------------------------------
class Variant:
    """An estimator of the fermion work: kind "plain" (fixed phi), "filter" (a1, a2) or "heavy"
    (kappa_h); `name` labels its columns ("heavy" gives two: name + ":heavy" and name + ":ratio")."""

    KINDS = ("plain", "filter", "heavy")

    def __init__(self, kind, a1=0.0, a2=0.0, kappa_heavy=None, name=None):
        if kind not in self.KINDS:
            raise ValueError(f"unknown variant kind {kind!r}")
        if kind == "heavy" and kappa_heavy is None:
            raise ValueError("a heavy variant needs kappa_heavy")
        self.kind, self.a1, self.a2, self.kappa_heavy = kind, float(a1), float(a2), kappa_heavy
        if name is None:
            if kind == "plain":
                name = "plain"
            elif kind == "filter":
                name = f"filter_{self.a1:g}_{self.a2:g}"
            else:
                name = f"heavy_{float(kappa_heavy):g}"
        self.name = name

    def __repr__(self):
        return f"Variant({self.name})"


@torch.no_grad()
def fixed_field_works(U0, U1, kappa0, kappa1, geometry, variants, K, generator=None, time_sign=-1.0,
                      kernel="auto", tol=1e-12, max_iter=5000, counters=None, keep_first=False):
    """dS[c, k] of every variant for K refreshes of every configuration (module doc), the same eta_k for
    all variants (paired comparison); the heavy factor draws its own field. U1 may be U0 (same tensor:
    a kappa jump; then the heavy factor's dS is exactly 0, no solve).

    Returns ({column: (B, K) float64 numpy}, first) with first = {"eta": eta of k = 0, "eta_heavy":
    {kappa_h: eta_h of k = 0}} if keep_first (for the dense per-sample check), else None. `counters`:
    optional {variant name: Counter}."""
    same_links = U1 is U0
    B = U0.shape[0]
    op0 = even_odd_operator(U0, kappa0, geometry, time_sign, kernel)
    op1 = op0 if (same_links and float(kappa1) == float(kappa0)) else even_odd_operator(U1, kappa1, geometry,
                                                                                          time_sign, kernel)
    heavy_ops = {}
    for v in variants:
        if v.kind == "heavy" and v.kappa_heavy not in heavy_ops:
            h0 = even_odd_operator(U0, v.kappa_heavy, geometry, time_sign, kernel)
            h1 = h0 if same_links else even_odd_operator(U1, v.kappa_heavy, geometry, time_sign, kernel)
            heavy_ops[v.kappa_heavy] = (h0, h1)
    counters = {} if counters is None else counters
    for v in variants:
        counters.setdefault(v.name, Counter())
    cols = {}
    for v in variants:
        if v.kind == "heavy":
            cols[v.name + ":heavy"] = np.zeros((B, K))
            cols[v.name + ":ratio"] = np.zeros((B, K))
        else:
            cols[v.name] = np.zeros((B, K))
    first = {"eta": None, "eta_heavy": {}} if keep_first else None
    for k in range(int(K)):
        eta = gaussian_eta(B, geometry, generator, U0.device, U0.dtype)
        S0 = norm2(eta)
        phi = op0.apply_dagger(eta)
        if keep_first and k == 0:
            first["eta"] = eta.clone()
        for v in variants:
            c = counters[v.name]
            if v.kind == "plain":
                cols[v.name][:, k] = (pf_action(op1, phi, tol, max_iter, c) - S0).cpu().numpy()
            elif v.kind == "filter":
                psi = filter_exponential(op0, phi, v.a1, v.a2, +1.0, c)
                phi1 = filter_exponential(op1, psi, v.a1, v.a2, -1.0, c)
                cols[v.name][:, k] = (pf_action(op1, phi1, tol, max_iter, c) - S0).cpu().numpy()
            else:
                h0, h1 = heavy_ops[v.kappa_heavy]
                eta_h = gaussian_eta(B, geometry, generator, U0.device, U0.dtype)
                if keep_first and k == 0:
                    first["eta_heavy"][v.kappa_heavy] = eta_h.clone()
                if same_links:
                    dS_h = torch.zeros(B, dtype=torch.float64, device=U0.device)  # M_h unchanged: exactly 0
                else:
                    dS_h = pf_action(h1, h0.apply_dagger(eta_h), tol, max_iter, c) - norm2(eta_h)
                phi_r = h0.apply(normal_solve(h0, phi, tol, max_iter, c))  # D_hat_h M_h^-1 D_hat^dagger eta
                chi = h1.apply_dagger(phi_r)
                dS_r = pf_action(op1, chi, tol, max_iter, c) - S0
                cols[v.name + ":heavy"][:, k] = dS_h.cpu().numpy()
                cols[v.name + ":ratio"][:, k] = dS_r.cpu().numpy()
    return cols, first


@torch.no_grad()
def block_split_works(U0, U1, kappa0, kappa1, blocks, K, generator=None, time_sign=-1.0, kernel="auto",
                      tol=1e-12, max_iter=5000):
    """Fixed-field works of the DD factorisation det M = |det D_bl|^2 |det R|^2 (`ddhmc` module doc),
    each factor with its own field and the existing classes (`fast_ddhmc.FusedBlockTwoFlavour`,
    `FastSchurTwoFlavour`): dS_bl = S_bl(U', kappa') - |eta_bl|^2 (one block solve; an exact dense block
    determinant would remove it) and dS_R = S_R(U', kappa') - |eta_R|^2 (two block solves for the
    refresh, one full solve). Returns {"block": (B, K), "schur": (B, K)} float64 numpy."""
    from neoqcd.fermions.fast_ddhmc import FastSchurTwoFlavour, FusedBlockTwoFlavour  # lazy
    B = U0.shape[0]
    common = dict(time_sign=time_sign, solver_tol=tol, action_tol=tol, max_iter=max_iter)
    block = FusedBlockTwoFlavour(kappa0, blocks, kernel="auto" if kernel == "fast" else kernel,
                                 reuse_guess=False, **common)
    schur = FastSchurTwoFlavour(kappa0, blocks, kernel="off" if kernel == "fast" else kernel, **common)
    out = {"block": np.zeros((B, K)), "schur": np.zeros((B, K))}
    for k in range(int(K)):
        for name, term in (("block", block), ("schur", schur)):
            term.kappa = kappa0
            term.refresh(U0, generator)
            S0 = term._refresh_action
            term.kappa = kappa1
            out[name][:, k] = (term.action(U1) - S0).cpu().numpy()
    return out


# ---- dense (tiny lattices) ------------------------------------------------------------------------
def dense_dhat(U, kappa, geometry, time_sign=-1.0):
    """Dense D_hat (B, n, n), n = V/2 S N, rows and columns in the half-lattice order."""
    return assemble_even_odd(U, kappa, geometry, time_sign)


def dense_filter_matrix(Dh, a1, a2, sign):
    """exp(sign (a1 K + a2 K^2))^dagger with K = 1 - Dh: sign = -1 gives P, sign = +1 gives P^-1."""
    eye = torch.eye(Dh.shape[-1], dtype=Dh.dtype, device=Dh.device)
    K = eye - Dh
    X = float(a1) * K + float(a2) * torch.matmul(K, K)
    return torch.linalg.matrix_exp(float(sign) * X).mH


def transfer_matrix(D0, D1, G=None):
    """Z = D1^-dagger G D0^dagger (G = identity if None): the fixed-field work is eta^dagger (Z^dagger Z - 1) eta."""
    rhs = D0.mH if G is None else torch.matmul(G, D0.mH)
    return torch.linalg.solve(D1.mH, rhs)


def noise_spectrum(Z):
    """Eigenvalues a_i of A = Z^dagger Z (those of M'^-1 M), ascending, (B, n) real."""
    return torch.linalg.eigvalsh(torch.matmul(Z.mH, Z))


def sigma2_frobenius(Z):
    """sum (a_i - 1)^2 = |Z^dagger Z - 1|_F^2 without the eigenvalues, (B,)."""
    A = torch.matmul(Z.mH, Z)
    A = A - torch.eye(A.shape[-1], dtype=A.dtype, device=A.device)
    return (A.abs() ** 2).reshape(A.shape[0], -1).sum(1)


def spectrum_statistics(a):
    """Per-configuration moments of the noise from the spectrum a (B, n) (module doc), numpy (B,) arrays:
    sigma2 = sum (a-1)^2, mean_work = sum (a-1), log_a = sum log a (the marginal fermion work),
    mean_nu = sum (a - 1 - log a), min_a, log_second = sum [2 log a - log(2a - 1)] (inf if min a <= 1/2)."""
    a = a.to(torch.float64)
    d = a - 1.0
    log_a = torch.log1p(d)
    min_a = a.min(-1).values
    ok = min_a > 0.5
    safe = torch.where(ok[:, None], a, torch.ones_like(a))
    second = (2.0 * torch.log(safe) - torch.log(2.0 * safe - 1.0)).sum(-1)
    second = torch.where(ok, second, torch.full_like(second, float("inf")))
    out = {"sigma2": (d * d).sum(-1), "mean_work": d.sum(-1), "log_a": log_a.sum(-1),
           "mean_nu": (d - log_a).sum(-1), "min_a": min_a, "log_second": second}
    return {k: v.cpu().numpy() for k, v in out.items()}


def dense_work(Z, eta):
    """eta^dagger (Z^dagger Z - 1) eta per sample for half-lattice eta (B, V/2, S, N), (B,)."""
    v = eta.reshape(eta.shape[0], -1, 1)
    Zv = torch.matmul(Z, v)
    return (norm2(Zv) - norm2(v)).to(torch.float64)


def appendix_counts(U, kappa, geometry, time_sign=-1.0, full_hopping=True):
    """The hand counts of the note's Appendix A against dense matrices, per configuration (numpy (B,)):
      HH_per_site      tr[(H + H^dagger)^2] / V                      (hand count 384)
      trK_abs          |tr_e K|                                       (0)
      KKd_per_site     tr_e K K^dagger / (kappa^4 V/2)                (3072 + 1152 P for L > 4)
      K2_dense         Re tr_e K^2;  K2_analytic (`trace_k2_analytic`), K2_plaquette (-32 kappa^4 sum Re tr U_p)
      KpKd2_per_site   tr_e (K + K^dagger)^2 / (kappa^4 V/2)          (6144 for L > 4)
      plaquette P, winding (`winding_retr_sum`).
    full_hopping=False skips the full-lattice H (its dense matrix is (12 V)^2)."""
    V = geometry.volume
    k4 = float(kappa) ** 4
    out = {"plaquette": mean_plaquette(plaquette_fields(U, geometry.D), geometry.N),
           "winding": winding_retr_sum(U, geometry, time_sign),
           "K2_plaquette": -32.0 * k4 * plaquette_retr_sum(U, geometry.D)}
    if full_hopping:
        H = assemble_hopping(U, geometry, time_sign=time_sign)
        S = H + H.mH
        out["HH_per_site"] = (S.abs() ** 2).reshape(U.shape[0], -1).sum(1) / V
        del H, S
    Dh = dense_dhat(U, kappa, geometry, time_sign)
    K = torch.eye(Dh.shape[-1], dtype=Dh.dtype, device=Dh.device) - Dh
    del Dh
    out["trK_abs"] = torch.diagonal(K, dim1=-2, dim2=-1).sum(-1).abs()
    out["KKd_per_site"] = (K.abs() ** 2).reshape(U.shape[0], -1).sum(1) / (k4 * V / 2)
    out["K2_dense"] = (K * K.transpose(-1, -2)).reshape(U.shape[0], -1).sum(1).real
    S = K + K.mH
    out["KpKd2_per_site"] = (S.abs() ** 2).reshape(U.shape[0], -1).sum(1) / (k4 * V / 2)
    if geometry.D == 4 and all(n >= 4 for n in geometry.lattice):
        out["K2_analytic"] = trace_k2_analytic(U, kappa, geometry, time_sign)
    return {k: v.detach().to(torch.float64).cpu().numpy() for k, v in out.items()}


# ---- statistics (numpy) ---------------------------------------------------------------------------
def log_mean_exp(x, axis=None):
    """log mean exp(x), stable (numpy)."""
    x = np.asarray(x, dtype=np.float64)
    m = np.max(x, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    out = m + np.log(np.mean(np.exp(x - m), axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis) if axis is not None else float(out.reshape(()))


def ess_from_log_weights(logw):
    """Normalised ESS <w>^2 / <w^2> in (0, 1] of the weights exp(logw) (all entries pooled)."""
    logw = np.asarray(logw, dtype=np.float64).reshape(-1)
    return float(np.exp(2.0 * log_mean_exp(logw) - log_mean_exp(2.0 * logw)))


def fit_ess(Ns, ess):
    """ESS(N) = ESS_inf / (1 + C / N): least squares of 1/ESS on 1/N (intercept 1/ESS_inf, slope
    C/ESS_inf); returns (ESS_inf, C) (inf/nan when the intercept is not positive)."""
    x = 1.0 / np.asarray(Ns, dtype=np.float64)
    y = 1.0 / np.asarray(ess, dtype=np.float64)
    slope, intercept = np.polyfit(x, y, 1)
    if not intercept > 0:
        return float("inf"), float("nan")
    return float(1.0 / intercept), float(slope / intercept)


GROUPS = (1, 2, 4, 8, 16)


def _stats_once(dS, g, groups, exact):
    n_c, K = dS.shape
    s2 = float(dS.var(axis=1, ddof=1).mean())
    W = g[:, None] + dS
    V_U = float(W.mean(axis=1).var(ddof=1) - s2 / K)
    out = {"sigma2_phi": s2, "V_U": V_U, "r": s2 / V_U if V_U > 0 else float("inf"),
           "V_tot": float(W.var(ddof=1)), "mean_dS": float(dS.mean()), "mean_W": float(W.mean())}
    Ns, ess = [], []
    for N in groups:
        if N > K or K % N:
            continue
        G = K // N
        logw = -g[:, None] + log_mean_exp(-dS[:, :G * N].reshape(n_c, G, N), axis=2)
        e = ess_from_log_weights(logw)
        out[f"ess_{N}"] = e
        Ns.append(N)
        ess.append(e)
    out["ess_joint"] = out.get("ess_1", float("nan"))
    if len(Ns) >= 2:
        out["ess_inf"], out["C"] = fit_ess(Ns, ess)
    if exact is not None:
        W_ex = g + exact["log_a"]
        out["ess_marg"] = ess_from_log_weights(-W_ex)
        out["ess_ratio"] = out["ess_joint"] / out["ess_marg"]
        ls = exact["log_second"]
        if np.all(np.isfinite(ls)):
            out["one_plus_C_pred"] = float(np.exp(log_mean_exp(-2.0 * W_ex + ls) - log_mean_exp(-2.0 * W_ex)))
        else:
            out["one_plus_C_pred"] = float("inf")
        out["ess_joint_pred"] = out["ess_marg"] / out["one_plus_C_pred"]
        nu = dS - exact["log_a"][:, None]
        out["mean_exp_minus_nu"] = float(np.exp(log_mean_exp(-nu)))
        out["mean_nu"] = float(nu.mean())
        out["mean_nu_exact"] = float(exact["mean_nu"].mean())
        out["sigma2_exact"] = float(exact["sigma2"].mean())
        out["half_sigma2_exact"] = 0.5 * out["sigma2_exact"]
        out["V_U_exact"] = float((g + exact["mean_work"]).var(ddof=1))
        out["V_marg"] = float(W_ex.var(ddof=1))
        out["min_a"] = float(exact["min_a"].min())
        out["log_second_mean"] = float(np.mean(ls))
    return out


def noise_statistics(dS, gauge=None, groups=GROUPS, n_boot=400, seed=0, exact=None):
    """Statistics of the module doc for dS (N_c, K) and the deterministic part `gauge` (N_c,) of W (None:
    zero), with bootstrap errors over configurations. `exact` (dense spectra, optional): dict of
    (N_c,) arrays from `spectrum_statistics` (keys log_a, sigma2, mean_work, mean_nu, min_a,
    log_second). Returns {"value": {...}, "error": {...}, "n_configs", "n_refreshes", "n_boot",
    "nonfinite_boot": {...}} (the error ignores non-finite bootstrap replicas, counted separately)."""
    dS = np.asarray(dS, dtype=np.float64)
    n_c, K = dS.shape
    g = np.zeros(n_c) if gauge is None else np.asarray(gauge, dtype=np.float64).reshape(n_c)
    ex = None if exact is None else {k: np.asarray(v, dtype=np.float64).reshape(n_c) for k, v in exact.items()}
    value = _stats_once(dS, g, groups, ex)
    rng = np.random.default_rng(seed)
    reps = {k: [] for k in value}
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n_c, n_c)
        sub = None if ex is None else {k: v[idx] for k, v in ex.items()}
        with np.errstate(all="ignore"):
            r = _stats_once(dS[idx], g[idx], groups, sub)
        for k in reps:
            reps[k].append(r.get(k, float("nan")))
    error, nonfinite = {}, {}
    for k, v in reps.items():
        v = np.asarray(v, dtype=np.float64)
        fin = np.isfinite(v)
        nonfinite[k] = int((~fin).sum())
        error[k] = float(v[fin].std(ddof=1)) if fin.sum() > 1 else float("nan")
    return {"value": value, "error": error, "n_configs": n_c, "n_refreshes": K, "n_boot": int(n_boot),
            "nonfinite_boot": nonfinite}
