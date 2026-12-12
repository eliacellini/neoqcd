# A flow on the pseudofermions: options, formulas, first measurements

Design note for branch `fermions` (theory first; the measurements of section 4 were run afterwards).
Status labels used throughout: **[P]** proven here (derivation given), **[L]** taken from a paper I
opened (section 3), **[E]** estimate (leading order or hand count, to be checked), **[C]** conjecture,
**[M]** measured (section 4.1: `main/measure_pf_noise_fermions.py`, jobs 65390550 and 65390837; it
replaces the estimate it is attached to).

**Note (12 December 2026).** The exact Dirichlet block around the defect (option 3 below, written
here as not built) has been built since: `src/neoqcd/fermions/defect_block.py` (5 December; one
block Lambda around the defect, det D = det D_Lambda det D_rest det R, the block pseudofermion on
Lambda only), used by `orex.py` (O-REX) and `neorex.py` (NEO-REX); see doc/fermions.md sections 5h
and 5j. The study below is left as it was written.

## 0. Verdict
1. A linear map phi' = P(U') P(U)^-1 phi with exact Jacobian is identical to the factorisation
   det M = |det P|^2 det(R R^dag), R = P^-1 D_hat^dag: |det P|^2 goes into the gauge action, the remainder
   stays stochastic with psi = P^-1 phi held fixed [P]. A "phi-flow" is a choice of representation.
2. The noise is known exactly: Var_phi[dS_pf] = tr[(A-1)^2], A the relative change of N = R R^dag [P].
   It scales as (step)^2 x volume for global changes and (step)^2 x patch for local ones.
3. Only kappa jumps and deterministic gauge layers carry phi-noise; beta and bc jumps carry none [P].
4. The baseline to beat is **sub-stepping with a free phi refresh**: N solves divide the noise variance
   by N (leading order) and the sampler stays exact in all three uses [P, L]. An exact-Jacobian option
   with noise reduction g and extra cost e (in solves) pays off iff g > 1 + e.
5. Shortlist: (1) sub-stepping; (2) UV-filtered pseudofermion, P = exp(-K - K^2/2)^dag, K = 1 - D_hat:
   no solve, Jacobian exactly a plaquette term (beta -> beta + 96 kappa^4), removes the short-loop noise;
   measured gain g = 1.6-2.5 for kappa jumps and 2.5-4 for a stout layer at level 2 [M];
   (3) exact Dirichlet block around the defect for NEO-REX flows, only if section 4 asks for it.
6. Measured [M] (section 4.1): for a kappa jump at fixed U the phi-noise is about 80% of the work
   variance, r = 4.3 on 4^4 (exact sigma^2) and 2.4-4.1 (errors +-2-3) on 8^4, independent of the step;
   for a stout layer r ~ 0.01 only because the untrained layer's own gauge work dominates V_U, its
   fermionic part alone has r_f = 1.5-9.

## 1. Formulation
### 1.1 Joint map and work
Target at protocol value lambda: p(U, phi) = exp(-S_g(U) - phi^dag M(U)^-1 phi) / Z, M = D_hat^dag D_hat,
Z = pi^n int dU det M exp(-S_g), n = 6V (even sites x spin x colour, complex). A triangular joint map

    (U, phi) -> (U', phi') = (T(U), G(U, phi)),   Jacobian = J_T(U) x J_G(U, phi),
    W = S(U', phi') - S(U, phi) - log J_T - log J_G,        S = S_g + S_pf.

J_G is the real Jacobian of phi -> G at fixed U; for a complex-linear G = L(U) phi it is |det L|^2.
Jarzynski/Crooks hold on the joint space for any such bijection with exact J_T, J_G [P].

- G = 1 (option a): W_f = S_pf(U', phi) - S_pf(U, phi). With phi = D_hat^dag(U) eta (heat bath),
  W_f = eta^dag (A - 1) eta, A = D_hat M'^-1 D_hat^dag (hermitian, positive, det A = det M / det M').
- Exact conditional transport G* = D_hat'^dag D_hat^-dag phi: S_pf is unchanged, log J_G = log det M' -
  log det M, so W is the marginal work with zero noise, at the price of the determinant ratio [P].

### 1.2 Linear maps are factorisations [P]
Let P(U) be invertible, D_hat^dag = P R, psi = P(U)^-1 phi. Then d phi = |det P|^2 d psi and
S_pf = |R^-1 psi|^2 = psi^dag N^-1 psi with N = R R^dag = P^-1 M P^-dag. In the variables (U, psi)

    p(U, psi) ~ exp(-S_g(U) - S_ex(U) - psi^dag N(U)^-1 psi),     S_ex = -log |det P(U)|^2,

and G_P(U, phi) = P(U') P(U)^-1 phi is "psi held fixed", with log J_G = S_ex(U) - S_ex(U'). So
W = dS_g + dS_ex - log J_T + psi^dag (N'^-1 - N^-1) psi. Consequences:
- the joint target is ours to choose: any representation det M = exp(-S_ex) prod_k det N_k with its own
  fields psi_k is valid, also two-sided ones (even-odd is already one; D_hat = L C U with unit-triangular
  L, U gives psi^dag (C^dag C)^-1 psi), which are not linear maps of the original phi;
- only the *variation* of P along the map matters. A P that does not change (U-independent, or a heavy
  operator at fixed kappa_h in a kappa jump) gives G = 1 and exactly the same noise (section 2.5);
- HMC blocks need no change: a trajectory with its own internal phi leaves the marginal p(U) invariant,
  and drawing psi ~ p(psi | U) afterwards (psi = P^-1 D_hat^dag eta, S = |eta|^2, no solve) leaves the
  joint invariant. The representation used in the work need not be the one used inside the HMC.

### 1.3 Exact statistics of the noise [P]
psi from the heat bath at U: W_f = eta^dag (A - 1) eta, A = R^dag N'^-1 R, with eigenvalues a_i = those
of N'^-1 N (generalised eigenvalues of the pair N, N'). With |eta_i|^2 ~ Exp(1):

    E[W_f] = sum (a_i - 1),   Var[W_f] = sum (a_i - 1)^2 = tr[(A-1)^2] =: sigma^2,
    cumulant_k = (k-1)! sum (a_i - 1)^k,       E[exp(-t W_f)] = prod 1/(1 + t (a_i - 1)).

- t = 1: E[exp(-W_f)] = 1/det A = det N'/det N (unbiased). Exact marginal value: W_ex = sum log a_i.
- noise nu = W_f - W_ex: E[nu] = sum (a_i - 1 - log a_i) = sigma^2/2 + O(3rd), the dissipation added by
  the noise; the Gaussian relation <W_d> = Var/2 holds at leading order.
- t = 2: E[exp(-2 W_f)] = prod 1/(2 a_i - 1): the weight has finite variance iff all a_i > 1/2 (same
  condition as in [L: 1204.1306]). Exactly, E[w^2]/E[w]^2 = prod a_i^2/(2 a_i - 1) ~ exp(sigma^2).
- leading order in the change: N'^-1 N = 1 - N^-1 dN, so sigma^2 = tr[(N^-1 dN)^2]: the squared
  affine-invariant (Fisher-Rao) distance between N and N'. For P = 1: sigma^2 = tr[(e + e^dag)^2],
  e = dD_hat D_hat^-1. For general P: sigma^2 = tr[((e - h) + h.c.)^2], h = D_hat (P^dag)^-1 d(P^dag)
  D_hat^-1: the hermitian part of the mismatch between the logarithmic variations of D_hat and P^dag.
- the noise, unlike the determinant ratio, depends on the relative gauge of U and U' [L: 1204.1306,
  "relative gauge fixing"]; an equivariant near-identity layer keeps U' = T(U) in the gauge of U.

### 1.4 What has to be exact, per use
(i) NE-MCMC / SNF weights. Exact J per sample is sufficient. It can be relaxed to: any non-negative
estimator of exp(-W_step) that is unbiased given the U path and independent across steps (random-weight
importance sampling: condition on the U path, the HMC blocks are valid marginal kernels) [P]. Fixed phi
is exactly such an estimator. Price: ESS_joint = ESS_marg/(1 + C), 1 + C = <w_ex^2 prod a_i^2/(2a_i-1)>
/ <w_ex^2>; with N_pf independent fields averaged in the weight, C -> C/N_pf [P; same law in
L: 2207.08945 App. A]. NOT sufficient: an unbiased estimate of log J (Hutchinson). exp is convex,
E[exp(X)] = exp(E X + Var X/2 + ...), a U-dependent bias that does not cancel. Debiasing (Poisson /
Russian-roulette) gives signed weights. For a linear G the non-negative unbiased estimator of |det L|^2
is again a pseudofermion: one has only moved the noise (this is what a Hasenbusch term is).

(ii) Metropolis swap (REX, NEO-REX). The valid "pseudo-marginal" form is the joint one: the auxiliary
field is part of the state, proposals are deterministic bijections with exact Jacobian, acceptance
min(1, exp(-W_a - W_b)). Averaging several estimators inside the min violates detailed balance
[L: 1204.1306 state it; the mean of forward estimates is not the reciprocal of the mean of reverse
ones, so the change of variables that proves the single-field case fails]. Products of independent
factors (sub-steps, Hasenbusch, roots) are fine. Price for Gaussian work: acceptance
erfc(sqrt((Sigma^2 + sigma_a^2 + sigma_b^2)/8)), Sigma^2 the exact (marginal) variance [L: 1204.1306].

(iii) PG training. The claim "an unbiased estimate is enough because the loss is linear in xi" is correct
under three conditions [P]: (1) the loss is linear in xi (true for `fermion_path_gradient_loss`; any
second moment, e.g. V Var(xi|t) or an ESS loss, needs two independent draws or carries the bias
Var_noise); (2) the law of the noise does not depend on U: Hutchinson with fixed Gaussian chi is fine,
"fixed phi ~ p(phi|U)" is not (value unbiased, U-gradient not: the 26 Nov remark); writing phi =
D_hat^dag(U) eta with eta fixed and differentiating through it is the marginal objective (c); (3) noise
independent of the parameters. Note: with option (a) the PINN length V Var(xi|t) includes the phi-noise;
that is the correct metric for swaps done at fixed phi, and the wrong one for the marginal.

### 1.5 Where the noise enters [P]
S_pf does not depend on beta or bc: beta and bc jumps have no fermionic work, hence no phi-noise, in
NE-MCMC and in the plain REX swap (determinant cancels, `rex.py`). Phi-noise comes only from (a) kappa
jumps and (b) deterministic gauge layers / flow steps U -> T(U), including the NEO-REX swap maps. A phi
refresh is a Gibbs step that costs no solve (S_pf = |eta|^2 afterwards), so it can precede every map.

## 2. Design space
### 2.1 Size and scaling of the noise
kappa jump at fixed U (dD_hat = (2 dk/k)(D_hat - 1)) [P]:

    sigma^2 = (2 dk/kappa)^2 tr_e[(2 - D_hat^-1 - D_hat^-dag)^2].

Hopping leading order, D_hat^-1 ~ 1 + K [E, hand count, App. A]: tr_e[(K + K^dag)^2] = 6144 kappa^4 per
even site, sigma^2_LO = 12288 kappa^2 dk^2 V (without even-odd: 384 dk^2 V; even-odd wins 25% at this
order). At kappa = 0.153, dk = 0.0015: 0.166 (4^4), 2.7 (8^4), 42 (16^4). The expansion parameter is not
small (16 kappa^2 = 0.37 per two hops, and 1/|1-k|^2 enhancement of low modes), so the true value is
larger; the infrared part is (2 dk/kappa)^2 2 tr (D_hat^dag D_hat)^-1 + ..., which grows towards kappa_c.
Measured [M]: the hand counts hold exactly (Appendix A); sigma^2 = 0.1433(15) on 4^4 (exact spectrum,
0.86 x LO: there the exact coefficient tr_e[(2 - D_hat^-1 - D_hat^-dag)^2] is 5246 kappa^4 per even site,
not 6144, the antiperiodic 4^4 box cuts the infrared) and 3.22(29) on 8^4 (1.21 x LO; 1.2-1.6 x LO over
the four dk). Larger than LO only at 8^4, and the noise per site grows from 4^4 to 8^4 by 1.4-1.9.

Gauge change at fixed kappa, with e = dD S and S = D_hat^-1:
sigma^2 = tr[(e + e^dag)^2] = 2 Re tr(dD S dD S) + 2 tr(dD S S^dag dD^dag). Only propagators between the
sites next to the changed links appear, so for a local map the noise is a local quantity, O(patch) and
independent of V, although the solve is global [P]. One link rotated by theta_a T_a:
sigma^2 ~ 16 kappa^2 theta^2 (no even-odd), ~ 256 kappa^4 theta^2 (even-odd) at leading order [E].
Measured [M] (4^4, exact, theta = 0.05-0.2): sigma^2 = 0.329(1) tr X^2, i.e. 0.165 theta^2 for
X = theta_a lambda_a / 2, 1.17 x the even-odd LO 256 kappa^4 = 0.140; quadratic in theta to 1%.

Scaling summary: sigma^2 ~ c (step)^2 x (V or patch). With n steps and a refresh in between, the total
is c step^2 V / n, the same law as the quasi-static marginal dissipation. A phi-flow changes a prefactor,
not an exponent. In the quasi-static limit the ratio is

    r = v_phi / v_U = E_U tr[(M^-1 d_lambda M)^2] / (2 tau_int Var_U[tr(M^-1 d_lambda M)]),

single-noise-vector variance of a trace over its gauge variance (tau_int in units of steps, 1/2 if the
blocks decorrelate fully) [E]; both are extensive, r is V-independent. For stochastic traces this ratio
is usually well above 1 [C for our parameters]. Measured [M] for one jump at fixed U (tau_int = 1/2):
kappa jump r = 4.3 on 4^4 (exact sigma^2 over V_U from 32 configurations, the same for the four dk) and
2.4-4.1 on 8^4 (errors +-2-3, 16 configurations); signed stout layer r_f = 1.5-9 for the fermionic part
of W alone.

Existing numbers [E; lognormal weights, variances extensive and quadratic in the step, different
ensembles]. 8 steps on 4^4: W_d = 0.017 and ESS 0.966 both give Var(W) = 0.035. The LO noise predicts
0.166/8 = 0.021. Abbott et al. (2401.10874) quote ESS 28% for direct reweighting over the same kappa
interval on 8^4 with the exact determinant: marginal Var = 1.27, i.e. 0.08 at 4^4 and 0.010 over 8
decorrelated steps. Sum 0.031 against 0.035 measured: consistent, with the phi-noise about two thirds
of the work variance, r ~ 2. The same numbers predict Var ~ 0.25 (ESS ~0.78) for the single jump; the
measured 0.48 is lower (tails, or the 256 samples: Var = -ln 0.48 = 0.73 would imply >= 0.09 at 8
steps), so no split should be read from it. For a single fixed-phi jump on 8^4 they predict
Var ~ 1.3 + 16 x 0.17 ~ 4, an ESS of a per cent against 28% with the exact determinant; the 48% of
their flow (exact determinant too) is not comparable with a fixed-phi ESS.
Measured [M], dk = 1.5e-3: on 4^4 the marginal variance is 0.032 (exact determinant, not 0.08),
sigma^2_phi = 0.143, ESS_joint 0.839(14) against ESS_marg 0.973(7) (predicted 1 + C = 1.150 gives 0.846);
on 8^4 V_U = 1.16(44) (consistent with 1.27), sigma^2_phi = 3.22(29), V_tot = 4.3(6), ESS_joint
0.090(29) (lognormal would give exp(-4.3) = 1.4%; 256 samples bias a small ESS upward), ESS(16) 0.48(10), fitted ESS_inf 0.57(14). The 8-step
protocol on 4^4 has 8 x 0.0022 = 0.018 of phi-noise against the pilot's Var(W) = 0.035.

### 2.2 Families of P with exact determinant
| P | det | apply P, P^-1 | what stays stochastic | verdict |
|---|---|---|---|---|
| unit-triangular in a site/colour/spin ordering (shears, coupling masks, ILU, SSOR; even-odd is the 2-colour case) | 1 | substitution; parallel only with few colours | all of det M, with another estimator | analytic choices are no better at leading order than exp(-K^dag) below, which also has det 1 and removes the whole O(K) term; learned ones: 2.6 |
| exp of a sparse covariant operator, P = exp(B(U)) | exp(tr B): on-site part and short closed loops | Taylor series, ~18 terms, no solve | loops longer than those in B | recommended (2.3) |
| split hops, prod_mu,+- (1 - kappa H_mu^+-) | straight Wilson/Polyakov lines | substitution along mu | corner terms at O(kappa^2) | not better than even-odd |
| Dirichlet blocks D_hat_bl^dag | prod_blocks det D_Lambda: dense LU | block solves | Schur complement on block boundaries | for local maps (2.4) |
| heavier mass D_hat(kappa_h)^dag | not tractable | one heavy solve | needs a second field | no (2.5) |
| polynomial p(K) (truncated hopping, multiboson-like) | prod_j det(K - z_j): not tractable | cheap | - | no; use exp(polynomial) |
| on-site matrices A(x) from invariant context | prod_x det A(x) | trivial | - | building block of learned maps (2.6) |

### 2.3 UV-filtered pseudofermion (exponential filter)
K = kappa^2 H_eo H_oe = 1 - D_hat on even sites (only `apply`/`apply_dagger` of the existing operator).
Loop identity det(1 - K) = exp(-sum_j a_j tr K^j) det[(1 - K) exp(sum_j a_j K^j)]
[L: de Forcrand hep-lat/9809145, eq. 2, for the multiboson algorithm]. Take

    P(U) = [exp(-a_1 K - a_2 K^2)]^dag,   Taylor values a_1 = 1, a_2 = 1/2,
    S_ex = -log|det P|^2 = 2 Re tr_e(a_1 K + a_2 K^2) = 2 a_2 Re tr_e K^2        (tr_e K = 0),
    tr_e K^2 = -32 kappa^4 sum_p Re tr U_p  (+ 128 kappa^4 sum_mu s_mu sum_lines Re tr L_mu if L_mu = 4).

tr_e K = 0 because a backtracking hop carries (1 - gamma)(1 + gamma) = 0; the plaquette spin trace is -8
[P, App. A]; s_mu is the fermion boundary sign and the winding-line term (4^4 test lattices only) is a
hand count, confirmed against the dense 4^4 matrix for both time boundary conditions [M]. With a_2 = 1/2 the exact factor is the known shift
beta -> beta + 96 kappa^4 (0.053 at kappa = 0.153), unweighted by the defect. Properties:
- level 1 (a_2 = 0): |det P| = 1 exactly, no gauge term at all; level 2 adds the plaquette term;
- gauge covariant (a function of K), exactly invertible (exp(+...)), Jacobian exact to the Taylor
  truncation (machine precision, well below the CG tolerance);
- cost: X v = (K + K^2/2) v is 2 applications of K; 18 terms; two exponentials per evaluation
  (P(U)^-1 in the refresh, P(U') in the map): ~72 K-applications against ~300 for a 150-iteration
  solve: e ~ 0.25 (level 1: 0.12). No extra solve: S_pf(U', P(U') psi) is the usual one. Measured [M]:
  18 terms per exponential at level 1 and 20.5 at level 2 (series to rounding), e = 0.09 (level 1) and
  0.16-0.22 (level 2) on 8^4 with ~200 CG iterations per solve, 0.25 and 0.58 on 4^4 (70-80 iterations);
- remaining noise. For a kappa jump everything is a function of K [P]:
      e - h = -(2 dk/kappa) K [1 - a_1 + (a_1 - 2 a_2) K + 2 a_2 K^2] / (1 - K)
  i.e. amplitude K^3/(1-K) per mode instead of K/(1-K) (level 1: K^2/(1-K)). For a link change the
  mismatch is O(dK K^2) as well (checked to second order with the non-commuting terms) [P].
  Path-counting estimate ||kappa^n H^n||^2 ~ 12 (16 kappa^2)^n per site (exact for n = 1, 2): the
  incoherent part of the variance drops by (16 kappa^2)^2 ~ 0.14 at level 1 and (16 kappa^2)^4 ~ 0.02 at
  level 2 [E]. Modes with |k| -> 1 (infrared) are untouched: after filtering the noise is infrared
  dominated, and the total gain is 1/(infrared fraction), unknown until measured [C]. Measured [M]
  (g = sigma^2 / sigma^2_R, same eta): kappa jumps, level 1 1.22 and level 2 1.61 on 4^4 (exact, every dk),
  1.35-1.74 and 1.62-2.52 on 8^4; signed stout layer rho = 0.005-0.04, level 1 2.6-3.2 and level 2
  3.1-4.0 on 4^4, 2.0-2.7 and 2.5-3.3 on 8^4. Far below the 7 and 50 of the incoherent count: the
  remainder is infrared. E[exp(-dS^R - dS_ex)] = det M'/det M checked with the loop S_ex within errors (1-2% kappa, 4-13% layer);
- (a_1, a_2) can be tuned per step by minimising the measured sigma^2 (de Forcrand tunes them; Taylor
  values are the heavy-quark limit [L]); a_1 costs nothing in the Jacobian. Measured optimum [M] (dense
  4^4 grid a_1 = 0..1.5, a_2 = 0..1): kappa jump (0.5, 0.5), g = 2.60 (8^4: 2.13(23)); stout layer
  (0.75, 0.5), g = 4.02 (8^4: 3.35(40)). Level 3 needs tr K^3
  (six-link loops with spin traces): possible, not a first step.

### 2.4 Dirichlet blocks (domain decomposition)
det D = prod_Lambda det D_Lambda x det R, R on the block boundaries (`ddhmc.py` docstring, Luescher's
eq. 3.5; FKL use the same split [L]). As a map: G = D_hat_Lambda'^dag D_hat_Lambda^-dag on the blocks whose
links changed, identity elsewhere; Jacobian = ratio of dense block determinants. Two representations of
the remainder, same determinant: (a) full space, psi = P^-1 phi, one normal solve (nothing from the Schur
code); (b) phi_R on the boundary sites only (`SchurTwoFlavour`), 1 full solve per action + 2 block solves
per refresh. Restricting the field to the sites that the cut hops read can only lower the noise: there
R'^-1 R = [[B_bb, 0], [B_ib, 1]] and tr[(A-1)^2] = tr X^2 + tr Y^2 + 2 tr[(1+X) Y] >= tr X^2 with
X = B_bb^dag B_bb - 1, Y = B_ib^dag B_ib >= 0 [P]; FKL restrict the noise to the boundary too [L]. The
further reduction to one colour of boundary (the code's phi_R) is a step of the even-odd kind, for
which this inequality does not apply [C].

Dense LU of one block b^4, complex, 12 components per site ((2/3) n^3 complex multiply-adds, x8 for real
flops; inverse for the gradient: 2 n^3 in total):

| block | n full | n even-odd | LU full | LU even-odd | memory full / e-o |
|---|---|---|---|---|---|
| 2^4 | 192 | 96 | 4.7e6 | 5.9e5 | 0.6 MB / 0.15 MB |
| 4^4 | 3072 | 1536 | 1.9e10 | 2.4e9 | 151 MB / 38 MB |
| 8^4 | 49152 | 24576 | 7.9e13 | 9.9e12 | 38.7 GB / 9.7 GB |

A Dirichlet block has no wrap-around, so it is block tridiagonal in time: slice LU costs ~(8/3) b (12 b^3)^3
= 4.8e9 (4^4) and 5.0e12 (8^4) with 0.6 GB per slice block at 8^4. Assuming 1-3 Tflop/s in fp64 on an A100
[E, to benchmark]: 4^4 even-odd ~10-50 ms per configuration (1-3 solves at 16^4, where a solve is
~14 ms per configuration in a batch of 16); 6^4 even-odd (n = 7776, 3.1e11) seconds; 8^4 half a minute
to minutes and no batching. 4^4 (or 4^3 x 6) is the only size usable per layer or per swap.

What it removes. Local map with all changed links inside one block at distance d from its boundary:
the block factor is exact and R changes only through boundary-to-boundary block propagators. In the 2D
Schwinger model the variance of the remaining global step was fitted as A V exp(-2.4 d m_PS)/(m_PS
beta^3/2) [L: 2201.02216]; in 4D with d = 1-2 the decay is not established [C]. Global maps (kappa jump,
global layer): the block factor captures only loops inside a block (56% of the plaquettes for 4^4,
25% for 2^4; the UV filter has 100% of them for free), links near the boundary are unsuppressed and their
fraction is large for small blocks; expected gain a factor ~2 [C]. So blocks are for defect-local flows.
Measured [M] (8^4, 4^4 blocks, `BlockTwoFlavour` / `SchurTwoFlavour`, gain = sigma^2_plain / sigma^2_Schur,
what an exact dense block factor would leave): kappa jump 1.08(15) (Schur/block variance 1.85); global
stout layer 1.70(17) (1.40); stout layer on the links at block distance d = 1 only 2.77(49) (0.74);
d = 2 (the 2^4 core) 36.5(6.0) (0.031). The d = 1-2 decay is steep: only changes in the block core gain.

### 2.5 Heavier mass (Hasenbusch) inside the work
P = D_hat(kappa_h)^dag has Jacobian det M_h'/det M_h, itself stochastic: a second field, total noise
sigma_h^2 + sigma_r^2 against sigma^2 = ||x_h + x_r||^2 when the log-variations of the two factors
commute and add. Then the gain is <= 2 for two factors, reached only for a balanced split [P in the
commuting case, E otherwise]. Two exact statements: (1) kappa jump with kappa_h fixed: the heavy
term does not change and N_r'^-1 N_r is similar to M'^-1 M: the noise is identical, zero gain [P];
(2) UV-type link changes sit almost entirely in the heavy factor, which is still stochastic: no gain [E].
Measured [M]: (1) holds sample by sample (gain 1 to 1e-13); for a stout layer (rho = 0.02) the gain is
1.34 / 1.51 / 1.70 (4^4 exact) and 1.34 / 1.79 / 1.49 (+-0.2, 8^4) at kappa_h = 0.14 / 0.13 / 0.11:
below 2, and below the UV filter's 3-4 at no solve.
A chain of moving intermediate masses is sub-stepping (2.7) under another name. Useful only after the UV
filter, to halve an infrared remainder at the price of one heavy solve; not a first step.

### 2.6 Learned maps
What the literature does [L]: Abbott et al. model p(phi|U) from a Gaussian base with layers
phi_a' = A(x) phi_a + PTCN[U, phi_f] (active/frozen split by checkerboard or spin projectors, A and the
stencil weights from a gauge-invariant context network, exact Jacobian prod |det A(x)|^2): "unit-
triangular x on-site" in the table. From scratch this must learn all of D_hat^dag, infrared included.

Here only the increment along a small step is needed, G = P(U') P(U)^-1, and P must be cheap to invert.
The natural lightweight class is the exponential layer, P = exp(B_theta(U)), B a sparse gauge-covariant
operator (on-site spin matrix A(x) from invariant context + parallel-transported hops with learned
coefficients; the UV filter is the two-parameter member B = -(a_1 K + a_2 K^2)^dag):
- exact Jacobian exp(2 Re tr B): only the site-diagonal part of B contributes (sum_x tr A(x), plus
  closed loops if B contains explicit multi-hop products); no masks, inverse = exp(-B);
- cost ~18 applications of B per exponential, no solve. I did not find this layer in the papers opened.
PG residual of the joint flow with velocity F on U and F_phi = (d_F P) P^-1 phi on phi (X = M^-1 phi):

    V xi_f = -X^dag (d_F M) X + 2 Re[X^dag (d_F P) P^-1 phi] - 2 Re tr[P^-1 d_F P]            [P]

(the three terms: F.grad_U S_pf, F_phi.grad_phi S_pf, -div_phi F_phi). Checks: P = D_hat^dag makes the
first two cancel and leaves -F.grad log det M (option c); P = exp(B): the trace is d_F(2 Re tr B)
= -F.grad S_ex, exact (a plaquette force for the UV filter: the existing gauge term with shifted beta);
blocks: tr(D_Lambda^-1 d_F D_Lambda) from the dense inverse. The middle term is a JVP through the Taylor
loop, no solve; the gradient still takes 2 solves (X, Y) as in `pg.py`. Equivalently: the unchanged PG
method on S_g + S_ex + psi^dag N^-1 psi at fixed psi. Var_psi[V xi_f] = tr[(N^-1 d_F N)^2], the same
functional as sigma^2: one measurement ranks the options for sampler and training alike.
Decisive limit: a finite-range P cannot make N invariant in the infrared; beyond the analytic filter the
gain of learned stencils is unknown [C]. Deep PTC networks are not justified before M5.

### 2.7 Alternatives without a phi-map
- Sub-stepping with refresh (FKL's interpolation [L]): split the map into N pieces along any path
  U_s (intermediate kappa; partial flow time / fractional rho), fresh field before each piece.
  sigma^2 -> sigma^2/N at N solves (leading order) [P]; exact for weights and for Metropolis (a product of independent
  factors; equivalently NE-MCMC sub-steps whose only stochastic kernel is the free Gibbs refresh; in a
  swap the reverse move must run the same path backwards, which the inverse flow does).
  The existing blocks already do this once per step; the new knob is N > 1 without an HMC block.
- N_pf fields averaged in the weight: same leading gain, weights only (1.4). Keep it as a diagnostic:
  fitting ESS(N_pf) = ESS_inf/(1 + C/N_pf) gives the marginal ESS without a dense determinant.
- n-th root with n fields: sigma^2/n at n multishift solves; exact, but needs rational approximations
  with Wilson spectral bounds (`rational.py` serves the staggered term only) and has no advantage over
  sub-stepping. [L: Alexandru-Hasenfratz needed n_b = 8-12 together with a polynomial filter.]
- Deflation: for any subspace V, det A = det A_VV x det(Schur complement), the second factor stochastic
  on the complement: valid for weights [P]; in a Metropolis test the reverse move needs the image
  subspace (clear for exact eigenspaces of A, not worked out otherwise). Building A_VV costs one solve
  per vector and per (U, U') pair. Only if M5 shows an infrared remainder carried by a handful of
  modes. No eigensolver in the package today.

Cost model. Per evaluation the plain estimator costs 1 solve and has noise sigma^2. Sub-stepping gives
(N solves, sigma^2/N). An option with noise sigma^2/g and cost 1 + e is better iff g > 1 + e, and
composes with sub-stepping. In an NE-MCMC step of cost c (HMC block, in solves) with r = v_phi/v_U, the
best number of sub-steps is N ~ sqrt(r c) and an option (g, e) wins iff (1 + r/g)(1 + e/c) < 1 + r.

## 3. Literature (what was opened, and how)
Read through an automated page reader (ar5iv/arXiv HTML; for three long pages only the first 100k
characters were processed). Equation numbers are as reported by that reader.
- Albergo et al., arXiv:2106.05934 (2D Yukawa, staggered, 16x16; first 100k chars). Four exact schemes:
  phi-marginal (determinant exact, or a pseudofermion estimate that "can be extremely noisy"), Gibbs
  (phi exact from its conditional, flow on the field given phi), autoregressive q(field) q(phi|field)
  with a deep *linear* flow on phi of tractable det(W W^dag) (bidiagonal blocks), fully joint.
  Acceptance 92 / 60 / 53 / 37% at g = 0.1: the more of phi the model carries, the worse. Here: option (a)
  is their Gibbs scheme with a map on U; a linear phi-flow is their conditional, for the increment only.
- Abbott et al., arXiv:2207.08945 (2D U(1), SU(3), N_f = 2). Joint q(U) q(phi|U), exact Jacobians, layers
  as in 2.6; D-tilde = D would be exact but needs the determinant. Schwinger L = 16: joint ESS ~5%
  against marginal ~35%; 2D SU(3): ~3%. Even-odd and Hasenbusch (3 terms) to lower the condition number
  of each monomial; N_pf draws averaged in the weight, ESS(N_pf) law of App. A. Here: their problem is
  the whole conditional, ours is its change over a small step.
- Abbott et al., arXiv:2208.03832 (4^4, N_f = 2, beta = 1, kappa = 0.1). 48 gauge + 36 pseudofermion
  layers (spin-projector and even/odd masks); ESS ~0.1 with 512 pseudofermion draws per gauge field.
- Abbott et al., arXiv:2401.10874. Model C, kappa 0.153 -> 0.1545 at beta = 5.6, 8^4: ESS 48% (28% by
  direct reweighting) with the EXACT determinant in the weights; no pseudofermion flow ("one must
  combine these flows with pseudofermion flows").
- Finkenrath, arXiv:2201.02216 (Schwinger). Flow on links inside subdomains, exact determinants, Schur
  factorisation and a hierarchy of accept/reject filters; no map on pseudofermions; variance law of 2.4.
- Finkenrath, Knechtli, Leder, arXiv:1204.1306 (4D QCD; first 100k chars). Closest prior art for the
  sampler: acceptance min{1, exp(-|M eta|^2 + |eta|^2)}, M = D'^-1 D; noise variance <sum (lambda_k-1)^2>,
  condition lambda > 1/2; Schur complement on 4^4 and 2^4 blocks, relative gauge fixing, interpolation
  in N steps (variance ~1/N), the remark on averaging. At N = 96: ~2200 inversions per configuration
  against 120 for DD-HMC.
- Alexandru, Hasenfratz, hep-lat/0207014 (staggered). Stochastic Metropolis with an exactly traced
  polynomial filter Omega_r = Omega exp(-2 f(Omega)) and n_b-th roots; no before/after numbers.
  de Forcrand, hep-lat/9809145: the filter identity; 8^4 Wilson N_f = 2: multiboson degree 20 -> 7,
  Delta beta = 0.166. Abstract only: Knechtli, Wolff, hep-lat/0303001; arXiv:2502.00263 (nothing on phi).
- Bonanno et al., arXiv:2404.14151 (N_f = 2+1 rooted staggered, RHMC). Defect on the gauge action only,
  "the variation of the action only involves the gauge sector": no determinant in the swap. Already
  carried over (`rex.py`); it is why plain REX has no phi-noise.
- Tomiya, arXiv:2609.15959 (Sep 2026, Schwinger; first 100k chars; later than my training data, known
  only from this reading). Stochastic transport of phi at fixed U from a Gaussian prior, positive
  unbiased weights, no Jacobian; Var(log W) = Tr H^2; 2K + 1 = 513 shifted solves per field.
- SNF / Jarzynski with dynamical fermions: two searches found none (pure gauge and CP^N-1 only), as the
  plan states. Luescher hep-lat/0409106 was not re-opened (quoted via `ddhmc.py`).

## 4. First measurements (4^4 and 8^4 ensembles, debug queue)
Common definitions. Configurations U_c (c = 1..N_c >= 16, equilibrium at beta = 5.6, kappa_0 = 0.153; 4^4
and w8f). Maps tau: (k) kappa jump kappa_0 -> kappa_0 + dk, dk in {1.5, 0.75, 0.375, 0.1875}e-3, U' = U;
(l) one layer U' = T(U): signed stout at rho in {0.5, 1, 2, 4}e-2, and each trained SNF layer;
(f) an Euler step U' = exp(i dt F) U of the PG velocity field of each rung, three values of dt.
For k = 1..K (K = 16): eta_k complex Gaussian on even sites, phi_k = D_hat^dag(U_c) eta_k,
dS_ck = S_pf(U'_c, phi_k; kappa') - |eta_k|^2 (one solve). W_ck = dS_g(c) - log J_T(c) + dS_ck.

- M1 (4^4, dense, `exact.log_det_two_flavour`): W_ex(c) = dS_g - log J_T - log[det M'(U')/det M(U)];
  nu_ck = W_ck - W_ex(c). Report ESS_marg (from W_ex), ESS_joint (from W_c1), their ratio 1/(1 + C);
  checks mean_k exp(-nu_ck) = 1 and mean nu = sigma^2/2; the spectrum a_i of A from the dense
  generalised eigenproblem: sum (a_i - 1)^2 against M2, min a_i (> 1/2?), prod a_i^2/(2 a_i - 1).
- M2 (any volume): sigma^2_phi(c) = unbiased sample variance of dS_ck over k; sigma^2_phi = mean over c.
- M3: V_tot = Var over (c, k) of W; V_U = Var_c[mean_k W_ck] - sigma^2_phi/K; r = sigma^2_phi/V_U.
  Also w_c(N) = exp(-dS_g + log J_T) mean_{k<=N} exp(-dS_ck), ESS(N) for N = 1, 2, 4, 8, 16 and the fit
  ESS_inf/(1 + C/N): ESS_inf is the ceiling of any phi-flow at 8^4 without a dense determinant.
- M4 scaling: sigma^2_phi against step (expect step^2), against V (4^4 -> 8^4: x16 for global maps, x1
  for a layer masked to a fixed patch), and against 12288 kappa^2 dk^2 V for the kappa jump.
- M5 after an exact factor, same eta_k:
  (filter) phi'_k = P' P^-1 phi_k with P' at (U', kappa'), dS^R_ck = S_pf(U', phi'_k) - |eta_k|^2,
  sigma^2_R = Var_k; S_ex = 2 a_2 Re tr_e K^2 (dense trace on 4^4, plaquette sum on 8^4); check on 4^4
  that mean_k exp(-dS^R - dS_ex) reproduces the determinant ratio; levels 1, 2 and a scan of (a_1, a_2);
  (blocks) 8^4 with `BlockDecomposition(4^4)`: Var over refreshes of dS for `BlockTwoFlavour` (the part
  an exact block would remove) and for `SchurTwoFlavour` (what remains), for (k), a global (l), and (l)
  masked to links at distance d = 1, 2 from the block boundary; existing classes, no new operator;
  (heavy) Var[dS_heavy] + Var[dS_ratio] with `HeavyWilsonTerm`/`RatioWilsonTerm`, kappa_h in
  {0.14, 0.13, 0.11}, as a check of 2.5.
- M6 (PG pilot, per rung): Var_phi[V xi_f | U] from K refreshes at fixed U (one solve each: X and s)
  against Var_U[V xi]; by 2.6 it equals lim sigma^2_phi(dt)/dt^2 of map (f).
Cost: 8^4, 16 configurations in one batch, K = 16, ~20 maps: a few hundred batched solves, one debug job.

Decision rules. r < 0.2 for layers and rungs: no phi-flow, at most N = 2 sub-steps. r > 1: sub-stepping
now, and build the filter if g = sigma^2_phi/sigma^2_R > 2 at level 2 (level 1 if it already gives
most of it). Blocks only if, for the masked layers, Var[Schur] << Var[block] at d <= 2 and the filter
leaves g < 3 on the defect patch. If min a_i < 1/2 on 4^4 for a step in use: shorten the step first.

### 4.1 Results [M]
`main/measure_pf_noise_fermions.py` (jobs 65390550 and 65390837; tables in its results.json /
table.csv). Ensembles: 4^4, 32 chains thermalised from cold (180 trajectories, P = 0.5755(6) from
trajectory 30 on); 8^4 w8f, the 16 chains of the fused-kernel validation run (trajectory 500,
P = 0.5664(7) against openQCD 0.5661(5)). K = 16 refreshes per configuration, bootstrap errors over
configurations; maps (k) and (l) only (the PG map (f) is measured with the PG pilot).

| volume, map | sigma^2_phi | V_U | r | ESS_joint | ESS(16) | ESS_inf (C) | ESS_marg |
|---|---|---|---|---|---|---|---|
| 4^4, dk 1.5e-3 | 0.146(12), exact 0.1433 | 0.038(12) | 3.9(2.1); exact 4.3 | 0.839(14) | 0.959(10) | 0.966(10) (0.15) | 0.973(7) |
| 4^4, dk 1.875e-4 | 0.00223(16) | 0.00056(22) | 4.0; exact 4.5 | 0.997 | 0.999 | 0.999 | 1.000 |
| 4^4, rho 0.02 | 1.90(11), exact 1.84 | 116(32) | 0.016(5) | 0.009(22) | 0.032(47) | 0.04(6) | 0.032(45) |
| 8^4, dk 1.5e-3 | 3.22(29) | 1.16(44) | 2.8(3.2) | 0.090(29) | 0.48(10) | 0.57(14) (5.5) | - |
| 8^4, dk 1.875e-4 | 0.049(5) | 0.020(9) | 2.4(1.9) | 0.935(8) | 0.979(7) | 0.982(7) | - |
| 8^4, rho 0.02 | 35.6(3.7) | 3600(970) | 0.010(5) | 0.005(6) | 0.06(5) | - | - |

Exact law on 4^4: mean exp(-nu) = 1 within its error (2% for the kappa jumps, 7-24% for the layers), mean
nu = sigma^2/2 to O(3rd) (0.065(21) against 0.072 at dk = 1.5e-3), min a_i >= 0.97 for every kappa step and
0.79 at rho = 0.04 (no step needs shortening); ESS_joint/ESS_marg = 0.862 against the predicted
1/(1 + C) = 0.870 at dk = 1.5e-3 (for the layers ESS_marg ~ 0.03 from 32 configurations is too noisy). Scaling (M4): sigma^2_phi ~ step^p with p = 2.01(5) / 2.04(6) (kappa, 4^4 / 8^4) and
2.09(5) / 2.16(9) (layer); the volume ratio 8^4/4^4 is 22-30 (kappa) and 18-25 (layer), not 16
(section 2.1: the 4^4 box suppresses the infrared). Gains of the filter, the heavy split and the blocks
are in sections 2.3, 2.5 and 2.4.

Verdict by the rules above. Kappa jumps: r > 1 at both volumes, so sub-stepping now; the filter at the
Taylor point gives g(level 2) = 1.6-1.7 (4^4) and 1.7(2) (8^4, dk = 1.5e-3), below 2; tuned to
(0.5, 0.5) it reaches 2.6 (4^4) and 2.1(2) (8^4) at e ~ 0.2: marginal, it pays (g > 1 + e) but is not the
clear factor > 2. Untrained stout layers: r ~ 0.01 < 0.2 by the rule, but only because the layer's own
gauge work dominates V_U; the fermionic part alone has r_f = 1.5-9, and the filter gives g = 3-4 there, so
for a trained layer (whose gauge work is optimised away) the filter is the first option to build. Blocks:
Var[Schur] << Var[block] only at d = 2 (0.03), not at d = 1 (0.74): only for flows confined to a block
core.

## 5. Recommendation
1. **Sub-stepping with free refresh** (N solves, noise/N). Gain: up to (1 + r)/(1 + r/N) in work
   variance per step; exact everywhere. Effort: hours. A loop in `FermionNEMCMC._jump` /
   `FermionLayerBlock` (intermediate kappa or fractional layer, `refresh`, one solve each), the same in
   the future NEO-REX swap. Risk: none for correctness; for layers the intermediate points must be
   maps the layer can evaluate (fractional rho or partial flow time).
2. **UV-filtered pseudofermion**, level 1 then level 2, (a_1, a_2) tunable per step. Gain: g in the
   short-loop part ~7 (level 1) to ~50 (level 2) [E]; measured total g [M] 1.2-1.7 (level 1) and 1.6-2.5
   (level 2) for kappa jumps, 2-3 and 2.5-4 for a stout layer (section 2.3); cost e ~ 0.09-0.22 at 8^4, no
   solve. Effort: 2-3 days. `exp_poly` on `EvenOddWilsonDirac.apply` / `HalfLatticeWilson` / the fused
   hopping kernel; a wrapper term with psi as state (action = S_pf(U, P(U) psi), refresh
   psi = P^-1 D_hat^dag eta); S_ex as a beta shift of the existing plaquette action; `PseudofermionAction`
   returning also dS/dphi = 2X for the chain rule through P; in `pg.py` the middle term of 2.6 by JVP.
   Tests against the dense 4^4 determinant. HMC blocks untouched (1.2). Decisive risk: the noise is
   infrared dominated (light quarks, large V), then g stays near 1; M5 tells before any training code.
3. **Exact Dirichlet block around the defect** for NEO-REX and bc-protocol layers (built since:
   `defect_block.py`, note at the top). Gain: only the
   boundary part of the noise survives; size unknown in 4D [C]. Cost: the solve already paid + one
   exterior solve for the refresh + a 4^4 (4^3 x 6) dense LU (1-3 solve equivalents at 16^4). Effort:
   1-2 weeks. Reuses `BlockDecomposition` masks, `BlockWilsonDirac`, `SchurTwoFlavour` /
   `FastSchurTwoFlavour` (action, refresh, Schur force with 2 full solves), `exact.assemble_hopping`
   restricted to the block for the dense factor; new: a block-plus-complement decomposition instead of
   the chessboard, the dense log-det with gradient, the PG term of the Schur action. Decisive risk: the
   patch of L_d = 3 plus a halo does not fit a 4^4-class block (6^4 costs seconds per evaluation), and
   with d = 1 the remainder may not be small.

Not to do, and why:
- exact transport D_hat'^dag D_hat^-dag in a sampler: its Jacobian is the determinant ratio (fine as the
  training objective (c) with fixed eta, never in exp(-W));
- Hutchinson (or any unbiased-in-the-log) Jacobian in weights or acceptances: biased (1.4);
- averaging several pseudofermion estimators inside a Metropolis test: breaks detailed balance;
- Hasenbusch splitting inside the work as a noise cure: zero gain for kappa jumps, about 2 at best;
- n-th roots for Wilson and low-mode deflation now: dominated by sub-stepping at equal solves;
- deep conditional PTC flows from a Gaussian base (a harder problem, joint ESS of a few per cent in the
  literature); dense 8^4 blocks; analytic unit-triangular shears (exp(-K^dag) already does their job).

## Appendix A. Hand counts to verify against the dense 4^4 matrix
H = sum_mu [(1 - g_mu) U fwd + (1 + g_mu) U^dag bwd]; H + H^dag = 2 x scalar hop, so
tr[(H + H^dag)^2] = 4 x 8 x 12 V = 384 V.
- Two-hop path norms: corner 48, straight 96 (colour included), backtracking 0; sum 48 x 48 + 8 x 96
  = 3072 = 12 x 16^2 per site; corner interference tr[G_mu G_nu G_mu G_nu] = 8, i.e. +1152 P per site
  (P = normalised plaquette): tr_e K K^dag = kappa^4 (3072 + 1152 P) per even site.
- Plaquette spin trace tr[(1-g_mu)(1-g_nu)(1+g_mu)(1+g_nu)] = -8: tr H^4 = -64 sum_p Re tr U_p and
  tr_e K^2 = -32 kappa^4 sum_p Re tr U_p = -1152 kappa^4 P per even site (L > 4). Hence
  tr_e[(K + K^dag)^2] = 2 (3072 + 1152 P) - 2304 P = 6144 kappa^4 per even site: P cancels.
- L_mu = 4: the straight four-hop path closes, tr[(1 - g_mu)^4] = 32, i.e. +128 kappa^4 s_mu Re tr L per
  winding line in tr_e K^2, plus extra interference in tr_e K K^dag (not included above).
Measured [M] against the dense matrices (4^4: 4 thermalised and 2 random configurations, both time
boundary conditions; 6^4: 2 random configurations): every count above holds to rounding, and
tr_e[(K + K^dag)^2] = 6144 + 256 w/(V/2) per even site on 4^4 (w the winding sum). The extra
interference in tr_e K K^dag on L = 4 is zero: the two straight paths to x + 2 mu = x - 2 mu carry
(1 - g_mu)(1 + g_mu) = 0 in their cross term, so 3072 + 1152 P holds on 4^4 as well.
