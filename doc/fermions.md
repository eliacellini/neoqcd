# Dynamical fermions in neoqcd (`src/neoqcd/fermions/`)

Branch `fermions`, commits `237383c` (7 November 2026) .. `4e11b4a` (12 December 2026); the plan,
`fermions_plan.md`, is `3c1b17c`.
This page describes the code as it is. The plan holds the motivation and the literature.

## 1. Scope and status

**What exists.**

- Wilson-Dirac operator, N_f = 2 (det D†D, no rooting, c_sw = 0), in D = 2 and D = 4, SU(N).
  Even-odd (Schur) preconditioning, dense-matrix tools, free-field spectrum.
- Staggered (Kogut-Susskind) operator with η phases, even-odd normal operator, free spectrum.
  One even-site pseudofermion gives N_f = 2^{D/2} (4 in 4D, 2 in 2D), with no rooting.
- Batched Krylov solvers (CG, BiCGstab, CGNE) with per-sample convergence.
- Pseudofermion actions, heat-bath refresh and analytic MD forces for Wilson and staggered.
- HMC with su(N) momenta, nested multi-time-scale leapfrog/Omelyan integrators (fermion force
  outside, gauge force inside), and the pure-gauge Wilson action with optional defect weights.
- Exact dense-determinant tools and exact-determinant Metropolis samplers (Wilson, staggered)
  for tiny lattices.
- Hasenbusch mass preconditioning for N_f = 2 Wilson (`hasenbusch.py`): heavy and ratio terms,
  three-level Hamiltonian; in `main_hmc.py --kappa-heavy`, also with the fused kernels (§5b, "Fused
  Hasenbusch"). On 2D 4×4 it saves no cost. On an A100 with the fused terms it loses at 8^4
  (0.89-0.92×) and gains at most about 10% at 16^4, about 2% with the step choices that exist (§5b).
- Clover term for Wilson (`clover.py`, openQCD convention by default): clover pseudofermion,
  small determinant det A_oo, clover Hamiltonian, exact-determinant Metropolis. It runs in
  `main_hmc.py --csw` on the reference path only (§5f).
- RHMC for rooted staggered fermions (`rhmc.py`, `rational.py`): multishift CG, Zolotarev and
  Remez rational approximations, N_f = 2 in 4D, also at light masses. In `main_hmc.py` with
  `--staggered-flavours` (opt-in); compared on GPU at 4^4 with an exact-determinant HMC (§5g).
- A fast path for N_f = 2 Wilson (`fast.py`; the default of `main_hmc.py` and `main_orex_fermions.py`
  since 12 December, "Defaults" in §5b and §5j, `--reference` for the old defaults; opt-in with
  `--fast` in the SNF and both REX drivers; `QCDAction(..., fast=True)`): half-lattice even-odd operator, lean and
  mixed-precision CG (§5b).
  (Hasenbusch, clover and RHMC are implemented and reviewed; status in `fermions_plan.md`,
  "Aggiornamento del 13/14 novembre".)
- `QCDAction`: one parametric joint action S(U, φ; λ) with λ ∈ {β, κ, bc} (Wilson) or
  {β, mass, bc} (`fermions="staggered"`). The defect `bc` enters the gauge action only
  (Bonanno et al., arXiv:2404.14151).
- Fermionic NE-MCMC (Jarzynski on the joint (U, φ)) for protocols in β, κ/mass or bc, Wilson or staggered.
- Fermionic SNF: pure-gauge stout/residual layers (trainable) before every HMC block. The S_pf
  gradient comes from a custom autograd Function, with no backpropagation through CG (first
  derivatives only). Wilson (reference and fast) and staggered (reference; the fast staggered term
  in the library); Hasenbusch, clover and the other term types are refused.
- REX on the gauge-only defect: fermionic HMC replicas and solve-free swaps. There is a
  single-process, device-safe `FermionREX` and a `distributedPT.ParallelTempering` target (tested
  on Gloo). Wilson and staggered.
- PG training of flow fields on the fermionic REX ladder (`pg.py`, `main/main_pg_fermions.py`, §5d):
  option (a), φ held fixed, two solves per chain; quenched-loss baseline; evaluation phase (flowed
  swaps, φ noise, floor).
- DD-HMC (Lüscher, `ddhmc.py`, `fast_ddhmc.py`) in `main_hmc.py --dd-blocks`, on the reference path
  and with `--fast` / `--kernel` (§5c).
- One Dirichlet block around the defect with the exact factorisation of det D (`defect_block.py`,
  §5h). O-REX with block-only protocols, options 1 and 2 (`orex.py`, `block_lattice.py`,
  `main/main_orex_fermions.py`, §5j). NEO-REX, option 1 with the pure-gauge defect patch layer
  after every jump (`neorex.py`, `main_orex_fermions.py --flow`, §5j).
- Pion correlators and the PCAC quark mass (`mesons.py`, `main/measure_mesons_fermions.py`, §5i).
- Drivers `main/main_hmc.py`, `main/main_snf_fermions.py`, `main/main_rex_fermions.py`,
  `main/main_rex_fermions_distributed.py` and `main/main_pg_fermions.py`, all with
  checkpoint/resume; `main/main_orex_fermions.py` (O-REX, NEO-REX) has no resume. Leonardo debug
  jobs `job/debug_*_fermions.sh` (§5).

**Verified only on tiny lattices.** The exact checks run on CPU in complex128 on 2D 4×4 (SU(2),
SU(3)), 2^3×4, 2^4 and 4^4 (the last only for operator-level dense checks). These checks cover
Jarzynski against exact reweighting, HMC against the exact-determinant Metropolis, and REX
against plain HMC. On an A100 the N_f = 2 Wilson HMC (c_sw = 0) is validated against openQCD 2.4.3
at 4^4, β = 1.0, κ = 0.1 and at 8^4, β = 5.6, κ = 0.153 (§5b). The N_f = 4 staggered HMC (fast and
reference paths) is validated on an A100 against an exact-determinant HMC at 4^4, β = 5.2,
am = 0.1 and 0.05 (§5e). The N_f = 2 clover HMC (reference path, `main_hmc.py --csw`) is validated
on an A100 against an exact-determinant HMC on 4 × 2^3 at β = 5.6, κ = 0.13, c_sw = 1 and 2 (§5f).
The N_f = 2 rooted staggered RHMC (`main_hmc.py --staggered-flavours 2`) is compared on an A100
with an exact-determinant HMC of det(M_ee)^{1/2} at 4^4, β = 5.2: validated at am = 0.1, at
−2.4σ in P (open) at am = 0.05 (§5g).

On A100s, `main_hmc.py` has run on the reference path, with `--fast` and with the fused kernels
(§5b). The fast path has also run in the SNF pilot (`--fast`, `job/debug_snf_pilot_fermions.sh`,
§5), and with the fused kernels in the single-process REX ladder pilot (§5) and in the O-REX and
NEO-REX runs (§5j).

**Not done.**

- DD-HMC outside `main_hmc.py`: the SNF/REX drivers and `QCDAction` do not run it (§5c, "Limits").
- Hasenbusch (or clover) terms in the SNF layers (refused by `PseudofermionAction`).
- O-REX option 3 of `orex_neorex_fermions_plan.md`, and τ_int (C·τ) of O-REX and NEO-REX (§5j;
  `TODO_fermions.md`).
- The 8^4, β = 5.6, κ = 0.1545 point (openQCD reference 0.5687(3) available) and the
  comparison with Grid. The 4^4 and 8^4 κ = 0.153 openQCD comparisons are done (§5b).
- CUDA: the distributed REX driver (`FermionREXTarget`) is tested on Gloo/CPU only (§6).
- A line-of-constant-physics protocol. The β protocols at fixed κ are algorithmic only, since
  the quark mass changes. The β interval (5.45 → 5.6) is open until t0 is measured.

## 2. Conventions

**Links and shifts.**

- `U` has shape (B, D, T, L, ..., L, N, N), complex128. Direction 0 is time, and lattice axis
  μ of a field is tensor axis 1 + μ (`lattice.axis`).
- "x + μ" is `torch.roll(f, +1, axis_μ)` (`lattice.shift(f, mu, 1)`), so in array indices
  f(x + μ) at site n is f[n − 1]. The code's forward direction runs towards decreasing array
  index.
- `U[:, mu][n]` is the link from n to n + μ̂ (array n − 1). This is the reading under which the
  `sun_utils` plaquette is gauge invariant under U_μ(x) → Ω(x) U_μ(x) Ω(x+μ)†
  (`test_fermions_lattice` checks both readings).

**Field shapes.** A Wilson field is (B, T, L, ..., L, S, N) with S = 2^{D/2}. A staggered field is
(B, T, L, ..., L, N). Dense matrices flatten in C order (site, spin, colour), with
index = (site·S + s)·N + c and sites lexicographic in (t, x_1, ...). Even-odd restrictions keep
the selected sites in lexicographic order.

**Wilson operator** (Hasenbusch/Lüscher normalisation, `dirac.py`): D = 1 − κH, κ = 1/(2m_0 + 2D).

    (Hψ)(x) = Σ_μ [ (1 − γ_μ) U_μ(x) ψ(x+μ) + (1 + γ_μ) U_μ(x−μ)† ψ(x−μ) ]

The forward hop uses projector (1 − γ_μ) and the link at x, not daggered. The backward hop uses
(1 + γ_μ) and the dagger of the link at x − μ (array n + 1). In code the colour product is
`psi @ U^T` for U ψ and `psi @ conj(U)` for U† ψ. D† = γ5 D γ5.

**Gamma matrices** (Euclidean, hermitian, index 0 = time; `gamma_matrices`):

- D = 4, chiral representation of openQCD:
  γ_0 = [[0, −1], [−1, 0]] and γ_k = [[0, −iσ_k], [iσ_k, 0]] (2×2 blocks).
  γ5 = γ_0γ_1γ_2γ_3 = diag(1, 1, −1, −1).
- D = 2: γ_0 = σ_1, γ_1 = σ_2 and γ5 = −iγ_0γ_1 = σ_3.

**Momentum space.** Plane waves are ψ(n) = e^{−ip·n} u with n the array index, so
ψ(x+μ) = e^{+ip_μ} ψ(x) and

    D(p) = 1 − κ Σ_μ [(1 − γ_μ) e^{ip_μ} + (1 + γ_μ) e^{−ip_μ}]
         = 1 − 2κ Σ_μ cos p_μ + 2iκ Σ_μ γ_μ sin p_μ,

with p_k = 2πn_k/L and p_0 = (2n_0 + 1)π/T (antiperiodic) or 2πn_0/T (periodic).

**Boundary conditions.** Space is periodic. In time, `time_sign` (−1 antiperiodic, the default,
or +1) multiplies the time links at array index t = 0 (`fermion_boundary_links`). These links
cross the boundary in both hops: the forward hop at t = 0 reads ψ(T−1), and the backward hop at
t = T−1 reads ψ(0) through U_0(t=0)†. The caller's gauge field is never modified.

**Even-odd (Wilson).** In (even, odd) block order D = [[1, −κH_eo], [−κH_oe, 1]], and
D̂ = 1_ee − κ² H_eo H_oe with det D = det D̂. D x = b is solved as D̂ x_e = b_e + κH_eo b_o
(`prepare_rhs`) and x_o = b_o + κH_oe x_e (`reconstruct`). Even-odd fields are full-lattice
tensors that vanish on odd sites. All extents must be even.

**Staggered** (`staggered.py`):

- Phases: η_μ(n) = (−1)^{n_0 + … + n_{μ−1}} in array coordinates (η_0 = 1).
- Operator: D = m + K, with (Kχ)(x) = ½ Σ_μ η_μ(x) [U_μ(x) χ(x+μ) − U_μ(x−μ)† χ(x−μ)].
- K is anti-hermitian and parity-changing, so D†D = m² − K².
- Even-odd: M_ee = m² − K_eo K_oe, hermitian positive definite for m > 0.
  det D = det M_ee and det D†D = (det M_ee)².
- Free spectrum: D†D = m² + Σ sin² p_μ on plane waves.
- Boundary conditions as for Wilson.

**Pseudofermions.**

- Wilson (`pseudofermion.py`):
  - Action: S_pf = φ†(D̂†D̂)^{−1}φ, with φ on even sites (`even_odd=False` gives the full-lattice
    version of the same theory).
  - Normalisation: ∫dφ dφ* e^{−S_pf} = π^n det(D̂†D̂).
  - Refresh: φ = D̂†η, with η complex Gaussian of density ∝ e^{−η†η} (⟨|η_i|²⟩ = 1, `torch.randn`).
    Then S_pf at the refresh links is exactly η†η (cached, no solve) and ⟨S_pf⟩ = n = V/2·S·N.
- Hasenbusch (`hasenbusch.py`, hep-lat/0107019): det D̂†D̂ = det D̂'†D̂' · det A†A with
  D̂' = D̂(κ'), κ' < κ, A = D̂D̂'^{−1}. Heavy term S_1 = φ_1†(D̂'†D̂')^{−1}φ_1; ratio term
  S_2 = χ†M^{−1}χ with χ = D̂'†φ_2, refreshed so that S_2 = η_2†η_2. Formulas and forces in the
  module docstring.
- Staggered (`staggered_pseudofermion.py`):
  - Action: S_pf = φ†M_ee^{−1}φ.
  - Refresh: φ = (D†χ)_e = mχ_e − K_eo χ_o, with χ Gaussian on all sites.
  - S_pf at the refresh links is not χ†χ (D† restricted to even rows is rectangular). It costs
    one solve, cached on first use. In `ParametricStaggeredPseudofermion` the cache is keyed on
    the links' identity and `_version`, so an in-place change of U invalidates it.

**Force convention** (`hmc.py`, `algebra.py`):

- Algebra elements are hermitian traceless X, the group element is exp(iX), and the inner
  product is tr(XY).
- Basis: T^a with tr(T^a T^b) = δ_ab (Gell-Mann/√2, Pauli/√2).
- The force of a term is the hermitian traceless F with tr(F T) = d/dt S(e^{itT}U)|_{t=0} for
  every T (per link).
- Equations of motion: dU/dt = iPU and dP/dt = −F.
- Position step: U ← exp(ihP)U (closed form for SU(2), Cayley-Hamilton for SU(3)), reunitarised
  once at the end of the trajectory.
- Momenta: P = Σ p_a T^a with p_a ~ N(0, 1), so the density is ∝ exp(−½ Σ tr P²) and
  ⟨tr P²⟩ = N² − 1 per link. H = ½ Σ_links tr P² + Σ_terms S.
- Gauge action: S_g = β Σ_x Σ_{μ<ν} [1 − w_μν(x) Re tr U_μν/N] (identical to
  `theory.Wilson_action`). Defect weights: w is the product of c = mask[0] + mask[1]·bc over the
  four links of the plaquette.

**Pseudofermion force.** Let X = M^{−1}φ, Y = D̂X, W = H_oe X and Z = (H†)_oe Y. Then

    F = 2κ² ∇Re[(Y+Z)† H (X+W)]

where ∇ is `hopping_derivative`, the projection onto hermitian traceless of iQ, with
Q = L O1 − O2 L†. Staggered: F = 2∇Re[X†K W] with W = K X.

**Wirtinger gradient for autograd** (`snf_layers.PseudofermionAction`):

- PyTorch stores G = ∂L/∂Re z + i∂L/∂Im z, so dL = Re tr(G†dU).
- Backward returns G = i F U (times grad_out). For dU = iTU dt this gives Re tr(G†dU) = tr(FT) dt.
- G is the tangent part of the gradient. The normal part is irrelevant because the layers map
  exactly into SU(N).
- Inverse: F = P_ht(−i G U†).
- Forward is one CG solve. F is computed from the same solution and saved, so later changes of
  φ or κ do not affect the backward.

**NE-MCMC bookkeeping** (`snf.py`, state x = (U, φ)). For step i:

    jump  dW_i = S(x_{i−1}; λ_i) − S(x_{i−1}; λ_{i−1})            (fixed U and φ)
    layer dW_i^L = S(U'_i, φ_{i−1}; λ_i) − S(x_{i−1}; λ_i) − log J_i  (SNF only, φ fixed)
    block dQ_i = S(x_i; λ_i) − S(x'_i; λ_i)                        (HMC block, heat)
    W + Q = S(x_n; λ_n) − S(x_0; λ_0) − log J

The pseudofermion refresh at the start of every HMC trajectory is a Gibbs step on φ inside the
block, so its change of S counts as heat, not work. Jarzynski,
⟨e^{−W}⟩ = Z(λ_n)/Z(λ_0), holds on the joint (U, φ). Z(λ) is the gauge-fermion partition function
up to a λ-independent π^n.

Jump costs: β is Δβ·S_g(U; β = 1) and bc is gauge only, both without a solve; κ (or the
staggered mass) takes one solve
(S at the old κ is known from the end of the previous block). A zero jump is exactly zero. If x_0 has no φ, φ is drawn by a heat bath at λ_0. The SNF loss is
mean(W). The HMC blocks are under no_grad, so the gradient flows only through the layers.

**REX swap** (`rex.py`). Rungs i < j hold U_a (at bc_i) and U_b (at bc_j). The determinant does
not see bc and cancels configuration by configuration, so

    ΔS = [S_g(U_a; bc_j) − S_g(U_a; bc_i)] + [S_g(U_b; bc_i) − S_g(U_b; bc_j)],   accept with min(1, e^{−ΔS})

This needs no solve and no φ. `action_table` returns the relative table S(U_b; bc_k) − S(U_b; bc_b),
which gives the same swaps as the absolute table. Labels move, configurations do not. The
ladder increases, with rung 0 the most open and the top rung bc = 1. An optional periodic
translation of the bc = 1 replica is exact for antiperiodic fermions as well; it requires a
periodic top rung (guarded). The swap uniforms come from a separate CPU generator
(`swap_generator` or `swap_seed`), so REX works with the fields on any device.

## 3. Module map (`src/neoqcd/fermions/`)

| Module | Public API |
|---|---|
| `_gauge.py` | the only import point from the pure-gauge package (sun_utils, theory, flow, smearing, utils, replica_history; `topological_charge` wraps `neoqcd.topology`, imported on first use) |
| `lattice.py` | `Geometry`, `axis`, `shift`, `parity`, `even_odd_masks`, `fermion_boundary_links`, `gauge_transform_links/field` |
| `algebra.py` | `algebra_basis`, `algebra_components`, `random_algebra`, `trace_product`, `project_hermitian_traceless`, `expi`, `unitarize` |
| `dirac.py` | `gamma_matrices`, `WilsonDirac`, `EvenOddWilsonDirac`, `dense_matrix`, `free_momenta`, `free_wilson_matrix`, `free_wilson_eigenvalues` |
| `solver.py` | `LinearOperator`, `SolverResult`, `cg`, `bicgstab`, `solve` (cgne/bicgstab, even-odd aware), `solve_normal` |
| `staggered.py` | `staggered_phases`, `staggered_epsilon`, `StaggeredDirac`, `StaggeredEvenOdd`, `solve_staggered`, `staggered_dense_matrix`, `free_staggered_(normal_)eigenvalues` |
| `hmc.py` | `ActionTerm`, `WilsonGaugeAction`, `Hamiltonian`, `WilsonGaugeHamiltonian`, `HMC`, `random_momenta`, `kinetic_energy`, `(batched_)defect_plaquette_weights`, `INTEGRATORS`, `OMELYAN_LAMBDA` |
| `pseudofermion.py` | `hopping_derivative`, `TwoFlavourWilson` (action/refresh/force/stats, `on_unconverged`), `TwoFlavourHamiltonian`, `convergence_limit`, `UnconvergedSolveWarning` |
| `fast.py` | `HalfLatticeWilson`, `lean_cg`, `mixed_precision_cg`, `FastTwoFlavourWilson`, `FastTwoFlavourHamiltonian`, `to_half`/`to_full`, `site_tables`, `colour_mul` (§5b) |
| `fast_terms.py` | fast path for staggered fermions and for Hasenbusch (Wilson), on `fast.py`: `HalfLatticeStaggered`, `FastStaggeredPseudofermion`, `FastStaggeredHamiltonian`, `FastHeavyWilsonTerm`, `FastRatioWilsonTerm`, `FastHasenbuschHamiltonian`, `to_half_staggered`/`to_full_staggered` |
| `fused.py` | opt-in fused hop kernels of the half-lattice Wilson operator (`cuda`, its host build `cpu`, `loop`; §5b): `FusedHalfLatticeWilson`, `FusedTwoFlavourWilson`, `FusedTwoFlavourHamiltonian`, `load_backend`, `backend_status`, `resolve_kernel`, `BackendUnavailable`, `KERNELS`, `LINK_LAYOUTS` |
| `fused_hmc.py` | opt-in fused kernels of the molecular dynamics (`--md-kernels`, §5b): `FusedWilsonGaugeAction`, `FusedForceTwoFlavourWilson`, `FusedCGStep`, `FusedHMC`, `FusedMDHamiltonian`, `fuse_gauge_force`, `parse_md_kernels`, `gauge_force`, `md_update`, `fermion_force`, `MD_COMPONENTS` |
| `fused_cg.py` | opt-in: one CG iteration of the half-lattice normal equation in one library call (`--cg-kernel`, doc/fermions_solver_profile.md §8): `FusedCGIteration`, `make_cg_step`, `compress_links`, `uses_12_real_links`, `load_cg_backend`, `cg_backend_status`, `CG_KERNELS` |
| `fused_hasenbusch.py` | opt-in Hasenbusch terms on the fused kernels (§5b, "Fused Hasenbusch"): `FusedHeavyWilsonTerm`, `FusedRatioWilsonTerm`, `FusedMDHasenbuschHamiltonian` |
| `krylov.py` | alternative Krylov solvers of the fast path (doc/fermions_solver_profile.md §9; only `reliable_cg` is wired into the term, `solver="rucg"`): `reliable_cg`, `bicgstab`, `cr`, `fgcr`, `SchwarzPreconditioner`, `normal_solve`, `cg_spectrum`, `lanczos_ritz`, `SOLVERS` |
| `clover.py` | `CloverWilsonDirac`, `EvenOddCloverDirac`, `TwoFlavourClover`, `CloverDeterminantTerm`, `CloverHamiltonian`, `ExactCloverMetropolis` |
| `rhmc.py`, `rational.py` | `RootedStaggeredPseudofermion`, `RootedStaggeredHamiltonian`, `ExactRootedMetropolis`; rational approximations |
| `hasenbusch.py` | `HeavyWilsonTerm`, `RatioWilsonTerm`, `HasenbuschHamiltonian` (layouts `nested`, `shared` or explicit levels), `LEVEL_LAYOUTS` |
| `staggered_pseudofermion.py` | `staggered_hopping_derivative`, `StaggeredPseudofermion`, `StaggeredHamiltonian` |
| `ddhmc.py` | domain-decomposition HMC, Lüscher hep-lat/0409106 (§5c): `BlockDecomposition`, `BlockWilsonDirac`, `DDOperators`, `BlockTwoFlavour`, `SchurTwoFlavour`, `MaskedActionTerm`, `DDHMCHamiltonian`, `DDHMC`, `ddhmc_step`; translations `translate`, `random_translation`, `luscher_translation_step`, `TRANSLATIONS`; `solve_d_system`, `cgne_d_system` |
| `fast_ddhmc.py` | fast path of the DD-HMC on `fast.py` / `fused.py` (§5c; the Schur term also serves O-REX, §5j): `FastBlockTwoFlavour`, `FusedBlockTwoFlavour`, `FastSchurTwoFlavour`, `FastDDHMCHamiltonian`, `FAST_OPTIONS` |
| `exact.py` | `log_det_two_flavour`, `assemble_hopping`, `assemble_even_odd`, `ExactMetropolis` |
| `staggered_exact.py` | `assemble_staggered_hopping`, `assemble_staggered_even_odd`, `log_det_staggered`, `ExactStaggeredMetropolis` |
| `action.py` | `QCDAction` (`fermions="wilson"|"staggered"`, `mass`), `ParametricTwoFlavourWilson`, `ParametricStaggeredPseudofermion`, `JointHamiltonian`, `bc_link_couplings`, `bc_plaquette_weights`, `PARAMETER_NAMES`, `STAGGERED_PARAMETER_NAMES`, `FERMION_TYPES` |
| `snf.py` | `FieldState`, `HMCBlock`, `FermionNEMCMC`, `jarzynski_free_energy`, `effective_sample_size`, `OBSERVABLES` |
| `snf_layers.py` | `PseudofermionAction`, `pseudofermion_action`, `joint_action`, `FermionLayerBlock`, `FermionSNF` (`layer_diagnostics`), `make_gauge_layers` (library default kind smearing, ρ = 1e-3; the driver's default is smearing_signed, ρ = 0), `SignedCouplingLayer`, `layer_conditioning`, `residual_options`, `stout_rho_bound`, `layer_diagnostics` |
| `rex.py` | `swap_action_difference`, `FermionREXTarget`, `distributed_rex_step`, `FermionREX` (`swap_generator`, `swap_seed`) |
| `pg.py`, `_gauge_cnf.py` | PG training of a flow field with fermions (§5d): `pseudofermion_pg_term`, `fermion_path_gradient_loss`, `quenched_path_gradient_loss`, `loss_actions`, `FermionCNFREXTrainer`, `DistributedFermionCNFREXTrainer`; measurements `measure_fields`, `flowed_works`, `phi_noise_sample`, `phi_floor_sample` |
| `io.py` | `save_state`/`load_state` (`.pt` + `.json` sidecar), `restore_generator`, `ObservableWriter`, `read_observables`, `write_npz`, `atomic_json_save`, `n_flavours` |
| `defect_block.py` | one block around the defect (§5h): `DefectBlockDecomposition`, `defect_block_origin`, `defect_link_mask`, `restricted_dirac`, `restricted_log_det`, `dense_schur_complement`, `FrozenSchurEstimator`; the block pseudofermion on Λ only, `FastLambdaTwoFlavour` / `FusedLambdaTwoFlavour` (`LambdaOnlyHeatBath`) |
| `mesons.py` | pion correlators and the PCAC mass (§5i): `PointPropagator`, `point_source`, `bilinear_gammas`, `meson_correlator(s)`, `local_trace`, `CHANNELS`; numpy analysis `symmetrise`, `cosh_effective_mass`, `pcac_mass`, `jackknife`, `analyse_correlators` |
| `orex.py` | O-REX with block-only protocols (§5j): `FermionOREX` (options 1 and 2, `protocol`, `protocol_step`, `update`, `schur_step`, `orex_round`), `protocol_points`, `BlockOnlyHamiltonian` |
| `block_lattice.py` | the block Λ as a small periodic lattice: the block-only O-REX updates on a sub-lattice of the block's size (`FermionOREX(block_lattice="sub")`, §5j): `BlockSubLattice`, `SubLatticeMasks`, `SubLatticeFastLambda`, `SubLatticeFusedLambda`, `SubLatticeBlockHMC`, `CompactBlockMD`, `GaugeBox`, `DRAWS` |
| `neorex.py` | NEO-REX: the O-REX protocols (option 1) with a deterministic pure-gauge defect flow layer after every jump (§5j): `FermionNEOREX`, `DefectPatchFlow`, `layer_action_change`, `STREAM_FLOW`, `FLOW_PARTS` |
| `pf_noise.py` | measurement of the pseudofermion noise in the work (doc/pseudofermion_flow.md §4; measurement only, nothing enters a sampler): `fixed_field_works`, `block_split_works`, `filter_exponential`, `filter_exact_action`, `noise_spectrum`, `noise_statistics`, `dense_work`, `appendix_counts` and helpers |

## 4. How to test

Unit tests run only on Leonardo, in a debug job, never on the Mac or on the login node (§5):
`job/debug_tests_fermions.sh`, how-to in `doc/fermions_leonardo.md`. With no unit it runs the
whole fermion suite, one `python -m unittest discover -s test -t . -p <file>` per
`test/test_fermions_*.py` (slowest first, in parallel on the job's CPUs, `OMP_NUM_THREADS=1`). The
CPU classes run in complex128 with fixed seeds; the CUDA twins run on the job's GPU.

```sh
# whole fermion suite, from the worktree on Leonardo
sbatch --chdir=$PWD -J ferm-<tag>-tests job/debug_tests_fermions.sh
# one file, with the numbers printed, without the Gloo test
sbatch --chdir=$PWD -J ferm-<tag>-rex --export=ALL,NEOQCD_TEST_VERBOSE=1,NEOQCD_SKIP_GLOO=1 job/debug_tests_fermions.sh test_fermions_rex
```

- `NEOQCD_TEST_VERBOSE=1` prints the diagnostics (sigmas, acceptances, CG counts) of the
  statistical tests. It is read by `hmc`, `hmc_fermions`, `staggered_hmc` and `rex`.
- `NEOQCD_SKIP_GLOO=1` skips the three-rank Gloo test in `test_fermions_rex`.
- `NEOQCD_SLOW=1` runs the slow statistical tests; `NEOQCD_REQUIRE_CUDA=1` turns the
  "CUDA not available" skips into failures (`test/__init__.py`).

The whole suite on the merged head of 12 December: 1092 tests ran, 28 skips, 77 units (job
66872702); the slow tests: 10 of 10 (job 66870627).

The times of the first files are wall times per file on the Mac (one thread), measured on
2026-11-07, before the tests moved to Leonardo (the whole suite then took about 5 min); "–" = not
measured. Each file's module docstring says what it checks in full.

| File | What it pins | Time |
|---|---|---|
| `lattice` | roll convention (shift reads n−1), plaquette invariant only with the code reading, boundary links flip t = 0 time links only and do not alias U, parity masks | 1s |
| `dirac` | Clifford algebra, γ5 = γ0γ1γ2γ3, literal gamma matrices, gauge covariance, γ5-hermiticity, sparse = dense (2^3×4, 4^4), flattening order, free spectrum, plane-wave momentum sign, batch independence, Schur complement and det, even-odd solve | 5s |
| `solver` | CG/BiCGstab residuals, per-sample κ convergence, b = 0 and tol = 0, conj-view rhs, breakdown, even-odd solve and fewer iterations, solve_normal | 2s |
| `free_correlators` | free pion correlator from the solver against the momentum sum, quark pole mass log(1 + m0), log det against analytic eigenvalues | 3s |
| `mesons` | C_PP, C_AP and tr S(y; y) against an independent numpy momentum sum (free field, κ 0.1 and 0.12, both source parities), PCAC mass near m0, wrong contractions detected, γ5-hermiticity against a second inversion, gauge and translation covariance, reference = fast = mixed, batch independence, CUDA twin, analysis formulas (§5i) | – |
| `staggered` | phases and their algebra, gauge covariance, K anti-hermitian, sparse = dense, free spectrum of D and D†D (detects wrong phases), parity block structure and determinants, CG with per-sample mass | 5s |
| `hmc` | su(N) basis, expi against matrix_exp (gradient at 0), unitarize, momentum normalisation, batched defect weights, gauge action = `Wilson_action`, force against finite differences, reversibility (per level), ΔH ∝ ε², SU(N) preserved, ⟨P⟩ against the HBOR heat bath (SU(2), SU(3)) | 37s |
| `pseudofermion` | dense assembly = sparse, refresh distribution, ⟨e^{−ΔS_pf}⟩ = exact det ratio (4D, 2D; pins N_f = 2), force against finite differences, hopping-derivative bilinear, ⟨force⟩ = −∇log det (pins the normalisation) | 21s |
| `hmc_fermions` | reversibility, ΔH ∝ ε², SU(N) and solver bookkeeping, HMC against `ExactMetropolis` on 2D 4×4 at κ = 0.12 and 0.22 (plaquette, log det, ⟨e^{−ΔH}⟩) | 44s |
| `staggered_hmc` | the same chain for staggered: assembly/log det, refresh, det ratios, force (finite differences, autograd, expectation), reversibility, ΔH ∝ ε², HMC against `ExactStaggeredMetropolis` (m = 0.3, 0.1) | 49s |
| `staggered_md_kernels` | staggered HMC with the `gauge_force` and `update` MD kernels = the torch chain to rounding (fast and reference, leapfrog, SU(2), each component alone, defect weights, QCDAction with a bc defect; host build, CUDA twin), kick and move counts, reversibility, `parse_md_kernels` / `fuse_gauge_force` / QCDAction guards, driver `--fermions staggered --md-kernels` (records, argument rules, defaults unchanged, resume key) | – |
| `hasenbusch` | heavy/ratio refresh gives η†η, det ratio against the exact dense det (2D), forces against finite differences and autograd, reversibility, ΔH ∝ ε², HMC against single-term HMC (plaquette, ⟨e^{−ΔH}⟩, force magnitudes, cost at equal acceptance) | – |
| `action` | S after refresh = η†η, β/κ/bc jumps against `Wilson_action`, `DefectMCMCAdapter` and dense det, Hamiltonian parameters | 2s |
| `action_staggered` | parameter names, S after refresh, β/mass/bc jumps, refresh cache after a mass change, Hamiltonian parameters, Jarzynski in mass against exact determinants, β/bc bookkeeping, staggered REX smoke test and shift invariance of the det | – |
| `nemcmc` | Jarzynski in κ (against exact det ratio) and β (against a quenched reference), W + Q bookkeeping, low-acceptance bookkeeping, constant protocol W = 0 | 57s |
| `snf` | autograd Function value and group derivative, gradient through a layer, force saved at forward, refresh-cache version key, layer work, exact Haar log-Jacobian (SU(3), 1e-14), Jarzynski with stout layers, ρ = 0 equals NE-MCMC, 20-step training smoke test | 35s |
| `rex` | local swap ΔS = full action difference, translation keeps the weight, rung plaquette = plain HMC (bc = 0 and 1), history and round trips, three-rung detailed balance, translation needs a periodic top rung, three Gloo ranks with `ParallelTempering` | 30s |
| `main_hmc` | Wilson outputs and bitwise resume, rows past the checkpoint dropped, quenched and staggered runs, argument checks | 3s |
| `clover` | T hermitian with traceless chiral blocks, the four leaves, gauge covariance, no dependence on the boundary sign, c_sw = 0 is Wilson, dense = sparse and γ5-hermiticity, tree-level continuum limit, det D = det A_oo det D̂ and the Schur solve, forces against finite differences and dense autograd (and an independent 4^4 implementation), ⟨e^{−ΔS_pf}⟩ = exact det ratio, reversibility, ΔH ∝ ε², HMC against an exact sampler on 2^4 (`NEOQCD_SLOW=1`), CUDA = CPU (operators, actions, forces, one trajectory; skipped without CUDA) | – |
| `main_hmc_clover` | `--csw` refusals, `--csw 0` = Wilson bitwise, a clover run = `CloverHamiltonian` by hand, c_sw in the resume key, `--exact-logdet` on 2^4 | – |
| `rhmc` | multishift CG against CG and dense solves, certified rational approximations (Zolotarev, Remez, small masses), r(M)φ against the dense matrix function, γ = 1 against the unrooted term, refresh distribution, ⟨e^{−ΔS_pf}⟩ = (det ratio)^γ, force against finite differences and autograd (rational and exact x^{−g}), reversibility, ΔH ∝ ε², RHMC against `ExactRootedMetropolis` (2D), the `_solve` hook and `approximation_info`; CUDA twins (multishift, heat bath, action, force, trajectory) | – |
| `main_hmc_rhmc` | `--staggered-flavours` (2D, N_f = 1): outputs and run.rhmc, first trajectory = library RHMC, bitwise resume, resume key, argument checks (`--md-kernels` refused), unrooted run unchanged, CUDA run | – |
| `rhmc_exact4d` | the 4D RHMC as the validation job builds it, and the job's exact-determinant reference, against the dense 384 × 384 M_ee on 4^4 at am = 0.05 and 0.1 (§5g, "Exact tests"): spectrum, action, heat-bath map on the unit vectors, refresh and moments of η, noise-averaged force = determinant force, the reference's action, force and reversibility, one RHMC trajectory with dense ΔH; 4^4 heat bath and force on CUDA or with `NEOQCD_SLOW=1`; `NEOQCD_RHMC_EXACT_LINKS` runs it on saved links | 2.3 min of CPU classes (one thread, Leonardo node) |
| `main_snf_rex` | NE-MCMC in κ, SNF in bc with training and resume, interrupted SNF resumes identically, residual layers, REX outputs and resume (outputs only, not physics) | 7s |
| `snf_residual` | residual layers: options and conditioning; SU(3) output, dlogJ = dense Haar log-Jacobian (static/hyper × n_pt 0, 1, 2 × mod 2, 4 in 2D, n_pt 1 in 4D 2^4), exact identity at zero step; dS_pf/dθ vs FD and dense solve, nonzero gradient at the identity; bookkeeping (κ, β, bc), identity layers = NE-MCMC, Jarzynski in κ; driver training, resume, architecture check of `--load-flow` | 50s |
| `snf_function` | `PseudofermionAction` dispatch by exact type (every supported and refused term class, the fast Hasenbusch ratio term refused), fast staggered value and gradient against the reference (weights, (B,) mass, through a signed layer), `create_graph=True` raises, the forward solve at action_tol (not solver_tol) | 2s |
| `snf_diagnostics` | the stout fold above 1/(2(D−1)) (cold 4D, ρ = 0.2) and monotone image below, `layer_diagnostics` of every kind (residual = equivalent stout ratio), driver columns, one warning per phase, CSV header upgrade on resume | 4s |
| `snf_driver_checks` | driver defaults (smearing_signed, ρ = 0), lr vs ρ_init for `smearing`, zero conditioning steps refused, ignored-option warnings, flow/pool checkpoint pair (kill between the writes resumes bitwise; inconsistent pairs refused), `--load-flow` protocol check and `--load-flow-force`, shared flow at another n-step, resume-key entries (older checkpoints with a note), skipped non-finite gradient steps | 9s |
| `snf_convergence` | `--on-unconverged` reaches the fermion term of QCDAction and FermionREX (reference and fast), NaN-sticky `SolveMonitor` and CSV summary, convergence columns of converged and `--max-iter 3` runs (raise/warn/ignore), staggered | 3s |
| `snf_layer_checks` | 4D 2^3×4 signed stout Haar log-Jacobian (batch 2, both signs of ρ, dense 1024²), weighted gradient with (B,) κ (reference and fast against dense autograd), gauge equivariance and log J invariance of every layer kind (2D, 4D), Jarzynski with a signed layer at ρ = −0.008 against the exact determinant | 45s alone, ~15s in the suite |
| `rex_convergence` | convergence columns and `--on-unconverged` of both REX drivers (single process, three Gloo ranks) | 5s |
| `rex_kernels` | QCDAction fused options (guards, selected terms), REX with each MD kernel and all = the fused-hop REX (host build, 2D and 2^3×4; CUDA twin on 4^4), fused hop = `--fast` chain, driver `--kernel --md-kernels` (argument rules, records, resume key, old keys unchanged), `--start-repeat`, `--max-run-minutes` stop and resume | – |
| `hmc_defect_weights` | defect plaquette weights with integer masks (float64, couplings not truncated) | 1s |
| `pg_kernels` | the fast sampler of the PG trainer (§5d): fused terms dispatched as fast PG terms, joint and quenched losses and gradients = `--fast` bitwise at equal links and φ, the kernel sampler = the `--fast` and reference samplers (same decisions, dH 1e-8; loose force solves 1e-6; host build, CUDA twin), bitwise resume, driver `--kernel` records, resume and refusals | 42 s (A100 node) |
| `fast` | every kernel of the fast path against the reference (`EvenOddWilsonDirac`, `solver.cg`, `hopping_derivative`, `TwoFlavourWilson`) on Haar links, 4^3×6 included (x + μ and x − μ distinct in every direction) (§5b) | – |
| `fast_terms` | the half-lattice staggered operator and term and the fast Hasenbusch terms, each against its reference class (operator 1e-13, 1e-5 in complex64; action 1e-10; force 1e-9; HMC dH 1e-8) | – |
| `fast_action` | the fast path beyond plain HMC (`QCDAction(fast=True)`, NE-MCMC, SNF and `PseudofermionAction`, REX, the signed stout layer, `--fast` of the three drivers) against the reference path at the same seeds | – |
| `force_solve_options` | `lean_cg(freeze=True)`, `FastTwoFlavourWilson(force_guess, force_tol, freeze)` and `--force-guess` / `--force-tol` of `main_hmc.py` and `main_rex_fermions.py`, on the torch code and on the host build of the fused kernels | – |
| `fused` | the fused hop kernels (`fast` fallback, `loop`, `cpu` host build, `cuda`) against `fast.py` and the even-odd reference (§5b) | – |
| `fused_hmc` | the fused MD kernels against the torch code to rounding, on the host build (CUDA twins in `job/debug_bench_fermions.sh`) (§5b, "Fused MD kernels") | – |
| `fused_hmc_main` | `main_hmc.py --md-kernels` end to end on the host build: dH within 1e-9, the same accept decisions and CG counts; `none` and `auto` without a target bitwise; the resume key | – |
| `fused_cg` | one CG iteration in one library call (`--cg-kernel`) against the reference operators and `lean_cg`, host build and CUDA, full and 12-real links (doc/fermions_solver_profile.md §8) | – |
| `fused_hasenbusch` | the fused Hasenbusch terms against `FastRatioWilsonTerm` / `FastHeavyWilsonTerm` and the reference terms, host build and CUDA twins (§5b, "Fused Hasenbusch") | – |
| `krylov` | `reliable_cg`, `FastTwoFlavourWilson(solver="rucg")` and `main_hmc.py --solver`; the measured-only solvers (`bicgstab`, `cr`, `fgcr`, `SchwarzPreconditioner`, `normal_solve`, `cg_spectrum`) | – |
| `profile_solver` | the numerical helpers of `main/profile_solver_fermions.py` on small dense problems (polynomial and minimal-residual guesses, Lanczos, block MR, flexible GCR) | – |
| `bench` | smoke test of `main/bench_fermions.py` on the CPU (2^4 and 2^3×4) | – |
| `ddhmc` | DD-HMC: block geometry, block operators and det D = det D_Ω det D_Ω* det R with dense matrices, the pseudofermion terms (stochastic determinant ratios, forces against finite differences), the DD-HMC update (§5c) | – |
| `ddhmc_translation` | the DD-HMC translations as an exact symmetry (covariance with the boundary sign moved, dense det D; hep-lat/0409106 eq. (3.9) and appendix C) | – |
| `ddhmc_fast` | `fast_ddhmc` against the reference terms of `ddhmc` (batch > 1, both time signs, double and mixed, fused hop `loop` and `cpu`); statistical checks with `NEOQCD_SLOW=1` | – |
| `main_hmc_dd` | `main_hmc.py --dd-blocks` end to end on 2D 8×8 with 4×4 blocks | – |
| `main_hmc_start` | `main_hmc.py --start-config` from another run's checkpoint (a plain HMC source, a DD-HMC run from it) | – |
| `tile_start` | `main/tile_start_fermions.py` (tiled starts, the tiling-memory check, the selection by cooled charge) and `main_hmc.py --max-minutes` | – |
| `snf_staggered` | the fermionic SNF with staggered fermions (`QCDAction(fermions="staggered")`, mass protocol) | – |
| `rex_distributed` | `main_rex_fermions_distributed.py` end to end on three Gloo ranks (one rung per rank), Wilson and staggered | – |
| `spawn` | the helper that spawns the Gloo ranks of the distributed tests (`spawn_ranks`) and its own tests | – |
| `pg` | the PG pseudofermion term ξ_f and its link gradient from two solves against dense double autograd (§5d) | – |
| `pg_fast` | the fast PG term against the reference term: ξ_f, its gradient and S_pf to the solver tolerance | – |
| `pg_loss` | the joint PG loss (`fermion_path_gradient_loss`) against finite differences and dense autograd; the κ = 0 limit | – |
| `pg_measure` | the measurements of the PG evaluation phase (`draw_pseudofermions`, `flowed_works`, …) | – |
| `pg_options` | the options inherited from the pure-gauge trainers (patch-local action, rung weights) and the quenched-loss baseline | – |
| `pg_training` | the single-process and distributed (Gloo) trainers: an epoch's outputs, the checkpoint round trip, bitwise resume | – |
| `pg_driver` | smoke tests of `main/main_pg_fermions.py` (single process and distributed): outputs, bitwise resume, refusals | – |
| `pg_review` | the mutations of the PG review that the other PG tests let through (`SurvivorTest`, `DistributedSurvivorTest`) | – |
| `pf_noise` | `pf_noise.py` against dense matrices: the filter series and the fixed-field works of every estimator (doc/pseudofermion_flow.md §4) | – |
| `defect_block` | one Dirichlet block around the defect: geometry, det D = det D_Λ det D_rest det R, the frozen-noise Schur estimator (§5h) | 60 s (job 66380032) |
| `orex_schur` | `main/measure_orex_schur_fermions.py`: the c-dependent links against the block cores, the block-only HMC update (inactive links bitwise unchanged), end-to-end runs on 2D 8×8 (§5h) | – |
| `orex` | `orex.py` (options 1 and 2) and `main_orex_fermions.py` on 2D 4×4 (§5j) | 272 s (job 66394760) |
| `orex_sublattice` | the block-only updates on a sub-lattice (`block_lattice="sub"`, `--orex-block-lattice sub`) against the full-lattice path (§5j) | – |
| `orex_compact` | the compact block MD with its gauge box and the W_gauge jumps from the defect plaquettes (§5j) | – |
| `orex_difference` | the difference form of the Schur actions (`--schur-difference`) against the default Schur term (§5j, "Schur solves") | – |
| `orex_review` | O-REX / REX checks of the review of 12 December (`orex_round` keep/replace bitwise, swap parity, Schur tolerances, `updates_per_step`) | – |
| `neorex` | `neorex.py` and `main_orex_fermions.py --flow` (§5j, "NEO-REX with fermions") | – |
| `neorex_residual` | the residual class in NEO-REX (`DefectPatchFlow` with `--nf-layer-type residual`, §5j) | – |
| `neorex_review` | NEO-REX checks of the review of 12 December (sign of ln J, the fixed-point inverse, the production option set) | – |
| `drivers_review` | regression tests of the driver findings of the review of 12 December (atomic writes, the recorded commit, resume refusals, …) | – |
| `jobscripts_review` | the job-script findings of the same review, checked on the scripts (bash and the summaries' python) | – |
| `require_cuda` | `NEOQCD_REQUIRE_CUDA=1` turns the "CUDA not available" skips into failures | – |

## 5. How to run

**Runs never go on the Mac or on the Leonardo login node.** They go to Leonardo jobs: the debug
QOS (`boost_qos_dbg`, 30 min) for tests, pilots and short thermalisations, and production for
anything longer. Sync code via git. The fermion job scripts run in
`/leonardo_work/INF26_sft/ecellini/neoqcd_test` (their `#SBATCH --chdir`); to run another checkout,
submit from it with `sbatch --chdir=$PWD` (doc/fermions_leonardo.md).

**`main/main_hmc.py`** runs B independent HMC chains as one batch.

- Fermions: `--fermions wilson|staggered|none`, with `--kappa` (Wilson) or `--mass` (staggered).
- Lattice and couplings: `--D --T --L --N --beta --time-sign`.
- Integrator: `--tau --n-steps --n-gauge-substeps --integrator omelyan|leapfrog|outer,inner`.
- Solver: `--solver-tol` (force), `--action-tol` (Metropolis), `--max-iter`, `--no-reuse-guess`,
  `--on-unconverged raise|warn|ignore` (Wilson, default raise; convergence policy in §5b).
- Fast path (Wilson, §5b): `--fast`, `--precision double|mixed`, `--colour-product`,
  `--check-every`, `--inner-tol`, `--max-outer` (all rejected without `--fast`; the last two
  need `--precision mixed`).
- DD-HMC (Wilson, §5c): `--dd-blocks b0,b1,…` (absent: plain HMC, bitwise as before),
  `--dd-translation random|luscher|odometer|none`, `--n-block-substeps` (Schur level `--n-steps`,
  gauge level `--n-gauge-substeps`, three integrator levels), with or without the fast options
  above (`--fast` runs both DD terms on the half lattice, `--kernel` the fused hop). Blocks and
  translation are in the resume key and the translation sequence in the checkpoint;
  run_meta.json `run.dd` has the active-link fraction and the Schur/block cost split.
- Rooted staggered RHMC (§5g): `--fermions staggered --staggered-flavours N_f` with N_f below
  2^{D/2} (N_f = 2 in 4D) runs `RootedStaggeredHamiltonian` (reference operator, multishift CG
  from zero), with `--rhmc-n-pf`, `--rhmc-action-approx-tol` (action and heat bath, default
  1e-12), `--rhmc-force-approx-tol` (default 1e-7), `--rhmc-{action,heatbath,force}-degree`,
  `--rhmc-margin` (default 0.01); `--solver-tol` and `--action-tol` set the multishift
  tolerances. Without the option, or with N_f = 2^{D/2}, the unrooted run is bitwise as before.
  Not with `--fast` or `--md-kernels`. The settings are in the resume key (`extra.rhmc`);
  run_meta.json `run.rhmc` has the degrees, the certified errors and the bias bound.
- Run length: `--batch --start cold|hot --therm --n-traj --meas-every --checkpoint-every`.
- Start from saved configurations: `--start-config PATH` (instead of `--start`; PATH a run directory
  or its checkpoint prefix / .pt / .json, from any `main_hmc.py` run, plain, Hasenbusch or DD) loads
  the source's gauge field bitwise, e.g. thermalised configurations for a DD-HMC run or another
  integrator. Lattice, gauge group and batch must match (an error otherwise);
  `--start-replicas i0,i1,…` (as many as `--batch`, distinct, below the source batch) picks
  replicas of a larger batch. Only the links are taken (own seed, couplings, translation state; a
  source at other couplings gets one log line). The origin (prefix, trajectory, batch, replicas,
  couplings, seed, sha256 of the .pt) is in run_meta.json `run.start` and in the checkpoint
  (`extra.start_origin`); `--start-config`/`--start-replicas` are in the resume key (`extra.start`,
  absent for cold/hot and older checkpoints), so the new run resumes only with them and never as
  the source; the default `--out` gets `_from-<source directory>`, and an `--out` whose checkpoint
  is the source is refused (`test_fermions_main_hmc_start.py`).
  A larger lattice can start from smaller thermalised configurations tiled periodically:
  `main/tile_start_fermions.py tile` writes such a checkpoint (picks by cooled charge, provenance in
  `extra.tiled`), `inspect` measures how much a run has forgotten the tiling (§5h, 16^4 ensemble).
- `--max-minutes M` stops before a trajectory that would end more than M minutes after the start
  of the process (estimate: the longest trajectory so far) and writes the final checkpoint and
  run_meta.json (`run.time_limit`, `finished: false`); `--resume` continues. Not in the resume key.
- `--exact-logdet` measures the dense log det for dense dimension ≤ `--exact-max-dim`
  (default 3072).
- Control: `--seed --device auto|cpu|cuda --out --resume --overwrite`.
- Outputs in `--out` (default `output/hmc_fermions/<name>/`):
  - `observables.csv`: one row per trajectory × replica, with the plaquette, dH, accepted,
    exp(−dH), log det, solves, CG iterations, timings and `max_residual` (largest true relative
    residual of the trajectory's solves). With `--precision mixed`, `cg_iter` is the real cost:
    complex64 inner applications plus complex128 outer applications (`run_meta.json`
    "cg_iter_definition").
  - `observables.npz`.
  - `run_meta.json`: parameters plus a Gamma-method summary, acceptance, ⟨e^{−ΔH}⟩, seconds per
    trajectory and per solve, and CG iterations per solve.
  - `checkpoint.pt/.json`.
- Resume is bitwise identical on the same device and thread count.

**`main/main_snf_fermions.py`** runs NE-MCMC or SNF on a protocol in one parameter.

- Protocol: `--protocol beta|kappa|bc` with `--initial --final --n-step` (linear) or
  `--protocol-file`.
- Mode: `--mode nemcmc|snf`; for snf, `--layers smearing_signed|smearing|residual|hyper-residual
  --rho-init --train-steps --lr --lr-warmup --grad-clip --load-flow --load-flow-force`.
  `param_abs_mean` in training.csv is the mean |parameter| the step ran with (before its
  optimizer step).
- Defaults (since 20 November): `--layers smearing_signed --rho-init 0` for `--mode snf`, the exact
  identity with a live gradient (before: `smearing` with ρ_init = lr = 1e-3, whose first Adam step
  sent every |ρ| to ≈ 0 or ≈ 2e-3 and flipped signs). `--layers smearing` (the pure-gauge |ρ|
  layer) is refused for training unless `--lr` < |`--rho-init`| (ρ_init = 0: no gradient at all).
  Residual layers whose conditioning steps d_i are all 0 (`--residual-delta step` with one step, a
  constant protocol) are the identity and are refused (training died in `loss.backward()`, and
  without training the run was NE-MCMC labelled snf). Options the layer kind ignores
  (`--rho-init` with the residual kinds or without layers, residual options given at their
  default with the stout kinds) give one RuntimeWarning; other residual values with stout layers
  exit as before.
- Residual layers (see "Residual layers" below): `--residual-n-pt --residual-mask-mod
  --residual-[no-]include-imag --residual-[no-]quadratic --residual-coeff-init --residual-coeff-max
  --hyper-time-embedding-dim --hyper-hidden-dim --hyper-depth --hyper-activation --layer-sharing
  --residual-condition --residual-delta`; refused with the other layer kinds.
- Solver and fast path: `--solver-tol --action-tol --max-iter --no-reuse-guess --on-unconverged`
  and `--fast --precision --colour-product --check-every --inner-tol --max-outer` (§5b; part of the
  resume key; also in the two REX drivers). `--on-unconverged` reaches the fermion term through
  `fermion_kwargs` (unit test, also for `FermionREX`).
- Sampling: `--batch --eval-samples`, `--n-traj` (HMC trajectories per block), `--n-between`
  (pool trajectories at λ_0 between flow runs).
- Starting pool: `--start-config` (a `main_hmc`/pool checkpoint) and `--therm`.
- Defect: `--defect-shape cube|line --defect-size --defect-time-slice --defect-space-slice`.
- Outputs:
  - `samples.csv`: W, Q, logJ, S0, S_final, solves, ESS per sample; `max_residual` (largest true
    relative CG residual of the batch's solves, decorrelation trajectories and flow, NaN-sticky)
    and `unconverged_solves` (solves above 10 max(tol, 1e3 ε)), so `--on-unconverged warn|ignore`
    leaves a trace (`SolveMonitor`, which wraps the term's `_solve` as `SolveTimer` of
    `main_hmc.py` does; the reference staggered term, which has no policy, is counted by the same
    rule). Since 28 November the split of the work, W = `jump_work` + `layer_gauge_work` +
    `layer_fermion_work` − logJ: the jumps at fixed fields (all of W for NE-MCMC), and over the
    layers S_g(U′) − S_g(U) and S_pf(U′, φ) − S_pf(U, φ) at fixed φ (`FermionLayerBlock.last_split`,
    two gauge actions, no solve). The fermionic layer part is the one that carries pseudofermion
    noise (in a β or bc protocol the only one); `summary.work_split` in run_meta.json has the means
    and variances of the three parts (rows of resumed older CSVs, NaN there, left out).
  - `blocks.csv`: per protocol step.
  - `training.csv`: per step, with `max_residual`, `unconverged_solves`, and the bijectivity
    diagnostics of the flow the step ran with: `max_abs_coeff` (max |ρ| for the stout kinds, the
    largest coefficient for the residual kinds) and `injectivity_ratio` (`snf_layers.layer_diagnostics`:
    max |ρ| / (1/(2(D−1))), or the residual contraction estimate; ≥ 1 means no bijectivity
    guarantee). A non-finite gradient norm skips the optimizer step with a line on stderr.
  - `run_meta.json`: ΔF = −log⟨e^{−W}⟩ with jackknife error, ESS, solves and CG iterations
    per sample; `summary.convergence` (training, evaluation, totals), `run.therm_max_residual`,
    `run.therm_unconverged_solves`; `run.layer_diagnostics` of the evaluated flow and
    `summary.training` maxima of the diagnostics, `nonfinite_grad_steps` (skipped optimizer steps).
    One RuntimeWarning in training and one for the evaluated (trained, loaded or resumed) flow
    when `injectivity_ratio` ≥ 1; nothing is clamped.
  - `flow.pt/.json`, `flow_prev.pt` and `pool.pt/.json` (resume). `flow.json` records the layer
    architecture (`architecture`: layer kind, residual options except coeff_init, sharing,
    conditioning modes), the protocol (parameter in `physics`, `initial`, `protocol`) and the
    per-step conditioning (c_i, d_i). `--load-flow` refuses a flow whose sidecar records another
    architecture (or has no sidecar), and one trained on another protocol (parameter, initial
    value, values, conditioning: a reversed protocol flips the sign of d_i), printing what differs,
    unless `--load-flow-force` (protocol only; the architecture must match). A shared layer
    (hyper-residual) loads at another `--n-step` (with `--load-flow-force`); per-step layers need
    the same number of steps. The residual options are also in the resume key and in
    `run_meta.json` (`run.flow_architecture`, `run.layer_conditioning`).
- Checkpoints: the flow is written first, atomically, after moving the current `flow.pt` to
  `flow_prev.pt`; then the pool, whose sidecar commits the pair. A kill at any point leaves a flow
  file of the pool's step: `--resume` picks it (from `flow_prev.pt` after a kill between the two
  writes, restored as `flow.pt`) and refuses a pair where neither matches. The resume key holds the
  physics, the layers and (since 20 November) `--n-between` and, for snf, `--train-steps --lr
  --lr-warmup --grad-clip` and `--rho-init` (stout kinds); a checkpoint without these entries is
  accepted with a printed note, and a mismatch lists the differing entries. CSVs written before new
  columns are upgraded on resume (the new columns empty).

**Residual layers** (`--layers residual|hyper-residual`, `snf_layers.make_gauge_layers(...,
kind, residual={...})`; the pure-gauge `ResidualCouplingLayer`, SU(3) only).

- Kinds, in the pure-gauge spelling of `main_nemcmc_snf.py --nf-architecture`: `residual` has
  static trainable coefficients, one layer per protocol step; `hyper-residual` takes them from a
  hyper-network of the conditioning value, one layer shared by the whole protocol (as the
  pure-gauge `_nf_layer_sharing`; `--layer-sharing per_step|shared` overrides; a per-step
  hyper-network of a constant input is only a reparametrisation of static coefficients).
- Options, with the pure-gauge names, defaults and checks (`snf_layers.residual_options`):
  `n_pt` frozen-link convolutions (default 0), `mask_mod` 2 or 4 (T and L multiples of it when
  n_pt > 0 or mod 4; in D = 2, n_pt = 1 with mod 2 adds no effective dependence and warns),
  imaginary and quadratic trace features (on), `coeff_init` (1e-3), `coeff_max` (tanh bound, 0 =
  off), hyper-network embedding/hidden/depth/activation (8/16/2/silu).
- Conditioning (`snf_layers.layer_conditioning`, `FermionSNF(condition=, delta=)`). The layer
  receives a conditioning value c (the hyper-network input: sin/cos(2^k c) and c) and a step d that
  multiplies its generator (d = 0 is exactly the identity). The pure-gauge convention passes β_i
  and Δβ; for κ (≈ 0.15, Δκ ≈ 1e-3) and bc ∈ [0, 1] that is badly scaled: the Fourier features
  barely change over a κ protocol and the layer is a near-identity (⟨log J⟩ ≈ −2e-3 at the
  default init with Δκ = 0.0075). The default is therefore the same for every protocol parameter:
  `--residual-condition time`, c_i = normalised protocol position s_i/s_n ∈ (0, 1] with
  s_i = Σ_{j≤i} |λ_j − λ_{j−1}| (i/n for a linear protocol); `--residual-delta fraction`,
  d_i = (λ_i − λ_{i−1}) / s_n, the step into λ_i (the jump the layer follows) as a fraction of the
  total variation (1/n for a linear protocol, negative for a decreasing one, exactly 0 for a zero
  step). `parameter` / `step` reproduce the pure-gauge convention (λ_i and the forward difference,
  0 for n = 1). Measured on 2D 4×4, κ 0.18 → 0.21 in 4 steps (d = 1/4): static coefficients
  1e-3 / 0.02 / 0.1 / 0.5 give ⟨log J⟩ ≈ −0.06 / −1.2 / −6 / −37, i.e. the useful range of the
  coefficients is 1e-2-1e-1 per link (intensive: the same per-link scale on larger lattices).
- Identity start and training: `--residual-coeff-init 0` is the exact identity (U′ = U bitwise,
  so the SNF reproduces NE-MCMC) and a regular point: the gradient of the work with respect to
  the linear coefficients (static) or the output layer (hyper) is nonzero there (unit test). The
  convolution weights and the inner hyper layers have zero gradient at that point (they enter at
  second order) and start moving after the first step; there is no dead point like the stout |ρ|.
  Recommended: `--residual-coeff-init 0 --lr 1e-3 --lr-warmup 5` (Adam moves every coefficient by
  ≈ lr per step, against a useful scale of 1e-2-1e-1); for hyper-residual lr ≤ 1e-3 (its output
  coefficients move by several lr per step: every hidden unit contributes). CPU check on 2D 4×4,
  κ 0.18 → 0.21 in 4 steps (NE-MCMC already at ESS 0.77, dissipated work 0.15), 20 Adam steps of
  batch 16 from the identity, paired ⟨W⟩ change on 128 fixed-seed samples: lr = 1e-3 neutral
  (−0.001 ± 0.004 for static and hyper, n_pt 0 or 2); lr = 3e-3 neutral to slightly worse; lr = 1e-2
  worse (static +0.03-0.04 ± 0.02, hyper +0.13-0.20 ± 0.03-0.04, ESS 0.77 → 0.64-0.70). So no gain is visible on
  this toy problem and larger rates overshoot; the gain has to be measured on 4^4 (debug job).

**`main/main_rex_fermions.py`** runs single-process REX.

- Ladder: `--ladder 0,0.5,1` or `--n-rep --bc-min`.
- Run: `--n-chains --steps --therm --swap-parity alternating|even_odd --periodic-translation`.
- Physics, HMC and defect options are those of the SNF driver.
- Outputs:
  - `observables.csv`: per step × rung; `max_residual` and `unconverged_solves` of the step's
    solves (all replicas; in the distributed driver gathered over the ranks, max NaN-sticky and
    sum), `summary.convergence` in `run_meta.json` (every step, thermalisation included).
  - `replica_history.npz`: labels, plaquette, trajectory_labels and exp_minus_dH in
    `replica_history` layout.
  - `run_meta.json`: round trips, flux, τ_int on the bottom and top rungs, swap acceptance per
    pair.
  - `checkpoint.*` and `rex_state.pt`.
- The swap uniforms use `FermionREX`'s separate CPU generator (`swap_generator`, seeded with
  `rex.derived_seed(--seed, 0, STREAM_SWAP)` in `main_rex_fermions.py`); the former `DeviceREX`
  workaround is gone.
- Staggered fermions: `--fermions staggered --mass` in the SNF driver (`--protocol mass|beta|bc`,
  NE-MCMC and SNF layers) and in both REX drivers, as in `main_hmc.py`; `--fast` and
  `--on-unconverged` are Wilson only there.
- Fused kernels (single-process driver only): `--fast --kernel cuda|cpu|auto|loop [--link-layout]
  [--md-kernels all|gauge_force,update,fermion_force,cg]`, the rules and records of `main_hmc.py`
  (§5b; `resolve_fused_kernel`, `resolve_md_kernels`, `run.fused_kernel` / `run.md_kernels` in
  run_meta.json). The replicas use `QCDAction(fast=True, kernel=..., md_kernels=..., md_target=...)`:
  fermion term `ParametricFusedTwoFlavourWilson` (fused hop, force and CG kernels), gauge term
  `FusedWilsonGaugeAction` (the per-rung defect weights go to the kernel) and, with "update",
  `FermionREXTarget.hmc()` returns `fused_hmc.FusedHMC`. Same chain as the fused hop alone to
  rounding (dH within 1e-9, the same accept and swap decisions: `test_fermions_rex_kernels`).
  With `--kernel` the resume key holds the request and what it resolved to (hop, MD target);
  runs without it keep their old key. The distributed driver does not take these options yet
  (it would need the same QCDAction keywords and the resolution per rank).
- `--start-config` takes a `main_hmc.py` or REX checkpoint at bc = 1 couplings; `--start-repeat`
  reuses its configurations cyclically when the run needs more (entry b ← configuration b mod n).
- `--max-run-minutes T`: stop with a checkpoint before the step that would end after T minutes
  (as the distributed driver; `finished` stays false, `--resume` continues). `--log-every k`.

**Debug jobs** (one A100, fp64, 30 min). Each resumes automatically if its checkpoint exists:

- `job/debug_hmc_fermions.sh` (`POINTS="w4 w8"`):
  - w4: 4^4 SU(3), β = 1, κ = 0.1, B = 4, 50 + 300 trajectories, exact log det every trajectory.
  - w8: 8^4, β = 5.6, κ = 0.153, 100 + 200 trajectories.
  - dd8 (optional, `POINTS="dd8r dd8"`): DD-HMC with the w8f physics (8^4, β = 5.6, κ = 0.153,
    B = 16, `--fast --kernel cuda`), 4^4 blocks (active fraction 0.094), luscher translations,
    τ = 0.5, Schur 4 × block 2 × gauge 4 steps, 200 + 300 trajectories (`_ddfused`); dd8r is the
    same chain on the reference operators for 20 trajectories (`_dd`), whose rows must reproduce
    the first 20 of dd8 (the GPU check of the fused DD path).
- `job/debug_snf_fermions.sh` (`POINTS="nemcmc snf"`), 4^4, β = 5.6, κ 0.153 → 0.1545 in 8 steps:
  - nemcmc: 100 thermalisation trajectories and 256 samples.
  - snf: starts from the nemcmc pool, 20 Adam steps with signed stout layers from the identity
    (`--layers smearing_signed --rho-init 0 --lr 1e-3 --lr-warmup 5`), then 128 samples; directory
    `snf_signed_...` (until 20 November: |ρ| stout with ρ_init = lr = 1e-3, now refused, in
    `snf_smearing_...`).
  - Both with `--fast`; output directories end in `_fast` (no old non-fast checkpoint is resumed).
  - residual (optional, `POINTS="nemcmc residual"`): static residual layers with two frozen-link
    convolutions, `--residual-coeff-init 0 --lr 1e-3 --lr-warmup 5`, 20 Adam steps, 128 samples,
    from the nemcmc pool.
- `job/debug_snf_pilot_fermions.sh` (28 November): SNF against NE-MCMC on 4^4, one lane per GPU
  (4 GPUs, `LANES="proto,n,layers,lr[,scan] ..."`), each lane: a pool thermalised from cold at λ_0
  (`therm/`), NE-MCMC on `EVAL` samples (`nemcmc_n<n>/`), optionally NE-MCMC at other step numbers
  and at `REF_N` steps (the long-protocol reference of ΔF), SNF training from the identity
  (`train/`, cut at the job's end minus `EVAL_RESERVE` and resumed by the next job: keep `TRAIN`
  fixed, it is in the resume key), and the trained flow (train step K) evaluated with
  `--load-flow --train-steps 0` (`snf_t<K>/`). NE-MCMC and SNF evaluations of a lane start from the
  same pool with the same seed: every batch begins from the same configurations and pseudofermions
  and the HMC blocks consume the same random numbers (the layers draw none), so the comparison is
  paired (`test_fermions_snf_driver_checks.PairedEvaluationTest`). Protocols: β 5.5 → 5.6 at
  κ = 0.153 and κ 0.145 → 0.153 at β = 5.6 (`BETA0 BETA1 KAPPA0 KAPPA1`, or per lane
  `proto@λ_0-λ_n`, e.g. `beta@5.4-5.6,8,stout,1e-4`); the job log ends with a table (ΔF, ESS, ⟨W⟩,
  solves and seconds per sample, the work split) and the trained parameters. A continued lane must
  keep its position in `LANES` (GPU g: seeds 100 + g, 200 + g, 300 + g), or its SNF evaluation is
  no longer paired with its NE-MCMC one.
  - Results, n = 4 steps, B = 64, 512 paired samples per evaluation (jobs 65397465 and 65398987,
    28 November; errors by delete-one-chain jackknife, paired differences by a bootstrap over
    chains). Reference ΔF (NE-MCMC, n = 32, 256 samples): 66.167(38) for β, −22.804(43) for κ.
    Every SNF ΔF agrees with it within 2.0σ (the two lowest, 66.023(61) and 66.055(47), come
    from the pool whose NE-MCMC n = 4 value is low too, 65.980(84)).
  - β 5.5 → 5.6: trained layers raise the ESS from 0.23-0.34 (NE-MCMC, n = 4, three pools) to
    0.41-0.58 and lower ⟨W⟩ on the same samples by 0.15-0.35. Signed stout, lr 1e-4, 205 steps:
    ESS 0.580(21) against 0.233(77), paired ⟨ΔW⟩ = −0.232(52), Var(ΔF) ratio 0.19 (0.20 at
    equal solves: 65 against 61 solves per sample). N σ²(ΔF) × solves per sample, the cost of
    unit error: 70 for that flow against 348 (NE-MCMC n = 4), 188 (n = 8, 128 samples) and 179
    (n = 32); training cost not included (4.9 s per step). Stout lr 3e-4 (235 steps): ⟨ΔW⟩ =
    −0.154(44), variance ratio 0.53. Static residual lr 3e-4 (195 steps): ⟨ΔW⟩ = −0.347(31),
    ratio 0.40; lr 1e-3 (165 steps): −0.224(54), ratio 0.32, and on the same pool as stout
    lr 3e-4 it is better by ⟨ΔW⟩ = −0.070(32), ESS +0.14(5).
  - Longer training does not help: stout lr 1e-4 at 400 steps against 205 steps, paired
    ⟨ΔW⟩ = +0.009(21), ESS −0.03(3); residual lr 3e-4 at 385 against 195 steps, ⟨ΔW⟩ =
    +0.029(13). The training loss (batch mean of W) reaches its plateau in 10-30 steps.
  - Stability: no non-finite gradient and no unconverged solve in any lane. The residual layer
    at lr 1e-3 grows steadily (injectivity ratio 0.045 → 0.114 over 165 steps, max |coefficient|
    ≤ 0.025) without any sign of instability; at lr 3e-4 the ratio is 0.063 after 385 steps, the
    stout layers stay at or below 0.014.
  - κ 0.145 → 0.153: almost no gain. Stout lr 1e-4 (200 steps): paired ⟨ΔW⟩ = −0.038(20), ESS
    0.266(37) against 0.226(36), variance ratio 0.68; residual lr 3e-4 (165 steps): −0.047(20),
    ratio 0.66, the same as stout on the same samples (⟨ΔW⟩ = −0.009(15)). The work variance stays
    in the jumps (for the residual flow the jump part alone has variance 1.55, W has 1.42), whose
    pseudofermion noise a gauge layer cannot remove.
  - Work split: the variance of the layer fermion part, the pseudofermion noise the layers
    inject, is 0.0093-0.0095 (β, stout lr 1e-4 and residual lr 1e-3), 0.0031 (β, residual
    lr 3e-4) and 0.0020 (κ, residual), against Var W = 0.77-1.42: at most 1.2% of it.
  - Cost of the flow: 65 solves per sample against 61 for NE-MCMC at β, 69 against 65 at κ (+6%:
    one solve per layer), 0.072-0.079 s against 0.064-0.066 s per sample.
- `job/debug_rex_fermions.sh`: 4^4, β = 5.6, κ = 0.153, a 2-link line defect, ladder bc = 0, 0.5, 1,
  4 ladders, DEO swaps with translation, 50 + 200 steps. It starts from the SNF nemcmc pool if
  present. `--fast`, directory ending in `_fast` (as `job/debug_rex_fermions_distributed.sh`).
- `job/debug_rex_fermions_ladder.sh` (4 A100, one single-process run per GPU, `--kernel cuda
  --md-kernels all`): 8^4, β = 5.6, κ = 0.153, cube defect L_d = 2 (N2 = 10 rungs) and L_d = 3
  (N3 = 14 rungs) at time slice 4, corner 3, 2 ladders per run, τ = 1 (8 × 4 Omelyan), DEO swaps,
  translation; start from the thermalised w8f / w8 configurations (`--start-repeat`). MODE=ladder:
  uniform ladders (two seeds per L_d) for a fraction of the job, `main/optimal_ladder.py` on them
  (variance metric, pooled seeds), then the same runs on the optimal ladders until the end, each
  from the final configurations of its uniform run; MODE=extend resumes RUNS. A summary per run is
  printed at the end. It also runs as the command of `job/debug_tests_fermions.sh`.
  - Pilot (job 65398036, 28 November, MODE=ladder). Uniform ladders: 40 + 572-575 steps (L_d = 2)
    and 40 + 438-448 steps (L_d = 3) per seed; optimal ladders: 20 + 652-655 and 20 + 512-514
    steps. Errors of acceptances are binomial, of round-trip rates Poisson; both seeds pooled.
  - Cost: 1.15-1.17 s per step at L_d = 2 (20 replicas, 0.058 s per replica-trajectory) and
    1.46-1.49 s at L_d = 3 (28 replicas, 0.053 s), the same on both ladders; 18 solves and
    2555-2624 CG iterations per step. HMC acceptance 0.915-0.920; ⟨e^{−ΔH}⟩ is 1 within its error
    (±0.002) in every run.
  - Λ (variance metric) is 10.87(6) at L_d = 2 and 19.00(9) at L_d = 3 from the uniform runs; the
    optimal-ladder runs give 10.82-10.86 and 18.94-19.05.
  - Swap acceptance per edge. L_d = 2: uniform 0.56(1) at bc = 0 down to 0.28(1) at bc 0.67-0.78;
    optimal 0.37(1)-0.41(1), mean 0.39 (predicted 0.393). L_d = 3: uniform 0.58(2) down to
    0.13(1) at bc 0.69-0.77; optimal 0.27(1)-0.32(1), mean 0.30 (predicted 0.301). The optimal
    ladder flattens the acceptance as predicted, at no extra cost per step.
  - Round trips per walker-step. L_d = 2: uniform 1.44(25)e-3 (33 in 22940), optimal
    1.42(23)e-3 (37 in 26140). The DEO rate 1/(2 + 2 Σ (1 − a)/a) per ladder (Syed et al. 2021,
    from the measured acceptances a) predicts 3.1e-3 and 3.3e-3, i.e. a round trip every 320 and
    300 steps: runs of about two round trips lose the first and the last partial trip, and the
    predicted 6% gain is below their resolution. L_d = 3: one round trip in each pair of runs; the
    predicted round-trip times, 1100 steps (uniform) and 890 steps (optimal, 24% faster), are
    longer than the runs. τ_int of a walker's rung index: 43(12)-54(16) steps at L_d = 2 and
    101(20)-131(23) at L_d = 3, the same on both ladders.
  - Top (periodic) rung plaquette: the eight runs give 0.56615(13) (mean, error from their
    scatter; their single-run Gamma errors give χ²/dof = 29/7, so they are about 2× too small for
    runs of this length), against w8f 0.56626(14). Note: the 8^4 reference was later revised to
    0.566053(54) (long run, §5b), against which 0.56626(14) is 1.1σ high.
  - Not settled: whether the optimal ladder shortens the round trips. That needs runs of several
    predicted round-trip times (L_d = 3: about 5000 steps, 2 GPU-hours per run).

## 5b. Fast path (`fast.py`; `--fast` in all Wilson drivers; `QCDAction(..., fast=True)`)

**What it is.** `FastTwoFlavourWilson` is `TwoFlavourWilson` (even-odd) with the same heat-bath
draws, action and force to the solver tolerance, computed differently:

- `HalfLatticeWilson`: D̂ = 1 − κ² H_eo H_oe on half-lattice fields (B, V/2, S, N), sites of each
  parity in lexicographic order. Spin projection to half spinors before the neighbour gather,
  links gathered once per configuration with the boundary phase absorbed, colour product
  `matmul`, `broadcast` or `broadcast_sum` (`auto` = `broadcast_sum` on CUDA, `matmul` on CPU).
  complex128 or complex64 (`to(dtype)`; an upcast re-gathers from the complex128 links).
- `lean_cg`: CG with a host convergence check every `check_every` iterations, by default without
  per-sample masking (`freeze=True`: a sample converged at a check stops moving; "Force solves"
  below); returns the true residual and restarts from r = b − A x if a sample's true residual is
  above 10 max(tol, 1e3 ε) at exit (bounded by `max_iter`, stops at a true-residual floor).
- `mixed_precision_cg`: defect correction, complex64 inner CG, complex128 residuals; stops on
  convergence, on stagnation (true residual not halved in an outer step) or when the total inner
  budget `max_iter` is spent. An outer step that increases a sample's residual is undone for that
  sample. A sample with a non-finite residual (NaN or inf right-hand side) is finished at once, as
  in `lean_cg`: the other samples end bitwise as in a batch without it, and the convergence check
  names only that sample (before 20 November its NaN inner tolerance spent the whole inner budget
  and left the healthy samples at the complex64 level).
- The operator is cached per links tensor (`_version`) and per value of κ, time_sign,
  colour product and geometry. In-place writes through U or a view of it, `U.detach()` included
  (shared version counter), are detected; writes through `U.data` or numpy views do not bump
  `_version` and are not supported (as for the η†η cache).

**Measured on an A100** (torch 2.0, complex128 unless stated):

| Quantity | Reference | Fast |
|---|---|---|
| normal operator, site updates/s | 3.1e6 | 2-2.8e7 (half lattice, `broadcast_sum`) |
| full solve | 1 | 6-9× faster |
| HMC at 8^4, per replica | 1 | 7.9× faster (0.65 s per trajectory per replica, 144 CG iterations per solve) |
| complex64 operator | | 1.5-1.65× over complex128 |
| mixed precision solve | | 10-20% over lean double |

The hopping term is now memory-bandwidth bound; the fused kernel below (fermions_plan.md phase P)
addresses that.

**Fused hop kernel** (`fused.py`, opt-in; `main_hmc.py --fast --kernel ...`).

- What it is: `FusedHalfLatticeWilson` is a `HalfLatticeWilson` (same tables, links, force,
  dtype handling) whose hop runs through one custom kernel, one CUDA thread per output (sample,
  site, colour): the spin projection is done on the fly from the 2D neighbour 4-spinors, the
  links are read once, the reconstruction is accumulated in registers and the output is written
  once; the axpy of D̂ = 1 − κ² H_eo H_oe, of `prepare_rhs_half` and of `reconstruct_odd` is
  fused into the second hop. `FusedTwoFlavourWilson` / `FusedTwoFlavourHamiltonian` are the fast
  pseudofermion term and Hamiltonian with this operator (heat bath, action, force, solvers,
  mixed precision unchanged).
- Inputs: the compiled kernels read raw memory, so fields and `add` are made plain first (lazy
  conjugate and negative bits resolved, strides, offsets and expanded dimensions materialised);
  `add` on another device is a ValueError. They are not differentiable: with grad mode on, an
  input that requires grad (field, `add`, links) is a RuntimeError, not a silently detached
  result (use `fast` or `loop`, or `torch.no_grad()`). Operator and term can be deep-copied and
  pickled (the ctypes handles are dropped and re-acquired at the first hop).
- Kernels: `cuda` (the compiled CUDA kernel), `cpu` (the same source built with the host C++
  compiler and run as a loop over the CUDA thread index: tests the index arithmetic without a
  GPU), `loop` (pure torch, explicit only), `auto` (`cuda` on a CUDA device when it builds,
  otherwise the fast operator's own hop, resolved as `fast`: `broadcast_sum` on CUDA, `matmul` on
  CPU). An explicit `cuda`/`cpu` that cannot be built falls back to `fast` with one
  RuntimeWarning (strict=True raises; `main_hmc.py` treats it as an error).
- Link layouts of the compiled kernel: `soa` (default; site index fastest, a copy of the gathered
  links built once per configuration and dtype, coalesced link reads) and `site` (the parent's
  gathered links read in place, no extra memory).
- Build and cache: compiled at first use with plain nvcc (`$CUDA_HOME/bin`, `$CUDA_PATH/bin`,
  PATH) into a shared library with an extern "C" entry point, loaded through ctypes and launched
  on the current torch stream (no torch headers, no ninja, no build lock). Cache directory
  `$NEOQCD_KERNEL_CACHE` (default `~/.cache/neoqcd/kernels`), one file per source hash,
  compiler version and GPU architecture, written under a temporary name (host, pid and a random
  suffix: jobs on several nodes may share the cache; removed on any failure or timeout) and
  renamed atomically (concurrent jobs and killed builds are safe). A cached file that does not
  load (empty, truncated, a stale argument layout) is rebuilt once and replaced atomically (the
  fresh build is loaded under its temporary name first); if that fails too the backend is
  unavailable with both reasons. The `cpu` build uses `$CXX`, c++, g++ or clang++.
- Devices and streams: the launch makes the tensors' device current through torch
  (`torch.cuda.device`, only when it is not torch's current device), so the library (its own
  static CUDA runtime) switches no device and creates no context behind torch's back; it runs on
  torch's current stream of that device. The CUDA tests of a second GPU (torch's current device 0
  or 1, interleaved with torch ops) and of a non-default stream are written but not yet run on a
  GPU (`CudaDeviceAndStreamTest`).
- Measured on an A100 (torch 2.0, CUDA 12.1; job 64456003, commit 6858689): the library built
  with nvcc and loaded at the first attempt; all CUDA equality tests passed (largest relative
  deviation 2.55e-16 in complex128). Normal operator D̂†D̂, ms, complex128 / complex64:

| Lattice, batch | `broadcast_sum` | fused `site` | fused `soa` |
|---|---|---|---|
| 8^4, B = 4 | 0.588 / 0.476 | 0.099 / 0.078 | 0.085 / 0.080 |
| 16^4, B = 16 | 53.66 / 32.42 | 3.935 / 1.661 | 2.992 / 1.523 |
| 16^4, B = 64 | 222.2 / 141.8 | 16.23 / 6.544 | 11.99 / 5.979 |

  `soa` is faster than `site` by 25-35% in double precision at 16^4 and by 3-9% in single.
  At 16^4, B = 16: lean CG 66.15 ms per iteration (`broadcast_sum`) vs 5.41 ms (fused `soa`);
  full solve to 1e-10 2256.6 ms (lean CG, double), 219.8 ms (fused, double), 139.7 ms (fused,
  mixed precision). Best throughput 3.5e8 site updates/s in double, 7.0e8 in single. The `loop`
  variant is slower than `broadcast_sum` at small sizes (3.4 ms vs 0.59 ms at 8^4, B = 4) and
  only 1.3× faster at large ones, hence never chosen automatically. (The solve rows of that
  benchmark were labelled `kernel=cuda` only; `bench_fermions.py` now labels every fused row with
  the link layout and also times the solves with `soa`.)
- How to enable: `main_hmc.py --fast --kernel cuda [--link-layout soa|site] [--precision
  mixed]` (also `auto`, `cpu`, `loop`; default `off` = `FastTwoFlavourHamiltonian`). Requested and
  resolved kernel, layout and backend status are in run_meta.json (`run.fused_kernel`); an `auto`
  that falls back to `fast` (compiled kernel unavailable) is also one WARNING line with the reason
  on stderr (`bench_fermions.py`: one line per unavailable kernel and reason). Kernel and layout
  are in the resume key (older checkpoints count as `--kernel off`). In Python:
  `FusedTwoFlavourHamiltonian(beta, kappa, geometry, kernel="cuda", link_layout="soa", ...)`.
  `job/debug_hmc_fermions.sh` points `w4f`, `w8f` (the `w4`/`w8` validation points with the
  kernel, `_fused` directories) and `w16` (16^4, β = 5.6, κ = 0.153, B = 16).
- Limits: Wilson only (not staggered, not yet the SNF driver or the distributed REX driver;
  `QCDAction` and the single-process REX driver take it, §5; the Hasenbusch terms through
  `fused_hasenbusch`, "Fused Hasenbusch" below); compiled
  for D ∈ {2, 4} and N ∈ {2, 3} (other geometries use `fast`); complex128
  and complex64. Tested on the CPU (`cpu` and `loop` reproduce `--fast` dH to 1e-8 with the same
  accept pattern, double and mixed) and operator-level on the A100. HMC on the GPU has since been
  validated at `w8f`: "Physics check" under "Fused MD kernels" below (job 65396507, which also
  quotes the earlier w8f values), and the 8^4 long run of the openQCD comparison (0.566053(54)).

**Fused MD kernels** (`fused_hmc.py`, opt-in; `main_hmc.py --fast --kernel cuda|cpu|auto --md-kernels ...`).

- Why: with the fused hop a trajectory at 8^4 (B = 16, A100) costs about 0.20 s per replica and the
  solves are only ~44% of it; the rest is torch code that launches many small, memory-bound
  kernels: the gauge force (161 per trajectory at 10 × 4 omelyan steps), the link and momentum
  updates (160 moves, ~180 kicks), the fermion force (21) and the CG linear algebra (about 25
  launches per iteration besides the hops).
- What runs where (components of `--md-kernels`, `fused_hmc.MD_COMPONENTS`; `all`, `none` or a
  comma list):
  - `gauge_force` (`FusedWilsonGaugeAction`): one thread per link builds the staple sum with the
    plaquette weights of the gauge-only defect (every layout of `WilsonGaugeAction`, packed once per
    weights dict, repacked when a weight field changes in place), Omega = U A and its projection,
    β per sample; in the integrator the kick P − cF and, for the last kick before a position update,
    the move U ← exp(ihP′)U happen in the same pass (F never stored).
  - `update` (`FusedHMC`, `md_update`): P′ = P − cF and U′ = exp(ihP′)U per link, the exponential
    exact as `algebra.expi` "auto": SU(3) Cayley-Hamilton with the coefficients of
    `exp_coefficients` (the 25-term series below c1 = tr Q²/2 = 3, the Morningstar-Peardon closed
    forms with the |c0|/c0max clamp and the ξ0 Taylor series above; constants taken from
    `smearing_jacobian`), SU(2) the closed form. Kicks of a level whose term has its force kernel on
    go through the term (`force_kick`); otherwise F comes from torch and the kick (and the move) from
    this kernel. Other `exp_method`s run the torch moves.
  - `fermion_force` (`FusedForceTwoFlavourWilson`): after the solve, W, Y (axpy fused into the
    compiled hop) and Z by the hop kernel, then one thread per link: the four half spinors of
    1 ∓ γ_μ at x and x + μ, O1, O2, Q = L O1 − O2 L†, 2κ² P_ht(iQ), or the kick with it.
  - `cg` (`FusedCGStep`, the `step` hook of `lean_cg` / `mixed_precision_cg`): per iteration, after
    the hops, three passes (Re⟨p, Ap⟩; α with its guard, x and r updates and |r|²; β, p, the
    per-sample iteration count and convergence flag) with per-sample partial sums in double in a
    fixed order, summed by torch (deterministic); complex128 and the complex64 inner solves.
- Precision and exactness: the force and update kernels are complex128 only (the molecular dynamics
  stays in double: reversibility); results agree with the torch code to rounding, not bitwise, so a
  run with `--md-kernels` is a different, equally valid chain from the same seed (checked: dH within
  1e-9 and the same accept decisions and CG counts over short runs). Without `--md-kernels` (or with
  `none`) every run is the old one bitwise: checked against the driver of `7495125` (reference,
  `--fast`, `--kernel cpu` double and mixed, `--kernel loop` with periodic time, quenched, fast
  staggered: observables and final links bitwise) and an old checkpoint resumes.
- Selection: the compiled target is the resolved hop kernel's (`cuda`, or `cpu` = the host build);
  `--md-kernels` needs `--kernel cuda|cpu|auto` (not `loop`, not with `--dd-blocks`); an explicit
  `cuda`/`cpu` whose MD library is unavailable is a SystemExit; `auto` without a compiled target
  runs the torch code with one log line (WARNING on a GPU). The components are in the resume key
  (older checkpoints: none) and in run_meta.json (`run.md_kernels`: requested, target, backend
  status). What the requests resolved to (hop kernel and MD target: `auto` may resolve otherwise on
  another node) is stored in the checkpoint (`extra.resolved_kernels`, with `--kernel`) and a
  resume that resolves otherwise is refused unless `--allow-kernel-change`; `run.segments` in
  run_meta.json keeps one record per run segment (start, device, first trajectory, kernels). In Python: `FusedMDHamiltonian(beta, kappa, geometry, md_kernels="all", md_target="cuda",
  kernel="cuda", ...)` and `FusedHMC(geometry, ham, tau, n_steps, target=ham.md_hmc_target())`.
- Staggered fermions (`--fermions staggered`, reference or `--fast`; since 5 December):
  - Components: only the fermion-independent ones, `fused_hmc.GAUGE_MD_COMPONENTS` =
    `gauge_force,update`. `all` resolves to that list, which is what the resume key and
    run_meta.json record. `fermion_force` and `cg` are refused (spinor fields, the fused Wilson hop),
    and so is `--kernel`.
  - Target: the device's (`cuda` on a GPU, otherwise the host build). An unavailable library is a
    SystemExit. The checkpoint records `resolved_kernels` = {hop: None, md: target}.
  - How: `fuse_gauge_force(ham, target)` replaces the Hamiltonian's one `WilsonGaugeAction` (in
    `levels` and `.gauge`) with a `FusedWilsonGaugeAction` of the same β and plaquette weights. A
    rooted (RHMC) Hamiltonian with a `gauge` term can take it the same way.
  - `FusedHMC` then runs the staggered levels as the Wilson ones with the fermion force off. The
    fermion kicks go through `md_update` with the torch force, and every move is fused with the gauge
    kick before it.
  - In Python: `QCDAction(..., fermions="staggered", md_kernels=..., md_target=...)`.
  - Measured in §5e: 8.71 → 4.88 s per trajectory at 8^4 (am = 0.1).
- Safety as for the hop: inputs made plain (`fused._raw`), autograd inputs refused (every tensor the
  result depends on: links, momenta, fields, β, plaquette weights, the 2κ² scale, and in the CG step
  x, r, p and A p, so an operator whose links require grad is refused too), a library of the other
  target refused, device made current through torch and torch's current stream, return codes checked;
  the per-device copies of β and of the packed weights are cached by identity and `_version` of the
  objects they were built from (held by the cache: never an id() key, which a freed object passes
  on), so a replaced or modified β or weight field is seen; one library
  (`neoqcd_md_<target>_<hash>.so`) built and cached by `fused.load_backend(..., backend_class=
  fused_hmc._MDBackend)` (the hop library keeps its name, hash and calls); fallback to torch per
  reason with one RuntimeWarning, `strict` raises. Every output is a new tensor (P and U are never
  written in place, so the operator cache keyed on the links' identity and `_version` stays valid).
- Tests (`test_fermions_fused_hmc`, `test_fermions_fused_hmc_main`; CPU emulation, with CUDA twins
  that skip without a GPU): each kernel against the torch code on Haar links (batch 3, SU(2) and
  SU(3), 2D and 4D, unequal extents, both time signs, per-sample β/κ, defect weights in every
  layout, strided/conj/neg views, autograd refused, special exponentials: zero, degenerate spectra
  of both signs of c0, c1 just below and above 3, c1 ≈ 50); CG in complex128 and complex64 with the
  same iteration counts, zero and NaN samples (healthy samples bitwise as alone); trajectories
  (pure gauge, defect, fermions, each component alone) with dH within 1e-9 of the torch integrator
  and the same accept decisions, reversibility (1e-12 pure gauge, 1e-10 fermions), dH ∝ ε²; the
  driver (all and each component reproduce `--kernel cpu`, none and `auto` without target bitwise,
  resume key, bitwise resume); the bench trajectory rows; clang's CUDA front end on the source.
- Measured on the CPU emulation only (Apple M3 Max, one thread, the host build at -O2, 2026-11-20,
  machine shared with other jobs: ±15%): one 8^4 trajectory, B = 2, β = 5.6, κ = 0.153, τ = 1,
  10 × 4 omelyan steps, 22 solves, 1894 CG iterations, fused hop `cpu` (`bench_fermions.py
  --device cpu --trajectory-only --trajectory-configs 8^4:2 --trajectory-md none all gauge_force
  update fermion_force cg --trajectory-repeats 1`). Seconds per trajectory (exclusive parts of the
  instrumented pass); the component rows are each component alone:

| Part | `none` | component alone | `all` |
|---|---|---|---|
| solve (hops + CG algebra) | 6.54 | 7.84 (`cg`) | 7.65 |
| gauge force (161 calls) | 3.33 | 1.11 (`gauge_force`) | 1.68 (with the 160 fused kicks + moves) |
| kicks and moves (321 calls) | 2.42 | 0.68 (`update`) | 0.03 (integrator bookkeeping: the kicks and moves run in the force kernels) |
| fermion force after the solve (21) | 0.47 | 0.21 (`fermion_force`) | 0.19 |
| total (uninstrumented) | 13.1 | | 9.7 |

  So on the CPU the gauge force is 3×, the updates 3.5×, the fermion force 2.3× faster, the
  gauge + update part 3.4× with the fused kick + move; the `cg` component is slower there
  (≈ 1.3 s of CG algebra instead of ≈ 0.5 s: the coalesced access pattern of the GPU, element
  t + k·nchunk per thread, is cache-hostile in the serial emulation), so `all` gains 1.35× on the
  CPU and `gauge_force,update,fermion_force` would gain ≈ 1.5×. dH agrees with `none` within 1e-12.
- Expected on the A100 before the measurement below: the torch MD parts are launch- and bandwidth-bound there
  (a gauge force is ~190 small kernels, a torch move ~50 kernels and a host sync in
  `exp_coefficients`, a CG iteration ~25 launches besides the 4 hop kernels), while each fused pass
  reads the links/momenta about once: at 8^4 B = 16 a fused gauge force should cost ~0.1-0.2 ms
  (150 MB of traffic, ~3 kflop per link) instead of a few ms, and the CG algebra ~0.07 ms per
  iteration instead of ~0.2 ms. If so the non-solve part (~56% of 0.20 s per replica) nearly
  disappears and the solves drop by ~30%: about 0.07-0.09 s per replica, 2-3× per trajectory;
  at 16^4 the hops weigh more and the gain is smaller.
- To run on a GPU (Leonardo, from the test worktree): `GRID=0 sbatch job/debug_bench_fermions.sh`
  (CUDA twins of the kernel tests, `test_fermions_fused_hmc_main` with the main_hmc CUDA twin, then
  the trajectory breakdown: 8^4 B16 with none, all and each component; 16^4 B16 none and all;
  rows `trajectory` / `trajectory_part` in output/bench_fermions/<job>/trajectory_8 and _16); then
  `MODE=validate sbatch job/debug_bench_fermions.sh`, repeated until run_meta.json says finished
  (w8f physics with `--md-kernels all`, 100 + 400 trajectories, resumable): the plaquette must agree
  with w8f / openQCD 0.5661(5) and the acceptance and ⟨e^{−ΔH}⟩ with w8f.
- Measured on the A100 (Leonardo debug node, torch 2.0, merge 3b58a36, job 65385447, the trajectory
  rows above; seconds per trajectory of B = 16, exclusive parts of the instrumented pass):

| Part, 8^4 B = 16 | `none` | component alone | `all` |
|---|---|---|---|
| solve (hops + CG algebra, 22 solves, 1970 iterations) | 0.901 | 0.730 (`cg`) | 0.730 |
| gauge force (161 calls) | 1.221 | 0.048 (`gauge_force`) | 0.059 (with the fused kicks + moves) |
| kicks and moves (321 calls) | 0.443 | 0.078 (`update`) | 0.003 |
| fermion force after the solve (21) | 0.111 | 0.066 (`fermion_force`) | 0.065 |
| total (uninstrumented) | 2.676 | 1.499 (`gauge_force`), 2.310 (`update`), 2.629 (`fermion_force`), 2.504 (`cg`) | 0.861 |

  The trajectory is 3.1× faster with `all` at 8^4 (0.167 → 0.054 s per replica) and 3.1× at 16^4
  B = 16 (39.24 → 12.76 s; there the solves are 11.45 of the 12.76 s); dH agrees with `none` within
  4e-12 (8^4, every setting) and 4.4e-11 (16^4). With `all` the solves are 85-90% of the
  trajectory: the next gain is in the hop/CG, not in the molecular dynamics. After the review fixes
  (β kept on the device, the projector tables copied from a template; job 65396507, same rows):
  `all` 0.843 s at 8^4 (−2%: gauge force 59 → 56 ms, fermion force 65 → 58 ms per trajectory) and
  12.74 s at 16^4 (unchanged within the ±1% of one measurement).
- Physics check (w8f point with `--md-kernels all`: 8^4, β = 5.6, κ = 0.153, B = 16, τ = 1, 10 × 4
  omelyan, cold start, 500 trajectories; `MODE=validate job/debug_bench_fermions.sh`, job 65396507,
  head 0a35ee8 + 21f3483): the plaquette is still falling at trajectory 100 (block 100-149: 0.5680),
  so trajectories 150-499 are used: P = 0.56626(14) (16 replicas, bins of 50 trajectories; cut 200:
  0.56624(15), cut 250: 0.56635(17)), against openQCD 0.5661(5) (0.3σ), the fast w8f 0.56609(29)
  (0.5σ) and 0.56637(20) (0.45σ). Acceptance 0.944(3), ⟨e^{−ΔH}⟩ = 0.9986(17), rms ΔH 0.14; 1.243 s
  per trajectory of 16 replicas (146 CG iterations per solve), i.e. 0.078 s per replica-trajectory
  against 0.20 s with the hop kernel alone (2.6×).
- Limits: plain HMC of `main_hmc.py`, and `QCDAction` with the single-process REX driver
  (`QCDAction(fast=True, kernel=..., md_kernels=...)`, `main_rex_fermions.py --kernel --md-kernels`);
  Hasenbusch through `fused_hasenbusch` (below); not DD-HMC, staggered, the SNF driver or the
  distributed REX driver; the kernels are
  not autograd functions (the SNF layers keep the torch code). The CUDA build runs on the A100
  (unit-test twins, the main_hmc twin, the trajectory rows above, the w8f validation below, the
  REX ladder pilot of §5); it is also checked by the clang CUDA front end and by the CPU emulation.

**Fused Hasenbusch** (`fused_hasenbusch.py`, opt-in; `main_hmc.py --fast --kernel cuda|cpu|auto
[--md-kernels ...] --kappa-heavy κ'`).

- What: `FusedMDHasenbuschHamiltonian` is `FastHasenbuschHamiltonian` (same levels, layouts and
  heat bath) with the fused hop in both fermion terms and the components of `--md-kernels`:
  `FusedRatioWilsonTerm` and `FusedHeavyWilsonTerm` run their CG iterations through `FusedCGStep`
  (the ratio term's refresh solve too) and their force through the fermion-force kernel, with the
  kick in the same pass; the gauge term is `FusedWilsonGaugeAction` and the integrator `FusedHMC`.
  With `--kernel off` the driver keeps `FastHasenbuschHamiltonian`; without `--md-kernels` the
  terms use the fused hop and the torch molecular dynamics. The resume key already holds kernel,
  layout, MD components and κ'.
- No new kernel. The ratio force is 2 G(c + Z c, X + W X) with c = κ²Y − κ'²φ2 (Y = D̂X, W = H_oe,
  Z = (H†)_oe, G the hopping derivative). G is linear in its first pair, so this equals
  2κ² G(c' + Z c', X + W X) with c' = Y − (κ'²/κ²)φ2: the plain force kernel with Y replaced by c'
  (one axpy after the fused hop). The heavy term is the plain fused term at κ'. The heavy operator
  shares the light operator's gathered links and their site-fastest (`soa`) copy.
- Tests (`test_fermions_fused_hasenbusch`, CPU emulation and CUDA twins, green with the other
  Hasenbusch and fused units in job 66246695; the term tests solve from zero, since with the
  chronological guess a force solve can end before its first iteration): both terms against `FastRatioWilsonTerm` /
  `FastHeavyWilsonTerm` and the reference `RatioWilsonTerm` / `HeavyWilsonTerm` (φ2, action,
  action difference, force within 1e-9, fused kick; 4D SU(3) and 2D, both time signs, per-sample
  κ and κ', double and mixed); trajectories in the nested and shared layouts within 1e-9 in dH of
  `FastHasenbuschHamiltonian` with the same accept decisions, each component alone, SU(2), mixed
  precision; reversibility within 1e-10; the driver against `--fast` (dH within 1e-9), argument
  checks and bitwise resume. On the A100 (8^4, B = 16, κ' = 0.14) one trajectory with every
  kernel differs from the torch molecular dynamics by at most 4.5e-12 in dH (solves at 1e-12 from
  zero).
- Mutation test (5 December, job 66270920): 52 single-point mutations of `fused_hasenbusch.py`,
  the step hook of `fast_terms._run_cg`, the Hasenbusch branch of `main_hmc.py` and the fused kick;
  39 killed by the unit. Added for the 11 real survivors: the light solves run and report the CG
  step (action, the force after it, a fresh force, the kick; `force_calls`), the force kernel after
  a torch hop, the owner of every kernel in each component alone, and the kernel options passed by
  `build_hamiltonian`. Two survivors are equivalent: leaving the CG step installed after a solve
  (every solve installs its own) and sharing the `soa` links without the dtype check (the heavy
  operator always has the light operator's dtype and links).
- Measured on the A100 (Leonardo debug nodes, `job/debug_hasenbusch_fused_fermions.sh`, jobs
  66243708 and 66246695, `profile_solver_fermions.py --sections hbfused`): the w8f configurations
  (β = 5.6, κ = 0.153, B = 16; 16^4 = the 8^4 replicas tiled 2^4), τ = 1, every MD kernel on,
  steps written ratio × heavy substeps × gauge substeps, the plain term at 10 × 4 omelyan. Samples
  of dH: 256 at 8^4; at 16^4 320 for the plain term and 4 × 2 × 5 (two seeds), 96 for 6 × 2 × 4,
  224 for the others. The dH rms error comes from the sample variance of dH². "Gain" is the plain
  time over the time brought to the plain dH rms with dH rms ∝ h²:

| Lattice, setting | s/traj | CG loops/traj | ms/loop | dH rms | acceptance | gain at equal dH |
|---|---|---|---|---|---|---|
| 8^4, plain 10 × 4 | 1.224 | 3286 | 0.373 | 0.134(6) | 0.941(5) | 1 |
| 8^4, κ' = 0.14, 4 × 2 × 5 | 1.556 | 3794 | 0.410 | 0.104(4) | 0.963(3) | 0.89(3) |
| 8^4, κ' = 0.13, 6 × 2 × 4 | 1.745 | 3953 | 0.441 | 0.079(3) | 0.968(3) | 0.92(3) |
| 16^4, plain 10 × 4 | 19.37 | 4646 | 4.17 | 0.588(22) | 0.787(14) | 1 |
| 16^4, κ' = 0.14, 4 × 2 × 5 | 19.83 | 4424 | 4.48 | 0.455(17) | 0.825(11) | 1.11(3) |
| 16^4, κ' = 0.13, 6 × 2 × 4 | 24.41 | 5402 | 4.52 | 0.328(21) | 0.858(17) | 1.06(4) |
| 16^4, κ' = 0.14, 3 × 2 × 6 | 15.68 | 3453 | 4.54 | 1.024(46) | 0.640(21) | 0.94(3) |
| 16^4, κ' = 0.14, 3 × 3 × 4 | 19.26 | 4293 | 4.49 | 0.970(41) | 0.637(21) | 0.78(2) |

  At 16^4 the best setting (κ' = 0.14, 4 × 2 × 5) takes 2% more time per trajectory than the plain
  term (19.83 against 19.37 s). It has a lower dH rms (0.455(17) against 0.588(22)) and a higher
  acceptance (+0.038(18)). Brought to equal dH with dH rms ∝ h², it gains 1.11(3)× in time. That
  model is optimistic here. With one ratio step fewer (3 × 2 × 6) dH rms grows 2.2×, where h²
  predicts 1.8×. No integer step choice lies between the two settings. Interpolating the two
  measured settings to the plain dH gives 1.02-1.05×. The time per accepted trajectory gives
  1.02(2)×. So the loop gain (1.19(3)× at equal dH) now mostly reaches the wall time: a CG loop
  costs 4.48 ms here, against 5.5-5.7 ms with the unfused terms and 4.17 ms for the plain term
  (45 solves per trajectory against 22). The net time gain at 16^4 is at most about 10%, and
  about 2% with the step choices that exist. At 8^4 fused Hasenbusch loses (0.89-0.92×). Four
  ratio steps are the minimum. With three, dH is set by the ratio term: 3 × 3 × 4, with more
  heavy steps, has the same dH as 3 × 2 × 6. In job 66246695 every CG iteration of both terms
  went through `FusedCGStep` (step calls = loops). The driver path agrees (main_hmc at 8^4, 4
  trajectories: plain 1.19 s/traj, 3072 loops; κ' = 0.13, 6 × 2 × 4: 1.78 s/traj, 3873 loops).
- Limits: as for the plain fused term (Wilson N_f = 2, force and update kernels in complex128);
  not in `QCDAction`, the REX drivers or the SNF layers. The force-solve options (`force_guess`
  "zero", `force_tol`, `freeze`) are refused with a ValueError by both terms and the
  Hamiltonian, because the ratio term's solve has no zero guess and no freeze; main_hmc.py refuses
  `--force-guess` / `--force-tol` with `--kappa-heavy`.

**Validation against openQCD 2.4.3** (Wilson N_f = 2, c_sw = 0, antiperiodic quarks; openQCD
plaquette = 3 × ours, converted):

| Point | openQCD | neoqcd |
|---|---|---|
| 4^4, β = 1.0, κ = 0.1 | 0.060765(28) | 0.06084(19) fast (0.06091(19) reference) |
| 8^4, β = 5.6, κ = 0.153 | 0.5661(5) | 0.56609(29) fast (16 replicas, trajectories 121-342); 0.56626(14) `--md-kernels all` (16 replicas, trajectories 150-499; error 0.00018 from the chain means, below); 0.566053(54) long run, two force-solve settings combined (64 chains, below) |

**Long plaquette run at 8^4** (5 December; jobs 66363321 + 66371240 fast, 66366714 production;
`job/debug_plaquette_8x8_fermions.sh`).

- Why: two earlier numbers at this point were 0.56626(14) (cold start, seed 1234, trajectories
  150-499, job 65396507) and 0.56584(14) (the `production` row of the force-solve table above: from
  the thermalised w8f configurations, seed 11, trajectories 0-499, no cut), 2.0σ apart. Both used the
  same path: `--fast --kernel cuda --md-kernels all`, default solves (last guess, tolerance 1e-10,
  double), B = 16, τ = 1, 10 × 4 Omelyan. They differ only in start, seed and cut.
- Setup: per job, two `main_hmc.py` processes share one A100, 16 chains each, started from the two
  thermalised ensembles (the fused w8f run and the cold `--md-kernels all` run, both at trajectory
  500; 32 distinct configurations), with new seeds (52601/52602 fast, 52611/52612 production).
  Every chain drops its first 100 trajectories. Two force-solve settings: production (the setting of
  both earlier numbers) and fast (`--force-guess zero --force-tol 1e-7 --precision mixed`). The fast
  run was extended by a second job with `--resume`, which reproduced trajectories 950-959 bitwise.
  Analysis in the job: the Gamma method of `main_hmc` (`neoqcd.obs.Obs`, S = 2), all 32 chains as
  replicas of one ensemble. "Chain-means error" is the error from the spread of the 32 independent
  chain means, the `replica_means` fallback of `main_hmc`. χ² is that of the chain means around the
  common mean, each with error² = 2τ_int var/n.

  | solver | chains × trajectories | plaquette (Gamma) | τ_int (window) | chain-means error | χ² / dof | acceptance | ⟨e^{−ΔH}⟩ | rms ΔH |
  |---|---|---|---|---|---|---|---|---|
  | fast | 32 × 1805 (100-1904) | 0.566059(62) | 15.1(1.4) (137) | 0.000062 | 30.8 / 31 | 0.9482(9) | 0.9996(5) | 0.130 |
  | production | 32 × 500-507 (100-606) | 0.566036(80) | 7.6(0.9) (64) | 0.000110 | 59.9 / 31 | 0.9495(17) | 1.0006(10) | 0.129 |
  | fast, first job only | 32 × 860 (100-959) | 0.566000(77) | 11.4(1.3) (97) | 0.000105 | 59.0 / 31 | 0.9476(13) | 1.0000(8) | 0.130 |

- The plaquette has a long autocorrelation tail. Over the 1805-trajectory chains ρ(40) = 0.13,
  ρ(100) = 0.06 and ρ(200) = 0.02. Summed to a window of 200-300 trajectories, τ_int is 18-19. With
  chains of 500-860 trajectories the S = 2 window stops at 64-97 trajectories and τ_int comes out
  too small. The chain means then scatter more than the Gamma error allows (χ² 59-60 for 31 degrees
  of freedom, p ≤ 0.002), and the chain-means error is 1.4× the Gamma error. With the 1805-trajectory
  chains the window is 137, χ² is 30.8 / 31 and both errors are 0.000062. The plaquette does not
  move with the cut: 0.566062(61) with no cut, 0.566046(63) from trajectory 200, 0.566111(66) from
  trajectory 500.
- Result: the two force-solve settings agree, fast − production = +0.00002(13) (with the
  production chain-means error). Combined: P = 0.566053(54), 0.1σ from openQCD 0.5661(5).
- The earlier numbers: the same tail makes their quoted errors too small. From the chain means they
  are 0.56626(18) and 0.56584(19), 1.6σ apart. Against 0.566053(54) they lie at +1.1σ and −1.1σ.
  Neither is the outlier: each is a 1σ fluctuation, in opposite directions. Nothing points to a bug.
  The other two rows of the force-solve table, 0.56593 and 0.56601, are −0.7σ and −0.3σ from it
  with their chain-means errors (0.00018 and 0.00014).
- For the plaquette at this point use chains of at least ~1500 trajectories, or quote the error
  from ≥ 30 independent chain means. Gamma errors from chains of a few hundred trajectories are
  about 1.2-1.5× too small.
- Two processes on one A100: fast, 1.61 s per trajectory each against 0.967 s alone (1.2×
  throughput); production, 2.55-2.58 s against 1.232 s (no gain).

**Where it is used.** The reference classes stay the ground truth, and the fast path is tested for
equality against them (`test_fermions_fast`, `test_fermions_fast_action`). It is opt-in everywhere
except plain Wilson HMC in `main_hmc.py` and the O-REX driver, whose defaults are the validated fast
options since 12 December ("Defaults" below; §5j "Defaults").

- `main_hmc.py --fast`: `FastTwoFlavourHamiltonian`. The solver path is in the resume key
  (`solver_key`: `--fast` and with it `--precision`, `--colour-product`, `--check-every`,
  `--inner-tol`/`--max-outer` with mixed precision, and `--force-guess`/`--force-tol` when given),
  so a run resumes only with the settings it started with. Checkpoints from before 20 November take these settings from the run_meta.json
  written with them (else the defaults, i.e. the reference path), with one log line.
- The resume keys also hold the CG settings that change the chain on every path
  (`main_hmc.solve_key`, since 5 December): `--solver-tol`, the action tolerance in use
  (`--action-tol`, or min(solver_tol, 1e-12) when it is not given) and `--no-reuse-guess`;
  `main_hmc.py` as the entry "solves" (None with `--fermions none`), the SNF, REX and distributed
  REX drivers as flat entries (the PG driver's configuration already held its whole solver block). Older checkpoints take them from the run_meta.json written with
  them, else from the argument defaults, with one log line, and they are compared like the rest: an
  old run resumes with its own settings only. A refused resume names every differing entry. Not in
  the keys: `--max-iter` and `--on-unconverged` (they act only on a failing solve) and, in
  `main_hmc.py`, the integrator (it may change between segments; the SNF and REX keys hold it).
- `QCDAction(..., fast=True, precision=..., colour_product=..., check_every=..., inner_tol=...,
  max_outer=...)` (Wilson only; ValueError for staggered, and for fast-only options without
  `fast=True`): the fermion term is `ParametricFastTwoFlavourWilson` (`action.py`), the fast term
  with the `set_kappa` / `set_phi` / κ-tagged η†η cache of `ParametricTwoFlavourWilson` (one mixin
  for both). `hamiltonian(p)` is the fast two-level Hamiltonian. All three protocols work; a κ
  jump costs one solve (the operator cache is keyed by the value of κ, so it is rebuilt, not
  reused stale). `phi` / `X` are read and written as full-lattice tensors (odd sites zero), so
  `FieldState.phi` round-trips exactly and checkpoints are interchangeable; `set_phi` refuses a
  field with nonzero odd sites.
- NE-MCMC, SNF, REX: `FermionNEMCMC` and `FermionSNF` take the fast `QCDAction` as it is;
  `FermionREX(..., fast=True, precision=...)` passes the options to its `QCDAction`;
  `FermionREXTarget` / `distributed_rex_step` take a fast `QCDAction`.
- SNF layers: `PseudofermionAction` dispatches on the fermion type (`_fermion_kind`: "wilson",
  "wilson_fast", "staggered"; Hasenbusch terms still rejected). For the fast term the action
  Re φ_e†X_e and the force come from the same half-lattice solve
  (`FastTwoFlavourWilson.force_from_solution`, i.e. `HalfLatticeWilson.hopping_derivative`);
  the backward is unchanged (i F U, no CG backpropagation).
- Drivers: `main_snf_fermions.py`, `main_rex_fermions.py`, `main_rex_fermions_distributed.py`
  take `--fast --precision --colour-product --check-every --inner-tol --max-outer` (rules of
  `main_hmc.py`) and `--on-unconverged` (Wilson and staggered, reference or fast). The fast settings are in
  run_meta.json (`parameters`; `run.fermion_operator`, resolved `run.colour_product`) and in the
  resume key: a run started without `--fast` is not resumed with it, nor vice versa (the two
  agree to the solver tolerance, not bitwise). Reference runs have unchanged keys, so their old
  checkpoints still resume. Pool / link checkpoints have the same format on both paths.
- Measured on the CPU (2D 4×4 SU(3), tight tolerances): fast and reference runs give the same
  accept/swap decisions and works, actions, swap tables and observables within 1e-8.

**Defaults** (12 December 2026; `main_hmc.py` module doc, "Defaults"). Plain Wilson HMC in
`main_hmc.py` (c_sw = 0, no `--kappa-heavy`, no `--dd-blocks`) runs the validated fast
options without flags. Each option given wins and has its way back; `--reference` restores the
defaults of before for every option not given. Staggered, quenched, clover, Hasenbusch and DD-HMC
runs, and the SNF, REX, distributed REX and PG drivers, keep their defaults (no record at these
settings there). The compiled kernels are a default only on a CUDA device where they load, probed
when the arguments are parsed; elsewhere `--kernel off --md-kernels none --cg-kernel step`, with one
log line (a WARNING on a GPU). run_meta.json holds the resolved values ("parameters") and what was
filled in ("run"."defaults"). A checkpoint whose solver options differ from the resolved ones is
refused, and the message gives the flags that resume it (`--reference` for a reference run).
Job scripts that resume or reproduce documented runs pass `--reference`.

| option | before | now | way back | validated (`fermions_solver_profile.md`, this section) |
|---|---|---|---|---|
| `--fast` | off | on | `--no-fast` | long 8^4 run above (jobs 66363321 + 66371240, fast row) |
| `--precision` | double | mixed | `--precision double` | the same run |
| `--force-guess` | last | zero | `--force-guess last` | the same run |
| `--force-tol` | `--solver-tol` | 1e-5 (zero guess) | `--force-tol T`, `--force-guess last` | knee §9.4 (jobs 66389096, 66390048); HMC §9.7 (jobs 66391051 + 66393627: plaquette +0.9σ) |
| `--solver` | cg | rucg (mixed) | `--solver cg` | §9.7 (process b, +0.7σ); §9.10 (job 66396091) |
| `--kernel` | off | cuda | `--kernel off` | "Fused hop kernel" (w8f), "Fused MD kernels" (job 65396507) |
| `--md-kernels` | none | all (`--kernel cuda`) | `--md-kernels none` | "Fused MD kernels" (job 65396507); the long run |
| `--cg-kernel` | step | iter12_c3 (cg kernel on) | `--cg-kernel step` | §8.5 (jobs 66390317, 66391352: exactness; HMC of `fused12_c3`); §9.10 (job 66396091: 1.56× at 8^4, 1.60× at 16^4, 0/144 and 0/64 decisions differ); the HMC chain below (job 66880237) |

**Validation run of the defaults** (12 December 2026; job 66880237, `MODE=valdef8` of
`job/debug_orex_fermions.sh`, commit ca47109; outputs `ferm_wt/valdef_e/output/orex_fermions/valdef8_66880237/`).
`main_hmc.py` without solver or kernel flags, 8^4, β = 5.6, κ = 0.153, B = 16, the MD of the long run.
Two processes (def_a, def_b) start from the ends of the long run's fast chains (fast/a, fast/b), seeds
52641 and 52642, `--max-minutes 25.9`. On the other two GPUs the same commands with `--reference`
(ref_a, ref_b) are a paired control.
- run_meta.json: fast, kernel cuda, all four MD kernels, `iter12_c3`, mixed, rucg, zero guess, force
  tol 1e-5; "run"."defaults" set fast, all eight options filled. The control: fast off, kernel off,
  double, cg, last guess, no force tol.
- Plaquette, 32 chains × 2473 trajectories (100-2572): **0.566027(60)**. The error is the larger of
  the Gamma method (5.5e-5, τ_int 16.0, chains as replicas) and the spread of the 32 chain means
  (6.0e-5, χ² 37.9 / 31). Binned errors grow to 5.4e-5 at bins of 400.
  - Against 0.566053(54): −0.000026(81), **−0.3σ**. Against §9.7 of the solver profile (force tol
    1e-5, same starts), 0.566119(53): −1.2σ.
  - Cut at 0 / 200 / 500 / 1000: 0.566025(59), 0.566021(60), 0.566017(61), 0.565961(72).
- Acceptance 0.94733(79); the long run's fast row gives 0.9482(9), §9.7 0.9472(8).
- ⟨e^{−dH}⟩ 1.00005(47), +0.1σ from 1. ⟨dH⟩ 0.00855(47), rms dH 0.131.
- Cost of the defaults: 0.598 and 0.600 s per trajectory (§9.10: 0.595). Each trajectory does 22
  solves at 84.5 CG iterations per batched solve (complex64 inner plus complex128 outer
  applications), 68 per replica.
- Cost of the control: 73.2 and 71.5 s per trajectory, about 120× slower. It does 145 iterations per
  batched solve (the largest replica) and 127 per replica. These counts are not comparable with
  those of the defaults.
- Unconverged solves: none. Every process exits 0 under `on_unconverged="raise"`. The largest true
  residual is 1.0e-5 for the defaults (the force solves) and 1.0e-10 for the control.
- Paired control: 21 trajectories per process.
  - With the same draws, dH at trajectory 0 differs by rms 4.0e-3 (a) and 6.0e-3 (b). Over all
    paired rows up to each chain's first differing decision the rms is 5.6e-3. The force tolerance
    1e-5 alone gives 5.4e-3 (§9.4, round 2).
  - Decisions: one first differs in 2 of 32 chains. In a, chain 11 at trajectory 0 has dH 0.0559
    against 0.0516; in b, chain 1 at trajectory 1 has 0.0089 against 0.0006.
  - The paired dH predicts 1.3 such decisions (Σ |Δ min(1, e^{−dH})| over those rows), which gives
    P(≥ 2) = 0.36.
  - The control's plaquette is 0.56573(28): 21 trajectories near the start, so τ_int ≈ 15 is not
    resolved. def − ref is +0.00030(29) unpaired and −0.000059(45) paired over trajectories 0-20.
- Statistical power: 79k trajectories, about 2500 independent at τ_int 16. A shift from the long run
  of 1.6e-4 would show at 2σ and of 2.4e-4 at 3σ. The control checks exactness and cost, not the
  plaquette.

**Force solves: zero guess, own tolerance, per-sample freeze** (opt-in in the library and in the SNF
and REX drivers, defaults unchanged there, bitwise; the default of plain Wilson HMC in `main_hmc.py`
since 12 December, "Defaults" above). `FastTwoFlavourWilson(force_guess="last"|"zero", force_tol=None, freeze=None)`, also
through `QCDAction(fast=True, ...)`, the fused terms and `--force-guess zero --force-tol T` in
`main_hmc.py` (plain HMC; not with `--kappa-heavy` or `--dd-blocks`), `main_snf_fermions.py` and
`main_rex_fermions.py` (resume keys: only when given).

- `force_guess="zero"`: every force solve starts from zero, so the force is a fixed function of
  (U, φ) and the MD is reversible to rounding at any force tolerance: HMC stays exact with a
  loose `force_tol`, which only shifts dH. `force_tol` (default `solver_tol`) applies to the force
  solves only; the action (Metropolis) solves keep `action_tol` and the last solution as guess.
  `solver_tol` is left alone because the default `action_tol` and the PG loss read it.
- `freeze` (default: on with the zero guess): `lean_cg(freeze=True)` in every solve of the term,
  the complex64 inner solves included. A converged sample enters the iteration with |r|² = 0, so
  α = β = 0 and its x and r stay bitwise (no kernel change: the fused CG step gets the masked
  |r|²). Each configuration's solution, force and action are then those of the configuration
  run alone (to the rounding of the batched reductions), so a per-replica Metropolis step in a
  batch (HMC chains, REX replicas) is exact. Batch 1: bitwise as without the freeze. Batch > 1:
  samples converged before the slowest stop at their own first converged check instead of
  iterating on (their solution moves at the tolerance level); the loop count is unchanged;
  restarts move only the offending samples; samples can still interact only when a solve ends
  unconverged (shared `max_iter`, `max_restarts`, stagnation rule; with mixed precision the
  inner budget and `max_outer`). Without the freeze a sample's solution depends on the batch,
  so per-replica accept/reject with a zero guess is exact only for the batch as a whole.
- Tests (`test_fermions_force_solve_options`, torch / fused CPU / CUDA, double and mixed):
  batch vs alone bitwise (0.0) with zero guess and freeze, 6e-10 without; reversibility at force
  tolerance 1e-7: 3e-15 with zero guess, ~1e-9 with the last guess; one trajectory: |ΔdH| vs
  production < 1e-6 at 1e-7 (4D 6×4³, 2 configurations).
- Measured on an A100 (8^4, β 5.6, κ 0.153, batch 16 from the thermalised w8f configurations, τ 1,
  10 × 4 steps, `--fast --kernel cuda --md-kernels all`; jobs 66244449 + 66247143, 500
  trajectories each; plaquette reference 0.56626(14)):

  | variant | s/traj | acceptance | ⟨e^−dH⟩ | plaquette |
  |---|---|---|---|---|
  | production (last, 1e-10) | 1.232 | 0.9483(25) | 1.0003(15) | 0.56584(14) |
  | `--force-guess zero --force-tol 1e-7` | 1.000 (1.23×) | 0.9493(25) | 0.9997(15) | 0.56593(11) |
  | the same + `--precision mixed` | 0.967 (1.27×) | 0.9518(24) | 1.0021(15) | 0.56601(11) |

  The three runs agree (≤ 0.9σ); all start from the same configurations and sit 1.4-2.1σ below
  the reference, production included. Settled by the long run below the openQCD table: the
  plaquette is 0.566053(54), the reference 0.56626 is 1.1σ high, and these errors are 1.3-1.5×
  too small (autocorrelation tail). Trajectory timing in the profile harness (same job,
  `profile_solver_fermions.py --sections combo`, zero guess from outside = no freeze vs
  `--combo-native` = freeze): 8^4 B16 production 1.19 s, zero 1e-7 0.941 → 0.946 s, zero 1e-7
  mixed 0.842 → 0.884 s (the freeze costs 0.5% and 5%: with mixed precision it adds 4% inner
  loops, because early samples no longer over-solve in the first outer step); 16^4 B16 (w8f
  tiled 2^4, freeze on): production 19.54 s, zero 1e-7 14.06 s (1.39×), mixed last 11.95 s
  (1.64×), zero 1e-7 mixed 8.95 s (2.18×), |ΔdH| vs production ≤ 7e-4 (dH rms ~0.7).
  Validation job: `job/debug_force_solves_fermions.sh`.

**Limits.**

- Cost columns of the SNF/REX drivers (`solves`, `cg_iter`) are the same counters on both paths;
  with `--precision mixed` `cg_iter` counts complex64 inner iterations, not the outer complex128
  applications (only `main_hmc.py` reports the real mixed cost).
- Without per-sample masking (the default) every sample of the batch iterates until the slowest
  has converged, so a sample's solution depends on the batch composition at the level of the
  solver tolerance: chains are not bit-reproducible across batch sizes (with the freeze they are,
  to rounding). Resume is bitwise at a fixed batch (same device and thread count).

**Convergence policy** (reference and fast terms, and their subclasses). After every solve the
true relative residual is compared with 10 max(tol, 1e3 ε) (the slack of the Hasenbusch heavy
refresh). `on_unconverged="raise"` (default) raises a RuntimeError naming the solve kind
(action/force; "solve" for subclass solves that do not pass their tolerance, then checked
against the looser of solver_tol and action_tol), the residual, the limit, the iterations and the
sample indices; `"warn"` warns once per kind and term; `"ignore"` only counts
(`stats["unconverged_solves"]`). An unconverged action solve would bias the Metropolis step
silently. `main_hmc.py --on-unconverged` sets it; `max_residual` in observables.csv records the
largest residual per trajectory.

## 5c. DD-HMC (`ddhmc.py`, `fast_ddhmc.py`; `main_hmc.py --dd-blocks`)

Lüscher's domain-decomposition HMC (hep-lat/0409106) for N_f = 2 Wilson fermions. The lattice is
cut into a chessboard of blocks (black Ω, white Ω*), with even block sizes and an even number of
blocks per direction. Cutting the links between blocks gives the block operator
D_bl = D_Ω ⊕ D_Ω* (Dirichlet blocks), and

    det D = det D_Ω · det D_Ω* · det R,   R = P (1 − D_Ω*⁻¹ D_∂Ω* D_Ω⁻¹ D_∂Ω) P   on the boundary set,
    S = φ†(D̂_bl† D̂_bl)⁻¹φ (even-odd in the blocks) + |R⁻¹ φ_R|²,   R⁻¹ψ = P(ψ − D⁻¹ D_∂Ω ψ).

Only the *active* links move in a trajectory: links with both ends in one block and at most one
end on the block's interior boundary (sect. 3.3 and fig. 2 of the paper). Momenta are zero and
forces are masked elsewhere. Active-link fraction in 4D with cubic blocks b⁴, (b−1)(b−2)³/b⁴:

| b | 4 | 6 | 8 | 10 | 12 |
|---|---|---|---|---|---|
| active fraction | 0.094 | 0.247 | 0.369 | 0.461 | 0.531 |

These match sect. 3.5 of the paper: "a minority of 25%" for 6⁴ blocks and "greater than 50%"
from 12⁴ on. A block size 2 in any direction leaves no active link, and `DDHMC` raises.

**Translations** (checked against the paper on 2026-11-20). Once per update cycle the gauge field is
translated, U(x, μ) → U(x + v, μ) (eq. 3.9). In the code this is `translate(U, v)`, i.e.
U'(n) = U(n − v) in array indices, because "x + μ" is array index n − 1. The blocks and their
colours stay fixed, and the pseudofermions are drawn anew in every trajectory, so only the gauge
field is translated. The paper translates "at the beginning or the end of every update cycle"
(sect. 3.3) and does it at the end (sect. 3.4 (c)). `DDHMC.cycle` / `ddhmc_step` does it at the
beginning, which gives the same chain. The antiperiodic twist stays on the t = 0 time links. The
translation is still an exact symmetry, since moving the twist with the field is the change of
variables ψ → −ψ on the time slices that wrapped around. The choice of v is `DDHMC(translation=...)`:
- `"random"` (default): v uniform on the lattice in every cycle. This is valid by eq. (3.9) alone.
  Appendix C warns that some links are then visited far below average even after hundreds of
  cycles.
- `"luscher"`: appendix C. "A purely random choice of v is followed, in the next few update cycles,
  by translations along a diagonal lattice direction in regular steps." The code takes one uniform
  random v, then n − 1 cycles translated by v = (b₀, …, b₃)/n with n = ½ min{10, b₀, …, b₃}
  (eq. C.2), then a new random v. For 8⁴ blocks this is a random v and then three steps (2, 2, 2, 2)
  (eq. C.1). Each chain has its own random v and the same steps. `n_regular` (default n − 1)
  overrides n. The paper leaves two choices open, and these are ours. When b_μ/n is not an integer
  the paper allows "close-by integer vectors"; we take the nearest integer with halves rounded up,
  the same step in every regular cycle (12⁴ → (2, 2, 2, 2), 16⁴ → (3, 3, 3, 3), the paper's
  8×6²×12 blocks → n = 3, v = (3, 2, 2, 4)). The paper writes D = 4; for other D we use the same
  formula over all directions. `luscher_translation_step(b)` returns (n, v).
- `"odometer"`: ours, not in the paper (this was the code's "luscher" option before 2026-11-20).
  One random v, then the prod(b) − 1 block-relative offsets in odometer order. Over a period every
  link is then active in exactly the active fraction of the cycles.
- `None`: no translation. This is the only option allowed with a defect, and it is not ergodic.

The paper's scheme is balanced only on average. Over a uniform random v every link is active in
each cycle with probability equal to the active fraction. Within one period, though, some links
are never active. Per period of n cycles (exact over v; tests):

| cubic blocks | 4⁴ | 6⁴ | 8⁴ | 10⁴ | 12⁴ |
|---|---|---|---|---|---|
| n, v | 2, (2,2,2,2) | 3, (2,2,2,2) | 4, (2,2,2,2) | 5, (2,2,2,2) | 5, (2,2,2,2) |
| links never active in a period | 13/16 | 1/3 | 3/64 = 4.7% | 0 | 0 |
| variance of the visits (with n random v) | 0.15 (0.17) | 0.34 (0.56) | 0.42 (0.93) | 0.45 (1.24) | 0.56 (1.25) |

No link is missed in a period for cubic blocks from 10⁴ to 20⁴ either. In 2D with 6×6 blocks
(fig. 9: three grids) every link is active in every period. Over 100 cycles with 8⁴ blocks
(mean 36.9 visits) the spread of the visit counts across links is 3.1 against 4.9 with random
vectors, and the least visited link has 26 visits against 20 (8 chains; the spread ratio is
0.60–0.73 over 20 seeds).

**Integrator levels** (`DDHMCHamiltonian`). The paper's hierarchy: the Schur force (global
solves, the smallest force and the most expensive) on the outer level with the HMC `n_steps`, the
block force with `n_block_substeps` steps per Schur position update, the masked gauge force with
`n_gauge_substeps` steps per block position update; one integrator scheme per level (Omelyan by
default). All forces vanish off the active links.

**Bookkeeping and convergence.** `BlockDecomposition(geometry, b, device=...)` builds its bool
masks on the device; `field_mask` / `link_mask` of its own attributes return a broadcast real mask
cached per (mask, device, real dtype), so a trajectory makes no host-device copy (temporaries such
as `~active_links` are converted on every call; the cached tensors are shared, never modified in
place). `SchurTwoFlavour` has the stats keys of `TwoFlavourWilson` (`refresh_calls`,
`action_calls`, `force_calls`, `solves`, `cg_iterations`, `cg_iterations_per_sample`,
`last_iterations`, `last_residual`, `unconverged_solves`; the old `iterations` key is gone), plus
`refinements` (below), and its `on_unconverged` policy (§5b, convergence policy) for the kinds
`action` and `force`. The refresh (kind `refresh`, the two block solves of R η) raises on an
unconverged solve whatever the policy (since 2026-11-27): an inexact R η is not drawn from
exp(−S_R) while the cached S_R(U) = η†η assumes it is, so "warn"/"ignore" would bias the Metropolis
step with no visible sign. `refresh` also clears φ_R and the cached S_R(U) before solving, so a
failed refresh leaves nothing usable (action, force and action difference raise until the next
refresh); the same in `FastSchurTwoFlavour`. The block terms' refresh φ = D̂_bl†η needs no solve
(nothing for the policy to judge) and clears its state first too (`TwoFlavourWilson._clear_refresh`,
shared by every Wilson term). Every solve goes through the instance's
`_solve(op, b, tol)` (`DDOperators(..., solver=...)`), so `main_hmc.py`'s `SolveTimer` wraps it as
for the other terms. Per trajectory: refresh 2 block solves, Metropolis 1 full solve, every Schur
force 2 full solves, every block force 1 block solve.

**Schur solves: the tolerance is on the D system** (since 2026-11-20). Every Schur solve is of
D x = b (full) or D_bl x = b (block) and needs that solution (R⁻¹, R) to a known accuracy, so its
`tol` bounds |b − D x|/|b|, not the normal-equation residual where CGNE stops. `solve_d_system` /
`cgne_d_system` (the fast class: the same function on the half lattice) run CGNE on D̂†D̂ at `tol`;
a sample whose |rhs − D̂ x_e| is still above max(tol, 1e3 ε)|b| gets correction passes: CGNE on
D̂ e = rhs − D̂ x_e from zero to 0.1 × the relative normal tolerance that would just reach the
target (divided by the excess observed in the sample's previous pass), x_e += e. At most 10 passes
within the solve's `max_iter` budget; after its first correction pass a sample that does not halve
its residual stops (a roundoff floor); then the policy check at 10 max(tol, 1e3 ε) decides. Why:
CGNE stops at |D̂†r| ≤ tol |D̂†rhs|, which leaves |r| up to 1/σ_min(D̂) times larger. Before the
change the policy compared |r| with 10 tol, so near the critical κ (2D 8×8 SU(3),
U = exp(0.03 P), κ = 0.246–0.254, periodic time, σ_min 2e-3 to 4e-2, B = 8, 6 seeds × 6 κ) 38 of
180 reference solves, 6 of 180 fast mixed and 1 of 180 fast double with `check_every = 1` were
flagged, and with the default policy the run died. Now none is flagged and every D residual is
within `tol`.
- Recorded residual (`last_residual`, the policy, `max_residual` of the driver): the true relative
  residual of the D system, |b − D x|/|b| = |rhs − D̂ x_e|/|b| with rhs = b_e + κ H_eo b_o and
  x_o = b_o + κ H_oe x_e (the odd part of b − D x vanishes), the same quantity in `SchurTwoFlavour`
  and `FastSchurTwoFlavour` (tests: recomputed with `WilsonDirac` on the full lattice). The block
  term (`BlockTwoFlavour` = `TwoFlavourWilson` on D_bl) solves its normal system D̂_bl†D̂_bl X = φ
  itself, so its residual is that of the normal equation: `max_residual` in observables.csv is
  the largest of a normal-equation residual (block term) and a D-system residual (Schur term).
- Cost (`refinements` counts the correction passes; their iterations are in `cg_iterations`,
  `cg_loop_iterations`, `double_applications`; each pass adds one D̂† and one D̂ application). On
  the near-critical set above, CG iterations +6% on the reference (110 passes in 180 solves),
  +1% on fast double with `check_every = 1` (20), +0.4% on fast double with the default
  `check_every = 10` (4: its overshoot usually reaches the D target), +13% on fast mixed (68,
  complex64 loop + complex128 applications). One DD cycle of the 8^4 SU(3) benchmark below (Haar,
  κ = 0.153): reference 485 → 495 Schur iterations (2 passes), fast double and mixed unchanged (no
  pass); from a smooth start (U = exp(0.25 P), plaquette 0.71) 695 → 761 (9 passes) on the
  reference, the fast paths again unchanged; dH equal to the 7 printed digits. The fast double
  path rarely needs a pass because `check_every = 10` overshoots the normal tolerance.

**Fast path** (`fast_ddhmc.py`, `main_hmc.py --dd-blocks --fast`; ground truth: the reference
classes).
- `FastBlockTwoFlavour` / `FusedBlockTwoFlavour`: `FastTwoFlavourWilson` / `FusedTwoFlavourWilson`
  with the half-lattice operator built on U · inblock_mask (cut links zero: the fused kernel reads
  full links, so no kernel change), cached on the unmasked links (identity and `_version`) and the
  operator key; the force is the parent's half-lattice force times the active-link mask. Same heat
  bath draws as `BlockTwoFlavour`, same stats and policy, `precision` double/mixed, all kernels and
  link layouts.
- `FastSchurTwoFlavour`: the Schur term with φ_R and every intermediate field as a pair of
  half-lattice fields. A solve D x = b (full) or D_bl x = b (block) is `prepare_rhs_half`, CGNE on
  D̂†D̂ with `lean_cg` or `mixed_precision_cg` from zero with the D-system correction passes of
  `cgne_d_system` (above), `reconstruct_odd`; the residual recorded and checked is the
  reference's (|rhs − D̂ x_e|/|b|, one extra D̂ per pass). The hops between colours use the full
  operator and site masks only, D_∂Ω = −κ P_Ω H P_Ω*: the in-block hops join sites of one colour,
  so this equals the reference's hop through the cut links term by term, and no cut-link operator
  is gathered. The force is −2κ `HalfLatticeWilson.hopping_derivative`(ζ, x) with
  ζ = γ5 D⁻¹ γ5 χ, masked. The full operator (and its complex64 copy) is cached per links tensor;
  the block operator is needed in the refresh only: inside `FastDDHMCHamiltonian` it is the block
  term's cached operator (`block_source`, used when both terms would build the same operator:
  class, kernel, layout, κ, time sign, colour product; checked at every call), so one block
  operator is built per refresh configuration instead of one per term; otherwise it is built for
  the refresh. Extra stats `cg_loop_iterations`,
  `outer_iterations`, `double_applications`; `kernel` (`off` or a fused kernel), `link_layout`,
  `strict`.
- `FastDDHMCHamiltonian(beta, kappa, blocks, ..., fast_kwargs={precision, check_every, inner_tol,
  max_outer, colour_product}, kernel="off", link_layout="soa", strict=False, fast_schur=True)`: both
  terms fast (`fast_schur=False` keeps the reference Schur term); the levels, masks and
  translations are those of `DDHMCHamiltonian` / `DDHMC`.
- Memory: two gathered link copies (2 × the gauge field each: the Schur term's full operator and
  the block operator shared by both terms; three if the terms do not share it), each with its
  `soa` copy under the fused kernel and a complex64 copy with mixed precision.
- Measured on the Mac CPU (one thread, complex128, one DD cycle, B = 2, τ = 0.5, Schur 2 × block 2
  × gauge 2 steps, luscher translation, Haar start; speed-up over the reference in brackets):

| lattice | reference | fast double | fast mixed | fused `cpu` | fused `cpu` mixed |
|---|---|---|---|---|---|
| 2D 8×8 SU(3), β = 5.0, κ = 0.2 | 0.25 s | 0.17 s (1.5×) | 0.21 s (1.2×) | 0.10 s (2.5×) | 0.13 s (1.9×) |
| 4D 8^4 SU(3), β = 5.6, κ = 0.153 | 26.5 s | 16.1 s (1.6×) | 16.0 s (1.7×) | 6.6 s (4.0×) | 7.0 s (3.8×) |

  Per cycle 13 Schur solves (2 block solves of the refresh, 10 full solves of 5 force evaluations,
  1 full solve for the Metropolis step) and 18 block solves (17 forces, 1 action); in 4D about 37
  and 23 CG iterations per solve (equal counts on both paths). dH of fast and reference agree to
  2e-9 at the default tolerances. On the CPU the gain is that of the plain fast path (`matmul`);
  the GPU gain (§5b: 6-9× per solve with `broadcast_sum`, a further 7-12× per operator application
  with the fused kernel) is to be measured (`dd8r`, `dd8`).

**What is not fast (and not planned here).** Every solve, block solves included, is a global CG on
the half lattice: a block solve costs as many operator applications per iteration as a full one
and is cheaper only through its condition number (fewer iterations). There are no block-local
field layouts, no block-local solvers, no Schwarz-preconditioned GCR (the paper's solver for the
full system) and no chronological guess for the Schur solves; these are a separate project.
(Since 6 December `krylov.SchwarzPreconditioner` with `krylov.fgcr` exists as a measured-only
solver, doc/fermions_solver_profile.md §9, and `FastSchurTwoFlavour(refresh_guess=True)` starts the
Schur action's full solve from the refresh's solutions for O-REX, `--schur-guess`, §5j; neither is
used by the DD-HMC of `main_hmc.py`.)

**Driver** (`main_hmc.py`, §5): `--dd-blocks b0,b1,…` (or one value for all directions; even,
≥ 4, every extent an even multiple), `--dd-translation random|luscher|odometer|none` (default
random; none prints a WARNING, not ergodic), `--n-block-substeps` (default 1; `--n-steps` is the
Schur level, `--n-gauge-substeps` the gauge level, `--integrator` one scheme or three), and the
fast options of plain HMC (`--fast`, `--precision`, `--colour-product`, `--check-every`,
`--inner-tol`, `--max-outer`, `--kernel`, `--link-layout`). Wilson N_f = 2 only: staggered, no
fermions and `--kappa-heavy` are refused with a message. Each trajectory is `DDHMC.cycle`
(translation, then the trajectory on the active links). Outputs:
- observables.csv: the plain-HMC columns; `solves`, `cg_iter`, `cg_iter_replica`, `solve_s`,
  `max_residual` cover both terms (with `--precision mixed`, `cg_iter` is the real cost of both:
  complex64 loop plus complex128 outer applications, without the Schur term's D̂ application per
  pass for its residual; `max_residual` mixes the block term's normal-equation residual and the
  Schur term's D-system residual, see above); plus `shift_0`, …, `shift_{D−1}`, the translation of
  the replica's field before its trajectory (U'(n) = U(n − shift), `stats["shifts"]` of
  `DDHMC.cycle`); a DD run started before these columns resumes without them;
- run_meta.json `summary.dd_shifts`: rows, the fraction of measured cycles with a nonzero shift and
  the mean |shift| per direction;
- run_meta.json `run.dd`: blocks, blocks per direction, translation, `n_regular` and
  `luscher_step` (the attributes of `DDHMC`: the regular diagonal step v of eq. (C.2) for
  `"luscher"`, None for the other schemes; `n_regular` None for random and none),
  `active_fraction` (measured) and `expected_active_fraction` (the paper's
  formula), the number of Schur components, the levels (term classes and substeps), and
  `cost_this_process` (the integer counters of the Schur and of the block term since the process
  started: the split of solves and iterations between global and block solves);
- resume: the block extents and the translation are in the resume key (`dd`; checkpoints without
  it are plain HMC), the solver path as for plain HMC (`solver_key`, `--kernel`); the checkpoint
  stores the luscher/odometer sequence (`extra.dd_state`: position in the period and the offset
  from the period's random vector), so a run resumed mid-period is bitwise the uninterrupted one
  (unit test; a DD checkpoint without the state is refused). Plain runs are bitwise unchanged,
  checkpoint sidecar included.

**Naming.** The code's labels are colour-mirrored with respect to the paper. The code takes the
Schur complement on Ω*, and its "∂Ω*" (`exterior_boundary`) is the set of white sites with a
black neighbour, which is the paper's ∂Ω. The determinant is the same. There are two exact
deviations from the paper. First, φ_R uses all spin-colour components on the boundary sites
instead of the reduced space of eq. (B.4). Second, the block heat bath is φ = D̂†η, following the
repo convention.

**Validation** (`test_fermions_ddhmc.py`, CPU, complex128; fast suite under a minute):
- geometry and masks;
- the dense factorisation det D = det D_Ω det D_Ω* det R (modulus and phase), on 2D 4×4 and
  8×8 with SU(3) and SU(2), for time_sign = ∓1, with unequal blocks (16×8 with 8×4 blocks, 8×16
  with 4×8), and on 4^4 and on 8×4³ SU(2) with 4×2×2×2 blocks behind `NEOQCD_SLOW`;
- unequal blocks: masks, active links per direction against a_μ (both orientations in 2D, 4×2×2×2
  on 8×4³ with no active link);
- R⁻¹ checked against the dense inverse;
- stochastic determinant ratios for both terms;
- forces checked against finite differences (2D and 4D 8^4 SU(2)) and against autograd on every
  active link (Schur term, block term on the full lattice and even-odd);
- per-chain κ;
- reversibility, frozen inactive links and dH ∝ ε² (2D, plus one 4D 8^4 SU(2) trajectory);
- the Metropolis step: the replayed accept decision, with rejected chains bitwise unchanged;
- `cycle` / `ddhmc_step`: links stay in SU(N), the translation is applied before the trajectory,
  and the stats keys (with `plaquette`) are present;
- translation coverage over all translations, and the `"odometer"` period;
- behind `NEOQCD_SLOW`, DD-HMC with `"random"` and with `"luscher"` translations against plain HMC
  and the exact-determinant Metropolis on 2D 8×8, κ = 0.22 (~20 min on one core; its five
  independent ensembles run in parallel worker processes when several CPUs are available, the same
  numbers: 17 min on a Leonardo node shared with other tests). Run of 2026-11-27 (after the
  D-system solver change): ⟨P⟩ DD random 0.3647(9), luscher 0.3624(13), HMC 0.3656(12), exact
  0.3638(22), quenched 0.3530(13); ⟨log det⟩ DD 3.0290(91) and 3.0097(123), HMC 3.0361(118), exact
  3.0224(225), quenched 2.9119(132); ⟨e^{−ΔH}⟩ 0.9995(4) and 0.9999(3).

- `BookkeepingTest`: the mask cache (per device and dtype, temporaries not cached), the stats keys
  and counts of the Schur term, an instance wrapper of `_solve` seeing every solve, the
  `on_unconverged` policy (raise, warn once per kind, ignore for action and force; the refresh
  raises) and its route through `DDHMCHamiltonian(schur_kwargs=...)`.
- `DSystemSolveTest`: near the critical κ (2D 8×8, κ = 0.254) plain CGNE leaves |b − D x|/|b|
  12-19 × tol, `solve_d_system` brings every sample within tol (recorded residual = the true one),
  a zero right-hand side stays zero, samples within tol after the first pass get no extra
  iterations, `max_iter` bounds all passes together, and a tolerance below roundoff stops at the
  floor in at most 3 passes.

`test_fermions_ddhmc_fast.py` (CPU, ~25 s; the fused `cpu` variants need a host C++ compiler):
- block term and Schur term against `BlockTwoFlavour` / `SchurTwoFlavour` on Haar links, batch 2,
  2D 8×8 SU(3) at both time signs (fast double and mixed, fused `loop` double and mixed, fused
  `cpu` in both link layouts) and 4D 8^4 SU(2) (two variants): refresh (same draws), action,
  action difference and force to 1e-9 relative (measured 1e-14 / 1e-12), zero force off the
  active links, per-chain κ;
- the fast Schur term against dense matrices (2D 8×8, both time signs): the dense
  P(φ − D⁻¹ D_∂Ω φ) of the fast φ_R is η (R⁻¹ R = 1, to 5e-16), the action, the full-operator hops
  against the dense cut-link hops (1e-13), the force against autograd of the dense action on every
  active link (2e-15);
- operator caches (on the unmasked links; `_version`; κ), stats, timer hook and policy of the fast
  Schur term; fast and fused terms on unequal 8×4 blocks (2D 16×8);
- `RefreshPolicyTest`: reference, fast and fused Schur terms under raise/warn/ignore: an unconverged
  refresh raises in every case (no warning), φ_R and S_R(U) are cleared and every use raises;
  action and force keep following the policy; the block terms' refresh does no solve and clears
  its state when it fails half-way;
- `SolveToleranceSiteTest`: the four tolerances set to four values, the solvers spied, one
  trajectory of the reference, fast and fused Hamiltonians: Schur refresh and action at the Schur
  action_tol, Schur force at its solver_tol, block action and force at the block term's own;
- `SharedBlockOperatorTest`: one block operator per refresh configuration (Schur refresh and block
  term share it), the cycle bitwise the one without sharing, no sharing between different operators;
- `NearCriticalSolveTest`: the reviewer's near-critical cases (2D 8×8, U = exp(0.03 P), κ = 0.254
  and 0.248, B = 8; flagged before) with the default policy for the reference, fast double, fast
  `check_every = 1` and fast mixed: no solve flagged, every solve's D residual within its tolerance
  (recomputed with `WilsonDirac` and equal to the recorded one to 5% of tol, which pins the
  recorded residual), refresh R⁻¹R η = η, action (2e-14) and force (1e-10 to 1e-9) against the
  dense matrices and autograd;
- whole DD cycles (translation, refresh, three-level MD, Metropolis) of every fast variant against
  the reference from the same generator: dH to 1e-8 (measured 3e-13 to 1e-12 in 2D, 6e-12 in 4D),
  the same accept decisions, links to 1e-10 (2D both time signs; 4D 8^4 SU(2) one short cycle);
- behind `NEOQCD_SLOW`, fast against reference DD-HMC on 2D 8×8, κ = 0.22, 32 chains, 90 measured
  luscher cycles (~6 min on the Mac, 19 min on a shared Leonardo core): ⟨e^{−ΔH}⟩ = 1 and the
  plaquette (measured: ⟨P⟩ 0.3639(14) fast, 0.3647(12) reference; ⟨e^{−ΔH}⟩ 0.9993(5) fast,
  1.0011(5) reference; the same on 2026-11-27);
- `CudaDDTest` (skipped without CUDA, not yet run): masks on the GPU, DD cycles of the fast
  (`broadcast_sum`) and fused CUDA (`soa` double, `site` mixed) Hamiltonians against the reference
  on the same GPU, 2D 8×8 and 4D 8^4 SU(3).

`test_fermions_main_hmc_dd.py` (CPU, ~20 s): outputs and run_meta of a DD run; bitwise resume
mid-period for luscher and odometer, and a different chain when the sequence state is not
restored; bitwise resume with random and none; the driver's chain (non-palindromic integrator,
different steps per level) equals the library `DDHMC.cycle` loop bitwise, shift columns included;
every option reaches the DDHMC the driver builds (spied: steps per level, integrators, the
tolerances, max_iter, policy, reuse_guess and time sign of both terms, the fast and fused options);
resume key (blocks,
translation, batch, plain vs DD, missing state); argument checks; `--fast`, `--kernel loop|cpu` and
`--precision mixed` runs equal to the reference DD run (dH to 1e-8, the same accept pattern) with
the mixed cost columns.

`test_fermions_ddhmc_translation.py` (16 s) checks the translations against the paper:
- Wilson-operator covariance D[T_s U](σ T_s ψ) = σ T_s(D[U]ψ), with σ = time_sign on the wrapped
  time slices, on 4⁴ SU(3) and 8×4³ SU(2) for time_sign = ±1. Without σ it fails on every
  time-shifted chain at time_sign = −1.
- The dense det D (modulus and phase, built from the links by `exact.py`) and the gauge action
  are unchanged by time and mixed shifts (4⁴ and 8×4³ SU(2)). The twist is felt: the det differs
  between ±1.
- n and v of eqs. (C.1)–(C.2) for a table of block sizes, the active fractions of sect. 3.5, and
  the refusal of decompositions without active links.
- The `next_shifts` sequence (random, then (2,2,2,2) three times for 8⁴), and the restart on a new
  batch size.
- The per-period visiting distribution against the analytic count (3/64 and 1/3 above).
- The 100-cycle balance against random vectors (8 chains).
- 12 `"luscher"` cycles: ⟨e^{−ΔH}⟩ = 1, and inactive links bitwise equal to the translated input.
- Every scheme on Haar links (`CycleOnHaarLinksTest`; 16×16 with 8×8 blocks, 16×8 with 8×4): the
  field handed to the trajectory is U(n − s) computed by index arithmetic, with s rebuilt from the
  documentation (random: the generator draw replayed; luscher: R v v v R …; odometer: differences of
  block offsets; none: zero and no draw), the generator consumed in that order, `stats["shifts"]`
  = s, inactive links and rejected chains equal to the translated input.

**Physics validation on 8^4 from thermalised configurations** (2026-11-28; `job/debug_hmc_fermions.sh`
points `dd8s`, `dd8t`; A100, `--fast --kernel cuda`). The w8f point (8^4 SU(3), β = 5.6, κ = 0.153),
4^4 blocks (active fraction 0.094), luscher translations, batch 4 started with `--start-config` from
replicas 0–3 of the fused w8f checkpoint (500 plain-HMC trajectories, ⟨P⟩ 0.56655(24)), no
thermalisation, seed 4321.
- Integrator scan (12 trajectories × 4 replicas each; τ : Schur : block : gauge steps, Omelyan):

  | setting | acceptance | dH rms | s / trajectory |
  |---|---|---|---|
  | 2.0 : 2 : 2 : 4 | 0.17 | 4.3 | 1.72 |
  | 2.0 : 2 : 3 : 4 | 0.17 | 4.3 | 2.10 |
  | 1.5 : 2 : 2 : 3 | 0.67 | 0.98 | 1.52 |
  | 2.0 : 3 : 2 : 4 | 0.79 | 0.65 | 2.35 |
  | 2.0 : 4 : 2 : 4 | 0.92 | 0.21 | 3.01 |

  The Schur level sets the stability: h_Schur = 1 is unstable whatever the inner levels.
- Production with 2.0 : 3 : 2 : 4 (two debug jobs, the second resumed: 1150 trajectories × 4
  replicas): ⟨P⟩ = 0.56678(43) (Gamma method, τ_int = 78(31) trajectories, window 296), against
  openQCD 0.5661(5) (1.0σ), our plain HMC 0.56637(20) (0.9σ) and the source ensemble 0.56655(24)
  (0.5σ) (note: the plain-HMC reference was later revised to 0.566053(54), §5b); the quarters 0.5656(8), 0.5670(8), 0.5674(6), 0.5672(9) show no drift beyond the noise.
  Acceptance 0.708(7), dH rms 0.79, ⟨e^{−ΔH}⟩ = 1.004(13); no unconverged solve. Per trajectory 43
  solves (17 Schur, 26 block), 80 CG iterations per solve, 2.26 s, i.e. 0.56 s per
  replica-trajectory, against 0.20 s for plain fused HMC (w8f: τ = 1, batch 16, 3.16 s per
  trajectory, τ_int(P) = 5.1). Per independent plaquette measurement (2 τ_int × cost) that is
  ~90 s against ~2 s: with 4^4 blocks only 9% of the links move per trajectory and the plaquette
  decorrelates over ~80 trajectories. Only ~30 independent samples: τ_int and the error bar carry
  a ~40% and ~20% uncertainty; a test at the 2e-4 level of plain HMC needs ~5x the statistics
  (e.g. batch 16 at about the same cost per trajectory on the GPU, or ~5000 trajectories).

**Limits.**
- The block solves use a global CG on the block operator, not block-local solvers (reference and
  fast path).
- The Schur solves of the DD-HMC have no chronological guess (the opt-in `refresh_guess` of
  `FastSchurTwoFlavour` serves O-REX, §5j).
- The DD-HMC solves use no Schwarz preconditioner (`krylov.SchwarzPreconditioner` is measured only,
  doc/fermions_solver_profile.md §9).
- With 4^4 blocks the DD chain is far less efficient than plain HMC (above); larger blocks and
  lattices (where the paper's DD-HMC pays off) are not measured. The DD-HMC is compared with
  openQCD only through the plaquette at one point (above).
- Only `main_hmc.py` runs DD-HMC: the SNF/REX drivers and `QCDAction` do not (`PseudofermionAction`
  refuses the DD terms by exact type).
- There is no defect. A translation is a symmetry only without a boundary-condition defect.
  `DDHMCHamiltonian` takes no `plaquette_weights`, and `DDHMC.cycle` raises if the gauge term
  carries some. `translation=None` is allowed, but the fixed grid alone is not ergodic.

## 5d. PG training with fermions (`pg.py`; `main_pg_fermions.py`)

The Path Gradient (PG) training of the pure-gauge flows (doc/cnf.md) trains a velocity field
F(U, c) on the replica ladder of the bc defect, dU/dc = i F_a T_a U. Here the replicas carry
N_f = 2 Wilson fermions (even-odd, reference or `--fast`); the defect is in the gauge action only.

**Joint formulation, option (a).** A replica samples the joint density
p_c(U, φ) ∝ exp(−S_g(U; β, c) − φ†M⁻¹(U)φ), M = D̂†D̂. The general flow is a joint map
(U, φ) → (T(U), G(U, φ)); its residual gains F_φ·∇_φ S_pf − div_φ F_φ for a velocity F_φ on φ.
Option (a), confirmed on 26 November, is G = identity: the pure-gauge PG method applied unchanged to
the joint action, with each chain's φ (that of its last trajectory) held fixed. Per chain

    ξ = [∂_c S_g + F·∇S_g − div F]/V + ξ_f,   ξ_f = F·∇S_pf / V = −X†(d_F M)X / V,   X = M⁻¹φ,

where d_F is the derivative along the tangent i F U (the hopping term is linear in the links, so
(d_F D̂)x is D̂'s hopping with the links replaced by i F U). The loss is unchanged,
L = Re⟨∇_U ξ_frozen, i F_θ U⟩: ξ at frozen field parameters, the live field only in the tangent.
∂_c S comes from the gauge ladder action (`defect_ladder_action`, or its patch-local version), never
from `QCDAction` (its parameters are constants: a jvp through it is silently zero).

**The fermionic term.** Its link gradient is a Hessian-vector product of S_pf along the flow:

    d_W ξ_f·V = [−X†(d_W d_F M)X]_(X fixed) + 2 Re[X†(d_W M) Y],   Y = M⁻¹(d_F M)X.

Both terms are autograd at fixed fields (no backpropagation through CG): the first through the
sparse operator and through V = i F(U) U (the frozen field), the second through
2 Re[(D̂X)†(D̂Y)] with X, Y constants. Two solves per chain (X, Y), at `--loss-tol` (default the
term's solver tolerance), with the convergence policy of every solve. Not differentiated: the
solvers, φ, the parameters inside ξ. Validated against dense autograd of φ†(D̂†D̂)⁻¹φ (2D 4×4 and
4D 2³×4, both time signs, reference and fast). At κ = 0 the fermion term vanishes and the loss is
bitwise the pure-gauge one with the same gauge action: a plumbing check, blind to the fermion
formulas.

**Swaps** exchange labels; each configuration keeps its links and its φ. The swap ratio contains
S_pf(U_a, φ_a) and S_pf(U_b, φ_b) on both sides and they cancel configuration by configuration: the
swap is the gauge-only bc jump, no solve.

**Cost per epoch and chain**: one HMC trajectory per `--mcmc-steps` (Omelyan: 2 n_steps + 1 force
solves and 1 action solve) plus 2 loss solves. At 8⁴ with n_steps = 8, 18 + 2 solves; the gauge part
of the loss costs no solve.

**Remarks (plan, 26 November; review, 27 November).**
- The marginal objective (option (c)) is the exact transport of the conditional:
  φ_t = D̂†(U_t)η with η fixed keeps S_pf constant, div_φ F_φ = F·∇ log det M, and the joint residual
  becomes the marginal one, independent of φ. A Hutchinson trace estimates that Jacobian.
- The loss is linear in ξ, so an unbiased stochastic trace is enough for training. A sampler (SNF
  work, swap acceptance) needs the exact Jacobian per sample, because exp(−W) is not linear; the
  exact transport's Jacobian is det M(U')/det M(U), the ratio one wants to avoid. A φ flow usable in a
  sampler needs an exact and cheap Jacobian (blocks, a heavier mass).
- The φ average of (a) gives the right value of the marginal term, E_φ[ξ_f | U] = −F·∇ log det M / V,
  but not its gradient (a scalar example has an extra f (m'/m)² term). The joint optimum balances
  transporting the marginal against moving U away from where φ was drawn; it is what an acceptance
  at fixed φ sees.
- The floor of (a): at fixed φ every F-term of ξ has zero conditional mean (integration by parts in
  U), so E[ξ | φ] = E[∂_c S_g | φ]/V for every F and
  V Var(ξ) = V E_φ Var(ξ | φ) + Var_φ(E[∂_c S_g | φ])/V. The second term is a floor of
  `pinn_by_rung` that no field removes; it enters the PINN ladder metric and the `lambda` weights.
  The marginal objective has no such floor.

**Options** (as the pure-gauge trainer, 9c5d708 / 8eae43f / 54e3330):
- `--pg-action local|full` (default local): the gauge part of ξ from `DefectLocalAction`, the
  plaquettes holding a defect link or a link of the field's patch. It differs from the whole-lattice
  action by a term independent of c and of the patch links, so ∂_c S, F·∇S and the link gradient on
  the patch are the same. S_pf and its solves stay on the whole lattice. Run control at resume.
- The fermionic loss is contracted on the generator coordinates chunk by chunk,
  Σ_a F_a g_a with g_a = −Im tr(T_a U G†): every drift evaluation has the chunk's size.
- `--pg-rung-weight lambda`: rung weights τ_r/√Var_r on the variance the loss trains.
- `--residual-eta-mode hyper` for the hyper-residual fields.

**Fast sampler** (opt-in, training only, 12 December; default off, runs without it unchanged).
`--kernel cuda|cpu|auto|loop --md-kernels all|<components> [--link-layout]` with `--fast` puts the
trajectories on the fused kernels of the O-REX driver (`QCDAction(fast=True, kernel=...,
md_kernels=...)`, `fused_hmc.FusedHMC`), usually with `--force-guess zero --force-tol T` (force solves
from zero at their own tolerance; the action solves keep `--action-tol`, so the Metropolis step
stays exact). Why it was refused before: `pg_fermion_kind` accepts the terms by exact type, and the
fused term (`ParametricFusedTwoFlavourWilson`, a subclass of the fast parametric term) was not on the
list; the driver had no `--kernel`. Now the fused terms are fast PG terms: their kernels serve the
trajectory only, and the PG term (the X and Y solves, the autograd through the links) stays on the
fast torch operator with the term's colour product, precision and tolerances. What the loss takes
from the trajectory is the same: φ = D̂†η of the last refresh (heat bath on the fused hop, the same
draw of η) and the links; the loss solves start from zero. The request and its resolution are in
config.json (`fermions.kernels`; a resume on another path is refused) and run_info.json;
`--force-guess` / `--force-tol` are now in `fermions.solver` when given (they were passed to the term
before but missing from the resume check). Tests (`test_fermions_pg_kernels`): the losses, ξ, S_pf
and the parameter gradients equal the `--fast` ones bitwise at equal links and φ (joint and
quenched, double and mixed); from the same start and seed the kernel sampler (host build, and the
CUDA twin) follows the `--fast` and the reference samplers with the same HMC and swap decisions, dH
within 1e-8 and links within 1e-10 (force solves from zero at 1e-6: dH and links within 1e-6 against
`--fast` with the same settings); a kernel trainer resumed from a checkpoint repeats the
uninterrupted run bitwise (host and CUDA); the driver records, resumes bitwise and refuses the other
path. At 16⁴ (40 configurations on one A100, 10 Omelyan steps, force solves at 1e-5) a sweep takes
14.0 s, against 228 s for 20 configurations on the `--fast` path (§5j "16⁴ test with the fast
sampler").

**Quenched-loss baseline** (`--quenched-loss [--loss-beta β_q]`): same field, same dynamical
sampling, loss = the pure-gauge PG loss only (no Y solve, no Hessian-vector product), on the quenched
model of the joint action, S_g(U; β, c) + S_g(U; β_q − β, 1). The leading effect of det M is a shift
of the bulk coupling (hopping expansion), and that shift does not see the defect: the bulk sits at
β_q (the quenched coupling of the dynamical plaquette), and the defect switches off only the bare
β. Rescaling the whole ladder action to β_q would also scale the defect, which the dynamical
ensemble does not do. The metrics keep the dynamical residual (one X solve per chain), so both
losses are compared on the same quantity. A field trained by main_cnf_rex.py at β_q (HB/OR, no
solves at all) is the cheapest alternative; it can be evaluated with `--phase evaluate`.

**Measurements** (`--phase evaluate`, alias measure; `measure_fields`). Several fields
(`--fields name=path,...`, e.g. `cnf_initial.pt` saved before the first epoch, a trained
`cnf_checkpoint.pt`, a pure-gauge field) are measured on the same dynamical ensemble, same links and
φ, so their differences are paired. Since 12 December its chains have their own seed
(`derived_seed(--seed, 102)`), not the training's chains at the same `--seed` (review 04#2):
- PINN variance by rung (pinn.csv): V Var(ξ), its gauge and fermion parts, the covariance.
- Flowed swaps at fixed φ (flowed_swaps*.csv): for each chain, CF4 flow to the neighbouring rungs,
  W = S_g(U'; c') − S_g(U; c) + S_pf(U', φ) − S_pf(U, φ) − log J (the joint map (T(U), φ)). The
  acceptance of the swap (k, k+1) is min(1, exp(−W_up[a] − W_down[b])), averaged over all pairs
  of chains, against the plain swap (identity map) on the same pairs. Also the works' moments and
  ESS. One solve per chain and direction.
- φ noise (phi_noise*.csv): at fixed U, n fresh draws φ = D̂†η per chain give the mean m and the
  variance s² of ξ_f. Per rung: V Var(ξ_g), V Var(m) (bias s²/n removed), the noise V E[s²], the
  marginal V Var(ξ_g + m), and V Var(ξ) of (a) = marginal + noise. A small noise means (a) and (c)
  differ little at fixed U. `--phi-noise-gradient` adds the noise of the per-rung parameter
  gradient against its mean and the gauge gradient (2 solves per chain and draw).
- Floor (phi_floor.csv, `--phi-floor-trajectories n`): two replicas of n fixed-φ HMC trajectories
  from each chain. Cov(∂_c S(U₁), ∂_c S(U₂))/V = Var_φ(E[∂_c S | φ])/V + the autocovariance at lag 2n,
  an upper bound that tends to the floor. Also reported: Var(∂_c S)/V (the PINN variance of the zero
  field).

**Validation** (CPU; `test_fermions_pg*.py`): the term against dense autograd and finite
differences, the fast path, chunks and per-chain κ, losses, trainers (bitwise resume, distributed
gradient = single-process gradient with rung weights, Gloo), driver. Also: the local action
against the whole lattice, the quenched model and loss, a flowed work against the residual
((W_up − W_down)/2h = V ξ + O(h²)), the φ-noise and floor bookkeeping against replays, and the
evaluation phase. The review's surviving mutations are killed by `test_fermions_pg_review.py`.

**Pilot** (27–28 November; `job/debug_pg_fermions.sh` MODE=smoke/pilot). Setup: 8⁴, β = 5.6,
κ = 0.153, L_d = 2, a defect-hyper-smearing class field (hidden 16, depth 2), Adam with lr = 1e-3,
starting from the 16 thermalised configurations of the 8⁴ HMC run (trajectory 325, plaquette 0.5660).
- Cost on A100s. With 4 ranks × 4 chains an epoch takes 3.8 s: 2.4 s for the trajectory, 1.4 s for
  the loss, of which the fermion term is 0.27 s. With one GPU running 8 rungs × 2 chains it takes
  10.8 s: 8.7 s for the trajectory, 2.1 s for the loss, of which the fermion term is 1.0 s. That is
  18 trajectory solves plus 2 loss solves per chain.
- Ladder. With 4 evenly spaced rungs the plain swaps are accepted 3% and 3·10⁻⁵ of the time; with 8
  rungs, 0.10–0.63.
- Three runs. They used the joint loss, the quenched loss at β_q = 5.79, and the quenched loss with no
  shift. The matched coupling is 5.785(3), from 8⁴ quenched plaquettes 0.55950(16), 0.56866(16) and
  0.57575(15) at β = 5.75, 5.80 and 5.85. The three runs trained for ~120 epochs on identical chains.
- In-sample: the flowed-swap, PINN, φ-noise and floor numbers below (not the independent check) were
  measured with the training's seed, start and thermalisation, so measurement m sat on the links of
  training epoch m (review 04#2, fixed 12 December). To be remeasured with the evaluation's own seed.
- Flowed swaps. On a common evaluation ensemble (5 measurements × 10 chains per rung, every field on
  the same links and φ), the per-edge acceptance rises from the plain 0.40, 0.63, 0.21, 0.17, 0.15,
  0.37, 0.10 (±0.06–0.13) to 0.67, 0.80, 0.57, 0.21, 0.28, 0.63, 0.27 for the joint field. The
  untrained field has gain 1.00–1.01. The paired joint − quenched differences are −0.018(3), then
  ≤ 0.012(8) on the other edges. At this training length the fermion term buys nothing measurable.
- PINN variance. It drops from 0.010–0.048 to 0.0017–0.018 per rung. Its fermion part is
  2·10⁻⁴–1.5·10⁻³.
- φ noise of the trained field. It is 3–25% of the option-(a) variance per rung, while the variance
  of the φ-averaged part is only ~10⁻⁵. The noise of the gradient is 0.2–4% of |∇|².
- Floor. The estimate (3 fixed-φ trajectories, 10 samples per rung) is compatible with zero, within
  errors as large as Var(∂_c S)/V itself.
- Independent check. The same fields at epoch 120 were evaluated on a second ensemble, the 16 w8f
  configurations (trajectory 500, P = 0.56637(20); the 8^4 reference is now 0.566053(54), §5b),
  with 5 measurements.
  - Swap acceptance per edge: plain 0.24, 0.42, 0.47, 0.17, 0.24, 0.14, 0.14 (±0.06–0.16); joint
    field 0.37, 0.69, 0.50, 0.52, 0.33, 0.37, 0.50.
  - Paired joint − quenched (no shift): −0.016(10), −0.021(12), 0.004(7), 0.006(21), −0.005(10),
    0.004(4), 0.002(2).
  - φ-noise fraction 0.03–0.37 per rung; gradient noise / |∇|² 0.002–0.07.
  - Floor fractions, from 10 more measurements: all compatible with zero, with errors 0.15–0.8.
- Not yet resolved, from this ensemble or the first: whether the fermion term helps at longer
  training. Its share of the residual variance is a few percent, so a difference of order 0.01 in
  acceptance needs paired errors of ~0.003, about 10× the measurements used here.

**Limits.** Wilson N_f = 2 only (Hasenbusch, clover, staggered refused by type). No flow on φ. The
quenched model is a leading-order model (one coupling shift). The floor estimate is an upper bound
(lag 2n). `hmc_acceptance` covers only the last trajectory of an epoch. A fermion-trained field is
still read by main/convert_cnf_to_smearing_flow.py as a pure-gauge field: the NEO-REX layer it
builds samples the pure-gauge target. With fermions the same layer is used by
`neorex.FermionNEOREX`, whose work adds the fermion terms (§5j, "NEO-REX with fermions").

## 5e. Staggered N_f = 4 HMC: GPU validation (`job/debug_staggered_validation_fermions.sh`)

**Verdict.** The staggered N_f = 4 HMC is validated, on both the fast and the reference path,
against an exact-determinant HMC on 4^4 at β = 5.2 for am = 0.1 and am = 0.05:
- P, log det M_ee and ⟨ψ̄ψ⟩ agree within 1.6σ, at a precision of 0.02-0.07% (P), 0.07-0.18%
  (log det) and 0.16-0.43% (ψ̄ψ);
- ⟨e^{−ΔH}⟩ = 1, dH ∝ h², and reversibility holds to rounding (CG from zero) or to the solver
  tolerance (warm start);
- at 8^4 the cold and disordered starts of `main_hmc.py` agree (⟨P⟩ = 0.50211(15) at am = 0.1).

No literature value was used (see "Literature" below). Measured on 2026-12-05 on A100s (Leonardo,
debug QOS), jobs 66244589, 66247884 and 66251556.

**What is simulated.**
- The operator is D = m + K of §2: ½ in the hop, η_μ phases, antiperiodic in time, periodic in
  space. This is the unimproved Kogut-Susskind action in its standard normalisation (MILC writes
  M = 2m + D̸ = 2D), so `--mass` is the bare am. There is no Naik term, no smearing and no tadpole
  factor.
- S = S_g + φ†M_ee⁻¹φ with one pseudofermion on the even sites, M_ee = m² − K_eo K_oe and
  S_g = β Σ (1 − Re tr U_p/3). The pseudofermion integral gives det M_ee = det D, i.e. N_f = 4
  tastes in 4D, with no rooting (N_f = 2 is the RHMC of `rhmc.py`, §5g).
- ⟨ψ̄ψ⟩ = Tr D⁻¹/V = 2m Tr M_ee⁻¹/V: one staggered field (all four tastes), colour traced, per
  site. The odd block contributes as much as the even one because M_oo has the spectrum of M_ee.

**The reference: an exact-determinant HMC (part `exact4`).**
- On 4^4, M_ee is a dense 384 × 384 matrix (128 even sites × 3 colours). The chain uses the exact
  action S_g − log det M_ee, with log det M_ee = 2 Σ_i log L_ii from the Cholesky factor of M_ee.
  The force comes from autograd through the Cholesky factorisation:
  G = ∂S/∂Re U + i ∂S/∂Im U, and F = the traceless hermitian part of i U G†.
- The MD is the same two-level Omelyan scheme (fermion term outside, gauge term inside), followed
  by a Metropolis step on the exact H. The MD map is reversible and volume preserving and H is
  exact, so the chain samples e^{−S_g} det M_ee at any step size. It uses no pseudofermion, no CG
  and no stochastic estimate.
- The exact chain builds M_ee = m² + K_eo K_eo† from `assemble_staggered_hopping`. The
  pseudofermion chains apply the sparse operator (reference path) or `HalfLatticeStaggered` (fast
  path). The unit tests check that sparse and dense operators agree. The two kinds of chain share
  the gauge action, the integrator and the definition of K, so an error in K itself (phases,
  boundary) would pass this test. The free-spectrum and gauge-covariance tests in
  `test_fermions_staggered` cover that case.
- Exact observables of every configuration come from the same factor: log det M_ee and
  Tr M_ee⁻¹ = ‖L⁻¹‖²_F (0.02 s for 128 configurations).
- Checks of the dense tools, on rough 4^4 links exp(0.6 iX):
  - dense M_ee against `assemble_staggered_even_odd`: 0;
  - Cholesky log det against `slogdet`: 7.5e-14;
  - Tr M⁻¹ against the inverse: 1.8e-15 (relative);
  - exact force against a central difference (ε = 1e-5): 6.9e-8 (relative).

**4^4, β = 5.2, am = 0.1** (A100; jobs 66244589 and 66247884, 2026-12-05).
- Settings: τ = 1, Omelyan, 3 gauge substeps per outer step. The pseudofermion HMC uses 16 outer
  steps and the exact HMC 8 (its force has no stochastic part).
- Every chain records the exact log det M_ee and ⟨ψ̄ψ⟩ of each configuration.
- Errors: Gamma method (S = 2) over all chains. The spread of the chain means gives errors within
  about 30% of these.
- Cuts: cold starts at 60 trajectories (see the slow mode below), continuations at 5.

| run | start | chains × traj. | acc. | ⟨e^{−ΔH}⟩ | ⟨P⟩ | log det M_ee | ⟨ψ̄ψ⟩ | s/traj |
|---|---|---|---|---|---|---|---|---|
| exact-det. HMC | cold | 128 × 310 | 0.9955 | 0.99998(5) | 0.53345(14) | 124.280(97) | 0.49105(91) | 1.28 |
| fast pf HMC | cold | 64 × 73 | 0.978 | 0.9995(8) | 0.53367(33) | 124.18(21) | 0.4930(19) | 2.49 |
| fast pf HMC | exact chains' links | 64 × 192 | 0.978 | 1.0003(5) | 0.53361(21) | 124.37(14) | 0.4900(12) | 2.42 |
| reference pf HMC | fast run's links | 64 × 100 | 0.981 | 0.9998(7) | 0.53330(27) | 124.41(16) | 0.4891(14) | 7.48 |
| quenched HMC | cold | 128 × 509 | 0.920 | 0.9989(8) | 0.43153(11) | 60.72(5) | 1.1985(4) | 0.083 |

- Pseudofermion minus exact, in σ, for P / log det / ψ̄ψ:
  - fast, cold start: +0.59 / −0.45 / +0.93;
  - fast, continuation: +0.63 / +0.51 / −0.68;
  - reference, continuation: −0.50 / +0.69 / −1.14.
- Precision of the test (error of the difference over the value): 0.05-0.07% for P, 0.14-0.18% for
  log det and 0.31-0.43% for ψ̄ψ.
- The fermions raise P by 0.102 over the quenched value (570σ), so the test pins the fermion
  effect on P to about 0.3%. A wrong N_f or a wrong normalisation of S_pf would show up at once.
- Per pseudofermion trajectory: 35 solves (33 force solves at a relative residual of 1e-10, two
  action solves at 1e-12), 158 CG iterations per solve on both paths. No solve failed to converge (the fast path raises on one).

**Slow mode after a cold start.** The reference cold-start run of job 66244589 had only 68
trajectories. With the cut at 30 it was off by −6.5σ in P (−6.7σ in log det, +6.7σ in ψ̄ψ). The
cause is slow thermalisation, not the code:
- Take the fraction of configurations whose log det M_ee lies more than 12 below the equilibrium
  median. It is about 5% in equilibrium, but 17-24% at trajectories 10-30 after a cold start, and
  in that short run it stays at 11-13% up to trajectory 50.
- With the cut at 60, the 8 remaining trajectories of that run agree with the exact HMC (−0.6σ in
  P).
- The continuation runs from thermalised links (table) were added for this reason, and compare4
  now cuts cold starts at 60.
- An analysis that cuts a cold 4^4 staggered run at 30 is biased.

**4^4, β = 5.2, am = 0.05** (jobs 66247884 and 66251556).
- Starts: the final links of the am = 0.1 exact HMC, and in the second job the final links of
  the am = 0.05 chains.
- Cuts: 30 trajectories, or 10 for the chains started in the second job from the exact chain's
  links.
- Errors: Gamma method on the concatenated chains (numpy, S = 2).

| run | chains × traj. | acc. | ⟨e^{−ΔH}⟩ | ⟨P⟩ | log det M_ee | ⟨ψ̄ψ⟩ | s/traj |
|---|---|---|---|---|---|---|---|
| exact-det. HMC, 8 steps | 128 × 1350 | 0.9957 | 1.00001(2) | 0.53763(6) | 122.646(37) | 0.25259(19) | 1.28 |
| fast pf HMC, 16 steps | 64 × 693 | 0.974 | 0.9989(5) | 0.53770(11) | 122.747(71) | 0.25194(36) | 2.40 |
| fast pf HMC, 24 steps, from the exact links | 64 × 370 | 0.989 | 0.9998(2) | 0.53770(14) | 122.58(10) | 0.25321(57) | 3.62 |
| reference pf HMC, 16 steps, from the exact links | 64 × 176 | 0.975 | 0.9985(11) | 0.53773(21) | 122.78(14) | 0.25182(67) | 7.41 |

- Pseudofermion minus exact, in σ, for P / log det / ψ̄ψ:
  - fast, 16 steps: +0.56 / +1.26 / −1.59;
  - fast, 24 steps: +0.45 / −0.57 / +1.04;
  - reference: +0.45 / +0.96 / −1.10.
- Precision of the test: 0.02-0.04% for P, 0.07-0.12% for log det, 0.16-0.28% for ψ̄ψ.
- An excursion, now resolved:
  - Job 66247884 alone (exact 128 × 292, fast 64 × 119) gave +3.4σ in P (0.53829(22) against
    0.53747(11)), +2.7σ in log det and −2.3σ in ψ̄ψ.
  - Job 66251556 continued both chains. The fast chain came back to 0.53758(12) over the next 574
    trajectories and the exact chain gave 0.53768(6) over 1058.
  - Two new pseudofermion chains started from the exact chain's links (the reference path, and
    the fast path at 24 steps) stayed at the exact value without drift.
  - So the two short runs fluctuated in opposite directions: the 50-trajectory block means of the
    exact chain alone have a standard deviation of about 3e-4. No code was changed.
  - Comparisons from ~100 trajectories at this point are fragile.
- At 16 steps the integrator is at its edge at am = 0.05:
  - 0.14% of the trajectories have |dH| > 2 (up to 236, all rejected), several in a row on the same
    chain; at 24 steps there are none (max 0.31).
  - The 16-step value ⟨e^{−ΔH}⟩ = 0.9989(5) follows from this tail. If ΔH > 2 in a fraction f of
    the trajectories, the identity puts weight f on ΔH < −2 events of probability ∝ e^{−|ΔH|},
    which a finite sample does not contain. The expected sample value is then 1 − f = 0.9986.
  - Use 24 outer steps at am = 0.05 on 4^4.

**Molecular dynamics at 4^4** (part `md`, thermalised links, 64 chains, the same φ and P at every
step size; τ = 1, 3 gauge substeps; dH rms with its error over the chains):

| path | Omelyan n = 8 / 16 / 32 | ratio 16 → 32 | leapfrog n = 16 / 32 / 64 | ratios |
|---|---|---|---|---|
| fast | 7.0 (unstable) / 4.70(34)e-2 / 1.17(11)e-2 | 4.02 | 0.58(8) / 0.126(16) / 3.07(38)e-2 | 4.62, 4.11 |
| reference | 22 (unstable) / 4.81(65)e-2 / 1.12(14)e-2 | 4.29 | 0.70(21) / 0.118(13) / 2.83(28)e-2 | 5.92, 4.16 |

- In the stable range the ratios are 4 within errors: dH rms ∝ h², as expected for both
  second-order schemes. The two paths agree.
- Omelyan with 8 outer steps (h = 0.125) is unstable at this point: 14% of the chains of the fast
  path have |dH| > 2, and the largest dH is 44 (fast) and 174 (reference). Use at least 16 outer steps per unit
  of MD time at am = 0.1 on 4^4. The exact-determinant HMC is stable at 8 steps (acceptance
  0.9955) because its force has no pseudofermion noise.
- Reversibility (forward trajectory, momenta flipped, backward trajectory, same φ):
  - CG from zero at tolerance 1e-13: max |U₂ − U| = 1.9e-14 and |dH_fwd + dH_back| = 4.4e-11
    (fast and reference);
  - warm-started CG (`reuse_guess`, the default) at 1e-10: max |U₂ − U| = 1.3e-10 (fast) and
    2.4e-10 (reference), i.e. reversible to the solver tolerance (§6).

**8^4, β = 5.2, am = 0.1: `main_hmc.py --fermions staggered --fast`.**
- Settings: batch 16, τ = 1, Omelyan with 24 outer steps and 4 gauge substeps. Two runs, each over
  two debug jobs (the second resumed from the checkpoint): a cold start, and a disordered start
  with P = 0.40 (`--start-config`).
- P per 10 trajectories:
  - cold: 0.687, 0.531, 0.521, 0.515, … 0.502;
  - disordered: 0.499, 0.514, 0.510, 0.507, … 0.502.
  - Both reach the plateau by trajectory 60-80.
- ⟨P⟩ over 323 trajectories × 16 replicas, cut at 60:
  - cold 0.50233(24) (τ_int 8.0), disordered 0.50190(19) (τ_int 6.4): difference +1.4σ, combined
    0.50211(15);
  - cut at 100: 0.50209(22) and 0.50184(21), +0.8σ, combined 0.50196(14).
- Acceptance 0.92-0.93, dH rms 0.19.
- ⟨e^{−ΔH}⟩ = 0.997(3) (cold) and 1.008(3) (disordered), combined 1.0025(20). The disordered run
  alone is 2.8σ from 1; the cold one is 1σ off on the other side.
- Cost: 51 solves per trajectory, 225 CG iterations per solve, 8.7 s per trajectory (0.54 s per
  configuration-trajectory).
- MD (part `md8`; fast path, the 16 configurations of the cold run at trajectory 160, 4 gauge
  substeps):
  - Omelyan, n = 16 / 32 / 64: dH rms 0.31(5), 0.092(15), 0.024(4) (ratios 3.4 and 3.8);
  - leapfrog, n = 24 / 48 / 96: 3.8(5), 0.63(11), 0.15(3) (ratios 6.1 and 4.1).
- Reversibility: CG from zero at 1e-13 gives max |U₂ − U| = 3.0e-14 and
  |dH_fwd + dH_back| = 3.8e-10 (with |dH| up to 0.48); the warm start at 1e-10 gives 5.0e-10.

**Cost against Wilson** (part `cost`, A100, double precision; site-updates/s = V·B divided by
the time of one application, so one M_ee application is one staggered CG iteration and one
normal operator D̂†D̂ is one Wilson CG iteration):

| 8^4, B = 16 | ms | site-updates/s |
|---|---|---|
| staggered M_ee, reference (sparse, full lattice) | 1.60 | 4.1e7 |
| staggered M_ee, `HalfLatticeStaggered` (the fast path) | 0.306 | 2.1e8 |
| staggered half-lattice hop | 0.146 | 4.5e8 |
| Wilson D̂†D̂, `HalfLatticeWilson` | 2.39 | 2.7e7 |
| Wilson D̂†D̂, fused CUDA kernel | 0.243 | 2.7e8 |
| Wilson hop, fused CUDA kernel | 0.058 | 1.1e9 |

- 16^4 with B = 1 gives the same rates. At 16^4 with B = 4 the staggered half-lattice M_ee takes
  1.07 ms (2.5e8 site-updates/s) and the fused Wilson normal operator 0.79 ms (3.3e8).
- Per site, the unfused staggered operator is already 8× faster than the unfused Wilson one. It
  is only 1.26× slower than the fused Wilson operator, which does about 4× the work per site
  (four spin components).

**Time per trajectory at 8^4, B = 16** (part `time8`; both paths from the same links):
- fast path 8.7 s, reference path 25.3 s;
- per trajectory: 49 fermion-force and 385 gauge-force evaluations; 51 solves × 225.5 CG
  iterations = 11500 applications of M_ee.

Breakdown of the fast trajectory, from the parts measured separately:

| part | time per trajectory | share |
|---|---|---|
| M_ee: 11500 × 0.306 ms | 3.5 s | 40% |
| gauge force (`WilsonGaugeAction.force`): 385 × 7.5 ms | 2.9 s | 33% |
| the rest: CG vector algebra, 49 fermion forces, link updates, refresh | 2.3 s | 27% |

Wilson at the same volume and batch (doc/fermions_solver_profile.md §4: β = 5.6, κ = 0.153, fused
operator and MD kernels):
- 1.195 s per trajectory for 22 solves and 3190 CG loops (0.075 s per configuration-trajectory,
  7× less than staggered here);
- per CG loop, whole trajectory included: 0.37 ms for Wilson against about 0.76 ms for staggered;
- gauge force: 0.34 ms per fused call, against 7.5 ms here.

**With the gauge-force and update kernels** (`main_hmc.py --fermions staggered --fast --md-kernels
gauge_force,update`, §5b; `job/debug_staggered_md_kernels_fermions.sh`, job 66271801, A100,
2026-12-05). Part `time` starts both paths from the same links (the cold run above at trajectory 320)
with the same seeds. It times 3 trajectories after one warm-up, then 2 more with every part timed
(`bench_fermions.PartTimer`, the device synchronised around each call):

| am | MD | s/traj | solves | gauge force | update | fermion force |
|---|---|---|---|---|---|---|
| 0.1 | torch | 8.706 | 4.65 s (53%) | 2.91 s (33%) | 1.06 s (12%) | 0.11 s (1%) |
| 0.1 | kernels | 4.881 | 4.63 s (94%) | 0.135 s (3%) | 0.036 s (1%) | 0.11 s (2%) |
| 0.05 | torch | 13.148 | 9.08 s (69%) | 2.91 s (22%) | 1.06 s (8%) | 0.11 s (1%) |
| 0.05 | kernels | 9.327 | 9.08 s (97%) | 0.134 s (1%) | 0.036 s (0%) | 0.11 s (1%) |

- Speed-up: 1.78 at am = 0.1 (0.31 s per configuration-trajectory) and 1.41 at am = 0.05 (446 CG
  iterations per solve instead of 225). The spread of the three timed trajectories is below 0.5%.
- The gauge force takes 7.52 ms per call in torch and 0.20 ms in the kernel (0.29 ms with the kick and
  the move fused in), at 385 calls per trajectory. The link and momentum updates take 435 kernel
  calls instead of 769 torch ones, because every move is fused with the gauge kick before it.
- The estimate made before this measurement (8.7 s → ~6 s) left out the 1.06 s of the torch updates,
  which the table above includes in "the rest".
- With these kernels the solves are 94% of a trajectory at am = 0.1 and 97% at am = 0.05. Of the
  4.63 s, M_ee accounts for 3.5 s (11500 × 0.306 ms) and the CG vector algebra for about 1.1 s.
- Job 66276628, on another node, repeated the timing within 0.3% (speed-ups 1.782 and 1.409).
- The same chain to rounding:
  - Part `prec` integrates one trajectory from the same (U, P, φ) on both paths (job 66276628).
  - With CG from zero at 1e-13, the kernels and torch end within 2.4e-14 (am = 0.1) and 1.6e-13
    (am = 0.05) in U′, and within 4.5e-12 and 3.4e-11 in dH (|dH| up to 2.0).
  - With the production solves (warm start, 1e-10) the differences are 1.3e-9 and 5.4e-8 in dH. They
    come from two different but equally converged solves, not from the kernels. The timed
    trajectories make the same accept decisions on both paths.
  - The `main_hmc.py` runs with the seeds and starts of the 5e runs follow those (torch) runs to
    rounding (|ΔP| < 1e-8) up to trajectory 43 (cold) and 33 (disordered). On the cold start, dH
    differs by 3.6e-12 in the first four trajectories.
- Without `--md-kernels` the runs are bitwise those of the base commit (0c876dd in job 66271801,
  c8e1f8f in job 66276628): observables and final links of the reference and `--fast` runs on the
  CPU and of `--fast` at 8^4 on the GPU.

Physics with the kernels:
- Runs: three `main_hmc.py` runs at the settings above, over two jobs (66271801 and 66276628, the
  second resumed from the checkpoint). Two use the seeds and starts of 5e (cold with seed 1234,
  disordered with seed 5678) and one is an independent cold start (seed 4321).
- Errors: Gamma method; the spread of the 16 replica means agrees with them.

| run | traj. × 16 | acc. | ⟨e^{−ΔH}⟩ | dH rms | ⟨P⟩ cut 60 | ⟨P⟩ cut 100 (τ_int) |
|---|---|---|---|---|---|---|
| cold, seed 1234 | 623 | 0.926 | 0.9991(20) | 0.185 | 0.50252(18) | 0.50243(18) (9.9) |
| disordered, seed 5678 | 624 | 0.924 | 0.9983(20) | 0.185 | 0.50188(19) | 0.50189(19) (11.1) |
| cold, seed 4321 | 625 | 0.928 | 1.0036(21) | 0.187 | 0.50223(19) | 0.50214(19) (10.3) |
| combined | | | 1.0002(12) | | 0.50221(11) | 0.50216(11) |

- At the cut of 5e (60), the combined ⟨P⟩ is +0.56σ from 0.50211(15); the two runs with the 5e
  seeds alone give 0.50221(13), +0.49σ. At cut 100 it is +0.29σ from 0.50211(15) and +1.1σ from the
  cut-100 value of 5e, 0.50196(14). Acceptance and dH rms are those of 5e (0.92-0.93, 0.19).
- Cold starts are not thermalised at trajectory 60 at this point. The 20-trajectory block [60, 80)
  is at 0.5043-0.5046 in all three cold runs, the torch run of 5e included: 0.0020-0.0025 above
  the plateau. The disordered starts are at 0.5024-0.5027 there.
- Compare all cold chains with all disordered ones (5e included; errors from the spread of the 48
  and 32 replica chains). After job 66271801 alone (315 trajectories per run, cut 60), the cold ones
  lay 2.2σ higher, the same sign as the 5e pair (+1.4σ). With twice the statistics and the cut at
  100, the difference is +0.00036(27), i.e. +1.3σ. So cut cold starts at 100 here.
- am = 0.05 (job 66280000): the three runs continued from their last am = 0.1 links
  (`START_MASS=0.1`, seeds 101-103), about 165 trajectories each at 9.3 s.
  - Over trajectories 40-165: acceptance 0.74-0.77, dH rms 0.65-0.70, ⟨e^{−ΔH}⟩ = 0.990(9). The
    24 outer steps that suit am = 0.1 are short here. With dH rms ∝ h², 36 outer steps would give a
    dH rms of about 0.3 and an acceptance near 0.9 (estimate).
  - The plaquette relaxes slowly from 0.502. Its 20-trajectory block means are 0.509, 0.515,
    0.518, 0.520 and 0.521, then 0.519-0.523 over trajectories 100-165, with the three runs still
    2-3σ apart. These errors come from the replica spread: on such short tails the Gamma errors
    are 2-3× smaller and not reliable.
  - So no plaquette is quoted at am = 0.05. A run there needs several hundred trajectories after
    the change of mass.

What a fused staggered operator would still buy (estimate, not measured). Take a fused M_ee at the
bandwidth of the fused Wilson kernel: it would be about 3× faster than `HalfLatticeStaggered`, since
the Wilson normal operator moves about 3.5× the data of M_ee and takes 0.243 ms. Add a fused CG step
like Wilson's `cg`. Together they would bring the solves to ~1.4 s at am = 0.1 and ~2.7 s at
am = 0.05. A trajectory would then take ~1.7 s and ~3 s, about another 3×.

**Literature.** The plan's staggered section found no clean small-volume reference for the
unimproved action:
- Kennedy, hep-lat/0607038, is N_f = 2+1 RHMC (Binder cumulant of ψ̄ψ; the plaquette only in a
  figure);
- the R-versus-RHMC comparisons of Clark (hep-lat/0510004) and of Clark, Joó and Kennedy
  (hep-lat/0209035) would need extraction from figures and are not N_f = 4 exact HMC;
- the MILC test inputs use improved actions (asqtad/HISQ).

I know of no published N_f = 4 unimproved staggered plaquette at 4^4 or 8^4 that I could quote
with certainty, so no literature comparison is made. The plan's second reference, a Grid run
(`NaiveStaggeredFermion`), has not been built. The exact-determinant HMC above is the reference.

**Not validated for staggered.**
- No fused staggered operator exists: the hop (`--kernel`), the fermion force and the CG step run
  in torch. `--md-kernels` takes only the fermion-independent `gauge_force,update` (above).
- RHMC N_f = 2 (`rhmc.py`): compared on GPU at 4^4 in §5g (`main_hmc.py --staggered-flavours 2`,
  torch MD; `--md-kernels` is refused for the RHMC): validated at am = 0.1, −2.4σ in P at am = 0.05.
- REX, SNF and NE-MCMC with staggered fermions: CPU unit tests only (Jarzynski in mass against
  exact determinants, a REX smoke test, the SNF action term against the reference); no GPU
  physics run.
- The plan's 8^4 exact-determinant check: not done. The dense M_ee is 6144 × 6144. With the dense
  K_eo K_eo† product the exact force would take of order a second per configuration (estimate, not
  measured).
- Haar-random starts: at 8^4 (job 66243785, 10 outer steps) dH ≈ 900 and no trajectory was
  accepted in 20. Hot starts here are disordered links exp(iεX) with P = 0.40 (part `mkstart`,
  `--start-config`).
- One (β, m) point at 8^4 and two masses at 4^4; no light-mass or large-volume run.

## 5f. Clover N_f = 2: `main_hmc.py --csw` and GPU validation (`job/debug_clover_validation_fermions.sh`)

**Verdict.** The N_f = 2 clover HMC of `main_hmc.py --csw` (reference torch path) is validated on
an A100:
- Against an exact-determinant HMC on 4 × 2^3 at β = 5.6, κ = 0.13: P and log det(D†D) agree
  within 1σ at c_sw = 1 and 2. The precision is 0.03-0.05% in P, which pins the effect of c_sw on
  P to 6.5% of itself at c_sw = 1 and 1.4% at c_sw = 2.
- Against openQCD 2.4.3 at 4^4, β = 5.6, κ = 0.135, c_sw = 1: ⟨P⟩ agrees at −1.2σ (0.035%).
- The MD: ⟨e^{−ΔH}⟩ = 1 within errors everywhere (4^4 run: 0.99993(25), −0.3σ, on 4× the
  statistics of the first estimate 0.9989(5)), ΔH ∝ h² at 4^4 and 8^4, and reversibility to
  rounding (CG from zero) or to the solver tolerance (warm start).
- CUDA agrees with the CPU to 1e-12 (operators), 1e-9 (forces) and 1e-7 (ΔH of one trajectory).
  `--csw 0` is the Wilson run bitwise.

No bug was found in `clover.py`; its conventions are openQCD's traditional SW term (`isw 0`). At
8^4 with batch 16, a clover trajectory (κ = 0.135) takes 57 s, against 70 s at the Wilson
production point (κ = 0.153). Measured on 2026-12-05 (Leonardo, debug QOS), jobs 66271477,
66274769, 66280193 and 66283710; the 4^4 run was extended in jobs 66363491 and 66366495.

**What is simulated, against openQCD 2.4.3** (`doc/dirac.pdf` of openQCD; equation numbers are
that note's). `clover.py` implements the traditional Sheikholeslami-Wohlert term of openQCD
(`isw 0`), with the same normalisation of every factor:
- openQCD writes D = D_w + δD_v + m0 (2.8) with δD_v = c_sw Σ_{μ,ν} (i/4) σ_μν F̂_μν (2.9), the
  sum over all μ, ν. We use D = 2κ D_openQCD = 1 + T − κH with
  T = (i/2) κ c_sw Σ_{μ,ν} σ_μν F̂_μν = i κ c_sw Σ_{μ<ν} σ_μν F̂_μν and κ = 1/(2m0 + 8), so `--kappa`
  and `--csw` are openQCD's `kappa` and `csw`.
- σ_μν = (i/2)[γ_μ, γ_ν] (A.5) with openQCD's chiral γ matrices (§2). F̂_μν = (Q_μν − Q_νμ)/8
  (2.13) with the same four leaves, all oriented μ → ν (2.14).
- F̂ keeps its trace, as openQCD's `ftensor` does (a u(3) element, used as it is by `sw_term`).
  This is `traceless=False`, the default in `clover.py`. The su(3) projection (`traceless=True`)
  is another action: on 2^4 at β = 5.5, κ = 0.12, c_sw = 1 it shifts ⟨log det D†D⟩ by 0.014(1).
- T is hermitian and commutes with γ5, so A = 1 + T is block diagonal: two hermitian 6 × 6 blocks
  per site.
- Boundaries: openQCD's boundary type 3 (periodic gauge field, quarks antiperiodic in time,
  (2.12), (2.19), c_F = 1) is our `time_sign = −1`. The sign of the boundary time links cancels in
  every leaf, so F̂ is built from the plain links; the tests check that it does not depend on the
  sign.
- Even-odd: D̂ = A_ee − κ² H_eo A_oo⁻¹ H_oe and det D = det A_oo det D̂, i.e. (3.7) and (3.9) times
  powers of 2κ.
- Action: S = S_g + φ†(D̂†D̂)⁻¹φ − 2 log|det A_oo|. The pseudofermion term (`TwoFlavourClover`)
  sits on the outer level and the local small-determinant term (`CloverDeterminantTerm`, no solve)
  on the gauge level. The hopping part of the force is the plain Wilson one with A_oo⁻¹ inserted;
  the clover part goes through autograd (`clover_derivative`). Both were checked on the CPU
  against finite differences and against dense autograd (`test_fermions_clover`).
- openQCD guards A with a bound on the norm of the 6 × 6 inverses. `clover.py` raises instead
  when the smallest |eigenvalue| of a block is below 1e-8. Negative eigenvalues are allowed: the
  weight uses |det A_oo|.

**The option.** `main_hmc.py --fermions wilson --kappa K --csw C` (C ≥ 0, default 0).
- `--csw 0` is the plain Wilson run, bitwise: same rows, same checkpoint, same `extra` (unit test).
- `--csw C > 0` builds `CloverHamiltonian` with the run's solver settings, `--n-gauge-substeps`,
  `--integrator` and `--on-unconverged`. `--exact-logdet` then gives the clover log det(D†D)
  (dense even-odd form, 2 log|det A_oo| + 2 log|det D̂|, from `assemble_clover_even_odd`).
- It runs on the reference torch path only. `--fast`, `--kernel`, `--md-kernels`, `--kappa-heavy`
  and `--dd-blocks` are refused with an error that names them: the half-lattice operator, the
  fused kernels, Hasenbusch and DD-HMC are written for c_sw = 0.
- c_sw is in the resume key. Checkpoints without it (all earlier runs) count as c_sw = 0. The
  default run name gets `_csw<C>`; `run_meta.json` records `"run"."clover"` (c_sw, convention,
  the levels of the Hamiltonian).

**Unit tests on an A100** (job 66271477, `NEOQCD_SLOW=1`, each test class a separate unit): all
of `test_fermions_clover` (11 classes, 29 tests, including the slow `ExactComparisonTest`, 765 s),
`test_fermions_main_hmc_clover` (5) and `test_fermions_main_hmc` (17) pass. The same units ran
again after each rebase on `fermions` (jobs 66280193 and 66283710, the latter on the final code):
53 tests pass each time, with the slow test skipped (`NEOQCD_SLOW` unset). `CudaTest` builds
every object on the GPU from the CPU links and compares:
- T, A⁻¹, log|det A|, D, D̂, D̂† and the dense log det: relative 1e-12;
- S_det and its force: 1e-12; S_pf and its force (even-odd and full lattice): 1e-9;
- one trajectory (τ = 0.5, 4 Omelyan steps, CG from zero, the same P and φ): links to 1e-9,
  momenta to 1e-8, ΔH to 1e-7.

**The exact check on 4 × 2^3** (A100; job 66271477, continued in job 66280193). β = 5.6,
κ = 0.13, c_sw = 0, 1 and 2.
- The reference is an exact-determinant HMC with S = S_g − log det(D†D). The log det is
  2 (log|det A_oo| + log|det D̂|) from the dense 192 × 192 D̂ (`log_det_clover_two_flavour`,
  "assembled"), and the force comes from autograd through it. There is no pseudofermion and no CG.
  The MD is reversible and area preserving and H is exact, so the chain samples the N_f = 2
  clover weight at any step size.
- Checks of the dense tools on rough links: the assembled log det against the dense full D is
  2.1e-14 (c_sw = 1) and 7.1e-14 (c_sw = 2); the exact force against a central difference
  (ε = 1e-5) is 6.2e-10 and 6.7e-9 (relative).
- The pseudofermion HMC is `CloverHamiltonian` on the reference path, as `main_hmc.py --csw` builds
  it. Both chains take T, F̂ and A from `clover.py`, so an error in T itself would pass this
  test. The unit tests cover that case (the four leaves, the tree-level continuum limit, an
  independent 4^4 implementation of the operator and forces in `Independent4x4Test`), and so
  does the openQCD comparison below.
- Settings: 256 chains, cold start, τ = 1, two-level Omelyan with 3 gauge substeps. The exact HMC
  uses 8 outer steps and the pseudofermion HMC 12. CG at a relative residual of 1e-10 (forces)
  and 1e-12 (actions). The second job continued every chain from its final links. The first 60
  trajectories of the concatenated chains are cut.
- Errors: the larger of the Gamma method over all chains (S = 2) and the spread of the chain
  means. On the long runs the two agree within 25%. In the first job, on chains of 30-50
  trajectories after the cut, the Gamma error came out 1.5-1.7 times smaller than the spread (a
  window that is too short), hence the rule.
- s/traj is from the first job, where each run had its GPU alone (in the second the GPUs were
  shared).

| run | c_sw | chains × traj. | acc. | ⟨e^{−ΔH}⟩ | ⟨P⟩ | log det D†D | s/traj |
|---|---|---|---|---|---|---|---|
| exact-det. HMC | 0 | 256 × 102 | 0.9984 | 1.00000(2) | 0.60143(30) | 26.516(20) | 1.58 |
| Wilson pf HMC (`TwoFlavourHamiltonian`) | 0 | 256 × 215 | 0.9983 | 1.00000(2) | 0.60107(19) | 26.490(13) | 2.87 |
| exact-det. HMC | 1 | 256 × 316 | 0.9983 | 1.00000(2) | 0.60557(17) | 24.401(12) | 1.61 |
| clover pf HMC | 1 | 256 × 171 | 0.9979 | 0.99999(3) | 0.60543(22) | 24.383(16) | 6.42 |
| exact-det. HMC | 2 | 256 × 711 | 0.9979 | 1.00001(1) | 0.61692(12) | 18.709(10) | 1.62 |
| clover pf HMC | 2 | 256 × 226 | 0.9963 | 1.00001(4) | 0.61686(17) | 18.700(17) | 7.16 |
| quenched HMC | – | 256 × 364 | 0.9681 | 0.99995(26) | 0.57191(20) | – | 0.061 |

- Pseudofermion minus exact, in σ, for P / log det:
  - c_sw = 1: −0.51 / −0.92;
  - c_sw = 2: −0.30 / −0.47;
  - c_sw = 0 (Wilson path): −1.01 / −1.10.
- Precision of the test (error of the difference over the value): 0.045% (c_sw = 1) and 0.034%
  (c_sw = 2) for P; 0.083% and 0.105% for log det.
- The clover term raises P against the c_sw = 0 exact run:
  - by 0.00414(35) at c_sw = 1 (+0.69%, 12σ);
  - by 0.01549(32) at c_sw = 2 (+2.6%, 48σ).

  The test therefore pins the c_sw effect on P to 6.5% of itself at c_sw = 1 and 1.4% at
  c_sw = 2. The fermions as a whole raise P by 0.0337 (c_sw = 1) over the quenched value.
- Per pseudofermion trajectory: 26 solves, 25 (c_sw = 1), 33 (c_sw = 2) and 21 (c_sw = 0) CG
  iterations per solve. A clover trajectory takes 6.4 s against 2.9 s for Wilson. The extra cost
  comes from the A_oo⁻¹ in every D̂, the dense chiral-block eigenvalues at every operator build,
  and the autograd clover force; on this tiny lattice they dominate.
- Ergodicity: on extent-2 directions the Polyakov loops sit near Z3 centre sectors. Both chains
  are HMC from the same cold start, so a common sector bias would cancel in the comparison. The
  slow unit test (`ExactComparisonTest`, 2^4) checks the HMC against an independent sampler that
  moves between sectors, and it passes.

**Choice of κ at 8^4** (part kscan, job 66271477). CG iterations of D̂†D̂ to a relative residual of
1e-10 at c_sw = 1, on 16 thermalised 8^4 Wilson configurations (β = 5.6, κ = 0.153, P = 0.5667):

| κ (c_sw = 1) | 0.125 | 0.13 | 0.135 | 0.14 | 0.145 | Wilson κ = 0.153, c_sw = 0 |
|---|---|---|---|---|---|---|
| CG iterations, mean (max) | 54 (55) | 68 (70) | 90 (95) | 129 (144) | 190 (225) | 138 (158) |

min |eig A| on these links is 0.65-0.70 at every κ. The diagnostics use κ = 0.135: the
iterations grow smoothly with κ, with no outlier configuration, and stay below the Wilson
production point. κ = 0.14 would match that point's CG count. It was not taken because a clover
ensemble has a higher P than the Wilson links of the scan, which moves κ_c down (conservative
choice).

**MD diagnostics at κ = 0.135, c_sw = 1** (job 66274769, A100, part md4/md8). τ = 1, two-level
integrators with 4 gauge substeps, the same refresh (φ, P) at each step size, ΔH per configuration:

| lattice, links | integrator | outer steps | ΔH rms | ratio h → h/2 |
|---|---|---|---|---|
| 8^4, 16 Wilson configurations | Omelyan | 5 / 10 / 20 | 0.587(76) / 0.145(22) / 0.0367(58) | 4.06 / 3.94 |
| 4^4, 32 configurations of run4 | Omelyan | 5 / 10 / 20 | 0.088(11) / 0.0255(30) / 0.0066(8) | 3.44 / 3.86 |
| 4^4, 32 configurations of run4 | leapfrog | 10 / 20 / 40 | 0.370(38) / 0.094(11) / 0.0237(28) | 3.94 / 3.97 |

- Log-log slopes of ΔH rms against h: 2.00 (8^4 Omelyan), 1.87 (4^4 Omelyan) and 1.98 (4^4
  leapfrog). ΔH ∝ h² holds; the 4^4 Omelyan ratio at the largest step (3.44(60)) is within its error
  of 4.
- Reversibility (forward, momenta flipped, back; Omelyan, 10 steps):
  - CG from zero at a residual of 1e-13: max |U2 − U| = 1.4e-14 (8^4) and 1.2e-14 (4^4); max
    |P2 + P| = 3.5e-14 and 3.9e-14; |ΔH_fwd + ΔH_back| = 4.4e-10 and 2.9e-11;
  - warm start at 1e-10 (the default): 5.3e-10 and 2.2e-10 in U, 2.0e-9 and 6.7e-10 in P,
    1.3e-8 and 1.4e-9 in ΔH, i.e. the solver tolerance.

**Cost at 8^4, batch 16** (part time8, same links, Omelyan 10 steps, 4 gauge substeps, two
trajectories each, reference path):

| run | CG iterations/solve | s/traj | ms per CG iteration (whole trajectory) |
|---|---|---|---|
| clover κ = 0.135, c_sw = 1 | 84.6 | 57.4 | 30.8 |
| Wilson κ = 0.135 | 49.2 | 26.7 | 24.6 |
| Wilson κ = 0.153 | 141.2 | 70.4 | 22.7 |

- 44 solves per trajectory in each case.
- Per CG iteration, the clover trajectory costs 1.25× the Wilson one at the same κ and 1.36× the
  Wilson production point. The extra cost comes from A_ee and A_oo⁻¹ in every D̂ application,
  the eigenvalue check when the operator is built, and the clover force by autograd.
- At equal κ the clover run needs 1.7× the CG iterations (its κ_c is lower) and 2.15× the time.
  At κ = 0.135 it is still 0.82× the time of the Wilson production point.

**`main_hmc.py --csw 1 --kappa 0.135` runs** (reference path, τ = 1, Omelyan 10 outer steps, 4 gauge
substeps; jobs 66274769 and 66280193, the second a `--resume` of the first; the 4^4 run resumed
again in jobs 66363491 and 66366495; errors as above):

| run | trajectories × replicas (cut) | acc. | ⟨e^{−ΔH}⟩ | ΔH rms | ⟨P⟩ | CG/solve |
|---|---|---|---|---|---|---|
| 4^4, cold start | 459 × 32 (60) | 0.9893(10) | 0.99993(25) | 0.028 | 0.57099(19) | 51 |
| 8^4, from the Wilson links | 36 × 16 (10) | 0.959(10) | 1.005(8) | 0.13 | 0.56167(30) | 85 |

- ⟨e^{−ΔH}⟩ at 4^4 (Gamma method, τ_int = 0.50; the spread of the 32 replica means gives 0.00028):
  - 0.99993(25) with the cut at 60 (399 trajectories), −0.3σ from 1; 0.99996(24) with the cut at
    10 and 1.00003(26) with the cut at 100;
  - per segment: trajectories 60-154 (the first two jobs, the earlier estimate) 0.99888(51),
    −2.2σ; 155-284 (job 66363491) 1.00014(43), +0.3σ; 285-458 (job 66366495) 1.00034(38), +0.9σ;
  - per group of 8 replicas, cut at 60: 0.99970(50), 0.99967(50), 1.00033(50), 1.00001(51), all
    within 0.7σ of 1.

  The −2.0σ of the first 97 trajectories was a fluctuation: with 4× the statistics the mean is 1
  within 0.3σ. ⟨ΔH⟩ = +0.00047 against ⟨ΔH²⟩/2 = 0.00040, as expected for a reversible,
  area-preserving MD. The exact chains of the 4 × 2^3 check give 1.00000(2) at both c_sw, and 8^4
  gives 1.005(8).
- 22 solves per trajectory. In the first job the 4^4 run took 8.3 s per trajectory on its own
  GPU (8.1 s in job 66366495) and the 8^4 run 57.5 s (the time8 figure).
- The 8^4 run is not thermalised for P: it starts from the Wilson ensemble at κ = 0.153
  (P = 0.5667), the clover point at κ = 0.135 has a heavier quark, and P drifts down over the 36
  trajectories (blocks of 5: 0.5639 to 0.5608, then 0.5626). Its ⟨P⟩ is not a reference value;
  acceptance and ⟨e^{−ΔH}⟩ are.
- The resume after the rebase on the new resume keys (CG settings in the key since 5 December)
  took the old checkpoints' settings from their run_meta.json, as designed.

**openQCD 2.4.3 at the same point** (`job/debug_openqcd_clover_fermions.sh`, CPU, the qcd1 builds
of the 14 November Wilson comparison, used read-only).
- Input: the Wilson comparison's input with `isw 0`, `csw 1.0`, `kappa 0.135`, `beta 5.6`,
  `c0 1.0`; boundary type 3 with θ = 0; one full-lattice pseudofermion (ACF_TM1 with μ = 0,
  force FRF_TM1, CGNE at residuals 1e-12 (action) and 1e-10 (force)); τ = 1, two OMF4 levels
  (gauge: 1 step; fermion: NSTEP4 = 3 at 4^4, NSTEP8 = 4 at 8^4); random start.
- qcd1 refuses dtr_cnfg that does not divide nth and ntr, and file names longer than its
  NAME_SIZE. The script uses dtr_ms = dtr_cnfg = nth, ntr = 500 nth, and relative log/dat/cnfg
  directories, and stops each run after TLIM seconds.
- Each .dat record is (int32 nt, int32 iac, double dH, double avpl), one per trajectory, with
  avpl = 3 × our P. The analysis (numpy) cuts the thermalisation by nt and applies the Gamma
  method to the replicas together.
- Recipe: `BETA=5.6 KAPPA=0.135 CSW=1.0 N4=14 N8=1 sbatch --chdir=$PWD -J <name>
  job/debug_openqcd_clover_fermions.sh` in a test worktree (N4 + 16 N8 ≤ 32 ranks).

- Run (job 66280193, next to the GPU parts): 10 replicas at 4^4, one core each, seeds 1001-1010,
  NSTEP4 = 3. Each did about 9600 trajectories in 25 min (0.16 s per trajectory). The 8^4 run was
  left out: our 8^4 chain is not thermalised, so it could not be compared.

| 4^4, β = 5.6, κ = 0.135, c_sw = 1 | traj. (cut) | acc. | ⟨e^{−ΔH}⟩ | ⟨P⟩ |
|---|---|---|---|---|
| openQCD 2.4.3 | 10 × ~9100 (500) | 0.9839(4) | 1.0001(1) | 0.57124(7) |
| neoqcd `main_hmc.py --csw 1` | 32 × 399 (60) | 0.9893(10) | 0.99993(25) | 0.57099(19) |

- neoqcd minus openQCD: −0.00025(20) in P, −1.2σ, a comparison at 0.035% of P (on the first 97
  trajectories: −0.00041(34), also −1.2σ). With the cut at 2000 openQCD gives 0.57126(7). Our
  value moves with the cut within its error: −1.8σ with the cut at 20, −0.9σ at 100. The
  acceptances need not agree: the integrators differ (OMF4 with 3 steps against Omelyan with 10).
- For scale: on 4 × 2^3 at κ = 0.13, going from c_sw = 1 to 0 moves P by 0.0041 and from 1 to 2
  by 0.011 (table above). A normalisation error of T (a factor 2 in c_sw, the sum over μ < ν
  against all μ, ν, the sign of T) would shift P by an amount of that order. That is 10-30 times
  the error of this comparison, assuming that the c_sw effect at 4^4 is not much smaller (not
  measured).
- Previous failures of the script: job 66278465 died at startup on qcd1's file-name limit
  (fixed). Nothing was written to `openqcd_ref`.

**Not validated for clover.**
- The fast path, the fused kernels, Hasenbusch and DD-HMC with c_sw > 0: none exists, and the
  driver refuses them. A fast clover path needs a half-lattice D̂ with A_oo⁻¹ between the hops
  (6 × 6 block inverses per odd site) and fused kernels that apply it.
- The SNF, REX and NE-MCMC drivers and `QCDAction`: no clover option (`PseudofermionAction` refuses
  the clover term, §6).
- The exponential SW variant (`isw 1`), the boundary improvement coefficients c_F, c'_F of open or
  Schrödinger-functional boundaries (only boundary type 3 with c_F = 1 is implemented), and a
  twisted-mass term.
- The su(3)-projected F̂ (`traceless=True`) is unit-tested only; no GPU run uses it.
- No non-perturbative c_sw: the runs use c_sw = 1 and 2 as test values. Production would take c_sw
  from the literature (e.g. Jansen and Sommer, hep-lat/9803017, for N_f = 2 with the Wilson gauge
  action) and would need κ_c at that point.

## 5g. Rooted staggered RHMC, N_f = 2: GPU validation (`main_hmc.py --staggered-flavours 2`, `job/debug_rhmc_validation_fermions.sh`)

**Verdict.** The rooted staggered RHMC (N_f = 2, `rhmc.py` through `main_hmc.py
--staggered-flavours 2`) was compared with an exact-determinant HMC of det(M_ee)^{1/2} on 4^4 at
β = 5.2, conservative errors:
- am = 0.1: validated. P, log det M_ee and ψ̄ψ agree within 0.6σ, at a precision of 0.065%
  (P), 0.21% (log det) and 0.15% (ψ̄ψ).
- am = 0.05: every exact test passes, so the remaining −2.4σ is most likely a fluctuation; the
  statistics alone do not decide it yet.
  - Exact tests (below, job 66379910): every ingredient the exactness of the RHMC rests on agrees
    with the dense 384 × 384 M_ee on 4^4 at am = 0.05 and 0.1, on 8 thermalised fields of the
    exact and RHMC chains and 5 hot or short-thermalised ones. The heat-bath covariance times the
    Metropolis r_S is 1 to 7e-12, the action is exact to 1e-13, the noise-averaged force equals
    the determinant force to 2e-10, and the ΔH of a driver trajectory equals the dense one to
    1.5e-11. The reference passes the same tests: action, force, conventions, reversibility.
  - Statistics: with all data (the exact chain at 4390 trajectories, the RHMC at 1113 measured
    trajectories in five groups, 128 chains each), P differs by −4.1(1.8)e-4 (bootstrap over
    chains, −2.35σ; −4.3(1.8)e-4 with the conservative errors), log det by −2.4σ and ψ̄ψ by
    +2.4σ: one deviation seen in three correlated observables. Its size halved with its error,
    so it neither went away nor grew beyond 3σ. The new data alone, independent of the old,
    give −3.5(2.1)e-4 (−1.7σ). Paired with the exact chain over the same trajectories, the three
    groups started from its links give −0.8(3.1)e-4 (−0.3σ). This is compatible with 0 and
    with −4e-4.
  - ⟨e^{−ΔH}⟩ is 1 on both sides (exact 1.00003(2), RHMC 1.00003(6)). No code was changed.
  - About 3× the present data on both sides, about 8 more four-GPU debug jobs, would put a 4e-4
    bias at 4σ or exclude it at 4σ (open, §6).
- Diagnostics: ⟨e^{−ΔH}⟩ = 1 within 1.5e-4, dH rms ∝ h² for Omelyan and leapfrog, and
  reversibility to rounding (the multishift CG starts from zero).
- Approximation accuracy: degrees cut to about half (errors 1e-7 instead of 1e-12) give no
  visible bias.
- Plaquette ladder: N_f = 4, N_f = 2 and quenched are separated by more than 150σ at both masses.
- Cost: the RHMC costs 1.4-1.5× the N_f = 4 reference HMC.

No bug was found in `rhmc.py` or `rational.py`. Measured on 2026-12-05 on A100s (Leonardo, debug
QOS), jobs 66271444, 66274469, 66277082 and 66280929; the am = 0.05 point was extended (part E) in
jobs 66363491, 66366495, 66369424 and 66373420; the exact tests ran in job 66379910.

**What is simulated** (`rhmc.py`, `rational.py`, `solver.multishift_cg`).
- The weight is det(M_ee)^γ with γ = N_f/2^{D/2}: γ = 1/2 for N_f = 2 in 4D. M_ee = m² − K_eo K_oe =
  m² + K_eo K_eo† is the even-site operator of §5e (det M_ee = det D, four tastes), so the RHMC
  takes the square root of the N_f = 4 weight of §5e. Same D = m + K, phases, boundary
  conditions and gauge action; `--mass` is the bare am.
- One pseudofermion φ on the even sites (n_pf = 1 by default; n_pf fields carry det^{γ/n_pf}
  each) with three rational functions on the spectral interval [λ_lo, λ_hi] of M_ee, in
  partial fractions r(x) = a_0 + Σ_k a_k/(x + b_k):
  - action and Metropolis: S_pf = φ† r_S(M_ee) φ, r_S ≈ x^{−1/2};
  - heat bath: φ = r_H(M_ee) η with η complex Gaussian (density e^{−η†η}), r_H ≈ x^{+1/4}, so φ has
    covariance r_H² ≈ M^{1/2}, the distribution e^{−φ†M^{−1/2}φ};
  - MD force: the exact gradient of S_F = φ† r_F(M_ee) φ, r_F ≈ x^{−1/2} with a looser tolerance.
- All shifted solves of one field come from one multishift CG, always started from zero, so the
  force is a deterministic function of the links. Force solves use `--solver-tol` (default
  1e-10), the action and heat-bath solves `--action-tol` (default min(solver tol, 1e-12)). Every
  solve checks the true residual of every shift against 10·max(tol, 1e3 ε) and raises otherwise.
- Approximations. x^{±1/2} uses Zolotarev's optimal approximation (coefficients in 40-digit
  arithmetic), x^{1/4} the rational Remez algorithm in multiprecision. The degree is the lowest
  whose certified maximal relative error on the interval is below the tolerance
  (`--rhmc-action-approx-tol` for r_S and r_H, default 1e-12; `--rhmc-force-approx-tol` for r_F,
  default 1e-7), or is given (`--rhmc-*-degree`). The certificate is a dense compensated-arithmetic
  scan plus an allowance for rounding (`rational.py` docstring). At β = 5.2 (built in 4-6 s):

  | am | interval [λ_lo, λ_hi] | r_S: degree, error | r_H: degree, error | r_F: degree, error |
  |---|---|---|---|---|
  | 0.1 | [0.0099010, 16.170] | 15, 3.75e-13 | 15, 2.73e-13 | 9, 3.93e-8 |
  | 0.05 | [0.0024752, 16.163] | 17, 4.51e-13 | 17, 3.28e-13 | 10, 6.50e-8 |

- Spectral bounds. The default interval is [m²/(1 + margin), (m² + D²)(1 + margin)], margin
  0.01 (`--rhmc-margin`). Both ends are rigorous for any gauge field: K_eo K_eo† ≥ 0 gives λ ≥ m²,
  and ‖K‖ ≤ D (K = Σ_μ η_μ(V_μ − V_μ†)/2 with V_μ unitary) gives λ ≤ m² + D². So the spectrum cannot
  leave the interval, and nothing needs checking at run time. The upper end is about 2× the
  measured λ_max of rough fields (≈ m² + 7.3 in 4D), which costs about one pole. The library
  accepts a narrower interval only with `unsafe_bounds=True`, and then an optional power
  iteration (`spectrum_check_iterations`) raises when the estimate of λ_max (a lower bound on it)
  exceeds the interval; the lower end is not checked. The driver does not expose narrower bounds.
- Exactness. The MD integrates S_F exactly (reversible, area preserving), and the Metropolis
  step uses H with r_S, so the chain samples e^{−S_g} det r_S(M_ee)^{−1} whatever r_F is. Two
  approximations remain:
  - det r_S^{−1} differs from det M^{1/2} by Π_i (1 + ε_i)^{−1}, |ε_i| ≤ δ_S, over the
    n_c = V N/2 eigenvalues. The log of the ratio of the exact to the simulated weight is
    bounded by b = n_pf n_c |log(1 − δ_S)| on every configuration, so an expectation value of a
    positive observable is biased by a relative amount of at most e^{2b} − 1 ≈ 2b. On 4^4:
    b = 1.44e-10 (am = 0.1) and 1.73e-10 (am = 0.05); on 8^4 2.30e-9. It grows with the volume
    (32^4: about 6e-7 at the same δ_S).
  - the heat bath draws φ with covariance r_H², not r_S^{−1}: relative error ≤ 2δ_H + δ_S per
    eigenvalue, plus the solver error times the cancellation of the x^{+1/4} partial fractions
    (37 at am = 0.1, 53 at am = 0.05; `rational.py`, Guarantee).

  No reweighting is implemented. `approximation_info()` (run_meta.json `run.rhmc`) records the
  degrees, the certified errors, the cancellation factors and b.

**The reference: exact-determinant HMC of det(M_ee)^{1/2}** (part `exact4`).
- The HMC of §5e with S = S_g − ½ log det M_ee: dense Cholesky of the 384 × 384 M_ee, force by
  autograd. No pseudofermion, no rational function, no CG.
- Checks on rough links: |S + ½ slogdet| = 3.7e-14 (am = 0.1) and 6.4e-14 (am = 0.05); the force
  against a central difference agrees to 6.9e-8 and 4.3e-8 (relative).
- Omelyan, τ = 1, 8 outer steps, 3 gauge substeps, 128 chains from a cold start.
- 801 trajectories at am = 0.1, and 832 + 199 + 253 + 1032 + 1036 + 1038 = 4390 at am = 0.05
  (continued in the fourth job and in the four jobs of part E). 1.3 s per trajectory, acceptance
  0.997 and 0.9955, dH rms 0.008 and 0.011.

**Exact tests at 4^4** (`test/test_fermions_rhmc_exact4d.py`; job 66379910, 2026-12-05).
- What is compared. The RHMC term is built as the validation job builds it: the job's
  `rhmc_hamiltonian`, i.e. `main_hmc.build_hamiltonian` with `--staggered-flavours 2` and the
  default approximations and tolerances. The reference objects (`ExactDetTerm`, `dense_M`,
  `exact_observables`, the exact HMC's Hamiltonian) are the job's own code, imported from its
  heredoc, so the reference is tested as it ran. M_ee is built by applying the RHMC term's
  operator to the 384 unit vectors and is diagonalised in float64.
- Fields. Ten fields on the A100 (`NEOQCD_RHMC_EXACT_LINKS`), each at both masses: fields 0 and 64
  of the last links of the exact chain and of the cold RHMC chain at am = 0.05 and at am = 0.1,
  and two Haar-random fields. The unit tests add a Haar field and two short-thermalised ones
  (P = 0.452 and 0.471) generated inside the test. Every check passes. The table gives the worst
  value over the ten fields; the unit-test fields give the same orders of magnitude.

| check | am = 0.05 | am = 0.1 | limit |
|---|---|---|---|
| spectrum: min (λ_min − m²), max (λ_max − m²) | 5.3e-6, 6.96 | 5.3e-6, 6.96 | ≥ 0, ≤ 16 |
| dense M of the RHMC operator against the reference's `dense_M` (relative) | 6.7e-16 | 6.6e-16 | 1e-13 |
| S_pf = φ†r_S(M)φ from `action` against φ†M^{−1/2}φ (8 Gaussian φ, relative) | 8.1e-14 | 4.8e-14 | 1e-10 |
| \|Σ_i log(r_S(λ_i) λ_i^{1/2})\| (the bound b) | 4.4e-12 (1.7e-10) | 4.3e-12 (1.4e-10) | b |
| max_i \|r_H(λ_i)² r_S(λ_i) − 1\| | 1.7e-13 | 1.4e-13 | 2e-12 |
| R_H (the refresh path applied to the e_j) against M^{1/4} (Frobenius, relative) | 2.0e-12 | 1.9e-12 | 1e-10 |
| R_H² and R_H R_H† against M^{1/2} | 3.9e-12, 3.8e-12 | 3.7e-12, 3.6e-12 | 1e-10 |
| R_H R_H† R_S − 1 (heat-bath covariance times the Metropolis r_S) | 6.9e-12 | 5.7e-12 | 1e-10 |
| refresh: φ − R_H η; S_pf at the refresh links − \|η\|² (relative) | 1.2e-12; 9.4e-13 | 1.2e-12; 5.9e-13 | 1e-10 |
| Σ_j F[r_S](R_H e_j) against F_det (relative) | 1.8e-10 | 1.2e-10 | 1e-8 |
| Σ_j F[r_F](R_H e_j), the MD force function, against F_det (relative) | 7.3e-7 | 4.3e-7 | 1e-5 |
| S_det of the reference + ½ Σ_i log λ_i | 4.8e-13 | 1.8e-13 | 1e-9 |
| F_det against the exact derivative −Re tr(K†M^{−1}dK); against a 4th-order difference | 2.6e-13; 2.7e-10 | 9.7e-13; 2.1e-9 | 1e-10; 1e-7 |
| exact HMC (8 Omelyan steps, forward, flip, forward): max \|U₂ − U\|; \|ΔH_f + ΔH_b\| | 6.0e-15; 3.6e-12 | 6.1e-15; 3.7e-12 | 1e-11; 1e-9 |
| one RHMC trajectory (`HMC.trajectory`, 16 / 12 steps): ΔH − dense ΔH (replayed draws) | 1.5e-11 | 1.1e-11 | 1e-8 |

- Normalisations. η is circular complex Gaussian with density π^{−n} e^{−η†η} on the even sites
  and zero on the odd ones. Over 24576 components per field (the CUDA generator of the runs),
  ⟨|η|²⟩ − 1, ⟨η²⟩ and ⟨|η|⁴⟩ − 2 stay below 1.6e-2, 1.4e-2 and 8.6e-2, inside 5σ (3.2e-2, 4.5e-2,
  0.14). A real η, or a variance of ½ or 2, would fail at once. Since E[ηη†] = 1, the Gaussian
  average of the force is the sum Σ_j F(R_H e_j) over the 384 unit vectors, not their mean. Its
  projection on F_det is 1.000000 at both masses, which pins the exponent ½, N_f and every factor
  of 2.
- Heat bath. Its error, 2e-12, comes from the multishift solves at 1e-12; the approximation r_H
  contributes 2e-13, and with the solver at 1e-14 the total is 2.1e-13.
- MD force function. r_F (error 6.5e-8) gives the force to 7e-7, because its derivative errs more
  than its value (per eigenvalue up to 6.5e-6). This affects only the acceptance, not the weight.
- Structure. Both Hamiltonians have the fermion term outside and the gauge term inside with 3
  substeps, the same `WilsonGaugeAction` (equal to the last bit), β = 5.2, the same mass, exponent
  ½, antiperiodic time and n_pf = 1.
- Not repeated here: the RHMC's own reversibility (4e-12, see "Molecular dynamics").
- Run times: `SpectrumActionTest` 39 s, `ReferenceTest` 74 s and `HeatbathForceSmallTest`
  (2^3 × 4) 25 s on one CPU thread; `HeatbathForceTest` (4^4, 384 right-hand sides per solve) 86 s
  on the A100 for all six (field, mass) pairs (`NEOQCD_SLOW=1`); `SavedLinksTest` 286 s.

**Runs** (β = 5.2, 4^4; every run has 128 independent chains, τ = 1, Omelyan with 3 gauge
substeps).
- The RHMC is the driver's Hamiltonian (`main_hmc.parse_args` and `build_hamiltonian` with
  `--staggered-flavours 2`): 12 outer steps at am = 0.1 and 16 at am = 0.05, acceptance 0.991
  and 0.992, dH rms 0.025 and 0.022.
- The observables of every configuration are exact, as in §5e: the dense log det M_ee, and
  ψ̄ψ = 2m Tr M_ee⁻¹/V.
- RHMC chain groups:
  - cold: a cold start continued over the jobs, cut at 100 trajectories. The exact chain at
    am = 0.05 reaches its plateau after about 80 trajectories; a cut at 60 is given as a check.
  - from exact: from the last links of the exact chain, cut at 10.
  - from exact 2 (am = 0.05 only): from the exact chain continued for 199 trajectories (about
    20 τ_int), so its start is independent of the others. Cut at 10.
  - loose: from the exact links, with `--rhmc-action-approx-tol 1e-6
    --rhmc-force-approx-tol 1e-4`.
  - warm (am = 0.05, part E): default approximations, from the last links of the loose chain,
    cut at 10.
  - from exact 3 (am = 0.05, part E): from the exact chain at its trajectory 1284 (end of the
    first part-E job), cut at 10.
- Part E (`E_LANES` in the job script) continues the cold, from exact and from exact 2 groups
  and starts the two new ones. Several groups run as one batch of 128 chains each in one process
  and are saved per group (`part_rhmc4_joint`); the exact chain has a GPU of its own.

**Errors.**
- Each group gets a Gamma-method error (S = 2). On the RHMC chains of 40-250 trajectories the
  Gamma method finds τ_int(P) ≈ 1.5-5, against 5.6 (am = 0.1) and 8.8 (am = 0.05) on the exact
  chains of 700-930 trajectories, and its errors are up to 2.7× smaller than the spread of the 128
  chain means. After part E (am = 0.05, 139-314 measured trajectories per group) it finds
  τ_int(P) = 4.2-6.6 against 9.6 on the exact chain of 4290, and its errors are 1.2-1.6× smaller
  than the spread. On the exact chain the two errors agree (8.4e-5 and 8.5e-5).
- So the numbers below use the conservative error: the larger of the Gamma error and the error
  from the spread of the chain means. The latter matches the spread of the exact chain's own
  window means of the same length (4.0e-4 against 4.3e-4 for 153 trajectories at am = 0.05).
- "RHMC" is the inverse-variance mean of the groups with the default approximations.

**RHMC against the exact HMC:**

| am | observable | exact HMC | RHMC | difference | precision of the test |
|---|---|---|---|---|---|
| 0.1 | P | 0.45874(15) | 0.45881(26) | +0.2σ | 0.065% |
| 0.1 | log det M_ee | 73.858(75) | 73.92(13) | +0.4σ | 0.21% |
| 0.1 | ψ̄ψ | 1.0679(8) | 1.0669(14) | −0.6σ | 0.15% |
| 0.05 | P | 0.46497(8) | 0.46454(16) | −2.4σ | 0.039% |
| 0.05 | log det M_ee | 64.930(57) | 64.64(11) | −2.4σ | 0.19% |
| 0.05 | ψ̄ψ | 0.93062(74) | 0.9344(14) | +2.4σ | 0.17% |

At am = 0.05 before part E (3-4× less data) the rows were P 0.46516(19) against 0.46444(30)
(−2.0σ), log det 65.03(13) against 64.61(20) (−1.7σ) and ψ̄ψ 0.9293(17) against 0.9345(26)
(+1.6σ).

Per group (differences in P, log det, ψ̄ψ):
- am = 0.1:
  - cold (219 trajectories, 119 after the cut): +0.8σ, +0.9σ, −1.0σ;
  - from exact (108): −0.6σ, −0.4σ, +0.2σ.
- am = 0.05 (after part E; P of the group in brackets):
  - cold (414 trajectories, 314 after the cut; 0.46438(31)): −1.8σ, −1.9σ, +1.9σ;
  - from exact (310, 300 after the cut; 0.46457(33)): −1.2σ, −0.8σ, +0.6σ;
  - from exact 2 (224, 214; 0.46434(31)): −1.9σ, −2.0σ, +2.2σ;
  - from exact 3 (156, 146; 0.46475(48)): −0.4σ, −0.5σ, +0.5σ;
  - warm (149, 139; 0.46506(46)): +0.2σ, −0.1σ, +0.1σ.
- The five am = 0.05 groups agree with one another: χ² = 2.2 for 4 degrees of freedom about
  their weighted mean.
- With the cold cut at 60, the combined differences are +0.5σ, +0.8σ, −1.0σ (am = 0.1) and
  −2.1σ, −2.1σ, +2.1σ (am = 0.05; P −3.8(1.8)e-4).

The history at am = 0.05:
- The exact chain alone has 40-trajectory excursions of ±2e-3 in P. The standard deviation of
  its 150-trajectory window means is 4e-4.
- The cold RHMC chain ran at about 0.4627 for 40 trajectories (its trajectories 150-190). This
  was the main source of its −2.2σ before part E.
- The combined difference in P after each job: −7.2(3.6)e-4 before part E, then −6.8(2.9),
  −5.3(2.4), −4.5(2.0) and −4.3(1.8) e-4 after the four part-E jobs. The size shrinks with the
  error, so the significance stays at 2.0-2.4σ.
- Split into independent halves: the data of the first four jobs give −7.2(3.6)e-4 (−2.0σ); the
  part-E data alone (every group's new trajectories, no cut needed for the continued chains,
  against the exact chain's last 3359 trajectories) give −3.5(2.1)e-4 (−1.7σ), with log det at
  −1.8σ and ψ̄ψ at +1.9σ.
- As in §5e at the same mass, comparisons from about 100 trajectories are fragile here.

**Bootstrap over chains and paired differences** (am = 0.05, all data: the exact chain after its
cut, 4290 trajectories, and the five RHMC groups, 1113 measured trajectories, 128 chains each;
cold cut 100, the other groups cut at 10).
- Unweighted mean. Every measured (trajectory, chain) entry of the RHMC groups weighs the same.
  The bootstrap draws the 128 chain indices, the same ones on both sides, because the groups
  started from exact chain i descend from it. P: exact 0.46497(9), RHMC 0.46456(15), difference
  −4.1(1.8)e-4 (−2.35σ); log det −0.28(12) (−2.4σ); ψ̄ψ +3.5(1.5)e-3 (+2.4σ). Drawing the two
  sides independently gives the same error (−2.36σ), since their chain means are uncorrelated.
  With the cold cut at 60: −3.6(1.7)e-4 (−2.1σ). This error comes from the spread of the chain
  means, the larger of the two errors (see Errors). The per-group results match the list above
  within 0.1σ. The am = 0.1 control gives +0.4(3.1)e-4 (+0.1σ).
- Paired. Each RHMC chain i of a group started from the exact chain's links is compared with exact
  chain i over the same trajectories after the branch point:
  - from exact (exact trajectories 842-1141): −0.2(4.6)e-4;
  - from exact 2 (1041-1254): −2.1(4.6)e-4;
  - from exact 3 (1294-1439): −0.3(6.6)e-4;
  - combined per chain (weights = measured trajectories): −0.8(3.1)e-4 (−0.3σ); log det
    −0.04(21), ψ̄ψ +0.6(2.7)e-3.

  The paired chain means are uncorrelated (|ρ| ≤ 0.05): after the cut an RHMC chain has lost its
  correlation with its parent, so pairing removes no noise. The paired result differs from the
  unpaired one mainly because the exact chain lies below its overall mean over trajectories
  842-1439 (next item). It is compatible with 0 and with −4e-4, so it does not decide.
- The exact chain by windows [100, 832), [832, 1284), [1284, 2316), [2316, 3352), [3352, 4390):
  0.46529(22), 0.46475(25), 0.46486(18), 0.46493(16), 0.46500(19). χ² = 3.3 for 4 degrees of
  freedom about the mean, so the reference is stable.
- What would decide it. Per chain-trajectory, N × error² of P is 3.4e-3 (RHMC) and 4.0e-3
  (exact). The cost per chain-trajectory is 0.118 GPU-s (RHMC, 384 chains in one process, 45.4 s
  per trajectory) and 0.010 GPU-s (exact). An error of 1.0e-4 on the difference puts a 4.1e-4
  bias at 4σ. At the cheapest split it needs about 2.9× the present data on both sides:
  - about 280k more RHMC chain-trajectories (9 GPU-h);
  - about 1.0M more exact chain-trajectories (3 GPU-h).

  That is about 8 four-GPU debug jobs of part E, each with one exact lane and three RHMC lanes of
  384 chains. Continuing the 640 thermalised RHMC chains needs no new cut. If there is no bias,
  the same data exclude 4e-4 at 4σ.

**Plaquette ladder** (same β, lattice and action):

| am | N_f = 4 (§5e) | N_f = 2, exact HMC | N_f = 2, RHMC | quenched |
|---|---|---|---|---|
| 0.1 | 0.53345(14) | 0.45874(15) | 0.45881(26) | 0.43142(11) |
| 0.05 | 0.53763(6) | 0.46497(8) | 0.46454(16) | 0.43142(11) |

The quenched value comes from 861 trajectories here (0.43153(11) in §5e). N_f = 2 (exact HMC)
lies 360σ (am = 0.1) and 700σ (am = 0.05) below N_f = 4, and 150σ and 240σ above the quenched
value.

**Approximation accuracy** (runs "loose": `--rhmc-action-approx-tol 1e-6
--rhmc-force-approx-tol 1e-4`):

| am | degrees r_S / r_H / r_F | errors | bias bound b | P − exact | P − default RHMC |
|---|---|---|---|---|---|
| 0.1 | 8 / 8 / 5 (default 15 / 15 / 9) | 2.7e-7 / 1.9e-7 / 9.3e-5 | 1.05e-4 | +0.0σ | −0.1σ |
| 0.05 | 9 / 9 / 6 (default 17 / 17 / 10) | 3.6e-7 / 2.5e-7 / 6.0e-5 | 1.38e-4 | −2.0σ | −1.1σ |

- With b ≈ 1.4e-4 the bias of P is below 1.3e-4, under the errors. The loose runs agree with
  the default ones (log det and ψ̄ψ likewise), so the default tolerances (1e-12 / 1e-7) are far
  from limiting at this volume.
- They also cost little: halving the degrees saves 2-7% of the time per trajectory (11.3 against
  12.2 s at am = 0.1). The CG iterations, set by the smallest shift, dominate.

**⟨e^{−ΔH}⟩.**
- Exact HMC: 1.00002(3) (am = 0.1) and 1.00003(2) (am = 0.05, 4290 trajectories after part E).
- RHMC, default approximations, all groups: 1.00006(15) (am = 0.1) and 1.00003(6) (am = 0.05,
  after part E; per group 1.00000(11), 1.00002(12), 1.00005(14), 1.00006(16), 1.00005(17) for
  cold, from exact, from exact 2, from exact 3 and warm).
- Loose: 0.99986(21) and 0.99967(19).
- After the second job the am = 0.05 RHMC value was 1.00059(18) on 112 trajectories. It came
  back to 1 with three times the data; nothing was changed.
- Acceptance at am = 0.05 after part E: exact 0.99552(9) (8 steps, dH rms 0.011), RHMC
  0.9907(5)-0.9917(7) per group (16 steps, dH rms 0.022). The Hamiltonians differ (exact
  determinant against one pseudofermion), so the acceptances need not agree.

**Molecular dynamics** (part `md`; 64 configurations from the cold RHMC chain at trajectory 111
(am = 0.1) and 68 (am = 0.05); the same φ and P at every step size; dH rms with its error over
the chains):

| am | Omelyan n = 8 / 16 / 32 | ratios | leapfrog n = 16 / 32 / 64 | ratios |
|---|---|---|---|---|
| 0.1 | 7.03(69)e-2 / 1.61(15)e-2 / 4.09(38)e-3 | 4.37, 3.93 | 0.212(20) / 5.19(48)e-2 / 1.29(12)e-2 | 4.09, 4.02 |
| 0.05 | 0.271(34) / 2.82(26)e-2 / 7.42(68)e-3 | 9.62, 3.80 | 0.313(31) / 7.44(75)e-2 / 1.84(19)e-2 | 4.20, 4.04 |

- In the stable range the ratios are 4 within errors: dH rms ∝ h² for both second-order schemes.
- Omelyan with 8 steps is stable at am = 0.1 (max dH 0.21), unlike the N_f = 4 HMC of §5e, whose
  fermion force is about twice as large. At am = 0.05 it is at its edge (dH rms 0.27, ratio 9.6 to
  16 steps); 16 steps (the production setting here) give dH rms 0.028.
- Reversibility (forward trajectory, momenta flipped, backward trajectory, same φ; the multishift
  CG always starts from zero):
  - at the default tolerance 1e-10: max |U₂ − U| = 4.2e-12 (am = 0.1) and 4.3e-12 (am = 0.05),
    |dH_fwd + dH_back| = 5.0e-10 and 3.3e-10;
  - at 1e-13: max |U₂ − U| = 1.2e-14 and 1.7e-14, |dH_fwd + dH_back| = 1.8e-11 and 3.9e-11.

**Cost** (parts `time4` and `time8`; the RHMC and the N_f = 4 HMC of §5e, reference and fast
path, from the same links with the same integrator; am = 0.1; A100, double precision):

| | RHMC N_f = 2 | N_f = 4 reference | N_f = 4 fast |
|---|---|---|---|
| 4^4, B = 64, 16 steps: s per trajectory | 16.2 | 10.7 | 3.3 |
| solves per trajectory × CG iterations per solve | 36 × 242 | 35 × 222 | 35 × 222 |
| whole trajectory per CG iteration | 1.86 ms | 1.38 ms | 0.44 ms |
| 8^4, B = 16, 24 steps, 4 gauge substeps: s per trajectory | 35.3 | 25.6 | 8.8 |
| solves per trajectory × CG iterations per solve | 52 × 249 | 51 × 225 | 51 × 225 |
| whole trajectory per CG iteration | 2.73 ms | 2.23 ms | 0.77 ms |

- The RHMC costs 1.5× (4^4) and 1.4× (8^4) the N_f = 4 reference path. It needs about 10% more CG
  iterations per solve (the multishift CG runs until its smallest shift converges) and carries
  9-17 shifted vectors per iteration.
- There is no fast (half-lattice) RHMC term, so the RHMC is 4-5× slower than the fast N_f = 4 HMC.
- Validation runs at batch 128: 12.1 s per trajectory at am = 0.1 (12 steps, 28 solves × 239 CG
  iterations) and 20.9 s at am = 0.05 (16 steps, 36 solves × 330); the exact HMC takes 1.3 s.
- Part E (am = 0.05, 36 solves × 345 CG iterations): one process with 128, 256 and 384 chains
  takes 22, 32.4 and 45.4 s per trajectory, so a joint batch of three groups costs 15 s per group
  trajectory. Two separate RHMC processes on one GPU take 39 s each. The exact HMC needs a GPU of
  its own: 1.28 s per trajectory alone, 5.2 s next to another process.

**The driver at 8^4** (job 66274469). `main_hmc.py --fermions staggered --staggered-flavours 2
--beta 5.2 --mass 0.1 --batch 16 --n-steps 24 --n-gauge-substeps 4 --start-config <the 8^4 N_f = 4
checkpoint of §5e>`: two trajectories, then `--resume` to four. 35.4 s per trajectory, 52 solves ×
249.5 CG iterations, acceptance 0.98. P goes from 0.496 to 0.484 in four trajectories, away from the
N_f = 4 value 0.502 towards a smaller N_f = 2 value. run_meta.json has n_flavours 2, two segments
and `run.rhmc` (degrees 15 / 15 / 9, bias bound b = 2.30e-9).

**Not validated.**
- Wilson RHMC (N_f = 1 or 2+1 Wilson): not implemented; `rhmc.py` is staggered only.
- REX, SNF, NE-MCMC and DD-HMC with rooted staggered fermions: not wired. `QCDAction` and the
  SNF/REX drivers use the unrooted `StaggeredPseudofermion`; `--staggered-flavours` exists in
  `main_hmc.py` only.
- No fast path and no fused kernels for the RHMC (`--fast` is refused, `--kernel` and
  `--md-kernels` are Wilson only): reference operator, 1.4-1.5× the cost of the N_f = 4 reference
  path.
- am = 0.05 at −2.4σ in P after 4× the statistics (see the verdict). The exact tests at 4^4 pass,
  so a fluctuation is the likely reading, but the data do not exclude a bias of about 4e-4. Open:
  about 3× the present data on both sides (about 8 four-GPU debug jobs) would decide it at 4σ.
- On GPU only N_f = 2 with n_pf = 1 at 4^4, am ≥ 0.05. n_pf > 1 and N_f = 1 (γ = 1/4) are tested
  only in the CPU unit tests. At 8^4 there are only four trajectories (a driver check, no
  physics). Narrower spectral bounds (`unsafe_bounds`) are a library option only.
- `--md-kernels` (the staggered gauge-force and update kernels) is refused with
  `--staggered-flavours`; the RHMC runs the torch MD.

## 5h. One block around the defect, and the noise of the Schur term along a block-only protocol (`defect_block.py`, `main/measure_orex_schur_fermions.py`)

First two steps of `orex_neorex_fermions_plan.md` (its steps 2 and 1): the decomposition and a
measurement. The O-REX sampler built on them is §5j.

**Verdict.**
- The factorisation det D = det D_Λ · det D_rest · det R is exact to rounding. Unit tests: 2D
  8×8 SU(3), 4 × 2³ SU(3) and 4^4 SU(2), with and without even-odd, both time signs, phase
  included, mismatch below 1e-9. The frozen-noise Schur estimator obeys
  E_η e^{−W_Schur} = |det R(U)|²/|det R(U_0)|² (2D, dense spectrum and 4000 noise fields).
- The bullets below up to option 3 are the 8^4 measurement at margin 2; 16^4, the margin and
  several noise fields follow them.
- The noise of the Schur term does not depend on the coupling step Δc. It grows with how far the
  active links move. With τ = 1 updates it is close to its plateau after one to three updates.
  Per replica, Var W_Schur is:
  - 0.43-0.55 (±0.02-0.05) for the 4^4 block (32 active links);
  - 1.7-2.2 (±0.2) for the 5^4 block (216 active links);
  - 6.1-7.4 (±0.5) for the 6^4 block (768 active links).
  Most of it is pseudofermion noise: 95-100% at 4^4 and 5^4, 84-100% at 6^4.
- For a rung step Δc = 0.1 (c = 1 → 0.9) with τ = 1 updates, Var W_Schur/Var W_gauge and the
  Gaussian swap estimate (gauge only → gauge plus Schur; gauge only is 0.51-0.62 everywhere) are:
  - 4^4: ratio 0.59(10)-0.63(13), swap estimate 0.41-0.48;
  - 5^4: ratio 2.0(6)-4.4(8), swap estimate 0.24-0.27;
  - 6^4: ratio 8.6(1.7)-14(3), swap estimate 0.05-0.07.
- Shorter updates (τ = 0.5, 2 Omelyan steps) lower the noise only while the links have not moved
  far. At 4^4, Var W_Schur is 0.25-0.35 (ratio 0.33(5)-0.50(11)). At 6^4 it grows from 2.3 to 6.1
  between n_step 2 and 8.
- Option 1 of the plan (Schur term once in the work) is viable at margin 2 only with the 4^4 block.
  That block's margin-2 core holds 32 of the 104 links whose plaquettes depend on c (the 8 defect
  links among them); the 5^4 core holds 68 and the 6^4 core all 104. At margin 2 a block large
  enough to move every c-dependent link makes the option-1 work too noisy (at 16^4 a larger
  margin fixes this, below).
- Option 2 (Schur accept/reject after every update, φ frozen) costs one full solve per update.
  The acceptance of a block update is:
  - 4^4: 0.69-0.75 (τ = 1), 0.79-0.84 (τ = 0.5);
  - 5^4: 0.51-0.53 (τ = 1);
  - 6^4: 0.27-0.37 (τ = 1), 0.47-0.52 (τ = 0.5).
  It is the cheapest exact option for 5^4 and 6^4.
- Option 3 (Schur force in the block HMC) has no Schur noise and no extra rejection, at about
  16 full-lattice solves per update.
- 16^4: 16 chains, 301 trajectories from tiled 8^4 configurations. The tiling is forgotten and the
  plaquette is stationary after trajectory 150; topology moves but is not measured as a history.
  The Schur noise was measured at trajectory 175.
- The noise belongs to the block, not to the lattice: at margin 2 the 4^4 block gives Var W_Schur
  0.44-0.45 on 16^4 and the 6^4 block 4.4-5.8, as on 8^4 (0.43-0.52 and 6.1-7.4).
- The margin is the knob. Keeping the same active links and moving the boundary of Λ one site
  further away divides Var W_Schur by 6-13 per layer. For the 768-link core that holds all 104
  c-dependent links (16^4): 4.4-5.8 at margin 2 (6^4 block), 0.41-0.74 at margin 3 (8^4 block),
  0.056-0.114 at margin 4 (10^4 block). For the 32-link core: 0.43-0.52 at margin 2 (4^4 block),
  0.034-0.069 at margin 3 (6^4 block), on 8^4 and 16^4 alike.
- Viable at 16^4: option 1 with the 10^4 block at margin 4 (Λ = 15 % of the lattice, all 104
  c-dependent links active). Its Schur part costs little: swap estimate 0.49-0.62 with the
  Schur term against 0.50-0.65 without, option-2 acceptance 0.90-0.92 per update. Cost per protocol
  and noise field: one D_Λ, one D_rest and one full solve, about 0.08 s on an A100 at 16^4. The
  8^4 block at margin 3 is the cheaper second choice (swap estimate 0.35-0.51, option 2 0.72-0.83).
  On 8^4 lattices such blocks do not fit: a block that moves all c-dependent links at margin 3
  would be the whole lattice.
- Several noise fields per gauge field: their mean weight is unbiased, so it is a valid weight for
  reweighting, Jarzynski and NE-MCMC/SNF importance weights. It is not exact inside a Metropolis
  swap; there only one frozen field is. Measured Var W^(m) falls about as 1/m at small noise and
  more slowly at large noise. Exact ways to use more solves (n-th roots of det R, Hasenbusch in κ)
  are described below and not implemented. A larger margin is the better knob.

Measured on 2026-12-05 and 2026-12-06 on A100s (Leonardo, debug QOS): 8^4 in jobs 66368513, 66373403
and 66373849; the 16^4 ensemble in job 66380032 (continued in 66382916); 16^4 and the 8^4 checks in
jobs 66382023 and 66382916.

**Decomposition** (`DefectBlockDecomposition`).
- Λ is a periodic box of extents b (any b_μ ≤ extent, not the whole lattice) with corner
  `origin`. `defect_block_origin` centres it on the endpoints of the defect links. On 8^4 with
  L_d = 2 at t = 0, x = 0 the corners are (6,7,7,7) for b = 4 and 5 (the extra site goes to the
  upper side) and (5,6,6,6) for b = 6.
- The class is a `ddhmc.BlockDecomposition` with black = Λ and white = the rest, so `DDOperators`,
  `SchurTwoFlavour`, `FastSchurTwoFlavour` and the fast and fused block terms run on it unchanged.
- P = exterior boundary: the sites of the rest next to Λ, the support of φ_R.
  R = P(1 − D_rest^{-1} D_∂S D_Λ^{-1} D_∂)P (§5c), with dimension |P| · 12: 6144 (b = 4), 12000
  (b = 5) and 20736 (b = 6).
- Link distance: the hops needed to leave Λ from the nearer endpoint (1 on the interior boundary,
  0 outside, as `pf_noise.block_link_distance`). Active links have distance ≥ margin (default 2).
  An active link never touches the interior boundary, so D_rest, D_∂ and D_∂S never change in a
  block-only update. b = 4 has 32 active links, b = 5 has 216 and b = 6 has 768.
- `restricted_dirac` / `restricted_log_det` give the dense D_S on any site set S, in even-odd form
  (dimension 1536 for 4^4, 3744 for 5^4, 7776 for 6^4; 0.021, 0.059 and 0.30 s per configuration
  on an A100) or not.
  `dense_schur_complement` gives the dense R (tests).
- `FrozenSchurEstimator`: φ = R(U_0)η is drawn once and held fixed, and
  W_Schur(U) = |R(U)^{-1}φ|² − η†η, which costs one full solve.
- Convention: the plan writes φ = R†η together with φ†(RR†)^{-1}φ. That pair gives η†η at U_0 only
  for a normal R. The code uses φ = Rη (as `SchurTwoFlavour`).

**Tests** (`test_fermions_defect_block`, 13 tests, 60 s, job 66380032; `test_fermions_orex_schur`,
7 tests, 6 s, job 66382023; `test_fermions_tile_start`, 5 tests, 5 s, job 66381787; all green on
debug nodes, `test_fermions_main_hmc` and `test_fermions_main_hmc_start` too, job 66380032):
- geometry against explicit coordinates and a breadth-first distance;
- the factorisation and its phase, and R and R^{-1} of the solver path against the dense
  complement (relative 1e-9);
- the quadratic form W = η†(A†A − 1)η with A = R_1^{-1}R_0, for both the reference and the fast
  Schur term;
- E e^{−W} = 1/det(A†A) = (det-ratio of D)/(det-ratio of D_Λ), and a Monte Carlo average over 4000
  η, with mean, E W = Σ(a−1) and Var W = Σ(a−1)² within errors;
- the block-only update leaves inactive links bitwise unchanged;
- an end-to-end run of the script on a 2D toy ensemble, and one with `--block-pf lambda --precision
  mixed --dense-max-dim 1 --chunk 1`; the merge of chunked passes; the noise-vector scan against
  direct numpy;
- the Λ-only block term against the full block term: φ zero on the rest and equal to the full φ on
  Λ, the same action and ΔS, the same forces on the active links, no more CG iterations; the fused
  loop kernel too;
- `test_fermions_tile_start`: tiled links bitwise, the plaquette density and the cooled charge (16
  times the source's) of a tiled field, the translation correlation 1 at the tile period, the
  Polyakov loop of a tiled field against the explicit square of the source's, selection by charge,
  provenance and refusals; `main_hmc.py` from a tiled 2D start (links bitwise), stopped by
  `--max-minutes` after one trajectory and resumed to the end.

**Measurement.**
- Ensemble: the 16 chains of the 8^4 fused-kernel validation run at trajectory 500 (β = 5.6,
  κ = 0.153, periodic, P = 0.56636; `ferm_runs/dd3/.../start_sources`). Each chain enters with 4
  copies translated by (0,0,0,0), (0,0,4,4), (0,4,0,4) and (0,4,4,0), so 64 gauge fields, each with
  K = 8 noise fields η.
- Protocol: c goes from 1 to c_end in n_step equal steps. The gauge work S_g(c_{n+1}) − S_g(c_n) is
  taken at fixed links. At each interior point there is one block-only HMC update: DDHMC without
  translation, τ = 1, 3 Omelyan steps, 4 gauge substeps, the block pseudofermion on D_Λ ⊕ D_rest
  plus the gauge action at c, moving active links only. Its target on the active links is
  e^{−S_g^c}|det D_Λ|², the intermediate distribution of option 1. The HMC acceptance is 0.98-1.00
  (4^4), 0.96-0.98 (5^4) and 0.86-0.95 (6^4). Job 66373849 also ran τ = 0.5 (2 Omelyan steps).
- Errors: bootstrap over the 16 chains, with the copies of a chain resampled together. These are
  independent chains, not a time series, so there is no autocorrelation and no Gamma analysis.
- Floor check: S_Schur(U_0) − η†η is below 3.2e-8 for an action of size ≈ 6144 / 20736.
- How to run: `sbatch --chdir=$PWD -J ferm-<tag>-schur job/debug_tests_fermions.sh none -- bash
  job/debug_orex_schur_fermions.sh [driver args] [--next driver args ...]`. Outputs go to
  `output/orex_schur/<job id>[/run<i>]` (results.json, raw_b<b>_n<n_step>.npz, log.txt). On the
  16^4 ensemble: `CONFIG=<16^4 run>/hmc/checkpoint` and `--copies 1 --block-pf lambda --precision
  mixed --chunk 4 --dense-max-dim 8000` (the 16^4 rows below); `OUT` and `MAX_MINUTES` set the
  output directory and the time per run when one job runs the script more than once.

| b, c_end, τ | n_step | Var W_Schur [noise part] | Var W_gauge | ratio | opt. 2, first update | swap est. gauge / total |
|---|---|---|---|---|---|---|
| 4, 0.9, 1 | 2 | 0.517(32) [0.513] | 0.883(120) | 0.59(10) | 0.714(14) | 0.51 / 0.41 |
| 4, 0.9, 1 | 4 | 0.439(28) [0.440] | 0.746(140) | 0.59(14) | 0.737(14) | 0.54 / 0.46 |
| 4, 0.9, 1 | 8 | 0.433(23) [0.428] | 0.691(120) | 0.63(13) | 0.746(14) | 0.56 / 0.48 |
| 5, 0.9, 1 | 2 | 1.71(15) [1.67] | 0.865(203) | 2.0(6) | 0.533(13) | 0.51 / 0.27 |
| 5, 0.9, 1 | 4 | 2.24(13) [2.20] | 0.507(85) | 4.4(8) | 0.511(23) | 0.62 / 0.25 |
| 5, 0.9, 1 | 8 | 2.19(20) [2.08] | 0.594(96) | 3.7(8) | 0.513(17) | 0.59 / 0.24 |
| 6, 0.9, 1 | 2 | 6.13(46) [5.15] | 0.713(120) | 8.6(1.7) | 0.373(42) | 0.55 / 0.069 |
| 6, 0.9, 1 | 4 | 6.62(51) [6.01] | 0.604(120) | 11.0(2.2) | 0.296(35) | 0.58 / 0.057 |
| 6, 0.9, 1 | 8 | 7.39(50) [7.38] | 0.519(91) | 14.3(2.8) | 0.266(16) | 0.61 / 0.048 |
| 4, 0.9, 0.5 | 2 | 0.249(13) [0.236] | 0.764(114) | 0.33(5) | 0.794(11) | 0.54 / 0.50 |
| 4, 0.9, 0.5 | 4 | 0.309(26) [0.303] | 0.788(145) | 0.39(7) | 0.826(9) | 0.53 / 0.47 |
| 4, 0.9, 0.5 | 8 | 0.349(22) [0.345] | 0.692(114) | 0.50(11) | 0.840(10) | 0.56 / 0.48 |
| 6, 0.9, 0.5 | 2 | 2.31(19) [2.18] | 0.678(118) | 3.4(9) | 0.519(18) | 0.56 / 0.24 |
| 6, 0.9, 0.5 | 4 | 4.06(26) [3.77] | 0.530(144) | 7.7(2.4) | 0.472(21) | 0.61 / 0.14 |
| 6, 0.9, 0.5 | 8 | 6.07(44) [5.90] | 0.373(61) | 16.3(3.0) | 0.477(26) | 0.67 / 0.074 |
| 4, 0.5, 1 | 2 | 0.547(33) [0.540] | 18.1(2.5) | 0.030(5) | 0.685(13) | 0.003 / 0.003 |
| 4, 0.5, 1 | 4 | 0.457(26) [0.444] | 15.0(2.5) | 0.030(6) | 0.726(14) | 0.006 / 0.007 |
| 4, 0.5, 1 | 8 | 0.442(30) [0.436] | 13.6(2.4) | 0.032(7) | 0.742(15) | 0.009 / 0.010 |
| 4, 0.5, 1 | 16 | 0.528(49) [0.508] | 11.8(3.1) | 0.045(16) | 0.721(18) | 0.015 / 0.017 |
| 6, 0.5, 1 | 2 | 6.14(47) [5.25] | 17.7(3.1) | 0.35(6) | 0.360(41) | 0.003 / 0.002 |
| 6, 0.5, 1 | 4 | 6.70(50) [6.09] | 16.1(3.2) | 0.42(8) | 0.293(30) | 0.005 / 0.001 |
| 6, 0.5, 1 | 8 | 7.42(45) [7.46] | 10.1(1.8) | 0.74(15) | 0.286(20) | 0.025 / 0.004 |
| 6, 0.5, 1 | 16 | 7.10(49) [6.42] | 5.83(85) | 1.22(25) | 0.313(31) | 0.088 / 0.011 |

τ = 1 means 3 Omelyan steps and τ = 0.5 means 2. Each row is 16 chains × 4 copies × 8 η; the
errors are bootstrap errors over chains. Jobs: τ = 1 rows at c_end = 0.9 for b = 4 and 6 come
from 66373403; b = 5 and τ = 0.5 from 66373849; c_end = 0.5 from 66368513 (n_step ≤ 4 at 6^4,
all n_step at 4^4) and 66373403 (6^4, n_step 8 and 16).

The swap estimate is erfc(√V/2), for two partners whose works are Gaussian with variance V
each (gauge work only, then gauge plus Schur). It is a guide, not a measured acceptance.
The c = 1 → 0.5 rows are a single large jump, used only to check that Var W_Schur does not
follow Δc. The first-update acceptance of option 2 is exact, because the update starts from
the equilibrium U_0. Averaged over all updates of the always-accepted option-1 path (an
approximation after the first) it is 0.77-0.80 (4^4), 0.65-0.69 (5^4) and 0.52-0.64 (6^4) at
τ = 1.

Other observations:
- The change of log det(D_Λ†D_Λ) after the protocol (the exact block factor, which cancels from
  the option-1 work) has variance 0.08-0.17 (4^4), 0.8-1.0 (5^4) and 2.0-7.0 (6^4). The Schur
  noise is larger than this block-determinant change.
- Var W_gauge falls with n_step in both blocks. The 6^4 block, which moves all 104 c-dependent
  links, gains more: at c_end = 0.5 its Var W_gauge goes from 17.7 (n_step 2) to 5.8 (n_step 16),
  against 18.1 to 11.8 for the 4^4 block.
- The pure-gauge protocol box of half size 0 (`utils.Defect.protocol_patch_mask(0)`, 512 links)
  holds 68 of the 104 c-dependent links. This is noted, not investigated.

**Cost in solves.** "Global" means a solve on the whole lattice (even-odd CGNE, about 155-170
iterations at κ = 0.153 and tolerance 1e-10; R η also needs one D_rest solve, of the same size).
- Option 1: no global solve per protocol step. Per protocol and replica: one refresh (one D_Λ and
  one D_rest solve) and one full solve at the end.
- Option 2: one full solve per update (S at the current state is cached), plus the refresh once
  per protocol.
- Option 3: two full solves per force evaluation (x = D^{-1}D_∂φ and ζ = γ5 D^{-1} γ5 χ), i.e. 14
  for 3 Omelyan steps, plus one for the Metropolis step, plus the refresh: about 16 per update.
- In this measurement the block HMC solves D_Λ ⊕ D_rest as one operator: 8 solves per update,
  137 (4^4) and 87 (6^4) CG iterations each. The D_rest part is wasted work, because D_rest is
  constant. A production kernel needs D_Λ only (plan step 3: exact block determinant). Block
  updates on Λ only exist since (`block_lattice.py`, §5j "Block updates on a sub-lattice").
- Times on one A100 with the fused hop kernel (`KERNEL=cuda`). With the torch operator (job
  66368513) the Schur solves are 13× and the updates 4-5× slower.
  - one Schur solve for 512 (gauge, noise) pairs: 1.4 s;
  - one block-only update of 64 gauge fields: 3.0-3.5 s at τ = 1, 2.1-2.5 s at τ = 0.5;
  - one dense even-odd log det of the 6^4 block: 0.30 s.

**16^4 ensemble** (`main/tile_start_fermions.py`, `main_hmc.py --max-minutes`,
`job/debug_thermalise16_fermions.sh`; job 66380032, continued in job 66382916).
- Start. The 32 configurations of the two 8^4 runs of §5b at trajectory 1900 (β 5.6, κ 0.153,
  `ferm_runs/plaq_e/output/plaquette_8x8_fermions/fast/{a,b}`). 24 of them have cooled charge 0
  (60 Wilson cooling sweeps, rounded). The first 16 of those, each tiled 2^4, are the 16 chains.
  The start has the plaquette of its sources, 0.56481. Its cooled charges are 16 Q_8: all within
  ±0.2 of 0 except one at −2.5. Only Q_8 = 0 sources were taken, because Q_8 = ±1 would start at
  ±16.
- Why a tiled field is a valid start. Every plaquette of it is a plaquette of the source. The
  fermion boundary phase is not in the links: the operator multiplies a copy of the t = 0 time
  links by the sign when it gathers them (`fermion_boundary_links` in
  `HalfLatticeWilson._gather_links`, also under the fused kernels). Checkpoints hold bare links,
  so the 16^4 lattice gets its own antiperiodic boundary. The tiled field is still not an
  equilibrium field of 16^4: it is exactly periodic, its charge is 16 Q_8, and its fermion weight
  is that of a special point. The run has to remove all of this.
- Run. τ = 1, 10 Omelyan steps, 4 gauge substeps, on the fastest validated path (`--fast --kernel
  cuda --md-kernels all --force-guess zero --force-tol 1e-7 --precision mixed`, action solves at
  1e-10). It takes 8.3 s per trajectory for the 16 chains on one A100 (22 solves of 151 CG
  iterations). It ran 301 trajectories in two jobs: 175, then 126 more after `--resume`. Over all
  301 × 16 (Gamma method): acceptance 0.790(6), ⟨e^{−ΔH}⟩ 1.006(9), rms ΔH 0.57.
- Tiling forgotten. The translation correlation of the plaquette field at distance 8 (`inspect`)
  is 1 at the start, 0.002 after 175 trajectories and 0.0005 after 301 (single entries within
  ±0.018; noise level V^{−1/2} = 0.004). The Polyakov loop |P| (mean over chains and directions)
  went from 0.019 at the start to 0.004-0.005. The sources' own loops are 0.012-0.015 (length 8),
  so the start was not an ordered small-box field.
- Plaquette. It drifted, then settled. Window means over the 16 chains (error from the chain
  spread):

  | trajectories | 25-74 | 75-124 | 125-174 | 150-224 | 225-300 |
  |---|---|---|---|---|---|
  | plaquette | 0.56558(12) | 0.56530(9) | 0.56491(8) | 0.56493(8) | 0.56502(7) |

  The drift between 25-74 and 125-174 is −6.7(1.4)e-4 (paired over chains). Over trajectories
  150-300 the per-chain slope is +0.8(1.1)e-4 per 100 trajectories, consistent with no drift.
  Gamma method after a cut of 150 (151 trajectories × 16 chains): P = 0.564978(32),
  τ_int = 3.5(7). With a cut of 175 (126 trajectories) it is 0.565001(31), τ_int 2.9(6). Earlier
  cuts include the drift (cut 0: 0.565178(65), τ_int 17(4)). The 8^4 ensemble at the same couplings
  and on the same path gives 0.566059(62) (§5b), so the 16^4 plaquette lies 1.1e-3 lower.
- Current reference: **P = 0.564898(37)**, trajectories 150-503. The 16 chains were continued
  from trajectory 301 for 202 trajectories (job 66489415); the continuation alone gives
  0.564838(47), 2.0σ below the window 150-300. The value 0.564978(32) above is superseded, and
  the gaps measured against it were closed as a fluctuation (§5j, "Full ladder from c = 0 to 1",
  the items on the c = 1 plaquette).
- Topology. The cooled charges are spread and still moving. After 175 trajectories they run from
  −4.7 to +8.2 (rms 3.3); after 301, from −5.6 to +3.9 (rms 2.9, mean +0.6). Every chain's charge
  changed between the two snapshots. There is no charge history, so the equilibration of Q is not
  established.
- How thermalised. The tiling and the start's charges are forgotten, and the plaquette has been
  stationary for the last 150 of 301 trajectories. Topology moves, but its distribution is not
  measured. Use the configurations after trajectory 150. The Schur measurement below used the
  configurations at trajectory 175 (P = 0.56486), at the end of the drift. They are kept in
  `hmc_traj175/` next to the run.
- Outputs (read only for others): `ferm_runs/orex16_e/output/thermalise16/66380032/`, with `start/`
  (the tiled checkpoint), `hmc/` (the run: checkpoint at trajectory 301, observables.csv,
  run_meta.json), `hmc_traj175/` (the measured configurations), `inspect_*.json` (sources, start,
  trajectories 175 and 301) and `analysis.json`. To continue it: `OUT=<that directory> MODE=resume`
  as the command of `job/debug_tests_fermions.sh`.

**16^4 measurement** (job 66382023 for b = 4, 6, 8; job 66382916 for b = 10; the first attempt,
job 66381787, ran out of GPU memory, see `--chunk` below).
- Ensemble: the 16 chains above at trajectory 175 (P = 0.56486, `hmc_traj175/`), one copy each,
  K = 8 noise fields: 128 (gauge field, η) pairs per row. Errors: bootstrap over the 16 chains.
  The protocol is the 8^4
  one (c = 1 → 0.9, τ = 1, 3 Omelyan steps, 4 gauge substeps, CG tolerance 1e-10, L_d = 2 at t = 0,
  x = 0), with `--block-pf lambda --precision mixed --chunk 4 --dense-max-dim 8000` (options below;
  the dense determinant of the 8^4 and 10^4 blocks is skipped).
- Blocks: corners (14,15,15,15) for b = 4, (13,14,14,14) for b = 6, (12,13,13,13) for b = 8 and
  (11,12,12,12) for b = 10. The active core depends on b − 2·margin only. So the 6^4 block at
  margin 3 has the 2^4 core (32 links) of the 4^4 block at margin 2, and the 8^4 block at margin 3
  and the 10^4 block at margin 4 have the 4^4 core (768 links, all 104 c-dependent links) of the
  6^4 block at margin 2. The links that move are the same; only the boundary of Λ is further away.
- Checks: no inactive link moved; the floor S_Schur(U_0) − η†η is at most 1.3e-8 (b = 4), 4.2e-8
  (b = 6), 1.1e-7 (b = 8, R of dimension 49152) and 1.9e-7 (b = 10, dimension 96000); block HMC
  acceptance 0.98-1.00 with 32 active links and 0.81-0.98 with 768.

| b, margin (active links) | n_step | Var W_Schur [noise part] | Var W_gauge | ratio | opt. 2, first update / mean | swap est. gauge / total |
|---|---|---|---|---|---|---|
| 4, 2 (32) | 2 | 0.449(54) [0.409] | 1.18(35) | 0.38(19) | 0.712(32) / 0.712 | 0.44 / 0.38 |
| 4, 2 (32) | 4 | 0.437(49) [0.443] | 1.03(35) | 0.43(27) | 0.714(30) / 0.780 | 0.47 / 0.40 |
| 4, 2 (32) | 8 | 0.445(52) [0.445] | 0.75(26) | 0.60(36) | 0.709(26) / 0.795 | 0.54 / 0.44 |
| 6, 3 (32) | 2 | 0.0687(87) [0.0682] | 0.95(27) | 0.073(34) | 0.894(14) / 0.894 | 0.49 / 0.49 |
| 6, 3 (32) | 4 | 0.0435(54) [0.0413] | 0.86(30) | 0.051(40) | 0.897(8) / 0.916 | 0.51 / 0.51 |
| 6, 3 (32) | 8 | 0.0338(45) [0.0305] | 0.80(24) | 0.043(20) | 0.901(13) / 0.926 | 0.53 / 0.55 |
| 6, 2 (768) | 2 | 4.36(37) [3.42] | 1.03(26) | 4.2(1.7) | 0.441(76) / 0.441 | 0.47 / 0.097 |
| 6, 2 (768) | 4 | 5.77(73) [5.38] | 0.61(20) | 9.4(5.8) | 0.386(67) / 0.572 | 0.58 / 0.068 |
| 6, 2 (768) | 8 | 5.82(58) [5.32] | 0.49(29) | ≈ 12 (error larger) | 0.463(73) / 0.636 | 0.62 / 0.073 |
| 8, 3 (768) | 2 | 0.408(56) [0.363] | 1.57(53) | 0.26(18) | 0.753(34) / 0.753 | 0.38 / 0.35 |
| 8, 3 (768) | 4 | 0.548(82) [0.547] | 0.66(18) | 0.83(76) | 0.718(19) / 0.799 | 0.57 / 0.45 |
| 8, 3 (768) | 8 | 0.735(120) [0.723] | 0.184(64) | 4.0(2.3) | 0.812(25) / 0.826 | 0.76 / 0.51 |
| 10, 4 (768) | 2 | 0.0559(74) [0.0546] | 0.91(25) | 0.062(27) | 0.907(11) / 0.907 | 0.50 / 0.49 |
| 10, 4 (768) | 4 | 0.093(15) [0.097] | 0.70(24) | 0.13(8) | 0.909(12) / 0.908 | 0.56 / 0.54 |
| 10, 4 (768) | 8 | 0.114(16) [0.117] | 0.41(15) | 0.28(19) | 0.898(12) / 0.917 | 0.65 / 0.62 |

Each row is 16 chains × 8 η. The 6^4 rows at margins 2 and 3 used the same random streams. As at
8^4, the mean option-2 acceptance is taken along the always-accepted option-1 path, an
approximation after the first update.

What 16^4 shows:
- The noise belongs to the block, not to the lattice. At margin 2 the 4^4 block gives 0.44-0.45 on
  16^4 against 0.43-0.52 on 8^4, and the 6^4 block 4.4-5.8 against 6.1-7.4. A block that is a small
  part of the lattice is not noisier than one that is most of it.
- The margin is the knob. With the same links moving, each added layer between them and the
  boundary of Λ divides Var W_Schur by 6-13. The 768-link core goes from 4.4-5.8 (margin 2) to
  0.41-0.74 (margin 3) and 0.056-0.114 (margin 4); the first-update option-2 acceptance goes from
  0.39-0.46 to 0.72-0.81 and 0.90-0.91. The 32-link core goes from 0.44 to 0.034-0.069. On 8^4
  the same holds (job 66382916, 16 chains × 4 copies × 8 η): the 6^4 block at margin 3 gives
  0.0627(33), 0.0561(37) and 0.0615(39) at n_step 2, 4 and 8, against 0.43-0.52 for the 4^4 block
  at margin 2, with option-2 acceptance 0.89-0.91.
- With every c-dependent link active, Var W_gauge falls fast with n_step at τ = 1 (8^4 block at
  margin 3: 1.57 → 0.18 from 2 to 8 steps; 10^4 at margin 4: 0.91 → 0.41), because every link the
  coupling acts on relaxes.
- Var W_Schur at margin 3 with 32 active links falls with n_step on 16^4 (0.069 → 0.034, 3.5σ by
  the bootstrap) but not on 8^4 (0.056-0.063). Not understood.

**Which option is viable at 16^4.**
- Option 1 (Schur term once in the work) with the 10^4 block at margin 4. Λ is 15 % of the lattice,
  the 768 active links hold all 104 c-dependent links, and the Schur term barely changes the
  Gaussian swap estimate: 0.49-0.62 with it, 0.50-0.65 without. Cost per protocol and noise field:
  one refresh (one D_Λ and one D_rest solve) and one full solve at the end. On one A100 at 16^4
  (mixed precision) that is 6.1 s for the refresh and 4.4 s per full solve for 128 pairs (about
  200 CG iterations), i.e. 0.08 s per noise field. The block solves need 113 CG iterations (37, 64,
  92 for b = 4, 6, 8). The block updates of this measurement take 11.5 s for 16 gauge fields
  because they still apply the full-lattice operator; a production kernel on Λ would not (built
  since: §5j "Block updates on a sub-lattice").
- Option 2 (Schur accept/reject after every update) with the same block: acceptance 0.90-0.92 per
  update, one full solve per update and noise field (34 ms per field at 16^4).
- The 8^4 block at margin 3 is the cheaper second choice (block solves 92 iterations): swap
  estimate 0.35-0.51 against 0.38-0.76 without the Schur term, option 2 0.72-0.83.
- The 6^4 block at margin 2 is not viable at 16^4 either (swap estimate 0.07-0.10, option 2
  0.39-0.46).
- The 6^4 block at margin 3 is the low-noise choice when only the 32 links next to the defect need
  to move (Var W_Schur 0.03-0.07, option 2 about 0.90).

**Several noise fields per gauge field (K).**
- Which estimator. With K frozen fields η_k (φ_k = R(U_0)η_k), every e^{−W_k} is an unbiased
  estimate of |det R(U)|²/|det R(U_0)|². So is their mean, e^{−W^(K)} with
  W^(K) = −log((1/K) Σ_k e^{−W_k}) (`noise_vector_scan`: disjoint groups of m = 1, 2, 4, 8, 16 of
  the K fields of a gauge field). The sum Σ_k W_k is not an estimate of it: it is the work of K
  pseudofermion flavours, |det R|^{2K}.
- What is exact. The mean is a valid random weight: reweighting, Jarzynski estimates, the
  importance weights of NE-MCMC and SNF. It is not a valid Metropolis ratio. One frozen field is
  exact in a swap because φ is part of the state and the reverse move reuses it. The mean of m fresh
  estimates has no such reverse move, so min(1, ·) of it breaks detailed balance (Monte Carlo
  within Metropolis; doc/pseudofermion_flow.md §1.4(ii)). A numpy toy shows the size of the
  error. It takes one eigenvalue a = 2 of A†A and a gauge factor g, and compares the forward
  acceptance with the reverse one times the target ratio. m = 1 agrees (0.6668 against 0.6667 at
  g = 1.5). m = 2, 4 and 16 are off by +2.4 %, +2.3 % and +0.5 % at g = 1.5, and by +5.0 %, +5.7 %
  and +2.9 % at g = 3. So the exact option 1 is the m = 1 column below; the other columns say
  what more fields could buy, which bounds what the exact constructions further down can gain.
- Measured at n_step 8 (Var W^(m); m = 1 is Var W_Schur; on 8^4, 16 chains × 4 copies, job
  66382916, K = 16 at margin 2 and K = 8 at margin 3; on 16^4, 16 chains, K = 8, jobs 66382023 and
  66382916):

| lattice, b, margin | m = 1 | m = 2 | m = 4 | m = 8 | m = 16 | swap est., m = 1 → largest m |
|---|---|---|---|---|---|---|
| 8^4, 4, 2 | 0.444(20) | 0.219(14) | 0.120(12) | 0.066(10) | 0.036(8) | 0.47 → 0.56 |
| 8^4, 6, 2 | 7.72(37) | 4.40(26) | 3.07(20) | 2.13(26) | 1.62(22) | 0.040 → 0.27 |
| 8^4, 6, 3 | 0.0615(39) | 0.0335(29) | 0.0159(19) | 0.0080(13) | – | 0.58 → 0.60 |
| 16^4, 4, 2 | 0.445(52) | 0.207(31) | 0.094(17) | 0.069(15) | – | 0.44 → 0.50 |
| 16^4, 6, 3 | 0.0338(45) | 0.0187(40) | 0.0088(26) | 0.0073(26) | – | 0.55 → 0.54 |
| 16^4, 6, 2 | 5.82(58) | 4.17(65) | 2.94(47) | 1.95(34) | – | 0.073 → 0.21 |
| 16^4, 8, 3 | 0.735(120) | 0.412(98) | 0.255(74) | 0.178(73) | – | 0.51 → 0.66 |
| 16^4, 10, 4 | 0.114(16) | 0.0487(70) | 0.0239(45) | 0.0117(31) | – | 0.62 → 0.65 |

  At small noise Var W^(m) falls as 1/m, and the swap estimate is then set by the gauge work. At
  large noise (the 6^4 block at margin 2) it falls more slowly (7.7 → 1.6 from m = 1 to 16 on 8^4):
  −log of a mean of exponentials is dominated by the smallest W_k. The same scan on the K = 8
  arrays of job 66373403 (the 8^4 table above) gives 0.433 → 0.075 (4^4) and 7.39 → 2.00 (6^4)
  from m = 1 to 8 at n_step 8.
- Cost per noise field. Option 1: the refresh R(U_0)η (one D_Λ solve, cheap, and one D_rest solve,
  about a full solve) and the final R(U)^{−1}φ (one full solve), so about 2 full solves per field
  and protocol. Option 2 adds one full solve per field and update. At 16^4 on one A100 (mixed
  precision) this is 0.08 s per field and protocol for option 1 and 34 ms per field and update for
  option 2. On 8^4: 0.9 s per Schur solve of 512 pairs (1.8 ms per field) in mixed precision,
  1.4 s in double.
- Exact ways to spend more solves on the same determinant (none implemented here):
  - Split det R into factors, each with its own frozen field kept in the state. With n-th roots,
    |det R|² = Π_{j=1}^{n} |det R|^{2/n} with actions φ_j†(RR†)^{−1/n}φ_j. For one eigenvalue a
    the work of a factor has variance (a^{1/n} − 1)², so n factors give n(a^{1/n} − 1)² ≈
    (log a)²/n. That is the 1/n of n noise fields, exactly, and also at large noise. It needs a
    rational approximation of (RR†)^{−1/n} (RHMC style), which does not exist for R. A Hasenbusch
    chain in κ, det R(κ) = [det R(κ)/det R(κ′)] · det R(κ′), is the other split.
  - Split the protocol: a new frozen field for each segment of the path is exact, but once Var
    W_Schur is on its plateau (one to three updates) the segment variances add up to more.
  - A larger margin at the same active core needs no new code and, at 16^4, gains a factor 6-13
    per layer (above). Its price is a larger Λ: more D_Λ iterations and a larger R, with the same
    full solves. It is the first knob to turn.

**Options of the measurement** (`measure_orex_schur_fermions.py`; the defaults are unchanged).
- `--block-pf lambda`: the block pseudofermion of the block-only update on Λ only
  (`defect_block.FastLambdaTwoFlavour` and `FusedLambdaTwoFlavour`, through `LambdaOnlyHeatBath`).
  The full block term draws φ = D_bl†η on D_bl = D_Λ ⊕ D_rest. Its D_rest half is constant in a
  block-only update and exerts no force on the active links, but its solves were most of the CG
  work (137 iterations per solve for the 4^4 block on 8^4). With η zero on the rest, φ is zero
  there too, and the D_rest part of every solve has a zero right-hand side. The target on the
  active links is the same; the block solves need 37-38 (4^4), 64-69 (6^4), 92 (8^4) and 113
  (10^4) iterations.
- `--precision mixed`: complex64 inner CG with complex128 residuals in the Schur solves and the
  block HMC, at the same tolerances.
- `--dense-max-dim D`: skip the dense block determinant above even-odd dimension D. For the 8^4
  block (24576) it would need about 10 GB per matrix.
- `--chunk n`: the protocol on n gauge fields at a time, one slice after the other with the same
  generator, the results merged. Every operator of the Schur term holds the links of its batch
  repeated K times, about 4 GB per gauge field at 16^4 with K = 8. Sixteen at once ran out of the
  64 GB of the A100 at the refresh (job 66381787).
- Check on 8^4 (job 66382916: the ensemble and protocol of the 8^4 table, K = 16, 16 chains × 4
  copies, `--block-pf lambda --precision mixed --chunk 32`). The 4^4 block gives Var W_Schur
  0.458(17) at n_step 4 and 0.444(20) at n_step 8, against 0.439(28) and 0.433(23) in the table.
  Its first-update option-2 acceptance is 0.732(9) and 0.746(13), against 0.737(14) and 0.746(14).
  The 6^4 block gives 6.68(35) and 7.72(37), against 6.62(51) and 7.39(50), with first-update
  acceptance 0.267(20) and 0.336(26) against 0.296(35) and 0.266(16) (the last pair 2.3σ apart).
  The block update takes 2.7 s for 64 gauge fields at τ = 1, against 3.0-3.5 s with the full block
  term.

**Not done.** (Done since: the NEO-REX driver, `main_orex_fermions.py --flow`, §5j "NEO-REX with
fermions"; block updates that apply the operator on Λ only, §5j "Block updates on a sub-lattice";
margin 5 at L_d = 2, §5j "Block-HMC tuning and K scan (16^4, L_d = 2)".)
- The exact-block-determinant kernel (plan step 3).
- The 8^4 check of the estimator against the dense det D ratio (plan §3).
- An exact split of det R (n-th roots or Hasenbusch in κ) to use more noise fields in a swap.
- The topological charge of the 16^4 chains as a history, to show that its distribution has
  equilibrated. Continue the chains with `MODE=resume`, and measure Q on saved checkpoints.
- More than 16 chains at 16^4: the 16^4 errors are 10-20 %.

## 5i. Pion correlators and the PCAC quark mass (`mesons.py`, `main/measure_mesons_fermions.py`)

Why: the runs at β = 5.6, κ = 0.153 took the point from arXiv:2401.10874 (model C) with no
measurement of where the quark mass is. This section gives the basic N_f = 2 Wilson observables on
the kept ensembles. Everything is new and opt-in (a module, a script, a job, a test file); nothing
existing changes.

**Definitions and conventions** (module doc of `mesons.py`).
- Propagator. S(x; y) = D^{−1}(x, y) with D = 1 − κH of §2, an (S N) × (S N) matrix per pair of
  sites. A point source y costs S N = 12 solves (one per source spin and colour), each batched over
  the gauge fields. In the standard normalisation (D_std = D/(2κ)) the propagator is 2κ S and every
  correlator carries (2κ)²; it cancels in the masses.
- Orientation. The code's x + μ is array index n − 1 (§2), so the physical coordinate of array index
  n is x = −n (the plane waves e^{−ip·n} of §2 are e^{ip·x}). Correlators are functions of the
  physical separation τ = x_0 − y_0 = (t_y − t) mod T, with t and t_y the array times of sink and
  source. C_PP is even under τ → T − τ and C_AP is odd, so reading the time in array order leaves
  C_PP alone and flips the sign of C_AP and of the PCAC mass. The free-field test pins this.
- Correlators. Two degenerate flavours 1 ≠ 2, bilinears P = ψ̄_1 γ5 ψ_2 and A_0 = ψ̄_1 γ_0γ5 ψ_2
  (chiral basis of §2), and C_XY(τ) = −Σ_x⃗ ⟨X_12(x) Y_21(y)⟩. Wick's theorem (one closed quark
  loop, a factor −1) and γ5-hermiticity, S(y; x) = γ5 S(x; y)† γ5, give on every gauge field

      C_XY(τ) = Σ_x⃗ tr[Γ_X S(x; y) Γ_Y γ5 S(x; y)† γ5] = Σ_x⃗ tr[(γ5Γ_X) S (Γ_Yγ5) S†],

  so C_PP = Σ_x⃗ tr[S S†] > 0 on every configuration and C_AP = −Σ_x⃗ tr[γ_0 S S†], real because
  S S† is hermitian. The overall sign is a convention and cancels in both masses.
- Periodicity. S is antiperiodic in each time argument, S(x + T0̂; y) = −S(x; y). A meson
  correlator holds one S(x; y) and one S(y; x), so the two signs cancel and C(τ + T) = C(τ): the
  meson correlator is periodic. In the transfer-matrix picture, antiperiodic fermions give the
  plain trace Z = Tr e^{−TH}, and for T large against the inverse gap

      C_PP(τ) = Σ_n |⟨0|P|n⟩|² / (2E_n) · [e^{−E_n τ} + e^{−E_n (T−τ)}]

  up to terms of order e^{−E T}. The ground state gives A cosh(m (τ − T/2)) and C_AP the matching
  sinh.
- Effective mass. m_eff(τ), τ = 0 … T/2 − 1, solves
  C_PP(τ)/C_PP(τ+1) = cosh(m (τ − T/2)) / cosh(m (τ + 1 − T/2)) on the symmetrised C_PP (bisection
  in a bracket of width log 2, to rounding).
- PCAC mass. From ∂_μ A_μ = 2m P summed over a time slice,
  m_PCAC(τ) = ∂̃_0 C_AP(τ) / (2 C_PP(τ)) with the symmetric derivative
  ∂̃_0 f(τ) = [f(τ+1) − f(τ−1)]/2 in the physical time, τ = 1 … T/2, on the antisymmetrised C_AP
  and the symmetrised C_PP. It is bare, unimproved (local A_0, c_A = 0; c_sw = 0 anyway) and
  unrenormalised (Z_A = Z_P = 1): m_PCAC = (Z_P/Z_A) m_R + O(a). At tree level it is m0 up to
  O(m0²): 0.1566 for m0 = 1/6 and 0.0318 for m0 = 0.0323 on a free 32 × 4^3 lattice (numpy).
- (Anti)symmetrisation under τ → T − τ is an exact symmetry of the ensemble average, not of one
  configuration, and is applied before both masses.
- tr S(y; y) at the source comes for free. The bare condensate per flavour in the standard
  normalisation is −2κ tr S(y; y), power divergent with Wilson fermions; no subtraction is made.
- Errors. The configurations are single gauge fields of independent chains, so every error is a
  delete-one jackknife over chains, after averaging the sources of each chain. There is no time
  series and no Gamma analysis.

**Solver.** `PointPropagator` solves D x = b through the even-odd system
D̂†D̂ x_e = D̂†(b_e + κH_eo b_o) and x_o = b_o + κH_oe x_e. The default of the script is the fast
path with the fused hop (`--kernel auto`) and mixed precision (complex64 inner CG, complex128
residuals), with `freeze=True`, so each gauge field's propagator does not depend on the others in
the batch. The CG tolerance 1e-10 is on the normal equation. The true residual |b − D x|/|b| is
recomputed after every solve and recorded; above 1e-6 the solve raises. `--method reference` uses
`solver.solve` (cgne on `EvenOddWilsonDirac`), the ground truth of the tests.

**Tests** (`test/test_fermions_mesons.py`, CPU complex128 with fixed seeds, plus a CUDA twin;
15 tests, 20 s on a debug node, job 66389195, all pass).
- Free field (unit links, 8 × 4^3, SU(3), antiperiodic time). An independent numpy evaluation
  writes the momentum-space propagator in physical coordinates (plane waves e^{ip·x}, literal
  gamma matrices) on the same finite lattice and boundary conditions, and sums over p⃗ for the
  zero-momentum correlators. C_PP, C_AP and tr S(y; y) from the solver agree with it to 1e-9
  relative at κ = 0.1 and 0.12, for a source at the origin and one at (3, 1, 2, 1) (odd parity).
  On the Mac the numpy reference itself was checked against a dense position-space inversion in the
  code's array convention, to 2e-15. At κ = 0.12 the PCAC mass at τ = T/2 is 0.1604, within 4 % of
  m0 = 1/6, and positive for τ ≥ 2. This pins the A_0 sign and the time orientation without relying
  on the numpy reference.
- The same comparison rejects wrong contractions (relative deviation ≥ 1): A_0 with the wrong sign
  (γ5γ0), A_0 built with the Dirac-basis γ_0 (= the chiral γ5), and the time read in array order.
- Random Haar fields (4^4, SU(3), two fields, κ = 0.15):
  - γ5-hermiticity: S(y; x) from a second inversion with the source at x equals γ5 S(x; y)† γ5 to
    1e-9;
  - gauge covariance: S^Ω(x; y) = Ω(x) S(x; y) Ω(y)† and the correlators and tr S(y; y) are
    unchanged to 1e-9;
  - translations by (1, 2, 3, 1) and (2, 0, 0, 0) of field and source leave the correlators
    unchanged to 1e-9. The odd time shift moves the source to the other parity and the field
    across the antiperiodic boundary; the boundary only flips the sign of S on some time slices,
    which cancels in a meson correlator;
  - C_PP > 0, the reference solver = the fast one (1e-9), mixed = double precision (1e-7), each
    field's propagator = that of the field solved alone (1e-10), an unconverged solve raises, and
    on CUDA the fused hop in mixed precision = the CPU result (1e-7).
- Analysis: the cosh mass of an exact cosh to 1e-12, the PCAC formula on an exact cosh/sinh pair,
  the jackknife of a mean = the standard error, `symmetrise`, `analyse_correlators` on synthetic
  data.
- Mutation runs (`MODES=mutants` of `job/debug_mesons_fermions.sh`; each mutant in its own copy
  of src/, the test file run on it). All six are killed (job 66390942; the first five also in job
  66389195):

  | mutant of `mesons.py` | killed by |
  |---|---|
  | A_0 sign: γ5γ0 instead of γ0γ5 | free-field comparison (all 4 κ × source subtests), PCAC near m0, wrong-contraction test |
  | A_0 from the Dirac-basis γ_0 (`g0 = g5`) | the same three |
  | γ5 Γ_X written Γ_X γ5 at the sink (flips C_AP) | the same three |
  | γ5 dropped at the source (Γ_Y instead of Γ_Yγ5) | the same three, and C_PP > 0 in the gauge test |
  | time read in array order: sink time (t_y + τ) instead of (t_y − τ) | the same three |
  | time index (τ − t_y) instead of (t_y − τ) (also reflects the source) | the same three, and translation covariance |

**Measurement** (jobs 66389195 and 66390942; `job/debug_mesons_fermions.sh`, one A100, β = 5.6,
κ = 0.153 from the checkpoints, antiperiodic quarks). Point sources at t_k = k T/8, k = 0 … 7,
spatial points from `--source-seed` (the same sites on every configuration), the fast fused path
in mixed precision. Per source a batched solve takes 151 CG iterations (mean) at 8^4 and 192-197 at
16^4, with true residuals ≤ 2.4e-10. One source on 16 configurations takes 0.8 s at 8^4 and 6.3 s at
16^4; the whole measurement of job 66389195 (both lattices, 4 ensembles) took under 3 minutes.

Ensembles (single configurations of independent chains, read only):
- `w8_t1900`: the 32 chains of `ferm_runs/plaq_e/.../fast/{a,b}` at trajectory 1900 (§5b; mean
  plaquette of these 32 configurations 0.56481(52)).
- `w8_t606`: the 32 chains of `.../production/{a,b}` at trajectory ≈ 606 (0.56610(40)). They
  started from the same 32 configurations as `w8_t1900` at trajectory 500 of the earlier runs, with
  other seeds, 600 and 1900 trajectories before these snapshots: independent of `w8_t1900`.
- `w16_t301`: the 16 chains of `ferm_runs/orex16_e/output/thermalise16/66380032/hmc/` at trajectory
  301 (0.564897(150)). **Thermalised in the plaquette only**: tiled from 8^4, the plaquette is
  stationary over the last 150 trajectories, but there is no topological-charge history (§5h).
- `w16_t175`: the same 16 chains at trajectory 175 (`hmc_traj175/`, 0.564858(212)), at the end of
  the plaquette drift.

8^4 (8 sources per configuration; jackknife over chains):

| τ | m_eff `w8_t1900` | m_eff `w8_t606` | m_PCAC `w8_t1900` | m_PCAC `w8_t606` |
|---|---|---|---|---|
| 0 | 2.1867(22) | 2.1847(19) | | |
| 1 | 1.4474(38) | 1.4509(42) | −0.0192(2) | −0.0189(2) |
| 2 | 1.1299(69) | 1.1318(59) | 0.3765(24) | 0.3750(21) |
| 3 | 0.9940(85) | 0.9918(66) | 0.2310(29) | 0.2278(19) |
| 4 | | | 0.1842(29) | 0.1786(20) |

The two sets agree: 1900 − 606 is +0.002(11) in m_eff(3) and +0.0055(35) in m_PCAC(4). All 64
together: m_eff(3) = 0.9929(53) and m_PCAC(4) = 0.1814(18).

Reference cross-check (job 66390942): one source, (0, 6, 5, 4), on all 64 configurations with
`--method reference --precision double` (cgne on `EvenOddWilsonDirac`, 140 CG iterations mean)
against the same source of job 66389195 (fast fused hop, mixed precision): C_PP agrees to 3.5e-9
relative at every τ, C_AP to 5e-8 and tr S(y; y) to 6e-12. All residuals ≤ 2e-10.

16^4 (16 sources per configuration: the 8 of job 66389195 and 8 more with `--source-seed 1` in
job 66390942, the same times and other spatial points; jackknife over the 16 chains):

| τ | m_eff `w16_t301` | m_eff `w16_t175` | m_PCAC `w16_t301` | m_PCAC `w16_t175` |
|---|---|---|---|---|
| 0 | 2.1820(22) | 2.1850(16) | | |
| 1 | 1.4436(27) | 1.4440(18) | −0.0208(1) | −0.0209(1) |
| 2 | 1.1288(28) | 1.1310(28) | 0.3714(22) | 0.3756(17) |
| 3 | 0.9249(27) | 0.9290(32) | 0.2360(13) | 0.2384(18) |
| 4 | 0.8085(27) | 0.8128(43) | 0.1800(11) | 0.1814(19) |
| 5 | 0.7537(30) | 0.7552(49) | 0.1606(11) | 0.1606(17) |
| 6 | 0.7275(33) | 0.7284(54) | 0.1540(12) | 0.1534(17) |
| 7 | 0.7196(33) | 0.7177(52) | 0.1500(10) | 0.1497(14) |
| 8 | | | 0.1491(9) | 0.1483(13) |

C_PP on `w16_t301` (16 sources, τ = 0 … 8, before symmetrisation): 15.945(9), 1.7994(34), 0.4244(18), 0.1375(10),
0.05447(51), 0.02437(28), 0.01187(17), 0.006714(110), 0.005308(87). τ ≤ 2 in m_PCAC carry the
contact term of C_AP(0) and are not physics.

Checks at 16^4:
- The two source seeds agree: seed 0 − seed 1 is −0.0038(37) in m_eff(7) and −0.0008(9) in
  m_PCAC over τ ∈ [7, 8] on `w16_t301`, and −0.0038(45) and −0.0010(10) on `w16_t175`.
- Trajectory 301 against 175 (the same chains, paired jackknife, 16 sources): +0.0020(72) in
  m_eff(7) and +0.0005(19) in m_PCAC over [7, 8]. The masses do not move after the plaquette drift.
- Reflection τ → T − τ, C_PP(τ) − C_PP(T − τ) and C_AP(τ) + C_AP(T − τ), τ = 1 … 7, on the 16
  sources: |pull| ≤ 0.81 (C_PP) and ≤ 1.96 (C_AP) on `w16_t301`, ≤ 1.81 and ≤ 1.71 on `w16_t175`.
- **A deviation that remains unexplained in detail.** With the seed-0 sources alone, `w16_t175`
  breaks the reflection: C_PP(τ) − C_PP(T − τ) has pulls −2.6, −3.3, −2.8, −2.4 at τ = 4 … 7 (−2 to
  −3 % relative, 13 of 16 chains negative, in both halves of the sources), and C_AP up to 3.6. The
  seed-1 sources on the same configurations show nothing (|pull| ≤ 0.65 in both). Together with the
  checks above (`w16_t301` and 8^4 clean, seed 0 = seed 1 in the masses) this reads as a
  fluctuation of these 16 configurations seen from the seed-0 points (the same points on every
  configuration), not as a code defect, but it was not investigated further.
- tr S(y; y) moves between the two trajectories: 11.1540(56) at 301, 11.1713(45) at 175, paired
  difference −0.0173(67) (14 of 16 chains), while the plaquette does not (+0.00004(25)). The 8^4
  values are 11.159(5) (`w8_t1900`) and 11.147(6) (`w8_t606`). The bare condensate per flavour
  −2κ tr S(y; y) is −3.4131(17) on `w16_t301` (lattice units, dominated by the power divergence,
  unsubtracted).

**Where the runs are** (bare, unimproved, unrenormalised; β = 5.6, κ = 0.153, N_f = 2 Wilson):
- am_PCAC = 0.1495(10) on `w16_t301` (mean over τ ∈ [7, 8]; τ = 8 alone 0.1491(9)). It still
  falls by about 0.001 per step at τ = 7, 8, comparable with the statistical error. Z_A/Z_P and
  c_A are not included.
- am_π ≤ 0.72: m_eff(7) = 0.7196(33) on `w16_t301` and 0.7177(52) on `w16_t175`. C_PP is a sum of
  positive spectral weights, so the effective mass approaches the ground state from above, and it
  still falls by 0.008 between τ = 6 and 7. T = 16 has no plateau; a pion mass needs a longer T or
  a two-state fit, neither done. With this bound, m_π L ≲ 11.5 at L = 16 and ≲ 5.8 at L = 8.
- Heavy quarks: am_π ≈ 0.7 is far from the chiral regime. No scale (r_0, t_0) has been measured,
  so no number is given in physical units.
- 8^4 gives finite-volume indications only, not a pion mass. At equal τ, m_PCAC(4) agrees between
  8^4 (0.1814(18), 64 chains) and 16^4 (0.1800(11)), but m_eff(3) does not (0.993(5) against
  0.925(3)). With T = 8 the cosh mass at τ = 3 uses the two slices next to the midpoint, where the
  excited states from both directions still contribute, and L = 8 adds a finite spatial volume;
  the two effects are not separated. On 16^4, m_PCAC still falls by 0.03 from τ = 4 to 8, so 8^4
  has no τ far enough from the source for either mass.
- The 16^4 ensembles are **thermalised in the plaquette only**, with no topological-charge history
  and one configuration per chain. The errors are the spread of 16 chains (jackknife), with about
  18 % uncertainty on the errors themselves. tr S(y; y) above already differs between trajectories
  175 and 301.
- Literature: this file has no number for β = 5.6, κ = 0.153, so no comparison is made. The table
  in `fermions_plan.md` has this point only as normalised figures (arXiv:2401.10874), with am_PCAC
  from κ = 0.1575 on.

Not done: Z2 wall or stochastic sources, Z_A, Z_P and O(a) improvement (c_A), a correlated or
two-state fit, other channels (vector), the subtraction of the condensate, a scale setting, and any
autocorrelation or topology study (single configurations, no time series).

Outputs (Leonardo, kept): `ferm_runs/obs_e/output/mesons/66389195/{w8,w16}` and
`ferm_runs/obs_eb/output/mesons/66390942/{ref8,seed1,mutants}`. Each holds `results.json` and
`<ensemble>.npz`, with C_PP, C_AP, tr S, residuals, iterations, sites and plaquette per
configuration and source.

## 5j. O-REX with fermions (`orex.py`, `main/main_orex_fermions.py`)

Step 4 of `orex_neorex_fermions_plan.md`, options 1 and 2; no option 3. Flows (NEO-REX, option 1
only): "NEO-REX with fermions" at the end of this section.

**Verdict.** Both options work and are exact: the derivation is below, and the tests check the
Crooks relation and the distribution against the exact determinant. Both raise the swap acceptance
over plain fermion REX.
- At 8^4 (four pairs of the L_d = 2 ladder), from 0.39-0.40 to 0.49-0.52 at K = 4 and 0.52-0.57 at
  K = 8.
- At 16^4 (the top pair, the 10^4 block at margin 4), from 0.36-0.37 to 0.51-0.53 at K = 4.

The pilots do not show that one option is better.
- Option 2 has the higher acceptance at 8^4, K = 8 (2.5σ).
- Option 1 has the smaller Var W_pair at 16^4, K = 4 (2.3σ), and is cheaper there.

With the default options the protocols are not cheap, because the block updates apply the
whole-lattice operator.
- A K = 4 protocol costs about 4 HMC trajectories of the two replicas at 16^4.
- A K = 8 protocol costs about 10 at 8^4.
- With the options below (the driver's defaults since 12 December, "Defaults" below; "All
  together": the block updates on a sub-lattice, the MD kernels, the two Schur options, the measured tolerance knees, the block action guess, the compact
  MD with its gauge box and W_gauge from the defect plaquettes) a K = 4 attempt is 21× (option 1)
  and 12× (option 2) cheaper at 16^4. A K = 4 O-REX step then costs about 1.2× (option 1) and 1.4×
  (option 2) a plain REX step, against 5.1-5.4× before. With the difference form of the Schur
  solves added (`--schur-difference`, "Schur solves" below) it costs 1.15× and 1.21×.

The pilots are too short for τ_int(Q²). So there is no C·τ comparison with plain REX, and the
acceptance alone does not decide.

**Algorithm.** `FermionOREX` is a `FermionREX` (labels, whole-lattice HMC of every replica at its
rung, DEO swap rounds, periodic translation, history) whose swap rounds run block-only protocols
first. A pair (x at rung k, y at rung k + 1) is driven through the points c_0 = c_k, ..., c_K = c_{k+1}
(x up, y down, the same points bitwise). Step n: the coupling jump c_n → c_{n+1} at fixed links
(work ΔS_g, no solve), then, at the K − 1 interior points, a block-only update. The pair is
accepted with min(1, e^{−(W_x + W_y)}); an accepted pair takes the protocol end points and swaps
labels. K = 1 is the plain REX swap; K = 0 is taken as 1.
- Block-only update: one HMC trajectory on the active links of one Dirichlet block Λ around the
  defect (§5h; link distance ≥ margin), with the gauge action at c_n and a pseudofermion for
  |det D_Λ|² on Λ only, drawn afresh at every update (`FastLambdaTwoFlavour` or
  `FusedLambdaTwoFlavour`), Omelyan, Metropolis on the block Hamiltonian. Inactive links are
  bitwise unchanged; D_rest and the cut hops are constant.
- Option 1 (default): φ = R(U_0)η once per protocol and replica; the updates ignore R;
  W = W_gauge + S_Schur(U_end, φ) − η†η, S_Schur = |R^{−1}φ|² = φ†(RR†)^{−1}φ. Cost per protocol
  and replica: one refresh (a D_Λ and a D_rest solve) and one full solve.
- Option 2 (`--option 2`): after every block update a fresh φ = R(U)η and Metropolis with
  min(1, e^{−[S_Schur(U′, φ) − η†η]}); W = W_gauge. Cost: a refresh and a full solve per update.
- Random streams: the run generator (trajectories, translation) and the CPU swap generator are
  those of `FermionREX`; the block updates draw from a protocol generator, φ and the option-2
  uniforms from a Schur generator (`derived_seed` tags 3 and 4). With K ≤ 1 nothing else is drawn.
- The flow layer: the hook `FermionOREX.layer_step`, between the jump and the update (empty in
  O-REX). `neorex.FermionNEOREX` fills it ("NEO-REX with fermions" below).

**Why it is exact** (written out in the module doc of `orex.py`).
- Crooks. With W = Σ_n [S_{n+1}(x_n) − S_n(x_n)] and every update T_n reversible with respect to
  ρ_n ∝ e^{−S_n}, ρ_0(x_0)P_fwd / [ρ_K(x_{K−1})P_rev] = (Z_K/Z_0)e^{W}. Only ρ_0 and ρ_K have to be
  the true targets. The pair move with min(1, e^{−(W_x+W_y)}) then obeys detailed balance on the
  space of the two paths, and the Z ratios cancel.
- Option 1. Extended state (U, φ), φ on P, with joint target
  π_c(U, φ) ∝ e^{−S_g^c}|det D_Λ|²|det D_rest|² e^{−φ†(RR†)^{−1}φ}, whose U-marginal is π_c (the φ
  integral gives |det R|²). φ = R(U_0)η is a heat bath of φ (heat, not work). Interior
  distributions ρ_n ∝ e^{−S_g^{c_n}}|det D_Λ|² F(U_Ā, φ), any F; the updates move U_A at fixed
  (U_Ā, φ). The block and rest determinants and F cancel between consecutive S_n at fixed (U, φ),
  leaving W = W_gauge + S_Schur(U_end, φ) − S_Schur(U_0, φ), and S_Schur(U_0, φ) = η†η.
- Option 2. ρ_n = π_{c_n}, so W = W_gauge (the determinant does not depend on c). At fixed φ the
  Schur step is Metropolis-Hastings for π_{c_n}(U, φ) with the block kernel Q as proposal: Q is
  reversible with respect to q = e^{−S_g}|det D_Λ|² at fixed U_Ā, so the Hastings ratio is
  e^{−ΔS_Schur}. A heat bath of φ followed by a kernel reversible at fixed φ is reversible for the
  U-marginal.
- The block kernel. With p(U, χ) = q(U)p(χ|U) and T_χ the HMC at fixed χ (reversible with respect
  to p(·, χ)), Q(U, U′) = ∫dχ p(χ|U)T_χ(U, U′) satisfies q(U)Q(U, U′) = q(U′)Q(U′, U). χ is not part
  of the protocol state: |det D_Λ|² is sampled exactly by the Λ-only pseudofermion. The force
  solves start from zero at the block tolerance (reversible to that tolerance).
- Agreement with the plan and the task: the same formulas. φ = R(U_0)η with S_Schur = φ†(RR†)^{−1}φ
  (the convention of §5h). The plan prefers an exact dense block determinant for the update (its
  step 3, not done); the Λ-only pseudofermion is exact as well, at the price of its own noise in
  the block HMC acceptance only (it never enters W).

**Tests** (`test_fermions_orex`, 13 tests, CPU, complex128; 2D 4 × 4 SU(3), β 5, κ 0.18, the
two-link defect of `test_fermions_rex`, ladder (0, 0.5, 1); Λ of extents (4, 2) around the defect
at margin 1: 12 active links, the 2 defect links among them, R of dimension 48, so every
determinant is also taken densely). The exact reference is HMC with the gauge force only and
−log det(D†D) from the dense matrix in the Hamiltonian (reversible, volume-preserving MD plus
Metropolis on the full H: exact, only the acceptance is lower, 0.92).
- Protocol points palindromic bitwise, exact end points, K = 0 → 1, the K cycle.
- K = 0 and K = 1 are plain REX: 8 steps × 4 ladders with periodic translation give bitwise the
  links, labels, histories and run-generator state of `FermionREX` with the same seeds, and the
  protocol and Schur generators draw nothing.
- Structure: option 2 with every Schur step accepted follows the option-1 path bitwise (links and
  W_gauge) and has W = W_gauge; inactive links bitwise unchanged; a closed protocol has W_gauge = 0
  exactly; the option-1 W_Schur equals the dense |R(U_end)^{−1}R(U_0)η|² − |η|² for the η of the
  draw (to 1e-13), and the R → R† variant is another number; the option-2 floor S(U) = η†η.
- Jarzynski (Crooks). 640 starting fields at c = 0.5 from the exact sampler (64 chains × 10
  snapshots 3 trajectories apart, after 40 of thermalisation); errors from the spread of the 64
  chain means. Protocols 0.5 → 0.7 with K = 4 against the Z ratio from the same fields at K = 1,
  Z(0.7)/Z(0.5) = ⟨e^{−ΔS_g}⟩ = 1.699(41) (the determinant does not depend on c), paired:
  - option 1: ⟨e^{−W}⟩ − ⟨e^{−W_1}⟩ = 0.032(65), 0.5σ; with the η average done exactly (dense
    |det R(U_end)|²/|det R(U_0)|² in place of e^{−W_Schur}), 0.062(35), 1.7σ. Var W_Schur 0.37 per
    replica, against Var W_gauge 0.15 (K = 4) and 0.23 (K = 1);
  - option 2: 0.036(30), 1.2σ; block HMC acceptance 0.996, Schur acceptance of moved fields 0.84;
  - closed protocol 0.5 → 0.5 (option 1, W = W_Schur): ⟨e^{−W_Schur}⟩ = 0.945(22), 2.5σ low. Split
    into its two parts: the exact η average ⟨|det R_end|²/|det R_0|²⟩ = 1.0008(49), 0.2σ, and the η
    noise ⟨e^{−W_Schur} − ratio⟩ = −0.056(23) with the error from the chains. The η noise has mean
    zero by construction, and its exact variance per field is
    Var_η e^{−W_Schur} = ∏ 1/(2a − 1) − ∏ 1/a², with a the eigenvalues of A†A, A = R_1^{−1}R_0
    (finite for a > 1/2; here the smallest is 0.754). The median over fields is 0.43 and the largest
    is 1.24. This exact variance gives the error 0.027, so the noise is −0.056(27), 2.1σ: a
    fluctuation, not a bias. The error from the chains was 15 % too small (heavy tails).
    Job 66393536 has the numbers.
- Mutations, on the same fields (`MUTATION` lines of the test log):
  - sign of the Schur term: Jarzynski off by 10σ (open) and 11σ (closed): caught (asserted);
  - η†η forgotten: W ≈ W + 48, ⟨e^{−W}⟩ ≈ 0, 41σ: caught (asserted); in a run no swap is accepted;
  - R → R† in option 1, applied consistently (φ = R(U_0)†η and S = |R^{−†}φ|²): invisible to
    Jarzynski (0.5σ, 2.4σ closed). This is expected, because it is an exact algorithm
    (|det R†| = |det R|): E_η e^{−W} = 1/|det A|² is the same for A = R_1^{−1}R_0 and
    A = R_1^{−†}R_0^†. The structure test still pins W_Schur to the dense R formula;
  - option 2 with the Schur step left out (every block proposal kept): 0.9σ in this Jarzynski
    average. Its bias is below the noise there; the Schur-step tests below catch it.
- The option-2 Schur step on hot links (`SchurStepTest`).
  - Setup: β 1, κ 0.22, nearly Haar-random links, the same block at margin 1, so that |det R|²
    changes by large factors under a block move. The reference is the dense R of test code.
  - Two mutants are injected into the code under test:
    - the Schur step left out;
    - R → R† in S_Schur, with φ = R(U)η still and S(U′, φ) = |R(U′)^{−†}φ|². This one is not
      consistent.
  - A control with S_Schur from the dense R passes every check.
  - Deterministic check: one update of 16 configurations, with the first Schur seed tried.
    - The batch has 7 proposals that the block HMC accepted and the Schur step rejected, and 9
      that both accepted. Their Schur acceptance probabilities min(1, e^{−ΔS}) range from 0.12
      to 1.
    - The code passes:
      - the Schur term is refreshed at U and evaluated at U′, once each;
      - S(U′, φ) equals the dense |R(U′)^{−1}R(U)η|²;
      - every decision is log u < −ΔS with the uniforms of the stream (smallest |log u + ΔS| is
        0.085);
      - the 7 rejected proposals leave the links bitwise unchanged.
    - Schur step left out: caught. There is no call of the Schur term, 7 of 16 decisions are
      wrong, and 7 configurations are not restored.
    - R → R†: caught. S(U′, φ) is off by up to 0.59.
  - Statistical check: N = 8192 η per acceptance. The expected values come from the dense matrices
    and are printed before the code runs.

    | check | expected | code | Schur step left out | R → R† |
    |---|---|---|---|---|
    | (i) p_f − ρp_r = 0 | 0 | −0.0035(67) | 0.276, 41.6σ (predicted 0.276, 41.1σ) | −0.0070(67), 0.4σ (predicted 0.0000) |
    | (ii) null move kept | 1 | 1.0000 | 1.0000 | 0.908, 28.8σ (predicted 0.909, 28.6σ) |

    - (i) is detailed balance for one pair: p_f = ρp_r, with
      ρ = |det R(U′)|²/|det R(U)|² = 0.724.
    - (ii): a null move U′ = U must be kept with probability 1.
  - The R → R† mutant is close to exact, so (i) cannot see it.
    - Its violation of detailed balance vanishes for a normal R, and R is nearly normal here:
      |RR† − R†R| is at most about 0.02.
    - A numpy estimate on this geometry gives |p_f − ρp_r| < 0.005 for 24 pairs.
    - Only its acceptance formula is wrong; (ii) and the deterministic check see that. Both catches
      are asserted.
- Distribution: O-REX with K = 3, 16 ladders × 80 steps after 15, swaps on the alternating parity,
  periodic translation, against the exact sampler (32 chains × 100 trajectories per rung); errors
  from the chain means. Plaquette and S_D = dS/dc at c = 0, 0.5, 1: option 1 within 0.5-1.8σ,
  option 2 within 0.1-1.7σ; swap acceptance 0.46 / 0.36 (option 1) and 0.53 / 0.40 (option 2).
- The driver end to end on 2D (both options, K cycle 1, 3, outputs and records).
- Jobs: 66388884 (all files above plus `test_fermions_orex_schur`, `test_fermions_rex*`,
  `test_fermions_main_snf_rex`: 64 tests, all green) and 66391235 (`test_fermions_orex` at
  6a19c40 (= 106165d on fermions), 11 tests, green, 207 s) and 66393536 (`test_fermions_orex` at
  7aaf211 (= 6ccc35c on fermions) with the exact η-noise error, 11 tests, green, 212 s). After the
  rebase on `fermions` (49e0661) and with `SchurStepTest`: job 66394760 (commit dd554b7, = 0126ddf
  on fermions, the seven files of job 66388884, 66 tests, all green, 4 skipped as before;
  `test_fermions_orex` 13 tests, 272 s).

**8^4 pilot** (job 66388884, `MODE=pilot8 bash job/debug_orex_fermions.sh` on two A100s).
- β 5.6, κ 0.153, cube defect L_d = 2 (time slice 4, corner 3, as the REX ladder pilot), the top 5
  rungs of the optimal L_d = 2 ladder (c = 0.6195, 0.7117, 0.8032, 0.8987, 1; four pairs), 8
  ladders, DEO swaps (alternating), periodic translation. HMC τ = 1, 8 Omelyan steps × 4 gauge
  substeps on the fast path with the fused kernels. Block: 6^4 at margin 3 (the 2^4 core of 32 links
  with the 8 defect links; Λ at corner (1,1,1,1), R of dimension 20736); block updates τ = 1, 3
  Omelyan steps, 4 gauge substeps; block and Schur solves with the fused hop in mixed precision at
  1e-10.
- Start: the 16 chains of `plaquette_8x8_fermions/fast/a` (option 1) and `fast/b` (option 2) at
  trajectory 1900, reused cyclically for the 40 replicas; 30 plain REX steps of thermalisation, then
  the K cycle 1, 2, 4, 8 (each K for two consecutive steps) until the time limit: 271 (option 1) and
  253 (option 2) measured steps, 62-68 per K, 248-272 attempts per pair and K.
- Errors: acceptance from the spread of the 8 ladder means (the Gamma errors of single pairs, in
  run_meta.json, agree: τ_int ≈ 0.5); variances with a bootstrap over ladders. Works are per
  replica within one direction, averaged over the four pairs; W_pair = W_up + W_down.

| option, K | acceptance (4 pairs pooled) | Var W_pair | Var W_gauge | Var W_Schur | option-2 Schur acc. | protocol s / attempt |
|---|---|---|---|---|---|---|
| 1, K = 1 (plain REX) | 0.394(7) | 2.95(12) | 1.56(5) | – | – | 0 |
| 1, K = 2 | 0.432(15) | 2.26(7) | 1.08(3) | 0.072(2) | – | 0.099 |
| 1, K = 4 | 0.490(14) | 1.87(7) | 0.88(2) | 0.065(2) | – | 0.274 |
| 1, K = 8 | 0.520(12) | 1.52(6) | 0.70(2) | 0.066(2) | – | 0.625 |
| 2, K = 1 (plain REX) | 0.401(17) | 3.18(15) | 1.48(4) | – | – | 0 |
| 2, K = 2 | 0.420(13) | 2.32(9) | 1.13(4) | – | 0.898 | 0.099 |
| 2, K = 4 | 0.524(12) | 1.89(9) | 0.96(4) | – | 0.899 | 0.297 |
| 2, K = 8 | 0.566(14) | 1.30(5) | 0.72(2) | – | 0.895 | 0.692 |

- Plain REX on this ladder gives 0.39-0.40, as the ladder was built for (predicted 0.393). O-REX
  raises the acceptance to 0.49-0.52 at K = 4 and 0.52-0.57 at K = 8, through Var W_gauge, which
  falls from 1.5 to 0.7 per replica. The block HMC accepts 0.985-0.99.
- Option 1 pays the Schur noise, Var W_Schur 0.065-0.072 per replica (0.056-0.063 in §5h for the
  same block on 8^4), and its intermediate distributions lack |det R|²: at K = 8 its acceptance is
  0.520(12) against 0.566(14) for option 2 (2.5σ), and Var W_pair 1.52(6) against 1.30(5).
- Option 2 accepts 0.895-0.90 of the moved block configurations at its Schur step (§5h: 0.89-0.91
  at the first update).
- Cost per swap attempt (two replicas), in solves of one configuration: option 1, any K > 1: 6
  Schur solves (per replica a refresh, i.e. a D_Λ and a D_rest solve, and one full solve; 115 CG
  iterations each on average). Option 2: 6 (K − 1). Both: 16 (K − 1) block solves on Λ (66
  iterations each; the operator is still applied to the whole lattice). For comparison an HMC
  trajectory costs 18 solves per configuration (≈ 120 iterations) and 0.030 s per configuration
  here (1.19 s per step for 40 configurations). A K = 8 protocol costs 0.63-0.69 s per attempt,
  about 10 HMC trajectories of the two replicas; the block updates are most of it.
- The plaquette at the periodic rung: 0.565837(167) (option 1) and 0.566262(122) (option 2), Gamma
  method over 271 / 253 steps × 8 ladders, against 0.566053(54) for plain HMC (§5b): 1.2σ and 1.6σ.

**16^4 pilot** (job 66391235, `MODE=pilot16 bash job/debug_orex_fermions.sh` on two A100s, one
run per GPU).

Setup:
- Couplings: β 5.6, κ 0.153.
- Defect: cube, L_d = 2, at t = 0, x = 0.
- Ladder: the top pair of the 8^4 ladder (c = 0.8987, 1), 8 ladders. Swaps every step (even_odd),
  periodic translation.
- HMC: as at 8^4, but with 10 Omelyan steps (acceptance 0.79-0.80).
- Block: 10^4 at margin 4, corner (11,12,12,12). It has 768 active links, which hold all 104
  c-dependent links; R has dimension 96000. The block updates are as at 8^4.
- Start: the 16 chains of the 16^4 thermalisation (§5h) at trajectory 301, one per replica.
  8 plain REX steps, then K = 1 and K = 4 alternating step by step until the time limit.
- Statistics: 54 measured steps for option 1 and 52 for option 2, i.e. 27 and 26 per K, or 216 and
  208 attempts per K.
- Errors: as at 8^4, from the 8 ladder means.

| option, K | acceptance | Var W_pair | Var W_gauge | Var W_Schur | block HMC acc. | option-2 Schur acc. | protocol s / attempt |
|---|---|---|---|---|---|---|---|
| 1, K = 1 (plain REX) | 0.366(29) | 2.89(30) | 1.40(7) | – | – | – | 0.003 |
| 1, K = 4 | 0.505(30) | 1.31(14) | 0.61(4) | 0.098(9) | 0.876(11) | – | 4.18 |
| 2, K = 1 (plain REX) | 0.356(28) | 2.99(36) | 1.47(9) | – | – | – | 0.003 |
| 2, K = 4 | 0.529(42) | 1.79(15) | 0.87(5) | – | 0.874(9) | 0.880(8) | 4.52 |

What the 16^4 pilot shows:
- Acceptance. K = 4 raises the acceptance of this pair from 0.36-0.37 (plain REX) to 0.51-0.53,
  the same gain as at 8^4. Var W_gauge falls from 1.4-1.5 to 0.6-0.9 per replica. The Gamma errors
  (τ_int ≈ 0.5) agree with the ladder errors.
- The Schur term. Option 1 has Var W_Schur 0.098(9) per replica and ⟨W_Schur⟩ = 0.030(15). §5h has
  0.093(15) for this block at n_step 4.
- Option 2 against option 1 at K = 4. Option 2 has the larger Var W_gauge (0.87(5) against 0.61(4),
  4σ) and the larger Var W_pair (1.79(15) against 1.31(14), 2.3σ). Its acceptance is the same
  within errors.
  - A plausible reason, not tested: option 2 undoes 12 % of its block moves at the Schur step, on
    top of the 12-13 % that the block HMC rejects, so its active links relax less per update.
  - At 8^4, where the block HMC accepts 0.99, option 2 was the better option at K = 8.
- Option-2 Schur acceptance. On the real path it is 0.880(8). §5h has 0.907-0.909 (first update,
  and mean along the always-accepted option-1 path), 2σ higher.
- Block HMC acceptance. 0.874-0.876 with 768 active links, as in §5h (0.81-0.98). At 8^4, with 32
  active links, it was 0.985-0.99. Three MD steps at τ = 1 are coarse for this block; more MD steps
  would raise the acceptance and the relaxation.
- Cost per swap attempt (two replicas):

  | | option 1 | option 2 |
  |---|---|---|
  | Schur solves (172 CG iterations each) | 6 | 18 |
  | block solves on Λ (115 iterations each) | 48 | 48 |
  | protocol time per attempt | 4.18 s | 4.52 s |

  - 4.0 s of each protocol is the block updates. They apply the whole-lattice operator, although Λ
    is 15 % of the lattice.
  - For comparison, an HMC trajectory costs 22 solves per configuration (133 iterations), and a
    step takes 8.17 s for 16 configurations, i.e. 0.51 s per configuration.
  - So a K = 4 protocol costs about 4 HMC trajectories of the two replicas, and a K = 4 step takes
    41.6-44.3 s against 8.2 s at K = 1.
- Plaquette (all replicas, both rungs, error from the 8 ladder means; both runs start from the
  same 16 configurations):
  - option 1: 0.564906(81); option 2: 0.564779(111);
  - reference, the thermalisation run after trajectory 150 (§5h): 0.564978(32);
  - so −0.8σ and −1.7σ. The two halves of the option-2 run are 0.564705(136) and 0.564852(96).
  - Note: the reference was later revised to 0.564898(37) (trajectories 150-503), and the gap was
    closed as a fluctuation (§5j, "Full ladder from c = 0 to 1", the items on the c = 1 plaquette).
  - The per-rung Gamma errors in `run_meta.json` (5e-5, with τ_int 1.3-1.5 from 54 steps) are
    smaller than the ladder errors; the HMC run had τ_int 3.5.
- On the two items of §5h that are not understood:
  - The pilots ran the 6^4 block at margin 3 only on 8^4. There Var W_Schur is flat in K (0.072(2),
    0.065(2), 0.066(2) at K = 2, 4, 8), as in §5h on 8^4, so they say nothing about the 16^4 fall.
  - They did not run the 6^4 block at margin 2, where the 2.3σ first-update discrepancy was seen.

**Block updates on a sub-lattice** (`block_lattice.py`; `--orex-block-lattice sub`, the driver's default
since 12 December, before `full`; "Defaults" below).

What it does:
- The full path applies whole-lattice operators with masks. D_Λ is the even-odd Wilson operator of
  the whole volume with the links outside Λ zeroed, and the gauge force and the link update run on
  every link. With `sub`, the links of a region around Λ are gathered into a periodic lattice of
  the block's size. The block HMC trajectory runs there with the same operator classes and kernels
  (fast torch hop, fused hop, mixed precision), and the active links are scattered back.
- Region: Λ grown by halo = max(0, 2 − margin) sites, because the plaquettes of an active link reach
  one site beyond its endpoints, which lie at depth ≥ margin. A direction in which the region would
  cover the whole extent is taken whole. An odd extent gets one padding layer, and the spatial
  extents are padded to the largest one (`Geometry` has one spatial extent). In the pilots: the 6^4
  block at margin 3 on 8^4 gives a 6^4 sub-lattice (32 % of the volume), the 10^4 block at margin 4
  on 16^4 a 10^4 sub-lattice (15 %).
- Links: a sub-lattice link is the full link when its two ends are region sites that are
  neighbours on the full lattice. Every other sub-lattice link is zero, so the box does not wrap.
  D_Λ on the sub-lattice (links outside Λ zeroed) is then the operator of the full path restricted
  to Λ.
- Parity: the shift keeps the parity of every region site, so the even sites and
  D̂ = 1 − κ²H_eo H_oe are those of the full path. The opposite parity would give the Schur complement
  on the odd sites: the same determinant, but another pseudofermion and another random stream.
- Antiperiodic time: the sub-lattice operator carries the run's time sign only when the region
  contains time links of the full t = 0 boundary (a block across the boundary, or a region that
  spans time). The shift then puts that boundary at local t = 0. Otherwise the sub-lattice operator
  is periodic.
- Forces are masked to the active links before the kick. The fused kick kernels are not used for
  the block terms, because they would move inactive links.
- Random draws: η is drawn with the full Wilson shape and the momenta with the full link shape, then
  gathered to Λ. So the sub path draws the same numbers in the same order as the full path. The two
  paths agree trajectory by trajectory up to rounding and the solver tolerance, and the protocol
  generator ends in the same state.
- So `sub` reproduces `full` trajectory by trajectory, not only in distribution: the same block
  and Schur decisions, works and links equal to rounding and the solver tolerance (tests below;
  |ΔW| ≤ 7.6e-10 over 48-96 replicas per bench cell). The same holds with the exact options of "The
  rest of the attempt" (MD kernels, Schur guess, Schur D_Λ on the sub-lattice, block action guess).
  The two tolerance knees move the works by up to 5.5e-4. No decision changed in any bench cell,
  but a long run would flip one sooner or later, and from then on it agrees with `full` only in
  distribution. The pilots with all options on are such runs.

Tests (`test_fermions_orex_sublattice`, CPU, complex128, SU(3); a CUDA class on 8^4):
- Geometry on 7 blocks (2D 8 × 8 and 4D 8 × 6³): even and odd corners, a block across the time
  boundary, an odd extent, a halo, a spanned direction with padding; the full ↔ sub round trips.
- Operator: D̂, D̂†, the hops and the force bilinear of the sub-lattice operator agree with the masked
  full operator to 1e-12 (relative). Three mutants of the geometry (subclasses) are caught: the
  parity of the shift ignored, the time sign on every local t = 0 link, and the time sign on none.
  Their largest deviations are 1.4-2 (the two sign mutants) and far larger (the parity mutant, whose
  even half holds other sites), against a threshold of 1e-3. Each mutant is run on two of the
  blocks, and the correct class passes the same cases to 1e-12. The zeroed links (no wrap), the force
  mask and the random streams have no mutant: they are checked directly (the operator against the
  masked full one, the inactive links bitwise, the generator states equal).
- Block term against `FastLambdaTwoFlavour`: refresh (φ, η†η, generator state), action, force on
  the active links and action differences, to the solver tolerance; also in mixed precision and
  with the fused loop kernel.
- Trajectory against `DDHMC(translation=None)`: the same decisions, dH to 1e-8, the active links to
  1e-9, the inactive links bitwise, the generator in the same state; reversibility.
- Protocols (options 1 and 2, K = 3, 2D and 4D): works to 1e-8, the same block and Schur
  decisions, end links to 1e-8, the same generator states. The driver end to end reproduces the
  attempts of the full run (works to 1.3e-15, identical decisions). The classes of
  `test_fermions_orex` run on the sub path too (their 4 × 4 lattice is the whole sub-lattice).
- CUDA, 8^4, a 6^4 block at margin 2, fused hop in mixed precision: |W_sub − W_full| ≤ 2.5e-11 and
  identical decisions; with every exact option below on, 8.8e-9 and identical decisions.
- The options: each is checked against the full path in protocols (works, decisions, streams as
  above). With the block action guess (CPU, double precision) the decisions are the same, the works
  agree to 3e-14, and the block CG iterations fall by 16-17 % (285 → 238 and 312 → 260).
- Jobs: 66433130 (the sub path: the new file and `test_fermions_orex`). 66436054 found a regression
  in `test_fermions_ddhmc_fast`, fixed in the next commit. 66437035 and 66441945 test the options.
  66444009 ran the whole fermion suite on the final code: 67 units, all green (the usual skips:
  slow, two-GPU and compiler-only tests).

Cost, sub against full. `main/bench_orex_fermions.py` (`MODE=bench8` / `bench16` of
`job/debug_orex_fermions.sh`) times the protocols of one swap round at the pilot settings (start
configurations, ladder, seeds; 16 attempts = 32 replicas at 8^4, 8 attempts = 16 replicas at
16^4), the same batch for every variant, on one A100. Seconds per attempt (two replicas): the mean
of 3 repetitions after one warm-up (2 for 16^4 option 1), in brackets the spread (sample standard
deviation) of the repetitions. Jobs 66433728 and 66433730.

| lattice, option, K | full | sub | full / sub | block updates, full → sub | Schur part |
|---|---|---|---|---|---|
| 8^4, 1, 4 | 0.2764(7) | 0.1299(5) | 2.13 | 0.264 → 0.118 | 0.011 |
| 8^4, 1, 8 | 0.6272(0) | 0.2871(7) | 2.18 | 0.614 → 0.274 | 0.011 |
| 8^4, 2, 4 | 0.2974(12) | 0.1516(13) | 1.96 | 0.263 → 0.117 | 0.033 |
| 8^4, 2, 8 | 0.6939(14) | 0.3530(18) | 1.97 | 0.614 → 0.273 | 0.078 |
| 16^4, 1, 4 | 4.171(9) | 0.882(9) | 4.73 | 3.99 → 0.70 | 0.17 |
| 16^4, 1, 8 | 9.506(3) | 1.826(9) | 5.21 | 9.31 → 1.63 | 0.17 |
| 16^4, 2, 4 | 4.494(8) | 1.208(8) | 3.72 | 3.99 → 0.70 | 0.50 |
| 16^4, 2, 8 | 10.486(5) | 2.816(9) | 3.72 | 9.31 → 1.64 | 1.15 |

- In every cell (48-96 replicas) the block and Schur decisions are identical and |ΔW| ≤ 7.6e-10.
- K = 1 has no block update: 0.0003 s (8^4) and 0.0030 s (16^4) per attempt on both paths.
- The block updates gain 2.2× at 8^4 (volume ratio 3.2) and 5.7× at 16^4 (volume ratio 6.6). The
  Schur part is whole-lattice and unchanged. A second job with the same settings reproduced the sub
  times to 0.5 % (0.8820(73) and 1.2136(75) at 16^4, K = 4).

**The rest of the attempt** (options of `FermionOREX` and the driver; `FermionOREX` keeps its
defaults, the driver's are these options since 12 December, "Defaults" below). Each was measured with the bench against the state before it, on the same batch, and
kept only if it was faster for the same result.
- `--orex-md-kernels` (sub only): the MD kernels of `fused_hmc` on the sub-lattice. `gauge_force`
  and `update` (`FusedWilsonGaugeAction`, `FusedHMC`), and with `--orex-kernel`, `fermion_force`
  and `cg` (`FusedForceTwoFlavourWilson`: the force kernel and the CG step kernel). The forces are
  masked to the active links, so the kicks stay unfused. Exact to rounding: identical decisions,
  |ΔW| ≤ 5e-10.
- `--schur-lambda-sub` (sub only): the D_Λ solve of every Schur refresh (its source D_∂Ω v lies on
  Λ) runs on the sub-lattice. Same solver, same solution.
- `--schur-guess`: the full solve of every Schur action starts from y − z of the refresh that drew φ
  (y = D_Λ^{−1}D_∂Ω v, z = D_bl^{−1}D_∂ΩS y). This x = y − z solves D(U)x = D_∂Ω φ_R exactly (module
  doc of `fast_ddhmc.py`). At the moved links U′ the residual is (D_Ω(U) − D_Ω(U′))y; the first CGNE
  pass runs at the tolerance scaled by |b|/|r_0|, so the result is the cold start's to the
  tolerance.
- `--block-force-tol` (force solves of the block updates; the block Metropolis keeps `--block-tol`)
  and `--schur-tol`: the knees below.
- `--block-action-guess`: the action solve of each block Metropolis step starts from the last
  force solution of its trajectory (`reuse_guess` of the block term). The force solves keep the
  zero guess, so the block MD is unchanged, and the action is exact to `--block-tol`. With the
  block force tolerance at 1e-6, the inner tolerance of the mixed-precision solver, the last force
  solve is the first refinement pass of the cold action solve: the same operator, source and inner
  tolerance. So the guess skips that pass, and the action, dH and every decision are bitwise those
  of the cold start (job 66441945: all differences exactly 0).
- `--orex-compact-md` (sub only): the block MD on the compact array of the active links
  (`block_lattice.CompactBlockMD`). Link updates, kicks, momenta, kinetic energy and unitarisation
  act on the 768 active links (16^4; 32 at 8^4) instead of the 40000 (5184) sub-lattice links. The
  forces are still computed from the sub-lattice links: the moved active links are written into a
  work copy before each force, and only the force on the active links is kept. The per-link
  arithmetic is that of the sub path (the same kicks and exponentials, the update kernel with
  `update`), so the links are bitwise those of the sub path; only the kinetic energy is summed in
  another order (rms ΔdH 1.6e-14 at 16^4).
- `--orex-gauge-box` (with `--orex-compact-md`): the gauge force of the block MD on the smallest box
  of the sub-lattice that holds the active links and their staples (`block_lattice.GaugeBox`: the
  endpoints of the active links grown by one site; 6^4 instead of 10^4 at 16^4, 4^4 instead of 6^4
  at 8^4). Every plaquette of an active link lies in the box (checked at construction). The box
  keeps its own copy of the links, and only the active links are written into it before each
  force. The same kernel on the same values: bitwise the same force on the active links.
- `--wgauge-defect-plaquettes`: the W_gauge jump of every protocol step (and of a K = 1 swap) from
  the plaquettes whose weight depends on c only (`rex.DefectPlaquettes`, a precomputed index set:
  36 plaquettes for the 2^3 defect cube of the pilots, against 6V on the whole lattice). It equals
  the whole-lattice sum to rounding (another summation order): |ΔW| ≤ 5.3e-15 in the benches.
- `--orex-block-draws block` (sub only; **changes the random stream**): eta drawn on the even sites
  of Λ and the momenta on the active links only, instead of the full-lattice shapes gathered (the
  same law). The trajectories then agree with the default ones in distribution only, not one by
  one. It saves the full-shape momentum draw: 0.0024 s per attempt at 16^4 (1.2 % of option 1,
  0.6 % of option 2) and 0.0002 s at 8^4. The eta draw is not measurable (refresh 0.0021 s either
  way). Kept as a separate option, not in "all on".
- Tests of these four (`test_fermions_orex_compact`, 13 tests, CPU complex128 SU(3) and a CUDA class
  on 8^4):
  - The compact MD (with and without the box, torch and host update kernel) against the sub path
    on six blocks: links and momenta bitwise, the same accept decisions, dH to 7e-15.
  - Reversibility of the compact MD to 3e-15.
  - The box force on the active links equal to the sub-lattice force.
  - `DefectPlaquettes` against the whole-lattice sum on nearly Haar links: 2D and 4D, defects
    that wrap the boundaries, three couplings, scalar and per-replica jumps; relative difference
    ≤ 8e-16. The index set is exactly the set of plaquettes whose weight changes with c.
  - Protocols and the driver against the sub path.
  - Three mutants are caught: one active link left out of the compact set (|ΔU| 1.3), a box grown
    by 0 with the plaquette check switched off (force off by 0.67-0.85), and one c-dependent
    plaquette left out (relative ΔW 0.43-0.94).

Measured gains at K = 4: the speed-up (time ratio) of each option against the state named in the
second column, on the same batch in the same job (jobs 66436054 and 66436055 with 3 repetitions,
66437035 with 5; "MD all" = sub with all four MD kernels):

| option | against | 8^4 option 1 | 8^4 option 2 | 16^4 option 1 | 16^4 option 2 | kept |
|---|---|---|---|---|---|---|
| sub (s / attempt) | – | 0.1289(7) | 0.1478(13) | 0.8820(73) | 1.2136(75) | yes |
| MD kernels gauge_force, update | sub | ×1.76 | ×1.61 | ×2.02 | ×1.59 | yes |
| MD kernels fermion_force, cg | the line above | ×1.23 | ×1.18 | ×1.10 | ×1.05 | yes |
| CG kernel iter12_c3 | MD all | ×1.000 | ×0.964 | ×0.948 | ×0.972 | no |
| rucg for the block solves | MD all | ×0.953 | ×0.960 | ×1.015 | ×1.008 | no |
| Schur guess | MD all | ×1.009 | ×1.028 | ×1.019 | ×1.001 | yes |
| Schur D_Λ on the sub-lattice | MD all | ×1.000 | ×0.987 | ×1.076 | ×1.142 | yes |
| both Schur options | MD all | ×1.003 | ×1.016 | ×1.095 | ×1.136 | yes |
| rucg for the Schur solves | the kept options + iter12_c3 + rucg (blocks) | ×0.985 | ×0.958 | ×0.966 | ×0.936 | no |
| block action guess (job 66441945, 8 repetitions) | all on (below) | ×1.009 | ×1.016 | ×1.037 | ×1.017 | yes |
| compact MD (jobs 66454721 at 16^4 and 66454722 at 8^4, 8 repetitions) | all on + block action guess | ×1.037 | ×1.033 | ×1.089 | ×1.046 | yes |
| gauge box | the line above | ×1.008 | ×1.003 | ×1.036 | ×1.015 | yes |
| W_gauge from the defect plaquettes | the line above | ×1.012 | ×1.017 | ×1.057 | ×1.035 | yes |
| block draws (another random stream) | the line above | ×1.022 | ×1.009 | ×1.029 | ×1.003 | opt-in |

The spread of single cells is 0.5-1.5 %, so ratios within about 1.02 of 1 are not resolved. The
block action guess is resolved in its own part: the Metropolis energy of the block updates falls
from 0.025 to 0.016 s per attempt at 16^4 and from 0.006 to 0.004 s at 8^4 (K = 4), in all eight
cells (K = 4 and 8, both options, both lattices). At K = 8 the speed-up is ×1.069 / ×1.035 (8^4)
and ×1.051 / ×1.024 (16^4).

The last four lines form one chain in one job per lattice (the same batch and seeds as the
"All together" cells; each line against the one above). Their profile pass (16^4, option 1, K = 4,
seconds per attempt):
- The compact MD takes the MD outside the forces from 0.016 s to 0.002 s (MD 0.1217 → 0.1057) and
  the unitarisation from 0.0007 to 0.0001 s.
- The gauge box takes the gauge force from 0.0109 to 0.0029 s (0.0020 → 0.0010 at 8^4).
- The defect plaquettes take W_gauge from 0.0119 to 0.0002 s (0.0010 → 0.0001 at 8^4).
- The estimate was about 8 % and 5 %. Measured: ×1.089 for the compact MD, ×1.036 for the box and
  ×1.057 for W_gauge, ×1.192 together (×1.241 at K = 8).
- At 8^4 the gauge box is not resolved in the wall time (×1.008 and ×1.003); it is kept because its
  part of the profile halves and it is never slower.
- Every block, Schur and swap decision is that of all on + block action guess in every cell of the
  three exact lines (128 replicas at 16^4, 256 at 8^4; K = 1, 4 and 8). The works are bitwise with
  the compact MD and the box, and |ΔW| ≤ 5.3e-15 with W_gauge (its other summation order); rms ΔdH
  1.6e-14 (16^4) and 2.1e-15 (8^4), from the kinetic energy.
- The block draws change the stream, so their wall-time ratio also contains other links (other
  Schur iteration counts, 12 → 10 at 8^4, option 1). Their own part is the momentum draw:
  0.0025 → 0.0001 s at 16^4.

- The gauge force kernel is the largest step: the torch gauge force took 0.354 s of the 0.882 s
  sub attempt at 16^4 (option 1), the kernel 0.011 s.
- The CG kernel iter12_c3, 1.56× on the whole-lattice HMC (doc/fermions_solver_profile.md §9.10), is
  slower than the step kernel on the 6^4 and 10^4 sub-lattices. rucg (mixed precision, reliable
  updates) is not faster than the mixed-precision CG for the block or the Schur solves. These three
  options were removed again (commits 4f24c7b, b2ff952).
- The Schur guess saves few iterations: 64 → 57 per attempt at 8^4 (option 2), 186 → 185 at 16^4.
  After a block update of 768 active links the residual of the guess is not small. It is kept
  because it is exact and never measurably slower.
- The sub-lattice D_Λ solve gains at 16^4 only. A plausible reason, not measured: at 8^4 these
  solves are short, and the kernel launches rather than the volume set their time.

Knee of the block force tolerance (option 1, K = 8, with the kept options above; paired against
1e-10 on the same batch and streams, as doc/fermions_solver_profile.md §9.4; job 66437036).
"Decisions" counts the replicas whose number of accepted block trajectories changed. After such a
flip the replica's later trajectories differ, and that dominates the rms.

| lattice | force tol | s / attempt | block CG it. / attempt | decisions | rms(dH − dH_ref) | Δ⟨min(1, e^−dH)⟩ | Δ⟨e^−dH⟩ |
|---|---|---|---|---|---|---|---|
| 16^4 | 1e-10 | 0.6594(4) | 792 | ref | ref | ref | ref |
| 16^4 | 1e-7 | 0.5676(3) | 558 | 0 | 1.0e-5 | −0.2(2.2)e-7 | −5.4(4.2)e-7 |
| 16^4 | 1e-6 | 0.5115(13) | 458 | 0 | 2.5e-4 | −1.1(0.6)e-5 | −2.2(1.0)e-5 |
| 16^4 | 1e-5 | 0.4897(12) | 404 | 1 | 2.2e-2 | +2.6(6.3)e-4 | +0.4(6.7)e-4 |
| 16^4 | 3e-5 | 0.4868(1) | 368 | 2 | 2.7e-2 | +1.7(8.2)e-4 | −1.3(8.5)e-4 |
| 16^4 | 1e-4 | 0.4642(1) | 329 | 2 | 4.8e-2 | +0.0(8.5)e-4 | +1.7(2.1)e-3 |
| 8^4 | 1e-10 | 0.1197(5) | 229 | ref | ref | ref | ref |
| 8^4 | 1e-7 | 0.1067(5) | 163 | 0 | 6.4e-7 | −1.0(1.0)e-8 | −0.2(1.4)e-8 |
| 8^4 | 1e-6 | 0.0957(5) | 142 | 0 | 1.2e-5 | +0.2(1.8)e-7 | +2.5(2.6)e-7 |
| 8^4 | 1e-5 | 0.0962(5) | 128 | 0 | 1.8e-4 | −4.1(2.6)e-6 | −9.0(3.9)e-6 |
| 8^4 | 3e-5 | 0.0881(5) | 117 | 0 | 3.9e-4 | −7.7(5.6)e-6 | −7.2(8.2)e-6 |
| 8^4 | 1e-4 | 0.0886(5) | 105 | 0 | 3.9e-4 | −7.7(5.6)e-6 | −7.2(8.2)e-6 |

- 16^4: 96 protocols, 672 block trajectories per tolerance, dH rms 0.29, ⟨min(1, e^−dH)⟩ 0.883(6).
  8^4: 320 protocols, 2240 trajectories, dH rms 0.030, ⟨min(1, e^−dH)⟩ 0.9882(4).
- The acceptance does not change within errors down to 1e-4. But at 16^4 1e-5 already changes one
  decision in 672 trajectories, and 1e-6 none. **The knee by the criterion of identical decisions
  is 1e-6**, 1.29× (16^4) and 1.25× (8^4) against 1e-10. 1e-5 would give 4 % more at 16^4.
- At 8^4, 3e-5 and 1e-4 give bitwise the same dH with different iteration counts. This is not a
  bug: the tolerance reaches the solver. Job 66454722 repeated the three cells 1e-6, 3e-5 and 1e-4
  with the loop and refinement counters:
  - Counted iterations: 142, 117 and 105 per attempt. The counted iterations are those done while
    a replica was above its target.
  - Loop iterations (operator applications): 153, 122.5 and 122.5 per attempt.
  - Refinement passes: 1.125 per solve in all three.
  So at 3e-5 and 1e-4 the solves ran the same loop iterations. The inner CG of
  `mixed_precision_cg` tests convergence on the host only every `check_every` = 10 iterations, and
  its first pass runs to half the force tolerance (5e-5 and 1.5e-5). Between the two the CG needs
  about 3-4 iterations (12 counted iterations over 3.5 solves per attempt), and both fall before
  the same check: both exit there with the same iterate. One refinement pass then meets the outer
  target in both cases. The stagnation guard plays no part (the same number of passes).

Knee of the Schur tolerance (with the kept options, block force tolerance 1e-10; job 66437036).
16^4, K = 4, 96 protocols per option. Option 1 (W contains W_Schur): rms dW against 1e-10 and the
paired Δ⟨min(1, e^−W_pair)⟩. Option 2 (W = W_gauge; the Schur step decides): the replicas whose
number of kept block moves changed.

| Schur tol | option 1 s / attempt | Schur CG it. | decisions | rms dW | Δ⟨min(1, e^−W_pair)⟩ | option 2 s / attempt | Schur CG it. | Schur decisions |
|---|---|---|---|---|---|---|---|---|
| 1e-10 | 0.3614(42) | 61 | ref | ref | ref | 0.6361(53) | 183 | ref |
| 1e-8 | 0.3384(11) | 47 | 0 | 1.8e-6 | −1.0(1.4)e-7 | 0.5644(34) | 140 | 0 |
| 1e-7 | 0.3166(72) | 38 | 0 | 2.7e-5 | +1.4(1.9)e-6 | 0.4809(54) | 109 | 0 |
| 1e-6 | 0.3116(59) | 36 | 0 | 2.5e-4 | +1.4(2.1)e-5 | 0.4918(110) | 112 | 0 |
| 1e-5 | 0.2947(66) | 27 | 0 | 3.0e-3 | +1.9(2.3)e-4 | 0.4413(136) | 84 | 0 |

8^4, option 2, K = 8, 320 protocols (2240 Schur steps): 0.1852(16), 0.1747(10), 0.1642(7),
0.1591(14), 0.1556(16) s per attempt from 1e-10 to 1e-5. No Schur decision changes down to 1e-6;
1e-5 changes two, and those protocols then differ (Δ⟨min(1, e^−W_pair)⟩ = −3.2(2.6)e-3). **The
Schur knee is 1e-6**: 1.16× (16^4, option 1), 1.29× (16^4, option 2) and 1.16× (8^4, option 2)
against 1e-10. Option 2 at 16^4 is not monotonic between 1e-7 and 1e-6 (109 and 112 iterations).

**All together** (job 66438945: every line in one job, the same batch, 3 repetitions; seconds per
attempt at K = 4; "all on" = `--orex-block-lattice sub --orex-md-kernels all --schur-lambda-sub
--schur-guess --block-force-tol 1e-6 --schur-tol 1e-6`, with the pilot's `--orex-kernel cuda
--orex-precision mixed`):

| state | 8^4 option 1 | 8^4 option 2 | 16^4 option 1 | 16^4 option 2 |
|---|---|---|---|---|
| full (the default) | 0.2754(7) | 0.2978(16) | 4.1714(79) | 4.4974(76) |
| sub | 0.1290(6) | 0.1516(14) | 0.8828(69) | 1.2078(75) |
| + MD kernels (all) | 0.0593(5) | 0.0820(14) | 0.3975(70) | 0.7222(75) |
| + Schur D_Λ on the sub-lattice and guess | 0.0591(2) | 0.0805(10) | 0.3636(4) | 0.6392(1) |
| + block force tolerance 1e-6 | 0.0478(5) | 0.0689(11) | 0.2996(1) | 0.5744(1) |
| + Schur tolerance 1e-6 = all on | 0.0442(6) | 0.0591(3) | 0.2460(53) | 0.4329(66) |
| full / all on | 6.2 | 5.0 | 17.0 | 10.4 |
| all on, K = 8 (full: jobs 66433728/30) | 0.0916(10) (full 0.627) | 0.1353(25) (full 0.694) | 0.4523(17) (full 9.51) | 0.9926(158) (full 10.49) |
| + block action guess (job 66441945, 8 repetitions; all on in that job in brackets) | 0.0441(7) [0.0445(3)] | 0.0587(9) [0.0596(11)] | 0.2388(49) [0.2475(48)] | 0.4225(109) [0.4296(105)] |
| the same, K = 8 | 0.0918(7) [0.0982(6)] | 0.1362(16) [0.1410(17)] | 0.4360(43) [0.4581(45)] | 0.9838(85) [1.0071(91)] |
| full / (all on + block action guess), K = 4, across the two jobs | 6.2 | 5.1 | 17.5 | 10.6 |
| + compact MD and gauge box (jobs 66454722 at 8^4 and 66454721 at 16^4, 8 repetitions; all on + block action guess in that job in brackets) | 0.0405(5) [0.0424(4)] | 0.0550(10) [0.0570(9)] | 0.2124(49) [0.2396(46)] | 0.3974(110) [0.4220(103)] |
| + W_gauge from the defect plaquettes | 0.0400(4) | 0.0540(9) | 0.2010(47) | 0.3839(103) |

- The last two lines: in parentheses the spread of the 8 repetitions, in square brackets all on +
  block action guess in the same job. At K = 8 the last line gives 0.0835(5) [0.0893(5)], 0.1259(16) [0.1320(14)], 0.3519(48) [0.4368(45)]
  and 0.8919(92) [0.9756(90)] (×1.070, ×1.048, ×1.241, ×1.094). full / (this state), K = 4,
  across jobs: 6.9, 5.5, 20.8 and 11.7.
- K = 1 (plain REX swap) costs 0.0003 s (8^4) and 0.0030 s (16^4) per attempt in every state up to
  the block action guess. With W_gauge from the defect plaquettes it costs 0.00004 s and 0.00007 s
  (the jump is all a K = 1 attempt computes).
- In every cell all block and Schur decisions are those of the full path (48 replicas at 16^4, 96 at
  8^4). The works agree to 5e-10 through the exact steps, and to 5.5e-4 (rms 2.3e-4) with the two
  tolerances (from W_Schur in option 1).
- What remains of an attempt with all on (K = 4; block = the block updates, Schur = refresh and
  actions; the profile pass splits the block part):

  | | 8^4 option 1 | 8^4 option 2 | 16^4 option 1 | 16^4 option 2 |
  |---|---|---|---|---|
  | block updates | 0.036 (82 %) | 0.036 (61 %) | 0.150 (61 %) | 0.151 (35 %) |
  | of which force solves and force | 0.025 | 0.026 | 0.091 | 0.091 |
  | of which Metropolis energy (action solve at 1e-10; with the block action guess) | 0.006 (0.004) | 0.006 (0.004) | 0.025 (0.016) | 0.025 (0.016) |
  | of which gauge force kernel | 0.002 | 0.002 | 0.011 | 0.011 |
  | Schur part | 0.007 (16 %) | 0.022 (37 %) | 0.084 (34 %) | 0.270 (62 %) |
  | rest (W_gauge, swap bookkeeping) | 0.001 | 0.001 | 0.012 (5 %) | 0.013 (3 %) |

  The rest of the block part (link update, kicks and masks of the MD, momenta, gather and scatter,
  unitarisation) is 0.003 s at 8^4 and 0.023 s at 16^4. About 0.020 s of it is the MD outside the
  forces, 8 % of a 16^4 option-1 attempt. With W_gauge (0.012 s, 5 %) these were the only parts
  outside the solves at or above 5 % of an attempt. The compact MD, the gauge box and the defect
  plaquettes remove them. What remains with those three on top of all on + block action guess
  (profile pass of jobs 66454721/22, K = 4):

  | | 8^4 option 1 | 8^4 option 2 | 16^4 option 1 | 16^4 option 2 |
  |---|---|---|---|---|
  | block updates | 0.033 (81 %) | 0.033 (59 %) | 0.118 (59 %) | 0.118 (30 %) |
  | of which force solves and force | 0.026 | 0.026 | 0.092 | 0.092 |
  | of which Metropolis energy (action solve with the guess) | 0.004 | 0.004 | 0.016 | 0.016 |
  | of which gauge force kernel (on the box) | 0.001 | 0.001 | 0.003 | 0.003 |
  | of which the rest of the MD (kicks and link updates on the active links) | 0.001 | 0.001 | 0.002 | 0.002 |
  | of which momentum and eta draws (refresh) | 0.001 | 0.001 | 0.005 | 0.005 |
  | Schur part | 0.008 (19 %) | 0.022 (40 %) | 0.082 (41 %) | 0.274 (70 %) |
  | W_gauge | 0.0001 | 0.0001 | 0.0002 | 0.0002 |

  Outside the solves nothing is now at 5 % of an attempt. The largest such part is the draws (2 % at
  16^4, option 1; the momentum half, 0.0024 s, goes with `--orex-block-draws block`).
- Solves per attempt at 16^4, K = 4, all on: 24 block solves per replica on the 10^4 sub-lattice
  (65 CG iterations each, batched over the 16 replicas), and 3 (option 1) or 9 (option 2) Schur
  solves per replica (96 and 101 iterations each). Of the Schur solves only the D_Λ solve of each
  refresh is on the sub-lattice; the D_rest solve and the full solve are whole-lattice by
  construction. Option 2 is now dominated by them.
- One O-REX step against one REX step at 16^4 (the pilot: 8 attempts per step, HMC 8.17 s per step
  for the 16 configurations, 22 solves per configuration): a K = 4 step costs 8.17 + 8 × 0.246 =
  10.1 s (option 1) and 8.17 + 8 × 0.433 = 11.6 s (option 2), i.e. 1.24× and 1.42× the REX step,
  against 5.1-5.4× before. With the block action guess: 1.23× and 1.41×. With the compact MD, the
  gauge box and W_gauge from the defect plaquettes too: 8.17 + 8 × 0.201 = 9.8 s and 8.17 + 8 × 0.384
  = 11.2 s, 1.20× and 1.38×. Per configuration and step
  that is 24 block solves on the sub-lattice plus 3 or 9 Schur solves on top of the 22 HMC solves.
- Measured step ratio. The 16^4 pilot below (all on, without the block action guess) measured
  1.30× (option 1) and 1.47× (option 2): K = 4 steps of 23.1 and 26.4 s against K = 1 steps of 17.8
  and 18.0 s. Its two runs shared one A100, which slows the HMC 2.2× and the protocols 2.4-2.6×, so
  the ratio is a little above the estimate. The 8^4 pilot (same sharing) measured K = 4 / K = 1 =
  1.61× and 1.79× and K = 8 / K = 1 = 2.27× and 2.87× (options 1 and 2). There the HMC of 40
  configurations is cheap (2.2 s per step shared), and 16 attempts per step carry the protocols.

**Schur solves** (`--schur-difference`; `FermionOREX(schur_difference=True)`,
`FastSchurTwoFlavour(difference=True)`; off by default in the classes, the driver's default without
`--flow` since 12 December, "Defaults" below; commits
89713ff (code), 3be027b (tests), b493a39 (bench); jobs 66844139, 66844727 and 66845325).

The Schur solves before, per protocol replica, with all on (`fast_ddhmc`: φ = R(U_0)η in the
refresh, S = |R(U′)^{−1}φ|² in the action; v = η on P):

| solve | operator | source | where | option 1 | option 2 |
|---|---|---|---|---|---|
| refresh: y = D_Λ^{−1} D_∂Ω v | D_Λ | on Q, the sites of Λ next to the rest | sub-lattice (`--schur-lambda-sub`) | 1 | 1 per update |
| refresh: z = D_bl^{−1} D_∂ΩS y | D_rest (the block operator over the whole volume) | on P | whole lattice | 1 | 1 per update |
| action: x = D(U′)^{−1} D_∂Ω φ | D | on Q, guess y − z (`--schur-guess`) | whole lattice | 1 | 1 per update |

All three stop at `--schur-tol` (1e-6) relative to their own source, in mixed precision. At 16^4,
K = 4 that is 3 (option 1) or 9 (option 2) solves per replica, 96-101 iterations each, two thirds
of them on the whole lattice: 41 % (option 1) and 70 % (option 2) of an attempt.

The algebra. Between the refresh links U and the links U′ of the action, only links inside Λ move
(the active links). So D_rest and the cut hops are fixed, and δD = D(U′) − D(U) maps Λ to Λ.
x₀ = y − z solves D(U)x₀ = D_∂Ω φ exactly (the identity behind `--schur-guess`). z lives on the
rest, so D(U′)x₀ = D_∂Ω φ + δD y. Hence

  χ = R(U′)^{−1}φ = P(φ − D(U′)^{−1}D_∂Ω φ) = P(φ − x₀) + P D(U′)^{−1}δD y = η + P e,
  e = D(U′)^{−1} s,   s = δD y = −κ (H(U′) − H(U)) y,

using P y = 0 and P(φ + z) = η (with D = 1 − κH, s is −κ times the change of the hops of y). S(U′) =
|η + P e|² is the same number as the default path's for the same η. It is a rewriting, not another
estimator: same target, same draws, same works and decisions, up to the solver tolerance. A numpy
check on a small random operator agrees to 9e-15. What it saves:
- z and φ are never needed: the refresh is the D_Λ solve alone (on the sub-lattice).
- The action is still one full solve, but its source s sits on the sites of the moved links (the
  core of Λ). It starts from zero and stops at `--schur-tol` relative to |s|.
- A configuration with no moved link inside Λ has s = 0, so S = η†η exactly, with no solve. That
  happens when every block trajectory of an option-1 protocol was rejected, or after a rejected
  option-2 proposal. The action solves only the batch of moved configurations.
- The action compares U′ with U. A moved link outside Λ raises, because the identity needs those
  links fixed. The force raises too (the difference form is only for the Metropolis steps).

So option 1 does one D_Λ solve and at most one full solve per protocol (was: D_Λ, D_rest, full).
Option 2 does one D_Λ solve per update and one full solve per moved update (was: all three per
update).

Tests. All run on the CPU in complex128 SU(3), plus a CUDA class on 8^4.
- `test_fermions_orex_difference` (7 tests), on the sub-lattice set-ups of
  `test_fermions_orex_sublattice`:
  - With the same η and draws, S(U) at the refresh links is η†η bitwise, with no solve.
  - Moves of the active links, of every link inside Λ and of part of the batch reproduce the
    default S to < 1e-8 relative, in double, in mixed precision and with the loop kernel. Each
    action costs one solve.
  - A move of a cut or rest link raises, and the force raises.
  - Option-1 and option-2 protocols (sub and full block lattice) give the default works and
    decisions with fewer solves.
  - The driver, for options 1 and 2, gives works within 1e-8 and identical decisions.
- The `*DifferenceTest` classes of `test_fermions_orex` (9 tests) rerun the exactness tests with
  the option on:
  - option 2 with every update accepted against the option-1 path;
  - the dense W_Schur;
  - Jarzynski ⟨e^−W⟩ against the dense determinant ratio;
  - the option-2 Schur step with mutants, and its acceptance statistics;
  - the sampled distribution against the exact one.
- Job 66844139 ran these with the units orex, orex_sublattice, ddhmc_fast, defect_block,
  orex_compact and neorex: TOTAL ran 131, fail 0, err 0, skip 1.

Bench. `MODE=bench8` / `bench16` with the batches, seeds and settings of "All together". 5
repetitions after one warm-up, 10 for the 8^4 K = 8 lines (job 66845325). "All on" is the line "+
W_gauge from the defect plaquettes" of the table above. Columns:
- s per attempt: for "all on", then for the difference form at `--schur-tol` 1e-6 and 1e-5, with
  the speed-up against "all on" in square brackets;
- Schur part: s per attempt for the three states;
- whole-lattice Schur solves per replica: all on → difference;
- Schur CG iterations per protocol batch: iterations of the batched solves, for the three states.

| lattice, option, K | all on | difference, 1e-6 | difference, 1e-5 | Schur part | whole-lattice Schur solves / replica | Schur CG iterations / batch |
|---|---|---|---|---|---|---|
| 8^4, 1, 4 | 0.0366(6) | 0.0349(4) [1.05] | – | 0.0072 / 0.0051 / – | 2 → 1.00 | 182 / 141 / – |
| 8^4, 1, 8 | 0.0776(4) | 0.0759(5) [1.02] | 0.0757(2) [1.03] | 0.0071 / 0.0052 / 0.0046 | 2 → 1.00 | 184 / 141 / 117 |
| 8^4, 2, 4 | 0.0504(9) | 0.0444(5) [1.13] | – | 0.0204 / 0.0147 / – | 6 → 2.95 | 526 / 403 / – |
| 8^4, 2, 8 | 0.1182(14) | 0.1046(7) [1.13] | 0.1031(5) [1.15] | 0.0479 / 0.0345 / 0.0329 | 14 → 6.93 | 1237 / 944 / 845 |
| 16^4, 1, 4 | 0.1983(56) | 0.1714(15) [1.16] | 0.1561(74) [1.27] | 0.0850 / 0.0576 / 0.0423 | 2 → 0.99 | 290 / 219 / 153 |
| 16^4, 1, 8 | 0.3461(15) | 0.3241(3) [1.07] | 0.3153(2) [1.10] | 0.0803 / 0.0578 / 0.0502 | 2 → 1.00 | 275 / 221 / 174 |
| 16^4, 2, 4 | 0.3810(96) | 0.2689(93) [1.42] | 0.2152(73) [1.77] | 0.2674 / 0.1555 / 0.1021 | 6 → 2.59 | 908 / 645 / 415 |
| 16^4, 2, 8 | 0.8851(120) | 0.6316(69) [1.40] | 0.5163(120) [1.71] | 0.6188 / 0.3651 / 0.2476 | 14 → 6.09 | 2110 / 1512 / 990 |

- At 1e-10: 16^4 option 1, K = 4 goes from 0.2491(46) to 0.1949(78), and option 2, K = 8 from
  1.2216(78) to 0.7776(294). 8^4 job 66844139, K = 8, at 1e-6: 0.0762(5) → 0.0745(4) (option 1)
  and 0.1177(25) → 0.1036(6) (option 2).
- The gain is in the Schur part only: the block part is unchanged to 1 %. It is largest for option
  2, which refreshes at every update, and at 16^4, where the solves dominate.
- A protocol batch does 2 solves instead of 3 (option 1). Their mean iteration count is higher,
  110 against 97 at 16^4, option 1, K = 4: e starts from zero instead of the guess, and stops
  relative to |s|.
- An O-REX step at 16^4 with the difference form at 1e-5 (HMC 8.17 s + 8 attempts, as above):
  9.4 s (option 1) and 9.9 s (option 2), 1.15× and 1.21× the REX step, against 1.20× and 1.38×.
- What remains of an attempt at 16^4, K = 4: the Schur part is 27 % (option 1) and 47 % (option
  2). The block updates, 0.113 s, are now the larger part in both.

Exactness on the bench (`vs_reference` of the bench, the same configurations and draws):
- Decisions: every block, Schur and swap decision is that of the reference in every cell. The
  cells hold 160 (8^4, job 66844139), 320 (8^4, job 66845325) and 80 (16^4) protocol replicas.
- Option 2: W_pair holds no Schur term and is identical. Its Schur steps (2240 in the 8^4 K = 8
  cell) take the same decisions at 1e-6, 1e-5 and 1e-4. For comparison, the default path at 1e-5
  changed two of 2240 in the tolerance scan above.
- Option 1: the works W against all on at `--schur-tol` 1e-10 (max |ΔW|; † = against the
  difference form at 1e-10, which is itself within 1.2e-7 of all on at 1e-10):

  | lattice, K | all on, 1e-6 | difference, 1e-6 | difference, 1e-5 | difference, 1e-4 | difference, 1e-10 |
  |---|---|---|---|---|---|
  | 8^4, 4 | 5.3e-4 | 1.1e-5 | – | – | 4.2e-8 |
  | 8^4, 8 | 3.8e-4 | 7.6e-6 | 4.7e-5 | 1.1e-3 | 6.7e-8 |
  | 16^4, 4 | 7.6e-4 | 5.2e-5 | 3.6e-4 † | – | 6.9e-8 |
  | 16^4, 8 | 7.3e-4 | 3.5e-5 | 5.4e-4 † | – | 1.2e-7 |

  At 1e-10 the two paths agree to 1e-7: the same number, as the algebra says. At equal tolerance
  the difference form is 15-50× more accurate. Its solve stops relative to |s|, the change of the
  hops on the core, not to the whole source D_∂Ω φ. Its larger part, η†η, has no solver error.
- **Recommended: `--schur-difference --schur-tol 1e-5`** (the driver's default since 12 December). Its error is at or below that of all on
  at 1e-6, and no decision changed. At 1e-4 the error (1.1e-3) is above the default's: not
  recommended.
- Bench note. Job 66844727 ran out of device memory at 16^4, option 2, K = 4 after 12 cells (61
  GiB allocated). The finished runs stayed alive through reference cycles (the Schur term holds a
  bound method of the run) until the cyclic GC ran. The bench now calls `gc.collect` after every
  cell and prints the memory: 4.8-6.3 GiB held after a 16^4 cell, 0.01 GiB after the collect (job
  66845325, which reran that line: all on 0.3810(96), against 0.3819(97) in job 66844727).

Discarded, with the reason:
- A low-rank (Woodbury) update in the moved links. δD has rank up to 3072 at 16^4 (the 4^4 core ×
  12 components), so it costs as many solves.
- A dense T = P D_rest^{−1} D_∂ΩS on Q, reused over the protocol: 70848 columns per configuration
  at 16^4.
- The Λ-side Schur complement (det R as a determinant on Q). Applying it needs a D_rest solve, and
  its inverse is still a full solve: no gain.
- Swapping the roles of U_0 and U_end (φ drawn at the end): an estimator of the inverse ratio, not
  the same one. Exactness would need its own proof, for the same cost.
- Reuse between replicas and attempts within a step. After the difference form no
  D_rest-only solve is left to share, and each replica's Λ links differ.
- Deflation of D(U′) for the e solve, a Schwarz-preconditioned outer solver (flexible Krylov, a
  covering by blocks) and a local guess e₀ = D_Λ(U′)^{−1}s. None was tried. The memory of
  deflation is about 3.2 GB for 32 modes × 16 replicas at 16^4. The other two are projects of their
  own, and the local guess is estimated at ≤ 5 % of an attempt at 16^4.
- Mixed precision is already on. A decision-aware stopping rule would need a rigorous bound on
  ‖D^{−1}‖, and option 1 has no decision to stop on: W_Schur enters the swap as a number. The
  dead ends `iter12_c3` and `rucg` were not repeated.
- With NEO-REX the option is passed through but untested. The layer moves active links, and a
  move outside Λ would raise.

**Defaults** (12 December 2026; `main_orex_fermions.py` module doc, "Defaults"). Without options the
driver runs the attempt of "All together" with the block action guess, the compact MD, the gauge box,
W_gauge from the defect plaquettes and the difference form of the Schur solves, and the HMC with the
defaults of plain Wilson HMC (§5b "Defaults"; this driver has no `--cg-kernel` or `--solver`). Each
option given wins; `--reference` restores the defaults of before for every option not given; the
sub-lattice options follow `--orex-block-lattice`, and an explicit `--schur-guess` keeps the LOREX
Schur options. The compiled kernels are a default only on a CUDA device where they load (one log
line otherwise). The driver has no `--resume`. Job scripts pass `--reference` (`PHYS` of
`job/debug_orex_fermions.sh`), so their modes keep their meaning; `MODE=defaults8` is the GPU check.

| option | before | now | way back | validated |
|---|---|---|---|---|
| HMC: `--fast --precision mixed --force-guess zero --force-tol 1e-5 --kernel cuda --md-kernels all` | reference | fast | `--no-fast` etc. (§5b) | §5b "Defaults"; the full ladders (jobs 66473261, 66479249, 66483866, 66483868) |
| `--orex-kernel`, `--orex-precision` | off, double | cuda, mixed | `--orex-kernel off`, `--orex-precision double` | the pilots (jobs 66388884, 66391235) and every run since |
| `--orex-block-lattice` | full | sub | `--orex-block-lattice full` | "Block updates on a sub-lattice" (jobs 66433130, 66433728/30) |
| `--orex-md-kernels` | none | all (sub, `--orex-kernel cuda`) | `--orex-md-kernels none` | "The rest of the attempt"; "All together" (job 66438945) |
| `--schur-lambda-sub` | off | on (sub) | `--no-schur-lambda-sub` | job 66438945 |
| `--block-force-tol` | `--block-tol` | 1e-6 | `--block-force-tol` = `--block-tol` | knee (job 66437036) |
| `--block-action-guess` | off | on | `--no-block-action-guess` | job 66441945 |
| `--orex-compact-md`, `--orex-gauge-box` | off | on (sub) | `--no-orex-compact-md`, `--no-orex-gauge-box` | jobs 66454721/22 |
| `--wgauge-defect-plaquettes` | off | on | `--no-wgauge-defect-plaquettes` | jobs 66454721/22 |
| `--schur-difference`, `--schur-tol` | off, 1e-10 | on, 1e-5 (without `--flow`) | `--no-schur-difference`, `--schur-tol` | "Schur solves" (jobs 66844139, 66844727, 66845325); the 16^4 pilot below (job 66880239) |
| `--schur-guess`, `--schur-tol` (with `--flow`, or without the difference form) | off, 1e-10 | on, 1e-6 | `--no-schur-guess`, `--schur-tol` | job 66438945; knee (job 66437036) |

**Validation run of the difference form** (12 December 2026; job 66880239, `MODE=valdef16` of
`job/debug_orex_fermions.sh`, commit ca47109; outputs
`ferm_wt/valdef_e/output/orex_fermions/valdef16_66880239/`, with the `analysis/orex_fermions` outputs).
- Setup. The 16^4 pilots o16 and o16b ("16^4 test" below; seeds 16400 and 16401; the same start,
  ladder and settings) were rerun on the current head in two ways:
  - with the driver defaults, d16 and d16b: no `--reference`, no Schur or solver flags;
  - with their own LOREX flags and `--reference`, l16 and l16b, on the other two GPUs.
- Each run had 27.5 min: 139 steps for d, 136 for l, against 136 and 137 for the pilots.
- run_meta.json of d16 and d16b: `schur_difference` true, `schur_tol` 1e-5, `schur_guess` false;
  "defaults" set fast.
- l16 and l16b reproduce o16 and o16b bitwise (works, decisions and configurations through step
  135). The commits since the pilots leave the LOREX path unchanged.
- d16 and d16b against the pilots, steps 0-135:
  - Every swap decision (2 seeds × 2 ladders × 612-617 attempts, therm included) and every block
    decision is the pilots'. The configurations stay identical (max |ΔP| 0, max |ΔW_gauge| 0).
    No decision differs, so there is no first one to report.
  - Only W_Schur differs (2 × 2088 replica works at K > 1). Per replica: rms 5.4-5.7e-4, median
    3.0-3.8e-4, max 3.2e-3 (d16) and 2.4e-3 (d16b), kurtosis 4. For W_pair: rms 7.8-8.0e-4, max 3.6e-3.
  - The mean ΔW per K is within 1.4σ of 0 (|mean| ≤ 2.8e-5, sem 2.1e-5). Var W_Schur changes by a
    factor 1.0000-1.0004.
  - These are differences of two inexact paths, LOREX at 1e-6 and the difference form at 1e-5. On
    the bench (80 replicas) the maxima against 1e-10 were 7.6e-4 and 3.6e-4.
  - The paired W_pair predicts 0.42 flipped decisions over the 2088 attempts.
- Acceptance, Var W_Schur and Jarzynski equal the pilots' on the common steps. With d's three
  extra steps, cut 40, at K = 4 / 8 / 16:
  - A: 0.522(30) / 0.667(28) / 0.739(20) (d16) and 0.557(23) / 0.681(42) / 0.712(39) (d16b).
  - Var W_Schur: 0.0216(15) / 0.0275(24) / 0.0305(25) and 0.0266(20) / 0.0283(23) / 0.0309(27).
  - ⟨e^{−W_pair}⟩ over all edges and K (8 time blocks per ladder): 1.017(40) and 1.038(35); the
    pilots give 1.022(41) and 1.038(36).
- c = 1 plaquette minus 0.564898(37): d16 +27(115)e-6, d16b −53(102)e-6, pooled −18(81)e-6. The
  pilots pool to −24(80)e-6.
- Cost, cut 40, in s per attempt (wall / protocol / Schur part), d16 against o16:

  | K | d16 | o16 |
  |---|---|---|
  | 4 | 1.037 / 0.248 / 0.051 | 1.073 / 0.281 / 0.084 |
  | 8 | 1.303 / 0.511 / 0.049 | 1.340 / 0.548 / 0.086 |
  | 16 | 1.828 / 1.036 / 0.050 | 1.865 / 1.073 / 0.086 |

  - l16, in the same job, is within 0.5 % of o16.
  - The Schur part is 1.65-1.75× faster: CG iterations per step go from 277 to 175, and the
    batched solves from 3 to 2.
  - Speed-up at K = 4 / 8 / 16: 1.13× / 1.07× / 1.04× per protocol and 1.03× / 1.03× / 1.02× per
    step. The HMC, 7.13 s per step, is unchanged.
- **Against the expected 1.27×: not reached.**
  - The bench (`bench16`) ran the pilot16 settings: 10^4 block, margin 4, 8 chains. There the Schur
    part was 43 % of a 0.198 s attempt.
  - Here the block is 12^4 at margin 5. The block updates take 0.197 s per attempt, and the Schur
    part is 30 % of the protocol.
  - The saving per attempt, 0.033-0.037 s, matches the bench's (0.043 at K = 4, 0.030 at K = 8).
- Statistical power: this is a paired exactness check.
  - No decision differs, so A, Var W_gauge, the plaquette and the Jarzynski ratio are the pilots'
    numbers and test nothing new.
  - The test is the size of ΔW: unbiased to 3e-5, against σ(W_pair) ≈ 0.7-1.2.
  - 0 of 2088 decisions differ, with 0.42 expected; this count has little power by itself.

With `--flow` the difference form stays off (untested with NEO-REX, above). `--orex-block-draws block` stays opt-in (another random stream).

**Pilots with all on** (job 66440290 at 8^4, job 66438946 at 16^4). Setup:
- `MODE=pilot8` / `pilot16` with `BLOCK_LATTICE=sub` and the all-on options in `OREX_EXTRA`, without
  the block action guess.
- The settings, seeds and start configurations of the pilots above. Both options ran on one A100
  (`GPU_B=0`), 27.7 minutes each.
- Measured steps: 469 (option 1) and 408 (option 2) at 8^4, 73 and 67 at 16^4.

Acceptance pooled over the pairs, with the error from the spread of the 8 ladder means. In brackets:
the number of swap attempts behind each value. The pilots above had 248-272 attempts per pair and K
at 8^4 (992-1088 pooled over the four pairs), and 216 (option 1) and 208 (option 2) per K at 16^4.

| lattice, option | K = 1 | K = 2 | K = 4 | K = 8 |
|---|---|---|---|---|
| 8^4, 1, all on | 0.408(16) [1888] | 0.450(9) [1872] | 0.508(15) [1856] | 0.514(5) [1888] |
| 8^4, 1, pilot above (full) | 0.394(7) | 0.432(15) | 0.490(14) | 0.520(12) |
| 8^4, 2, all on | 0.404(12) [1632] | 0.440(11) [1632] | 0.518(10) [1632] | 0.570(9) [1632] |
| 8^4, 2, pilot above (full) | 0.401(17) | 0.420(13) | 0.524(12) | 0.566(14) |
| 16^4, 1, all on | 0.365(31) [296] | – | 0.514(25) [288] | – |
| 16^4, 1, pilot above (full) | 0.366(29) [216] | – | 0.505(30) [216] | – |
| 16^4, 2, all on | 0.335(15) [272] | – | 0.527(16) [264] | – |
| 16^4, 2, pilot above (full) | 0.356(28) [208] | – | 0.529(42) [208] | – |

- Every difference is within 1.2σ. These runs agree with the earlier pilots in distribution, not
  step by step: the tolerances differ, so their decisions part at some point. They share the seeds
  and the start, so they are not independent of the earlier pilots either.
- Block HMC acceptance: 0.984-0.993 at 8^4 (before 0.985-0.99), 0.880 and 0.878 at 16^4 (before
  0.876(11) and 0.874(9)).
- Option-2 Schur acceptance: 0.873 at 16^4 (before 0.880(8)), 0.88-0.91 per pair at 8^4.
- Var W_Schur at 16^4, option 1, K = 4: 0.092 (before 0.098(9)).
- Plaquette at the periodic rung, 8^4: 0.56596(11) (option 1) and 0.56609(9) (option 2), against
  0.566053(54) for plain HMC. The errors are the per-rung Gamma errors of `run_meta.json`.
- At 16^4 the per-rung plaquettes are 0.56498(5) and 0.56495(5) for option 1, against the
  thermalisation reference 0.564978(32). For option 2 they are 0.56477(5) and 0.56484(6): lower
  again, as in the earlier option-2 pilot (0.564779(111)). That run is not independent (same seed
  and start), and these Gamma errors are known to be too small here (see the pilot above). So the
  gap is not resolved.
  - Note: the reference was later revised to 0.564898(37) (trajectories 150-503), and the gap was
    closed as a fluctuation (the items on the c = 1 plaquette under "Full ladder from c = 0 to 1"
    below).

**Full ladder from c = 0 to 1** (8^4: jobs 66473261 and 66479249; 16^4: jobs 66483866 and
66483868; `MODE=ladder bash job/debug_orex_fermions.sh`, four runs per job, one per A100).

The pilots above used the top rungs only. Here every run has the whole optimal ladder, with c = 0
(the defect cut open) at the bottom. Settings common to all runs:
- Ladder (8^4, and 16^4 at L_d = 2): the optimal L_d = 2 ladder of job 65398036, 10 rungs, c = 0,
  0.155, 0.290, 0.412, 0.521, 0.620, 0.712, 0.803, 0.899, 1. It has Λ = 10.869(60) and a
  predicted plain-REX acceptance of 0.393 per edge. "Edge k" is the pair of rungs (c_k, c_k+1).
- Swaps and labels: DEO swaps (`--swap-parity alternating`, one parity per step) and periodic
  translation of the c = 1 replica after the swaps. Labels are slot-major (`--start-repeat`).
- HMC: τ = 1, 4 gauge substeps, force solves at 1e-5 (`--force-tol`, doc/fermions_solver_profile.md
  9.8). `--cg-kernel` and `--solver` are flags of `main_hmc.py` only; the O-REX driver does not
  take them, so its HMC runs with its default kernel and CG.
- Protocols: block updates with τ = 1, 3 Omelyan steps and 4 gauge substeps, with every exact
  option of "All together" (`LOREX` in the script). K = 1 is plain REX.
- Thermalisation: the driver first runs 40 plain REX steps at 8^4 (20 at 16^4), then fixed K until
  the deadline.
- Errors: acceptances and means from the spread of the ladder means; variances from a
  delete-one-ladder jackknife. Works are per replica (average of the two directions);
  W_pair = W_up + W_down.
- Analysis: numpy only (`scal_analysis.py`, not in the repository; the formulas are the ones
  above). It cuts the first 100 steps at 8^4.

*8^4, L_d = 2.* The 8^4 physics of the pilot: time slice 4, corner 3, 8 Omelyan steps. Each run
has 8 ladders (80 configurations). Starts:
- job 66473261: the 16 chains of `plaquette_8x8_fermions/fast/a` at trajectory 1900, reused
  cyclically; seeds 8101-8104;
- job 66479249: `fast/b`; seeds 8201-8204.

Blocks: 6^4 at margin 3 has 32 active links (the 8 defect links among them, 32 of the 104
c-dependent links). 6^4 at margin 2 has 768 active links, which hold all 104 c-dependent links.

| run | option, K | block | measured steps | s / step | HMC s | protocol s (block, Schur) | Schur / block replica-solves per step |
|---|---|---|---|---|---|---|---|
| a | 1, K = 1 (plain REX) | – | 943 | 1.575 | 1.575 | 0 | 0 / 0 |
| b | 1, K = 4 | margin 3 | 640 | 2.263 | 1.557 | 0.706 (0.531, 0.171) | 216 / 1728 |
| c | 1, K = 8 | margin 3 | 468 | 2.990 | 1.568 | 1.422 (1.244, 0.171) | 216 / 4032 |
| d | 2, K = 4 | margin 3 | 549 | 2.601 | 1.556 | 1.044 (0.529, 0.511) | 648 / 1728 |
| e | 2, K = 4 | margin 2 | 530 | 2.694 | 1.572 | 1.122 (0.575, 0.542) | 648 / 1728 |
| f | 2, K = 8 | margin 2 | 320 | 4.157 | 1.558 | 2.599 (1.340, 1.250) | 1512 / 4032 |

Notes on the cost table:
- Measured steps are those after the cut.
- An HMC trajectory costs 18 solves per configuration (about 1530 CG iterations per step for the
  batch). The HMC acceptance is 0.912-0.915.
- A step has 36 swap attempts (4.5 pairs per ladder).

Swap acceptance per edge:

| edge c_k → c_k+1 | a: REX | b: o1 K4 | c: o1 K8 | d: o2 K4 | e: o2 K4 m2 | f: o2 K8 m2 |
|---|---|---|---|---|---|---|
| 0.000 → 0.155 | 0.4007(37) | 0.615(11) | 0.693(13) | 0.6105(92) | 0.4651(92) | 0.505(16) |
| 0.155 → 0.290 | 0.3909(68) | 0.5926(71) | 0.6640(71) | 0.594(14) | 0.467(12) | 0.500(11) |
| 0.290 → 0.412 | 0.3893(71) | 0.564(16) | 0.6074(89) | 0.552(11) | 0.454(12) | 0.498(18) |
| 0.412 → 0.521 | 0.382(12) | 0.534(13) | 0.583(14) | 0.5242(88) | 0.419(11) | 0.4781(73) |
| 0.521 → 0.620 | 0.387(12) | 0.5336(83) | 0.563(15) | 0.541(11) | 0.4637(97) | 0.498(16) |
| 0.620 → 0.712 | 0.3694(69) | 0.5031(89) | 0.557(16) | 0.4973(86) | 0.425(12) | 0.462(13) |
| 0.712 → 0.803 | 0.3861(67) | 0.4859(39) | 0.549(15) | 0.5009(94) | 0.4000(84) | 0.467(12) |
| 0.803 → 0.899 | 0.3787(69) | 0.4918(77) | 0.5390(79) | 0.503(10) | 0.431(12) | 0.467(12) |
| 0.899 → 1.000 | 0.393(10) | 0.488(11) | 0.537(15) | 0.5064(48) | 0.440(12) | 0.477(12) |
| mean | 0.3863(31) | 0.5343(39) | 0.5881(33) | 0.5366(25) | 0.4405(24) | 0.4836(48) |
| attempts per edge | 3768-3776 | 2560 | 1872 | 2192-2200 | 2120 | 1280 |

W_gauge per replica, mean / variance:

| edge | a | b | c | d | e | f |
|---|---|---|---|---|---|---|
| 0 | 0.723(12) / 1.458(21) | 0.2285(99) / 0.4791(77) | 0.133(10) / 0.2549(34) | 0.268(10) / 0.5574(61) | 0.560(25) / 1.121(18) | 0.456(21) / 0.906(22) |
| 1 | 0.7356(85) / 1.410(20) | 0.2477(78) / 0.5133(88) | 0.1574(81) / 0.2963(68) | 0.289(14) / 0.601(11) | 0.543(18) / 1.1380(85) | 0.470(17) / 0.905(28) |
| 2 | 0.746(16) / 1.492(21) | 0.303(21) / 0.615(11) | 0.210(11) / 0.3872(66) | 0.330(11) / 0.670(15) | 0.593(21) / 1.218(37) | 0.469(30) / 1.018(38) |
| 3 | 0.745(16) / 1.531(14) | 0.345(10) / 0.702(17) | 0.245(16) / 0.4983(95) | 0.399(15) / 0.749(13) | 0.630(19) / 1.227(24) | 0.494(15) / 1.049(23) |
| 4 | 0.763(19) / 1.497(33) | 0.3591(72) / 0.755(20) | 0.297(15) / 0.576(13) | 0.385(14) / 0.784(15) | 0.572(16) / 1.245(30) | 0.485(23) / 1.043(37) |
| 5 | 0.766(16) / 1.4599(100) | 0.424(15) / 0.813(14) | 0.304(16) / 0.650(13) | 0.452(14) / 0.825(21) | 0.6222(69) / 1.212(26) | 0.566(21) / 1.108(25) |
| 6 | 0.761(13) / 1.455(14) | 0.417(11) / 0.848(20) | 0.346(20) / 0.682(21) | 0.445(18) / 0.897(13) | 0.680(17) / 1.265(38) | 0.532(17) / 1.079(28) |
| 7 | 0.763(15) / 1.487(29) | 0.439(12) / 0.902(20) | 0.348(15) / 0.712(15) | 0.458(18) / 0.940(25) | 0.630(22) / 1.262(20) | 0.561(25) / 1.103(38) |
| 8 | 0.725(15) / 1.488(20) | 0.444(14) / 0.909(10) | 0.343(16) / 0.704(12) | 0.444(18) / 0.936(23) | 0.636(22) / 1.285(23) | 0.528(14) / 1.116(41) |

Var W_pair per edge:

| edge | a | b | c | d | e | f |
|---|---|---|---|---|---|---|
| 0 | 2.894(63) | 1.084(33) | 0.636(17) | 1.084(32) | 2.224(84) | 1.852(57) |
| 1 | 2.866(52) | 1.218(35) | 0.747(20) | 1.200(38) | 2.319(66) | 1.763(40) |
| 2 | 3.008(71) | 1.425(46) | 0.914(20) | 1.314(43) | 2.456(81) | 2.00(11) |
| 3 | 2.968(60) | 1.535(44) | 1.128(32) | 1.492(38) | 2.465(67) | 2.003(57) |
| 4 | 3.045(79) | 1.706(31) | 1.327(60) | 1.646(42) | 2.498(80) | 2.10(10) |
| 5 | 2.907(66) | 1.758(60) | 1.468(52) | 1.647(56) | 2.352(59) | 2.152(87) |
| 6 | 2.882(50) | 1.846(60) | 1.505(48) | 1.819(45) | 2.524(72) | 2.198(79) |
| 7 | 2.887(73) | 1.950(67) | 1.558(61) | 1.964(74) | 2.529(60) | 2.275(74) |
| 8 | 2.936(76) | 1.856(41) | 1.585(52) | 1.849(63) | 2.534(78) | 2.29(10) |
| Λ = Σ_k √(Var_k / 2) | 10.90 | 8.01 | 6.91 | 7.91 | 9.93 | 9.15 |

The Schur part and the block, per edge 0 → 8:
- W_Schur per replica (option 1), mean / variance:
  - b: 0.0393(35) / 0.0694(14), 0.0407(34) / 0.0734(12), 0.0358(39) / 0.0719(9), 0.0476(45) /
    0.0746(18), 0.0332(29) / 0.0764(15), 0.0326(30) / 0.0723(16), 0.0359(35) / 0.0677(6),
    0.0320(42) / 0.0680(18), 0.0311(26) / 0.0620(22);
  - c: 0.0317(52) / 0.0712(11), 0.0318(44) / 0.0727(23), 0.0387(37) / 0.0770(25), 0.0342(35) /
    0.0699(17), 0.0413(27) / 0.0726(20), 0.0345(40) / 0.0697(20), 0.0337(54) / 0.0684(9),
    0.0330(38) / 0.0648(19), 0.0225(36) / 0.0604(22).
- Option-2 Schur acceptance per update:
  - d: 0.900(3), 0.893(2), 0.895(4), 0.893(3), 0.899(3), 0.894(1), 0.897(3), 0.895(3), 0.900(2);
  - e: 0.237(3), 0.244(3), 0.235(6), 0.237(3), 0.233(6), 0.231(3), 0.232(3), 0.238(2), 0.236(3);
  - f: 0.241(5), 0.237(2), 0.238(4), 0.235(2), 0.238(3), 0.233(4), 0.236(5), 0.238(3), 0.231(3).
- Block HMC acceptance: 0.987-0.990 at margin 3 (b, c, d) and 0.900-0.914 at margin 2 (e, f). It
  is flat in c.

Plaquette at the periodic rung (c = 1), error from the ladder means, against 0.566053(54) for plain
HMC (§5b):

| a | b | c | d | e | f | g | h |
|---|---|---|---|---|---|---|---|
| 0.565919(118) | 0.565908(94) | 0.566060(84) | 0.565875(152) | 0.566128(50) | 0.565884(132) | 0.565984(114) | 0.566177(111) |

All eight are within 1.3σ of the reference. Their weighted mean is 0.566045(32), −0.1σ, with χ² =
10.5 for 7 degrees of freedom. (Runs g and h are the reduced ladder below.)

What the 8^4 full ladder shows:
- The driver behaves on the whole ladder. There are no failures at c = 0, with the translation, or
  with the labels. Every edge gets its share of attempts. The plaquette at c = 1 is right.
- Plain REX is flat, as the ladder was built: 0.369-0.401 per edge, mean 0.386(3) against 0.393
  predicted. Var W_pair is 2.87-3.05 on every edge.
- Near c = 0, O-REX gains much more than at the top. At K = 8 (option 1, run c), Var W_gauge
  falls from 1.46 to 0.25 on the bottom edge (×5.7), against 1.49 to 0.70 on the top edge (×2.1).
  The acceptance is 0.69 at the bottom and 0.54 at the top. Options 1 and 2 at K = 4 show the same
  shape (0.61 → 0.49-0.51).
  - A plausible reason, not tested: at small c the fluctuation of S_D sits on the defect links,
    which are among the 32 active links. At large c it spreads to the c-dependent links outside
    the 2^4 core.
  - The Schur noise (0.060-0.077), the option-2 Schur acceptance (0.89-0.90) and the block
    acceptance (0.99) are flat in c. Only the top edge has a slightly smaller Var W_Schur
    (0.060-0.062).
- On the top four edges these runs reproduce the pilots:

  | | K = 1 | o1 K = 4 | o2 K = 4 | o1 K = 8 |
  |---|---|---|---|---|
  | full ladder | 0.383 | 0.490 | 0.500 | 0.547 |
  | 8^4 pilots (full / all on) | 0.394(7) / 0.408(16) | 0.490(14) / 0.508(15) | 0.524(12) / 0.518(10) | 0.520(12) / 0.514(5) |

  o1 K = 8 differs by 2-4σ in acceptance, but its works agree with the pilot: Var W_pair
  1.43-1.56 against 1.52(6), Var W_gauge 0.65-0.71 against 0.70(2), and Var W_Schur against
  0.066(2). So the difference is statistical.
- The works are Gaussian. erfc(√(Var W_pair / 2) / 2) matches the measured acceptance per edge
  within ±0.025, and ⟨W_pair⟩ ≈ Var W_pair / 2.
- Margin 2 (e, f) is worse than margin 3. Moving all 104 c-dependent links does not pay, because
  the Schur step rejects three updates in four (0.23-0.24 per update). The block then barely
  relaxes: Var W_gauge is 1.12-1.29 at K = 4 (0.56-0.94 at margin 3), and the acceptance is
  0.441(2) against 0.537(3). §5h predicted this: Var W_Schur 6.1-7.4 for this block on 8^4, and a
  first-update option-2 acceptance of 0.27-0.37.
- Gains at K = 8 over K = 4 (option 1): 0.588(3) against 0.534(4), for 1.32× the seconds per step.

*The reduced ladder.* The protocol works give each edge a length l_k = √(Var W_pair,k / 2), so
that acceptance = erfc(l / 2). Their cumulative sum Λ(c) defines an optimal ladder for the
protocol, exactly as Λ(c) = ∫√Var S_D dc does for plain REX.
- From run c, Λ_8 = 6.913. The predicted O-REX K = 8 acceptance for n rungs (with the Schur part
  held fixed per edge in brackets) is:
  - n = 6: 0.328 (0.350);
  - n = 7: 0.415 (0.432);
  - n = 8: 0.485.
- n = 7 is the smallest n at or above the plain-REX acceptance of the full ladder (0.386). The job
  builds the ladder itself (`LREDUCE`, `neoqcd.ladder.optimal_ladder`, PCHIP):
  c = 0, 0.285897, 0.480198, 0.624114, 0.747184, 0.869919, 1. It writes it to
  `ladder_reduced.json` in the job output.
- Two runs on it in job 66479249, 8 ladders each (56 configurations), start `fast/b`:

| edge c_k → c_k+1 | g: o1 K8, acceptance | g: W_gauge mean / var | g: W_Schur mean / var | h: REX, acceptance | h: predicted from a | h: W_gauge mean / var |
|---|---|---|---|---|---|---|
| 0.000 → 0.286 | 0.4432(95) | 0.561(9) / 1.048(13) | 0.030(4) / 0.0711(11) | 0.0902(40) | 0.095 | 2.783(26) / 5.341(59) |
| 0.286 → 0.480 | 0.4312(81) | 0.590(11) / 1.130(22) | 0.041(3) / 0.0716(10) | 0.1473(61) | 0.151 | 2.021(31) / 3.899(25) |
| 0.480 → 0.624 | 0.4377(89) | 0.566(14) / 1.186(33) | 0.035(6) / 0.0713(24) | 0.2049(38) | 0.216 | 1.572(21) / 3.146(35) |
| 0.624 → 0.747 | 0.426(16) | 0.583(26) / 1.171(20) | 0.037(4) / 0.0711(16) | 0.2500(55) | 0.255 | 1.333(16) / 2.680(34) |
| 0.747 → 0.870 | 0.4154(79) | 0.607(16) / 1.208(27) | 0.035(4) / 0.0666(18) | 0.2556(79) | 0.265 | 1.301(27) / 2.586(45) |
| 0.870 → 1.000 | 0.4443(64) | 0.585(17) / 1.221(24) | 0.028(3) / 0.0642(17) | 0.2800(82) | 0.266 | 1.231(24) / 2.591(10) |
| mean | 0.4329(21) | | | 0.2047(19) | 0.199 | |

Notes on the reduced-ladder table:
- Attempts: 2368-2376 per edge for g (593 measured steps) and 5168 for h (1292 steps).
- Seconds per step: g 2.458 (HMC 1.174, protocol 1.284: block 1.143, Schur 0.133); h 1.184.
- g has 144 Schur and 2688 block replica-solves per step, and block HMC acceptance 0.988-0.990.
- The column "predicted from a" is erfc(ΔΛ/2), with Λ(c) of plain REX from run a interpolated
  linearly to the new rungs.

What the reduced ladder shows:
- O-REX K = 8 on 7 rungs is flat (0.415-0.444) and accepts 0.433(2), above the 0.415 predicted
  and above the 0.386(3) of plain REX on the 10-rung ladder. So it saves 3 of the 10 replicas at
  equal or better acceptance. Six rungs would fall below (0.33-0.35 predicted).
- Plain REX on the same 7 rungs collapses where the protocol gained most. It accepts 0.09 on the
  bottom edge and 0.28 at the top, mean 0.205(2), as predicted edge by edge from run a.
- Cost: g takes 2.458 s per step for 8 ladders of 7 rungs, against 1.575 s for a with 8 ladders of
  10 rungs (×1.56). Its HMC part is 25 % cheaper, and the protocol adds 1.28 s. Whether this pays
  needs τ_int of a physical observable, which these runs do not measure.

Thermalisation at 8^4:
- S_D per rung reaches its plateau within the first 50 steps. After step 100, the difference
  between the second and first halves is within 2σ on most of the 74 rungs. The largest are 3.7σ
  (c, rung 8), 3.6σ (h, rung 1), 3.1σ (e, rung 4) and −3.0σ (d, rung 3).
- The plaquette per rung, second half minus first, has a few larger drifts than 8-ladder errors
  allow:
  - d, rungs 4-5: +3.9σ and +4.9σ;
  - e, rung 0: −4.3σ, −5.2(1.2)e-4.
- The plaquette over all rungs, in windows of 100 steps, has no common direction. d drifts up by
  about 2e-4; e, f and g (all from `fast/b`) drift down by 3-5e-4 over the run, about 2σ per
  window; a, b, c and h are flat. A slow plaquette mode, with τ comparable to the run, is the
  likely reason; it is not tested.
- The acceptances do not feel it. A cut of 250 steps changes no mean acceptance by more than 1σ,
  and leaves the c = 1 plaquettes within 1.9σ of the reference. So the cut is 100 steps.

*16^4.* The physics of the 16^4 pilot: defect at t = 0, x = 0, 10 Omelyan steps, HMC acceptance
0.78-0.80. Start: the 16 chains of the 16^4 thermalisation at trajectory 301, reused cyclically.
20 plain REX steps, then fixed K. Statistics:
- one ladder per run fits in a 28-minute job only at L_d = 3; at L_d = 2 there are two;
- the errors come from 4 (L_d = 2) or 6 (L_d = 3) consecutive time blocks per ladder
  (`--bins`). At 8^4 this gives the same errors as the ladder spread;
- cut: 40 steps (the 20 REX steps and 20 more). S_D per rung reaches its plateau within 10-20
  steps. A cut of 70 moves no mean acceptance by more than 0.5σ;
- seeds 16201-16204 (L_d = 2) and 16301-16304 (L_d = 3).

L_d = 2, the 10-rung ladder above (job 66483866). Block: 10^4 at margin 4, corner (11,12,12,12),
across the time boundary. It has 768 active links, all 104 c-dependent links among them;
sub-lattice 10^4, gauge box 6^4. 2 ladders (20 configurations).

| run | option, K | measured steps | s / step | HMC s | protocol s (block, Schur) | Schur / block replica-solves per step | block acc. | option-2 Schur acc. |
|---|---|---|---|---|---|---|---|---|
| a | 1, K = 1 (plain REX) | 190 | 7.13 | 7.13 | 0 | 0 / 0 | – | – |
| b | 1, K = 4 | 149 | 8.85 | 7.12 | 1.72 (0.98, 0.74) | 54 / 432 | 0.868-0.912 | – |
| c | 1, K = 8 | 127 | 10.18 | 7.13 | 3.05 (2.31, 0.74) | 54 / 1009 | 0.877-0.893 | – |
| d | 2, K = 4 | 123 | 10.47 | 7.13 | 3.34 (0.99, 2.35) | 162 / 432 | 0.875-0.903 | 0.881-0.908 |

An HMC trajectory costs 22 solves per configuration (about 1940 CG iterations per step for the
batch). A step has 9 swap attempts.

| edge c_k → c_k+1 | a: REX | b: o1 K4 | c: o1 K8 | d: o2 K4 | a: W_g mean / var | c: W_g mean / var | Var W_pair a / c |
|---|---|---|---|---|---|---|---|
| 0.000 → 0.155 | 0.362(50) | 0.560(47) | 0.633(28) | 0.702(38) | 0.765(62) / 1.41(12) | 0.152(29) / 0.265(21) | 2.50(32) / 0.691(86) |
| 0.155 → 0.290 | 0.405(46) | 0.589(33) | 0.706(43) | 0.671(38) | 0.653(86) / 1.42(10) | 0.127(47) / 0.272(32) | 2.90(33) / 0.779(55) |
| 0.290 → 0.412 | 0.373(26) | 0.593(40) | 0.586(46) | 0.532(46) | 0.743(51) / 1.617(72) | 0.144(36) / 0.292(34) | 3.48(39) / 0.874(73) |
| 0.412 → 0.521 | 0.401(30) | 0.533(51) | 0.507(29) | 0.494(36) | 0.772(94) / 1.55(13) | 0.216(10) / 0.323(42) | 3.39(29) / 0.83(11) |
| 0.521 → 0.620 | 0.417(42) | 0.533(31) | 0.586(42) | 0.585(70) | 0.683(55) / 1.387(88) | 0.186(39) / 0.392(49) | 3.02(26) / 0.967(94) |
| 0.620 → 0.712 | 0.401(29) | 0.594(42) | 0.611(22) | 0.509(62) | 0.761(54) / 1.308(58) | 0.212(20) / 0.412(44) | 3.17(15) / 1.11(11) |
| 0.712 → 0.803 | 0.389(28) | 0.488(50) | 0.570(42) | 0.541(27) | 0.776(99) / 1.64(16) | 0.230(32) / 0.510(27) | 2.71(15) / 1.45(15) |
| 0.803 → 0.899 | 0.331(33) | 0.512(36) | 0.524(29) | 0.514(64) | 0.809(77) / 1.358(57) | 0.278(26) / 0.449(46) | 2.68(26) / 0.942(90) |
| 0.899 → 1.000 | 0.432(67) | 0.507(22) | 0.609(75) | 0.486(34) | 0.72(10) / 1.276(64) | 0.266(43) / 0.539(40) | 2.43(23) / 1.19(14) |
| mean | 0.390(12) | 0.545(14) | 0.592(5) | 0.559(13) | | | Λ: 10.85 / 6.26 |
| attempts per edge | 190 | 148-150 | 126-128 | 122-124 | | | |

The other works of L_d = 2, per edge 0 → 8:
- b: Var W_gauge 0.459(31), 0.436(34), 0.551(53), 0.650(35), 0.809(95), 0.680(48), 0.753(49),
  0.82(11), 0.81(10); Var W_Schur 0.079-0.105; ⟨W_Schur⟩ 0.034-0.073 (±0.006-0.024); Λ 7.86.
- c: Var W_Schur 0.103-0.138; ⟨W_Schur⟩ 0.036-0.081 (±0.013-0.030).
- d: Var W_gauge 0.468(27), 0.616(63), 0.623(47), 0.637(53), 0.755(57), 0.725(42), 0.950(42),
  0.774(73), 0.95(10); Λ 7.48.

L_d = 3, the 14-rung optimal ladder of job 65398036 (`ladder3.json`: c = 0, 0.131, 0.248, 0.350,
0.441, 0.523, 0.596, 0.661, 0.720, 0.775, 0.828, 0.882, 0.938, 1; Λ = 18.998, predicted 0.301;
job 66483868). Block: 11^4 at margin 4. It has 2000 active links, all 297 c-dependent links among
them (108 plaquettes, 27 defect links); sub-lattice 12^4, gauge box 8^4. This was the first GPU
run of this block. 1 ladder (14 configurations).

| run | option, K | measured steps | s / step | HMC s | protocol s (block, Schur) | Schur / block replica-solves per step | block acc. | option-2 Schur acc. |
|---|---|---|---|---|---|---|---|---|
| a | 1, K = 1 (plain REX) | 283 | 5.08 | 5.08 | 0 | 0 / 0 | – | – |
| b | 1, K = 4 | 199 | 7.01 | 5.08 | 1.94 (1.38, 0.56) | 39 / 312 | 0.703-0.778 | – |
| c | 1, K = 8 | 153 | 8.91 | 5.08 | 3.82 (3.23, 0.59) | 39 / 728 | 0.712-0.772 | – |
| d | 2, K = 4 | 169 | 8.13 | 5.08 | 3.05 (1.38, 1.66) | 117 / 312 | 0.704-0.786 | 0.827-0.865 |

| edge c_k → c_k+1 | a: REX | b: o1 K4 | c: o1 K8 | d: o2 K4 | a: Var W_g | c: Var W_g | Var W_pair a / c |
|---|---|---|---|---|---|---|---|
| 0.000 → 0.131 | 0.316(52) | 0.411(49) | 0.557(38) | 0.483(43) | 2.34(16) | 0.344(53) | 3.65(29) / 1.286(96) |
| 0.131 → 0.248 | 0.377(46) | 0.494(55) | 0.501(49) | 0.488(39) | 2.05(12) | 0.532(36) | 4.27(26) / 1.51(19) |
| 0.248 → 0.350 | 0.388(35) | 0.452(54) | 0.624(22) | 0.448(87) | 1.94(17) | 0.381(30) | 4.66(65) / 1.37(20) |
| 0.350 → 0.441 | 0.327(37) | 0.587(38) | 0.510(50) | 0.548(40) | 2.24(23) | 0.544(75) | 5.20(76) / 1.56(27) |
| 0.441 → 0.523 | 0.284(58) | 0.449(37) | 0.532(53) | 0.446(25) | 2.37(41) | 0.569(55) | 4.75(66) / 1.49(27) |
| 0.523 → 0.596 | 0.271(56) | 0.423(64) | 0.550(33) | 0.464(58) | 2.21(16) | 0.659(83) | 4.53(61) / 1.87(32) |
| 0.596 → 0.661 | 0.360(30) | 0.346(72) | 0.491(79) | 0.400(54) | 2.26(18) | 0.81(13) | 4.57(45) / 2.21(23) |
| 0.661 → 0.720 | 0.292(36) | 0.399(93) | 0.509(70) | 0.488(85) | 2.38(16) | 0.785(91) | 5.12(47) / 1.98(28) |
| 0.720 → 0.775 | 0.322(51) | 0.331(39) | 0.482(53) | 0.398(60) | 2.14(18) | 0.89(10) | 4.44(57) / 2.20(25) |
| 0.775 → 0.828 | 0.283(41) | 0.414(74) | 0.459(60) | 0.357(74) | 2.10(13) | 0.756(75) | 4.71(17) / 2.19(36) |
| 0.828 → 0.882 | 0.303(45) | 0.362(52) | 0.312(35) | 0.320(42) | 2.31(20) | 0.681(69) | 4.87(36) / 1.52(16) |
| 0.882 → 0.938 | 0.261(54) | 0.496(45) | 0.501(64) | 0.381(54) | 1.80(21) | 0.824(84) | 3.50(42) / 2.04(32) |
| 0.938 → 1.000 | 0.304(49) | 0.351(69) | 0.391(47) | 0.460(67) | 2.18(23) | 0.90(12) | 4.39(57) / 2.89(37) |
| mean | 0.314(9) | 0.424(14) | 0.494(25) | 0.437(11) | | | Λ: 19.50 / 12.44 |
| attempts per edge | 141-142 | 99-100 | 76-77 | 84-85 | | | |

Var W_Schur at L_d = 3 is 0.14-0.22 for b and 0.16-0.33 for c. Λ is 14.31 for b and 14.09 for d.

Plaquette at c = 1 at 16^4, against the thermalisation reference 0.564978(32) (§5h, trajectories
150-300):

| | a: REX | b: o1 K4 | c: o1 K8 | d: o2 K4 |
|---|---|---|---|---|
| L_d = 2, cut 40 | 0.564951(81), −0.3σ | 0.564807(44), −3.2σ | 0.564804(49), −3.0σ | 0.564749(38), −4.6σ |
| L_d = 2, cut 70 | 0.564956(83), −0.2σ | 0.564800(95), −1.8σ | 0.564803(76), −2.1σ | 0.564766(86), −2.3σ |
| L_d = 3, cut 40 | 0.565120(62), +2.0σ | 0.564944(66), −0.5σ | 0.565165(192), +1.0σ | 0.564860(167), −0.7σ |

Note: the σ in this table are against the old reference 0.564978(32). The reference was later
revised to 0.564898(37) (trajectories 150-503), and the gap was closed as a fluctuation (the items
on the c = 1 plaquette just below).

What 16^4 shows:
- The 8^4 ladders carry over. Plain REX is flat within errors (χ² ≈ 5 for 8 degrees of freedom at
  L_d = 2, ≈ 12 for 12 at L_d = 3). Its mean acceptance is 0.390(12) at L_d = 2 (8^4: 0.386(3),
  predicted 0.393) and 0.314(9) at L_d = 3 (predicted 0.301). The plain-REX lengths give
  Λ = 10.85 and 19.50 (8^4 ladder: 10.87 and 19.00). So no re-optimisation was needed.
- O-REX gains as much at 16^4 as at 8^4 at L_d = 2: 0.545(14), 0.592(5) and 0.559(13) for o1 K4,
  o1 K8 and o2 K4. At 8^4 they were 0.534(4), 0.588(3) and 0.537(3). Here all 104 c-dependent
  links move, but the block HMC accepts only 0.87-0.91.
- At L_d = 3 the gain is smaller: 0.314 → 0.424 (o1 K4), 0.494 (o1 K8), 0.437 (o2 K4). The block
  HMC accepts only 0.70-0.79 with 2000 active links and 3 Omelyan steps. The Schur noise is about
  twice that of L_d = 2 (0.14-0.33 against 0.08-0.14), and the option-2 Schur acceptance is
  0.83-0.87. (The block HMC was tuned later: 5 Omelyan steps accept 0.95, "Block-HMC tuning and K
  scan (16^4, L_d = 3)" below.)
- Near c = 0 the 16^4 runs repeat the 8^4 picture at both L_d. With o1 K8, Var W_gauge on the
  bottom edge falls by ×5.3 (L_d = 2) and ×6.8 (L_d = 3) against plain REX, and on the top edge by
  ×2.4 for both. The Schur noise and the block and Schur acceptances are flat in c.
- Cost: the protocol is a smaller share of a step than at 8^4. At L_d = 2 it is 1.72-3.34 s of
  8.8-10.5 s (o1 K8: 30 %, against 48 % at 8^4). At L_d = 3 it is 1.9-3.8 s of 7.0-8.9 s.
- The c = 1 plaquette of the three O-REX runs at L_d = 2 is low against the table's reference
  (−3.0σ to −4.6σ at cut 40). This is not an O-REX bias: the reference is the cause. Checked by jobs
  66489415 (`MODE=plaq16`) and 66493447 (`MODE=plaq16b`) on 6 December; outputs are in
  `ferm_runs/scal_e/output/orex_fermions/plaq16_66489415/` and `plaq16b_66493447/`.
  - Plain HMC continued the same 16 chains from trajectory 301 for 202 trajectories, with the
    thermalisation settings. It gives 0.564838(47). That is 140(71)e-6 below the reference window
    (trajectories 150-300), a 2.0σ difference.
    - The reference's error of 32e-6 came from a Gamma window of 25 with τ_int = 3.5. With the 16
      chains as replicas, the Gamma method gives τ_int = 8.3 and an error of 53e-6 on the same
      window.
    - Over trajectories 150-503 the slope is −49(36)e-6 per 100 trajectories. So the data cannot
      tell a slow residual drift from a high fluctuation of the window.
    - Trajectories 150-503 together give 0.564898(37).
  - Against 0.564838(47), the three runs are at −0.3σ, −0.5σ and −1.1σ. All nine O-REX runs at
    16^4 give 0.564860(28), which is +0.4σ. They include both L_d = 2 and L_d = 3, since the c = 1
    theory is the same for both.
  - O-REX with every option off and with every option on, from the same start and seed, makes the
    same decisions over 25 steps. The plaquettes agree within 6e-8.
  - Three exactness checks hold within errors in all the new runs: ⟨e^{−W_pair}⟩ = 1 and
    ⟨W⟩ − Var W/2 = 0 on each edge, and the HMC ⟨e^{−ΔH}⟩ = 1.
  - Regions, with each plaquette counted at its base site: the block core (depth ≥ margin, 256
    sites), the rest of the block, and outside the block.
    - In 66489415, the O-REX − REX difference of core − outside was −10.0(3.0)e-4 over all rungs.
      The difference of margin − outside was −2.1(0.6)e-4.
    - Three predictions were written before 66493447:
      - A bias tied to the time boundary repeats the deficit at the defect's origin (t = 0, start
        subsets swapped) but not at t = 8, x = 8.
      - A bias elsewhere repeats it in both pairs.
      - A fluctuation repeats it in neither.
    - Core − outside came out at −6.0(2.8)e-4 for t = 0 and −4.4(2.9)e-4 for t = 8. On rungs 5-9,
      where the first job had the deficit, the values are −1.5(3.7) and −10.9(4.5).
    - Margin − outside came out at −0.4(0.6) and −1.4(0.6).
    - Neither pair repeats the deficit at 3σ, and t = 8 is no smaller than t = 0. So the
      time-boundary idea is out.
    - Together the two pairs give −5.2(2.0)e-4 for the core, a 2.6σ deficit.
    - At c = 1, core − outside must be 0. There the six runs give χ² = 12.2 for 6 values, so these
      errors are about 1.4× too small. Corrected, the core deficit is 1.8σ.
    - By the stated rule this is a fluctuation. A core shift of a few 1e-4 is not excluded.
  - Plain REX (K = 1) is high at c = 1. This was left open after the first two jobs; job 66512278
    (last sub-item) closed it as a fluctuation.
    - Five REX runs give 0.565063(40). That is +3.8σ against the continued HMC and +3.0σ against
      trajectories 150-503.
    - REX − O-REX is +203(49)e-6 (4.2σ) over all 14 runs, and +216(55)e-6 (3.9σ) at L_d = 2.
    - At L_d = 2 the two algorithms agree on rungs 0-7 (χ² = 5.3 for 8 values) and on the mean
      over all rungs (+0.5σ). Rung 8 is at +1.9σ.
    - A two-way fit of the plaquette in walker and rung gives the c = 1 excess within walkers:
      +135(34)e-6 for REX (χ² = 12.5 for 4 values) and +82(30)e-6 for O-REX. These are 1.2σ
      apart. So the gap comes from which walkers sit at c = 1, with 3.5-12 effective walkers per
      run.
    - Within each algorithm, the per-rung values give χ²/dof = 1.4-1.5, so the per-run errors are
      about 1.2× too small. Corrected, the gap is 3.2-3.4σ.
    - At 8^4, REX and O-REX agree at c = 1 (+0.1σ).
    - Job 66512278 (`MODE=plaq16c`, read on 11 December with `analysis/orex_fermions/`, cut 40):
      two REX and two O-REX (K = 8, option 1) runs of two ladders each from the continued HMC
      (trajectory 503), start subsets swapped between the pairs. c = 1 minus the reference
      0.564898(37), in 1e-6: REX −131(77) and +259(97), O-REX +279(116) and −73(101); pooled REX
      +11(65), O-REX +74(80). REX − O-REX at c = 1 is −63(89)e-6 (−0.7σ; −0.4σ with the errors
      inflated by the χ² of the pools), and χ² against 0 over the ten rungs is 10.8/10. The gap of
      the earlier runs is not reproduced. Two runs of the same algorithm differ by 390(124)e-6
      (REX) and 352(154)e-6 (O-REX): the spread of the four c = 1 values is about 215e-6, two to
      three times the quoted per-run errors, so the errors of single short runs miss a slow
      fluctuation of the c = 1 plaquette. With 215e-6 per run the earlier +203e-6 (5 REX against
      9 O-REX runs) has an error of about 120e-6 (1.7σ). Region plaquettes of the same job, O-REX
      − REX over all rungs: core − outside −2.1(3.2)e-4, margin − outside −0.6(1.0)e-4; no
      decay in time is seen (two windows: +2.1(4.9)e-4 and −5.7(4.4)e-4 in the core). Read as a
      fluctuation; no sign of a difference between REX and O-REX at this statistics (a difference
      below about 2e-4 at c = 1 is not excluded).
  - How the errors are computed:
    - The c = 1 plaquette of a run (one ladder of 10-14 walkers, or two at L_d = 2 in stage B) uses
      the larger of two errors: the Gamma method on the per-step series, and 8 time blocks ×
      ladders. Runs are pooled by inverse variance.
    - All runs start from the same 16 configurations at trajectory 301.
    - The HMC error uses the Gamma method with the 16 chains as replicas. It agrees with the spread
      of the 16 chain means (43e-6).

How to reproduce (on Leonardo, from a worktree at this commit; `job/debug_tests_fermions.sh` loads
the environment):

```bash
# stage A, job 1 (8^4, L_d = 2, full ladder)
MODE=ladder LAT=8 LDEFECT=2 LCHAINS=8 LTHERM=40 LSEED=8100 \
LRUNS="a_rex:1:1:6:3 b_o1k4:4:1:6:3 c_o1k8:8:1:6:3 d_o2k4:4:2:6:3" \
sbatch --chdir=$PWD -J ferm-scal-a8 --gpus-per-node=4 --cpus-per-task=32 job/debug_tests_fermions.sh none -- bash job/debug_orex_fermions.sh
# stage A, job 2: margin 2 and the reduced ladder (Lambda(c) from run c above, 7 rungs)
MODE=ladder LAT=8 LDEFECT=2 LCHAINS=8 LTHERM=40 LSEED=8200 \
START8A=/leonardo_work/INF26_sft/ecellini/ferm_runs/plaq_e/output/plaquette_8x8_fermions/fast/b/checkpoint \
LREDUCE="0,0.15502278884846185,0.2904592188694153,0.411543748676395,0.5210685317571481,0.6195381147564702,0.7117479450842094,0.8032176435797718,0.898691024923705,1.0|0,0.5638768607616979,1.1748852551514246,1.8507376878905641,2.601631310902893,3.416168168631157,4.272858232723745,5.140241075556732,6.022740841846474,6.9129191818695075|7" \
LRUNS="e_o2k4m2:4:2:6:2 f_o2k8m2:8:2:6:2 g_o1k8r:8:1:6:3:reduced h_rexr:1:1:6:3:reduced" \
sbatch -J ferm-scal-b8 ... (as above)
# stage B: 16^4
MODE=ladder LAT=16 LDEFECT=2 LCHAINS=2 LTHERM=20 LSEED=16200 \
LRUNS="a_rex:1:1:10:4 b_o1k4:4:1:10:4 c_o1k8:8:1:10:4 d_o2k4:4:2:10:4" sbatch -J ferm-scal-c16 ...
MODE=ladder LAT=16 LDEFECT=3 LCHAINS=1 LTHERM=20 LSEED=16300 \
LRUNS="a_rex:1:1:11:4 b_o1k4:4:1:11:4 c_o1k8:8:1:11:4 d_o2k4:4:2:11:4" sbatch -J ferm-scal-d16 ...
```

Outputs, read only: `ferm_runs/scal_e/output/orex_fermions/ladder_66473261/`, `ladder_66479249/`
(with `ladder_reduced.json`), `ladder_66483866/` and `ladder_66483868/`. Each run has
attempts.npz, steps.csv, replica_history.npz, run_meta.json and its log.

**Block-HMC tuning and K scan (16^4, L_d = 2)** (night of 7-8 December; jobs in the tables). The
numbers below are those of `plot/orex_fermions_K/notes_2026-12-08.md`; the scripts and figures are
in the same folder.

The 16^4, L_d = 2 runs of "Full ladder" used the block HMC of the 8^4 pilots (τ = 1, 3 Omelyan
steps) and the 10^4 block at margin 4. Here the block HMC is tuned, and K goes up to 128 at margins
4, 5 and 6. Settings common to all runs:
- 16^4, β = 5.6, κ = 0.153, L_d = 2, option 1 (the Schur term once in the work). 768 active links,
  all 104 c-dependent links among them.
- `MODE=ladder` of `job/debug_orex_fermions.sh`, code at 72e3f65 (outputs in `ferm_runs/scal_e`),
  debug queue, 27.6 minutes per run, LTHERM = 20 plain REX steps first.
- Margin m means the block (2m + 2)^4: margins 4, 5 and 6 are the blocks 10^4, 12^4 and 14^4.
- Block HMC: `--block-tau T --block-md-steps N`, written "τ T, N steps" below. All earlier runs used
  τ 1, 3 steps.
- Acceptance A: the mean of the accepted flag (two rows per attempt, up and down), averaged over the
  edges. Its error is the larger of a jackknife over time blocks (4 per chain) and the spread of the
  per-chain acceptances. The latter is often the larger one (slow differences between chains).
- Cut: steps ≥ 40 (the 20 REX steps and 20 more). A cut of 30 agrees within errors.
- Var W: per replica, pooled over the post-cut rows of an edge and a direction, then averaged. The
  notes give no errors for them.
- Cost per attempt in the K scan: seconds per step divided by the swap attempts per step (4.5 per
  chain), global HMC included. The tuning table gives the protocol time alone.
- K = 1 is plain REX in every series: A = 0.390(13), Var W_gauge 1.44. It is run a of job 66483866
  ("Full ladder"), whose mean there is 0.390(12) with the time-block error alone.

*Block-HMC tuning.* Top rungs c = 0.80, 0.90, 1.0 (two edges), K = 1 and 2 alternating, margin 5,
4 seeds × 8 chains. C(1) = 2 Var W_gauge(K = 2) / Var W_gauge(K = 1) − 1 per edge is the correlation
of the work increments of two successive block updates (pure SU(3) with 1HB + 4OR: about 0.06).

| block HMC | job | block acc. | C(1), edge 0.80-0.90 | C(1), edge 0.90-1.0 | A (K = 2) | Var W_Schur (K = 2) | protocol s / attempt (K = 2) |
|---|---|---|---|---|---|---|---|
| τ 1, 3 steps | 66634631 | 0.88 | 0.41(4) | 0.57(5) | 0.443 | 0.015 | 0.143 |
| τ 1, 6 steps | 66634633 | 0.98 | 0.37(4) | 0.39(6) | 0.460 | 0.017 | 0.190 |
| τ 2, 8 steps | 66634635 | 0.96 | 0.36(6) | 0.30(7) | 0.479 | 0.030 | 0.231 |
| τ 3, 12 steps | 66634637 | 0.95 | 0.22(5) | 0.16(3) | 0.481 | 0.031 | 0.294 |
| τ 3, 8 steps | 66644241 | 0.64 | 0.51(4) | 0.45(4) | 0.466 | 0.021 | 0.230 |
| τ 5, 20 steps | 66644242 | 0.95 | 0.22(5) | 0.21(7) | 0.502 | 0.032 | 0.420 |

- A step size of 0.25 is needed. At τ 3, 8 steps (step 0.375) the block acceptance drops to 0.64
  and C(1) goes back to about 0.5.
- C(1) falls with τ up to τ 3 and stays at about 0.2 beyond (τ 5).
- τ 3, 12 steps was chosen for the K scan. At equal cost the scan then favours τ 1, 3 steps with a
  larger K ("Reading" below).

*K scan on the full 10-rung ladder (c = 0 → 1)*, the L_d = 2 ladder of "Full ladder".

Margin 5, block HMC τ 1, 3 steps:

| K | A | Var W_gauge | Var W_Schur | s / attempt | runs |
|---|---|---|---|---|---|
| 2 | 0.489(15) | 0.98 | 0.016 | 0.93 | 66646270, 66654561 |
| 3 | 0.530(8) | 0.78 | 0.020 | 1.00 | 66646270, 66654561 |
| 4 | 0.567(13) | 0.62 | 0.023 | 1.07 | 66628467 (2 seeds) |
| 6 | 0.621(7) | 0.48 | 0.026 | 1.21 | 66646270, 66654561 |
| 8 | 0.647(13) | 0.40 | 0.028 | 1.34 | 66628467 (2 seeds) |
| 16 | 0.720(12) | 0.224 | 0.033 | 2.0 | 66646270, 66647646 (×2) |
| 32 | 0.770(17) | 0.126 | 0.035 | 3.2 | 66647646 (×2), 66654561 |
| 64 | 0.830(18) | 0.069 | 0.033 | 5.8 | 66650157 (×4) |
| 128 | 0.866(16) | 0.040 | 0.027 | 10.7 | 66656673 (×4), 12 steps after the cut |

Margin 5, block HMC τ 3, 12 steps:

| K | A | Var W_gauge | Var W_Schur | s / attempt | runs |
|---|---|---|---|---|---|
| 2 | 0.513(8) | 0.86 | 0.029 | 1.08 | 66646157, 66646271 |
| 3 | 0.566(10) | 0.65 | 0.029 | 1.29 | 66646157, 66646271 |
| 4 | 0.598(7) | 0.52 | 0.031 | 1.50 | 66646157, 66646271 |
| 6 | 0.656(11) | 0.35 | 0.032 | 1.91 | 66646157, 66646271 |
| 8 | 0.684(18) | 0.27 | 0.033 | 2.6 | 66646158 (×2), 66652563 (×2) |
| 16 | 0.773(14) | 0.139 | 0.033 | 4.6 | 66646158 (×2), 66650158 (×4) |
| 32 | 0.807(13) | 0.081 | 0.031 | 8.5 | 66647649 (×4), 66652563 (×2) |

Margin 6, block HMC τ 1, 3 steps:

| K | A | Var W_gauge | Var W_Schur | s / attempt | runs |
|---|---|---|---|---|---|
| 16 | 0.748(11) | 0.228 | 0.011 | 3.0 | 66652562 (×2), 66656672 (×2) |
| 32 | 0.786(17) | 0.129 | 0.011 | 5.3 | 66652562 (×2), 66656672 (×2) |
| 64 | 0.846(21) | 0.079 | 0.012 | 9.8 | 66656567 (×4) |

Margin 4, block HMC τ 1, 3 steps (the earlier scan, jobs 66483866 and 66614874; the notes give A
without errors):

| K | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| A | 0.471 | 0.515 | 0.547 | 0.604 | 0.593 |

Var W_Schur goes from 0.066 to 0.115 over K = 2 to 8. The K = 8 point is run c of "Full ladder"
alone (`plot_orex_k_scan.py`). That section gives 0.592(5) for it and the notes give 0.593; the
notes do not say where the difference in the third decimal comes from.

*Reading.*
- Margin 5 removes the saturation of margin 4 at K = 6-8 (0.604 at K = 6, 0.593 at K = 8). A keeps
  rising, to 0.830(18) at K = 64 and 0.866(16) at K = 128. Margin 5 cuts Var W_Schur by a factor 4
  (0.016-0.028 at K = 2-8, against 0.066-0.115 at margin 4). The rest of the gain at large K comes
  from K itself.
- Correlation of the work increments: R_K = K Var W_gauge(K) / Var W_gauge(1), which is 1 for
  independent increments. For τ 1, 3 steps it rises from 1.4 (K = 2) to 2.5 (K = 16), 3.1 (K = 64)
  and 3.6 (K = 128): a slow tail of the correlation. For τ 3, 12 steps it stays at 1.2-1.5 up to
  K = 16 and is 1.8 at K = 32.
- At equal cost, τ 1 with a larger K beats τ 3. Per update, τ 3, 12 steps costs about 3.6× τ 1,
  3 steps (block solves), more than it gains in R_K. Examples:
  - τ 1, K = 16 (1.2 s of protocol per attempt): A 0.720, Var W_gauge 0.224; τ 3, K = 6 (1.1 s):
    A 0.656, Var W_gauge 0.35.
  - τ 1, K = 32 (3.2 s per attempt in total): A 0.770; τ 3, K = 16 (4.6 s): A 0.773.
- Var W_Schur is a floor. ⟨W⟩ ≈ Var W_gauge + Var W_Schur per replica, and Var W_Schur is flat in K
  at large K (0.033 at margin 5). The notes put it at a third to a half of W at K = 64-128 (Var
  W_gauge and Var W_Schur are 0.069 and 0.033 at K = 64, 0.040 and 0.027 at K = 128).
- Margin 6 brings Var W_Schur to 0.011-0.012. The notes give A higher by 0.02-0.03 at the same K
  (0.748 against 0.720 at K = 16, 0.786 against 0.770 at K = 32, 0.846 against 0.830 at K = 64), at
  1.8× the cost per update. Per unit cost this is about the same as margin 5 with twice the K:
  margin 6, K = 16 gives 0.748(11) at 3.0 s per attempt, margin 5, K = 32 0.770(17) at 3.2 s;
  margin 6, K = 32 gives 0.786(17) at 5.3 s, margin 5, K = 64 0.830(18) at 5.8 s.

*Scripts and figures* (`plot/orex_fermions_K/`). Their input is the run directories
`ladder_<job>/<run>` copied from `ferm_runs/scal_e/output/orex_fermions/` (attempts.npz,
run_meta.json and the run logs).
- `hmc_tuning_scan.py`: the tuning table (C(1) with a bootstrap over runs, block acceptance, the
  K = 2 cost from the logs). It reads `ferm/ladder_<job>/` from the working directory.
- `plot_orex_k_scan.py <data root> <out stem> [cut]`: the K-scan tables and
  `orex_fermions_acc_vs_K_scan.pdf/.png` (A against K for the four settings, with K = 1).
- `plot_orex_k_m5.py`, same arguments: `orex_fermions_acc_vs_K_m5.pdf/.png`, margin 5 with τ 1,
  3 steps only, with K = 1.
- `plot_orex_k.py` (7 December): `orex_fermions_acc_vs_K.pdf/.png`, margin 4 with τ 1 and τ 2 (job
  66615174, K = 2, 4, 8, not in the notes), the 8^4 points of "Full ladder", and Var W against K.
  Its Var W is the mean of the variances within single time blocks, not the pooled variance of the
  tables, so it leaves out the spread between time blocks (its K = 1 Var W_gauge is below 1.44). The
  notes do not discuss this difference.

*Not done in this scan.*
- L_d = 4: no run. L_d = 3, with its own block-HMC tuning, is the next subsection.
- Option 2: every run here is option 1.
- τ_int at c = 0, and so the C·τ criterion. The acceptances above are per swap attempt only.
- τ 3, 12 steps above K = 32 and margin 6 below K = 16.

**Block-HMC tuning and K scan (16^4, L_d = 3)** (night of 11 December; jobs in the tables). The
tables, with the job ids per row, are also in `plot/orex_fermions_K/ld3_kscan_2026-12-11.md`. The
numbers come from `analysis/orex_fermions/c1_tuning.py` and `kscan_pool.py`; the command lines are
in their docstrings.

The L_d = 3 runs of "Full ladder" used τ = 1, 3 Omelyan steps, and the block HMC accepted only
0.70-0.79. Here the step size is tuned, and K goes up to 32 at margins 4 and 5. Settings common to
all runs:
- 16^4, β = 5.6, κ = 0.153, L_d = 3, option 1, the 14-rung ladder `ladder3.json` of "Full ladder".
  2000 active links, all 297 c-dependent links among them.
- `MODE=ladder` of `job/debug_orex_fermions.sh`, code at 8685b9d (checkout `neoqcd_test`), debug
  queue, 27.6 minutes per run, four runs per job. OREX_EXTRA, LCHAINS and LTHERM hold for a whole
  job, so each job has one block-HMC setting.
- Margin 4 is the block 11^4 (sub-lattice 12^4). Margin 5 is the block 13^4 (sub-lattice 14^4,
  Schur dimension 210912 against 127776). It fits in memory and is not the whole lattice.
- Acceptance A, works, cut (40) and cost as in the L_d = 2 scan above. The error of A is the larger
  of a jackknife over 4 time blocks per ladder and the spread over the runs (one ladder per run).
- Deviations from the L_d = 2 template:
  - the tuning is at margin 4 (L_d = 2: margin 5), on the top rungs c = 0.882, 0.938, 1;
  - the K scan has LTHERM = 40 (L_d = 2: 20). The cut stays at 40, so the first post-cut step is
    the first protocol step;
  - seeds b and c start from the continued HMC (`plaq16_66489415/hmc_cont`, trajectory 503), seed a
    from trajectory 301 (the start of "Full ladder"), so the runs of a setting do not share a start.
- Outputs: `ferm_runs/ld3_e/output/orex_fermions/ladder_<job>/`, SLURM logs in
  `ferm_runs/ld3_e/reports/` (paragraph of 11 December in `ferm_runs/README.txt`).

*Block-HMC tuning.* Top rungs, K = 1 and 2 alternating, margin 4, 4 seeds × 8 ladders. The error of
C(1) is the larger of a bootstrap over the 4 runs (as at L_d = 2) and a delete-one-ladder jackknife
over the 32 ladders.

| block HMC | job | block acc. | C(1), edge 0.882-0.938 | C(1), edge 0.938-1 | A (K = 1) | A (K = 2) | Var W_Schur (K = 2) | protocol s / attempt (K = 2) |
|---|---|---|---|---|---|---|---|---|
| τ 1, 3 steps | 66483868 ("Full ladder") | 0.70-0.79 | – | – | – | – | – | – |
| τ 1, 5 steps | 66836276 | 0.950 | 0.48(6) | 0.49(6) | 0.296(9) | 0.347(9) | 0.138 | 0.186 (block 0.104, Schur 0.082) |
| τ 3, 15 steps | 66836283 | 0.947 | 0.30(6) | 0.15(7) | 0.306(9) | 0.359(11) | 0.263 | 0.367 (block 0.274, Schur 0.093) |

- A step of 0.2 gives block acceptance 0.95 at both lengths (step 0.333: 0.70-0.79).
- τ 1, 5 steps has about the C(1) of τ 1 at L_d = 2 (0.41(4) and 0.57(5) with 3 steps). τ 3 lowers it to
  0.30 and 0.15, but costs 2.6× per update (block 0.274 against 0.104 s per attempt at K = 2), and
  at margin 4 its Var W_Schur is twice as large (0.263 against 0.138).
- τ 1, 5 steps was chosen for the K scan. The equal-cost check below confirms it.

*K scan on the full 14-rung ladder, block HMC τ 1, 5 steps.* Seconds per attempt include the global
HMC (0.78 s per attempt); the protocol alone is in brackets. Edge 0 is c = 0 → 0.131, edge 12 is
0.938 → 1. K = 1 pools run a of "Full ladder" with a new REX run.

| setting | A | A edge 0 | A edge 12 | Var W_gauge | Var W_Schur | block acc. | s / attempt (protocol) | post-cut steps | jobs |
|---|---|---|---|---|---|---|---|---|---|
| K = 1 (REX) | 0.3112(50) | 0.304(32) | 0.283(27) | 2.182(41) | – | – | 0.78 (0.00) | 283+282 | 66483868, 66840632 |
| m4, K = 2 | 0.371(12) | 0.441(29) | 0.349(22) | 1.430(18) | 0.1326(23) | 0.954 | 0.97 (0.19) | 229+227 | 66837824, 66839393 |
| m4, K = 4 | 0.459(13) | 0.551(52) | 0.332(27) | 0.884(16) | 0.1880(43) | 0.951 | 1.19 (0.40) | 188+185 | 66837824, 66839393 |
| m4, K = 8 | 0.556(11) | 0.701(34) | 0.547(62) | 0.548(22) | 0.2457(49) | 0.951 | 1.62 (0.83) | 138+136 | 66837824, 66839393 |
| m4, K = 16 | 0.592(13) | 0.659(39) | 0.516(39) | 0.338(14) | 0.2606(83) | 0.948 | 2.45 (1.67) | 91+89 | 66837824, 66839393 |
| m4, K = 32 | 0.644(31) | 0.562(61) | 0.575(70) | 0.1782(71) | 0.2858(94) | 0.951 | 4.14 (3.36) | 52+53+53 | 66838020, 66839633, 66840632 |
| m5, K = 8 | 0.583(11) | 0.673(58) | 0.462(60) | 0.549(17) | 0.0683(28) | 0.950 | 2.13 (1.35) | 104+103 | 66838020, 66839633 |
| m5, K = 16 | 0.646(16) | 0.817(65) | 0.613(47) | 0.2964(89) | 0.0747(17) | 0.949 | 3.55 (2.77) | 61+62+61 | 66838020, 66839633, 66840632 |
| m5, K = 32 | 0.751(18) | 0.804(85) | 0.745(64) | 0.1854(80) | 0.0741(20) | 0.950 | 6.44 (5.66) | 33+33+34 | 66838020, 66839633, 66840632 |

*Equal-cost check of long trajectories* (margin 5, τ 3, 15 steps, job 66841294, two runs each):

| setting | A | Var W_gauge | Var W_Schur | block acc. | s / attempt (protocol) | post-cut steps | τ 1, 5 steps, margin 5 |
|---|---|---|---|---|---|---|---|
| τ 3, K = 3 | 0.471(10) | 0.926(23) | 0.0678(11) | 0.945 | 1.80 (1.02) | 122+122 | K = 8: 0.583(11) at 2.13 (1.35) |
| τ 3, K = 6 | 0.579(19) | 0.554(26) | 0.0832(48) | 0.948 | 3.21 (2.43) | 68+68 | K = 16: 0.646(16) at 3.55 (2.77) |

τ 1, 5 steps reaches at K = 8 the acceptance of τ 3, K = 6 at two thirds of its cost per attempt.
So at L_d = 3, as at L_d = 2, short trajectories with a larger K are better per unit cost.

*Against L_d = 2 at equal K* (L_d = 2: block HMC τ 1, 3 steps, the jobs of the scan above, pooled
with the same script; at L_d = 2 margin 5 is the block 12^4):

| | L_d = 2: A | s / attempt (protocol) | L_d = 3: A | s / attempt (protocol) |
|---|---|---|---|---|
| K = 1 | 0.390(13) | 0.79 | 0.3112(50) | 0.78 |
| m4, K = 2 | 0.471(15) | 0.92 (0.12) | 0.371(12) | 0.97 (0.19) |
| m4, K = 4 | 0.5466(89) | 0.98 (0.19) | 0.459(13) | 1.19 (0.40) |
| m4, K = 8 | 0.5926(52) | 1.13 (0.34) | 0.556(11) | 1.62 (0.83) |
| m5, K = 8 | 0.647(13) | 1.34 (0.55) | 0.583(11) | 2.13 (1.35) |
| m5, K = 16 | 0.720(13) | 2.01 (1.19) | 0.646(16) | 3.55 (2.77) |
| m5, K = 32 | 0.770(17) | 3.19 (2.38) | 0.751(18) | 6.44 (5.66) |

- The global HMC costs the same per attempt (0.78-0.79 s). The protocol costs 1.6× more at K = 2
  and 2.1-2.5× more at K = 4-32: more active links (2000 against 768), 5 MD steps against 3, and at
  margin 5 a larger sub-lattice.
- At equal K the acceptance is lower than at L_d = 2, by 0.04-0.10 up to K = 16 and by 0.02 at
  K = 32 (margin 5). K = 1 is lower too: 0.311 against 0.390.
- Margin 4 saturates at L_d = 3 as at L_d = 2. Var W_Schur grows from 0.133 to 0.286 over K = 2-32
  and is above Var W_gauge (0.178) at K = 32; A goes only from 0.592(13) to 0.644(31) between K = 16
  and 32. Margin 5 holds Var W_Schur at 0.068-0.075, and A reaches 0.751(18) at K = 32.
- Per unit cost: at A ≈ 0.59 the two margins are about equal (m5, K = 8: 0.583 at 2.13 s per
  attempt; m4, K = 16: 0.592 at 2.45 s). At A ≈ 0.645 margin 5 is 14% cheaper (m5, K = 16: 0.646 at
  3.55 s; m4, K = 32: 0.644 at 4.14 s). Above that there is only margin 5 (0.751 at K = 32).

*Checks* (doc 5j "Full ladder" lists the usual ones; these are the ones that stood out):
- Edge 10 (c = 0.828 → 0.882) of job 66483868 has o1 K8 A 0.312(33), ⟨e^{−W_pair}⟩ 0.443(51) and
  ⟨W_pair⟩ − Var/2 = 0.75(14). The offset is spread over all walkers, not one start configuration.
  It does not recur in any of the new runs.
- m5, K = 16: the mean over edges of ⟨e^{−W_pair}⟩ is 0.922(24), and of ⟨W_pair⟩ − Var/2 0.067(30)
  (runs 0.883(27), 0.996(42), 0.886(29)). n_updates = K − 1 in every row, no NaN, Gaussian works
  (skewness and kurtosis about 0), no trend between time halves, and m5 at K = 8 and 32 is fine. The
  offsets of the 8 O-REX settings give χ² = 11.1 for 8 against 0. Read as a fluctuation.
- m4, K = 2 and 4: ⟨e^{−W_pair}⟩ 0.906(40) and 0.905(66) (runs m4k2b 0.833(40), m4k4b 0.858(25)), at
  Var W_pair 3.2 and 2.1. The tail of e^{−W} is undersampled there. For Gaussian works with that
  variance and number of attempts, a simulation gives a true error of 0.07-0.12 for the mean over
  edges; the jackknife error is smaller.
- c = 1 plaquette minus 0.564898(37) (`c1_plaquette.py`, grouped by start): O-REX from trajectory
  301 +30(56)e-6, from trajectory 503 +141(48)e-6, REX +166(74)e-6. O-REX − REX is −135(77)e-6 and
  −24(71)e-6. Single runs range from −212(80)e-6 (m4k4a) to +361(105)e-6 (m4k4b), within the
  run-to-run spread of about 2e-4 found in "Full ladder".
- The closing summary of `job/debug_orex_fermions.sh` raises a TypeError for runs with one ladder
  (run_meta.json stores `acceptance_error_chains` = null). The runs themselves exit 0.

*Not done in this scan.*
- L_d = 4.
- Option 2: every run here is option 1.
- Margin 6.
- K above 32.
- More seeds at K = 32: 33-53 post-cut steps per run, 3 runs per setting.
- τ_int at c = 0, and so the C·τ criterion.
- A step between 0.2 and 0.333 (τ 1, 4 steps).

**Not done.**
- Option 3.
- Flows (NEO-REX): implemented for option 1 ("NEO-REX with fermions" below); its own list of what
  is not done is at its end.
- The exact dense block determinant in the update (plan step 3).
- Of an attempt with every option on (16^4, K = 4) only solves are left at 5 % or more: the block
  force solves (46 % of option 1), the block Metropolis action solve (8 %) and the Schur solves.
  The whole-lattice Schur solves (D_rest and the full solve) are 70 % of an option-2 attempt at
  16^4. A cheaper exact form has since been built, the difference form (`--schur-difference`,
  "Schur solves" above): with it the Schur part is 27 % (option 1) and 47 % (option 2) of an
  attempt at 16^4, K = 4.
- The fermion force of the compact MD is still computed on the whole sub-lattice (its solves need
  the whole Λ); only its active links are kept.
- `swap_action_difference` (the swap table of plain REX, §6) is not restricted. It uses the same
  index set, but O-REX never calls it (its swaps take the protocol works, whose W_gauge jumps are
  restricted), so it is not in the attempt profile.
- τ_int(Q²), and so C·τ against plain REX. The pilots are 20-minute debug jobs.
- Block HMC and K scan at 16^4, L_d = 4. L_d = 2 is tuned at margin 5 and L_d = 3 at margin 4
  (τ 1, 5 steps, acceptance 0.95) in the two "Block-HMC tuning and K scan" subsections above.
- The c = 1 plaquette at 16^4 below a difference of about 2e-4 between REX and O-REX: the
  +203(49)e-6 of the first runs is not reproduced (job 66512278 and the L_d = 3 runs, "Full
  ladder" above), but single short runs scatter by about 2e-4.
- Outputs, read only: `ferm_runs/orexd_e/output/orex_fermions/pilot8_66388884/` and
  `ferm_runs/orexd_ec/output/orex_fermions/pilot16_66391235/`. Each has attempts.npz, steps.csv,
  replica_history.npz and run_meta.json for both options, plus the logs. The all-on pilots are in
  `ferm_runs/oblk_e/output/orex_fermions/pilot8_66440290/` and `pilot16_66438946/`. The bench
  JSONs (`bench*.json`, one per directory, named by mode and job) are in the same folder:
  `bench8_*`, `bench16_*`, `rec*`, `kbf*`, `kst*`, `fin*` and `ag*`. The benches of the compact MD,
  the gauge box, W_gauge and the block draws are in `ferm_runs/oblk2_e/output/orex_fermions/`
  (`c16_66454721`, `c16k_66454721`, `c8_66454722`, `c8k_66454722`, and `kbf8_66454722` for the
  tolerance check).

**NEO-REX with fermions** (`neorex.py`; `main_orex_fermions.py --flow`; `MODE=neorex8` of
`job/debug_orex_fermions.sh`; tests in `test_fermions_neorex`). This is option 1 with a
deterministic layer after every jump. So far only smearing-class layers have been run. The code
accepts the residual class too (tested in the subsection "NEO-REX with fermions: residual class" below; no residual field trained on dynamical chains yet).

*Verdict.* The algorithm is exact. The tests check it against O-REX, against the dense
determinants and against the exact sampler, and the main_pt_obc layer is reproduced bitwise. It is
also cheap: the layers add 14-15 % to the protocol time at 8^4. The 8^4 pilot cannot show a gain in
acceptance, however. The L_d = 2 patch fits the 6^4 block only at margin 2, where the Schur term
alone has a variance of about 7 per replica (as §5h found). With it, O-REX and NEO-REX both accept
0.04-0.08. What the pilot does show is how the work splits:
- the trained 5d fields reduce the rest of the work (everything except the Schur term) by a factor
  of 2.1-4.1 per replica and 2.4-2.6 per pair;
- the pseudofermion term that the layer adds is small (variance ≤ 0.009).

At 16^4 ("16^4 test" below: the 12^4 block at margin 5, the defect at t = s = 8), the block is
viable and NEO-REX with the untrained field reproduces O-REX. The fields trained at 16^4 had one
debug job, 6 epochs. They cut the variance of the work without its fermion parts by about 12 %, too
little to move the acceptance (about +0.02, below the errors of ±0.03-0.05). The layers add 14-31 %
to the cost of an attempt. The training is the limit: an epoch costs 4 minutes.

*Protocol and work.* Step n of a protocol with points c_0, ..., c_K:
1. the jump c_n → c_{n+1} at fixed links (work ΔS_g, as in O-REX);
2. the layer U_n → U′_n = f_n(U_n);
3. at the interior points (n < K − 1), the block-only update at c_{n+1}.

The map depends on the direction of the replica:
- Going up, the replica applies f(U; c_n, c_{n+1} − c_n).
- Going down, it applies f^{−1}(U; c_{n+1}, c_n − c_{n+1}). This is the inverse of the map its
  partner applies between the same two points, the (low, step) convention of
  `distributedPT.NEOREXProtocolWrapper._run_nf_block`.

The work of a replica is

  W = Σ_n [S_g^{c_{n+1}}(U′_n) − S_g^{c_n}(U_n) − log J_n + S_Λ(U′_n, χ_n) − |ξ_n|²] + S_Schur(U_end, φ) − η†η.

The symbols:
- log J_n is the log-Jacobian of the map that was applied (of the inverse, going down).
- χ_n = D̂_Λ(U_n)†ξ_n is a block pseudofermion. It is drawn afresh at the input of every layer, in
  both directions, from its own stream (`derived_seed` tag 5).
- S_Λ(U, χ) = |D̂_Λ(U)^{−†}χ|², with the even-odd D̂ on Λ of the update's block term. It is solved
  at `--flow-tol` (1e-12) from a zero guess.
- φ and η are those of option 1, drawn once per protocol.

The record splits W into five parts: gauge (the jumps), flow_gauge (the layers' gauge action
changes at c_{n+1}), lnJ, flow_pf (the χ terms) and schur. K = 1 is plain REX, with no layer and no
Schur term, unless `--flow-k1` is given. Then one layer runs, and the Schur term with it, because
links move.

*Why it is exact.* The module doc of `neorex.py` has the full argument.
- Extend the state by χ, with p_U(χ) ∝ e^{−χ†M^{−1}χ}/det M, where M = D̂_Λ D̂_Λ† and
  det M = |det D_Λ|². The interior distributions of option 1 become ρ_n(U, φ) p_U(χ), whose
  U-marginal is ρ_n. The |det D_Λ|² in ρ_n cancels the normalisation of p_U, so
  −log[ρ_n p_U] = S_g^{c_n} + χ†M^{−1}χ + (terms of U_Ā and φ only).
- A layer at fixed (φ, χ), followed by the switch ρ_n → ρ_{n+1}, has as its Crooks work the bracket
  above (at the input, χ†M(U)^{−1}χ = |ξ|²).
- The block HMC followed by a fresh χ drawn at its output is reversible with respect to
  ρ_{n+1} p_U(χ): the HMC is reversible at fixed φ, and the χ draw is a heat bath. The time
  reversal of the forward process therefore draws χ at the input of each inverse layer. That is
  what the partner going down does.
- The layer moves active links only, which is checked when the object is built. So D_rest, the cut
  hops and U_Ā stay constant, and the Schur term enters only at the two ends, as in option 1.
- E_ξ e^{−(S_Λ − |ξ|²)} = |det D_Λ(U′)|²/|det D_Λ(U)|². So the χ term is the determinant ratio
  plus noise. The noise has variance Σ_i (a_i − 1)², with a_i the eigenvalues of A†A and
  A = D̂_Λ(U′)^{−†}D̂_Λ(U)^†.
- The pseudofermion of the block HMC must not be reused here: it is drawn at the input of the
  update, not at the input of the layer.

*The layer.* `DefectPatchFlow` builds the pure-gauge patch layer of `main/main_pt_obc.py`
(`DefectSNFProtocolLayer`, or `ResidualDefectSNFProtocolLayer`). It uses that script's `parse_args`
and `_build_neorex_flow_pars`, loaded with importlib and not modified. The checkpoint is either a
NEO-REX flow file or a CNF field of `main_cnf_rex.py` / `main_pg_fermions.py`. A CNF field is
converted in memory by `main/convert_cnf_to_smearing_flow.py`, with that script's checks:
architecture, lattice, defect, β, network and trained interval. The checkpoint is loaded the way
`NEOREX.load_flow` loads one.
- moved_links is the layer's smeared_defect_mask embedded in the lattice: 226 links at L_d = 2. The
  class-mode layers change only the 104 c-dependent links among them. `FermionNEOREX` refuses a
  layer that has a moved link outside the active links of the block.
- `check` requires the lattice and the defect links to be the run's.
- The patch is cut without wrap: b ≤ t ≤ T − b and b ≤ s ≤ L − L_d − b, with b = 2 (2 + n_pt for
  the residual class). The O-REX runs at 16^4 put the defect at t = s = 0, so a NEO-REX run there
  must move the defect (`MODE=neorex16` puts it at t = s = 8).
- At 8^4 with the defect at t = 4, corner 3, the 6^4 block holds the layer at margin 2. At margin 3,
  194 of the 226 links lie outside the active links.

*Driver.* The NEO-REX options are:
- `--flow CKPT`: needs option 1, D = 4, SU(3) and a cube defect;
- `--flow-flags`: the network options of `main_pt_obc.py` (the lattice, β, defect and ladder ends
  are added from the run);
- `--flow-tol`, `--flow-seed` and `--flow-k1`.

Thermalisation steps run without the layer. The network is built inside `torch.random.fork_rng`,
so the same seed gives O-REX and NEO-REX the same start. The outputs gain:
- in attempts.npz: flow_gauge, lnJ and flow_pf;
- in steps.csv: flow_solves, flow_cg_iter, flow_s and flow_replica_solves;
- in the summary: the variance of each part per pair, the up and down means, ⟨e^{−W_pair}⟩ and the
  layer cost per attempt.

Without `--flow` the driver is O-REX, and `orex.py` behaves as before. Its two hooks do nothing
there: `layer_step` (between the jump and the update) and `schur_needed`.

*Tests* (`test_fermions_neorex`, 22 tests, 186 s. They run on the CPU in complex128, except the driver run on
CUDA.)

Setups:
- 2D: the setup of `test_fermions_orex`, with a test layer on its 12 active links. The layer is a
  signed stout map (`Smearing`, exact log J and inverse) with ρ = a(dc + d₀)(1 + c) per
  configuration, so it depends on both arguments and is not the identity at dc = 0.
- 4D: the main_pt_obc patch layer in class mode on 4 × 6³, L_d = 2, t = s = 2.

Results:
- Identity layer: over 6 steps, NEO-REX gives bitwise the O-REX links, labels and decisions, the
  gauge and Schur records, and the states of the protocol and Schur generators. This holds on the
  full lattice and on the sub-lattice. |flow_pf| ≤ 1.4e-14, and there is one Λ solve per layer.
  K = 1 is plain REX: no layer, no draw, no solve.
- Structure:
  - inactive links are bitwise unchanged;
  - the work equals the sum of its parts to 1e-12;
  - the layer's gauge change matches `WilsonGaugeAction`;
  - on a mixed up/down batch, the layer of a step c_0 → c_1 followed by the layer of the step back
    returns the links to 1.4e-12, and w_F + w_R to 1.7e-12;
  - two mutants are caught: the forward map used going down gives |V − U| = 0.53, and the inverse
    taken at the upper point gives 0.18;
  - K = 1 with the layer: the deterministic works up and back are opposite, and the Schur term is
    on.
- Pseudofermion term against dense matrices, on one pair with 16384 draws. The pair has
  |det D(U′)|²/|det D(U)|² = 1.0553, n = 24, and eigenvalues of A†A in [0.733, 1.361]. The full
  lattice and the sub-lattice give identical numbers:
  - ⟨e^{−w}⟩ = 1.0440(94), 1.2σ from the ratio;
  - ⟨w⟩ = 0.3108 against tr(A†A) − n = 0.2958, 2.3σ;
  - Var w = 0.7087 against the exact Σ(a − 1)² = 0.7089;
  - the mutant with χ drawn at U′ gives 0.9595, 12.7σ off (9.1σ predicted beforehand).
- Jarzynski, on the 640 exact samples of `test_fermions_orex`, from c = 0.5 to 0.7. The reference
  is Z(0.7)/Z(0.5) = 1.699(41), from K = 1.
  - K = 4 with the layer: Var lnJ 0.20, flow_gauge 0.025, flow_pf 0.0015 and Schur 0.37 (Var W
    0.62). ⟨e^{−W}⟩ − ⟨e^{−W_1}⟩ = 0.022(69), 0.3σ.
  - One layer at K = 1 (Var W 0.21): 0.020(22), 0.9σ.
  - Closed protocol 0.5 → 0.5: 1.0007(266), 0.03σ, with ⟨W⟩ = 0.236 against Var W / 2 = 0.248.
  - Mutants (printed, not asserted). The sign of log J is caught at 18.8σ. Dropping flow_pf or
    flipping its sign gives 0.2σ and 0.7σ: the term is too small here to show in this average, and
    the dense check above is the one that pins it. Dropping the Schur term gives 0.0σ.
- Distribution: NEO-REX K = 3, 16 chains × 80 steps, against the exact-determinant sampler. Swap
  acceptance 0.50 and 0.41, |lnJ| 2.1 per protocol. ⟨P⟩ and ⟨S_D⟩ on the three rungs agree within
  0.06-1.83σ.
- 4D adapter:
  - the CNF route and the converter's file give bitwise the maps of the layer loaded as
    `NEOREX.load_flow` loads it, forward and inverse (inverse residual 4.5e-16);
  - there are 226 moved links, the 104 c-dependent ones among them, and the class layer changes
    exactly those 104;
  - `flow_map` on a mixed batch agrees with `NEOREXProtocolWrapper._run_nf_block`: work to 2e-12,
    round trip to 4.5e-16.
- Support: these are refused:
  - a layer that moves an inactive link;
  - option 2;
  - a defect whose patch would wrap (on 8^4: t = 0, 1, 7, or corner 1, 5);
  - the flow of another defect position.

  At the pilot geometry, 0 of the 226 links lie outside the margin-2 active links and 194 outside
  the margin-3 ones.
- Driver (CUDA), at the 8^4 pilot geometry with a CNF field:
  - the outputs are written; the flow parts are zero at K = 1 and in the thermalisation; the work
    equals the sum of its parts;
  - `--option 2` and margin 3 are refused;
  - it starts cold, and on identity links a stout layer is the identity, so this run checks only
    the plumbing.
- History. The first version (job 66838523, at dd1b34b) had 4 failures, all from test settings:
  - The Jarzynski test layer was 7.5× stronger. With Var log J ≈ 11, the closed-protocol
    ⟨e^{−W}⟩ = 0.54 from 640 samples was a heavy-tailed average, and the error from the chain means
    did not hold.
  - The distribution run had swap acceptances 0.014 and 0.001. Its observables still agreed within
    1.6σ.
  - A guard of the dense check failed: with 4096 draws the predicted separation of the mutant was
    4.6σ, below the required 8.

  e8d8eb9 weakens the layer and uses 16384 draws. Job 66840625 then ran all 22 tests, all green.

*Pilot* (job 66838523, `MODE=neorex8`, code dd1b34b, one A100 per run, 19.9 minutes each).
Setup:
- 8^4, β 5.6, κ 0.153, L_d = 2 at t = 4, corner 3;
- LADDER8 (the top 5 rungs, c = 0.62-1.0), 8 chains from fast/a, 30 plain REX steps, then K = 4
  and 8 alternating;
- option 1; the 6^4 block at margin 2 (768 active links, holding all 104 c-dependent links and all
  226 layer links); block HMC τ 1, 3 steps, block acceptance 0.89-0.93;
- the same seed (8400) for every run.

Runs:
- O-REX;
- NEO-REX with the 5d fields joint (epoch 215) and quenched_b (epoch 225);
- NEO-REX with the joint run's initial field (epoch 0).

That is 119 measured steps per NEO-REX run and 135 for O-REX, with 232-272 attempts per pair and
K. Per replica, the variance of each part is taken per direction (up and down) and then averaged.
G is gauge + flow_gauge − lnJ, that is, the work without its fermion parts. The ranges are over the
4 pairs.

| run | A, K = 4 | A, K = 8 | Var G, K = 4 / 8 | Var flow_pf, K = 4 / 8 | Var W_Schur | Var(W_pair − Schur), K = 4 / 8 | s / step |
|---|---|---|---|---|---|---|---|
| O-REX | 0.055(7) | 0.039(7) | 0.70-0.79 / 0.41-0.54 | – | 6.0-8.5 | 1.55 / 0.96 | 8.47 |
| joint | 0.063(8) | 0.056(7) | 0.23-0.33 / 0.12-0.22 | 0.005-0.009 / 0.002-0.004 | 6.7-7.7 | 0.61 / 0.37 | 9.53 |
| quenched_b | 0.075(9) | 0.058(7) | 0.21-0.35 / 0.12-0.20 | 0.006-0.009 / 0.003-0.004 | 6.9-7.8 | 0.64 / 0.37 | 9.54 |
| initial | 0.057(8) | 0.046(6) | 0.67-0.73 / 0.45-0.51 | < 1e-4 | 6.2-9.0 | 1.34 / 0.93 | 9.52 |

Notes on the table:
- A is the swap acceptance averaged over the 4 pairs. Its error comes from the spread of the
  per-chain acceptances.
- Var W_pair is 14-16 in every run, and 13-15 of it is the Schur pair. So ⟨e^{−W_pair}⟩ is a
  heavy-tailed average, and the summary's values of it mean nothing here.
- In the trained runs:
  - Var lnJ is 0.12-0.41 and Var flow_gauge 0.06-0.18. Var G is below the variance of the jumps
    alone (0.66-0.87 at K = 4), so the layer's terms cancel part of the jump work.
  - The mean of flow_pf is −0.16 going up and +0.17 going down. The sum over the layers of
    Δlog|det D_Λ|² that the pure-gauge layer causes is about 0.16, and it nearly cancels in the
    pair.
  - The initial field has gain 1 within the noise, as in 5d.
- The plaquette at c = 1 is 0.56619(20) for O-REX, 0.56616(28) joint, 0.56633(20) quenched_b and
  0.56644(22) initial, with the summary's errors.
- Cost: a layer adds 0.64 s to a K = 4 step and 1.28 s to a K = 8 step (protocol 5.10 s against
  4.42 s for O-REX, and 11.43 s against 10.07 s), that is 0.040 / 0.080 s per attempt. That makes
  9.53 s per step against 8.47 s for O-REX.
- Data: `ferm_runs/neo_e/output/orex_fermions/neorex8_66838523/`.

*16^4 test* (11 December, jobs 66842708 and 66844411, code ad2181c-d921f1d (= f35fad4-22e4890 on
fermions, where its branch was integrated), outputs in `ferm_runs/neo2_e`). The goal: the first test of the gain where the block is viable, with fields
trained at 16^4.

Training (`job/debug_pg_fermions.sh MODE=train16`, GPUs 0-1 of job 66842708):
- 16^4, β 5.6, κ 0.153, L_d = 2 with the defect at t = s = 8, the 10-rung ladder of "Full ladder",
  2 chains per rung. Field and optimiser as in 5d: defect-hyper-smearing class, hidden 16, depth 2,
  Adam with lr 1e-3.
- HMC: τ 1, 10 Omelyan steps, 4 gauge substeps, mixed precision. This is the fast path without the
  fused kernels, which the PG trainer refuses.
- Start: the 16 chains of the continued HMC (trajectory 503), with chains 0-3 used twice to make 20
  configurations (the `--start-repeat` rule of the O-REX driver). There is no thermalisation,
  because a trajectory costs minutes on this path.
- Two fields side by side, one A100 each: the joint loss (joint16) and the quenched loss at
  loss_beta = 5.6 (quenched16).
- Estimate made before the job, from the 5d logs:
  - At 8^4 with 16 configurations on one A100, an epoch takes 10.4 s, of which 8.4 s is the
    trajectory.
  - The trajectory cost grows with the batch as 2.5 → 8.4 s from 4 to 16 configurations. So it is
    throughput-bound, and its cost scales with the volume.
  - Scaling by 16 (volume) × 20/16 (configurations) × 1.22 (10 steps instead of 8) gives ~205 s per
    trajectory, ~225 s per epoch, and about 7 epochs per debug job.
  - At 8^4 the PINN variance, averaged over the rungs, was 13.5, 11.6, 9.5 and 6.7 (×1e-3) over
    epochs 1-5, 6-10, 11-20 and 21-30. It scattered by ±40 % between epochs. So 7 epochs are not
    enough to see the loss move.
- Measured, joint loss: 251 s per epoch. The trajectory takes 228 s (4480 CG applications). The loss
  takes 22 s, of which 20 s is the fermion term.
- Measured, quenched loss: 239 s per epoch, of which 11 s is the loss.
- Each field got 6 epochs in 28 minutes. HMC acceptance was 0.65-0.80.
- Loss curve. The PINN variance averaged over the rungs was 4.4, 2.3, 0.8, 0.4, 0.3 and 1.9
  (×1e-3) at epochs 1-6. Both runs give the same values to the digits shown: they see the same
  chains, and their fields differ only by six small Adam steps.
  - With 2 chains per rung, each rung's value is a 2-sample variance, so no trend can be read.
  - These values cannot be compared with the 8^4 ones: V Var(ξ) of a patch-local residual scales
    as 1/V.
  - The fermion part of the variance is 3e-9 to 3e-7.
  - The gradient norm falls from 4.81e-3 to 4.14e-3 (joint) and 4.15e-3 (quenched).
- Outputs: `ferm_runs/neo2_e/output/pg_fermions/train16/` (pg_summary.txt).

Pilot (`job/debug_orex_fermions.sh MODE=neorex16`; GPUs 2-3 of 66842708 and all four of
66844411; 27 minutes per run):
- Physics: pilot16 with the defect at t = s = 8; the 10-rung ladder × 2 ladders from the continued
  HMC (`--start-repeat`); 20 plain REX steps; then the K cycle 4, 8, 16.
- Protocol: option 1, the 12^4 block at margin 5, block HMC τ 1 with 3 steps. HMC force solves at
  1e-5 and the LOREX options of `MODE=ladder`, as in the K scan.
- Runs with seed 16400: O-REX (o16), and NEO-REX with the initial field (i16), with joint16 (j16)
  and with quenched16 (q16), the last two at epoch 6.
- Runs with seed 16401: O-REX (o16b) and NEO-REX with the initial field (i16b).
- Analysis: `analysis/orex_fermions/acceptance_work.py` (W_rest added) and `c1_plaquette.py`, cut
  40. There are 22-34 attempts per edge and K.
- W_rest = gauge + flow_gauge − lnJ is the work without its fermion parts (W_gauge for O-REX).
  Variances are per replica, as in the K scan.

| run | A, K = 4 / 8 / 16 | Var W_rest, K = 4 / 8 / 16 | Var W_Schur | Var flow_pf, K = 4 / 8 / 16 | s / attempt | s / step |
|---|---|---|---|---|---|---|
| o16 | 0.524(32) / 0.667(28) / 0.740(27) | 0.634(35) / 0.445(19) / 0.228(16) | 0.022-0.030 | – | 1.07 / 1.34 / 1.87 | 9.7 / 12.1 / 16.8 |
| o16b | 0.549(21) / 0.681(42) / 0.704(39) | 0.650(42) / 0.380(31) / 0.229(20) | 0.027-0.031 | – | 1.07 / 1.34 / 1.87 | 9.7 / 12.0 / 16.9 |
| i16 | 0.551(28) / 0.687(32) / 0.750(74) | 0.641(36) / 0.371(26) / 0.224(12) | 0.022-0.029 | 4e-7 / 2e-7 / 8e-8 | 1.22 / 1.63 / 2.46 | 11.0 / 14.7 / 22.1 |
| i16b | 0.556(14) / 0.648(25) / 0.709(15) | 0.555(35) / 0.443(30) / 0.227(16) | 0.024-0.029 | 4e-7 / 2e-7 / 1e-7 | 1.22 / 1.63 / 2.45 | 10.9 / 14.7 / 22.1 |
| j16 | 0.583(34) / 0.634(26) / 0.769(51) | 0.550(41) / 0.346(29) / 0.204(8) | 0.025-0.030 | 1.3e-4 / 5.9e-5 / 2.9e-5 | 1.22 / 1.64 / 2.46 | 11.0 / 14.7 / 22.2 |
| q16 | 0.579(40) / 0.727(32) / 0.738(67) | 0.566(43) / 0.358(24) / 0.198(13) | 0.022-0.030 | 1.3e-4 / 7.2e-5 / 3.0e-5 | 1.22 / 1.63 / 2.45 | 11.0 / 14.7 / 22.2 |

How to read the table:
- A is the swap acceptance averaged over the 9 edges. Its error is the larger of the time-block
  jackknife (4 blocks per ladder) and the spread of the 2 ladders. Var W_Schur is the range over K.
- Block-HMC acceptance is 0.83-0.94 per edge in every run. The global HMC acceptance is 0.76-0.83
  (7.13 s of each step).
- Acceptance per edge, with the same errors:

K = 4:

| edge | c_k → c_k+1 | o16 | o16b | i16 | i16b | j16 | q16 |
|---|---|---|---|---|---|---|---|
| 0 | 0.000 → 0.155 | 0.625(67) | 0.59(12) | 0.54(12) | 0.542(61) | 0.58(10) | 0.667(83) |
| 1 | 0.155 → 0.290 | 0.531(31) | 0.56(12) | 0.583(83) | 0.62(12) | 0.625(76) | 0.58(14) |
| 2 | 0.290 → 0.412 | 0.562(91) | 0.53(28) | 0.708(76) | 0.583(83) | 0.62(12) | 0.67(11) |
| 3 | 0.412 → 0.521 | 0.469(94) | 0.53(16) | 0.583(55) | 0.50(11) | 0.58(10) | 0.625(76) |
| 4 | 0.521 → 0.620 | 0.53(16) | 0.625(94) | 0.542(61) | 0.58(12) | 0.58(10) | 0.625(98) |
| 5 | 0.620 → 0.712 | 0.50(11) | 0.50(19) | 0.54(12) | 0.50(17) | 0.46(13) | 0.500(89) |
| 6 | 0.712 → 0.803 | 0.656(94) | 0.438(63) | 0.54(11) | 0.583(83) | 0.62(21) | 0.583(83) |
| 7 | 0.803 → 0.899 | 0.344(66) | 0.66(16) | 0.42(17) | 0.625(76) | 0.458(61) | 0.38(12) |
| 8 | 0.899 → 1.000 | 0.50(19) | 0.50(12) | 0.500(63) | 0.46(14) | 0.71(12) | 0.58(10) |
| mean | | 0.524(32) | 0.549(21) | 0.551(28) | 0.556(14) | 0.583(34) | 0.579(40) |

K = 8:

| edge | c_k → c_k+1 | o16 | o16b | i16 | i16b | j16 | q16 |
|---|---|---|---|---|---|---|---|
| 0 | 0.000 → 0.155 | 0.750(94) | 0.750(94) | 0.75(10) | 0.75(12) | 0.625(98) | 0.708(76) |
| 1 | 0.155 → 0.290 | 0.812(78) | 0.688(91) | 0.818(63) | 0.54(15) | 0.750(83) | 0.833(83) |
| 2 | 0.290 → 0.412 | 0.500(82) | 0.781(74) | 0.62(12) | 0.708(42) | 0.58(17) | 0.71(12) |
| 3 | 0.412 → 0.521 | 0.719(57) | 0.625(94) | 0.73(10) | 0.750(83) | 0.667(89) | 0.750(83) |
| 4 | 0.521 → 0.620 | 0.66(16) | 0.625(82) | 0.792(88) | 0.50(11) | 0.750(83) | 0.708(98) |
| 5 | 0.620 → 0.712 | 0.72(16) | 0.656(66) | 0.636(21) | 0.62(13) | 0.62(21) | 0.667(89) |
| 6 | 0.712 → 0.803 | 0.656(94) | 0.656(81) | 0.667(63) | 0.583(83) | 0.458(88) | 0.58(10) |
| 7 | 0.803 → 0.899 | 0.656(94) | 0.688(91) | 0.55(10) | 0.79(11) | 0.583(83) | 0.792(88) |
| 8 | 0.899 → 1.000 | 0.531(74) | 0.656(81) | 0.625(98) | 0.583(83) | 0.667(63) | 0.79(12) |
| mean | | 0.667(28) | 0.681(42) | 0.687(32) | 0.648(25) | 0.634(26) | 0.727(32) |

K = 16:

| edge | c_k → c_k+1 | o16 | o16b | i16 | i16b | j16 | q16 |
|---|---|---|---|---|---|---|---|
| 0 | 0.000 → 0.155 | 0.84(16) | 0.74(15) | 0.67(25) | 0.73(11) | 0.81(19) | 0.77(15) |
| 1 | 0.155 → 0.290 | 0.875(62) | 0.62(12) | 0.833(63) | 0.833(63) | 0.792(61) | 0.792(61) |
| 2 | 0.290 → 0.412 | 0.719(74) | 0.65(12) | 0.917(55) | 0.731(85) | 0.846(54) | 0.769(77) |
| 3 | 0.412 → 0.521 | 0.62(12) | 0.750(82) | 0.67(13) | 0.71(12) | 0.750(83) | 0.708(76) |
| 4 | 0.521 → 0.620 | 0.69(12) | 0.794(53) | 0.58(17) | 0.65(10) | 0.808(52) | 0.769(99) |
| 5 | 0.620 → 0.712 | 0.688(62) | 0.688(78) | 0.750(55) | 0.62(12) | 0.667(89) | 0.83(17) |
| 6 | 0.712 → 0.803 | 0.750(67) | 0.618(53) | 0.83(17) | 0.62(11) | 0.69(15) | 0.692(96) |
| 7 | 0.803 → 0.899 | 0.750(82) | 0.719(88) | 0.750(83) | 0.750(83) | 0.71(12) | 0.54(21) |
| 8 | 0.899 → 1.000 | 0.719(88) | 0.76(12) | 0.750(83) | 0.73(12) | 0.846(77) | 0.769(77) |
| mean | | 0.740(27) | 0.704(39) | 0.750(74) | 0.709(15) | 0.769(51) | 0.738(67) |

Reading:
- O-REX at t = s = 8 agrees with the K scan at t = s = 0.
  - A, pooled over o16 and o16b: 0.541(17), 0.671(23) and 0.728(22), against 0.567(13), 0.647(13)
    and 0.720(12). That is −1.2σ, +0.9σ and +0.3σ.
  - Var W_gauge is 0.64, 0.43 and 0.23 against 0.62, 0.40 and 0.224. Var W_Schur is 0.022-0.031
    against 0.023-0.033.
  - The cost per attempt is the same.
- The initial field gives O-REX.
  - A, pooled: 0.555(12), 0.663(20) and 0.710(14), that is +0.7σ, −0.3σ and −0.7σ from O-REX.
  - Var lnJ is ~1e-5.
  - Within the run, Var W_rest is 0.99 of the variance of the jumps alone.
- The 6-epoch fields act, and joint and quenched do the same, as at 8^4.
  - Within a run, Var W_rest is 0.86-0.88 of the variance of the jumps alone (0.99 for the initial
    field).
  - Against the pool of the four O-REX and initial runs, Var W_rest is 0.90(6), 0.85(6) and 0.89(5)
    at K = 4, 8 and 16.
  - Var flow_pf grows to 1.3e-4 at K = 4, which is negligible.
- The acceptance does not show the gain.
  - Trained, pooled: 0.581(26), 0.670(45) and 0.757(41). The O-REX and initial runs together give
    0.550(10), 0.666(15) and 0.715(12). The differences are +0.031(28), +0.004(47) and
    +0.042(43).
  - At these variances (Var W_pair 0.4-1.4), a 12 % smaller Var W_rest moves A by about 0.02, which
    is below the errors.
- Exactness.
  - ⟨e^{−W_pair}⟩ over all edges and K, with 8 time blocks per ladder: o16 1.022(41), o16b
    1.038(36), i16 1.021(37), i16b 1.002(53), j16 0.961(43) and q16 1.001(40). Per K every value is
    within 1.6σ of 1, and ⟨W_pair⟩ − Var W_pair / 2 is within 1.7σ of 0.
  - Per edge (22-34 attempts), χ²/n of (⟨e^{−W_pair}⟩ − 1)/error over the 27 edge-K cells is
    0.9-2.7. The O-REX runs give 1.8 and 2.5 too: at this statistics the per-edge errors of these
    exponential averages are too small.
- The c = 1 plaquette, minus 0.564898(37), in 1e-6:
  - o16 +16(112), o16b −55(101), i16 +159(129), i16b +152(102), j16 +25(126) and q16 +174(90);
  - pooled: O-REX −24(80), initial +154(84) and trained +127(77).
  - All of these are within the known run-to-run spread of ~2e-4.
- The plaquette per rung:
  - The two O-REX runs differ from each other with χ² = 57.9 for 10 rungs. Single-run errors miss
    the slow fluctuations, as in "Full ladder".
  - O-REX − initial gives χ² = 35 for 10 with the plain errors. Per rung it is within 2.2σ once the
    O-REX pool's errors are inflated by 2.4.
  - O-REX − trained gives χ² = 11.8 for 10, and initial − trained 12.7 for 10.
- Cost. The layers add 0.125, 0.25 and 0.50 s per attempt at K = 4, 8 and 16. That is +14, +22 and
  +31 % per attempt (1.22, 1.63 and 2.45 s against 1.07, 1.34 and 1.87 s).
  - A layer, 18 replicas in a batch, takes 0.28 s. That is one Λ solve on the 12^4 block at
    `--flow-tol` 1e-12 (~158 CG iterations, against ~67 for a block-HMC solve at 1e-6), plus the
    map and its gauge change on the whole lattice.
  - At 8^4, with the 6^4 block, the layers cost 14-15 % of the protocol alone.
  - A looser `--flow-tol` and the map on the sub-lattice are the obvious cuts. At the present gain,
    NEO-REX loses in C·τ.
- Outputs: `ferm_runs/neo2_e/output/orex_fermions/neorex16_66842708/` (o16, i16) and
  `neorex16_66844411/` (o16b, i16b, j16, q16, with jarzynski_pooled.txt, acceptance_per_edge.md
  and c1_plaquette_all_runs.txt for all six runs).

What a longer training needs:
- Time. At 251 s (joint) or 239 s (quenched) per epoch, the 215-225 epochs of the 8^4 fields take
  ~15 h per field. At 8^4 the PINN variance halved after ~25 epochs, which is ~1.7 h here. The
  runs resume from a checkpoint written every epoch, so either chained debug jobs or one
  production job would do.
- A faster sampler. The trajectory is 91 % of an epoch. The O-REX driver runs the same
  20-configuration 16^4 trajectory in 7.1 s with the fused kernels, 32× faster. With the fused HMC
  for the sampling, an epoch would take ~30 s (joint) or ~18 s (quenched), and 215 epochs ~1.8 h
  or ~1.1 h. That needs a change in `pg.py`.
- The quenched loss is the cheaper choice. Joint and quenched give the same reduction here, as at
  8^4.
- A transfer of the 8^4 fields is refused. The checkpoint semantics of the NEO-REX layer
  (main_pt_obc.py `_checkpoint_patch_semantics`) hold T and L, so loading an 8^4 field at 16^4
  needs a change in pure-SU(3) code.

*16^4 test with the fast sampler* (12 December; code ed2974b-3002103 (= a56da80-9e1455a on
fermions, where its branch was integrated), outputs in `ferm_runs/neo3_e`). The fields of the
"16^4 test", trained longer with the fast sampler of 5d, then the same pilot; and the cost of the
layer, part by part, with the options that cut it.

Training (`job/debug_pg_fermions.sh MODE=train16k`, job 66846171, code ed2974b (= a56da80 on
fermions), one A100 per field):
- Field, optimiser and geometry as in the "16^4 test". Sampler: `--fast --kernel cuda --md-kernels
  all`, force solves from zero at 1e-5, τ 1, 10 Omelyan steps, 4 gauge substeps, mixed precision.
- 4 chains per rung (40 configurations, the 16 chains of the continued HMC each used 2-3 times), 10
  thermalisation trajectories and 5 warm-up sweeps first (210 s in all).
- Four fields: the quenched loss (loss β 5.6) and the joint loss, each with seeds 1234 and 1235.
  The GPUs beyond the paired comparison went to a second seed rather than to more chains, so that the
  trend can be read on two independent sets of chains.
- Seconds per epoch: quenched 36.1 (sweep 14.0 with 2070 CG applications, loss 22.0, of which 18.6
  is the fermion solve that the quenched loss uses only as a metric), joint 57.5 (loss 43.4, fermion
  part 39.8). On the `--fast` path they were 239 and 251: 6.6× and 4.4× faster.
- 37 epochs (quenched) and 23 (joint) per field in 27 minutes. HMC acceptance 0.77-0.79, swap
  acceptance 0.38-0.43, no unconverged solve. The trainers write a checkpoint every epoch; the
  command reached the job deadline (exit 124), so the job is FAILED in sacct and the end-of-job
  summary did not run.
- Loss curve: the PINN variance of the dynamical residual averaged over the rungs (×1e-3), the two
  seeds pooled, in blocks of 5 epochs (error: spread of the 10 epoch values / √10):

| epochs | 1-5 | 6-10 | 11-15 | 16-20 | 21-25 | 26-30 | 31-35 | 36-37 |
|---|---|---|---|---|---|---|---|---|
| quenched | 1.16(12) | 1.29(7) | 1.25(10) | 0.94(10) | 1.01(10) | 0.67(5) | 0.87(9) | 0.71(8) |
| joint | 1.16(12) | 1.29(7) | 1.25(10) | 0.94(10) | 1.01(17) (21-23) | | | |

  - The two losses agree to the digits shown: at equal seed they see the same chains, and their
    fields differ by small Adam steps. The gradient norms agree too at equal epoch (4.6e-3 at epoch
    1, 3.7e-3 at 10, 2.5e-3 at 20, 2.0-2.2e-3 at 23); the quenched fields reach 0.85-0.93e-3 at 37.
  - The variance falls by about 40 % from epochs 1-15 to 26-37. The fermion part of the joint
    variance is 1-3e-6.
- Outputs: `ferm_runs/neo3_e/output/pg_fermions/train16k/` (q_s1234, q_s1235, j_s1234, j_s1235).

Pilot (`MODE=neorex16`, job 66847404, code 3002103 (= 9e1455a on fermions), the plain layer as in
the "16^4 test"; one A100 per run, 27 minutes): the physics, block, ladder, start and K cycle of the "16^4 test" pilot, with the
four new fields at the seeds of the existing runs, so that each pairs with them step by step: qk
(quenched, seed 1234, epoch 37) and jk (joint, 1234, epoch 23) at seed 16400 with o16, i16, q16 and
j16; qkb (quenched, 1235, epoch 37) and jkb (joint, 1235, epoch 23) at seed 16401 with o16b and i16b.
69-72 measured steps (cut 40), 24 attempts per edge and K. (Job 66847289, the first submission,
died in 37 s on a NameError of the `DefectPlaquettes` refactor of e335127 (= 8c5af13 on fermions),
fixed in 3002103 (= 9e1455a): the whole O-REX path with `--wgauge-defect-plaquettes` was broken in between.)
Analysis: `compare_runs.py` (paired with the O-REX run of the same seed; differences RUN − REF,
errors the paired block jackknife), `acceptance_work.py`, `c1_plaquette.py`, cut 40, 4 blocks per
ladder.

| run | A, K = 4 / 8 / 16 | dA against O-REX | Var G / Var G(O-REX) | Var flow_pf | gain (wall) |
|---|---|---|---|---|---|
| qk | 0.676(46) / 0.787(28) / 0.752(23) | +0.185(35) / +0.134(38) / +0.040(14) | 0.361(36) / 0.359(43) / 0.488(44) | 7.3e-3 / 3.8e-3 / 1.7e-3 | 1.213(72) / 0.991(54) / 0.802(15) |
| qkb | 0.727(47) / 0.722(34) / 0.782(42) | +0.162(46) / +0.042(51) / +0.048(66) | 0.439(60) / 0.539(85) / 0.479(42) | 7.3e-3 / 3.7e-3 / 2.0e-3 | 1.131(77) / 0.868(45) / 0.809(43) |
| jk | 0.644(51) / 0.736(23) / 0.751(41) | +0.153(30) / +0.083(29) / +0.039(43) | 0.565(55) / 0.437(64) / 0.583(56) | 2.7e-3 / 1.3e-3 / 6.8e-4 | 1.153(66) / 0.927(40) / 0.800(46) |
| jkb | 0.713(18) / 0.727(41) / 0.801(26) | +0.148(30) / +0.046(62) / +0.067(36) | 0.595(92) / 0.597(73) / 0.604(63) | 2.5e-3 / 1.1e-3 / 5.4e-4 | 1.115(55) / 0.875(78) / 0.829(39) |

How to read the table:
- A, Var G and the ratios are on the steps both runs of a pair reached (the O-REX values there:
  A 0.491(37) / 0.653(42) / 0.712(21) for o16 and 0.565(28) / 0.681(51) / 0.734(25) for o16b).
  G = gauge + flow_gauge − lnJ, per replica, within a direction.
- gain = (A_run / A_ref) / (wall seconds per attempt, run / ref), the measure of `compare_runs.py`.
  The wall time per attempt is 1.22 / 1.63 / 2.45 s for every NEO-REX run, against 1.07 / 1.34 /
  1.86 s for O-REX (time ratio 1.14 / 1.22 / 1.32).
- Pooled over the two seeds: quenched Var G ratio 0.400(35) / 0.449(48) / 0.484(30), dA
  +0.174(29) / +0.088(32) / +0.044(34), gain 1.172(53) / 0.930(35) / 0.806(23); joint 0.580(54) /
  0.517(49) / 0.594(42), +0.151(21) / +0.065(34) / +0.053(28), 1.134(43) / 0.901(44) / 0.815(30).

Reading:
- The trained fields act. Var G falls to 0.36-0.60 of O-REX, against 0.85-0.90 for the 6-epoch
  fields of the "16^4 test". Paired against those fields (same seed, same chains up to the first
  accepted K > 1 swap), the 37-epoch quenched field gives Var G ratios 0.420(55) / 0.438(63) /
  0.547(51) and the 23-epoch joint field 0.675(36) / 0.551(75) / 0.636(52). Against the initial field
  the trained ones give 0.37-0.68.
- The work parts move as in the 8^4 pilot: at K = 4, qk has Var gauge 0.585, Var flow_gauge 0.147,
  Var(−lnJ) 0.373 and Var G 0.237: the layer's gauge change and log J cancel most of the jump
  variance. The joint fields move less (Var(−lnJ) 0.12-0.14 at K = 4).
- The quenched fields do better than the joint ones, but they also had 37 epochs against 23. At equal
  epochs the two losses gave the same training curve, so this is the number of epochs, not the loss.
- Var flow_pf grows with the field (7e-3 at K = 4 for the quenched fields, 1e-4 at 6 epochs), still
  2.5 % of Var W.
- The acceptance moves now. At K = 4, A goes from 0.49-0.57 to 0.64-0.73 in every run (+0.15 to
  +0.19, 3.5-5σ paired). At K = 8 and 16, +0.04 to +0.13.
- Gain per unit cost. At K = 4 every trained run gains: 1.11-1.21 in wall time per attempt. At K = 8
  and 16 the layers' cost (+22 % and +32 % per attempt) eats the gain: 0.87-0.99 and 0.80-0.83. The
  best A per second is NEO-REX at K = 4: 0.70 / 1.22 s for the quenched pool, against 0.53 / 1.07 s
  and 0.67 / 1.34 s for O-REX at K = 4 and 8 (+15 %). This is a proxy: τ_int and C·τ were not measured.
- Exactness. ⟨e^{−W_pair}⟩ over all edges and K (8 time blocks per ladder): qk 0.981(23), jk
  0.953(41), qkb 1.025(36), jkb 0.991(34); per K 11 of the 12 values are within 1.3σ of 1, and jk at
  K = 8 gives 0.887(38) (−3.0σ, ⟨W_pair⟩ − Var W_pair/2 = +0.11(4)), spread over its edges (0.74-1.00).
  The O-REX and initial runs give 1.002-1.038 on the same steps.
- The c = 1 plaquette minus 0.564898(37), in 1e-6: qk −151(130), jk +158(76), qkb +103(121), jkb
  −57(110); trained pool +63(59), against O-REX −24(80). O-REX − trained per rung: χ² 10.5 for 10.
- Outputs: `ferm_runs/neo3_e/output/orex_fermions/neorex16_66847404/` (qk, jk, qkb, jkb).

Cost of the layer (job 66849153, code 3002103 (= 9e1455a on fermions), `MODE=layer16`, 28
minutes):
- On GPU 0, `bench_orex_fermions.py` at K = 4 with every variant and at K = 16 with three. Each
  cell: 20 replicas, 3 repetitions × 10 attempts on the same configurations, so the variants pair
  attempt by attempt.
- On the other three GPUs, paired runs with every option on.
- The same job ran `test_fermions_neorex` and `test_fermions_orex_compact`: 40 tests, OK.

Before the options:
- The phase-3 pilots ran the patch map in torch without CUDA graphs. `DefectPatchFlow` parsed
  `--fused-kernels` and `--cuda-graphs` from `--flow-flags` and dropped them, because main_pt_obc.py
  sets them on the classes in its main(), which the fermion driver never calls. The flow flags in
  run_meta.json of those runs are `--nf-layer-type smearing --use-hyper-smearing
  --hyper-smearing-mode class --hyper-hidden-dim 16 --hyper-depth 2`.
- The block solve of the layer already ran on the 12^4 sub-lattice with the fused hop
  (`--orex-kernel cuda --orex-block-lattice sub`). Only the CG step kernel was missing.
- The map already worked on the cut patch. Its whole-lattice parts are the embedding and the
  index_copy, 0.5 ms per attempt.
- The layer's gauge action change ran on the whole lattice, and steps.csv did not time it (flow_s =
  map + solve).

The options (e335127, = 8c5af13 on fermions), all opt-in, defaults unchanged:
- `--fused-kernels --cuda-graphs` in `--flow-flags` now reach the layer instance
  (`DefectPatchFlow._runtime_options`). The flow record of run_meta.json gives fused_kernels,
  fused_status and cuda_graphs. Graphs are captured per batch shape: one forward/inverse pair per
  shape of the up/down sub-batches.
- `--flow-gauge-plaquettes`: the gauge change on the plaquettes that hold a moved link
  (`rex.DefectPlaquettes(..., links=moved)`). It is exact: every other plaquette has bitwise equal
  links in U and U_new.
- `--flow-cg-kernel`: the CUDA CG step kernel in the layer solves (needs `cg` in
  `--orex-md-kernels`).
- `--flow-tol` already existed (default 1e-12).

Bench at K = 4, seconds per attempt. "Layers" = map / block solve / gauge change; per batched layer
in brackets. Speed-up and max |ΔW| are against t12 on the same attempts. In every cell, 0 of 600
swap decisions and 0 block or Schur acceptances differ from t12.

| variant | protocol | layers | map / solve / gauge | CG it per layer | speed-up | max abs dW |
|---|---|---|---|---|---|---|
| t12 (phase 3) | 0.4143 | 0.1418 (0.355) | 0.0424 / 0.0770 / 0.0224 | 157 | 1 | 0 |
| t10 | 0.4021 | 0.1291 | – / 0.0642 / – | 130 | 1.030 | 1.2e-6 |
| t8 | 0.3905 | 0.1175 | – / 0.0527 / – | 100 | 1.061 | 3.6e-6 |
| t6 | 0.3738 | 0.1010 | – / 0.0362 / – | 67 | 1.108 | 1.3e-3 |
| fused kernels | 0.3812 | 0.1082 | 0.0088 / – / – | 157 | 1.087 | 3.8e-8 |
| fused + graphs | 0.3765 | 0.1037 | 0.0043 / – / – | 157 | 1.100 | 3.8e-8 |
| plaquette set | 0.3925 | 0.1198 | – / – / 0.0002 | 157 | 1.055 | 3.6e-15 |
| CG kernel | 0.4060 | 0.1333 | – / 0.0683 / – | 157 | 1.020 | 7.6e-10 |
| all, 1e-12 | 0.3452 | 0.0726 (0.181) | 0.0043 / 0.0682 / 0.0002 | 157 | 1.200 | 3.9e-8 |
| all, 1e-8 | 0.3242 | 0.0515 (0.129) | 0.0043 / 0.0471 / 0.0002 | 100 | 1.278 | 3.3e-6 |

("–" = as t12.) Notes on the table:
- In t12 the inverse map is 0.032 of the map's 0.042 (forward 0.009, of which ln J is 0.007).
- The rest of the protocol is the same in every row: block trajectories 0.19, Schur 0.083.
- K = 16: t12 1.6050 (layers 0.5683 = 0.1705 / 0.3083 / 0.0895); all 1.3267 (0.2907), speed-up
  1.210, max |ΔW| 1.8e-7; all at 1e-8 1.2415 (0.2055), 1.293, 6.4e-6. Again no decision differs.
- The fused map moves W by 4e-8 because the configurations differ at 1e-16. This also moves the
  block ΔH by 2e-10.

Tolerance knee:
- From 1e-12 to 1e-8 the solve loses 36 % of its iterations, and W moves by ≤ 6e-6, against Var W of
  0.1-1.
- At 1e-6, W moves by 1.3e-3 and ⟨min(1, e^{−W})⟩ by 5e-4. The swap uses W, so an inexact solve is
  a bias at that level, not only noise.
- The knee is 1e-8.

Paired runs: qkf, jkf, qkbf are qk, jk, qkb with `--fused-kernels --cuda-graphs` in the flow flags,
plus `--flow-gauge-plaquettes --flow-cg-kernel` at flow_tol 1e-12 (the "all" row). Outputs:
`ferm_runs/neo3_e/output/orex_fermions/layer16_66849153/`.
- Exactness. The configurations stay bitwise identical through step 20, the first step with a
  layer, and then separate at rounding level. So the runs pair with qk, jk and qkb statistically,
  not step by step. The step-by-step checks are the bench above and `MainDriverTest.test_fast_layer_pair`
  (CUDA: max |ΔW| 9.7e-13, the same decisions).
- Fast against plain, same field and seed: dA +0.020(33) / −0.015(76) / +0.028(22) (qk),
  +0.005(26) / +0.066(26) / −0.009(34) (jk), −0.040(49) / +0.025(22) / −0.005(20) (qkb). Var G ratios
  are 0.91-1.15, each within 1.3σ of 1. Only jk at K = 8 is at 2.5σ paired (2.1σ with the error of
  independent runs).
- Cost per attempt, plain → fast. Wall: 1.218 → 1.148, 1.632 → 1.492 and 2.452 → 2.164 s (×0.94 /
  0.91 / 0.88). Layers: 0.126 → 0.074, 0.251 → 0.149 and 0.503 → 0.297 s, plus the untimed gauge
  change of the plain runs (~0.02 / 0.045 / 0.09 s).
- Layer share of the wall time: plain 12 / 18 / 24 %, fast 6 / 10 / 14 %.
- O-REX reference (o16, o16b): wall 1.072 / 1.340 / 1.865 s per attempt, protocol 0.280 / 0.548 /
  1.073. NEO-REX fast against O-REX: time ratio 1.07 / 1.11 / 1.16 (plain 1.14 / 1.22 / 1.32). The
  fast protocol minus O-REX's is 0.075 / 0.152 / 0.299 s, the layers alone, and 94 % of that is the
  block solve.
- Against O-REX, the quenched pool of qkf and qkbf, at K = 4 / 8 / 16:
  - dA +0.179(24) / +0.089(53) / +0.063(33);
  - Var G ratio 0.445(35) / 0.496(50) / 0.467(52);
  - gain (wall) 1.266(57) / 1.016(51) / 0.936(24), against 1.172(53) / 0.930(35) / 0.806(23)
    with the plain layer.
- jkf against O-REX: gain 1.251(98) / 1.091(50) / 0.907(47), Var G ratio 0.514(51) / 0.434(67) /
  0.569(64).
- A per second: NEO-REX fast at K = 4 gives 0.61 (quenched pool). The best O-REX gives 0.51, at K = 8
  (0.66-0.70 / 1.34 s), so NEO-REX is +19 %. This is still a proxy: τ_int is not measured.

What would cut the layer further (not measured):
- `--flow-tol 1e-8`: −29 % of the layer in the bench, decisions unchanged.
- A warm start of the layer solve. Done since: "Warm start of the layer solve" below (−35 to −40 % of the
  CG iterations at 1e-12).
- The block trajectories (0.19 s of the 0.35 at K = 4) are now the larger part of the protocol, and
  they are the same as in O-REX.

*What caps the acceptance at K = 16* (12 December; existing data only; `analysis/orex_fermions/acceptance_limit.py`,
integrated in fermions: 1bffcea, 52e4c57, 78aa254). The quenched fields cut Var G to 0.40 / 0.45 /
0.48 of O-REX at K = 4 / 8 / 16, but A gains +0.17 / +0.09 / +0.04. Why so little at K = 16?

Verdict. Nothing caps it beyond the Gaussian law of the swap. A follows the absolute variance of the pair
work, A ≈ erfc(sqrt(Var W_pair / 8)), and at K = 16 O-REX already has Var W_pair = 0.50. Halving Var G
takes it to 0.29, and the law turns that into +0.06. The data agree: +0.057(12) in ⟨min(1, e^{−W_pair})⟩
and +0.044(21) in the decisions. The works are Gaussian, the edges share the loss, and the up and down
works are uncorrelated. A perfect gauge flow (G_pair = 0) would reach A ≈ 0.90 at every K: that ceiling is
set by the Schur term (Var 0.06 per pair at margin 5) and, a little, by flow_pf.

Data: o16, o16b (O-REX) and qk, qkb (quenched, 37 epochs, plain layer), steps 40-112 (the steps all four
reached), 48-50 attempts per edge and K. X_pair = X_up + X_down for every part; G = gauge + flow_gauge − lnJ.
Errors: jackknife over seed × ladder × 4 time blocks; differences paired by seed. Edge means:

| K | run | A | A_exp | A_g | ⟨W_pair⟩ | Var W_pair | Var G_pair | Var Schur_pair | Var flow_pf_pair | A, G = 0 |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 | O-REX | 0.528(23) | 0.553(14) | 0.577(13) | 0.69(5) | 1.29(9) | 1.23(10) | 0.045(3) | – | 0.913(5) |
| 4 | quenched | 0.701(31) | 0.700(18) | 0.699(10) | 0.31(4) | 0.61(4) | 0.51(3) | 0.049(4) | 0.015(1) | 0.904(7) |
| 8 | O-REX | 0.667(24) | 0.672(15) | 0.650(12) | 0.34(5) | 0.85(7) | 0.81(7) | 0.057(4) | – | 0.919(5) |
| 8 | quenched | 0.755(22) | 0.748(11) | 0.740(11) | 0.20(3) | 0.45(4) | 0.35(3) | 0.061(4) | 0.007(1) | 0.900(4) |
| 16 | O-REX | 0.723(15) | 0.728(9) | 0.728(8) | 0.24(3) | 0.50(3) | 0.45(2) | 0.064(6) | – | 0.906(6) |
| 16 | quenched | 0.767(19) | 0.785(10) | 0.790(6) | 0.15(3) | 0.29(2) | 0.21(1) | 0.063(4) | 0.0035(3) | 0.901(6) |

The columns:
- A is the mean of the decisions.
- A_exp = ⟨min(1, e^{−W_pair})⟩ is the expectation of the decision given the works, with less noise.
- A_g = erfc(sqrt(Var W_pair / 8)) is the value for Gaussian works that obey Crooks (⟨W_pair⟩ =
  Var W_pair / 2).
- A, G = 0 is ⟨min(1, e^{−(W_pair − G_pair)})⟩ on the same attempts, with flow_pf and Schur as measured.

Paired differences, quenched − O-REX, at K = 4 / 8 / 16:
- dA: +0.174(28) / +0.088(28) / +0.044(21);
- dA_exp: +0.147(28) / +0.076(16) / +0.057(12);
- dA_g: +0.122(14) / +0.090(16) / +0.062(9).

Reading:
- Var W_pair sets A. A_exp and A_g agree within 1.7σ in every cell except O-REX at K = 4 (0.553 against
  0.577, skewness −0.22(12)). ⟨W_pair⟩ = Var W_pair / 2 within errors (quenched, K = 16: 0.147 against
  0.146). At K = 16 the skewness of W_pair is 0.06(8) (O-REX) and −0.12(8) (quenched), and the excess
  kurtosis −0.43(17) and −0.49(16): the tails are, if anything, lighter than Gaussian. So no tail caps A.
- Why the gain shrinks with K. The field removes a similar fraction of Var G_pair at each K (0.59, 0.57,
  0.54 of it), but the absolute amount falls (0.72, 0.46, 0.24), because O-REX's Var G_pair itself falls
  as K^−0.73 (1.23, 0.81, 0.45). Per unit variance the acceptance is more sensitive at K = 16, not less:
  dA_g/dVar = −e^{−V/8} / sqrt(8πV) is −0.24 at V = 0.61 (quenched, K = 4) and −0.36 at V = 0.29
  (K = 16). The small gain is the small absolute variance removed.
- The fermion parts do not grow with the field. Var Schur_pair is 0.045-0.064 in both runs; flow_pf adds
  0.015 / 0.007 / 0.0035. 2 Cov(G, flow_pf + Schur) is +0.02-0.04 (1-2σ). At K = 16 the fermion parts
  are 23 % of Var W_pair with the field (13 % for O-REX); G is still 70 %.
- The pairing loses nothing: the correlation of W_up and W_down of one attempt is −0.02(4) at K = 16, so
  Var W_pair = Var W_up + Var W_down.
- The edges at K = 16 (A_exp). Quenched: 0.72-0.87. The lowest are edges 3, 4 and 7 (0.72-0.74, Var
  G_pair 0.21-0.30), the highest is edge 2 (0.87, Var G_pair 0.09). O-REX: 0.65-0.81. No edge carries
  the loss: the worst edge loses 0.28 against a mean of 0.215, as its Var W_pair predicts.
- Counterfactuals on the same attempts at K = 16, quenched / O-REX:
  - G = 0: 0.901(6) / 0.906(6), Gaussian 0.898 / 0.900;
  - G alone (the fermion parts removed): 0.814(8) / 0.744(6);
  - G at its edge mean (its noise removed, its dissipation kept): 0.836(15) / 0.784(15). This is not a
    reachable value: a work with zero variance and a positive mean breaks Crooks.
- The decisions. At K = 16 the quenched A of 0.767(19) is below A_exp = 0.785(10). This is the noise of
  the decisions: paired dA = 0.044(21) against dA_exp = 0.057(12). The fast-layer runs qkf and qkbf
  ("Cost of the layer" above; statistically independent of qk and qkb) give, against o16 and o16b on
  steps 40-107, dA +0.062(19), dA_exp +0.080(13) and dA_g +0.070(14) at K = 16.

What follows:
- At K = 16 a perfect flow reaches A ≈ 0.90, +0.17 over O-REX (A_exp 0.73). The 37-epoch field gets a
  third of the way (0.785). Another factor 2 in Var G_pair (0.21 → 0.10) gives A ≈ 0.83 (Gaussian, the fermion parts
  fixed). A = 0.85 needs Var G_pair ≈ 0.07.
- At K = 4 the same ceiling is +0.35 over O-REX (0.55 → 0.90-0.91). The field pays most at small K, as the gain
  per second already showed.
- The data settle the question; no new measurement is needed for it. τ_int is still not measured.

*Warm start of the layer solve* (12 December; `FermionNEOREX(flow_warm_start=True)`, `--flow-warm-start`,
opt-in, default off; integrated in fermions: 65a9a8d, 35b1b13, 77fa333; bench job 66870629,
`MODE=warm16`).

Verdict. Keep it, at `--flow-tol` 1e-12. On top of every other layer option it cuts the CG iterations of
the layer solve by 35 % (K = 4) and 40 % (K = 16), the layers by 23 % and 28 %, and the attempt by 5 % and
6 %, with |ΔW| ≤ 2.4e-8 and no decision changed. At 1e-8 it cuts more (−55 % and −64 % of the iterations),
but its |ΔW| grows to 1.5e-4, 25 times that of the solve from zero at 1e-8 (see "Accuracy").

Which vector. χ = D̂^†ξ is drawn at the input links (D̂ = D̂_Λ(U), D̂′ = D̂_Λ(U′)), and the work needs
S_Λ(U′, χ) = χ^†(D̂′^†D̂′)^{−1}χ.
- The default solves X = (D̂′^†D̂′)^{−1}χ from zero and takes χ^†X. The input-links counterpart of X is
  (D̂^†D̂)^{−1}χ = D̂^{−1}ξ, which costs a solve of D̂: no free guess there.
- The same action is |Y|² with Y = D̂′^{−†}χ, the solution of the adjoint normal equations
  D̂′D̂′^† Y = D̂′χ (hermitian positive definite, the spectrum of D̂′^†D̂′). At the input links this
  solution is D̂^{−†}χ = ξ, the draw itself. The option starts CG there.
- The initial residual D̂′(D̂ − D̂′)^†ξ lives on the sites that the hops of the moved links reach, and is
  zero for an identity layer (which then needs no iteration: tested).
- The reverse direction (the inverse map) is the same code: χ is drawn at the input of whichever map is
  applied. So is the residual class.

Implementation (`neorex.py`, `flow_pf`). ξ is recorded from the term's own refresh (its one call of
`operator(V).apply_dagger`), so the draws and the stream are unchanged; the refresh action is checked to be
|ξ|². The solve is the term's own `_solve` (precision, freeze, CG step kernel, convergence check at
flow_tol, stats) with the right-hand side D̂′χ, the guess ξ and the operator D̂′D̂′^† (`_AdjointNormal`, which
forwards nothing else) swapped in for the call and restored after it.

Exactness. The guess changes only where CG starts. The value is that of a converged solve (the true
residual within the tolerance limit, else the term raises), the same function of (U, U′, χ) as the default
to the solver tolerance; ξ is a function of (U, χ) alone, never of another replica, an earlier layer or
the batch (the freeze makes each sample's solve its own). So the work, the decisions and detailed balance
are those of the default up to the tolerance, as with `--block-action-guess`.

Tests (`test_fermions_neorex`, `WarmStartTest` and `WarmStartSubTest`, 4 tests each, and
`MainDriverTest.test_warm_start_pair`; job 66870629: 36 + 14 tests of the two NEO-REX files, OK):
- 2D, full and sub-lattice, a weak layer (ρ ≈ 0.01) on a batch of two replicas up and two down, K = 4 and
  2: the links, labels, gauge, flow_gauge, lnJ, Schur and block records and the flow stream bitwise equal
  to the solve from zero, flow_pf and W to 1.4e-14. CG iterations per replica (sum over the 4 layers) 66-69
  → 54-57, every replica in both directions. The test layer of the other tests (ρ ≈ 0.15): 66-69 → 59-61.
- Identity layer: 0 iterations, |flow_pf| < 1e-13. K = 1: no layer, no draw, no solve with the option;
  one layer (flow_at_k1): equal records, fewer iterations. The term's state is restored (χ, no guess).
- Driver (CUDA, 8^4 pilot geometry, sub-lattice, fused hop, mixed precision, CG kernel): the same
  decisions, chains and records, |Δwork| = |Δflow_pf| = 4.9e-10; layer CG iterations 495 → 138 (a cold
  start: links near the identity). Without --flow the flag is refused.

Bench (job 66870629, `MODE=warm16`: `bench_orex_fermions.py` with the quenched field q_s1234, K = 4 on one
A100 and K = 16 on another; every variant with the fast layer of "Cost of the layer": fused map, CUDA
graphs, plaquette set, CG kernel; w = with the warm start). Seconds per attempt; per batched layer in
brackets; |ΔW| and decisions against the variant without the warm start at the same tolerance:

| K | variant | protocol | layers | solve | CG it per layer | max abs dW | decisions differ |
|---|---|---|---|---|---|---|---|
| 4 | all (1e-12) | 0.3456 | 0.0727 | 0.0682 (0.171) | 156.6 | – | – |
| 4 | all, w | 0.3285 | 0.0558 | 0.0514 (0.129) | 102.3 | 1.4e-8 | 0 of 600 |
| 4 | all8 (1e-8) | 0.3243 | 0.0515 | 0.0470 (0.118) | 99.8 | – | – |
| 4 | all8, w | 0.3043 | 0.0313 | 0.0269 (0.067) | 45.0 | 8.9e-5 | 0 of 600 |
| 16 | all (1e-12) | 1.3305 | 0.2910 | 0.2733 (0.171) | 156.4 | – | – |
| 16 | all, w | 1.2479 | 0.2098 | 0.1921 (0.120) | 93.9 | 2.4e-8 | 0 of 600 |
| 16 | all8 (1e-8) | 1.2452 | 0.2059 | 0.1881 (0.118) | 98.8 | – | – |
| 16 | all8, w | 1.1516 | 0.1122 | 0.0945 (0.059) | 35.9 | 1.5e-4 | 0 of 600 |

("solve" is the pseudofermion part of the layer: the refresh and the solve.) The rows without w reproduce
job 66849153 (0.3452 / 1.3267 and 0.3242 / 1.2415 s there). No block or Schur acceptance differs. At K = 16
the iterations fall more than at K = 4: each layer moves the links less, so the start is closer.

Accuracy. The default estimate χ^†X of CG from zero is variational: its error is the squared energy norm
of the solution error, second order in the residual. |Y|² is first order (2 Re Y^†e). So at equal
tolerance the warm start is less accurate: at 1e-8 the rms ΔW is 3.7e-5 (K = 4) and 6.8e-5 (K = 16)
against 1.0e-6 and 2.6e-6 for the solve from zero, and ⟨min(1, e^{−W_pair})⟩ moves by −1.6e-6 and
−1.7(1.3)e-5. At 1e-12 it is 5e-9 and 9e-9 rms, the level of the fused map (3.9e-8). The tolerance
knee of the warm start is therefore about two decades tighter than the 1e-8 of the solve from zero. At
about 14 iterations per decade (102 → 45 from 1e-12 to 1e-8 at K = 4), 1e-10 would give ~75 iterations
with |ΔW| ~1e-6, below the 1e-8 solve from zero in both (not measured).

Cost against O-REX (wall seconds per attempt, O-REX 1.072 / 1.865 at K = 4 / 16; NEO-REX = O-REX + the
layers of the bench): fast layer at 1e-12 1.068 / 1.156; with the warm start 1.052 / 1.112; at 1e-8 without
it 1.048 / 1.110; at 1e-8 with it 1.029 / 1.060. At 1e-12 the warm start gives the cost of the 1e-8 solve
from zero with 250 times smaller |ΔW|. The paired runs of "Cost of the layer" gave 1.07 / 1.16 for the
first entry, so the ratios are consistent. With the quenched gain of those runs (1.266 at K = 4, wall),
the warm start at 1e-12 adds ~1.5 %.

A difference-form solve (for δ = Y − ξ, the change D̂′ − D̂ supported on the 226 moved links) is not more
promising. In Krylov terms CG from ξ is already CG from zero on the localised residual for δ, the same
iterations. What a separate form could add is an absolute stopping rule matched to the |ΔW| needed
(~1e-6, instead of tol × |D̂′χ|) and complex64 for δ (|δ| ≪ |ξ|); flow_pf = 2 Re ξ^†δ + |δ|² is still first
order in the error of δ. A solve restricted to a region around the moved links would not be exact (δ
decays with the quark mass, but the action needs the solve on Λ). The tolerance of this warm start is the
simpler knob.

*Not done.*
- A longer 16^4 training. The 37-epoch (quenched) and 23-epoch (joint) fields above cut Var G to
  0.36-0.60 of O-REX, and the PINN variance was still falling at the end. The 8^4 fields had 215
  epochs.
- The residual class in a run: it is accepted by `DefectPatchFlow` and exact in the tests (job
  66844621, "NEO-REX with fermions: residual class" below), but no residual field has been
  trained on dynamical chains or run in a pilot.
- Training against this work. The 5d fields are trained with the 5d losses on the dynamical
  chains; neither loss contains flow_pf or the Schur term.
- Option 2 with layers. A deterministic map followed by a Schur accept/reject is not a valid kernel
  as it stands.
- Making the fast layer the default. The options are validated (bench, paired runs, unit tests of
  job 66849153), and the whole suite has since run on a198967 (job 66852116: 1044 tests, 0
  failures).
- The warm start at --flow-tol 1e-10 (expected ~75 iterations, |ΔW| ~1e-6), and as the default.
- τ_int and C·τ.

**NEO-REX with fermions: residual class** (`DefectPatchFlow` with `--nf-layer-type residual`;
`main_orex_fermions.py --flow ... --flow-flags "--nf-layer-type residual --residual-mode class
--residual-n-pt 1 --residual-eta-mode hyper"`; tests in `test_fermions_neorex_residual`).

*Verdict.* A residual-class field (the reference network of the pure-gauge work: class mode,
residual_n_pt 1, hyper η) runs through `FermionNEOREX` the way the smearing class does. It is exact
in the tests (job 66844621). No residual field has been trained on dynamical chains, and none has
been run in a pilot.

*What differs from the smearing class.*
- The inverse is a fixed point (`sun.invert_left_update`, one per masked update in reverse
  order). It stops when max |X(U)U − U′| ≤ tol, or after max_iter iterations. The adapter passes
  `--flow-inverse-tol` (default 1e-12) and `--flow-inverse-max-iter` (default 100) to the layer.
  It raises when the layer does not converge, when the layer reports no residual, or when the
  residual is above tol. The smearing class calls its inverse exactly as before unless one of the
  two options is given.
- run_meta.json "flow_inverse" holds the number of calls, the largest residual and the largest
  number of iterations.
- The patch buffer is b = 2 + n_pt = 3. It widens what the layer reads (a 6 × (L_d + 6)³ patch),
  not what it moves. The defect needs 3 ≤ t ≤ T − 3 and 3 ≤ s ≤ L − L_d − 3. At 8^4 with L_d = 2
  that is t = 3-5, s = 3 only (the pilot geometry, t = 4, s = 3, fits). At 16^4 it is t = 3-13,
  s = 3-11, so t = s = 8 fits.
- The moved links are those of the smearing class: the same 226 at L_d = 2. The class-mode layer
  changes the 104 c-dependent links among them.
- The block rule is therefore the same for both classes. Moved links have endpoints at t − 1 and t,
  and at s − 1 ... s + L_d in each spatial direction. A cubic block of side b_blk, centred by
  `defect_block_origin`, holds them at margin m iff floor((b_blk − L_d)/2) ≥ m, that is
  b_blk ≥ 2m + 2 at L_d = 2. At 16^4 with the defect at t = s = 8 (checked for b_blk = 4-15):

  | b_blk | 4-5 | 6-7 | 8-9 | 10-11 | 12-13 | 14-15 |
  |---|---|---|---|---|---|---|
  | largest margin | 1 | 2 | 3 | 4 | 5 | 6 |

  So the 10^4 block at margin 4 and the 12^4 block at margin 5 both hold the layer.

*Tests* (`test_fermions_neorex_residual`, 14 tests, 94 s; job 66844621, together with the 22 of
`test_fermions_neorex`).
- 2D (the `test_fermions_orex` setup): the test layer is `ResidualNormalizingFlows` (hyper, n_pt 1,
  hyper η, network moved off its initialisation) on the 12 active links.
  - log J = −1.1031917099 against −1.1031917107 from central differences on the 96 coordinates.
    The mutant with the sign of log J flipped is off by 2.2.
  - Structure: the records, the work identity and the inactive links pass. The round trip on a
    mixed batch gives |V − U| 5.4e-13, |w_F + w_R| 4.9e-13 and log J_down = −log J_up to 1.0e-13,
    with 16-20 fixed-point iterations. The mutants are caught: the forward map going down gives
    |V − U| = 0.36, and the inverse at the upper point gives 0.039. An inverse stopped after one
    iteration raises.
  - Jarzynski on 640 exact samples, with Var W 0.67-0.71 and Var lnJ 0.25-0.28: up K = 4 is 0.03σ,
    down K = 4 is 1.3σ, one layer at K = 1 is 0.9σ, and the closed protocol gives 1.011(27). The
    log-J-sign mutant is off by 17-58σ. The forward-map-going-down mutant is not visible here
    (1.2σ), and cannot be: Jarzynski holds for any bijection with its own log J. Only the pairing
    with the partner needs the inverse, and the round trip checks that.
- 4D (6 × 8³, L_d = 2, t = s = 3): the adapter, loaded from the CNF field and from the converter's
  file, gives bitwise the main_pt_obc `ResidualDefectSNFProtocolLayer`, forward and inverse. The
  inverse reaches a residual of 4.4e-16 in ≤ 8 iterations.
  - Against `_run_nf_block` on a mixed batch, the links agree to 2.2e-16 and the work to 8.5e-12.
    The log-J-sign mutant is off by 2.9.
  - Round trip: |V − U| 8.8e-15 and |w_F + w_R| 9.6e-14. With the forward map going down they are
    0.049 and 1.4.
  - The tolerance is honoured, and a 1-iteration limit raises. A missing residual, or one above
    tol, raises too.
- Support:
  - the buffer-3 cuts at 8^4;
  - at 8^4, the 6^4 block holds the layer at margin 2 and refuses it at margin 3;
  - the 16^4 table above.
- Driver (CUDA): a residual CNF field with `--flow-inverse-tol 1e-13` gives the outputs and
  run_meta "flow_inverse", and margin 3 is refused. As in the smearing driver test, the cold
  start leaves the patch at the identity on these few steps: the inverse converges at iteration 0,
  and Var flow_pf is about 2e-25. This test checks the plumbing only.

*Training a residual field with fermions (5d), from the code only.* `main_pg_fermions.py` accepts
`--architecture defect-hyper-residual --residual-mode class --residual-n-pt 1
--residual-eta-mode hyper`:
- `validate` uses the buffer 3 of `cnf_io.defect_patch_buffer`.
- `build_cnf` gives `DefectResidualDrift`, whose `.defect` and `.buffer` select the patch-local
  action.
- The fermion loss uses only `field.drift`.

Nothing is missing in the code. Only option parsing has run with this architecture and fermions.
PG training at 16^4 has run since, for the smearing class only ("16^4 test", job 66842708, and
"16^4 test with the fast sampler", job 66846171, above). The cost and memory of a residual field
at 16^4 are not measured, and a real training needs the production QOS (the debug limit is 30
minutes). The command, at 16^4 with the defect at t = s = 8 and L_d = 2:

    MODE=train START=/leonardo_work/INF26_sft/ecellini/ferm_runs/orex16_e/output/thermalise16/66380032/hmc/checkpoint \
      OUT=output/pg_fermions/pgf_16x16_t8s8_residual_class EPOCHS=<n> \
      sbatch --chdir=<worktree> -J ferm-pg16-res job/debug_pg_fermions.sh \
      --T 16 --L 16 --time-slice 8 --space-slice 8 --n-steps 10 \
      --architecture defect-hyper-residual --hyper-smearing-mode shared --residual-mode class \
      --residual-n-pt 1 --residual-eta-mode hyper

The flags after the script override its 8^4 PHYSICS and FIELD. `--hyper-smearing-mode shared` undoes
FIELD's class, which `validate` refuses for a residual architecture. The NEO-REX run would then add
`--flow <OUT>/cnf_checkpoint.pt --flow-flags "--nf-layer-type residual --residual-mode class
--residual-n-pt 1 --residual-eta-mode hyper" --defect-time-slice 8 --defect-space-slice 8
--block-size 10 --margin 4` (or 12 and 5).

*Not done.* A residual PG field on dynamical chains; a run; the cost of the fixed point at 16^4.
The fermion driver uses the torch path of the layer: it never turns on main_pt_obc's
`--fused-kernels`.

## 6. Known limitations and TODO

The list of planned work and open decisions is `TODO_fermions.md` at the top of the repository;
this section keeps the limits of the code.

- **RHMC at am = 0.05 (§5g).** On 4^4 the RHMC plaquette is 4.1(1.8)e-4 below the exact HMC
  (−2.35σ; 128 chains, 1113 measured RHMC and 4290 exact trajectories; log det −2.4σ, ψ̄ψ +2.4σ),
  while am = 0.1 agrees within 0.6σ. The exact tests (`test_fermions_rhmc_exact4d`, job 66379910)
  pass at both masses, and the paired difference against the exact chain is −0.8(3.1)e-4. So a
  fluctuation is the likely reading, but a 4e-4 bias is not excluded. To settle it at 4σ: about 3×
  the present data on both sides, about 8 more four-GPU debug jobs with one exact lane and three
  RHMC lanes of 384 chains each. Part E of `job/debug_rhmc_validation_fermions.sh` continues every
  chain into its next free file (`E_FROM`, `E_LANES`).
- **Exact comparison and determinant normalisation.** The HMC against `ExactMetropolis` test
  (`hmc_fermions`, κ = 0.22 on 2D 4×4) does not resolve N_f = 2 against N_f = 1 by itself. An HMC
  with S_pf and its force halved passes it at this statistics. The normalisation is pinned
  separately by `StochasticEstimatorTest` and `ForceExpectationTest` in `test_fermions_pseudofermion`.
  At κ = 0.12 the fermion effect is below the errors in 2D.
- **Jarzynski power.** In β the work is gauge-only, so the β test gets its power from a quenched
  reference at > 2σ of the paired jackknife (3σ would need about 4× the statistics). The NE-MCMC
  errors use snapshots 3 trajectories apart on the same chains and may be slightly underestimated.
- **Reversibility with warm start.** With `reuse_guess=True` (the default) CG starts from the
  last solution. The trajectory is then reversible only to the solver tolerance.
  `--no-reuse-guess` starts CG from zero. Even then reversibility is only O(solver tolerance) in
  general: CG iterates stop being smooth in U once orthogonality is lost. The reversibility to
  rounding seen in the tests relies on CG converging in about 20 iterations. The staggered action
  solves in a fixed, warm-started order, so its results do not depend on call order beyond the
  tolerance.
- **Batch cost.** The batched solvers iterate until the slowest sample converges, and
  `cg_iterations` counts that maximum. Per-sample counts are kept separately.
- **Staggered refresh.** It costs one extra solve per trajectory (S_pf at the refresh links is not
  χ†χ). `StaggeredPseudofermion` is N_f = 4 in 4D; N_f = 2 in 4D is the RHMC term of `rhmc.py`.
- **O(V) swap table.** `swap_action_difference` builds each of the n_rungs columns from a sum
  over the whole lattice of (w_old − w_new) Re tr U_p. The terms vanish beyond the plaquettes that
  touch the defect, so this is O(n_rungs·V) work that could be restricted to the defect halo.
  It is cheap compared with a solve, but it scales with V. The O-REX protocols do not use it; their
  W_gauge jumps take the same restriction with `--wgauge-defect-plaquettes` (`rex.DefectPlaquettes`,
  §5j).
- **O-REX attempt (§5j).** The fast attempt is the driver's default since 12 December (§5j
  "Defaults"); `--reference` gives the whole-lattice block updates of before. The bitwise-equal dH of the
  block force tolerances 3e-5 and 1e-4 at 8^4 is explained there (the same convergence check of the
  inner CG; not a bug).
- **`rex.py` on CUDA.** `FermionREX` is device-safe (bookkeeping and swap uniforms on the CPU,
  table moved there); it has run on an A100 in the single-process driver (with `--fast --kernel
  cuda --md-kernels all` in the ladder pilot of §5). The distributed path (`FermionREXTarget`) is
  tested only on Gloo/CPU.
- **Hasenbusch.** On 2D 4×4 the two-term HMC gives no cost saving at equal acceptance. In
  `main_hmc.py --kappa-heavy` only (not in `QCDAction`, the REX drivers or the SNF layers); with the
  fused terms on an A100 it loses at 8^4 and gains at most about 10% at 16^4 (§5b, "Fused
  Hasenbusch").
- **CUDA in general.** `main_hmc.py` (reference, `--fast`, fused kernels) and the SNF/REX drivers
  (reference) have run on a GPU (A100); the fast path has run in the SNF pilot (`--fast`, §5), in the
  single-process REX driver and in the O-REX driver (fused kernels, §5, §5j).
  Generators must be on the device (`torch.Generator(device=U.device)`). `stats["acceptance"]` syncs once per trajectory.
- **Exact tools.** `ExactMetropolis` recomputes a dense determinant per proposal, which is
  practical only up to about 2^3×4 in a unit test. Exact log det on 4^4 even-odd is 1536² and
  feasible. On 8^4 (24576², 9.6 GB) it is planned on A100 but untested.
- **SNF layers.**
  - Only pure-gauge layers; φ is held fixed across a layer and resampled per trajectory, with no
    flow on φ.
  - `FermionLayerBlock` raises if a layer returns a nonzero dQ.
  - `PseudofermionAction` handles, by exact type, the reference and fast Wilson terms, the
    reference and fast staggered terms and their parametric subclasses; Hasenbusch heavy/ratio
    terms (reference and fast), clover, DD-HMC blocks, the fused-kernel term and any other subclass
    raise TypeError (before 20 November `FastRatioWilsonTerm` was taken for the plain fast term and
    returned Re φ†X with the plain force, silently). It is differentiable once: the saved force is a
    constant, so a second derivative would miss dF/dU; `create_graph=True` raises.
  - Bijectivity: each masked stout update is guaranteed to be a bijection only for
    |ρ| < 1/(2(D−1)) (1/6 in 4D, `snf_layers.stout_rho_bound`; contraction of the staple sum);
    above it the map can fold with a finite log J and no error (a cold 4D configuration at
    ρ = 0.2: two inputs differing on one link share an image, unit test), and Jarzynski fails
    silently. Nothing is clamped (that would change what is trained): `layer_diagnostics` reports
    max |ρ| against the bound, and for the residual kinds a heuristic contraction estimate
    |d_i|/N Σ_f (|lin_f| + 2 Σ_j |H_fj|), equal to the stout ratio of the equivalent stout map
    when the features are real and there is no quadratic term (the layer is then exactly a stout map
    with ρ = d lin/N); norm constants of the quadratic term and the non-unitary convolved staples
    (n_pt > 0) are not tracked. The driver records both and warns once (training, evaluated flow)
    when the ratio is ≥ 1, whatever `--residual-coeff-max`.
  - The legacy SU(2) stout log-Jacobian is doubled, as in `Flow._full_logdet`. This is not the
    exact Haar log-Jacobian (relative error ~1e-3 at ρ = 0.01-0.1), so SU(2) stout SNF is only
    approximately Jarzynski-exact. SU(3) is exact (dense Haar Jacobian to 1e-10: 2D stout and
    signed stout, 4D 2^3×4 signed stout with a batch of 2 and both signs of ρ, residual kinds).
  - Residual layers of the SNF driver (`--layers residual`): SU(3) and the full periodic lattice
    only (no cropped defect patch, no `residual_mode=class`; the residual class runs as the NEO-REX
    layer, §5j "NEO-REX with fermions: residual class"); 4D mask mod 4 is tested only through the 2D Jacobian checks (a dense
    4^4 Jacobian is too large for a unit test). Up to 14 November the fermionic `--layers residual`
    was the hyper parameterisation with raw (λ_i, forward-difference) conditioning; it is now the
    static one (pure-gauge spelling), and such old flows are refused by `--load-flow`.
  - The stout layer uses |ρ|, whose gradient vanishes at ρ = 0, hence the library default
    ρ = 1e-3. `--layers smearing_signed` (`snf_layers.SignedCouplingLayer`, a `Smearing` subclass
    with a signed ρ; the map and its exact log-Jacobian are linear in ρ through the staples, checked
    against the dense Haar Jacobian at negative ρ) starts at the identity with `--rho-init 0`
    and trains; it is the driver's default since 20 November. `--lr-warmup k` ramps the learning
    rate linearly over k steps.
  - Adam's first steps move every parameter by about lr whatever the gradient: with lr = ρ_init
    (the 14 November GPU pilot, lr = ρ_init = 1e-3) step 0 sends each ρ to ≈ 0 or ≈ 2ρ_init.
    `param_abs_mean` in training.csv is the value the step's flow ran with (before its optimizer
    step; before 14 November it was logged after it, which is why the pilot showed 1.5625e-4 =
    5 × 2e-3 / 64 at step 0). The driver now refuses `--layers smearing` with lr ≥ |ρ_init|.
  - The protocol is a list of floats; per-configuration (B,) protocols are accepted by the
    NE-MCMC only.
- **Pool correlation.** The SNF driver's consecutive batches are correlated through the pool's
  autocorrelation (`--n-between`), as in `main_nemcmc_snf.py`.
- **Open questions from the plan.**
  1. The β interval 5.45 → 5.6, to fix after measuring t0.
  2. Whether to build the 2D Schwinger test bed.
  3. Clover is implemented and runs in `main_hmc.py --csw` on the reference path (§5f). Open:
     whether to use it in production, at which (non-perturbative) c_sw, and a fast path for it.
  4. Whether to run the 12^3×24, κ = 0.156 check (about 1 A100 day), after the phase-1 cost
     measurement.
  5. Further work: Hasenbusch on larger lattices, DD-HMC in production (§5c), Grid reference runs, and the
     convention-alignment checklist (κ, plaquette normalisation, τ_int).
