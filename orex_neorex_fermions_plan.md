# O-REX and NEO-REX with dynamical fermions: plan for the next agent

> **Archived plan (12 December 2026).** Superseded by `doc/fermions.md` (what the code does, with
> its results; O-REX and NEO-REX in section 5j) and `TODO_fermions.md` (what is open). Kept as the
> history of the work; its statements are not updated and some are out of date.

Written on 4-5 December 2026 by the session that built the fermion branch, for an agent that starts
without its context. Everything here was agreed with the user (Elia) on 4 December unless marked
"proposal". History and older decisions: `fermions_plan.md` (Italian; read only its last two
sections). Conventions and module map: `doc/fermions.md`.

## 1. Goal

A proof of principle that O-REX and NEO-REX work with N_f = 2 Wilson fermions: the out-of-equilibrium
swap between neighbouring defect rungs is exact, its acceptance and work behave as in pure gauge,
and a trained flow (smearing and residual layers) improves them.

- Parameters: beta = 5.6, kappa = 0.153, plaquette gauge action, unimproved Wilson. This is our
  validation point (openQCD plaquette 0.5661(5) at 8^4; ours 0.56626(14), later revised to
  0.566053(54) from the long run of `doc/fermions.md` §5b) and the base point of
  model C in arXiv:2401.10874 (Abbott et al.: beta 5.60, kappa 0.153 -> 0.1545, trained at 4^4,
  evaluated at 8^4).
- The defect (open/periodic interpolation, coupling c in [0, 1] on a L_d^3 defect) is ONLY in the
  gauge action (Bonanno et al. arXiv:2404.14151). Fermions stay (anti)periodic at every rung, so
  the fermion determinant does not depend on c and a plain REX swap costs no solve.
- Sizes: 4^4 with everything exact (reference), 8^4 (pseudofermions; the dense global determinant
  only as a sampled check), 16^4 (pseudofermions; the case that matters).
- NOT in this plan: kappa flows, the UV-filtered pseudofermion term, a flow on phi (set aside by the
  user on 4/12), staggered / clover / RHMC (the other session validates them on GPU), the
  n_rep x n_step production scan (next session, after the user sees that the method works).

## 2. What exists (branch `fermions`)

State on 5 December 2026: `fermions` contains everything; `wip/snf` and `wip/rex` are integrated
(their content is in commits c11f9b7, 8b88a80, 724f12d, b229c3b) and no work branch is pending.
Last whole-suite run: job 66238339 on Leonardo (the REX commits on f9dd88d), 699 tests, 16 skipped,
1 failure: `test_fermions_rex_distributed ... test_own_files_only_and_restart_before_first_checkpoint`
hung until its 600 s limit. It passed three times out of three when rerun alone on the final REX
commit (job 66239833) and the distributed driver is unchanged; the suspected cause is the test's
`_free_port()` (the port is released before the ranks bind it, with 16 test files in parallel).
Unproven and OPEN: if it shows up again, fix the test helper. The SNF commits were tested in job
66238134 (18 files, 170 tests, green).

- HMC: `main/main_hmc.py --fast --kernel cuda --md-kernels all` (fused CUDA hop and MD kernels).
  0.861 s per trajectory at 8^4 batch 16, 12.76 s at 16^4 (A100); solves are 90% of a 16^4
  trajectory. Solver profile and ranked speed-ups: `doc/fermions_solver_profile.md` (summary in section 4).
- REX with fermions: `src/neoqcd/fermions/rex.py` (`FermionREX`, `swap_action_difference`,
  `bc_action_difference`), drivers `main/main_rex_fermions.py` (single process, all rungs in one
  batch) and `main_rex_fermions_distributed.py`. 8^4 pilot: L_d = 2 with 10 uniform rungs exchanges
  (acceptances 0.58 -> 0.28, 16-17 round trips in ~575 steps); L_d = 3 needs the optimal ladder
  (Lambda = 19.00(9) against 10.87(6)): with it the acceptances are flat, 0.37-0.41 at L_d = 2 and
  0.27-0.32 at L_d = 3, at the same cost per step (0.053-0.058 s per replica-trajectory with
  `--fast --kernel cuda --md-kernels all`). `main/optimal_ladder.py` reads the fermionic history;
  `job/debug_rex_fermions_ladder.sh` is the uniform -> optimal ladder pilot; `--start-repeat` tiles
  a thermalised configuration to a larger lattice.
- SNF with fermions: `snf.py`, `snf_layers.py`, `main/main_snf_fermions.py`,
  `job/debug_snf_pilot_fermions.sh`. On a beta protocol at 4^4 the flow raises the ESS from
  0.23-0.34 to 0.41-0.58; the pseudofermion part of the layer work is at most 1.2% of Var W (good
  news for flow layers in NEO-REX); longer training does not help (the loss plateaus in 10-30
  steps); on a kappa protocol there is almost no gain.
- DD-HMC: `src/neoqcd/fermions/ddhmc.py`, `fast_ddhmc.py` (`BlockDecomposition`, `DDOperators`,
  `BlockTwoFlavour`, `SchurTwoFlavour`, `MaskedActionTerm`), `main_hmc.py --dd-blocks`. Validated
  at 8^4 with 4^4 blocks (P = 0.56678(43)). It decomposes the lattice into a regular grid of equal
  blocks; "one block around the defect + the rest" does not exist yet.
- Exact determinant: `src/neoqcd/fermions/exact.py` (`assemble_even_odd`, `log_det_two_flavour`,
  `ExactMetropolis`): dense, for tiny lattices and for blocks.
- PG training with fermions: `src/neoqcd/fermions/pg.py`, `main/main_pg_fermions.py`. 8^4 pilot:
  the flow raises the swap acceptances (e.g. 0.40 -> 0.67) and the QUENCHED loss (no solve) gives
  the same acceptances within errors as the loss with the fermionic term. Train with the quenched
  loss first.
- Pseudofermion-noise tools: `pf_noise.py`, `main/measure_pf_noise_fermions.py`,
  `doc/pseudofermion_flow.md`. Result to remember: for a map confined to a block, the variance of
  the Schur term relative to the block term is 0.03 when the map stays at distance d >= 2 from the
  block boundary and 0.74 at d = 1. Hence the block must leave a margin of two sites around every
  link the protocol touches.
- Pure-gauge O-REX / NEO-REX (do not edit; reuse by composition): `src/neoqcd/distributedPT.py`
  (`OutOfEquilibriumParallelTempering`: `_run_orex_protocol`, `_accept_orex_work`, protocol box cut
  and paste; `NEOREX`, `NEOREXProtocolWrapper`), driver `main/main_pt_obc.py --algorithm
  orex|neorex|trex`, flows in `flow.py`, `smearing.py`, `fused_smearing.py`, `fused_residual.py`,
  PG training in `cnf_training.py` / `main_cnf_rex.py`. The reference network of the pure-gauge
  work is the residual class, n_pt1, hypernetwork eta, 16x2 uniform.

## 3. The physics to get right

Target at rung c: p_c(U) ∝ exp(-S_g^c(U)) det(Dhat^dag Dhat)(U). An O-REX swap proposal drives a
replica from c_i to c_{i+1} (and its partner back) through n_step protocol points; at each point
the coupling changes (work increment = Delta S_g^c, gauge only, local to the defect) and then an
update that leaves the current intermediate distribution invariant acts on the links of a box
around the defect. In pure gauge that update is heat bath + overrelaxation in the box. With
fermions the update must respect the determinant, and the determinant is not local. Decompose
around a block Lambda that contains the box: det D = det D_Lambda · det D_rest · det R, with R the
Schur complement. If the active links are those that do not touch the block boundary, det D_rest
is constant during the protocol and only det D_Lambda and det R change.

Three ways to treat det R, all to be tried (user, 4/12), cheapest first:

1. **Schur term once in the work** (proposal of this session; check the derivation independently
   before coding). Extended state (U, phi) with phi = R(U_0) eta drawn at the start of the
   protocol and held fixed (corrected on 5 December: an earlier version of this plan had
   phi = R^dag eta, which matches S_Schur below only if R is normal). Intermediate distributions pi_t(U, phi) ∝ exp(-S_g^{c(t)}(U))
   det D_Lambda^2(U) g(phi): the protocol updates are BLOCK-ONLY (no global solve). End points are
   the true joint distributions. Then
   W = W_gauge + S_Schur(U_last, phi) - S_Schur(U_0, phi),  S_Schur = phi^dag (R R^dag)^-1 phi,
   where S_Schur(U_0, phi) = eta^dag eta costs nothing: one global solve per protocol and per
   replica. The swap is accepted on the sum of the two works as in pure-gauge O-REX. Price: the
   noise of the Schur term enters the work (small if the margin is d >= 2), and the block-only
   intermediate distributions are not the true ones, so the protocol is less adiabatic.
   MEASURED on 5 December at 8^4 (`doc/fermions.md` section 5h, `main/measure_orex_schur_fermions.py`):
   the Schur noise is 0.6 times the gauge-work variance for a 4^4 block (32 of the 104
   defect-dependent links in its margin-2 core) but 9-14 times for 6^4 (all 104 links), and
   84-100% of it is estimator noise. As written, this option is viable only with the 4^4 block.
2. **Block-only updates, Schur accept/reject after every update.** Same phi construction, applied
   per update: propose with a block-only kernel, accept with exp(-Delta S_Schur). Intermediate
   distributions are the true ones; one global solve per protocol step.
3. **Schur force in the block molecular dynamics** (what DD-HMC does): the block HMC of every
   protocol step carries the Schur pseudofermion force. Exact intermediate distributions, no extra
   rejection, several global solves per protocol step.

Block-only kernels, in order of preference:
- 4^4 block: even-odd block matrix of dimension 1536; 6^4: about 7800. The EXACT block determinant
  is cheap (batched dense LU on GPU), so the block part needs no pseudofermion: HMC in the block
  with the exact force Tr[D_Lambda^-1 dD_Lambda], or link Metropolis with rank-24 determinant
  updates. No pseudofermion noise from the block.
- Larger blocks (8^4, dimension ~24600): block pseudofermions with the existing `BlockTwoFlavour`.

Between swap sweeps every rung is updated with whole-lattice HMC, as in the REX driver.

NEO-REX: a flow layer acting on the box changes U, so its work increment is Delta S_g - log J plus
the change of the fermion weight: exact block determinant difference, plus the Schur term of the
option in use. Keep every flowed link at distance >= 2 from the block boundary. The Jacobian of the
layers is unchanged from pure gauge.

Exactness checks that must exist before any production number:
- 4^4, everything exact: plaquette and <S_defect> at every rung against `ExactMetropolis` / REX;
  Crooks/Jarzynski identity of the protocol work (<exp(-W)> against the free-energy difference
  from REX); detailed balance of the swap by mutation tests, as done for REX and DD-HMC.
- 8^4: the pseudofermion Schur estimator against the dense determinant ratio on a few hundred
  configurations (unbiasedness of exp(-Delta S) in the mean; its variance is the number to report).
- Any rung's plaquette at 8^4 against plain REX (periodic rung 0.56636(10)). Note: the 8^4
  reference was later revised to 0.566053(54) (plain HMC, long run, `doc/fermions.md` §5b).

## 4. Steps (each one ends with a commit on `fermions` and a green targeted test job)

1. Measurement, no new sampler: variance of S_Schur along a block-only protocol at 8^4 (block 4^4
   and 6^4 around an L_d = 2 defect) and 16^4 (block 6^4, 8^4), with the existing DD classes; this
   fixes the block size and tells which of the three options can work. Stop and report to the user.
2. `DefectBlockDecomposition`: one block around the defect plus the rest, active-link mask (the box
   of the protocol, margin >= 2), exact block determinant. Tests against `exact.py` at 4^4.
3. Block-only kernel with the exact block determinant; validated as a sampler of the block-only
   distribution on 4^4 against exact enumeration by Metropolis (`ExactMetropolis`).
4. O-REX driver with fermions (`main/main_orex_fermions.py`, composing `FermionREX` and the O-REX
   logic; pure-gauge modules untouched), option 1 first, then 2 and 3 behind the same interface.
   4^4 all exact against the reference; then 8^4 with the checks of section 3.
5. NEO-REX: smearing layers, then residual layers, trained with PG and the quenched loss; compare
   acceptance and work with O-REX at equal n_step.
6. 16^4: thermalise once (proposal: start from the 8^4 thermalised configuration tiled 2^4,
   `--start-repeat`; if it does not fit in one or two debug jobs ask the user for one production
   job), then the same comparison. The scan in n_rep and n_step is for the user to launch later.

Comparison criterion (user's standing rule): for this proof of principle, swap acceptance A and
work W (mean and variance) at equal n_step, plus cost in solves; for anything that claims an
advantage in sampling, C · tau_int(Q^2), never C, A, W or round-trip time alone.

Speed-ups of the solver that pay first for this plan (measured on 5 December, jobs 66239423 and
66240570; `doc/fermions_solver_profile.md`; the 16^4 numbers are on an 8^4 configuration tiled 2^4):
- The solves are 89-93% of a trajectory. Do first: force solves started from zero at tolerance 1e-7
  (action solve unchanged) together with the existing `--precision mixed`: 1.42x per trajectory at
  8^4 batch 16, 1.55x at 16^4 batch 1, 2.24x at 16^4 batch 16, MD reversible to 1e-14, dH shift
  <= 3e-4. Condition for exactness replica by replica: `lean_cg` must freeze a sample once it has
  converged (today the stopping rule looks at the batch); a small change, NOT yet made.
- Batch the replicas: 9.4x throughput at 8^4 from batch 1 to 16. At 8^4 batch 1 about 93% of a CG
  iteration is launch overhead, and mixed precision loses there (0.79x).
- Hasenbusch with one kappa' gives nothing at 8^4 and 1.22(11)-1.31(12)x fewer CG iterations at
  16^4, but no time gain until its terms are fused. Chronological guess: 1.06x and it breaks
  reversibility. Deflation and Schwarz preconditioning do not pay at this quark mass.
- Not measured, estimates only: CUDA graphs over CG blocks (up to 1.3x at batch 16, more at batch
  1), zero guess at 1e-6 with mixed precision, Hasenbusch combined with the two items above.

## 5. Working rules (binding; they come from the user)

- Branch `fermions` only, in the worktree `/Users/eliacellini/Desktop/scripting/neoqcd-fermions`.
  Never edit pure-gauge modules or `main`; never touch the user's checkout in `.../neoqcd`.
  One clean commit per completed step; push only when the user asks.
- No tests and no torch runs on the Mac (only `py_compile` and numpy scripts of seconds). Every
  test and run goes to Leonardo, debug QOS (`boost_qos_dbg`: 2 running, 4 submitted per user,
  shared with the user's other sessions; job names `ferm-*`; never cancel other jobs), through
  `job/debug_tests_fermions.sh <units> [-- command]`. Never the serial partition; nothing to
  production without the user's decision; do not split long work into debug chunks.
- Code reaches Leonardo only by git bundle piped over ssh into a per-task worktree under
  `/leonardo_work/INF26_sft/ecellini/ferm_wt/`; never the production checkout
  `/leonardo_work/INF26_sft/ecellini/neoqcd`, never other sessions' worktrees. Access goes through
  an ssh master socket on a specific login node (`login05-ext`); the CINECA certificate lasts 12 h
  and only the user can renew it (`step ssh login`). How-to, with the exact commands: `doc/fermions_leonardo.md`
  (and `doc/fermions.md` section 4 for the test suite).
- The git remote URL holds a token: never print it (`git remote -v` is forbidden).
- Flows are trained with PG only. Propose, do not build, anything not in this plan.
- With several agents: one debug job per agent, turns through a queue file, from the start.
- Talk to the user in Italian, verdict first; notes, code and commits in English. A question from
  the user is answered, not acted on.
