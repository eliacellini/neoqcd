# TODO, fermions branch

The single list of open points of the fermion work. A point that is closed is removed from this
file (its history stays in `fermions_plan.md`, its numbers in `doc/fermions.md`). Limits of the
code that are not planned work stay in `doc/fermions.md` section 6. Pure gauge has its own
`TODO.md`.

Last update: 12 December 2026.

## 1. O-REX and NEO-REX with fermions (the current line of work)

Order agreed on 6 December: optimisation, then scaling in n_step and L_d, then NEO-REX.

- [ ] **What is left of the O-REX attempt** (every option on: 0.201 s at 16^4, option 1, K = 4, and
  0.384 s for option 2; doc 5j "All together"). Only solves remain at 5 % of an attempt or more.
  Done:
  - The compact MD with its gauge box and W_gauge from the defect plaquettes (×1.19 at 16^4,
    option 1).
  - The difference form of the Schur term (doc 5j "Schur solves", commits 89713ff, 3be027b,
    b493a39):
    - `--schur-difference --schur-tol 1e-5`: S = |η + P D(U′)^{−1} δD y|². No D_rest solve, and
      no solve for configurations whose Λ links did not move. It is the same number as the
      default path's.
    - 16^4, K = 4: 0.198 → 0.156 s (option 1, ×1.27) and 0.381 → 0.215 s (option 2, ×1.77).
      K = 8: ×1.10 and ×1.71.
    - The W error is at or below that of all on at 1e-6, and no decision changed.

  Left:
  - Option 1 is now dominated by the block updates (73 % at 16^4). The Schur part is 27 % (option
    1) and 47 % (option 2): one D_Λ solve and one full solve per protocol or moved update.
  - Untried for the full e solve: deflation, a Schwarz-preconditioned solver, a local guess.
  - Try `--schur-difference` in a pilot and with NEO-REX (passed through, untested).
- [ ] **Scaling in n_step and L_d.** Done on full ladders from c = 0 to 1 (doc 5j "Full ladder"
  and "Block-HMC tuning and K scan", `MODE=ladder`):
  - 8^4, L_d = 2, 8 ladders: K = 1, 4, 8, options 1 and 2, margins 3 and 2; the reduced ladder
    (O-REX K = 8 on 7 rungs accepts 0.433(2), against 0.386(3) for plain REX on 10 rungs).
  - 16^4, L_d = 2 (2 ladders) and L_d = 3 (1 ladder, 11^4 block at margin 4): K = 1, 4, 8.
  - 16^4, L_d = 2, option 1: block-HMC tuning and K up to 128 at margins 4, 5, 6. Margin 5 removes
    the saturation of margin 4 at K = 6-8 (A 0.830(18) at K = 64, 0.866(16) at K = 128); at equal cost tau 1,
    3 steps with a larger K beats tau 3, 12 steps.
  - 16^4, L_d = 3, option 1 (11 December, doc 5j "Block-HMC tuning and K scan (16^4, L_d = 3)",
    `plot/orex_fermions_K/ld3_kscan_2026-12-11.md`): tau 1, 5 steps accepts 0.95 in the block
    (tau 1, 3 steps: 0.70-0.79). K = 2-32 at margin 4 and K = 8, 16, 32 at margin 5, 2-3 runs per
    setting: A 0.3112(50) at K = 1, margin 4 saturates (0.592(13) at K = 16, 0.644(31) at K = 32),
    margin 5 reaches 0.751(18) at K = 32. At equal cost tau 1, 5 steps with a larger K beats tau 3,
    15 steps.
  Left:
  - L_d = 3 at 16^4: margin 6, K above 32, more seeds at K = 32 (33-53 post-cut steps per run),
    a step between 0.2 and 0.333 (tau 1, 4 steps).
  - L_d = 4: no run. The 12^4 block at margin 4 is 32 % of the 16^4 volume.
  - L_d = 3 at 8^4.
  - Option 2 in the K scan (all of it is option 1).
  - tau_int at c = 0 (the C x tau criterion): the K scan measured the acceptance per swap attempt
    only. See the C x tau_int(Q^2) item below.
- [ ] **NEO-REX.** Implemented for option 1 (doc 5j "NEO-REX with fermions"; `neorex.py`, driver
  `--flow`, `MODE=neorex8`, `test_fermions_neorex`). It uses the pure-gauge patch layer of
  main_pt_obc.py after every jump, with the work Delta S_g - ln J + a block pseudofermion term
  drawn at the layer's input + the Schur term. 8^4 pilot (job 66838523), with the 5d fields
  trained on the dynamical chains:
  - the variance of the work without its fermion parts goes down by a factor of 2.1-4.1 per
    replica;
  - the new pseudofermion noise is <= 0.009;
  - the cost goes up by 14-15 % per protocol;
  - the acceptance does not change (0.04-0.08), because the patch fits the 6^4 block only at
    margin 2, where Var W_Schur is about 7.

  16^4 test (jobs 66842708 and 66844411, doc 5j "16^4 test"; `MODE=train16` and `MODE=neorex16`):
  L_d = 2, the defect at t = s = 8, the 12^4 block at margin 5, K = 4, 8, 16.
  - O-REX there agrees with the K scan at t = s = 0, and NEO-REX with the untrained field gives
    O-REX.
  - The fields trained for one debug job (6 epochs at about 4 min each, joint and quenched loss)
    cut Var W_rest by ~12 %. The acceptance moves by +0.00 to +0.04, within errors of 0.03-0.05.
  - Jarzynski and the c = 1 plaquette are fine.
  - The layers add 14-31 % per attempt: 0.28 s per layer, mostly the 12^4 Lambda solve at
    flow_tol 1e-12, plus the map on the whole lattice.

  16^4 with the fast sampler (a56da80-9e1455a, integrated in fermions; doc 5j "16^4 test with the
  fast sampler"; jobs 66846171, 66847404, 66849153):
  - The PG trainer has an opt-in fast sampler (`--fast --kernel cuda --md-kernels all`). An epoch
    takes 36 s (quenched loss) or 58 s (joint), against 239 and 251 s before. Of the quenched 36 s,
    18.6 s go to a fermion solve that the loss uses only as a metric.
  - The fields were trained for 37 epochs (quenched) and 23 (joint) in one debug job each. The PINN
    variance fell by ~40 % and was still falling.
  - Pilot: Var G drops to 0.36-0.60 of O-REX and A rises by +0.15-0.19 at K = 4.
    - With the plain layer, the gain in wall time per attempt is 1.17 / 0.93 / 0.81 (quenched
      pool, K = 4 / 8 / 16).
    - With the fast layer (fused map + CUDA graphs from --flow-flags, --flow-gauge-plaquettes,
      --flow-cg-kernel; layers 0.074 / 0.149 / 0.297 s per attempt, ×0.59) it is 1.27 / 1.02 /
      0.94.
    - A per second at K = 4 is +19 % over the best O-REX. This is a proxy: no τ.
  - Jarzynski is fine (jk at K = 8 is at −3σ) and so is the c = 1 plaquette.
  - flow-tol knee 1e-8: −29 % of the layer, |ΔW| ≤ 6e-6, decisions unchanged.
  - State and command lines to resume: `reports/review_2026-12-12/neo3_state.md` (local, not in
    git).
  - Assessed and dropped, pending the 16^4 pilot: a PG loss with the block determinant.
  - What caps A at K = 16 (12 Dec, existing data, doc 5j "What caps the acceptance at K = 16",
    `analysis/orex_fermions/acceptance_limit.py`): only the Gaussian law A ≈ erfc(sqrt(Var W_pair / 8)).
    Halving Var G at Var W_pair 0.50 gives +0.06 (measured +0.057(12) in <min(1, e^-W_pair)>); no
    tail, no single edge, no pairing loss. A perfect gauge flow (G_pair = 0) reaches A ≈ 0.90 at every
    K, the ceiling of the Schur term at margin 5; the field pays most at small K.

  Left:
  - A longer 16^4 training: resume train16k. The quenched loss is enough, and could skip its
    metric-only fermion solve. An 8^4 field cannot be loaded at 16^4: the layer's checkpoint
    semantics hold T and L (pure-SU(3) code).
  - The pilot repeated with the longer fields, the fast layer and --flow-tol 1e-8, then tau_int.
  - Warm start of the layer solve: done, opt-in (`--flow-warm-start`, integrated in fermions:
    65a9a8d, 35b1b13; doc 5j "Warm start of the layer solve", bench job 66870629). At --flow-tol
    1e-12 on top of the fast layer: CG iterations
    157 -> 102 (K = 4) and 156 -> 94 (K = 16), layers -23 / -28 %, |dW| <= 2.4e-8, 0 decisions differ;
    NEO-REX / O-REX wall 1.052 / 1.112 (1.068 / 1.156 without). Its estimate |Y|^2 is first order in
    the residual (the default chi^dag X is second order), so at 1e-8 |dW| is 1.5e-4: use it at 1e-12,
    or measure 1e-10 (~75 iterations, |dW| ~1e-6 expected). Left: that bench, then the default.
  - Residual class: adapter, `--flow-inverse-*` and tests done (doc 5j residual subsection); left:
    a 16^4 PG field, a run, the cost of the fixed point at 16^4. Untested with the fast layer
    (`--fused-kernels` / `--cuda-graphs` in `--flow-flags`).
  - Training against the fermion NEO-REX work (flow_pf and the Schur term are in no loss).
  - Option 2 with layers (not valid as it stands).
  - tau_int.
- [ ] **The margin as a cost.** It only reduces the variance of the Schur term and is set by the
  quark mass, not by the volume. In the Schur measurement (doc 5h, margins 2 to 4) each added layer
  divides Var W_Schur by 6-13. In the K scan at 16^4, L_d = 2 (doc 5j "Block-HMC tuning and K
  scan", tau 1, 3 steps): margin 4 -> 5 cuts Var W_Schur by a factor 4 and removes the saturation
  of the acceptance at K = 6-8; margin 6 brings Var W_Schur to 0.011 at 1.8x the cost per update,
  about the same per unit cost as margin 5 with twice the K. Open: how it grows towards lighter
  quarks (expected about 1/m_pi, untested); ways to need less of it (a better estimator of the
  Schur ratio). (notes for Roberto, "Open points")
- [ ] **Option 3** (Schur force, about 16 solves per update): not implemented, not planned unless
  options 1 and 2 fail.
- [ ] **Comparison in C x tau_int(Q^2).** Not possible at our volumes (no topology to see); the
  proof of principle compares acceptance, work and solves at equal n_step. To revisit if larger
  lattices come.
- [ ] **Two items of the Schur measurement that are not understood** (doc 5h): Var W_Schur falls
  with n_step at 16^4 with the 6^4 block at margin 3 (0.069 to 0.034, 3.5 sigma) and not at 8^4;
  the first-update acceptance of option 2 differs between n_step values by up to 3 quoted errors.
- [ ] **Notes for Roberto** (`doc/fermions_orex_block_update_notes.pdf`, 12 pages): updated on
  11 December with the driver results (new section 5: full ladders at 8^4 and 16^4, L_d = 2 and 3,
  options 1 and 2; the reduced 7-rung ladder; the n_step scan up to 128 at margins 4, 5, 6 with the
  block-HMC tuning; cost per attempt and per step) and new open points (the 16^4 c = 1 plaquette,
  L_d = 3 and 4, option 2 at large n_step, no tau_int, NEO-REX, 4D checks); the margin item
  rewritten. To be re-read by the user and sent by the user. Out of date on one point: the 16^4
  c = 1 plaquette was closed as a fluctuation in ab324f9 (job 66512278), after the notes (c51fcbd).

## 2. Ensembles and observables

- [ ] **16^4 ensemble** (`ferm_runs/orex16_e`, 16 chains, 301 trajectories from a replicated 8^4):
  thermalised in the plaquette, but tr S(y;y) moves by 2.6 sigma between trajectories 175 and
  301, and there is no history of the topological charge. Extend it before quoting numbers.
  Since: continued by plain HMC to trajectory 503 (job 66489415, `MODE=plaq16`); the plaquette
  reference is now 0.564898(37), trajectories 150-503 (doc 5h "16^4 ensemble"). The charge
  history is still missing.
- [ ] **Pion mass at 16^4:** no plateau (a m_pi <= 0.72); needs a longer time extent or smeared
  sources if a number is wanted. (doc 5i)
- [ ] **Scale setting:** t0 not measured; the beta interval 5.45 to 5.6 of the plan depends on it.

## 3. Solver and speed

- [x] **Defaults** (decided and done on 12 December; doc 5b and 5j "Defaults"; GPU check job
  66877277, `MODE=defaults8` of `job/debug_orex_fermions.sh`, and the suite). Plain Wilson HMC in `main_hmc.py` runs `--fast --kernel cuda --md-kernels
  all --cg-kernel iter12_c3 --precision mixed --solver rucg --force-guess zero --force-tol 1e-5`
  without flags; `main_orex_fermions.py` the attempt of doc 5j with `--schur-difference --schur-tol
  1e-5` (with `--flow` the LOREX Schur options). `--reference` restores the defaults of before; the
  job scripts pass it. Validated by runs of their own on 12 December (`MODE=valdef8` / `valdef16`):
  the HMC chain with `iter12_c3` (job 66880237, doc 5b "Defaults": plaquette 0.566027(60), −0.3σ
  from the long run) and the difference form in the 16^4 pilot (job 66880239, doc 5j "Defaults":
  every decision and configuration of o16/o16b, |ΔW| ≤ 3.6e-3; 1.13× per protocol at K = 4, not
  the bench's 1.27×, which had a smaller block). Left:
  - the difference form with NEO-REX (untested; not a default there);
  - the SNF, REX, distributed REX and PG drivers keep their defaults (no record at these settings).
- [ ] **Fused staggered operator; clover on the fast path; RHMC with the fused kernels.** None
  exists; staggered and clover run on the reference path only.
- [ ] **Hasenbusch** beyond `main_hmc.py --kappa-heavy`: not in `QCDAction`, the REX drivers or the
  SNF layers. Measured with the fused terms (doc 5b "Fused Hasenbusch"): it loses at 8^4 and gains
  at most about 10 % at 16^4.

## 4. Validation reserves

- [ ] **RHMC at am = 0.05:** -2.4 sigma against the exact HMC at 4^4 (0.46454(16) against
  0.46497(8); -2.35 sigma with the bootstrap over chains); review and exact dense tests find no fault. About 8 four-GPU debug jobs would
  settle it at 4 sigma. Not planned. (doc 5g, section 6)
- [ ] **Distributed REX on GPU:** `FermionREXTarget` is tested on Gloo/CPU only.

## 5. Decisions for the user

- [ ] **Review round of 12 December** (seven read-only reviews of `fermions` at bdb234a; findings
  in `reports/review_2026-12-12/00_triage.md`, local, not in git). Fixed on 12 December (suite of
  the merged head: job 66872702, 1092 tests, 0 failures; slow tests: job 66870627, 10 of 10): the
  documentation blockers, the driver and job-script findings (B1-B4, B8-B10 and minors), the
  library findings (B5-B7 and minors), the test findings of section D. Decided: the PG evaluation
  runs on its own chains (done; the 5d pilot numbers were in-sample and are to be remeasured); the
  job scripts hard-wired to `neoqcd_test` (B11) are settled in the clean-up of the job scripts,
  with the reorganisation of the package after the merge. Left:
  - the statistical tests that pass by their seed (06a1, a2, a5): more statistics for DD-HMC,
    mutants on the same seeds, a paired reference for the nemcmc beta test; not retuned;
  - the 4-GPU and 16^4 modes of the job scripts and the PG pilot paths were checked by `bash -n`
    and unit tests only, not by a run, after the exit-code and GPU-count changes;
  - `test_fermions_snf_function` once exited with a segmentation fault after "Ran 6 tests OK"
    (job 66871716; not seen in the five other suites of the day): a crash at interpreter exit,
    to watch;
  - of the documentation findings, done on 12 December too (section 1, the RHMC deviation, module
    map and test list, stale paths, branch names and hashes, banners on the plan files), only four
    output paths are left whose `ferm_runs` tag could not be checked (`ferm_wt/obs_e`, `obs_eb`,
    `orexd_e`, `orexd_ec`, doc 5i and 5j); the structure of doc/fermions.md (no table of
    contents, the 5j title, "Not done" lists in many places) waits for the reorganisation after
    the merge.

- [ ] **`Defect.protocol_patch_mask(0)` in pure gauge** holds 68 of the 104 c-dependent links,
  against its docstring; likely an off-by-one in the time slice (the box takes t_d and t_d+1, the
  c-dependent spatial links sit on t_d-1 and t_d). Efficiency of pure-gauge O-REX at h = 0 only,
  not exactness. Not verified by a run, not edited (pure-gauge code).
- [ ] **Teardown hang of the distributed drivers** (torch 2.0, Gloo backend freed with the GIL
  held): fixed in the fermion drivers; the pure-gauge distributed drivers have the same closing
  sequence on CPU/Gloo. Whether to port the fix is the user's call.
- [ ] **Merge of `fermions` into `main`:** when, and in which pieces.
- [ ] **N_f = 2+1**, clover in production (which c_sw), the 12^3 x 24 kappa = 0.156 check, the 2D
  Schwinger test bed, Grid reference runs: open questions of the plan, none started.

## 6. Housekeeping

- [ ] **Code clean-up** lists of 14 and 20 November (`fermions_plan.md`).
- [ ] **O(V) swap table** (`swap_action_difference`): restrict to the defect halo.
- [ ] Local `wip/*` branches with commits found nowhere else, kept until the user decides:
  wip/rex, wip/salg, wip/snf, wip/small-mutations.
