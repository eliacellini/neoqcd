# TODO, fermions branch

The single list of open points of the fermion work. A point that is closed is removed from this
file (its history stays in `fermions_plan.md`, its numbers in `doc/fermions.md`). Limits of the
code that are not planned work stay in `doc/fermions.md` section 6. Pure gauge has its own
`TODO.md`.

Last update: 11 December 2026.

## 1. O-REX and NEO-REX with fermions (the current line of work)

Order agreed on 6 December: optimisation, then scaling in n_step and L_d, then NEO-REX.

- [ ] **What is left of the O-REX attempt** (every option on: 0.201 s at 16^4, option 1, K = 4, and
  0.384 s for option 2; doc 5j "All together"). Only solves remain at 5 % of an attempt or more:
  the block force solves (46 % of option 1), the block Metropolis action solve (8 %) and the Schur
  solves (41 % of option 1, 70 % of option 2, mostly the whole-lattice D_rest and full solves). No
  cheaper exact form of the Schur solves has been tried. Done: the compact MD with its gauge box
  and W_gauge from the defect plaquettes (×1.19 at 16^4, option 1).
- [ ] **Scaling in n_step and L_d.** Done on full ladders from c = 0 to 1 (doc 5j "Full ladder"
  and "Block-HMC tuning and K scan", `MODE=ladder`):
  - 8^4, L_d = 2, 8 ladders: K = 1, 4, 8, options 1 and 2, margins 3 and 2; the reduced ladder
    (O-REX K = 8 on 7 rungs accepts 0.433(2), against 0.386(3) for plain REX on 10 rungs).
  - 16^4, L_d = 2 (2 ladders) and L_d = 3 (1 ladder, 11^4 block at margin 4): K = 1, 4, 8.
  - 16^4, L_d = 2, option 1: block-HMC tuning and K up to 128 at margins 4, 5, 6. Margin 5 removes
    the saturation of margin 4 at K = 6-8 (A 0.830(18) at K = 64, 0.866(16) at K = 128); at equal cost tau 1,
    3 steps with a larger K beats tau 3, 12 steps.
  Left:
  - Block-HMC tuning at 16^4, L_d = 3: acceptance 0.70-0.79 with tau 1, 3 Omelyan steps.
  - L_d = 3 at 16^4 with the statistics of the L_d = 2 K scan (so far one ladder, margin 4,
    K = 1, 4, 8).
  - L_d = 4: no run. The 12^4 block at margin 4 is 32 % of the 16^4 volume.
  - L_d = 3 at 8^4.
  - Option 2 in the K scan (all of it is option 1).
  - tau_int at c = 0 (the C x tau criterion): the K scan measured the acceptance per swap attempt
    only. See the C x tau_int(Q^2) item below.
- [ ] **Read job 66512278 (REX vs O-REX c = 1 plaquette at 16^4).** `MODE=plaq16c`: REX against
  O-REX at c = 1 from disjoint subsets of the continued HMC, swapped between the two GPU pairs.
  Submitted on 6 December, not read (Leonardo unreachable on 10 December). The scripts to read it
  are in `analysis/orex_fermions/` (commands in its README; checked on synthetic runs only, not on
  real output). Background (doc 5j
  "Full ladder"): the low O-REX values were caused by the HMC reference (the continued HMC gives
  0.564838(47), and O-REX is +0.4σ from it); plain REX is high at c = 1, +203(49)e-6 against
  O-REX (3.2-3.9σ), and the gap comes from which walkers sit at c = 1 (within walkers 1.2σ). The
  gap stays open until the job is read; if it does not settle it, longer REX runs with several
  ladders each (a decision on jobs).
- [ ] **NEO-REX.** Flows on the core of the block in place of the updates, trained with PG only.
  Not implemented. The work gets Delta S_g - ln J, the change of ln |det D_Lambda|^2 and the
  Schur treatment of the option in use. (`orex_neorex_fermions_plan.md`)
- [ ] **The margin as a cost.** It only reduces the variance of the Schur term (a factor 6-13 per
  layer) and is set by the quark mass, not by the volume. Measured at 16^4, L_d = 2 (doc 5j
  "Block-HMC tuning and K scan"): margin 4 -> 5 cuts Var W_Schur by 4 and removes the saturation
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
  rewritten. To be re-read by the user and sent by the user.

## 2. Ensembles and observables

- [ ] **16^4 ensemble** (`ferm_runs/orex16_e`, 16 chains, 301 trajectories from a replicated 8^4):
  thermalised in the plaquette, but tr S(y;y) moves by 2.6 sigma between trajectories 175 and
  301, and there is no history of the topological charge. Extend it before quoting numbers.
- [ ] **Pion mass at 16^4:** no plateau (a m_pi <= 0.72); needs a longer time extent or smeared
  sources if a number is wanted. (doc 5i)
- [ ] **Scale setting:** t0 not measured; the beta interval 5.45 to 5.6 of the plan depends on it.

## 3. Solver and speed

- [ ] **Defaults.** `--cg-kernel iter12_c3 --force-tol 1e-5 --solver rucg` give 1.56x (8^4) and
  1.60x (16^4) with identical accept decisions. Decide whether they become the defaults.
- [ ] **Fused staggered operator; clover on the fast path; RHMC with the fused kernels.** None
  exists; staggered and clover run on the reference path only.
- [ ] **Hasenbusch** on 4^4/8^4 (choice of kappa', layout), not wired into the drivers.
- [ ] **Fast path in the SNF driver** on GPU: not run.

## 4. Validation reserves

- [ ] **Whole test suite on 72e3f65+ not run** (Leonardo down on 10 December); run it before
  building on it.
- [ ] **RHMC at am = 0.05:** -2.35 sigma against the exact HMC at 4^4 (0.46454(16) against
  0.46497(8)); review and exact dense tests find no fault. About 8 four-GPU debug jobs would
  settle it at 4 sigma. Not planned. (doc 5g, section 6)
- [ ] **Distributed REX on GPU:** `FermionREXTarget` is tested on Gloo/CPU only.

## 5. Decisions for the user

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
- [ ] Local `wip/*` branches: merged wip branches deleted on 10 December; kept: wip/rex, wip/salg,
  wip/snf, wip/small-mutations (unique commits) and wip/obs, wip/orex, wip/orex16, wip/orexd,
  wip/plaq, wip/skern, wip/val (patch-equivalent to fermions, deletion pending).
