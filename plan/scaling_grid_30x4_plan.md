# 30^4 scaling grid: W and A against K, n and L_d (plan, 5/12)

Goal: the scaling of the work W and of the swap acceptance A of O-REX and NEO-REX (smearing class, residual
class) with the protocol length K, the number of replicas n and the defect size L_d, at 30^4, beta 6.4,
patch h1. No tau_int in the grid: a usable tau needs tens of thousands of steps per point, out of reach for
~610 points. The tau comparison is made at a fixed acceptance A = 0.50 by the five chains of the section
"Tau chains at A = 0.50", in the same two jobs.

Phase C cannot answer this: its K scan is only at n4 (4 values over a factor 4), its n scan only at the central
K, and 63 of its 112 runs repeat h2-h4, which have the same W as h1 within 4%.

## Design

| factor | values |
|---|---|
| L_d | 2, 3, 4, 5 |
| method | O-REX (K = 1 is REX), NEO-REX residual (K = 1 is TREX), NEO-REX class (from K = 2) |
| K | 1, 2, 4, 8, ... doubling, for each (L_d, n, method), up to the first K with A >= 0.9 or K = 512 |
| n | L_d = 2, 3: 3, 4, 6, 8, 12; L_d = 4, 5: 3, 4, 6, 8, 12, 16, 24 (REX and PINN ladders of the PG trainings) |
| patch | h1 only |

Rules:
- The cut is on K: at large n the K list is shorter, the n stays. K = 1 is always run (the REX/TREX end of
  every comparison).
- An n is dropped only if A stays too low for (almost) all K: kept if A at its last K >= 0.4. With the model
  below no n is dropped (closest: O-REX n3 at L_d = 5, A(512) = 0.41). The chains with A < 0.1 at half or more
  of their K (n3, n4 at L_d = 4, 5, O-REX n3 at L_d = 3) cost ~95 node-h in all; W is measured there anyway.
- Residual at n <= 4 starts at K = 2: at the TREX step of n3 and n4 the residual inverse does not converge
  and the layer is not one-to-one (TREX-fix test, 5/12); TREX residual runs from n6.
- Class starts at K = 2: TREX with the class flow does not invert (debug rehearsal 66306685, L_d = 5 n6:
  stout inverse at residual 4e-5 after 100 iterations, the run dies at once).

Settings as phase C: 30^4, beta 6.4, B = 16, 1HB+4OR, fused kernels, CUDA graphs, protocol box, symmetric
updates, periodic translation, defect at time slice 15 and space slice 14, 13, 13, 12 for L_d = 2, 3, 4, 5 (the
PG trainings). NEO-REX flows for every K converted from the PG field of that L_d
(`main/convert_cnf_to_smearing_flow.py`, as the phase-C scheduler does); no new training per K.

## Model

W(K, n) = (Lambda_eff / (n - 1))^2 K^-alpha and A = erfc(sqrt(W) / 2), with the phase-C fits at L_d = 3, n4, h1
(O-REX W = 1.328 at K50, alpha 0.948; class 1.357 at K15, 0.923; residual 1.381 at K8, 0.944). Lambda_eff at the
other L_d scales with the Lambda of the ladder files of that L_d (REX for O-REX, PINN for NEO-REX); alpha is
taken L_d-independent (the grid measures it). At L_d = 3 the fits give Lambda_eff 2-10% above the ladder
Lambda (O-REX 22.1 vs 21.5, class 12.2 vs 11.0, residual 9.4 vs 8.5; TREX n8, n12 measured: 9.2).

| L_d | Lambda REX | Lambda PINN class | Lambda PINN residual | Lambda_eff O-REX | class | residual |
|---|---|---|---|---|---|---|
| 2 | 12.36 | 5.85 | 4.27 | 12.7 | 6.5 | 4.7 |
| 3 | 21.48 | 11.02 | 8.52 | 22.1 | 12.2 | 9.4 |
| 4 | 32.08 | 17.15 | 13.38 | 33.0 | 19.0 | 14.8 |
| 5 | 43.69 | 23.82 | 19.37 | 44.9 | 26.4 | 21.4 |

REX Lambda at L_d = 2, 3 from the REX swaps of the PG trainings, at L_d = 4, 5 from standard REX with 16 rungs
(at L_d = 3 the latter gives 21.77, 1.4% higher). Lambda ~ L_d^1.5: W grows like the defect volume.

## Points per L_d (model)

`plan/scaling_grid_30x4.py` (numpy, seconds) gives the lists below and the run lists of the two jobs
`plan/scaling_grid_30x4_runs_{a,b}.json` (`--split --json`, Budget).

L_d = 2: 112 points

| method | n3 | n4 | n6 | n8 | n12 |
|---|---|---|---|---|---|
| O-REX | K 1..512, A 0.00..0.82 | K 1..512, A 0.00..0.88 | K 1..512, A 0.07..0.93 | K 1..256, A 0.20..0.93 | K 1..64, A 0.41..0.91 |
| class | K 2..512, A 0.10..0.90 | K 2..256, A 0.27..0.91 | K 2..128, A 0.51..0.92 | K 2..64, A 0.63..0.92 | K 2..16, A 0.76..0.91 |
| residual | K 2..256, A 0.23..0.90 | K 2..128, A 0.42..0.91 | K 1..64, A 0.50..0.93 | K 1..32, A 0.63..0.93 | K 1..8, A 0.76..0.91 |

L_d = 3: 131 points

| method | n3 | n4 | n6 | n8 | n12 |
|---|---|---|---|---|---|
| O-REX | K 1..512, A 0.00..0.68 | K 1..512, A 0.00..0.79 | K 1..512, A 0.00..0.87 | K 1..512, A 0.03..0.91 | K 1..256, A 0.16..0.92 |
| class | K 2..512, A 0.00..0.81 | K 2..512, A 0.04..0.87 | K 2..512, A 0.21..0.92 | K 2..256, A 0.37..0.92 | K 2..64, A 0.57..0.91 |
| residual | K 2..512, A 0.02..0.86 | K 2..512, A 0.11..0.91 | K 1..256, A 0.18..0.92 | K 1..128, A 0.34..0.92 | K 1..32, A 0.55..0.91 |

L_d = 4: 180 points

| method | n3 | n4 | n6 | n8 | n12 | n16 | n24 |
|---|---|---|---|---|---|---|---|
| O-REX | K 1..512, A 0.00..0.54 | K 1..512, A 0.00..0.69 | K 1..512, A 0.00..0.81 | K 1..512, A 0.00..0.86 | K 1..512, A 0.03..0.91 | K 1..256, A 0.12..0.91 | K 1..128, A 0.31..0.92 |
| class | K 2..512, A 0.00..0.71 | K 2..512, A 0.00..0.80 | K 2..512, A 0.05..0.88 | K 2..512, A 0.16..0.91 | K 2..256, A 0.38..0.92 | K 2..128, A 0.52..0.92 | K 2..32, A 0.67..0.91 |
| residual | K 2..512, A 0.00..0.78 | K 2..512, A 0.01..0.85 | K 1..512, A 0.04..0.91 | K 1..256, A 0.14..0.91 | K 1..128, A 0.34..0.92 | K 1..64, A 0.49..0.92 | K 1..16, A 0.65..0.90 |

L_d = 5: 190 points

| method | n3 | n4 | n6 | n8 | n12 | n16 | n24 |
|---|---|---|---|---|---|---|---|
| O-REX | K 1..512, A 0.00..0.41 | K 1..512, A 0.00..0.58 | K 1..512, A 0.00..0.74 | K 1..512, A 0.00..0.81 | K 1..512, A 0.00..0.88 | K 1..512, A 0.03..0.91 | K 1..256, A 0.17..0.92 |
| class | K 2..512, A 0.00..0.60 | K 2..512, A 0.00..0.73 | K 2..512, A 0.01..0.83 | K 2..512, A 0.05..0.88 | K 2..512, A 0.22..0.92 | K 2..256, A 0.37..0.92 | K 2..64, A 0.56..0.91 |
| residual | K 2..512, A 0.00..0.69 | K 2..512, A 0.00..0.79 | K 1..512, A 0.00..0.87 | K 1..512, A 0.03..0.91 | K 1..256, A 0.17..0.92 | K 1..128, A 0.31..0.92 | K 1..64, A 0.51..0.93 |

613 points in 72 chains. Phase-C points at L_d = 3, h1 (other K values, 16k-60k steps) enter the analysis too.

## One point

- **Steps**: the same number of measured steps for every point: 1400 (Budget; what fitted 76 nodes in 22 h with
  the time per step of L_d = 3, 1200 with the K term scaled by the patch volume). Precision from the blocked errors of W in phase C (relative error per sqrt(step)
  0.34-0.72 for O-REX/NEO-REX at A 0.2-0.7, 1.15 for residual n8 K8): ~1-2% on W at A <= 0.7, ~3% near
  A = 0.9.
- **Start**: the first run of each chain piece from cold links with 2000 thermalization steps; every next run
  from the export of the run before it in the chain, 200 steps dropped (phase C: W within 5% of its final value
  200 steps after an inherited start).
- **Time per step** (phase C, n4, h1, with the Q measurement): O-REX 1.10 + 0.0042 K s, class 1.12 + 0.0144 K s,
  residual 1.09 + 0.013 K s; at K = 1 measured REX 1.00-1.03 s, TREX 1.03-1.08 s. Nearly independent of n
  (n6, n8 at the same K within 7% of n4). At L_d = 2, 4, 5 not measured. The patch at fixed h grows with the
  defect: (L_d + 2 + 2h)^3 (2h + 2) sites (it gives the counted v of h0-h4 at L_d = 3), at h1 864, 1372, 2048,
  2916 sites for L_d = 2, 3, 4, 5; the measured patch update is proportional to the volume from h1 up (1.55 x
  the counted v at h1 and h2), so the K term should scale as ((L_d + 4)/7)^3 = 0.63, 1, 1.49, 2.13. The flow
  layer at other L_d was never timed (the PG trainings ran at the same s/epoch for L_d = 2-5, but their cost is
  the full-lattice sampling). The budget is given both ways; the check run measures it. Class at small K assumes the fix of its eager inverse repeat
  (Before the job, 3): today n4 K6 runs at 1.84 s, n4 K9 at 2.09 s.
- Nodes per point: one replica per GPU, ceil(n / 4) nodes (n3, n4: 1; n6, n8: 2; n12: 3; n16: 4; n24: 6).

## Budget: two 65-node jobs in sequence in Roberto's queue

Roberto's queue takes at most 65 nodes per job, and the second job starts only when the first ends
(`sbatch --dependency=afterany`). Both in the campaign `scaling_30x4`:

| job | time | 12 nodes | 53 nodes | grid ends (dry run) |
|---|---|---|---|---|
| A, `job/bprod_scaling_a.sh` | 24 h | the five tau chains, until the deadline | grid at L_d = 4, 5 (370 points, 963 node-h) | 19.8 h |
| B, `job/bprod_scaling_b.sh` | 12 h | the tau chains again, from the exports of A | grid at L_d = 2, 3 (243 points, 393 node-h), then whatever A left | 8.3 h |

- **Chains.** One chain per (L_d, method, n) on a fixed node set: its K list in increasing order, the first run
  from cold with the long thermalization, every next run from the export of the previous one. A chain longer
  than 11 h is split in two at the K that balances the halves (94 pieces), each half with its own long
  thermalization. The scheduler starts the longest pieces first; a run starts only if its predicted time fits
  before the deadline, so no point is cut short.
- **Same number of steps for every point**, no extensions: **1400**, the number of the one-job plan (76 nodes,
  22 h); the grid runs are the same 613 as there, split by L_d (`plan/scaling_grid_30x4.py --steps 1400 --split
  --json plan/scaling_grid_30x4_runs.json` writes `_runs_a.json`, `_runs_b.json`).
- **Why this split.** The tau chains hold their job until the deadline, so the job with them (both, here) should
  carry as much grid as fits: A takes the heavy L_d = 4, 5. B is short (12 h): its own grid ends at ~8.5 h (the
  longest piece, class L_d = 2 n3) and its tau chains stop with the job.
- **What A leaves goes to B.** The list of B carries the grid runs of A (`leftover`): B skips those A completed
  (or completed as `<run>_r2`), resumes a run A stopped at the deadline, starts the ones A had no time for, each
  chain from the last export A left. With the time per step of L_d = 3 nothing is left; with the K term
  scaled by the patch volume ((L_d + 4)/7)^3 the grid of A would need 25.2 h (longest piece class L_d = 5 n3,
  half, 16.5 h): the last ~2 h of it move to B, which has the room (53 nodes from ~8.5 h to 11.3 h, and the
  nodes its own chains leave free).
- Cost: 65 x 24 + 65 x 12 = 2340 node-h (the one 88-node job: 2112).

## Tau chains at A = 0.50 (both jobs, 12 nodes)

Goal: C x 2 tau_int(Q^2) of the five methods at h1 at the same acceptance, A = 0.50 (the comparison is made at
fixed A), with the errors brought from 9-15% to ~5-6%. A = 0.50 is the only acceptance where all five sit at
the same A (0.505-0.51); at 20-30% the class flow repeats its inverse eagerly at every step (n4 K6, K9, n3 K15:
v_NF 3-7e-2 instead of 3.4e-3) and TREX, which moves A only through n, has no n at the target.

| run | A | measured now | C x 2 tau now | start in A | nodes | s/step | measured in A + B (~34 h) | total | error after |
|---|---|---|---|---|---|---|---|---|---|
| orex_n4_K77_h1 | 0.507 | 30.1k | 863 +- 96 | export of `_ext1` | 1 | 1.47 | ~83k | ~113k | ~5.7% |
| class_n4_K24_h1 | 0.509 | 29.2k | 968 +- 110 | export of `_ext1` | 1 | 1.51 | ~81k | ~110k | ~5.8% |
| res_n4_K13_h1 | 0.505 | 26.3k | 652 +- 78 | export of `_ext1` | 1 | 1.32 | ~93k | ~119k | ~5.6% |
| rex_n24 | 0.506 | 43.5k | 1341 +- 125 | resume checkpoint, else export of rex_n20 + 1000 equilibration steps | 6 | 1.00 | ~122k | ~166k | ~4.8% |
| trex-res_n11 | ~0.51 (model) | - | - | export of trex-res_n12, 1000 equilibration steps | 3 | ~1.05 | ~116k | ~116k | ~6.0% |

- Job A: until its deadline (~23 h of running); job B: each chain goes on from the export it left in A
  (`<run>_ext3` for the n4 runs, `trex-res_n11_ext1`), without equilibration; rex_n24 resumes again from its
  checkpoint (or, if A had to restart it, continues `rex_n24_restart` as `rex_n24_restart_ext1`); ~11 h. A
  chain whose export is missing in B is not started (logged).

- s/step from the phase-C log (steps over hours of each run, start-up included). Errors scaled as
  1/sqrt(steps) from the phase-C errors (Gamma method, tau at window 1500); TREX n11 from trex-res_n12 (15% at
  16k steps) with tau x 12/11.
- The three n4 runs continue from the configurations they ended with: the same Markov chain, merged as
  separate segments in the Gamma analysis (pairs only inside a segment, conservative), as the phase-C
  extensions.
- rex_n24 has its data (43.5k measured steps) but no export (killed by the failure of node lrdn3068 after 15 h;
  the export is written only at the end of a run). The scheduler wrote a resume checkpoint every 60 min
  (`--save-resume`, `--resume-every-minutes 60`, in `<bprod scratch>/resume/rex_n24`, Roberto's directory): if
  it is there, `--resume` continues the run exactly (configurations, PT state, random generators) from at most
  1 h before the failure, and the old steps after the checkpoint are dropped. If not, a new chain from the export
  of rex_n20 with 1000 equilibration steps (~36 tau): an independent segment of the same process (same ladder
  and settings), merged only if its A, <Q^2> and tau agree with the first segment within errors.
- trex-res_n11 replaces trex-res_n12 (A 0.563): A ~ 0.51 from W = (Lambda/(n-1))^2 with Lambda ~ 9.2 fitted on
  trex-res_n8 (A 0.344) and trex-res_n12; n10 would give ~0.47. It needs the PINN ladder
  `ladders/30x4_Ld3_n11_pinn_reseta.json` from the L_d = 3 residual field (not there yet) and the phase-C TREX
  flow (trex-res K1).
- Same settings and flows as phase C (h1, B = 16, Q every 10 steps after 60 cooling steps on the top replica).
  The new main adds the TREX inverse fix (cap 1000 iterations), which does not touch the n4 and REX runs.
- These chains run until the deadline, not for a fixed number of steps (the equal-steps rule is for the grid).

## Before the job

1. **TREX fix** (on main, 2962d82): residual inverse cap 100 -> 1000; each link already stopped at its own
   convergence in the kernel. Debug test: n6 runs (W 4.33, A 0.170), n8 as phase C, residual K2 at
   n3, n4 runs; TREX n3, n4 do not converge (hence residual from K = 2 there). The s/step of TREX after the fix was not
   measured cleanly (the start-only-if-fits rule of the scheduler covers a slower TREX).
2. **PG trainings at L_d = 2, 4, 5** (done): fields in `neoqcd_fields/30x4_Ld{2,4,5}_b6p4`, REX and PINN
   ladders for every n of the design (58 files, branch-free worktree `neoqcd-pgld-ladders`, to commit).
3. **Class inverse fix** (done, branch `class-inverse-fix`, waiting for the merge): the inverse of the class flow
   inside the CUDA graph ran a fixed 10 iterations; at small K the slowest link needs 11-16 and every call was
   repeated out of the graph. Now the links above 1e-12 go on inside the fused kernel. Debug validation at n4 K6,
   K9, n3 K15, n4 K15: 0 eager repeats, s/step 1.83 -> 1.23 (K6), 2.08 -> 1.28 (K9), W and A as phase C within
   1.1 sigma.
4. **Scheduler** (done): `job/bprod_scheduler.py` takes the defect (`geometry`) and the field of each run from
   the run list; a run of a chain (`chain`, `order`) starts after the one before it, on its nodes, from its
   export; `until_deadline` runs for the tau chains (from phase-C exports, or the resume of rex_n24); replicas
   spread evenly over the nodes (n11 -> 4 + 4 + 3 GPUs); a failed run is tried once more on other nodes; plan
   keys priority, start_only_if_fits, extensions. Two jobs in sequence: `leftover` runs (skipped if done, also
   as `_r2`; resumed if stopped; the chain from the last export), a run whose `init_from` export is missing is
   not started (checked on fake campaign files). Jobs `job/bprod_scaling_a.sh`, `job/bprod_scaling_b.sh`. Dry
   runs: all 375 runs of A start, its grid ends at 19.8 h; all 248 of B (leftovers taken as done), grid at
   8.3 h.
5. **Debug rehearsal of the scheduler** (job 66306685, 8 nodes, cold runs of 30 steps): rex L_d = 2 n3 K1 ->
   orex K2 and residual L_d = 4 n4 K2 -> K4 (chains: the second run from the export of the first, on the same
   node), class L_d = 3 n4 K2, TREX residual n11 on 3 nodes with 4 + 4 + 3 GPUs (swap acceptance ~0.5 in its
   first steps): all ended with their exports. TREX with the class flow (L_d = 5 n6 K1) died on its inverse and
   its retry too: class starts at K = 2.
6. **Public area**: everything Roberto's job reads outside git goes in `/leonardo/pub/userexternal/ecellini`
   (Roberto is not in INF26_sft), readable by all as for L_d = 3: the PG fields of L_d = 2, 4, 5
   (`neoqcd_fields/30x4_Ld{2,4,5}_b6p4/{class,residual}_pg*`), checked for a+rX before the job. Code, ladders,
   plan and run list go through git (main).
7. **Instructions for Roberto**: `plan/scaling_grid_30x4_README.md` (pull, checks on his exports and the rex_n24
   resume checkpoint, permissions, submission of A and of B after A, outputs). The scheduler keeps only the last export of each chain
   (~6 TB at the end instead of ~38 TB).
8. **Tau chains** (done in the run list): PINN ladder n11 (`neoqcd.ladder.optimal_ladder` on the stored
   profile, which gives the n3-n12 files exactly); in the scheduler, the extension of a phase-C run from its export until the
   deadline, the resume of rex_n24 (or its start from the export of rex_n20) and the start of trex-res_n11 from
   the export of trex-res_n12; Roberto checks that these exports and the rex_n24 resume checkpoint are in his
   bprod directory (we cannot read it).

## Output and analysis

Per point: W and A per link and on average (run_meta.json), steps used. Tables W(L_d, n, K) and A(L_d, n, K)
per method; plots of W and A against K for every n, against n for every K, against L_d at fixed n and K;
points only. Fits (alpha per n and L_d, W (n-1)^2 at every K, W against L_d, A = erfc(sqrt(W)/2) point by
point) as numbers in the tables.
