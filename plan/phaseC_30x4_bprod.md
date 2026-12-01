# Phase C at 30^4: one bprod job

Plan of 2026-12-01. It replaces the stages, run table and budget of `plan/phaseC_30x4_plan.md`; the
lattice, methods, cost metrics and work model there still hold. Run list, predictions and packing:
`python plan/phaseC_30x4_bprod.py` (prints the 109 runs; `--json` writes the launcher input).

## Why one job
- Leonardo's production queue starts only large jobs: `boost_qos_bprod` takes 65-256 nodes for up to
  24 h, and its jobs start within minutes (Roberto's 72- and 96-node jobs of 30/11 started after 6-10
  min), while 1-node `normal` jobs wait for days (orex30-h0..h4 pending since 26/11).
- bprod allows 256 nodes per user. Roberto (account inf26_npqcd) submits; his two chained arrays hold
  168 nodes, so the job must fit in **88 nodes**.

## Design
- Methods: REX; O-REX; NEO-REX with the residual field and with the smearing-class field.
- **Every O-REX and NEO-REX point runs at every patch h = 0..4** (`--protocol-patch-halfsize`). The
  patch is chosen afterwards, per method (and per K), by the cost per effective sample C x tau_int(Q^2);
  nothing is fixed before tau is known.
- Per method: n4 at four K (target acceptances 20, 30, 40, 50% at h1) and n3, n6, n8 at the central K,
  each at h = 0..4. REX: n_rep = 12, 16, 20, 24.

| block | runs | nodes per run | K or n_rep | A predicted at h1 | s/step (h0..h4) |
|---|---|---|---|---|---|
| O-REX n4 | 20 | 1 | K 18, 30, **50**, 77 | .20 .30 .41 .50 | 0.98-4.86 |
| O-REX K50 | 15 | 1, 2, 2 | n 3, 6, 8 | .22 .62 .73 | 1.27-3.43 |
| NEO-REX residual n4 | 20 | 1 | K 3, 6, **10**, 16 | .18 .31 .41 .49 | 0.89-1.82 |
| NEO-REX residual K10 | 15 | 1, 2, 2 | n 3, 6, 8 | .22 .62 .72 | 1.04-1.43 |
| NEO-REX class n4 | 20 | 1 | K 7, 11, **18**, 30 | .21 .30 .40 .50 | 0.97-2.74 |
| NEO-REX class K18 | 15 | 1, 2, 2 | n 3, 6, 8 | .21 .61 .72 | 1.21-1.96 |
| REX | 4 | 3, 4, 5, 6 | n 12, 16, 20, 24 | .17 .31 .42 .51 | 0.83 |

Bold K: the centre. At h0 the work doubles (pilots: W 2.70 against 1.34 at h1) and the acceptances
drop (O-REX n4: .07-.34). Predictions: `<W> = W0 (K0/K)^alpha (3/(n-1))^2 f_h`, A = erfc(sqrt(W)/2),
with the O-REX pilot (K50 h1: W 1.34, A .41), alpha 0.90 / 0.84 / 0.80 (O-REX / class / residual, 16^4),
the class point of the phase-C plan (K18 at A = 40%), residual work = class / 1.67 (PINN Lambda ratio),
f_h from the O-REX pilots; REX from Lambda_REX = 21.48.

## Lengths and expected error on tau_int(Q^2)
- O-REX and NEO-REX: **20k steps**; the centres (n4 at the central K, every h, every method) **60k
  steps**, or until the end of the job for the costly ones (O-REX K50 h2-h4: 24k-48k).
- REX: **50k steps** (~11.7 h). Its tau should be of the order of the DEO round trip, 2 (n-1) / A ~
  90-140 steps, so 50k steps are 150-500 tau.
- The pilots give tau_int(Q^2) >= 55 steps for O-REX n4 K50 (window 300, still rising): the
  autocorrelation falls to ~0.2 within 10 steps, then a tail of 0.1-0.25 beyond 100 steps. If the tail
  decays in 150-300 steps, the Gamma window must reach 1000-1500 steps and, with 16 chains, the error
  on tau is **10-14% at 20k steps** and **6-8% at 60k**. 20k steps separate the methods; the centres
  carry the patch choice.
- A run that needs more statistics continues with `--resume` in a later job.

## Equilibration of the topology
- A run starts from cold links and 220 HB+OR sweeps without swaps (~3 min). That equilibrates the
  plaquette (0.63063 from the first steps of the pilots on) but **not the topology**: during the
  sweeps only the open-defect replica gets topology, and the periodic replica starts at Q ~ 0.
- The five O-REX pilots of 26/11 (n4 K50, h0..h4, all from that cache) show it: <Q^2> of the periodic
  replica is ~1.5-1.8 in steps 0-100, ~2-2.5 in 100-200, ~3 in 200-400 and ~4.2-5 after ~400-500
  steps. The pilots' chi_top (4.5-4.8e-6) is biased low by this transient.
- Every run therefore has an **equilibration phase in its own algorithm**, on top of the measured
  steps above: 5 x the rise time of <Q^2>, taken as ~450 steps at A = 0.41 (pilots) and scaled as 1/A,
  since topology reaches the periodic replica through the swaps: 2.2k steps at A = 0.41, 4.6k at
  A = 0.2, up to 15.8k at the lowest predicted acceptance (A ~ 0.06); at least 2k. REX: 10k.
- Q is recorded from the start. Before tau is computed, each run's cut is checked on its Q^2 history
  (plateau, and <Q^2> of the first and second half of the kept part equal within errors); a run that
  has not reached the plateau is extended with `--resume`, its measured steps counted after the cut.

## Packing
- One 24-h job, **82 nodes** (1751 of 1968 node-h used, 89%), ~1,970 node-h. The 6 nodes left of
  Roberto's 88 stay free.
- Runs share the nodes in turns: a list scheduler starts the pending run with the most node-hours that
  fits as soon as enough nodes are free. n3 and n6 run with 3 GPUs per node.
- Each run: `--max-run-minutes` up to 40 min before the end of the job, `--save-resume` (and every 60
  min), so a run cut by the job end or by a node failure resumes later. `--no-kill` keeps the job alive
  if one node fails.
- Run times assume the residual flow costs as much per protocol step as the class flow (12.5 ms at
  30^4); this is checked by the timing jobs below and the packing is recomputed with their numbers.

## Run settings (all runs, as the 30^4 pilots)
- `--beta 6.4`, 30^4, L_d 3 at time slice 15, space slice 13, batch 16 per GPU, one rung per GPU.
- `--fused-kernels --cuda-graphs --protocol-box --periodic-translation --protocol-symmetric-updates
  --save-link-work-values`, `--protocol-patch-halfsize h`, `--parameter-ladder <ladder>`.
- Q every 10 steps on the periodic replica: `--topology-every 10 --cooling-steps 60
  --topology-replicas top`.
- Thermalization in the run (220 sweeps from cold links, ~3 min, as the n4 cache), then the
  equilibration phase above.
- NEO-REX: the field is copied into its finite layer at the start of the run
  (`main/convert_cnf_to_smearing_flow.py`, as `job/debug_neorex_eval.sh`); residual with
  `RESIDUAL_MODE=class RESIDUAL_ETA_MODE=hyper`, class with `SMEARING_MODE=class`.

## Trained networks and ladders
- Networks (PG-trained fields of 26/11), in the Leonardo public area, readable by every user:
  `/leonardo/pub/userexternal/ecellini/neoqcd_fields/30x4_Ld3_b6p4/residual_pg65314649` (residual
  class, hyper eta, 210 epochs) and `.../class_pg65314647` (smearing class, 330 epochs): checkpoint,
  config, run info and metrics. Same files as `neoqcd_eta/reports/pg_distributed_<id>` (md5 checked).
- Ladders in git (below).
- REX and O-REX: `ladders/30x4_Ld3_n{3,4,6,8,12,16,20,24}.json`, from the REX swap acceptances of both
  trainings (540 epochs, 8 rungs): **Lambda_REX = 21.48 +- 0.05** (timing runs: 21.7).
- NEO-REX: PINN ladders `ladders/30x4_Ld3_n{3,4,6,8}_pinn_{reseta,class}.json` from the last 25% of
  the epochs: **Lambda_res = 8.52 +- 0.09**, **Lambda_class = 11.02 +- 0.09**.
- Thermalized caches (28-56 GB per ladder) are not shared: every run thermalizes itself.

## Analysis
- tau_int(Q^2) of the periodic replica by the Gamma method, with the window plateau checked, in steps.
- Cost per effective sample: C x 2 tau_int(Q^2) / B in updates, C = n + 2 (n-1) [(K-1) v + K v_NF]
  with v = V_patch / V (h0..h4: 3.09e-4, 1.69e-3, 5.40e-3, 1.315e-2, 2.71e-2); and in GPU time,
  t_step x n x 2 tau_int(Q^2) / B. B = 16 chains.
- h* per method (and per K) from the cost per effective sample; A, W and alpha from the same runs.

## Before the job
- [ ] Timing of NEO-REX at 30^4 (debug, 1/12): time30-neorex-h1 65809998 (residual and class, K 4 and 16,
      h1), time30-neorex-h4 65810000 (O-REX, residual and class, K 10, h4); 200 steps each on the n4
      cache. The residual had never run NEO-REX at 30^4. Update FLOW and the packing.
- [x] Ladders in git; networks in the public area.
- [ ] Launcher: one sbatch, the scheduler above over `srun` steps, one torchrun rendezvous per run,
      input from `plan/phaseC_30x4_bprod.py --json`; predictions registered in `plan/submitted_30x4.txt`.
- [ ] Debug rehearsal of the launcher (8 nodes, 25 min): O-REX n4, residual n4, class n4, residual n6
      (2 nodes x 3 GPUs), REX n12, two runs in turn on one node.
- [ ] orex30-h0..h4 (65318799-65318803): cancel when the bprod job is ready.

## Decisions (user, 1/12)
- One bprod job, submitted by Roberto, within 88 nodes.
- All patches for every run; the patch is never chosen before tau_int(Q^2) is measured.
- REX, O-REX, NEO-REX residual and NEO-REX smearing class.
- Long centres; REX 50k steps (100k was too many); the spare nodes stay free.
