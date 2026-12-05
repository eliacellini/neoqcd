# Phase C at 30^4: one bprod job

Plan of 2026-12-01. It replaces the stages, run table and budget of `plan/phaseC_30x4_plan.md`; the
lattice, methods, cost metrics and work model there still hold.

- Run list and predictions: `python plan/phaseC_30x4_bprod.py` (prints the 112 runs; `--json
  plan/phaseC_30x4_bprod_runs.json` writes the scheduler input, committed).
- Job: `sbatch -A <account> job/bprod_phaseC.sh` from the root of the checkout; it runs
  `job/bprod_scheduler.py` inside the allocation. The same command again continues the campaign.
  How-to and settings: `plan/phaseC_30x4_README.md`.

## Why one job
- Leonardo's production queue starts only large jobs: `boost_qos_bprod` takes 65-256 nodes for up to
  24 h, and its jobs start within minutes (Roberto's 72- and 96-node jobs of 30/11 started after 6-10
  min), while 1-node `normal` jobs wait for days (orex30-h0..h4 pending since 26/11).
- bprod allows 256 nodes per user. Roberto (account inf26_npqcd) submits; his two chained arrays hold
  168 nodes, so the job must fit in **88 nodes**.

## Design
- Methods: REX (run as O-REX with K = 1: no interior point, the exact REX swap with the box-local action;
  `--algorithm pt` computes n_rep whole-lattice actions per step, 4.3 s/step at n12); O-REX; NEO-REX with
  the residual field and with the smearing-class field; TREX (NEO-REX with one flow layer and no stochastic
  update, `--algorithm trex`, K = 1) with the residual field.
- **Every O-REX and NEO-REX point runs at every patch h = 0..4** (`--protocol-patch-halfsize`). The
  patch is chosen afterwards, per method and per K, by the cost per effective sample C x tau_int(Q^2);
  nothing is fixed before tau is known. TREX and REX update no patch: no h.
- O-REX and NEO-REX: n4 at four K (target acceptances 20, 30, 40, 50% at h1), and n3, n6, n8 at the
  central K, each at h = 0..4. REX: n_rep = 12, 16, 20, 24. TREX residual: n_rep = 6, 8, 12.

| block | runs | nodes per run | K or n_rep | A predicted (h1) | s/step |
|---|---|---|---|---|---|
| O-REX n4 | 20 | 1 | K 18, 30, **50**, 77 | .20 .30 .41 .50 | 0.99-4.78 |
| O-REX K50 | 15 | 1, 2, 2 | n 3, 6, 8 | .22 .62 .73 | 1.28-3.48 |
| NEO-REX residual n4 | 20 | 1 | K 3, 5, **8**, 13 | .18 .29 .39 .49 | 1.13-2.03 |
| NEO-REX residual K8 | 15 | 1, 2, 2 | n 3, 6, 8 | .21 .60 .72 | 1.20-1.75 |
| NEO-REX class n4 | 20 | 1 | K 6, 9, **15**, 24 | .21 .29 .41 .50 | 1.40-2.77 |
| NEO-REX class K15 | 15 | 1, 2, 2 | n 3, 6, 8 | .21 .61 .72 | 1.40-2.22 |
| REX | 4 | 3, 4, 5, 6 | n 12, 16, 20, 24 | .17 .31 .42 .51 | 1.03 |
| TREX residual | 3 | 2, 2, 3 | n 6, 8, 12 | .23 .39 .58 | 1.09 |

Bold K: the centre. Work model `<W> = W0 (K0/K)^alpha (3/(n-1))^2 f_h`, A = erfc(sqrt(W)/2): O-REX from the
pilot (K50 h1: W 1.34, A .41, alpha 0.90); NEO-REX from the timing jobs of 1/12 at n4 h1 (residual W 2.70
at K4, 0.78 at K16: alpha 0.895; class 4.61, 1.31: alpha 0.907; class/residual 1.71 and 1.67 = (11.02/8.52)^2
from the PINN Lambda). f_h: O-REX pilots (h0 doubles W); NEO-REX ~1 at h0 (residual K3 h0: A .19) and 0.93
at h4. REX from Lambda_REX = 21.48; TREX from erfc(Lambda_NF / (2 (n-1))), Lambda_NF = 8.52. The NEO-REX
acceptances were measured on the pilots' n4 ladder; on the PINN ladders they should be slightly higher.

## Measured costs at 30^4 (bs16, one rung per GPU, Q every 10 steps)
- O-REX pilots (26/11, K50, h0..h4): 1.28, 1.35, 1.77, 2.35, 3.48 s/step; O-REX K10 h4: 1.55 (1/12), so
  at h4 a fixed ~0.29 s per swap (copy of the 12x15^3 box) besides ~48 ms per interior point.
- NEO-REX (1/12, 65812372 on one node, 65812374 on another): residual K4 / K16 h1 1.16 / 1.33, K10 h4 1.68;
  class K16 h1 1.34, K10 h4 1.81; class K4 h1 **1.94**. Model: O-REX + 0.25 s + 6 ms K (residual) or
  12 ms K (class), never more than ~10% below a measurement.
- Rehearsal (65820159, 8 nodes, PINN ladders, 250 steps): O-REX K50 / K18 h1 1.34 / 1.21; residual K8 h1
  1.24, n6 1.18; class K15 h1 1.36, **K6 h1 1.80**; REX n12 as O-REX K1 **1.03**; TREX residual n8 1.05.
  The class flow is slower at small K (K4 1.94, K6 1.80, K15 1.36, K16 1.34; not from the Q measurement,
  the periodic chains were spread ~4 per rank; suspected: the graphed inverse falls back to eager at large
  steps, as seen for TREX class at 8^4): + 0.065 s per K below 15 in the model. REX: 1.03 s/step.

## Lengths and expected error on tau_int(Q^2)
- O-REX, NEO-REX, TREX: **16k measured steps**; the centres (n4 at the central K, every h, every method)
  **60k**, or until the end of the job for the costly ones (O-REX K50 h2-h4: 18k-41k; class K15 h3-h4,
  residual K8 h4: 31k-50k). O-REX n4 K77 h4 (4.78 s/step) runs the whole job too: ~11k of its 16k.
- REX: **50k measured steps**. Its tau should be of the order of the DEO round trip, 2 (n-1) / A ~
  90-140 steps, so 50k steps are 150-500 tau.
- The pilots give tau_int(Q^2) >= 55 steps for O-REX n4 K50 (window 300, still rising): the
  autocorrelation falls to ~0.2 within 10 steps, then a tail of 0.1-0.25 beyond 100 steps. If the tail
  decays in 150-300 steps, the Gamma window must reach 1000-1500 steps and, with 16 chains, the error
  on tau is **~12-15% at 16k steps** and **6-8% at 60k**.

## Equilibration of the topology
- 220 HB+OR sweeps without swaps from cold links equilibrate the plaquette (0.63063 from the first steps
  on) but **not the topology**: only the open-defect replica gets topology during the sweeps, and the
  periodic replica starts at Q ~ 0.
- Measured rise of <Q^2> of the periodic replica: O-REX n4 K50 h0..h4 pilots (A .26-.43): ~450 steps to
  the plateau (~4.2-5); residual n4 K3 h0 probe (65814284, A .19): 1.5 -> ~4 in ~650 steps, then 3.7-4.3
  up to 1060 steps; REX n12 probe (65814290, A .17): 1.0 -> 3.1 in 264 steps, no plateau and no round
  trip yet. The pilots' chi_top (4.5-4.8e-6) is biased low by this transient.
- Scheme (`--export-cfgs`, `--init-cfgs-from`): the **first run on a set of nodes** starts from cold links
  and equilibrates for **6k steps (REX 10k)**; every **later run** starts from the configurations exported
  by the run that ended on its nodes (each rung takes the exported rung of nearest coupling), then 220
  sweeps and **1k steps**. Only exports of runs that went past their own equilibration are used.
- The equilibration of each run is in `reports/phaseC_30x4/<run>/bprod_run.json`; Q is recorded from the
  start, and the cut is checked on each run's Q^2 history (plateau, and <Q^2> of the first and second half
  of the kept part equal within errors) before tau is computed.

## Packing
- One 24-h job, **88 nodes**: 1827 of 2112 node-h used (87%); 48 runs start at time 0 from cold links, the
  other 64 inherit. With the costs of the rehearsal every 16k run finishes inside the job, the last one ~15
  min before the deadline (19k left 31 runs at 82-100% of their steps; fixing the slow class flow at small K
  would not change this: 16.25k either way). Without more, the nodes would empty from 17.4 h on (78 busy at
  18 h, 25 at 22 h: 13% of the paid node-hours idle). So once every run of the list has started, free nodes
  continue completed runs (`<run>_ext<k>`, from their exports, until the deadline), REX first, then by
  lowest predicted acceptance (where the error on tau stays largest): REX n12 and n16 +21k (71k in all), n20
  +7k, the low-acceptance runs +2k to +8k; 63 runs extended, 97% of the node-hours used. List scheduling: the pending run with the most node-hours that fits starts as soon as
  enough nodes are free. n3 and n6 use 3 GPUs per node.
- Every run stops by itself 40 min before the end of the job (`--max-run-minutes`) with a resume
  checkpoint and an export; a run that cannot finish starts only with at least 1 h left. `--no-kill`
  keeps the job alive if a node fails; a node with two failed runs is excluded.

## Run settings (all runs)
- 30^4, `--beta 6.4`, L_d 3 at time slice 15, space slice 13, batch 16 per GPU, one rung per GPU,
  `--thermal-steps 220 --no-cfg-cache`.
- `--fused-kernels --cuda-graphs --protocol-box --periodic-translation --protocol-symmetric-updates
  --save-link-work-values`, `--protocol-patch-halfsize h`, `--parameter-ladder <ladder>`.
- Q every 10 steps on the periodic replica: `--topology-every 10 --cooling-steps 60
  --topology-replicas top`.
- NEO-REX and TREX: the field is copied into its finite layer once per (method, K) at the start of the job
  (`main/convert_cnf_to_smearing_flow.py`, in `reports/phaseC_30x4/flows/`); residual `--residual-mode
  class --residual-eta-mode hyper`, class `--hyper-smearing-mode class`.
- Outputs in `reports/phaseC_30x4/<run>` (logs in `reports/phaseC_30x4/logs/`, scheduler state in
  `reports/phaseC_30x4/scheduler_state_<job>.json`); resume checkpoints and exports in
  `$SCRATCH/neoqcd_bprod/phaseC_30x4/` (~7.5 GB per rung each; the resume checkpoint of a completed
  run is removed, the exports take ~4.4 TB for the whole campaign).

## Trained networks and ladders
- Networks (PG-trained fields of 26/11), in the Leonardo public area, readable by every user:
  `/leonardo/pub/userexternal/ecellini/neoqcd_fields/30x4_Ld3_b6p4/residual_pg65314649` (residual
  class, hyper eta, 210 epochs) and `.../class_pg65314647` (smearing class, 330 epochs): checkpoint,
  config, run info and metrics.
- REX and O-REX: `ladders/30x4_Ld3_n{3,4,6,8,12,16,20,24}.json`, from the REX swap acceptances of both
  trainings (540 epochs, 8 rungs): **Lambda_REX = 21.48 +- 0.05** (timing runs: 21.7).
- NEO-REX and TREX: PINN ladders `ladders/30x4_Ld3_n{3,4,6,8}_pinn_{reseta,class}.json` and
  `30x4_Ld3_n12_pinn_reseta.json` from the last 25% of the epochs: **Lambda_res = 8.52 +- 0.09**,
  **Lambda_class = 11.02 +- 0.09**.

## Submitting
How to run, follow and continue the job, with every setting: `plan/phaseC_30x4_README.md`.

## Analysis
- tau_int(Q^2) of the periodic replica by the Gamma method, with the window plateau checked, in steps,
  after the equilibration cut.
- Cost per effective sample: C x 2 tau_int(Q^2) / B in updates, C = n + 2 (n-1) [(K-1) v + K v_NF]
  with v = V_patch / V (h0..h4: 3.09e-4, 1.69e-3, 5.40e-3, 1.315e-2, 2.71e-2); and in GPU time,
  t_step x n x 2 tau_int(Q^2) / B. B = 16 chains.
- h* per method (and per K) from the cost per effective sample; A, W and alpha from the same runs.

## Before the job
- [x] Timing of NEO-REX at 30^4 (65812372, 65812374).
- [x] Equilibration probes (65814284, 65814290).
- [x] `--export-cfgs` / `--init-cfgs-from` with tests (test/test_init_cfgs.py, 7/7 with test_resume).
- [x] Ladders in git; networks in the public area.
- [x] Scheduler and sbatch script; dry run of the whole plan (test/test_bprod_scheduler.py).
- [x] Debug rehearsal 65820159 (8 nodes, 16 min, campaign rehearsal_12011805): REX n12 as O-REX K1,
      residual n6 (2 nodes x 3 GPUs), TREX n8, class K15 from cold links; O-REX K50, K18, residual K8,
      class K6 from the exports of the first ones (rungs mapped across ladders, e.g. [0, 4, 7, 11] from
      REX n12 to O-REX n4); 8 of 8 ended with exit 0 and an export. Acceptances as predicted: O-REX K50
      .406 (.41), K18 .187 (.20), residual K8 .407 (.39), n6 .635 (.60), class K15 .409 (.41), K6 .207
      (.21), REX n12 .165 (.17, every link .16-.18), TREX n8 .345 (.39; its c = 0 link .16).
- [x] Continuation 65822359 (2 nodes, same campaign, code 4c71814): the finished run skipped, three new
      runs started from the earlier exports (pool) and from each other, their resume checkpoints removed
      at the end. The scratch data of both tests (724 GB) deleted.
- [ ] Roberto: pull main, the check run of the README (kernels compile in his ~/.cache), submit.
- [ ] orex30-h0..h4 (65318799-65318803): cancel when the bprod job is submitted.

## Decisions (user, 1/12)
- One bprod job, submitted by Roberto, within 88 nodes.
- All patches for every run; the patch is never chosen before tau_int(Q^2) is measured.
- REX, O-REX, NEO-REX residual and NEO-REX smearing class; TREX with the residual (one flow layer).
- Long centres; REX 50k steps (100k was too many); 16k measured steps per run, so that every run finishes
  inside one 88-node job with the measured costs (19k did not).
- Later runs on the same nodes start from the configurations of the run before (user's idea); only the
  first run on each set of nodes equilibrates from cold links.
