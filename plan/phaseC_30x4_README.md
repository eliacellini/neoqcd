# Phase C at 30^4: how to run the bprod job

Everything needed to run the phase-C campaign on Leonardo: one `boost_qos_bprod` job of 88 nodes x 24 h
that runs 112 REX, O-REX, NEO-REX and TREX runs at 30^4, beta 6.4, and measures tau_int(Q^2) in each. The
reasons behind the choices are in `plan/phaseC_30x4_bprod.md`; this file is the how-to and the list of
settings.

## Quick start
1. **Code.** `git pull` (main) in the checkout the job will run from. The job runs from the directory you
   submit in and uses `.sunenv` there (`source .sunenv/bin/activate`, after `module load profile/deeplrn`
   and `module load cineca-ai/`); `src/` of the checkout goes first on `PYTHONPATH`.
2. **Check run** (debug, 2 nodes, ~15 min). It checks the environment, reads the trained networks and
   compiles the CUDA kernels into `~/.cache/neoqcd/kernels`, so that 88 nodes do not all compile at once:
   ```
   sbatch -A <account> --qos=boost_qos_dbg --nodes=2 --time=00:30:00 job/bprod_phaseC.sh \
     --campaign check --margin-minutes 3 --steps 20 --equil-first 10 --equil-inherited 10 \
     --thermal-steps 5 --only orex_n4_K50_h1,res_n4_K8_h1,class_n4_K15_h1
   ```
   `reports/output_neoqcd-phaseC_<job>` must end with `all done: 3 ended (0 with errors: [])`.
3. **Submit:** `sbatch -A <account> job/bprod_phaseC.sh` (88 nodes, 24 h, `boost_qos_bprod`, `--no-kill`).
4. **Follow it:** `reports/output_neoqcd-phaseC_<job>` has one line per start and end of a run;
   `reports/phaseC_30x4/scheduler_state_<job>.json` lists running, finished and pending runs; the log of each
   run is `reports/phaseC_30x4/logs/<run>.out`.
5. **One job does it all.** In the plan every run finishes inside the 24 h (below). The same `sbatch` again
   is only for runs that failed (a dead node, for instance): finished runs are skipped, stopped ones resume.
   Do not submit 88 nodes again for a few runs without asking.

Do not change the run list or the settings between jobs of the campaign: a resumed run refuses arguments
that differ from those it started with.

## What runs
112 runs, listed in `plan/phaseC_30x4_bprod_runs.json` (written by `python plan/phaseC_30x4_bprod.py --json
plan/phaseC_30x4_bprod_runs.json`; without `--json` it prints the table with predicted acceptance, time per
step, start time and length). Run names: `<method>_n<n_rep>_K<K>_h<h>`, `rex_n<n_rep>`, `trex-res_n<n_rep>`.

| method | runs | n_rep | K (protocol steps) | patch h | measured steps |
|---|---|---|---|---|---|
| O-REX (`orex`) | 35 | 4; and 3, 6, 8 at K50 | 18, 30, **50**, 77 | 0..4 | 16k; K50 n4: 60k |
| NEO-REX residual (`res`) | 35 | 4; and 3, 6, 8 at K8 | 3, 5, **8**, 13 | 0..4 | 16k; K8 n4: 60k |
| NEO-REX smearing class (`class`) | 35 | 4; and 3, 6, 8 at K15 | 6, 9, **15**, 24 | 0..4 | 16k; K15 n4: 60k |
| REX (`rex`) | 4 | 12, 16, 20, 24 | - | - | 50k |
| TREX residual (`trex-res`) | 3 | 6, 8, 12 | 1 | - | 16k |

- One rung per GPU; n3 and n6 run with 3 GPUs per node (one GPU idle), the others on whole nodes:
  n3, n4 on 1 node, n6 and n8 on 2, n12 on 3, n16 on 4, n20 on 5, n24 on 6.
- With the costs measured in the rehearsal every 16k run finishes inside the job (the last one ~15 min before
  the deadline). The centres (60k) run until the end of the job: the cheap ones finish, the costly ones (O-REX
  K50 h2-h4, class K15 h3-h4, residual K8 h4) stop at the deadline with 18k-45k steps. Like them, O-REX n4
  K77 h4 (4.78 s/step, the most expensive point) runs the whole job and gets ~11k of its 16k steps.
- **REX runs as O-REX with K = 1** (`--algorithm orex --orex-protocol-steps 1`): with the protocol updating
  only the interior points, K = 1 has no update inside the swap, and the work is the exact REX action
  difference, computed on the box. Do not use `--algorithm pt` at 30^4: it computes n_rep whole-lattice
  actions per step (4.3 s/step at n12 instead of 1.03).
- **TREX** (`--algorithm trex`, K = 1): the swap is one layer of the residual flow, with no stochastic update.

## Settings common to all runs
- Lattice: `--D 4 --T 30 --L 30 --N 3 --beta 6.4`; defect `--defect-size 3 --time-slice 15 --space-slice 13`;
  `--parameter-min 0 --parameter-max 1`; `--batch-size 16` (chains per rung); `--orsteps 4` (1 HB + 4 OR).
- Speed: `--fused-kernels --cuda-graphs --protocol-box`.
- Protocol: `--protocol-patch-halfsize h` (h = 1 for REX and TREX, which update no patch),
  `--protocol-symmetric-updates`, `--periodic-translation`.
- Topology: Q of the periodic replica every 10 steps, after 60 Wilson cooling steps:
  `--topology-every 10 --cooling-steps 60 --topology-replicas top`.
- Records: `--save-link-work-values` (the work of every swap), replica history (labels, plaquette, defect
  action, Q) in `replica_history.npz`.
- Start: `--thermal-steps 220 --no-cfg-cache` (220 sweeps without swaps; no configuration cache).
- Length and stop: `--steps <equilibration + measured>`, `--max-run-minutes <time to the deadline>`,
  `--save-resume --resume-dir <scratch>/resume/<run>`, `--export-cfgs <scratch>/exports/<run>`, and
  `--init-cfgs-from <export>` or `--resume` when they apply (below).
- Ladder: `--parameter-ladder` (next section).
- Environment (`job/bprod_phaseC.sh`): `OMP_NUM_THREADS=1`, `NCCL_SHM_DISABLE=1`,
  `NCCL_ASYNC_ERROR_HANDLING=0` (needed by the CUDA graphs with NCCL on torch 2.0).

## Settings per method
- O-REX: `--algorithm orex --orex-protocol-steps K --orex-mcmc-steps-per-step 1`.
- REX: `--algorithm orex --orex-protocol-steps 1 --orex-mcmc-steps-per-step 1`.
- NEO-REX residual: `--algorithm neorex --nf-layer-type residual --hyper-hidden-dim 16 --hyper-depth 2
  --residual-n-pt 1 --residual-mask-mod 4 --residual-mode class --residual-quadratic --residual-include-imag
  --residual-coeff-max 0 --residual-eta-mode hyper --neorex-protocol-steps K
  --neorex-heatbath-steps-per-step 1 --neorex-load-flow <flow> --neorex-eval-flow`.
- NEO-REX smearing class: `--algorithm neorex --nf-layer-type smearing --use-hyper-smearing
  --hyper-smearing-mode class --hyper-hidden-dim 16 --hyper-depth 2 --hyper-scale-by-delta
  --hyper-no-normalize-by-nstep --hyper-rho-eps 0 --hyper-rho-max 0 --neorex-protocol-steps K
  --neorex-heatbath-steps-per-step 1 --neorex-load-flow <flow> --neorex-eval-flow`.
- TREX residual: as NEO-REX residual with `--algorithm trex --neorex-protocol-steps 1` and no
  `--neorex-heatbath-steps-per-step`.
- `<flow>`: the trained network copied into its finite layer, once per (method, K) at the start of the job,
  by `main/convert_cnf_to_smearing_flow.py neorex <network> <flow> -- <lattice and method flags>`, into
  `reports/phaseC_30x4/flows/<method>_K<K>_neorex.pt`.

## Inputs
- Trained networks (PG trainings of 26/11 at 30^4, beta 6.4, L_d 3), readable by every Leonardo user:
  - residual: `/leonardo/pub/userexternal/ecellini/neoqcd_fields/30x4_Ld3_b6p4/residual_pg65314649/cnf_checkpoint.pt`
    (residual class, eta from the hypernetwork, 210 epochs, Lambda_NF = 8.52);
  - smearing class: `/leonardo/pub/userexternal/ecellini/neoqcd_fields/30x4_Ld3_b6p4/class_pg65314647/cnf_checkpoint.pt`
    (330 epochs, Lambda_NF = 11.02).
- Ladders (in git):
  - REX and O-REX: `ladders/30x4_Ld3_n{3,4,6,8,12,16,20,24}.json`, from the REX swap acceptances of the two
    trainings (Lambda_REX = 21.48);
  - NEO-REX residual and TREX: `ladders/30x4_Ld3_n{3,4,6,8,12}_pinn_reseta.json`; NEO-REX class:
    `ladders/30x4_Ld3_n{3,4,6,8}_pinn_class.json` (PINN ladders of the trained fields).

## How the scheduler runs them (`job/bprod_scheduler.py`)
- Inside the allocation, one `srun` step per run on whole nodes, one torchrun rendezvous per run (port
  21000 + n). When a run ends, its nodes take the pending run with the most node-hours that fits.
- **Equilibration of the topology.** Cold links + 220 sweeps leave the periodic replica at Q ~ 0; <Q^2>
  reaches its plateau after ~450-650 O-REX/NEO-REX steps. So:
  - the first run on a set of nodes starts from cold links and equilibrates for **6000 steps (REX
    10000)**;
  - a later run starts from the configurations the previous run on its nodes exported at its end
    (`--init-cfgs-from`: each rung takes the exported rung of nearest coupling), then 220 sweeps and
    **1000 steps**. Only exports of runs that went past their own equilibration are used.
  The equilibration of each run (and the export it started from) is in `reports/phaseC_30x4/<run>/bprod_run.json`:
  **the analysis drops those steps**, after checking the plateau of Q^2.
- **Time.** The deadline is the job end minus 40 min (`--margin-minutes`); each run gets `--max-run-minutes`
  up to it, then writes all outputs, its resume checkpoint and its export. A run that cannot finish starts
  only with at least 1 h left.
- **No idle nodes.** The nodes are paid for the whole job: once every run of the list has started, a node set
  that frees up continues a run that has completed as `<run>_ext<k>`: same settings, from the configurations
  the run ended with (`--init-cfgs-from` its export, no sweeps, no equilibration), new random numbers, until
  the deadline. Priority where the error on tau_int stays largest: REX first (the reference of every gain, its
  tau unknown), then the lowest predicted acceptance (slowest transport, longest tau); the centres already run
  to the end. In the plan: REX n12 and n16 +21k steps (71k in all), n20 +7k, the low-acceptance runs +2k to
  +8k, 63 runs extended; the job uses 97% of its node-hours (87% without).
- **Failures.** `--no-kill` keeps the job alive when a node dies; a node with two failed runs is not used
  again. A failed run is reported at the end of the log and starts again in the next job.

## Outputs and disk
- `reports/phaseC_30x4/<run>/`: `run_meta.json` (settings, acceptances, works, steps completed),
  `pt_metrics.csv` (log every 10 steps), `replica_history.npz` (labels, plaquette, defect action and Q per
  measurement), `link_work_values.npz`, `bprod_run.json` (equilibration, start), small.
  `reports/phaseC_30x4/<run>_ext<k>/`: the same for the continuation of <run> (its `bprod_run.json` names the
  run it extends).
- `$SCRATCH/neoqcd_bprod/phaseC_30x4/` (Leonardo scratch: no backup, files unused for ~40 days are purged):
  - `resume/<run>/`: resume checkpoint, ~7.5 GB per rung; removed when the run has completed all its steps;
  - `exports/<run>/`: final configurations, one file per rung and chain, ~7.5 GB per rung; ~4.4 TB for the
    whole campaign. They start the later runs and can start an extension of a run; delete them when the
    campaign and its checks are over.

## Analysis (per run)
- Drop the equilibration steps of `bprod_run.json`; check that <Q^2> of the first and second half of the
  rest agree.
- A `<run>_ext<k>` continues the 16 chains of <run>: chain b of the periodic replica starts from the
  configuration chain b had at the end of <run>. Append its measurements after those of <run> (no
  equilibration to drop).
- tau_int(Q^2) of the periodic replica by the Gamma method (window plateau), in steps (Q every 10 steps).
- Cost per effective sample: in updates, C x 2 tau_int(Q^2) / 16 with C = n + 2 (n-1) [(K-1) v + K v_NF],
  v = V_patch / V (h0..h4: 3.09e-4, 1.69e-3, 5.40e-3, 1.315e-2, 2.71e-2); in GPU time,
  t_step x n x 2 tau_int(Q^2) / 16.
