# 30^4 scaling grid job: how to run it

One job of 88 nodes for 24 h on `boost_qos_bprod` (`job/bprod_scaling.sh`), run by `job/bprod_scheduler.py`
from the run list `plan/scaling_grid_30x4_runs.json` (made by `plan/scaling_grid_30x4.py`; design, model and
budget in `plan/scaling_grid_30x4_plan.md`):

- 76 nodes: the scaling grid, W and A of O-REX, NEO-REX residual and NEO-REX class against K, n and the defect
  size L_d = 2, 3, 4, 5 at 30^4, beta 6.4, patch h1: 613 points in 72 chains, 1400 measured steps per point,
  planned to end in ~21 h.
- 12 nodes: five tau_int chains at acceptance 0.50 that continue phase-C runs until the end of the job
  (orex_n4_K77_h1, class_n4_K24_h1, res_n4_K13_h1 from their exports, rex_n24 from its resume checkpoint, a new
  TREX residual n11 from the export of trex-res_n12).

## Steps

1. Use the checkout that ran phase C (rex_n24 resumes in its own directory `reports/phaseC_30x4/rex_n24`, and
   the other chains start from `$SCRATCH/neoqcd_bprod/phaseC_30x4/exports`), and update it:

       git pull origin main

2. Check the phase-C inputs (six files):

       ls $SCRATCH/neoqcd_bprod/phaseC_30x4/exports/{orex_n4_K77_h1_ext1,class_n4_K24_h1_ext1,res_n4_K13_h1_ext1,rex_n20,trex-res_n12}/DONE \
          $SCRATCH/neoqcd_bprod/phaseC_30x4/resume/rex_n24/latest.json

   If an export is missing, tell us before submitting. Without `latest.json` the job still runs: rex_n24 then
   starts from the export of rex_n20 (`rex_n24_restart`).

3. Let us read the outputs (as for phase C):

       mkdir -p reports/scaling_30x4
       setfacl -R -m u:ecellini:rwX reports/scaling_30x4 && setfacl -R -d -m u:ecellini:rwX reports/scaling_30x4

4. Submit from the root of the checkout:

       sbatch -A <account> job/bprod_scaling.sh

   and send us the job id.

## What the job does and writes

- At the start it converts the NEO-REX flows of every (method, L_d, K) from the trained fields in
  `/leonardo/pub/userexternal/ecellini/neoqcd_fields/30x4_Ld{2,3,4,5}_b6p4` (a few minutes).
- Each chain runs its K values in order on the same nodes; its first run starts from cold links (220 sweeps
  without swaps, 2000 steps of equilibration), every next one from the configurations of the run before it
  (200 steps of equilibration). The longest chains start first; a run starts only if its predicted time fits
  before the end of the job, so no point is cut short. A run that fails is tried once more on other nodes
  (`<run>_r2`).
- Outputs: `reports/scaling_30x4/<run>/` (run_meta.json, pt_metrics.csv, link work values), job log
  `reports/output_neoqcd-scaling_<jobid>`, scheduler state `reports/scaling_30x4/scheduler_state_<jobid>.json`,
  run logs `reports/scaling_30x4/logs/`. rex_n24 goes on writing into `reports/phaseC_30x4/rex_n24`.
- Scratch: configuration exports in `$SCRATCH/neoqcd_bprod/scaling_30x4/exports` (n_rep x 7.5 GB per run). The
  scheduler keeps only the last export of each chain: ~6 TB at the end (all exports would be ~38 TB); resume
  checkpoints are removed when a run completes.
- Rehearsal in debug before this job: job 66306685 (chains, L_d = 2, 3, 4, TREX n11 on 4 + 4 + 3 GPUs).
