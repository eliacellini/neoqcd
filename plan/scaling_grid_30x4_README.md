# 30^4 scaling grid jobs: how to run them

Two jobs of 65 nodes on `boost_qos_bprod`, the second starting when the first ends, both run by
`job/bprod_scheduler.py` in the campaign `scaling_30x4` (run lists made by `plan/scaling_grid_30x4.py --split`;
design, model and budget in `plan/scaling_grid_30x4_plan.md`):

- **Job A** (`job/bprod_scaling_a.sh`, 24 h, `plan/scaling_grid_30x4_runs_a.json`):
  - 12 nodes: five tau_int chains at acceptance 0.50 that continue phase-C runs until the end of the job
    (orex_n4_K77_h1, class_n4_K24_h1, res_n4_K13_h1 from their exports, rex_n24 from its resume checkpoint, a
    new TREX residual n11 from the export of trex-res_n12);
  - 53 nodes: the scaling grid at defect size L_d = 4, 5, i.e. W and A of O-REX, NEO-REX residual and NEO-REX
    class against K and n at 30^4, beta 6.4, patch h1: 370 points, 1400 measured steps each, planned to end in
    ~20 h.
- **Job B** (`job/bprod_scaling_b.sh`, 12 h, `plan/scaling_grid_30x4_runs_b.json`):
  - 12 nodes: the same five chains, each from the configurations it ended with in job A;
  - 53 nodes: the grid at L_d = 2, 3 (243 points, ~8.5 h), and any grid point of job A that did not finish.

## Steps

1. Use the checkout that ran phase C (rex_n24 resumes in its own directory `reports/phaseC_30x4/rex_n24`, and
   the other chains start from `$SCRATCH/neoqcd_bprod/phaseC_30x4/exports`), and update it:

       git pull origin main

2. Check the phase-C inputs (six files):

       ls $SCRATCH/neoqcd_bprod/phaseC_30x4/exports/{orex_n4_K77_h1_ext1,class_n4_K24_h1_ext1,res_n4_K13_h1_ext1,rex_n20,trex-res_n12}/DONE \
          $SCRATCH/neoqcd_bprod/phaseC_30x4/resume/rex_n24/latest.json

   If an export is missing, tell us before submitting. Without `latest.json` the jobs still run: rex_n24 then
   starts from the export of rex_n20 (`rex_n24_restart`).

3. Let us read the outputs (as for phase C):

       mkdir -p reports/scaling_30x4
       setfacl -R -m u:ecellini:rwX reports/scaling_30x4 && setfacl -R -d -m u:ecellini:rwX reports/scaling_30x4

4. Submit both from the root of the checkout, B with a dependency on A:

       jid=$(sbatch --parsable -A <account> job/bprod_scaling_a.sh)
       sbatch -A <account> --dependency=afterany:$jid job/bprod_scaling_b.sh

   and send us the two job ids. `afterany`, not `afterok`: the scheduler exits with an error code if any run
   failed, and B must start anyway.

## What the jobs do and write

- At the start each job converts the NEO-REX flows of its (method, L_d, K) from the trained fields in
  `/leonardo/pub/userexternal/ecellini/neoqcd_fields/30x4_Ld{2,3,4,5}_b6p4` (a few minutes).
- Each grid chain runs its K values in order on the same nodes; its first run starts from cold links (220
  sweeps without swaps, 2000 steps of equilibration), every next one from the configurations of the run before
  it (200 steps of equilibration). The longest chains start first; a run starts only if its predicted time fits
  before the end of the job, so no point is cut short. A run that fails is tried once more on other nodes
  (`<run>_r2`). Job B skips the points job A completed and runs the rest.
- Outputs: `reports/scaling_30x4/<run>/` (run_meta.json, pt_metrics.csv, link work values), job logs
  `reports/output_neoqcd-scaling-{a,b}_<jobid>`, scheduler state `reports/scaling_30x4/scheduler_state_<jobid>.json`,
  run logs `reports/scaling_30x4/logs/`. rex_n24 goes on writing into `reports/phaseC_30x4/rex_n24`.
- Scratch: configuration exports in `$SCRATCH/neoqcd_bprod/scaling_30x4/exports` (n_rep x 7.5 GB per run). The
  scheduler keeps only the last export of each chain: ~6 TB at the end (all exports would be ~38 TB); resume
  checkpoints are removed when a run completes.
- Rehearsal in debug before these jobs: job 66306685 (chains, L_d = 2, 3, 4, TREX n11 on 4 + 4 + 3 GPUs).
