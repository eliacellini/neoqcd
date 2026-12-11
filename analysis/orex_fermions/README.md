# Analysis of the O-REX fermion runs (`main/main_orex_fermions.py`)

numpy only (no torch), Python 3.9. Each script prints a plain-text table and writes `PREFIX.txt` and
`PREFIX.json`. The default `PREFIX` is `<parent of the first run>/<script name>`, which is the job
output folder. They rewrite the lost scripts behind doc/fermions.md 5j "Full ladder" (the 16^4 c = 1
plaquette bullet).

## What each script reads

Each run folder is `OUT/<run>/` of `job/debug_orex_fermions.sh`. `_load.py` holds the loaders and the
error routines.

| script | files of a run |
|---|---|
| `c1_plaquette.py` | `replica_history.npz` (labels, plaquette, therm_* in front), `run_meta.json` (K, option; optional) |
| `region_plaquette.py` | `replica_history.npz` (labels), `region_plaquette.npz` (written with `--region-plaquettes`) |
| `acceptance_work.py` | `attempts.npz`, `steps.csv`, `replica_history.npz` (exp_minus_dH), `run_meta.json` |
| `selfcheck.py` | nothing: it builds synthetic runs in a temporary folder, runs the three scripts and checks them |

Steps are counted from 0, the first thermalisation step, in every file. `--cut N` keeps steps >= N. The
default is 40: the 20 plain-REX `--therm` steps and 20 more, as in doc 5j. The rung of a slot is read
from the labels: `labels[t, slot, ladder]` is the rung of that slot after step t. Region rows use the
entry `b = slot * n_chains + ladder`.

## Estimators

- **Gamma method** (`gamma_method`; Wolff, hep-lat/0306017). The ladders are the replicas, and deviations
  are taken from the mean over all of them. The window is automatic (S = 2), tau_int is bias-corrected,
  and error² = 2 tau_int Gamma(0) / N.
- **Time-block jackknife** (`block_jackknife`, `jackknife`). The post-cut steps of each ladder are cut
  into `--bins` consecutive blocks, and the jackknife deletes one block at a time. Variances and
  exponential averages are recomputed on all rows of the remaining blocks. They are never averaged inside
  short blocks, because that is biased low (8 Dec notes).
- **c = 1 plaquette per run.** Follow the slot that carries the rung. The error is the larger of the
  Gamma error and the error from 8 time blocks × ladders. The run is then compared with the reference
  0.564898(37) (HMC, trajectories 150-503).
- **Pool over runs** (`--group`). Inverse-variance mean, with χ² and dof = runs − 1. The inflation
  factor is max(1, sqrt(χ²/dof)). By default χ² and dof are summed over the rungs (one factor per
  group); `--inflation rung` uses each rung's own χ² instead.
- **Group difference.** Per rung, (a − b) / sqrt(e_a² + e_b²), once with the plain errors and once with
  the inflated ones.
- **Regions.** For each rung, the mean of core − outside and margin − outside, with time-block errors.
  "All rungs" is the mean over the slots at each step, so the correlation between rungs is in its error.
- **O-REX − REX.** Per pair, the errors are added in quadrature. Pairs are pooled by inverse variance.
- **Windows.** The same difference in `--windows` equal parts after the cut. A weighted straight line
  through the windows gives the transient test: a slope > 0 and a last window at 0.
- **c = 1 regions.** Here 0 is expected in every run. The χ²/n of the runs against 0 gives the factor
  for the "corrected" pooled errors.
- **Swap acceptance.** The mean of the pair decision per edge. Its error is the larger of the
  time-block jackknife and the spread of the ladders.
- **Works per replica.** Mean and Var of W_gauge and W_Schur, pooled over the post-cut rows of an edge
  and a direction, then averaged over up and down. W_pair = W_up + W_down.
- **Jarzynski.** ⟨e^{−W_up}⟩ ⟨e^{−W_down}⟩ = 1 and ⟨e^{−W_pair}⟩ = 1, and ⟨W_pair⟩ − Var W_pair / 2 = 0
  for Gaussian works. At Var W_pair ≈ 3 (plain REX) a few hundred attempts miss the tail: the selfcheck
  found 0.65(6) for a planted 1. Read these checks on the O-REX edges only.
- **Block HMC.** The accepted block trajectories divided by the updates. ⟨e^{−dH}⟩ of the block HMC is
  not stored (attempts.npz keeps only the rms of dH). HMC: the acceptance from steps.csv and ⟨e^{−dH}⟩
  from replica_history.
- **Cost.** wall_s and protocol_s of steps.csv, per step and per swap attempt.

The errors come from few blocks: 8 per ladder × 2 ladders for the plaquette, 4 × 2 for the
acceptances, and 2 × 2 in a window. Read the sigmas with that number of degrees of freedom in mind; for
example, |t_7| > 3 happens in 2 % of the values.

## Job 66512278 (MODE=plaq16c)

The job ran 4 runs at 16^4, L_d = 2, 10 rungs, 2 ladders each, `--region-plaquettes`:

| GPU | run | algorithm | start |
|---|---|---|---|
| 0 | `rex_c` | REX | `start_c` (HMC chains 0-7) |
| 1 | `orex_d` | O-REX K = 8 | `start_d` (chains 8-15) |
| 2 | `rex_d` | REX | `start_d` |
| 3 | `orex_c` | O-REX K = 8 | `start_c` |

The two GPU pairs, (`rex_c`, `orex_d`) and (`rex_d`, `orex_c`), have their start subsets swapped. On
Leonardo the job folder is `output/orex_fermions/plaq16c_66512278/` of the worktree the job ran in.

1. Copy the folder to the Mac. Per run, only these files are needed: attempts.npz, steps.csv,
   replica_history.npz, region_plaquette.npz and run_meta.json. Leave out `start_c/`, `start_d/` and
   final_config.*.
2. From the repository root, run:

```bash
PY=python3   # e.g. .sunenv/bin/python of the main checkout (numpy only)
D=output/orex_fermions/plaq16c_66512278   # the copied folder
$PY -I analysis/orex_fermions/c1_plaquette.py $D/rex_c $D/rex_d $D/orex_c $D/orex_d \
    --group rex=$D/rex_c,$D/rex_d --group orex=$D/orex_c,$D/orex_d
$PY -I analysis/orex_fermions/region_plaquette.py $D/rex_c:$D/orex_d $D/rex_d:$D/orex_c
$PY -I analysis/orex_fermions/acceptance_work.py $D/rex_c $D/orex_d $D/rex_d $D/orex_c
```

The outputs go to `$D/c1_plaquette.{txt,json}`, `$D/region_plaquette.{txt,json}` and
`$D/acceptance_work.{txt,json}`. Notes on the commands:

- Pairing by start subset instead (`$D/rex_c:$D/orex_c $D/rex_d:$D/orex_d`) gives the same pooled mean
  when the weights are equal. Only the per-pair rows change.
- If the runs stopped early, the scripts truncate the region rows to the history (with a warning).
  `steps.csv` can hold a few more steps than the npz files; those steps are ignored.

Self-check (a few seconds, numpy only; exit status 1 if an assertion fails):

```bash
$PY -I analysis/orex_fermions/selfcheck.py            # --dir DIR keeps the synthetic runs and outputs
```
