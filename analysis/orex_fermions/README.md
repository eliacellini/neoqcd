# Analysis of the O-REX fermion runs (`main/main_orex_fermions.py`)

numpy only (no torch), Python 3.9. Each script prints a plain-text table and writes `PREFIX.txt` and
`PREFIX.json`. The default `PREFIX` is `<parent of the first run>/<script name>`, which is the job
output folder. They rewrite the lost scripts behind doc/fermions.md 5j "Full ladder" (the 16^4 c = 1
plaquette bullet). Two more (11 December) pool several runs per setting and print to stdout:
`kscan_pool.py` (the K-scan tables, `--json` and `--markdown` outputs) and `c1_tuning.py` (the block-HMC
tuning test C(1)); see the last section.

## What each script reads

Each run folder is `OUT/<run>/` of `job/debug_orex_fermions.sh`. `_load.py` holds the loaders and the
error routines.

| script | files of a run |
|---|---|
| `c1_plaquette.py` | `replica_history.npz` (labels, plaquette, therm_* in front), `run_meta.json` (K, option; optional) |
| `region_plaquette.py` | `replica_history.npz` (labels), `region_plaquette.npz` (written with `--region-plaquettes`) |
| `acceptance_work.py` | `attempts.npz`, `steps.csv`, `replica_history.npz` (exp_minus_dH), `run_meta.json` |
| `selfcheck.py` | nothing: it builds synthetic runs in a temporary folder, runs the three scripts and checks them |
| `kscan_pool.py` | `attempts.npz`, `steps.csv` of every run of a setting (LABEL=RUN,RUN,...) |
| `c1_tuning.py` | `attempts.npz`, `steps.csv` and the run logs of every run of a tuning job (LABEL=JOBDIR) |

Steps are counted from 0, the first thermalisation step, in every file. `--cut N` keeps steps >= N. The
default is 40: the 20 plain-REX `--therm` steps and 20 more, as in doc 5j, for runs with 20 therm steps
(`MODE=plaq16c`, STHERM = 20; the L_d = 2 K scan). `MODE=ladder` of `job/debug_orex_fermions.sh` has
LTHERM = 40 by default (the L_d = 3 K scan ran with it), so there `--cut 40` drops only the therm
steps: check run_meta.json parameters.therm before choosing `--cut`. The rung of a slot is read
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
Leonardo the job folder is `ferm_runs/scal_e/output/orex_fermions/plaq16c_66512278/`.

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

## Jobs of 11 December (16^4, L_d = 3: block-HMC tuning and K scan)

doc/fermions.md 5j "Block-HMC tuning and K scan (16^4, L_d = 3)"; tables with the job ids per row in
`plot/orex_fermions_K/ld3_kscan_2026-12-11.md`. On Leonardo the outputs are in
`ferm_runs/ld3_e/output/orex_fermions/ladder_<job>/`. Copy them without `*.pt` (attempts.npz, steps.csv,
replica_history.npz, run_meta.json and the logs are enough).

- `c1_tuning.py LABEL=JOBDIR ...`: C(1) = 2 Var W_gauge(K=2) / Var W_gauge(K=1) - 1 on the two top edges,
  errors from a bootstrap over the runs (as `plot/orex_fermions_K/hmc_tuning_scan.py`) and a
  delete-one-ladder jackknife; block acceptance, A and Var W_Schur per K, cost at K = 1 and 2. It
  reproduces the L_d = 2 tuning table of the 8 December notes (jobs 66634637 and 66634631).
- `kscan_pool.py LABEL=RUN,RUN,... ...`: the runs of a setting are concatenated (ladder of run i shifted
  by 1000 i) and passed to `acceptance_work.analyse_K`, so the acceptance error is the larger of the
  time-block jackknife (`--bins` per ladder) and the spread over the runs. It adds the mean over the edges
  of <e^-W_pair> and of <W_pair> - Var/2 (time-block jackknife; too small at Var W_pair >~ 2, where the
  tail of e^-W is undersampled), the block acceptance and the pooled cost.

The exact command lines are in the docstrings of the two scripts. The c = 1 plaquette of the same runs:

```bash
D=output/orex_fermions   # the copied ld3_e folder; R = ferm_runs/scal_e/.../ladder_66483868
$PY -I analysis/orex_fermions/c1_plaquette.py \
    --group orex301=$D/ladder_66837824/m4k2a,$D/ladder_66837824/m4k4a,$D/ladder_66837824/m4k8a,$D/ladder_66837824/m4k16a,$D/ladder_66838020/m4k32a,$D/ladder_66838020/m5k8a,$D/ladder_66838020/m5k16a,$D/ladder_66838020/m5k32a \
    --group orex503=$D/ladder_66839393/m4k2b,$D/ladder_66839393/m4k4b,$D/ladder_66839393/m4k8b,$D/ladder_66839393/m4k16b,$D/ladder_66839633/m4k32b,$D/ladder_66839633/m5k8b,$D/ladder_66839633/m5k16b,$D/ladder_66839633/m5k32b,$D/ladder_66840632/m4k32c,$D/ladder_66840632/m5k16c,$D/ladder_66840632/m5k32c \
    --group rex=$D/ladder_66840632/rexc,$R/a_rex --out c1_all
```

## NEO-REX runs (`--flow`) and paired comparisons

A NEO-REX run (`main_orex_fermions.py --flow`, doc/fermions.md 5j "NEO-REX with fermions") writes three
more fields per attempt in attempts.npz (flow_gauge, lnJ, flow_pf) and four more columns in steps.csv
(flow_solves, flow_cg_iter, flow_s, flow_replica_solves). The flow fields are zero in the --therm steps
and at K = 1 (unless `--flow-k1`). `_load.py` holds their names (`FLOW_ATTEMPT_KEYS`,
`FLOW_STEP_FIELDS`) and `work_parts`, which splits the work into gauge, flow_gauge, −lnJ,
G = gauge + flow_gauge − lnJ, flow_pf, Schur and the total W. For an O-REX run, G = W_gauge.

| script | files of a run | what it gives |
|---|---|---|
| `acceptance_work.py` | as above | for NEO-REX runs, the tables below; for runs without the flow fields, the O-REX output byte for byte (checked on the synthetic runs) |
| `compare_runs.py` | `attempts.npz`, `steps.csv`, `replica_history.npz`, `run_meta.json` | `REF:RUN` pairs of runs made with the same seed: differences RUN − REF of A and Var G, the ratio of Var G, gain per unit cost |
| `acceptance_limit.py` | `attempts.npz`, `run_meta.json` (seed) | groups `LABEL=RUN,RUN` (the first is the reference), the same steps for all: per K and edge the pair work and its parts, A against the Gaussian erfc(sqrt(Var W_pair/8)), the acceptance without G or with G alone, the moments of W_pair; differences to the reference, paired by seed |

**acceptance_work.py on a NEO-REX run.** The run's header line ends with `[NEO-REX]`. The first
table (A, W_gauge, W_Schur, Var W_pair) is the O-REX one. After it come:
- the mean ⟨x⟩ and Var x of every part, per edge, for up, down and avg (the mean of the two
  directions), and the mean over the edges of avg. Var is taken within a direction, because up and down
  have opposite means;
- Cov(G, flow_pf), Cov(G, Schur), Cov(flow_pf, Schur) per replica (within a direction, then
  averaged), their correlations r, and per pair ⟨W_pair⟩, Var W_pair and Var(W_pair − Schur_pair);
- Jarzynski: ⟨e^{−W}⟩ up, down, their product and ⟨e^{−W_pair}⟩, with ⟨W⟩ − Var W/2, the block HMC
  acceptance and rms dH, N_eff and the tail count;
- the cost line of the layers: flow_s per attempt and per step, its share of the protocol time and
  of the step time, and the block pseudofermion solves per attempt. flow_s sums the maps and their
  pseudofermion solves; the driver does not record the split.

All errors are the time-block jackknife of the O-REX part, except the Jarzynski ones. The JSON gains
`per_K[i].neorex` (per_edge, mean_over_edges, jarzynski), `runs[j].flow` (`run_meta.json` run.flow)
and the `flow_*` keys of `hmc_cost`.

**Jarzynski error and warning.** The jackknife alone misses the lower tail of W that holds the
exponential average: the self-check found 0.65(6) for a planted 1 at Var W_pair ≈ 3. So the error
is the larger of:
- the jackknife;
- the lognormal error exp(−⟨X⟩ + Var X/2) · sqrt((e^{Var X} − 1) g / N). This is the error of N/g
  independent Gaussian works. N is the number of attempts on the edge, and g ≥ 1 is the
  autocorrelation factor of ⟨X⟩ from its jackknife error.

The criterion of the warning: for Gaussian W_pair, half of ⟨e^{−W_pair}⟩ comes from attempts with
W_pair < ⟨W_pair⟩ − Var W_pair. The expected number of those is tail = N_eff Φ(−sqrt(Var W_pair)),
with N_eff = N/g. When tail < 10, the line of the edge ends with `meaningless` and a `WARNING` line
follows. Var W_pair above about 3.8 fails it at N_eff = 380, and above about 5.4 at N_eff = 1000.
Heavier tails than Gaussian make it worse. In the 8^4 pilot (job 66838523), Var W_pair was 14-16 on
every edge, so every edge is flagged there.

**compare_runs.py: what is paired.** `MODE=neorex8` runs every entry of NRUNS with the same seed
(NSEED) and start. At equal seeds the driver's streams (trajectories, swap uniforms, block updates,
Schur draws) draw the same numbers in both runs, step by step. NEO-REX adds only its own stream for
the layers' pseudofermions, and builds the network inside `fork_rng`.
- Paired: the attempts, matched one to one by (step, parity, edge, ladder, direction) on the measured
  steps both runs reached. The script checks that these keys, K and the couplings agree row by row.
  Matched attempts share the swap uniform and the block and Schur draws.
- What is no longer common: the configurations, after the first accepted K > 1 swap of a ladder in
  either run. The script prints that step per ladder (the first step whose plaquette or labels differ
  in replica_history.npz), and whether the --therm swaps gave identical works.
- Errors of differences and ratios: delete-one-block jackknife, with the same time blocks (`--bins`
  per ladder of the common steps) deleted in both runs. It keeps whatever correlation is left, and it
  is valid without any. `[indep]` is the error of independent runs on the same rows. Acceptances and
  dA also take the floor of the ladder spread, as in acceptance_work.py.
- Not paired: the steps only one run reached (the line "all steps, unpaired" uses them, with errors
  in quadrature), and the seconds, which are taken as exact. Pairs whose rows cannot be matched (other
  seed, ladder, chains or K cycle) get the unpaired comparison only; the reason is printed.
- Gain per unit cost = (A_run / A_ref) / (t_run / t_ref). t is the seconds per swap attempt, for the
  whole step (`gain wall`) and for the protocol only (`gain prot`). This is acceptance per second, not
  C·τ. The time ratio is only meaningful if each run had a GPU to itself: neorex8 deals the runs round
  robin over the visible GPUs.

**Commands.** As in the O-REX section: copy per run attempts.npz, steps.csv, replica_history.npz and
run_meta.json, then run from the repository root.

`MODE=neorex8` (runs n8_orex, n8_joint, n8_qb, n8_init; THERM8 = 30, so the default `--cut 40` fits),
e.g. job 66838523 (`ferm_runs/neo_e/output/orex_fermions/neorex8_66838523/` on Leonardo):

```bash
PY=python3   # numpy only
D=output/orex_fermions/neorex8_66838523
$PY -I analysis/orex_fermions/acceptance_work.py $D/n8_orex $D/n8_joint $D/n8_qb $D/n8_init
$PY -I analysis/orex_fermions/compare_runs.py $D/n8_orex:$D/n8_joint $D/n8_orex:$D/n8_qb \
    $D/n8_orex:$D/n8_init $D/n8_init:$D/n8_joint
```

A 16^4 pilot, or any folder of runs made with one seed. The run names come from the job script's
mode. Every subfolder with attempts.npz is a run. The reference is the O-REX run (the NRUNS entry with
no checkpoint) or the untrained field. Set `--cut` to at least the runs' `--therm` (run_meta.json
parameters.therm) plus a few steps:

```bash
D=output/orex_fermions/<mode>_<job>
CUT=40                                  # >= parameters.therm of run_meta.json
RUNS=(); for r in "$D"/*/; do [[ -f "$r/attempts.npz" ]] && RUNS+=("${r%/}"); done
$PY -I analysis/orex_fermions/acceptance_work.py "${RUNS[@]}" --cut $CUT
REF=$D/<reference run>
PAIRS=(); for r in "${RUNS[@]}"; do [[ "$r" != "$REF" ]] && PAIRS+=("$REF:$r"); done
$PY -I analysis/orex_fermions/compare_runs.py "${PAIRS[@]}" --cut $CUT
```

The outputs go to `$D/acceptance_work.{txt,json}` and `$D/compare_runs.{txt,json}`.

**Self-check.** `selfcheck.py` also builds five runs as `MODE=neorex8`: n8_orex, n8_joint, n8_qb
and n8_init at seed 8400, and n8_s2 at seed 8401 with the K cycle 8,4. They have the files, keys and
shapes of the driver, Gaussian work parts with planted means and covariances, shared swap uniforms
and --therm works, and histories that are identical until the first accepted K > 1 swap. A wide Schur
term on one edge of n8_init must raise the warning. The checks:
- acceptance_work.py: an exact recomputation of the statistics from attempts.npz; sweeps of the
  planted values; the warning on that edge only; the cost shares;
- compare_runs.py: the planted divergence steps; dA, dVar G, the Var G ratio and the gain per edge;
  the shrinking of the errors by the pairing; the unpaired fallback for n8_s2.

- acceptance_limit.py: n8_orex (reference), n8_qb and n8_joint; the pair variances of W, G and
  flow_pf + Schur, ⟨min(1, e^{−W_pair})⟩ and the Gaussian prediction against the planted acceptance,
  zero skewness and excess kurtosis, the identity Var W = Var G + Var rest + 2 Cov, the differences.

On 30 other seeds of the generator, the NEO-REX checks failed once: the Var sweep of the Schur part,
with mean z² 1.93 over 48 values, a 3.6σ event.

## What limits the acceptance (`acceptance_limit.py`, 12 December)

The question of doc 5j "What caps the acceptance at K = 16": the trained fields halve Var G at every K,
but the acceptance gains +0.17 at K = 4 and only +0.04 at K = 16. The script pools runs into groups,
cuts every run to the steps all of them reached, and labels the jackknife blocks by seed, ladder and
time block, so that runs of the same seed in two groups (o16 with qk, o16b with qkb) are paired.

```bash
D=<copy of ferm_runs>; N2=$D/neo2_e/output/orex_fermions; N3=$D/neo3_e/output/orex_fermions
$PY -I analysis/orex_fermions/acceptance_limit.py \
  orex=$N2/neorex16_66842708/o16,$N2/neorex16_66844411/o16b \
  quenched=$N3/neorex16_66847404/qk,$N3/neorex16_66847404/qkb --out <prefix>
```

Read A_exp = ⟨min(1, e^{−W_pair})⟩ against A_g_var = erfc(sqrt(Var W_pair/8)): their agreement means
the works are Gaussian enough that Var W_pair alone sets the acceptance. A_perfect (G_pair = 0) is the
ceiling a perfect gauge flow leaves with the measured flow_pf and Schur terms. A_noG (G at its mean)
violates Crooks (a work of zero variance and positive mean) and is printed because it was asked for,
not as a reachable value.

