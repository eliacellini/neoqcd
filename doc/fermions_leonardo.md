# Leonardo how-to for the fermion branch (tests and pilots on the debug QOS)

Script: `job/debug_tests_fermions.sh`, in `fermions` at 032a709 (rebase `wip/<tag>` on `fermions`
to get it). Debug QOS only (`boost_usr_prod`, `boost_qos_dbg`, 1 GPU, 8 CPUs, 30 min by default);
the serial partition is NOT used (user's decision, 21:40 UK).

Status: the post-merge suite (3b58a36) is GREEN on a debug GPU node: job 65385077, 588 tests,
0 failures, 0 errors, 17 skipped (2 GPUs, 16 files in parallel, suite wall 4 min 18 s); and on CPU
only (serial partition, job 65385138, before the user's change): 542 tests, 0 failures, 23
skipped, wall 20.8 min on 4 CPUs (= 2 cores with hyperthreading). The debug script itself is
VERIFIED: job 65385447 ran a quoted glob, two dotted names and a `-- env GRID=0 bash
job/debug_bench_fermions.sh` pilot in one job (units 29 s, pilot 4.5 min, summary and exit
code as described below).

Below, `LEO` stands for
`ssh -S /tmp/claude-501/leo.sock -o BatchMode=yes ecellini@login05-ext.leonardo.cineca.it`
and `W=/leonardo_work/INF26_sft/ecellini/ferm_wt`.

## 1. Worktree on Leonardo (once)

    LEO "cd /leonardo_work/INF26_sft/ecellini && git -C neoqcd_test worktree add --detach ../ferm_wt/<tag> 5b89999 && mkdir -p ferm_wt/<tag>/reports ferm_wt/<tag>/output"

## 2. Ship your branch (every time; the bundle always starts from 5b89999)

    cd $SP/wt/<tag> && git bundle create $SP/<tag>.bundle 5b89999..wip/<tag>
    LEO "cat > $W/<tag>.bundle" < $SP/<tag>.bundle
    LEO "cd $W/<tag> && git fetch -q ../<tag>.bundle wip/<tag> && git checkout -q --detach FETCH_HEAD && git log --oneline -1"

Never re-checkout a worktree while one of your jobs runs (or is pending) in it: use `<tag>2`.

## 3. Submit (check the queue first: fewer than 2 `ferm-*` AND fewer than 4 jobs in total)

    LEO 'squeue -u ecellini -h -q boost_qos_dbg -o "%i %j %t"'
    LEO "cd $W/<tag> && sbatch --chdir=\$PWD -J ferm-<tag>-tests job/debug_tests_fermions.sh [units] [-- command ...]"

- no unit: the whole fermion suite (45-46 files, slowest first). Measured: 400 s wall with the
  default 8 CPUs and 1 GPU (job 65388820, 623 tests), 267 s with `--cpus-per-task=16
  --gpus-per-node=2` (job 65396507, 638 tests, the 2-GPU device tests included); slowest files
  ddhmc 190-270 s, clover, hasenbusch, rhmc, nemcmc, staggered_hmc 160-230 s.
- Queue: with several agents follow "Queue turns" below.
- units: file stems `test_fermions_ddhmc`, quoted globs `'test_fermions_pg*'` (one unit per file),
  dotted names `test_fermions_pg_loss.JointLossTest` or `...JointLossTest.test_x`; `test/<stem>.py`
  and `test.<name>` also accepted; `none` = no test. A name that matches no file stops the job at
  once (exit 2, message in the log).
- `-- command ...`: run after the tests in the same job (whatever their outcome), GPU available,
  output in the job log; e.g. `-- python main/main_hmc.py --device cuda ...` or
  `-- env MODE=validate bash job/debug_bench_fermions.sh` (other job scripts run fine with
  `bash`; their #SBATCH lines are ignored). Prefix `srun`/`torchrun` yourself if needed.
- slow tests: `sbatch --export=ALL,NEOQCD_SLOW=1 ...` (or `NEOQCD_SLOW=1 sbatch ...`); the
  NEOQCD_* variables are printed in the header. The slow DD test needs ~21 min: give it its own
  job or few other units.
- `--time`, `--cpus-per-task` (= units in parallel; or `NPAR=`), `--gpus-per-node` override as usual.
- deadline: units and command are killed at the job's end minus 90 s (`MARGIN=`), so the
  summary always prints. rc 124 = killed at the deadline (the unit's log ends with the Python
  stacks of all threads: SIGABRT + faulthandler), `notrun` = never started.

## 4. Wait and read

    LEO "until ! squeue -h -j <id> | grep -q .; do sleep 120; done"        # Bash run_in_background
    LEO "sacct -j <id> -X -o state,exitcode,elapsed"                       # FAILED = some unit failed
    LEO "cd $W/<tag> && sed -n '/^=== tests done/,\$p' reports/output_ferm-<tag>-tests_<id>"
    LEO "cat $W/<tag>/output/tests_fermions/<id>/<unit>.log"                # one unit's full log

The summary has: one row per unit (rc, seconds, tests run, OK/FAILED line), TOTAL, the slowest
units, every skipped test with its reason, the last 150 lines of every failed unit's log, then
`=== TESTS OK|FAILED` and the command's output and exit code. stderr of the job (module loads)
is in `reports/errors_<name>_<id>`.

## Limits met

- Debug QOS: the user may have 2 RUNNING jobs; the other session usually holds both, so expect
  10-25 min in the queue (`QOSMaxJobsPerUserLimit`). Pack: one job per round of tests (+ pilot).
- Kernel builds: the fused-kernel tests compile their libraries (nvcc 12.1, g++ 12.2 from the
  cineca-ai module) into temporary caches, seconds each; no setup needed.
- Login nodes: no python, no compilation (only git/ls/cat/squeue/sbatch).

## Queue turns (several agents sharing the debug QOS)

Without turns some agents never get a slot (night of 27 November). Rules:
- Each agent has AT MOST ONE job in the queue (pending or running) at any time.
- Turns are first come, first served through the file `$SP/ferm_queue.txt` (one tag per line).
  To submit: append your tag as a new line if it is not already there
  (`grep -qx <tag> $SP/ferm_queue.txt || echo <tag> >> $SP/ferm_queue.txt`). You may sbatch only
  when your tag is the FIRST line and a slot is free; right after a successful sbatch remove your
  line (`sed -i '' '/^<tag>$/d' $SP/ferm_queue.txt`). Check every 3-5 minutes, in one background
  until-loop that does check + sbatch + line removal itself, so that a turn is not lost while you
  are idle.
- A slot is free when, in `squeue -u ecellini -h -q boost_qos_dbg -o "%j"`: there are fewer than 2
  `ferm-*` jobs if any job of the other session (name not starting with `ferm-`) is there; fewer
  than 3 `ferm-*` jobs if the other session has none. Never more than 3 of ours: the fourth
  submission slot of the user stays free for the other session.
- If the first line belongs to an agent that is clearly gone (its tag has been first for more than
  20 minutes with a free slot), remove that line and go on.

## Access

Plain `ssh leonardo` can fail host-key checking: `login.leonardo.cineca.it` rotates over four login
nodes with different host keys. Open one master socket on a specific node and use it everywhere:

    ssh -o BatchMode=yes -M -S /tmp/claude-501/leo.sock -o ControlPersist=11h -o ServerAliveInterval=60 -fN ecellini@login05-ext.leonardo.cineca.it

The CINECA certificate lasts 12 hours and only the user renews it (`step ssh login`); check its
remaining life before a long unattended run (`ssh-add -L | head -1 | ssh-keygen -L -f - | grep Valid`).
`SP` in the commands above is any scratch directory on the local machine.

## Several agents on one repository

Every agent works in its own git worktree, but worktrees share the stash stack of the repository:
`git stash` in one worktree can be popped by another (it happened on 5 December, at a rebase asked
of two agents at the same time). Never use `git stash`: before a rebase commit the uncommitted work
to a temporary local branch, and reset it afterwards.

## Worktrees are temporary, run outputs are kept elsewhere

A worktree under `ferm_wt/` is a throwaway copy of the code for one shipped state: remove it once
its jobs are read (`git -C neoqcd_test worktree remove --force ../ferm_wt/<tag>`), otherwise they
pile up (43 of them, 4.2 GB, by 5 December). Run outputs worth keeping (thermalised
configurations, validation runs that will be extended) are moved first to
`/leonardo_work/INF26_sft/ecellini/ferm_runs/<tag>/output/...`, with the same relative path they
had in the worktree; the job scripts' default start configurations point there (e.g. the 8^4
Wilson ensemble at beta 5.6, kappa 0.153 in `ferm_runs/dd3/output/start_sources/` and
`ferm_runs/infra3/output/hmc_fermions/`).
