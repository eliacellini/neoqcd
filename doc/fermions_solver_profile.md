# Solver profile of the N_f = 2 Wilson HMC

This page measures where the solver time of the N_f = 2 Wilson HMC goes and what the standard
speed-ups would buy. It is written for whoever builds O-REX / NEO-REX with fermions on top of the
fused path. Nothing in the package was changed. The script is `main/profile_solver_fermions.py`,
the job is `job/debug_profile_solver_fermions.sh` and the helper tests are
`test/test_fermions_profile_solver.py`.

Every number is labelled. **[measured]** means it comes from the jobs listed in §2.
**[estimate]** means it is derived from measured numbers by the stated argument and was not run.

## 1. Verdict

- **The solves are 89-93% of the trajectory time** at every size measured [measured]. A
  production trajectory (τ = 1, 10 Omelyan steps) has 21 force solves and 1 action solve. A
  force solve takes 130-200 CG iterations per configuration.
- **Best cheap gain, and exact: start the force solves from zero at a looser tolerance.** In
  double precision the trajectory gets faster by:

  | force tolerance | 8^4 B16 | 16^4 B1 | 16^4 B16 |
  |---|---|---|---|
  | 1e-7 | 1.28× | 1.37× | 1.39× |
  | 1e-6 | 1.45× | 1.56× | 1.66× |

  [measured]. With a zero guess the MD map stays reversible to 1e-14 at every tolerance
  [measured]. At 1e-7 the dH shift against production is ≤ 3e-4, against dH rms 0.12-0.69. The
  batched `lean_cg` must also freeze samples that have converged; otherwise one replica's force
  depends on its batch-mates at the tolerance level (§5.3, small change).
- **Mixed precision** (`--precision mixed`, already there) gains more as volume × batch grows:
  1.14× at 8^4 B16, 1.21× at 16^4 B1, **1.63× at 16^4 B16**. It is **slower** (0.79×) at 8^4 B1
  [measured]. **Combined with a zero guess at 1e-7 it gives 1.42× at 8^4 B16, 1.55× at 16^4 B1
  and 2.24× at 16^4 B16** [measured].
- **At small sizes the operator is not doing GPU work.** Up to 8^4 B4 a hop costs a flat
  24 µs, against a bare launch floor of 5.7 µs. At 8^4 B1, about 93% of a CG iteration is
  host/launch overhead. CUDA graphs could gain 3-6× per iteration there, about 1.3× at
  8^4 B16 and 16^4 B1, and nothing at 16^4 B16 [estimate].
- **Little or nothing:**
  - Chronological guesses: minimal-residual extrapolation (MRE) gains 6% over the production
    "last" guess at tolerance 1e-10, and it breaks reversibility.
  - Hasenbusch at κ = 0.153 gives nothing at 8^4: the best setting is 1.04(9)× at equal dH.
    At 16^4 B16 it needs 1.22(11)-1.31(12)× fewer CG loops at equal dH. With the fused
    Hasenbusch terms this becomes at most 1.11(3)× in time (1.02(2)× per accepted trajectory,
    §5.5).
  - Exact low-mode deflation: 2.35× fewer iterations with 64 modes at 8^4, but the modes change
    with U at every MD step, and at 16^4 the low modes are 16× denser.
  - Schwarz (SAP) with 4^4 blocks on one GPU: 2.5-3.4× more operator work than CG.
- **Cheaper CG iterations (6 December, §8):** `--cg-kernel iter12_c3` (one library call per
  iteration, 12-real links, one thread per site; opt-in) on top of the fast path gives 1.30× per
  trajectory at 8^4 B16 and 1.12× at 16^4 B16 [measured]; an HMC run with the sibling variant
  `fused12_c3` (same hop) reproduces the long-run plaquette (0.4σ) and ⟨e^{−ΔH}⟩ = 1 (0.9σ).

## 2. Method

- **Hardware and software.** One NVIDIA A100-SXM-64GB (Leonardo booster, debug QOS), torch
  2.0.0a0 (cineca-ai), branch `prof` started from `fermions`.
- **Jobs.**
  - 66239172, validation, FAILED (exit 1). The helper unit tests passed and the tiny 4^4 run
    passed every section but `schwarz` (4^4 blocks do not fit a 4^4 lattice; the job now passes
    `--block 2`). The runs from the checkpoint failed on the directory path, which the script now
    resolves to `<dir>/checkpoint`.
  - 66239423: runs `b16`, `t16`, `b1`, COMPLETED in 6 min.
  - 66240570: runs `b16c`, `t16c`, `t16b16` (the combined variants and 16^4 B16) plus the unit
    tests (5 of 5 passed), COMPLETED in 12 min.

  Both measurement jobs ran earlier states of the committed script (9ad1be7, f921fe4; squashed
  away). The measurement code is the same; only the two printing fixes below differ.
- **Physics.** Wilson N_f = 2 at β = 5.6, κ = 0.153, with even-odd preconditioning.
  - D̂ = 1 − κ² H_eo H_oe on the even half lattice, and M = D̂†D̂.
  - Pseudofermion φ = D̂†η, with η Gaussian. The action is S = φ† M⁻¹ φ.
  - "Hop" is one application of H_eo or H_oe (fused CUDA kernel, `soa` link layout).
  - One CG iteration costs one application of M, which is four hops.
- **Configurations.** The thermalised w8f ensemble: 8^4, trajectory 500, a checkpoint copy in
  `ferm_runs/dd3/output/start_sources/wilson_8x8_b5.6_k0.153_fused`.
  - B16 = replicas 0-15 and B1 = replica 0.
  - **16^4 is the 8^4 configuration tiled 2^4** (a periodic repeat of the links, `--tile 2`).
    A tiled 16^4 configuration has the spectrum of the 8^4 one with all 16 twisted boundary
    conditions. Its low modes are therefore 16× denser than at 8^4, and its smallest eigenvalue
    is lower (5.1e-3 against 7.7e-3 for replica 0). Iteration counts, timings and solver
    behaviour are representative of a 16^4 lattice at this β and κ. Physical observables of the
    tiled lattice are not, and none are quoted.
- **Production solver** (the w8f settings, `--md-kernels all`):
  - `FusedMDHamiltonian` + `FusedHMC`, τ = 1, 10 Omelyan steps × 4 gauge substeps;
  - `lean_cg` with the fused CG step, force tolerance 1e-10, action tolerance 1e-12, convergence
    check every 10 iterations;
  - initial guess = the previous solution of the trajectory ("last"); the first force solve
    after the heat bath starts from zero.
- **Counts.**
  - *Loops* are CG loop iterations of the whole batch, i.e. applications of M. This is the cost.
  - *Iterations* are per configuration, counted until that configuration's own convergence.
    For a batch, loops = the maximum over the configurations, rounded up to the check interval
    of 10.
- **Timing.** `bench_fermions.time_calls`: synchronised trials, median of 3, after warm-up. The
  spread between trials is below 1%. Trajectory times come from `bench_fermions`' trajectory
  breakdown: same start, same seed, 2 timed trajectories (1 at 16^4 B16) after 1 warm-up, then
  the same again with every part timed. Between runs the same trajectory time repeats to about
  1% (for example 1.195, 1.195, 1.200 and 1.209 s at 8^4 B16).
- **Errors.** Iteration reductions are given as mean ± standard error over the force solves 2-21
  of one trajectory. These solves are correlated, so the error is indicative. dH rms errors are
  rms / √(2N) for N samples.
- **A fixed printing bug.** In the job logs the dH differences near 1e-8 were computed in
  float32 (`torch.tensor(list)`), and the combined section's loops per trajectory were divided
  by 5 instead of 6 trajectories. Both are fixed in the committed script. Every number here was
  recomputed from the raw per-sample values in `results.json`.

## 3. Q1: one solve

### 3.1 Hop and normal operator against volume and batch [measured]

Gaussian links (the cost does not depend on the values). The launch floor is an in-place add on
a one-element tensor: 5.7 µs. Site/s counts the even (output) sites of one hop. GB/s comes from
the byte count of `bench_fermions` (neighbour spinors, links, output). Values above about
2 TB/s mean cache reuse.

| Lattice, B | hop c128 (µs) | normal c128 (µs) | hop c64 (µs) | normal c64 (µs) | hop c128 site/s | c128 GB/s |
|---|---|---|---|---|---|---|
| 4^4, 1 | 24.5 | 102.9 | 24.3 | 102.1 | 5.2e6 | 15 |
| 4^4, 16 | 24.1 | 103.1 | 24.1 | 103.8 | 8.5e7 | 245 |
| 8^4, 1 | 24.2 | 103.8 | 24.8 | 105.2 | 8.5e7 | 244 |
| 8^4, 4 | 25.0 | 107.3 | 24.2 | 104.7 | 3.3e8 | 945 |
| 8^4, 16 | 57.8 | 243.0 | 25.7 | 120.8 | 5.7e8 | 1632 |
| 16^4, 1 | 58.8 | 248.5 | 26.7 | 121.2 | 5.6e8 | 1605 |
| 16^4, 4 | 188.4 | 791.1 | 103.7 | 432.1 | 7.0e8 | 2003 |
| 16^4, 16 | 705.9 | 2985.3 | 363.8 | 1525.7 | 7.4e8 | 2139 |

**Is it launch-dominated? Yes, up to 8^4 B4 in double precision and up to 16^4 B1 in single
precision.**

- In that range the hop costs a flat 24-27 µs, four times the bare launch floor. This is the
  per-call cost of Python, ctypes and the launch, not GPU work.
- In double precision the hop leaves the floor at 8^4 B16 (32 768 output sites). It runs at the
  memory bandwidth from 16^4 B4 on.
- At 16^4 B16 the normal operator does 3.5e8 site updates/s in double and 6.9e8 in single
  precision, as in `doc/fermions.md` §5b.

### 3.2 One CG iteration and one solve [measured]

`φ = D̂†η` from the heat bath. "LA" is the linear algebra of the iteration, i.e. what is left
after the application of M: the fused CG step (3 kernels plus torch reductions).

| | 8^4 B1 | 8^4 B16 | 16^4 B1 | 16^4 B16 |
|---|---|---|---|---|
| hop (ms) | 0.024 | 0.058 | 0.062 | 0.706 |
| D̂ apply (ms) | 0.052 | 0.120 | 0.129 | 1.494 |
| normal M (ms) | 0.105 | 0.249 | 0.261 | 2.996 |
| CG iteration, fused LA (ms) | 0.215 | 0.320 | 0.323 | 3.862 |
| LA share of the iteration | 51% | 22% | 19% | 22% |
| CG iteration, torch LA (ms) | 0.331 | 0.400 | 0.400 | 4.418 |
| force solve from 0 to 1e-10: loops | 150 | 160 | 200 | 230 |
| iterations per configuration, mean (min-max) | 147 | 136.5 (116-152) | 191 | 200.3 (168-223) |
| time (ms) | 32.1 | 51.3 | 64.6 | 888.8 |
| action solve from 0 to 1e-12: loops | 180 | 180 | 240 | 280 |
| time (ms) | 38.2 | 57.7 | 77.4 | 1080.7 |

- The LA is 0.07 ms of the 8^4 B16 iteration and 0.87 ms of the 16^4 B16 iteration. At
  16^4 B16 that is about 2.5× the time of one pass at 2 TB/s that reads x, r, p, Ap and writes
  x, r, p. Folding the reductions into the operator kernel could save up to ~0.5 ms per
  iteration, i.e. ≤ 1.15× [estimate].
- The batch runs to its slowest configuration. At B16, loops exceed the mean iterations by
  15-17%. That work is spent on configurations that have already converged.

## 4. Q2: one trajectory [measured]

Production settings, from the thermalised configuration. "Force loops" gives the first solve
(zero guess) and then the mean of the others (last guess). The shares come from
`bench_fermions`' per-part breakdown.

| | 8^4 B1 | 8^4 B16 | 16^4 B1 | 16^4 B16 |
|---|---|---|---|---|
| seconds per trajectory | 0.706 | 1.195 | 1.429 | 19.54 |
| seconds per configuration-trajectory | 0.706 | 0.075 | 1.429 | 1.22 |
| solves: force + action | 21 + 1 | 21 + 1 | 21 + 1 | 21 + 1 |
| force loops: first / others | 150 / 141.5 | 160 / 150 | 200 / 184.5 | 230 / 220 |
| force iterations per configuration (mean) | 139.2 | 129.1 | 180.7 | 191.9 |
| action loops (guess: last force solution) | 20 | 30 | 50 | 50 |
| loops per trajectory | 3000 | 3190 | 3940 | 4680 |
| share: solves | 0.887 | 0.890 | 0.901 | 0.934 |
| share: fermion force | 0.074 | 0.049 | 0.043 | 0.019 |
| share: gauge force (161 calls) | 0.021 | 0.046 | 0.044 | 0.041 |
| dH rms (N samples) | n/a | 0.123(15) (32) | 0.65(23) (4) | 0.690(86) (32) |

- Every solve is a solve of M x = φ with the same φ and a different U. The force solves are
  h/2 = 0.05 apart in MD time.
- The "last" guess saves only 6% of a force solve: 150 against 160 loops at 8^4 B16.
- The action solve is cheap (9-44 iterations), because the last force solve sits at the same U.
- Batching is already the largest lever at 8^4. B16 costs 1.7× of B1 for 16× the
  configurations, i.e. 9.4× the throughput. At 16^4 the double-precision operator is nearly
  saturated from B1 on (per configuration, the normal operator is only 1.33× cheaper at B16),
  and B16 buys only 1.17× per trajectory.

## 5. Q3: what each speed-up buys

### 5.1 (a) Mixed precision [measured]

`mixed_precision_cg`: defect correction with a complex64 inner CG and complex128 residuals. It
converges to the same double tolerance. Inner tolerance 1e-6 takes 2 outer steps for the force
solve and 3 for the action solve; 1e-4 is no better.

| | 8^4 B1 | 8^4 B16 | 16^4 B1 | 16^4 B16 |
|---|---|---|---|---|
| force solve, double → mixed (ms) | 32.0 → 40.2 | 51.3 → 41.2 | 64.7 → 46.8 | 219.8 → 139.7 * |
| loops: double / complex64 | 150 / 170 | 160 / 170 | 200 / 200 | |
| action solve, double → mixed (ms) | 38.4 → 50.3 | 57.5 → 51.0 | 77.3 → 61.8 | |
| trajectory, double → mixed (s) | 0.706 → 0.894 | 1.195 → 1.052 | 1.428 → 1.179 | 19.53 → 11.95 ** |
| trajectory speed-up | **0.79×** | **1.14×** | **1.21×** | **1.63×** ** |
| max \|dH(mixed) − dH(double)\| | 3.1e-8 | 1.2e-7 | 2.1e-7 | 4.8e-7 ** |

\* `doc/fermions.md` §5b (27/11 benchmark, Gaussian links, 16^4 B16), not this job.
\*\* From the `combo` section (§5.4), same comparison.

- A complex64 loop costs 0.24 ms at both 8^4 B1 and 8^4 B16. In double precision it costs
  0.21 ms at 8^4 B1 and 0.32 ms at 8^4 B16. Mixed precision helps only where the operator is
  bandwidth-bound.
- In a trajectory the gain is smaller than per solve, for two reasons. Each force solve restarts
  the inner CG from the last solution in complex64, which costs a few extra loops (3273 against
  3063 iterations per trajectory at 8^4 B16). And the 10% outside the solves does not change.
- Exactness is the same as production: the residual is computed in double and the tolerance is
  unchanged.

### 5.2 (b) Chronological initial guess [measured]

During one production trajectory, every force solve is preceded by probe solves of the same
system from other guesses:
- `zero`;
- `last` (production);
- `polyK`: polynomial extrapolation through the last K solutions, which are equally spaced in MD
  time;
- `mreK`: minimal-residual extrapolation over the last K solutions (Brower et al.,
  hep-lat/9509012). It costs K applications of M per solve.

The table gives force iterations per configuration from zero, then the reduction against zero
for solves 2-21. "Net" counts the K extra applications of M.

| guess | 8^4 B16 | 8^4 B1 | 16^4 B1 |
|---|---|---|---|
| zero (iterations) | 136.6 | 147.4 | 188.4 |
| last (production) | 1.061(1) | 1.062 | 1.046 |
| poly2 | 1.106(3) | 1.100(4) | 1.081(4) |
| poly3 | 1.130(4) | 1.125(5) | 1.098(4) |
| mre2, net | 1.089(3) | 1.085(3) | 1.070(4) |
| mre3, net | **1.124(6)** | **1.120(7)** | **1.100(6)** |
| mre4, net | 1.111(5) | 1.106(6) | 1.093(5) |
| mre6, net | 1.107(6) | 1.101(6) | 1.085(5) |

- The best guess (mre3, net) beats the production "last" guess by 6% (8^4) and 5% (16^4).
- The gain is small because CG converges geometrically. A guess with relative error ε saves
  only a fraction log ε / log(tol) of the iterations. MRE4 saves 18 of 137 iterations, i.e.
  ε ≈ 0.05, which is a small share at tolerance 1e-10.
- The probes of the action solve agree: from the last force solution it takes 9.25 / 18 / 44
  iterations (8^4 B16 / 8^4 B1 / 16^4 B1), against 162 / 171 / 227 from zero. MRE does not
  improve on "last" there.
- At looser tolerance a guess saves a larger fraction. At force tolerance 1e-6 (8^4 B16, §5.3),
  per trajectory: zero 1910 loops, last 1760, mre4 1530 + 74 applications = 1604, i.e. 1.19×
  over zero.
- **Reversibility.** Any guess that depends on earlier solutions makes the force depend on the
  path. The MD is then reversible only to the tolerance level (§5.3), and that excess grows as
  the tolerance is loosened. A chronological guess and a loose tolerance do not combine
  exactly.

### 5.3 (c) Looser force tolerance, reversibility and dH [measured]

Forward MD over τ = 1 from (U0, P0), then backward from (U1, −P1) with the same φ. Only the
force tolerance changes; the action tolerance stays at 1e-12. The columns are:
- force loops in the forward trajectory (21 solves);
- dH;
- |dH − dH_ref|, against zero guess at tolerance 1e-12 (maximum over the batch);
- max |U2 − U0|;
- max |H(U2, P2) − H(U0, P0)|.

**8^4 B16** (dH rms 0.151 over the 16 configurations):

| guess, tol | loops | it/solve | \|dH − dH_ref\| | max\|U2 − U0\| | \|dH_rev\| |
|---|---|---|---|---|---|
| zero 1e-12 | 3800 | 162.0 | ref | 1.4e-14 | 4.5e-10 |
| zero 1e-10 | 3250 | 135.5 | 3.0e-8 | 1.3e-14 | 4.5e-10 |
| zero 1e-8 | 2640 | 106.9 | 6.6e-6 | 1.3e-14 | 4.5e-10 |
| zero 1e-6 | 1910 | 76.1 | 6.2e-4 | 1.5e-14 | 4.5e-10 |
| zero 1e-4 | 1130 | 43.6 | 5.1e-2 | 1.4e-14 | 4.5e-10 |
| last 1e-10 (production) | 3110 | 128.1 | 1.8e-8 | 2.2e-10 | 1.6e-8 |
| last 1e-8 | 2480 | 99.2 | 1.5e-6 | 2.5e-8 | 1.8e-6 |
| last 1e-6 | 1760 | 68.5 | 3.1e-4 | 5.0e-6 | 2.2e-4 |
| last 1e-4 | 1010 | 35.7 | 7.7e-2 | 3.8e-4 | 1.0e-1 |
| mre4 1e-10 | 2940 + 74 | 118.8 | 3.5e-8 | 9.6e-11 | 6.4e-8 |
| mre4 1e-6 | 1530 + 74 | 58.7 | 3.9e-4 | 1.4e-6 | 5.0e-4 |

**16^4 B1** (one configuration, dH_ref = 0.374):

| guess, tol | loops | \|dH − dH_ref\| | max\|U2 − U0\| | \|dH_rev\| |
|---|---|---|---|---|
| zero 1e-10 | 4080 | 1.0e-8 | 1.5e-14 | 7.1e-9 |
| zero 1e-8 | 3150 | 7.6e-6 | 1.6e-14 | 7.1e-9 |
| zero 1e-6 | 2110 | 3.0e-3 | 1.4e-14 | 7.1e-9 |
| zero 1e-4 | 1210 | 0.26 | 1.4e-14 | 7.1e-9 |
| last 1e-10 (production) | 3970 | 1.9e-7 | 4.2e-10 | 3.8e-8 |
| last 1e-6 | 1920 | 8.5e-4 | 8.4e-6 | 3.5e-3 |
| mre4 1e-10 | 3650 + 74 | 2.3e-7 | 3.4e-10 | 5.9e-7 |
| mre4 1e-6 | 1720 + 74 | 2.4e-3 | 2.6e-6 | 3.1e-3 |

8^4 B1 follows the same pattern: zero 3170 / 2520 / 1890 loops at 1e-10 / 1e-8 / 1e-6, with
|dH − dH_ref| = 3.7e-8 / 7.3e-6 / 6.0e-4.

- **With a zero guess the MD map is reversible to round-off at every tolerance, down to 1e-4**
  (|U2 − U0| ≈ 1e-14). The CG result is then a fixed function of U, so the momentum kicks are
  shears and the link updates are exact. The map is therefore reversible and
  volume-preserving, and HMC stays exact. A loose tolerance changes only the energy violation
  dH, and Metropolis accounts for that. |dH_rev| (4.5e-10 at 8^4, 7e-9 at 16^4) is the round-off
  of H itself, the same at every tolerance.
- The dH shift is 6e-4 to 3e-3 at 1e-6, and 7e-6 at 1e-8. Both are small against dH rms 0.15
  (8^4) and 0.4-0.65 (16^4), so the acceptance does not change. At 1e-4 the shift is a visible
  part of dH (dH 0.37 → 0.11 at 16^4).
- With "last" or MRE guesses the map is reversible only to the tolerance level: |U2 − U0| =
  2e-10 in production, 5e-6 at 1e-6. The production setting is therefore fine in practice, but
  not exact by construction.
- **Batch caveat.** `lean_cg` has no per-sample masking. Its docstring says a converged
  configuration keeps iterating until the slowest one in the batch converges. One replica's
  force therefore depends on the other replicas, at the level of its tolerance. The batch as a
  whole is still reversible (the table above is batched). But a per-replica accept/reject on a
  proposal that depends on the other replicas is not an exact Metropolis step for each replica.
  **Fix: freeze a configuration at the first check where it has converged** (zero its step
  sizes from then on). Each replica's force is then a function of its own U. This is small: a
  mask in `lean_cg` / `FusedCGStep`, which already receive `converged`. The restart rule should
  likewise restart only the offending samples. It saves no time (the slowest configuration
  still sets the loops), but it makes the loose-tolerance gain exact per replica. It matters
  more at 1e-6 than at 1e-10.

### 5.4 Combined: zero guess, loose tolerance, mixed precision [measured]

`combo` section: `bench_fermions`' trajectory breakdown (same start and seed) for the
production solver and for the variants. The action solve keeps the "last" guess and tolerance
1e-12 in every variant. Columns: loops per trajectory (force + action, corrected
normalisation), speed-up against production, and max |dH − dH(production)| on the same
trajectory.

| variant | 8^4 B16: s/traj, × | loops | \|ΔdH\| | 16^4 B1: s/traj, × | loops | \|ΔdH\| | 16^4 B16: s/traj, × | loops | \|ΔdH\| |
|---|---|---|---|---|---|---|---|---|---|
| production (last, 1e-10, double) | 1.209, 1.00 | 3137 + 37 | 0 | 1.435, 1.00 | 3840 + 47 | 0 | 19.53, 1.00 | 4630 + 60 | 0 |
| zero, 1e-8, double | 1.056, 1.15 | 2623 + 67 | 1.1e-6 | 1.230, 1.17 | 3120 + 93 | 3.0e-5 | 16.25, 1.20 | 3710 + 110 | 2.4e-5 |
| zero, 1e-7, double | 0.945, 1.28 | 2273 + 93 | 3.8e-5 | 1.051, 1.37 | 2573 + 117 | 7.2e-5 | 14.06, 1.39 | 3145 + 145 | 2.7e-4 |
| zero, 1e-6, double | 0.833, **1.45** | 1903 + 107 | 1.3e-3 | 0.920, **1.56** | 2107 + 140 | 8.2e-4 | 11.75, **1.66** | 2520 + 165 | 6.4e-3 |
| last, 1e-10, mixed | 1.053, 1.15 | 3407 + 43 | 1.2e-7 | 1.187, 1.21 | 4070 + 47 | 2.1e-7 | 11.95, **1.63** | 4970 + 60 | 4.8e-7 |
| zero, 1e-7, mixed | 0.849, **1.42** | 2410 + 93 | 1.6e-5 | 0.928, **1.55** | 2807 + 113 | 8.6e-5 | 8.73, **2.24** | 3360 + 135 | 3.2e-4 |

- The gain is smaller than the loop counts alone suggest, for two reasons. The action solve
  now starts from a solution good to only 1e-6 and needs ~100-165 loops instead of ~35-60. And
  the 7-11% of the trajectory outside the solves stays.
- The dH shift grows with the volume: at 1e-6 it is 1.3e-3 at 8^4 B16 and 6.4e-3 at 16^4 B16;
  at 1e-7 it is 3.8e-5 and 2.7e-4. dH rms is 0.12 and 0.53-0.69 there. So 1e-7 is the safe
  default for larger lattices, and 1e-6 is fine up to 16^4.
- Mixed precision adds 1.11× (8^4 B16), 1.13× (16^4 B1) and 1.61× (16^4 B16) on top of a zero
  guess at 1e-7. Zero guess at 1e-6 with mixed precision was not measured. It should give about
  1.6×, 1.75× and 2.7× respectively [estimate].

### 5.5 (d) Hasenbusch mass preconditioning [measured]

`FastHasenbuschHamiltonian` with fused operators and a fused gauge force, in nested levels
(ratio outside, heavy term inside, gauge innermost). Shown below:
- force norms (rms over links of √tr F², and the batch mean of the maximum over links);
- zero-guess iterations of the heavy term.

The single-term force (κ = 0.153) has rms 1.71 and max 4.51, with 137 iterations. The gauge
force has rms 7.05 and max 12.5 (8^4 B16).

| κ' | F_ratio rms / max | F_heavy rms / max | heavy iterations (8^4 B16 / 16^4 B1 / 16^4 B16) | heavy refresh iterations (8^4 B16) |
|---|---|---|---|---|
| 0.13 | 0.51 / 1.38 | 1.16 / 3.07 | 46 / 48 / 48 | 55 |
| 0.14 | 0.31 / 0.83 | 1.38 / 3.68 | 68 / 73 / 74 | 81 |
| 0.145 | 0.20 / 0.53 | 1.50 / 4.03 | 86 / 97 / n/a | 104 |

The heavy force is 68-88% of the single-term force (rms). At this quark mass most of the fermion
force is ultraviolet, and the ratio term removes only the small infrared part. The rms norms at
8^4 B1, 16^4 B1 and 16^4 B16 agree with these within 2%. The maxima grow with the volume
(single term 4.51 at 8^4 B16, 5.29 at 16^4 B16).

HMC trajectories, with step counts written as ratio × heavy substeps × gauge substeps (the
production is 10 × 4). The setting is chosen by the rule h_i |F_i| = h_0 |F_0|, times 1 or 2
on the ratio steps. "Equal-dH cost" rescales the loops to the production dH rms, assuming
dH rms ∝ h² [estimate built on measured numbers].

**8^4 B16** (2 trajectories × 16 = 32 dH samples; production 3195 loops, dH rms 0.123(15)):

| κ', steps | loops/traj | dH rms | equal-dH cost | gain |
|---|---|---|---|---|
| 0.13, 3 × 3 × 5 | 2695 | 0.353(44) | 4560 | 0.70 |
| 0.13, 6 × 2 × 4 | 3920 | 0.076(10) | 3080 | **1.04(9)** |
| 0.14, 2 × 5 × 4 | 3740 | 1.25(16) | n/a (outside the h² regime) | < 0.3 |
| 0.14, 4 × 3 × 4 | 4705 | 0.088(11) | 3970 | 0.80(7) |
| 0.145, 2 × 5 × 4 | 4245 | 0.70(9) | n/a | < 0.4 |
| 0.145, 3 × 3 × 5 | 4265 | 0.112(14) | 4075 | 0.78(7) |

**16^4 B1** (4 trajectories; production 4030 loops, dH rms 0.65(23)): κ' = 0.13, 6 × 2 × 4: 4572
loops, dH 0.45(16), gain 1.07(25). κ' = 0.14, 4 × 2 × 5: 4122 loops, dH 0.57(20), gain 1.05(25).
κ' = 0.145, 3 × 3 × 5: 4822 loops, dH 0.44(15), gain 1.02(25).

**16^4 B16** (2 trajectories × 16 = 32 dH samples; production 4700 loops, dH rms 0.690(86),
19.58 s/traj):

| κ', steps | loops/traj | dH rms | equal-dH cost | gain in loops | s/traj | gain in time (equal dH) |
|---|---|---|---|---|---|---|
| 0.13, 6 × 2 × 4 | 5335 | 0.359(45) | 3850 | **1.22(11)** | 30.33 | 0.90 |
| 0.14, 4 × 2 × 5 | 4410 | 0.460(58) | 3600 | **1.31(12)** | 24.38 | 0.98 |

- **No gain at 8^4** (at best 1.04(9)×). The 16^4 B1 run (N = 4) has errors that are too large
  to tell (1.02-1.07(25)×).
- **At 16^4 B16 Hasenbusch saves 1.22(11)-1.31(12)× of the CG loops at equal dH**, a 2-3σ
  effect. That it appears at the larger volume fits the larger force maxima and the lower
  λ_min there.
- It does not show in the wall time yet. The script's Hasenbusch path (`fast_terms`) uses
  `lean_cg` without the fused CG step and computes the ratio and heavy forces in torch. It also
  does 45-65 solves per trajectory, against 22. It costs 5.5-5.7 ms per loop, against 4.17 ms in
  production. The Hasenbusch terms need the fused CG step and fused forces before the loop
  gain becomes time.
- **With the fused terms** (`fused_hasenbusch`, jobs 66243708 and 66246695, doc/fermions.md
  "Fused Hasenbusch") a loop costs 4.48 ms. At 16^4 B16, κ' = 0.14, 4 × 2 × 5 takes 19.83 s per
  trajectory against 19.37 s, with dH rms 0.455(17) against 0.588(22). That is 1.11(3)× in time
  at equal dH under dH ∝ h², and 1.02(2)× in time per accepted trajectory. A coarser step (3 × 2 × 6)
  grows dH faster than h², so the gain reachable with integer steps is about 1.02-1.05×. At 8^4
  B16 the fused path still loses (0.89-0.92×).
- The rule h_i |F_i| = const underestimates the ratio steps needed by about 2×.
- Mass preconditioning is known to pay at light quarks, where the infrared part of the force
  dominates (Hasenbusch hep-lat/0107019; Urbach et al. hep-lat/0506011). Here the condition
  number of M is only 225-410, so a modest gain that grows with the volume is what to expect.

### 5.6 (e) Low-mode deflation [measured: spectrum and iterations; estimate: in HMC]

Lanczos on M with full reorthogonalisation (800 steps), from the same configurations. Then CG
from zero with the k lowest Ritz vectors deflated, both as a Galerkin initial guess and as a
projected right-hand side; the two give the same counts. "Predicted" scales the zero-guess
count by √(λ_1 / λ_{k+1}), the CG bound ratio.

**8^4 B16** (Lanczos 7.5 s; λ_min = 9.73e-3, λ_max = 2.088, condition 225; 48 of 65 Ritz pairs
converged to rel. residual < 1e-4, true residuals of the lowest 8 about 2e-13):

| k | λ_{k+1} | condition | measured iterations (min-max) | predicted | reduction |
|---|---|---|---|---|---|
| 0 | 9.73e-3 | 225 | 136.5 (116-152) | | 1 |
| 4 | 1.63e-2 | 129 | 110.9 (101-119) | 105 | 1.23 |
| 8 | 2.22e-2 | 95 | 97.2 (91-103) | 90 | 1.40 |
| 16 | 3.26e-2 | 64 | 82.7 (79-86) | 75 | 1.65 |
| 32 | 4.80e-2 | 44 | 69.2 (68-71) | 61 | 1.97 |
| 64 | 7.42e-2 | 28 | 58.1 (57-59) | 49 | 2.35 |

**8^4 B1** (λ_min = 7.66e-3, condition 273): 147 → 115 / 97 / 81 / 68 / 59 iterations for
k = 4 / 8 / 16 / 32 / 64.

**16^4 B1, tiled** (Lanczos 25.5 s; λ_min = 5.06e-3, condition 413): only 5 Ritz pairs
converged. The lowest 20 eigenvalues lie in [5.1e-3, 9.1e-3], against [7.7e-3, 3.9e-2] at 8^4.
Measured: 191 → 176 / 170 / 166 / 166 / 166 for k = 4 / 8 / 16 / 32 / 64. With exact vectors
the bound would predict 150 / 112 / 68 at k = 16 / 32 / 64.

- With exact low modes at fixed U, deflation cuts iterations by up to 2.35×.
- **In HMC the modes change at every force evaluation.** One Lanczos at 8^4 B16 costs as much
  as 6 trajectories. Modes computed at U(0) and reused through the trajectory make the guess
  depend on the path (§5.3). The low-mode density grows with the volume, so k must grow ∝ V
  for the same gain. That is visible here at 16^4, and it holds for a genuine 16^4 lattice
  too, not only for the tiled one.
- A working version needs a deflation subspace that is cheap to update along the MD:
  - inexact deflation with local coherence (Lüscher, arXiv:0706.2298, as in openQCD);
  - eigCG (Stathopoulos and Orginos, arXiv:0707.0131), which helps only for many right-hand
    sides at fixed U;
  - multigrid (Babich et al., arXiv:1005.3043; DD-αAMG, arXiv:1303.1377).

  Each is a large effort. At condition numbers of a few hundred they gain ≲ 2× [estimate].

### 5.7 (f) Schwarz alternating procedure, 4^4 Dirichlet blocks [measured]

The setup:
- the Dirichlet blocks are made by setting to zero the links that leave a block;
- multiplicative SAP over the two block colours, with 4 minimal-residual steps per block;
- flexible GCR as the outer solver (16 directions, then restart);
- M x = φ is solved as D̂† y = φ, then D̂ x = y, each to 1e-11;
- the cost is counted in applications of D̂.

A block application here is a full-lattice D̂ with the inactive colour masked. An optimised one
would touch only half the lattice, so it counts as ½ in the "equivalent" column.

| | CG (D̂ applications) | SAP cycles | FGCR outer (D̂† + D̂) | full + block applications | equivalent | / CG |
|---|---|---|---|---|---|---|
| 8^4 B16 | 320 | 1 | 77 + 82 | 327 + 1272 | 963 | 3.0 |
| 8^4 B16 | 320 | 2 | 43 + 46 | 360 + 1424 | 1072 | 3.4 |
| 8^4 B1 | 300 | 1 | 67 + 72 | 286 + 1112 | 842 | 2.8 |
| 8^4 B1 | 300 | 2 | 38 + 41 | 320 + 1264 | 952 | 3.2 |
| 16^4 B1 | 400 | 1 | 78 + 84 | 333 + 1296 | 981 | 2.5 |
| 16^4 B1 | 400 | 2 | 45 + 48 | 376 + 1488 | 1120 | 2.8 |

- A second SAP cycle halves the outer count. From 8^4 to the tiled 16^4 (same replica 0) the
  outer count grows 1.17× (139 → 162), whereas CG grows 1.30× (147 → 191 iterations). But the
  work is 2.5-3.4× that of CG.
  Even if block solves ran 4× faster than full applications (on-chip, single precision), SAP
  would still cost about 1.5× CG [estimate].
- The wall time of this unoptimised torch version (0.6 s per solve) means nothing.
- SAP pays where block solves avoid communication: on clusters (Lüscher, hep-lat/0310048) and
  in multi-GPU strong scaling (Babich et al., arXiv:1109.2935). Neither applies to a whole
  lattice on one GPU at this quark mass.

## 6. Q4: ranked recommendation

Gains are against the production trajectory; the effort is for the O-REX / NEO-REX fermion
driver.

| # | change | 8^4 B16 | 16^4 B1 | 16^4 B16 | effort | exactness |
|---|---|---|---|---|---|---|
| 1 | force solves from zero at tolerance 1e-7 (1e-6), action solve unchanged; freeze converged samples in `lean_cg` | 1.28× (1.45×) [m] | 1.37× (1.56×) [m] | 1.39× (1.66×) [m] | small: a guess flag, a tolerance, a per-sample mask | exact per replica once samples are frozen; reversible to 1e-14 [m]; dH shift ≤ 3e-4 at 1e-7 (6e-3 at 1e-6, 16^4 B16) |
| 2 | mixed precision on top of 1 (`--precision mixed`) | 1.42× at 1e-7 [m], ~1.6× at 1e-6 [e] | 1.55× [m], ~1.75× [e] | **2.24×** [m], ~2.7× [e] | none (exists) | as 1 |
| 3 | mixed precision alone | 1.14× [m] | 1.21× [m] | 1.63× [m] | none | as production |
| 4 | CUDA graphs over 10-iteration CG blocks (fewer launches) | ≤ 1.3× [e] | ≤ 1.3× [e] | ~1.0× [e] | medium (ctypes kernels on the capture stream) | exact (same arithmetic) |
| 5 | fold CG reductions into the operator kernel | ≤ 1.1× [e] | ≤ 1.1× [e] | ≤ 1.15× [e] | medium | exact |
| 6 | MRE chronological guess (mre3) | 1.06× over production at 1e-10 [m] | 1.05× [m] | n/a | small | reversible only to the tolerance; does not combine with 1 |
| 7 | Hasenbusch, one κ' (0.13-0.14), ratio steps twice the force rule | 1.04(9)× in loops at equal dH [m, rescaled] | 1.07(25)× [m, rescaled] | 1.22(11)-1.31(12)× in loops [m, rescaled]; 0.9-1.0× in time with the unfused path; 1.11(3)× in time with the fused path (`fused_hasenbusch`) [m, rescaled], 1.02(2)× per accepted trajectory [m] | medium: the terms are fused (`fused_hasenbusch`, main_hmc only); the REX drivers do not take Hasenbusch yet | exact |
| 8 | low-mode deflation | ≤ 2.35× in iterations with exact modes [m]; < 1 with Lanczos per step [e] | ~1.1× [m] | n/a | large (inexact deflation or multigrid) | exact only if the subspace depends on U alone |
| 9 | Schwarz (SAP + FGCR, 4^4 blocks) | ~0.33× in operator work [m] | ~0.4× [m] | n/a | large | exact (preconditioner) |

[m] measured, [e] estimate; "rescaled": measured loops brought to equal dH with dH rms ∝ h² (§5.5).

- **At 8^4 B1** (single-configuration tests) the order changes. Mixed precision loses (0.79×).
  Item 1 still gains. CUDA graphs could gain 3-6× per CG iteration [estimate]: about 93% of the
  0.215 ms iteration is overhead, and the GPU work, scaled from 16^4 B16, is about 15 µs.
- **Batching** is the biggest lever at small volume: 9.4× throughput at 8^4 from B1 to B16
  [measured]. A REX run whose replicas form the batch gets it for free. It also inherits the
  batch caveat of §5.3 (fix 1).
- **What to do first:** items 1 and 2 together [measured], with a few lines of change plus the
  per-sample freeze. At 1e-7 they give 1.42× at 8^4 B16, 1.55× at 16^4 B1 and 2.24× at
  16^4 B16.
- **Done (5 December):** items 1 and 2 are implemented (`--force-guess zero --force-tol 1e-7
  [--precision mixed]`, freeze included; `doc/fermions.md` §5b, "Force solves"); with the freeze
  they measure 1.26× / 1.35× at 8^4 B16 and 1.39× / 2.18× at 16^4 B16.
- **Next, at ≥ 16^4:** item 7, once its terms are fused. Its loop gain should roughly multiply
  with items 1-2, but that was not measured.
- Items 6, 8 and 9 should wait for lighter quarks (κ closer to κ_c, much larger condition
  numbers). There deflation / multigrid become the main lever, and this profile should be
  repeated.

## 7. Reproduce

On Leonardo, from a worktree, with `reports/` present:

```
RUNS="b16 t16 b1" sbatch --chdir=$PWD -J ferm-prof-main job/debug_profile_solver_fermions.sh
RUNS="b16c t16c t16b16" sbatch --chdir=$PWD -J ferm-prof-combo job/debug_profile_solver_fermions.sh
```

Each run writes `output/profile_solver_fermions/<job>/<run>/results.json`, plus
`trajectory_*.csv` from the `bench_fermions` breakdown. Single sections:
`python main/profile_solver_fermions.py --config CKPT --batch 16 --sections tol combo --out DIR`.
The script's docstring describes every section and option. `UNIT=0` skips the helper tests in
the job.

## 8. Cost of one CG iteration (6 December)

This section measures one CG iteration of the production solves (hop kernel plus linear algebra)
against the A100's measured bandwidth, and the kernels that make it cheaper. Script
`main/bench_cg_kernels_fermions.py`, job `job/debug_cg_kernels_fermions.sh`, kernels
`src/neoqcd/fermions/fused_cg.py`, tests `test/test_fermions_fused_cg.py`.

### 8.1 Method

- **Configurations.** 8^4: the thermalised w8f ensemble (16 replicas, trajectory 500, §2). 16^4:
  a real 16^4 ensemble of the same point (β = 5.6, κ = 0.153, 16 chains, trajectory 301 of
  `ferm_runs/orex16_e/output/thermalise16/66380032`), not the tiled one of §2. Batches other than
  16 repeat or cut the replicas.
- **Bandwidth.** torch copy, axpy, sum and in-place scale on 1 GiB fields; bytes moved / time.
- **Times.** "Wall": synchronised trials (median), what the host loop sees. "GPU": the same calls
  enqueued behind a `torch.cuda._sleep` long enough to cover the host enqueue, timed with CUDA
  events: the device time alone. Wall > GPU means the iteration is bound by host work (launches,
  Python), not by the device.
- **Minimal traffic of a hop.** Per output site: 2D link matrices, one input spinor (each read once
  if the neighbours hit in cache), the output (and the axpy input). "Fraction" = that traffic /
  GPU time / best measured copy-axpy bandwidth.
- **Iteration.** `lean_cg` with tolerance 0 for a fixed 100 iterations (convergence check every
  10, the production setting), minus one application of M (the true residual at exit); and the
  step alone (`step(...)` called repeatedly on a real CG state). Launches per iteration from the
  torch profiler; host syncs from `torch.cuda.set_sync_debug_mode`.

### 8.2 Where the time of one iteration goes [measured]

Job 66388409 (commit 268c94b, node lrdn2611, A100-SXM-64GB, 124 SMs). Measured bandwidth: copy
1.35 / 1.33 TB/s, axpy 1.39 / 1.42 TB/s, sum 1.46 / 1.44 TB/s (complex128 / complex64). The
bandwidth reference below is the best copy-axpy figure, 1.42 TB/s.

One hop (H_oe), fused kernel, `soa` links:

| lattice, batch | dtype | hop GPU | M = 4 hops GPU | minimal traffic | fraction of 1.42 TB/s |
|---|---|---|---|---|---|
| 8^4 B1 | c128 / c64 | 10.7 / 8.9 µs | 44.6 µs (c128) | - | latency bound |
| 8^4 B16 | c128 | 57.5 µs | 242 µs | 875 GB/s | 0.62 |
| 8^4 B16 | c64 | 25.9 µs | 122 µs | 971 GB/s | 0.68 |
| 16^4 B1 | c128 / c64 | 58.9 / 26.8 µs | | | 0.60 / 0.66 |
| 16^4 B16 | c128 | 700 µs | 2975 µs | 1150 GB/s | 0.81 |
| 16^4 B16 | c64 | 373 µs | 1521 µs | 1079 GB/s | 0.76 |
| 16^4 B64 | c128 / c64 | 2788 / 1452 µs | | | 0.81 / 0.78 |

One CG iteration with the production step (`FusedCGStep`: four hops, three linear-algebra kernels,
two torch sums), per iteration:

| lattice, batch | dtype | torch body, wall | step: wall in the loop | step alone: wall / GPU | of which M (GPU) | linear algebra (GPU) | launches | host syncs |
|---|---|---|---|---|---|---|---|---|
| 8^4 B1 | c128 | 342 µs | 223 µs | 207 / 71 µs | 45 µs | 26 µs | 9 | 0.11 |
| 8^4 B16 | c128 | 452 µs | 324 µs | 310 / 307 µs | 242 µs | 65 µs | 9 | 0.11 |
| 8^4 B16 | c64 | 449 µs | 286 µs | 266 / 177 µs | 122 µs | 56 µs | 10 | 0.11 |
| 16^4 B16 | c128 | 4424 µs | 3867 µs | 3835 / 3831 µs | 2975 µs | 856 µs | 9 | 0.11 |
| 16^4 B16 | c64 | 2281 µs | 2008 µs | 1992 / 1984 µs | 1521 µs | 464 µs | 10 | 0.11 |

(c64 has one more launch: the cast of |r|^2.) What this says:

- **The hop is near the bandwidth bound at 16^4 B16** (0.76-0.81 of copy bandwidth for the
  minimal traffic) **but not at 8^4 B16** (0.62-0.68: too few threads per SM to hide latency).
  The link matrices are 3/4 of the minimal traffic (8 × 18 reals per site against 2 × 24 for the
  input and output spinors).
- **The linear algebra is 22-23% of the iteration at 16^4 B16** (464 µs of 1984 in c64). It is
  11 passes over a field (p·Ap: 2 reads; x, r update: 4 reads, 2 writes, ...) at ~1.2 TB/s: it
  is at bandwidth already, so only fewer passes can help.
- **At 8^4 B16 in complex64 the iteration is bound by the host**: 266 µs of wall per step
  against 177 µs of GPU work (10 launches through Python wrappers). At 8^4 B1 the GPU work is a
  third of the wall time.
- One host sync per 10 iterations (the convergence check) is negligible.
- Production trajectory, same job (mixed precision, zero guess, force tolerance 1e-7,
  `--md-kernels all`, B16, 6 trajectories): **8^4 1.099 ± 0.010 s, 16^4 8.13 ± 0.07 s**.

Room, then: fewer bytes per hop (12-real links: −1/3 of the link traffic, ~−23% of a hop at
16^4), fewer linear-algebra passes (11 → 6 by folding the reductions and the r update into the
hops), and one launch per iteration instead of 10 at small volume. Together at most ~1.4× per
iteration at 16^4 B16 [estimate], more at 8^4 where the host bound goes.

### 8.3 The candidates (`neoqcd.fermions.fused_cg`, opt-in)

`FusedCGIteration` is a `lean_cg` step, like `FusedCGStep`, that runs a whole CG iteration in
**one library call** (C launches the four hops and the linear algebra; per-sample sums are
reduced on the device in a fixed order). It combines three independent choices:

- **linear algebra** `iter` (split): the arithmetic of `FusedCGStep`, 11 field passes;
  `fused`: p†Ap = |D̂p|² from the second hop, r −= αAp and |r|² in the epilogue of the fourth
  hop (Ap never stored), then x and p in one pass: 6 field passes, 7 launches.
- **links** full (`soa`, 18 reals) or `12`: rows 0 and 1 of each link matrix (12 reals, site
  fastest); row 2 = det(M) · conj(row 0 × row 1) rebuilt in the kernel, det(M) = ±1 (the
  antiperiodic time phase) stored as one int8 per site for the two time terms. The copy is
  built per operator after a check in torch (rebuilt row within 1e-9 in complex128, 2e-5 in
  complex64; otherwise full links with one RuntimeWarning).
- **threads**: one per (site, colour) as in `fused.py`, or one per site (`_c3`).

Selected by `FusedMDHamiltonian(..., cg_kernel=...)` / `main_hmc.py --cg-kernel` (needs
`--md-kernels` with `cg`); `FusedCGStep` stays the fallback for any operator the step does not
handle. The true residual, restarts and mixed-precision outer residuals still use the operator
itself (full links), so every solve ends at the same true residual.

Wall time per CG iteration in the loop (µs; B16; job 66391352, node lrdn1209; job 66390317 on
lrdn2611 agrees within 2.5%, except the host-bound default step at 8^4 complex64, 277 µs there):

| variant | linear algebra | links | threads | 8^4 c128 | 8^4 c64 | 16^4 c128 | 16^4 c64 |
|---|---|---|---|---|---|---|---|
| `step` (default) | FusedCGStep | full | colour | 322 | 291 | 3870 | 2013 |
| `iter` | split | full | colour | 269 | 184 | 3903 | 2032 |
| `fused` | fused | full | colour | 306 | 189 | 4485 | 2203 |
| `iter12` | split | 12 | colour | 376 | 161 | 4656 | 1867 |
| `fused12` | fused | 12 | colour | 370 | **156** | 4371 | 1749 |
| `fused_c3` | fused | full | site | 271 | 227 | 3651 | 2043 |
| `fused12_c3` | fused | 12 | site | **250** | 167 | **2896** | 1709 |
| `iter12_c3` | split | 12 | site | 270 | 165 | 3094 | **1659** |
| best speed-up | | | | 1.29× | 1.86× | 1.34× | 1.21× |

At B1 (job 66390317) the gain is larger: 8^4 complex128 220 → 81 µs (`fused`, 2.7×),
complex64 277 → 81 µs (`fused12_c3`, 3.4×).

One hop alone (GPU, 16^4 B16, complex128 / complex64): full links 700 / 373 µs; 12-real, one
thread per colour 920 / 340 µs; 12-real, one thread per site **516 / 277 µs** (0.82 / 0.77 of
the copy bandwidth for the 12-real minimal traffic). With one thread per colour each thread
must load both stored rows to rebuild its column of row 2, which doubles the cached link loads;
one thread per site loads them once.

What the measurements say:

- **One call per iteration** removes the host bound: at 8^4 B16 complex64 the wall time per
  iteration falls from 291 to 156-184 µs; the step's own wall time is within 4 µs of its GPU
  time (`fused12`: 141 against 137 µs, against 269 / 178 µs for `FusedCGStep`).
- **12-real links with one thread per site** are the main device-side gain: −26% (complex64)
  and −26% (complex128) per hop at 16^4.
- **The fused linear algebra does not pay** as built: its hop epilogues cost about as much as
  the 5 passes it saves (16^4 complex64: `fused` 2203 against `iter` 2032 µs; with 12-real
  site threads `iter12_c3` 1659 against `fused12_c3` 1709 µs). Replacing the shared-memory
  block sum in those hops by per-warp partial sums (job 66391352) changed nothing (2203 against
  2197 µs), so the shared memory is not the cause; this was reverted. In complex128 with
  12-real site threads it does pay (2896 against 3094 µs).
- Exactness: every variant is **rounding-class** against `FusedCGStep` (sums in another fixed
  order; p†Ap computed as |D̂p|²; row 2 rebuilt to ~1 ulp). No precision is lowered.

### 8.4 Trajectory [measured]

The production path of §6 item 2 (`FusedMDHamiltonian`, `--md-kernels all`, mixed precision,
zero guess, force tolerance 1e-7, τ = 1, 10 × 4 Omelyan), B16, the same start and seed for every
variant; 2 rounds × (1 warm-up + 3 timed trajectories), interleaved; mean ± standard deviation
of the 6 timed trajectories.

| lattice | job | `step` (default) | `fused` | `fused12` | `fused12_c3` | `iter12_c3` |
|---|---|---|---|---|---|---|
| 8^4 | 66390317 | 1.067 ± 0.010 s | 0.856 ± 0.008 s | **0.819 ± 0.006 s** (1.30×) | 0.829 ± 0.006 s | |
| 8^4 | 66391352 | 1.095 ± 0.006 s | | | 0.845 ± 0.006 s (1.30×) | 0.845 ± 0.004 s (1.30×) |
| 16^4 | 66390317 | 8.10 ± 0.07 s | 8.71 ± 0.08 s | 7.62 ± 0.06 s | 7.42 ± 0.06 s (1.09×) | |
| 16^4 | 66391352 | 8.13 ± 0.07 s | | | 7.41 ± 0.06 s (1.10×) | **7.25 ± 0.06 s** (1.12×) |

The CG loop counts are identical (2690 at 8^4, 3160 at 16^4 per trajectory), all accept
decisions are the same as with `step`, and |dH − dH(step)| ≤ 4e-6 at 8^4 and ≤ 5e-5 at 16^4:
the rounding differences, carried through solves at tolerance 1e-7 (§5.3: that tolerance
alone shifts dH by up to 3e-4 against production; dH rms 0.13 at 8^4).

The trajectory gains are smaller than the iteration gains because in mixed precision part of
each solve is the complex128 outer residual (full operator, not the step) and 7-11% of the
trajectory is not CG.

### 8.5 Exactness and HMC validation [measured]

- **Tests** (`test/test_fermions_fused_cg.py`, CPU emulation and CUDA, jobs 66390317 and
  66391352): the library hop (full and 12-real links, 1 and N colours per thread, both
  parities, dagger, scale and add) against `HalfLatticeWilson.hop` (complex128 1e-14, 12-real
  1e-13; complex64 1e-6 / 5e-6), the normal operator against the full-lattice even-odd reference
  (1e-13), both time signs, batch 1 and 2-3, 4D and 2D, SU(3) and SU(2); one iteration of every
  variant against the reference arithmetic; `lean_cg` and `mixed_precision_cg` with every variant
  reach the same double true residual (< 1e-11 at tolerance 1e-12) with counts within one; a
  sample's x, r, p and |r|^2 are bitwise those of the same sample alone (NaN batch-mate
  included); declines, autograd refusal, trajectories and `main_hmc.py --cg-kernel` against the
  default step.
- **Mutations** (`MutationTest`): each mutant is built as its own library and must fail the
  named comparison by > 1e-3 while the original passes at 1e-12. Third row with the wrong sign
  and the time determinant ignored: the 12-real hop against `HalfLatticeWilson.hop` (the check
  of `test_hop_matches_operator`, antiperiodic time); projector sign and reconstruction sign: the
  full-link hop against it; β = 0 and the wrong sign of the fused r update: three CG iterations
  against the torch iteration. All six fail as required.
- **HMC** (job 66391352, `--cg-kernel fused12_c3`, the build with the per-warp sums of §8.3,
  which differs from the kept code only in the order of the reductions): the long-run setup of
  `job/debug_plaquette_8x8_fermions.sh`, VARIANT fast (zero guess, force tolerance 1e-7, mixed
  precision), two processes of 16 chains from the two thermalised sources, seeds 52621 / 52622,
  1000 s; cut 100; 32 chains × 584 trajectories:

  | | this run | long run, doc/fermions.md §5b (fast row; plaquette: both settings combined) |
  |---|---|---|
  | plaquette | 0.566098, Gamma error 0.000087 (τ_int 9.8(1.2)), error from the 32 chain means 0.000103 | 0.566053(54) |
  | ⟨e^{−ΔH}⟩ | 1.0009(10) | 0.9996(5) |
  | acceptance | 0.9485(16) | 0.9482(9) |
  | rms ΔH | 0.130 | 0.130 |

  With the chain-means error (the honest one at this chain length, §5b: Gamma errors of
  chains of a few hundred trajectories are 1.2-1.5× too small; here χ² of the chain means is
  46.3 / 31) the plaquette differs from the reference by +0.000045(116), 0.4σ; ⟨e^{−ΔH}⟩ is 0.9σ
  from 1. Two processes on one A100 ran 1.452 s per trajectory each, against 1.61 s with the
  default step in the long run (1.11×).
- Not run as one state: the kept code (the kernel tested in 66390317 plus the variant
  `iter12_c3`, whose pieces, the split linear algebra and the 12-real site hop, were tested in
  66391352). An HMC run of `iter12_c3` itself was not made (the `fused12_c3` run covers its hop).

### 8.6 Recommendation

- **Use `--cg-kernel iter12_c3`** (with `--md-kernels all`, as in production) at both sizes:
  **1.30× per trajectory at 8^4 B16** (1.095 → 0.845 s) and **1.12× at 16^4 B16**
  (8.13 → 7.25 s), same accept decisions, rounding-class differences. At 8^4 the variants with
  12-real links are within 3% of each other (`fused12` 0.819 s on the other node); at 16^4
  `iter12_c3` is the fastest measured (`fused12_c3` 7.41 s). The default stays `step`.
- **Where the iteration stands now:** the hop with 12-real links runs at 0.77-0.82 of the copy
  bandwidth at 16^4 B16 for its minimal traffic, the linear algebra (11 passes) at ~1.2 TB/s,
  and at 8^4 the host bound is gone. What is left in the iteration at 16^4 complex64 (1659 µs):
  4 hops ≈ 1200 µs, linear algebra ≈ 460 µs.
- **What could still pay, not done:** making the fused linear algebra cost what it should
  (−5 field passes, ≈ −200 µs per iteration at 16^4 complex64, ~1.1× more; the cause of its
  slow hop epilogue is not found: not the shared memory); half-precision fields in the inner
  solve (the outer complex128 residual keeps the true residual), the next factor on the
  bandwidth bound.

Reproduce (from a worktree with `reports/`):

```
sbatch --chdir=$PWD -J ferm-<tag>-cg job/debug_cg_kernels_fermions.sh --batches 16 \
    --variants step iter fused iter12 fused12 fused_c3 fused12_c3 iter12_c3 \
    --hop-variants soa soa12 soa12_c3 --traj-variants step iter12_c3
VALIDATE=iter12_c3 BENCH=0 RUN_SECONDS=1450 SEED_A=52631 SEED_B=52632 \
    sbatch --chdir=$PWD -J ferm-<tag>-val job/debug_cg_kernels_fermions.sh
```
