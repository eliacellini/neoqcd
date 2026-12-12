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
  depends on its batch-mates at the tolerance level (§5.3, small change). Done on 5 December:
  `lean_cg(freeze=True)`, which `FastTwoFlavourWilson` uses with the zero force guess (§6).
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

- **6 December (§9), on thermalised 8^4 and 16^4 ensembles at κ = 0.153 and 0.1545:** no solver
  beats the present one by more than 4% (reliable-update CG `--solver rucg`, 16^4 only); CR,
  BiCGStab, GCR, SAP and deflation lose. The force tolerance 1e-7 is two decades tighter than the
  knee: `--force-tol 1e-5` gives 1.30-1.33× at 8^4 and 1.38-1.46× at 16^4 with no measurable
  acceptance change (with `--solver rucg` at 16^4, which keeps the mixed-precision MD map 26×
  closer to reversible at that tolerance).

## 2. Method

- **Hardware and software.** One NVIDIA A100-SXM-64GB (Leonardo booster, debug QOS), torch
  2.0.0a0 (cineca-ai); the code was integrated in fermions as 5dced0d (script, job, tests) and
  dc3b93b (this page).
- **Jobs.**
  - 66239172, validation, FAILED (exit 1). The helper unit tests passed and the tiny 4^4 run
    passed every section but `schwarz` (4^4 blocks do not fit a 4^4 lattice; the job now passes
    `--block 2`). The runs from the checkpoint failed on the directory path, which the script now
    resolves to `<dir>/checkpoint`.
  - 66239423: runs `b16`, `t16`, `b1`, COMPLETED in 6 min.
  - 66240570: runs `b16c`, `t16c`, `t16b16` (the combined variants and 16^4 B16) plus the unit
    tests (5 of 5 passed), COMPLETED in 12 min.

  Both measurement jobs ran earlier states of the committed script (9ad1be7, f921fe4; squashed
  away into 5dced0d on fermions). The measurement code is the same; only the two printing fixes
  below differ.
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
  (Note of 12 December: this fix exists since 5 December. `lean_cg(freeze=True)` stops a sample
  at the check where it has converged, and a restart moves only the offending samples (`fast.py`);
  `FastTwoFlavourWilson` turns it on with `force_guess="zero"` (§6, "Done (5 December)"). Without
  `freeze` the caveat above still holds.)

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

Job 66388409 (commit 268c94b, = 6b88688 on fermions, node lrdn2611, A100-SXM-64GB, 124 SMs).
Measured bandwidth: copy 1.35 / 1.33 TB/s, axpy 1.39 / 1.42 TB/s, sum 1.46 / 1.44 TB/s
(complex128 / complex64). The bandwidth reference below is the best copy-axpy figure, 1.42 TB/s.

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

- **Use `--cg-kernel iter12_c3`** (with `--md-kernels all`, as in production; an option of
  `main_hmc.py` only, see the note at the end of §9.10) at both sizes:
  **1.30× per trajectory at 8^4 B16** (1.095 → 0.845 s) and **1.12× at 16^4 B16**
  (8.13 → 7.25 s), same accept decisions, rounding-class differences. At 8^4 the variants with
  12-real links are within 3% of each other (`fused12` 0.819 s on the other node); at 16^4
  `iter12_c3` is the fastest measured (`fused12_c3` 7.41 s). The default stayed `step` at the time; since 12 December
  `main_hmc.py` defaults to `iter12_c3` (doc/fermions.md §5b, "Defaults").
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

## 9. Solver algorithms on thermalised ensembles (6 December)

(Section 8, the cost of one CG iteration, is agent skern's work, integrated in fermions as
6b88688 to 81a13e7; the two sections were written in parallel. Their gains combine: see §9.8.)

Can another Krylov solver, a preconditioner, deflation or fewer solves beat the present path?
The present path is the even-odd CG on M = D̂†D̂ with defect correction (complex64 inner CG to
1e-6, complex128 restarts), per-sample freeze, zero guess and force tolerance 1e-7 (`--fast --kernel
cuda --md-kernels all --force-guess zero --force-tol 1e-7 --precision mixed`). Branch `wip/salg`.
Script `main/bench_solvers_fermions.py`, job `job/debug_bench_solvers_fermions.sh`, solvers in
`neoqcd.fermions.krylov`, tests in `test/test_fermions_krylov.py`.

- **Set-up.** One A100-SXM-64GB (Leonardo booster, debug QOS), torch 2.0.0a0, batch 16, the
  production operator (`FusedHalfLatticeWilson`, CUDA hop, `soa` links) and fused CG step.
  Trajectories: τ = 1, 10 Omelyan steps × 4 gauge substeps, every MD kernel fused.
- **Configurations** (read only). 8^4: the 16 chains of the long plaquette run at trajectory 1900
  (`ferm_runs/plaq_e/.../fast/a`). 16^4: the thermalised 16^4 ensemble at trajectory 301
  (`ferm_runs/orex16_e/output/thermalise16/66380032/hmc`). Both at β = 5.6, κ = 0.153. **No ensemble
  exists at κ = 0.1545: there it is a valence κ on the κ = 0.153 configurations.**
- **Jobs.** 66389096, round 1: spectrum, all solvers, trajectories, knee. Its `test_fermions_krylov`
  unit failed: on the fastest test sample the complex64 recursion of `rucg` ran below its floor
  within one check interval of 10, and with the old search direction it diverged at tolerances
  ≤ 1e-10. Fixed (the search direction is rebuilt from the true residual at an update, see the
  `reliable_cg` docstring); the ensembles converge slowly enough that round 1 never hit the case.
  66390048, round 2: 6 test units passed (`krylov`, `force_solve_options`, `fast`, `fast_terms`,
  `main_hmc`, `fused_hmc_main`); trajectories at two tolerances, knee near 1e-5, reversibility.
  66393232: reversibility in double and mixed precision (§9.5). The validation jobs are in §9.7.
- **Exactness.** Every solver returns the true residual recomputed in complex128 and must reach the
  same tolerance. All rows below did (column "true res" in the results files; at force tolerance 1e-7
  the maxima are 2.4e-8 to 9.8e-8, at 1e-12 they are 1.8e-13 to 9.7e-13).

### 9.1 Spectrum and convergence [measured]

CG on M to 1e-12 from φ = D̂†η, one per configuration. The CG coefficients give the CG-Lanczos
tridiagonal matrix; its extreme eigenvalues (Ritz values) estimate λ_min and λ_max of M. "Rate" is
the asymptotic |r_{k+1}|/|r_k|; "condition from rate" inverts (√c − 1)/(√c + 1) = rate.
Iterations are per configuration (mean, min-max over the 16).

| lattice, κ | λ_min mean (min-max) | λ_max | condition mean (max) | rate, condition from rate | lowest 6 Ritz (mean, 1e-3) | iterations to 1e-7 | to 1e-12 |
|---|---|---|---|---|---|---|---|
| 8^4, 0.153 | 9.4e-3 (5.3e-3 - 1.4e-2) | 2.09 | 234 (394) | 0.864, 189 | 9.4 10.7 12.2 13.8 16.5 18.5 | 94 (79-107) | 166 (145-181) |
| 8^4, 0.1545 | 7.4e-3 (3.5e-3 - 1.2e-2) | 2.12 | 310 (608) | 0.874, 224 | 7.4 8.7 10.1 11.7 14.1 15.9 | 104 (85-121) | 181 (155-199) |
| 16^4, 0.153 | 5.4e-3 (5.0e-3 - 5.9e-3) | 2.09 | 386 (416) | 0.903, 388 | 5.4 5.8 6.3 7.0 7.9 9.0 | 119 (114-124) | 232 (224-239) |
| 16^4, 0.1545 | 3.7e-3 (3.3e-3 - 4.0e-3) | 2.12 | 578 (636) | 0.920, 577 | 3.7 3.9 4.3 4.8 5.4 6.2 | 142 (135-150) | 278 (267-291) |

- **The low modes do not limit convergence.** At 16^4 the measured rate is the CG bound of the
  whole spectrum: the condition number from the rate (388, 577) equals the Ritz one (386, 578). No
  eigenvalue is isolated below the rest: the lowest six lie within a factor 1.65 of each other, so
  removing k modes raises λ_min slowly (§9.6). At 8^4 the configurations differ more (λ_min varies
  2.7×) and the rate is a little better than the bound (189 against 234): a few configurations have
  one or two isolated low modes, which CG resolves by itself after some iterations.
- Moving κ from 0.153 to 0.1545 lowers λ_min by 1.5× at 16^4 and adds 19% iterations at 1e-7.
- The Ritz edges are estimates: CG stops before the edge is resolved from its neighbours. On a
  4^4 configuration checked against dense diagonalisation they lie inside the spectrum within 0.25%
  (`test_cg_spectrum`).
- **Time per iteration** (one CG loop = 2 D̂ applications on the batch plus the linear algebra,
  fused step): 0.33 ms in complex128 and 0.26 ms in complex64 at 8^4 B16 (launch-bound, §3); 3.89 ms
  and 2.10-2.13 ms at 16^4 B16 (bandwidth-bound, complex64 1.83× faster).

### 9.2 One solve per method [measured]

M x = φ for the batch from zero, force tolerance 1e-7 (the force solve). Each row: one untimed run,
then 3 timed runs, the median and [min-max] in ms. "D̂ c128 + c64": operator applications in each
precision (one CG loop is 2). "it": iterations per configuration, mean / max (the batch loop count is
the max rounded up to the check interval of 10). "×": speed-up against `dc`, the present solver.

| method | 8^4, κ 0.153: D̂ c128 + c64, it, ms, × | 8^4, κ 0.1545 | 16^4, κ 0.153 | 16^4, κ 0.1545 |
|---|---|---|---|---|
| `cg` (complex128) | 222 + 0, 94/107, 36.0 [36.0-36.5], 0.95 | 262 + 0, 104/121, 42.2 [42.2-42.2], 0.86 | 262 + 0, 119/124, 505.1 [505.0-505.1], 0.59 | 302 + 0, 142/150, 582.9 [582.9-583.0], 0.65 |
| **`dc` (present)** | 4 + 264, 95/105, **34.3** [34.2-34.4], 1 | 4 + 284, 107/122, **36.5** [36.4-36.5], 1 | 4 + 284, 127/135, **297.4** [297.2-297.6], 1 | 4 + 364, 150/162, **377.9** [377.7-378.0], 1 |
| `rucg`, δ = 0.01 | 18 + 220, 98/110, 34.0 [33.9-34.1], 1.01 | 18 + 260, 109/130, 38.6 [38.3-38.8], 0.95 | 10 + 260, 124/130, 286.4 [286.4-286.5], **1.04** | 14 + 300, 148/150, 336.2 [336.2-336.3], **1.12** |
| `rucg`, δ = 0.1 | 20 + 220, 98/110, 34.3 [34.1-34.4], 1.00 | 24 + 260, 109/130, 39.9 [39.8-40.2], 0.91 | 18 + 260, 124/130, 305.3 [305.0-305.4], 0.97 | 16 + 300, 148/150, 341.0 [340.9-341.1], 1.11 |
| `cr` (complex128) | 224 + 0, 94/110, 54.9, 0.62 | 244 + 0, 103/120, 59.9, 0.61 | 244 + 0, 116/120, 657.7, 0.45 | 284 + 0, 135/140, 765.3, 0.49 |
| `bicgstab` (2 solves) | 245 + 0, 98/120, 94.3, 0.36 | 306 + 0, 113/140, 117.9, 0.31 | 225 + 0, 101/110, 842.2, 0.35 | 285 + 0, 118/130, 1065.8, 0.35 |
| `gcr` GCR(16) (2 solves) | 201 + 0, 161/186, 203.7, 0.17 | 241 + 0, 187/224, 244.6, 0.15 | 185 + 0, 166/172, 2237.5, 0.13 | 219 + 0, 195/204, 2652.5, 0.14 |
| SAP 4^4, 1 cycle + FGCR(16) | 68 + 496 blk, 55/62, 213.1, 0.16 | 80 + 576 blk, 62/72, 246.1, 0.15 | 66 + 480 blk, 59/60, 1704.2, 0.17 | 80 + 576 blk, 68/72, 2025.1, 0.19 |
| SAP 4^4, 2 cycles + FGCR(16) | 39 + 544 blk, 31/34, 202.8, 0.17 | 46 + 640 blk, 35/40, 234.0, 0.16 | not run | not run |

(For `cr`, `bicgstab`, `gcr` and SAP the spread of the 3 timings is below 1%; "blk" counts block
applications, complex64.) The action solve (1e-12 from zero) ranks the same way: `rucg` δ = 0.01
gives 1.05× (16^4, κ 0.153), 1.00× (16^4, 0.1545), 0.98-1.01× (8^4); from the force solution (the
HMC action solve) `dc` is faster than `rucg` (0.85-0.96×), because its first complex64 pass already
starts from a good guess.

- **Only reliable updates compete with the present path.** `rucg` keeps the Krylov space through the
  precision changes, so its complex64 count is that of the complex128 CG (260 against 260 D̂ at
  16^4), while `dc` loses about 10-20% iterations at its restart (284 and 364). That gives 1.04× and
  1.12× per force solve at 16^4. At 8^4, where the iteration is launch-bound, the extra checks and
  complex128 applications cancel the gain (0.95-1.01×). Caveat: `dc` lands at half the requested
  residual (true residual ≤ 4.9e-8 for 1e-7, its last inner pass aims at half the target), `rucg` at
  the requested one (≤ 9.8e-8). At equal true residual `rucg` needs ~7 more iterations (22.5 per
  decade, §9.1), one more check interval: then 1.00× at κ 0.153 and ~1.06× at κ 0.1545 [estimate].
- **CR** needs the same D̂ applications as CG (244 against 262 at 16^4) and is slower per iteration
  (torch linear algebra, no fused step): 0.45-0.62×.
- **BiCGStab** (D̂† then D̂) and **GCR(16)** need fewer D̂ applications than CG at 16^4: 225 and 185
  against 262 (κ 0.153), 285 and 219 against 302 (κ 0.1545); at 8^4 BiCGStab needs more (245
  against 222). They run here in complex128 with torch linear algebra, hence 0.13-0.36×. A fused
  complex64 version with reliable updates is not worth writing [estimate]: at 16^4 B16 a complex64
  D̂ moves about 1.4 GB and a vector operation 50 MB, so CG's ~5 vector passes per loop add ~8% to
  its 2 D̂; BiCGStab's ~12 per iteration add ~20%, which eats its 5-14% saving in D̂; GCR(16)
  averages ~8 directions, i.e. ~20 vector passes per D̂ (+70%), against a 30% saving. BiCGStab
  in single precision is also the least robust of the three.
- **SAP + FGCR** cuts the outer iterations by 2-3× (59 against 119-127 at 16^4) but each
  outer iteration costs 1 full D̂ in complex128 and 8 block applications, and the block
  applications here are full-lattice kernels with masks. Measured 0.15-0.19×: 5-7× slower than
  `dc`. Even with block solves 4× cheaper than a full D̂ the work would be ≥ 1.5× that of CG
  (§5.7). Not pursued.

### 9.3 Trajectories [measured]

Same start (the configurations above), the same refresh and momenta for every variant (seed of the
trajectory index), one untimed trajectory, then n timed ones: seconds per trajectory, mean ± std
(min-max). "loops": complex64 + complex128 CG loops per trajectory (22 solves). "×" against the
present path at 1e-7. 8^4: 6 timed trajectories per row; 16^4: 3. `rucg` with δ = 0.01.

| variant (force tol) | 8^4, κ 0.153: s/traj, loops, × | 8^4, κ 0.1545 | 16^4, κ 0.153 | 16^4, κ 0.1545 |
|---|---|---|---|---|
| **present (1e-7)** | 0.934 ± 0.009 (0.923-0.943), 2798 + 44, 1 | 1.011 ± 0.007 (1.000-1.019), 3122 + 44, 1 | 7.952 ± 0.011 (7.939-7.958), 3097 + 44, 1 | 9.402 ± 0.062 (9.338-9.463), 3820 + 44, 1 |
| `rucg` (1e-7) | 0.954 ± 0.009 (0.944-0.969), 2440 + 192, 0.98 | 1.051 ± 0.014 (1.029-1.067), 2798 + 203, 0.96 | 7.734 ± 0.035 (7.713-7.775), 2850 + 115, 1.03 | 9.017 ± 0.090 (8.931-9.110), 3373 + 161, 1.04 |
| present (1e-5) | 0.701 ± 0.020 (0.682-0.729), 1890 + 24, **1.33** | 0.778 ± 0.011 (0.767-0.793), 2208 + 24, **1.30** | 5.749 ± 0.001 (5.748-5.749), 2070 + 24, 1.38 | 6.442 ± 0.067 (6.385-6.516), 2417 + 24, **1.46** |
| `rucg` (1e-5) | 0.752 ± 0.018 (0.721-0.768), 1760 + 129, 1.24 | 0.827 ± 0.017 (0.802-0.852), 2022 + 139, 1.22 | 5.508 ± 0.018 (5.488-5.524), 1843 + 74, **1.44** | 6.565 ± 0.054 (6.504-6.605), 2270 + 111, 1.43 |

Round 1 (`rucg` with δ = 0.1, 5 and 3 trajectories) gave 0.957 / 0.980 s (8^4, κ 0.153), 1.032 / 1.089 s
(0.1545), 7.983 / 8.094 s (16^4, 0.153) and 9.433 / 9.156 s (0.1545) for present / `rucg`: δ = 0.01
removes 12% (8^4) to 41% (16^4) of the complex128 applications. The reference numbers of the brief
(0.967 s at 8^4, 8.95 s at 16^4) were measured on other configurations; at 8^4 they agree within 3%.
The present path at 1e-7 (same seeds in both jobs) moved by 2.4% at 8^4 (0.957 → 0.934 s) and 0.4%
at 16^4 (7.983 → 7.952 s): that is the job-to-job spread, larger than the within-job std.

- **At 16^4 `rucg` gains 3-4% at 1e-7.** At 1e-5 it gains 4% at κ 0.153 (5.508 against 5.749 s) and
  loses 2% at κ 0.1545 (6.565 against 6.442 s). Its complex64 loops are 6-12% fewer, and its 50-117
  extra complex128 loops cost 0.2-0.45 s (3.9 ms each). Also, the present solver lands at about half
  the requested residual (§9.8), `rucg` at the requested one.
- **At 8^4 `rucg` loses 2-6%** in every case: the iteration is launch-bound (§3), so the 7-13% fewer
  loops do not pay for the extra complex128 applications and checks.
- **The tolerance is the large lever**: 1e-5 instead of 1e-7 gives 1.30-1.33× at 8^4 and 1.38-1.46×
  at 16^4, at no measurable cost in acceptance (§9.4).

### 9.4 Force tolerance: the knee [measured]

With a zero guess the force is a function of U and φ alone, so the MD map is reversible and
area-preserving at any tolerance (§5.3, and §9.5 in double precision; in mixed precision only to
1e-9 - 5e-8 in U, §9.5). The tolerance then changes only dH, i.e. the acceptance. Scan with `rucg`, κ = 0.153,
the same start and seeds at every tolerance: paired differences against the tightest tolerance
isolate the solver's part of dH. Round 1: 8^4 8 trajectories × 16 = 128 dH samples per tolerance,
16^4 3 × 16 = 48. Errors are the standard error over the samples (the samples of one trajectory
share U but not φ and P; each trajectory starts from the same U).

**8^4 B16** (dH rms 0.137):

| force tol | s/traj | loops | ⟨min(1, e^-dH)⟩ | ⟨e^-dH⟩ | rms(dH − dH_1e-10) | Δ⟨min(1, e^-dH)⟩ (paired) | Δ⟨e^-dH⟩ (paired) |
|---|---|---|---|---|---|---|---|
| 1e-10 | 1.259(11) | 3389 + 314 | 0.9458(68) | 1.002(12) | ref | ref | ref |
| 1e-8 | 1.084(8) | 2794 + 254 | 0.9458(68) | 1.002(12) | 5.9e-6 | +2.9(2.7)e-7 | +6.7(5.4)e-7 |
| 1e-7 | 0.979(14) | 2442 + 220 | 0.9458(68) | 1.002(12) | 5.8e-5 | −4.8(3.3)e-6 | −4.1(5.1)e-6 |
| 1e-6 | 0.896(16) | 2159 + 192 | 0.9457(68) | 1.002(12) | 5.7e-4 | −4.0(2.9)e-5 | −1.2(0.5)e-4 |
| 1e-5 | 0.788(15) | 1790 + 156 | 0.9456(68) | 1.002(12) | 5.3e-3 | −1.7(2.7)e-4 | +3.7(4.9)e-4 |
| 1e-4 | 0.655(16) | 1340 + 113 | 0.9380(75) | 0.995(13) | 5.1e-2 | **−7.8(2.7)e-3** | −7.3(4.4)e-3 |

**16^4 B16** (dH rms 0.50):

| force tol | s/traj | loops | ⟨min(1, e^-dH)⟩ | ⟨e^-dH⟩ | rms(dH − dH_1e-10) | Δ⟨min(1, e^-dH)⟩ (paired) | Δ⟨e^-dH⟩ (paired) |
|---|---|---|---|---|---|---|---|
| 1e-10 | 11.39 | 4250 + 298 | 0.783(34) | 0.912(62) | ref | ref | ref |
| 1e-7 | 8.10 | 2850 + 195 | 0.783(34) | 0.912(62) | 4.0e-4 | −1.7(2.0)e-5 | −2.9(8.0)e-5 |
| 1e-6 | 6.84(17) | 2303 + 161 | 0.783(34) | 0.912(62) | 3.5e-3 | +2.6(2.4)e-4 | −0.4(5.8)e-4 |
| 1e-5 | 5.79(1) | 1843 + 135 | 0.783(34) | 0.907(61) | 2.0e-2 | +3.1(14)e-4 | −4.4(3.4)e-3 |
| 1e-4 | 4.92 | 1450 + 118 | 0.775(36) | 0.922(63) | 2.2e-1 | −7.3(14)e-3 | +9.8(30)e-3 |

(round 1, `rucg` with δ = 0.1; 16^4 timings without spread are single-valued to the ms.)

Round 2 near the knee (`rucg`, δ = 0.01; paired against 1e-7):

**8^4 B16**, 16 trajectories × 16 = 256 dH samples per tolerance (dH rms 0.131):

| force tol | s/traj | loops | ⟨min(1, e^-dH)⟩ | ⟨e^-dH⟩ | rms(dH − dH_1e-7) | Δ⟨min(1, e^-dH)⟩ (paired) | Δ⟨e^-dH⟩ (paired) |
|---|---|---|---|---|---|---|---|
| 1e-7 | 0.959(13) | 2444 + 193 | 0.9529(43) | 1.012(8) | ref | ref | ref |
| 3e-6 | 0.817(15) | 1962 + 150 | 0.9530(43) | 1.012(8) | 1.8e-3 | +4.6(6.1)e-5 | +1.5(1.2)e-4 |
| 1e-5 | 0.763(16) | 1775 + 131 | 0.9528(43) | 1.012(8) | 5.4e-3 | −1.7(2.0)e-4 | +2.3(3.5)e-4 |
| 3e-5 | 0.707(11) | 1588 + 113 | 0.9525(43) | 1.013(8) | 1.7e-2 | −3.8(7.1)e-4 | +9.5(11)e-4 |
| 1e-4 | 0.638(15) | 1356 + 91 | 0.9468(47) | 1.008(9) | 5.1e-2 | **−6.1(1.8)e-3** | −4.0(3.2)e-3 |

**16^4 B16**, 4 trajectories × 16 = 64 dH samples per tolerance (dH rms 0.52):

| force tol | s/traj | loops | ⟨min(1, e^-dH)⟩ | ⟨e^-dH⟩ | rms(dH − dH_1e-7) | Δ⟨min(1, e^-dH)⟩ (paired) | Δ⟨e^-dH⟩ (paired) |
|---|---|---|---|---|---|---|---|
| 1e-7 | 7.719(5) | 2850 + 112 | 0.765(29) | 0.903(58) | ref | ref | ref |
| 1e-5 | 5.505(14) | 1842 + 71 | 0.767(28) | 0.900(56) | 2.2e-2 | +1.5(1.3)e-3 | −3.1(3.4)e-3 |
| 3e-5 | 5.099(13) | 1642 + 72 | 0.766(29) | 0.895(55) | 6.2e-2 | +0.5(4.1)e-3 | −8.4(9.6)e-3 |

(⟨e^-dH⟩ below 1 at 16^4 is a fluctuation of the 4 trajectories from one start, the same at every
tolerance: the dH samples of a trajectory share U.)

- The solver's part of dH grows ∝ tol: rms 6e-5 → 5e-3 → 1.7e-2 → 5e-2 at 8^4 for 1e-7 → 1e-5 →
  3e-5 → 1e-4, and 4e-4 → 2e-2 → 6e-2 → 0.22 at 16^4. Added in quadrature to the integrator's dH it
  is 0.15-0.2% of the dH variance at 1e-5 at both volumes, 1.5-1.7% at 3e-5, and 14% (8^4) and
  19% (16^4) at 1e-4.
- **1e-7 is not at the knee: it is two decades tighter than needed.** Down to 3e-5 no acceptance
  change is measurable (8^4, 1e-5: −1.7(2.0)e-4; 16^4: +1.5(1.3)e-3). At 1e-4 the 8^4 acceptance
  drops by 0.61(18)% (round 2) and 0.78(27)% (round 1), and the dH rms grows by 7% (8^4) and 9%
  (16^4). **1e-5 is the knee**, with a factor 3 of margin.
- Time with `rucg`: 1e-5 saves 20% (8^4) and 29% (16^4) of the trajectory against 1e-7 (1.26× and
  1.40×); for the present solver see §9.3 (1.30-1.46×).

### 9.5 Reversibility at loose tolerance [measured]

MD forward over τ = 1 from (U0, P0), then backward from (U1, −P1), same φ, κ = 0.153, the 16
configurations of §9.1 (one refresh and momentum draw). Maxima over the batch.

| variant (force tol) | 8^4: max\|U2 − U0\| | max\|P2 + P0\| | max\|H(U2) − H(U0)\| | 16^4: max\|U2 − U0\| | max\|H(U2) − H(U0)\| |
|---|---|---|---|---|---|
| double, zero guess (1e-7) | 1.4e-14 | 3.4e-14 | 2.6e-9 | 1.7e-14 | 4.3e-8 |
| double, zero guess (1e-5) | 1.5e-14 | 3.6e-14 | 7.0e-10 | 1.6e-14 | 7.6e-9 |
| **present (1e-7)** | 2.0e-9 | 1.0e-8 | 1.8e-6 | 2.7e-9 | 6.2e-6 |
| present (1e-5) | 2.1e-8 | 8.2e-8 | 1.5e-5 | 5.3e-8 | 9.3e-5 |
| `rucg` (1e-7) | 4.1e-9 | 8.4e-9 | 1.0e-7 | 4.6e-9 | 1.7e-7 |
| `rucg` (1e-5) | 2.9e-9 | 6.9e-9 | 7.3e-7 | 3.7e-9 | 3.6e-6 |
| `rucg` (1e-4) | 7.3e-9 | 2.0e-8 | 2.9e-6 | | |

Jobs 66390048 (round 2) and 66393232 (`RUNS=rev`, which repeated the 8^4 mixed rows bitwise). The
double rows use the same fused MD kernels (`--md-kernels all`).

- **The mixed-precision MD map is reversible only to about 1e-9 in U**, against 1e-14 in double
  precision at any tolerance. This holds for the present path at 1e-7 as well; it is not new with
  the loose tolerance. The cause is the complex64 arithmetic, not the fused kernels (the double rows
  use the same ones): the force is a deterministic function of U (the rows repeat bitwise between
  jobs), but not a smooth one. The backward trajectory visits links that differ from the forward ones
  at the 1e-16 rounding of the link update; where such a difference changes a complex64 rounding of
  the links or of the CG vectors, the force changes by complex64 round-off, and the MD amplifies it.
- The violation of energy conservation it causes is |H(U2) − H(U0)| ≤ 1.8e-6 (8^4) and 6.2e-6 (16^4)
  for the present path at 1e-7: 1e-5 of the dH rms (0.13 and 0.5). Its effect on the acceptance is
  of that order, far below any statistical error. The HMC is exact up to that level, not by
  construction; §9.7 checks the plaquette.
- **At 1e-5 the present solver is 10-20× less reversible than at 1e-7** (its result is then a single
  complex64 pass): |H(U2) − H(U0)| up to 9.3e-5 at 16^4, 2e-4 of the dH rms. `rucg` stays at the
  1e-9 level in U down to 1e-4, since its x is accumulated in complex128 and complex64 only carries
  the correction since the last update: at 1e-5 it is 20-26× more reversible than the present
  solver.

### 9.6 Deflation and chronological guesses [estimate from measured numbers]

- **Deflation: not implemented.** §9.1 shows that the low modes do not set the convergence at
  16^4 (the rate is the bound of the whole spectrum, the low end is dense). With exact modes the CG
  bound gives a reduction √(λ_{k+1}/λ_1): at 16^4, κ 0.153, k = 5 gives √(9.0/5.4) = 1.29×, and
  §5.6 found 20 eigenvalues in [5.1e-3, 9.1e-3] (a 16^4 B1 tiled lattice), i.e. ≤ 1.34× at k = 20.
  The cheapest HMC variant that stays exact computes the modes for the current U at every force
  evaluation, because modes carried along the trajectory make the force depend on the path
  (§5.3): a Lanczos for 20 modes needs ≥ 100-200 operator applications per configuration, as much as
  1-2 force solves, to save ≤ 25% of one. It cannot pay at this mass [estimate]. Inexact deflation or
  multigrid (§5.6) are a large effort for ≲ 2×, and should wait for lighter quarks.
- **A chronological guess cannot be made exact cheaply.** A guess built from earlier solutions
  depends on the path, so the reversed trajectory sees a different force unless every solve
  converges to the double-precision floor. Measured (§5.3, 8^4 B16, double): "last" at 1e-10 leaves
  |U2 − U0| = 2.2e-10, at 1e-6 5e-6, at 1e-4 4e-4: the violation follows the tolerance. To push it
  to the round-off level the solves must reach about 1e-12 (zero guess at 1e-12 costs 3800 loops per
  trajectory); even to match the 2e-9 of the present mixed path (§9.5) they need 1e-9 to 1e-10
  ("last" at 1e-10: 3110 loops), against 2273 loops for zero at 1e-7 and about 1500 at 1e-5 (§9.4).
  The guess itself saves 5% at 1e-10 (3110 against 3250) and 3% at 16^4 B1. So a chronological
  guess at a reversibility comparable to the present path costs 1.4× the present path at 1e-7 and
  about 2× the zero guess at 1e-5 [estimate from measured loops]. The cheap use of the previous solution that stays exact is the one already
  in place: the action solve starts from the last force solution (Metropolis needs only an accurate
  action, not a path-independent one).

### 9.7 HMC validation [measured]

`job/debug_plaquette_8x8_fermions.sh` with `VARIANT=split FORCE_TOL=1e-5`: two `main_hmc.py`
processes on one A100, 16 chains each, started from the last configurations of the two processes of
the long 8^4 run (`ferm_runs/plaq_e/.../fast/{a,b}`, trajectory 1904), new seeds 52631 / 52632,
w8f point (8^4, β 5.6, κ 0.153, τ 1, 10 × 4 Omelyan). Process a: the present solver at force
tolerance 1e-5; process b: `--solver rucg` at 1e-5. First 100 trajectories of each chain dropped;
Gamma method of `main_hmc` (S = 2), all chains as replicas. Reference: 0.566053(54), the long run
(32 chains × 1805 trajectories, force tolerance 1e-7 and production combined, `doc/fermions.md`).

Jobs 66391051 and 66393627 (the second resumes the first, `--resume`, bitwise at trajectory 1250);
1560 s each, 1.21-1.23 s per trajectory per process with the GPU shared:

| sample | chains × trajectories | plaquette (Gamma) | − 0.566053(54) | acceptance | ⟨e^-dH⟩ | rms dH |
|---|---|---|---|---|---|---|
| a: present solver, 1e-5 | 16 × 2430 (100-2529) | 0.566118(73), τ_int 14.2(1.5) | +0.7σ | 0.9470 | 1.0006(8) | 0.131 |
| b: `rucg`, 1e-5 | 16 × 2410 (100-2509) | 0.566120(74), τ_int 13.9(1.5) | +0.7σ | 0.9475 | 1.0005(7) | 0.131 |
| a + b | 32 chains, 77440 | **0.566119(53)**, τ_int 14.5(1.2) | **+0.9σ** | 0.9472(8) | **1.0006(5)** | 0.131 |

(⟨e^-dH⟩ per process: the larger of the naive and the 50-trajectory-bin errors; the a + b row is the
job's Gamma analysis. χ² of the 32 chain means 38.1 / 31, p = 0.18; error from the chain means
0.000059. The plaquette does not move with the cut: 0.566111(52) with none, 0.566124(57) from
trajectory 500.)

- **The fastest combinations are validated.** The plaquette agrees with the reference within 0.9σ,
  for each solver within 0.7σ; the acceptance 0.9472(8) agrees with the long run's 0.9482(9) at force
  tolerance 1e-7 (0.8σ), and ⟨e^-dH⟩ = 1.0006(5) with 1 (1.2σ).
- After the first job alone ⟨e^-dH⟩ was 1.0017(7) (2.4σ; process a 2.0σ); the extension brought it to
  1.2σ, as for a fluctuation. The tolerance could not have caused it: the paired knee measurement
  bounds the change of ⟨e^-dH⟩ from 1e-7 to 1e-5 to +2.3(3.5)e-4 (§9.4). The plaquette of the first
  job alone was 0.566028(72) (−0.3σ).

### 9.8 Recommendation

- **Use `--force-tol 1e-5`.** It is the knee (§9.4): the solver's share of the dH variance is
  0.15-0.2% at 8^4 and 16^4, and no acceptance change is measurable; the trajectory gets 1.33×
  (8^4, κ 0.153), 1.30× (8^4, 0.1545), 1.38-1.44× (16^4, 0.153) and 1.43-1.46× (16^4, 0.1545) faster
  than the present path at 1e-7 [measured, §9.3]. 3e-5 still shows nothing in the acceptance but
  adds 1.5-1.7% to the dH variance; 1e-4 visibly lowers the acceptance (−0.6(2)% at 8^4). Recheck
  the knee when the step size or the volume changes: the solver's dH grows with the volume (×4 in
  rms from 8^4 to 16^4).
- **Solver: `--solver rucg` at 16^4 and above, the present one at 8^4** (`main_hmc.py` only, see
  the note at the end of §9.10). At 16^4 and 1e-5 the two
  take the same time (1.04× at κ 0.153, 0.98× at 0.1545; at equal achieved residual about even, since
  `dc` lands at half the requested residual: 4.8e-8 when asked for 1e-7, one pass to 5e-6 when asked
  for 1e-5), but `rucg` keeps the MD map 26× closer to reversible (|H(U2) − H(U0)| 3.6e-6 against
  9.3e-5, §9.5). At 8^4 the present solver is 6-7% faster and its violation (1.5e-5 in H, 1e-4 of the
  dH rms) is harmless. At 1e-7 `rucg` gains 3-4% at 16^4 and loses 2-4% at 8^4.
- **With the cheaper CG iteration of §8 (`--cg-kernel`, agent skern)** the gains multiply: the
  tolerance removes CG iterations (1890 against 2798 loops per trajectory at 8^4, 2070 against 3097
  at 16^4), the kernel makes each one cheaper. Only the part of the trajectory outside the CG loops
  (the gauge and fermion forces, the complex128 residuals; 7-11%, §4) does not shrink. `rucg` hands
  its complex64 iterations to the same `step` object as the present solver, so it uses the kernel
  too: measured in §9.10.
- **Nothing else pays at this mass**: CR, BiCGStab and GCR are 0.13-0.62× as implemented and would
  not win fused (§9.2); SAP + FGCR is 0.15-0.19× (5-7× slower); deflation and chronological guesses
  cost more than they save (§9.6). The spectrum (§9.1) says why: condition numbers 190-580 with a
  dense low end leave CG close to optimal. Revisit at lighter quarks.

### 9.9 Reproduce

On Leonardo, from a worktree, with `reports/` present:

```
RUNS="b8 b16" sbatch --chdir=$PWD -J ferm-<tag>-bench job/debug_bench_solvers_fermions.sh   # round 1
RUNS="r8 r16" sbatch --chdir=$PWD -J ferm-<tag>-r2 job/debug_bench_solvers_fermions.sh      # round 2
RUNS=rev sbatch --chdir=$PWD -J ferm-<tag>-rev job/debug_bench_solvers_fermions.sh          # §9.5
P=/leonardo_work/INF26_sft/ecellini/ferm_runs/plaq_e/output/plaquette_8x8_fermions/fast
VARIANT=split FORCE_TOL=1e-5 OLD=0 SRC_A=$P/a SRC_B=$P/b \
  sbatch --chdir=$PWD -J ferm-<tag>-val job/debug_plaquette_8x8_fermions.sh                 # §9.7
```

The validation command submitted again extends the same chains (`--resume`), as the second job did.

The bench job can also run as the command of `job/debug_tests_fermions.sh` (`<units> -- bash
job/debug_bench_solvers_fermions.sh`), as rounds 1 and 2 did.

Each bench run writes `output/bench_solvers_fermions/<job>/<run>/results.json` (every number above,
with the per-sample convergence histories in the spectrum section). Single sections:
`python main/bench_solvers_fermions.py --config CKPT --sections solves --methods dc rucg --out DIR`.

### 9.10 Combined with the CG kernel of §8 [measured]

`--solver rucg` and `--cg-kernel` work together: `krylov.reliable_cg` hands every complex64
iteration to the term's `step`, which is the `fused_cg` kernel when one is requested
(`test_fermions_fused_cg.test_reliable_cg_through_the_step`: every variant converges at the complex128
true residual, every iteration in the library). Job 66396091 timed the eight cells interleaved on
one A100 (B16, mixed precision, zero guess, tau 1, 10 × 4 Omelyan, the kept ensembles of §8.4; 8^4:
3 rounds × 3 trajectories, 16^4: 2 × 2; mean ± spread of the trajectories; speed-up against the
present default, `step`, 1e-7, `cg`):

| kernel | force tol | solver | 8^4 s/traj | × | 16^4 s/traj | × |
|---|---|---|---|---|---|---|
| step | 1e-7 | cg | 0.930 ± 0.012 | 1.00 | 8.038 ± 0.011 | 1.00 |
| iter12_c3 | 1e-7 | cg | 0.788 ± 0.006 | 1.18 | 7.131 ± 0.009 | 1.13 |
| step | 1e-7 | rucg | 0.984 ± 0.016 | 0.95 | 7.737 ± 0.015 | 1.04 |
| iter12_c3 | 1e-7 | rucg | 0.769 ± 0.012 | 1.21 | 6.891 ± 0.016 | 1.17 |
| step | 1e-5 | cg | 0.703 ± 0.002 | 1.32 | 5.756 ± 0.001 | 1.40 |
| iter12_c3 | 1e-5 | cg | 0.621 ± 0.001 | 1.50 | 5.228 ± 0.002 | 1.54 |
| step | 1e-5 | rucg | 0.742 ± 0.012 | 1.25 | 5.516 ± 0.003 | 1.46 |
| iter12_c3 | 1e-5 | rucg | **0.595 ± 0.008** | **1.56** | **5.038 ± 0.001** | **1.60** |

The gains multiply to within 2-4%: kernel × tolerance predicts 1.56 at 8^4 and 1.57 at 16^4, against
1.50 and 1.54 measured; the kernel's share shrinks a little at 1e-5 (1.13× and 1.10× there) because
the work outside the CG loops stays. At 8^4 the kernel gains more under `rucg` (1.25-1.28×) than
under `cg`: the one-call iteration removes the host overhead that makes `rucg` with the default step
5% slower there, so with the kernel `rucg` is the faster solver at both volumes. Accept decisions
are identical in all cells (0 of 144 differ at 8^4, 0 of 64 at 16^4; acceptance 0.958 and 0.781);
the kernel against the default step at equal tolerance and solver changes dH by at most 5e-5
(8^4) and 1.5e-4 (16^4) under `cg`, 1.1e-6 and 4.6e-6 under `rucg`. The 8^4 times depend on the
node, because they are partly limited by the host: the default was 1.095 s and the kernel's gain
1.30× in job 66391352 (§8.4); 16^4 agrees to 2% (8.13 and 7.25 s there). Recommended: `--cg-kernel iter12_c3 --force-tol
1e-5 --solver rucg`. Reproduce: `job/debug_tests_fermions.sh -- bash job/debug_cg_kernels_fermions.sh
--sections trajectory --traj-lattices 8 16 --traj-rounds 3 2 --traj-repeats 3 2 --traj-variants
step:1e-7:cg iter12_c3:1e-7:cg ... iter12_c3:1e-5:rucg` (cells KERNEL:FORCE_TOL:SOLVER).

Note (12 December 2026): `--cg-kernel` and `--solver` are options of `main/main_hmc.py` only (at
`4e11b4a`). The SNF, REX (single-process and distributed), O-REX and PG drivers have neither, so
the recommendations of §8.6, §9.8 and this section apply to `main_hmc.py` runs.
