# Residual class: performance plan (branch `residual-opt`)

Goal (user, 23 Nov 2026): make the residual-class flow as fast as possible, both in the NEO-REX evaluation and in
the PG training, so that it can enter the 16^4 / 30^4 studies next to the smearing class.

## Starting point (main 424fdbb)
- PG training, 16^4, L_d = 3, 8 replicas, batch 64 (job 63232019, 2 Nov, old code): 68 s/epoch = sweep 6.1 s +
  loss 61.9 s, 49 GB peak, with `--pg-chunk-size 2 --pg-direction-batch 4` (larger chunks run out of memory).
  Smearing class on the same setup: 9.1 s/epoch (3.0 s loss), 3.9 s/epoch with `--fused-kernels`.
- NEO-REX evaluation, 16^4, K = 2 (job 63232684, 2 Nov, old code, 3-epoch field): swap step 5.3 s, i.e. ~2.6 s per
  protocol step (layer forward + inverse); launch bound (935k kernel launches in 5 steps), 31% of GPU time in zgemm.
  Smearing class with `--fused-kernels --cuda-graphs`: 0.53 s per whole step at K = 8.
- Baseline jobs on 424fdbb queued 23 Nov (worktree `neoqcd_resopt`, do not move it before they run):
  PG 65190169 (6 epochs, chunk 2, direction batch 4, `--fused-kernels`, profile epoch 4) and NEO-REX K = 8, h = 1
  65190170 (afterok, `--fused-kernels --cuda-graphs --protocol-box`, 12 steps, profile 3). The booster partition is
  in maintenance until 25 Nov 07:00 UK.

## What the branch changes
1. `src/neoqcd/fused_residual.py` (new): CUDA kernels (with CPU emulation, the fused.py build) for
   - the per-link map of a masked update: features z = Tr(S_k U)/3, weights w = lin + quad z, C = sum alpha_k S_k^dagger,
     U' = exp(iQ) U, and log|det J| on the 8-dim tangent space including the change of C with U (quadratic term),
     reusing the stout device functions of `fused_smearing.py`;
   - its fixed-point inverse, adaptive per link (stops at |X(U) U - U'| <= tol), with -log|det J| at the solution;
   - the 6 oriented staples of the moving links with the frozen-link convolution of `residual_n_pt = 1` and the
     masking of the moving links done on the fly from index tables (no whole-patch copies).
2. `ResidualNormalizingFlows` (smearing.py): with `use_fused_kernels` and no gradient recorded, a whole forward or
   inverse call runs through the kernels (`_fused_layer`): one copy of the patch per call, updates in place, masks
   planned once (no `nonzero` or host reads afterwards), the inverse residual recorded in `DeferredChecks` when a scope
   is active. The torch path is unchanged.
3. `main_pt_obc.py`: `--fused-kernels` turns the residual kernels on (and builds the library on rank 0 first);
   `--cuda-graphs --fused-kernels` captures the residual protocol layer (forward and inverse) like the smearing one.
4. `DefectResidualDrift` (cnf_adapters.py, the PG field): compact evaluation. Staples and convolution are gathered at
   the links of each class only (same index tables), the class coefficients gathered per link, and the divergence
   of a class is a forward derivative over its own links with tangents of their size (exact: the staples of a class
   never contain its links). Before, every class and every divergence term evaluated staples and convolution on the
   whole 6 x 9^3 patch, twice differentiated.

## Validation on the Mac (done, CPU emulation and torch)
- `test/test_fused_residual.py`: link by link against the torch step and Jacobian (map 2.5e-16, log J 6e-15, inverse
  1.4e-14, 12 and 6 features, with and without quad, up to |U' - U| ~ 0.36); whole NEO-REX residual layers (8^4,
  L_d = 2, class and shared, n_pt = 1, mask mod 4) forward 1e-16 / log J 2e-13, inverse 1e-14; staples kernel equal
  bit for bit to `_selected_staples` on all 16 masks (n_pt 0 and 1); grad mode stays torch; clang CUDA front end.
- `test/test_cnf_adapters.py`: the 22 existing field tests pass on the compact field (divergence equal to link-by-link
  derivatives, first-order agreement with the finite layer, gradients reach conv_eta), and the new
  CompactResidualDriftTests match the whole-patch evaluation: F 1e-14, div 1e-12 rel, xi 1e-13, every parameter
  gradient of the PG loss 1e-12 rel (shared/class x plaquettes/rectangles).

## Validation on Leonardo (done 26/11, debug queue, worktree `neoqcd_resopt_dev`; results below)
1. GPU unit tests: `job/debug_gpu_tests.sh test.test_fused_residual test.test_cnf_adapters test.test_fused_smearing`
   (includes the CUDA-graph replay of the residual layer against eager torch, and its timings).
2. PG 16^4 L_d = 3, same flags as baseline 65190169: the per-epoch pinn_by_rung / losses_by_rung must equal the
   baseline's to rounding (same seed, same fused sweep); then larger `--pg-chunk-size` / `--pg-direction-batch 8`
   for the time per epoch.
3. NEO-REX 16^4 K = 8, h = 1, the flags of baseline 65190170: time per step against it.
4. Physics, 8^4: NEO-REX residual class K = 2 on the 8^4 field `reports/pg_distributed_62453610` (production
   checkout), 500 steps, batch 64, whole-lattice protocol updates as the reference 62453612 (325bc4b): acceptance
   per pair and <W> within errors, Jarzynski per pair.

## Results (26/11, 16^4 L_d = 3, 8 replicas, h = 1, batch 64 unless stated)
- GPU tests: kernels equal torch on CUDA (map 2e-16, log J 1.6e-14, inverse 1e-14, staples 7e-16); graph replay
  equals eager torch. 8^4 layer, batch 16, graph: forward/inverse 4.2/5.6 ms (v1), 1.5/2.3 ms (v2), torch 196/295 ms.
- PG: the new code reproduces the baseline epoch by epoch to ~1e-16 (65289302 vs 65289251); loss 60 -> 24 s/epoch at
  chunk 2, 5.9 s at chunk 8 / 8 directions (16.7 GB); a 150-220 epoch training fits one 30-min debug job.
- NEO-REX K = 8: 15.9 s/step (old code) -> 0.61 (kernels v1) -> 0.52 (v2), smearing class 0.54. 8^4 physics against
  62453612: per-pair acceptance and work agree (3000 steps, all pairs within 1.7 sigma, Jarzynski |z| <= 1.7).
- Kernels v2: res_coop_kernel, 8 lanes per link (staples, Jacobian columns, map + LU) through shared memory, no
  register spills (was 255 registers, ~9.5 KB spills); staples kernel split into the convolution terms and the
  staples. A mask moves only ~1150 links at batch 64: one thread per link left the GPU idle.
- Optimal ladder from the PINN loss (main_cnf_rex.py --phase measure, optimal_ladder.py --metric pinn):
  Var_c(xi~), xi~ = dS/dc - div F + F.grad S = V xi, generalizes Var_c(S_D) to a protocol with transport. The ladder
  from the PG training's pinn_by_rung (8 rungs) equals a 16-coupling measurement with the frozen field to 0.007 in c:
  take it from the training. On its PINN ladder the residual equalizes the pair acceptances, the mean work drops by
  ~10%, the mean acceptance is unchanged, the round trip grows by 6-7% (high acceptance at the end links shortens the
  finite-n DEO round trip; the class loses 12-21% in round trip on its PINN ladder).
- The residual was poor at c = 0 (V Var(xi~) 6 against 0.013 for the smearing class, which solves the c = 0
  transport exactly: Haar crossing links, plaquettes are Laplacian eigenfunctions). Cause, in part: the frozen-link
  convolution weights eta were one c-independent set (trained 0.10-0.19), fixed by the high-variance rungs.
  --residual-eta-mode hyper gives eta from the hypernetwork per chain (kernel: ResStaplesArgs.eta_stride): c = 0
  6.9 -> 2.2, Lambda 8.93 -> 8.57, same cost. A floor ~2 at c = 0 remains for every residual variant (open).
- Final comparison, each method on its PINN ladder (residual hyper eta 65304696, smearing class 63254793), K = 4/8/16:
  acceptance .619/.708/.776 vs .531/.642/.728, work .501/.286/.166 vs .790/.436/.245 (ratio 1.58/1.52/1.48; the
  PINN prediction (Lambda_class/Lambda_res)^2 = 1.55), round trip 32.1/22.9/18.0 vs 42.8/28.6/21.2, s/step
  0.25 + 0.0325 K vs 0.28 + 0.032 K. At equal work the residual takes 23/26/30% less time than the class.

## Possible next steps (after the GPU numbers)
- If the PG loss is still the bottleneck: fused forward/backward of the residual generator for the path gradient
  (second derivatives), or CUDA graphs of the PG step.
- If the NEO-REX step is dominated by bookkeeping: gather/scatter of the moving links inside the kernels.

## Results 27/11 (16^4 L_d = 3, residual class with --residual-eta-mode hyper, 220 PG epochs)
- The residual class field reproduces the smearing class field exactly with lin[c, real staple k] = 3 rho_c and
  the imaginary, quadratic and convolution terms off (max |dF| 7e-18, same links moved): the residual's c = 0
  floor (V Var(xi~) ~2 against 0.013 for the smearing class) is a training effect, not a limit of the map.
- A larger hypernetwork (64 hidden units, 3 layers, 65349571) gives the same PINN at every rung and the same
  Lambda (8.568 against 8.568): the coefficients' dependence on c is not the limit either.
- --pg-rung-weight lambda (RungWeights: each rung weighs tau_r / sqrt(Var_r), the gradient of
  Lambda = int dc sqrt(Var) instead of sum_r Var_r; 65351451): c = 0 2.19 -> 0.59, Lambda 8.568 -> 8.471(39),
  the high-c rungs 1-2% worse. A small gain; the default stays uniform.
- Lambda comes mostly from c ~ 0.5-0.9, where only the form of the map can help (n_pt = 2, larger loops).
- Two frozen-link convolution points (--residual-n-pt 2, hyper eta, 65365796; DefectResidualDrift now evaluates any
  n_pt level by level, tests in test/test_cnf_adapters.py case "npt2"): Lambda 8.704(39) against 8.568(39). The
  rungs at c = 0.55-0.88 drop 2-6% (1-2 sigma each), c = 0 and 0.23 get worse (V Var 7.6 and 12.3 against 2.2 and
  9.1). No gain; the finite layer would also lose the fused kernel (n_pt <= 1). Dropped.
- Status: envelope, class eta, rung weights, a larger hypernetwork and n_pt = 2 all leave the c ~ 0.7 rungs where
  they are. Open question: is the bottleneck the missing dependence of the coefficients on the local environment
  (the residual's coefficients depend on c and on the defect class only), or intrinsic to a local one-layer
  transport? Diagnostic proposed: a clover-chair field with the defect geometry (class one-hot, the exact defect
  score as a basis vector, as clover_kernel in multiSU2 does with the blocking kernel), PG only.

## multiSU2 networks on the defect (27/11)
- `defect-clover-chair --clover-defect-features` (clover_defect): the clover-chair CNF plus, per transformed link,
  the action-force staple sum_k c^n_k S_k and the dS/dc-score staple sum_k n_k c^(n_k-1) S_k (n_k = defect links in
  plaquette k; tested equal to the exact Lie derivatives of DefectLocalAction and of dS/dc) and the context (defect
  class of each Wilson staple, c^n_k, d/dc). 16^4 L_d=3 PG: 31.7 s/epoch at 2 directions per JVP (8 directions:
  OOM), unstable at lr 1e-3 (PINN 0.4-0.6 at epoch 2). Set aside.
- `defect-clover-frame` (multiSU2 clover_kernel_frame_stem for SU(3)): CloverFrameLinkDrift + DefectCloverFrameDrift
  in src/neoqcd/cnf.py. Context network and L-CNN stem (FrameStemLayer: products of staples and leaves at n, n + mu)
  outside the divergence derivatives, a small head on the learned frame W_c = U_l M_c inside; defect staples and
  context as clover_defect. Loops gathered at the transformed links only (_gathered_loops: 74 -> 4.1 s/epoch).
  Tests: test/test_cnf.py DefectCloverFrameTests (exact divergence link by link, gauge covariance, zero init,
  gathered = whole-patch loops, PG gradients, checkpoint).
- Frame PG 65372878 (220 epochs, lr 1e-3 cosine -> 1e-5, hidden 64, depth 2, frame 12, leaf 4, stem 16 x 2 layers;
  4.1 s/epoch, 39 GB): V Var 8.7/14.6/36.9/85.3/181/223/132/73 against the residual 2.2/9.1/37.7/108/227/262/172/93;
  Lambda 8.179(36) against 8.568(39) (-4.5%). The first architecture that moves the bottleneck: -15..-23% at c >= 0.55,
  worse at c < 0.4. With the residual's c < 0.4 it would be ~7.85 (W -19%). Plateau from epoch ~120.
- Next: NEO-REX cost. The CNF layer cannot use --protocol-box (main_pt_obc raises), which the residual runs use.
- Frame ablations (stem 0, 220 epochs each): A1 all loops + environment 65374604 Lambda 8.311(43); A2 Wilson + defect
  staples only 65374605 10.107(41); A3 all loops, context = direction + defect class + c, no leaves 65374606
  8.429(43). V Var at c = .55/.67/.77/.88/1: residual 108/227/262/172/93, A3 103/217/260/153/82, A1 98/204/243/145/76,
  frame 85/181/223/132/73, A2 153/291/334/225/127. Reach is essential (A2 ~ residual n_pt 0, 10.45) and the residual
  has it through the convolution; the rest of the gap (-4.5%) splits into ~1.5% each: loops as own channels (A3 vs
  residual, mostly c = .88-1), environment-dependent coefficients (A1 vs A3), learned products (frame vs A1).
- Frame in NEO-REX (CNFProtocolLayer.set_frame: --protocol-box allowed for defect CNFs, test equal to the lattice
  step): 65384373, K = 4, 40 steps, CF4 1 step: acceptance .648, W .432(7) vs residual .619/.501 (-14% work) at
  25.4 s/step vs .38: 67x the cost. Not a layer; a guide for the residual.
- New class for the experiments (the reference residual untouched): defect-loop-residual (src/neoqcd/loop_residual.py,
  DefectLoopResidualDrift, PG field): the residual's masked stout generator with rectangles and chairs as staples of
  their own (frozen: the class's links zeroed) and per-link coefficients from an MLP of c and the defect geometry
  (--loop-context defect) or also the frozen environment (env). Tests test/test_loop_residual.py.
- defect-loop-residual, first form (coefficients of every staple from a per-link MLP of c and the geometry): trains
  far worse than the residual's class tables: Wilson only 65387742 Lambda 11.98 (residual n_pt 0: 10.45), all loops
  10.15 (loop scale 0.1; lr 1e-2 and scale 1 blew up, 65385058/59; lr 1e-3 10.11/10.63, 65386288/90). The
  residual's coefficient per (defect class of the staple, feature), shared by every link, is an inductive bias to keep.
- defect-loop-residual, second form (28/11): Wilson coefficients from class tables exactly as the residual class mode
  (test: same field as DefectResidualDrift n_pt 0 for the same tables), rectangles and chairs with linear
  coefficients per (loop, defect links on it 0/1/2+), env as a factor (1 + MLP(frozen invariants)) per Wilson
  feature, loops Re/Im and quadratic term. lr 1e-2, loop scale 0.1, 220 epochs:
  all loops 65397448 Lambda 9.093(37), V Var 2.5/9.8/47.3/125/254/288/186/101 (6.9 s/epoch);
  all loops + env 65397449 Lambda 8.878(37), 1.7/9.5/44.3/122/244/277/180/97 (8.2 s/epoch).
  Against residual n_pt 0 (10.45) direct loops give -13%, the environment -2.4% more; the residual's n_pt = 1
  convolution (8.568: 108/227/262/172/93) still does better than direct loops with shared coefficients: the class
  coefficients acting on the convolved (dressed) Wilson staples are what the direct loops lack.
- Next (proposed): the convolution inside defect-loop-residual, so that with loops and env off it is the reference
  residual, then residual + env and residual + env + loops.
- defect-env-residual (src/neoqcd/env_residual.py: DefectResidualDrift with the factor (1 + m(frozen environment))
  on its coefficients, m = 0 at start = the reference residual, test bitwise): 65420801, 220 epochs, 6.9 s/epoch:
  V Var 1.85/8.58/38.0/108.6/225.4/259.1/167.1/88.0, Lambda 8.492(38) against 8.568(39) (-0.9%, ~1.4 sigma): the
  bottleneck does not move; the environment helps only at the ends.

## Conclusion 28/11
The reference residual (class mode, n_pt 1, hyper eta; memory "residual-reference-network") stays. Its frozen-link
convolution already holds the large ingredient (reach, -18% in Lambda); environment, loops as own channels and learned
products are worth ~1% each on top of it (the frame-stem CNF gets -4.5% from all of them together, at 67x the cost
per NEO-REX step). Architecture exploration closed. The experimental code (envelope, class eta, n_pt >= 2 in the
compact field, clover_defect, defect-clover-frame, defect-loop-residual, defect-env-residual) is not on main: it stays
in the Mac working tree and in plan/residual_experiments_2026-11-28.patch (untracked).
