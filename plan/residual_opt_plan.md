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

## Validation on Leonardo (to do, debug queue, worktree `neoqcd_resopt_dev`)
1. GPU unit tests: `job/debug_gpu_tests.sh test.test_fused_residual test.test_cnf_adapters test.test_fused_smearing`
   (includes the CUDA-graph replay of the residual layer against eager torch, and its timings).
2. PG 16^4 L_d = 3, same flags as baseline 65190169: the per-epoch pinn_by_rung / losses_by_rung must equal the
   baseline's to rounding (same seed, same fused sweep); then larger `--pg-chunk-size` / `--pg-direction-batch 8`
   for the time per epoch.
3. NEO-REX 16^4 K = 8, h = 1, the flags of baseline 65190170: time per step against it.
4. Physics, 8^4: NEO-REX residual class K = 2 on the 8^4 field `reports/pg_distributed_62453610` (production
   checkout), 500 steps, batch 64, whole-lattice protocol updates as the reference 62453612 (325bc4b): acceptance
   per pair and <W> within errors, Jarzynski per pair.

## Possible next steps (after the GPU numbers)
- If the PG loss is still the bottleneck: fused forward/backward of the residual generator for the path gradient
  (second derivatives), or CUDA graphs of the PG step.
- If the NEO-REX step is dominated by bookkeeping: gather/scatter of the moving links inside the kernels.
