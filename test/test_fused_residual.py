"""The fused residual step (neoqcd.fused_residual) against the torch path of smearing.ResidualNormalizingFlows.

On the CPU the kernels run as their emulation (the same source built with the host C++ compiler); on CUDA the same
comparisons run on the GPU.
- LinkTest: links with random oriented staples, coefficients per class (some staples without a class), 12 and 6
  features, with and without the quadratic term: the step (U', log|det J|) against ResidualNormalizingFlows._generator
  and _local_tangent_jacobian, and the inverse against sun.invert_left_update with the same generator;
- LayerTest: the NEO-REX residual layer as main_pt_obc.py builds it (8^4, L_d = 2, residual class mode, n_pt = 1,
  mask mod 4, quadratic and imaginary features) with its hypernetwork perturbed, forward and inverse with
  use_fused_kernels on (emulation) and off: maps, log J per configuration, inverse(forward) = identity; grad mode
  with an input that requires grad stays torch.
- CudaBenchmark (GPU only): the times of the kernels per call at the size of one mask of the 16^4, L_d = 3 layer
  (batch 64, 18 links) and at 343 links; at 18 links the eager calls are bound by their Python overhead (~50 us).
The deviations are printed.
"""

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

import neoqcd.fused_residual as fr
import neoqcd.sun_utils as sun
from neoqcd.flow import FlowPars
from neoqcd.smearing import RESIDUAL_INVERSE_MAX_ITER, ResidualNormalizingFlows, generate_dexpQ_dQ
from neoqcd.utils import Defect, create_mask

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("main_pt_obc_fused_residual", ROOT / "main" / "main_pt_obc.py")
PT_OBC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PT_OBC)

CUDA = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda"] if CUDA else [])
TOL_LINK = 1e-13
TOL_LOGDET = 1e-12
TOL_LAYER = 1e-12


def _cpu_backend_or_skip():
    ok, why = fr.backend_status("cpu")
    if not ok:
        raise unittest.SkipTest(f"no CPU build of the residual kernels: {why}")


def _report(text):
    print(f"\n  {text}", end=" ", flush=True)


def _layer(include_imag=True, quadratic=True):
    # A ResidualNormalizingFlows whose _generator and _local_tangent_jacobian serve as the torch reference
    pars = FlowPars(D=4, T=4, L=4, N=3, mask=create_mask(4, 4, 4), protocol=[6.0], batch_size=1,
                    device=torch.device("cpu"), hyper_time_embedding_dim=8, hyper_hidden_dim=12, hyper_depth=1,
                    residual_include_imag=include_imag, residual_quadratic=quadratic, residual_coeff_init=1e-3)
    return ResidualNormalizingFlows(pars)


def _inputs(B, n, ncls, nfeat, scale, quad_scale, seed, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    U = sun.SUN_haar((B, n, 3), dtype=torch.cdouble, generator=g)
    # staples: products of three SU(3) matrices, as plaquette staples
    staples = sun.SUN_haar((B, 6, n, 3), dtype=torch.cdouble, generator=g)
    lin = scale * torch.randn(B, ncls, nfeat, generator=g, dtype=torch.double)
    quad = quad_scale * torch.randn(B, ncls, nfeat, nfeat, generator=g, dtype=torch.double)
    quad = 0.5 * (quad + quad.transpose(-1, -2))
    cls = torch.randint(-1, ncls, (n, 6), generator=g).to(torch.int32)
    delta = 0.5 + torch.rand(B, generator=g, dtype=torch.double)
    return tuple(x.to(device) for x in (U, staples, lin, quad, delta, cls))


def _site_coefficients(lin, quad, cls, nfeat):
    # per-staple coefficients (B, F, n), (B, F, F, n) as ResidualNormalizingFlows._site_coefficients gives them
    B, n = lin.shape[0], cls.shape[0]
    feat_cls = cls.long().repeat(1, nfeat // 6)  # (n, F): class of the staple of each feature
    valid = feat_cls >= 0
    idx = feat_cls.clamp(min=0)
    f = torch.arange(nfeat)
    lin_site = lin[:, idx, f.view(1, -1).expand(n, -1)] * valid  # (B, n, F)
    quad_site = quad[:, idx, f.view(1, -1).expand(n, -1)] * valid[..., None]  # (B, n, F, F)
    return lin_site.permute(0, 2, 1), quad_site.permute(0, 2, 3, 1)


def _torch_step(layer, U, staples, lin_site, quad_site, delta):
    C, expQ, terms = layer._generator(staples, U, lin_site, quad_site, delta)
    U_out = sun.SUN_mul(expQ, U)
    jac = layer._local_tangent_jacobian(staples, U, C, generate_dexpQ_dQ(*terms), expQ, U_out, quad_site, delta)
    return U_out, torch.log(torch.clamp(torch.linalg.det(jac).abs(), min=1e-12))


class LinkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _cpu_backend_or_skip()

    def setUp(self):
        self._grad = torch.is_grad_enabled()
        torch.set_grad_enabled(False)

    def tearDown(self):
        torch.set_grad_enabled(self._grad)

    def _cases(self):
        # (name, nfeat, quadratic, lin scale, quad scale)
        return (
            ("12 features, small", 12, True, 1e-3, 1e-3),
            ("12 features, rho ~0.05", 12, True, 0.05, 0.05),
            ("12 features, rho ~0.3", 12, True, 0.3, 0.2),
            ("12 features, linear only", 12, False, 0.1, 0.0),
            ("6 features", 6, True, 0.1, 0.1),
        )

    def test_step_link_by_link(self):
        for name, nfeat, quadratic, scale, qscale in self._cases():
            with self.subTest(case=name):
                layer = _layer(include_imag=nfeat == 12, quadratic=quadratic)
                U, staples, lin, quad, delta, cls = _inputs(3, 40, 4, nfeat, scale, qscale, seed=11)
                if not quadratic:
                    quad = torch.zeros_like(quad)
                lin_site, quad_site = _site_coefficients(lin, quad, cls, nfeat)
                U0, ld0 = _torch_step(layer, U, staples, lin_site, quad_site, delta)
                U1, ld1 = fr.residual_links(U, staples, lin, quad if quadratic else None, delta, cls)
                dU = (U1 - U0).abs().max().item()
                dld = (ld1 - ld0).abs().max().item()
                moved = (U0 - U).abs().max().item()
                _report(f"{name}: |U' - U| {moved:.2g}, |log J| <= {ld0.abs().max().item():.2g}: "
                        f"map {dU:.1e}, log J {dld:.1e}")
                self.assertGreater(moved, 1e-6)
                self.assertLessEqual(dU, TOL_LINK)
                self.assertLessEqual(dld, TOL_LOGDET)
                # without the Jacobian: the same map
                U2, none = fr.residual_links(U, staples, lin, quad if quadratic else None, delta, cls, jacobian=False)
                self.assertIsNone(none)
                self.assertEqual((U2 - U1).abs().max().item(), 0.0)

    def test_inverse_link_by_link(self):
        for name, nfeat, quadratic, scale, qscale in self._cases()[:4]:
            with self.subTest(case=name):
                layer = _layer(include_imag=nfeat == 12, quadratic=quadratic)
                U, staples, lin, quad, delta, cls = _inputs(3, 40, 4, nfeat, scale, qscale, seed=12)
                if not quadratic:
                    quad = torch.zeros_like(quad)
                lin_site, quad_site = _site_coefficients(lin, quad, cls, nfeat)
                Up, ld_fwd = _torch_step(layer, U, staples, lin_site, quad_site, delta)
                Ui, ldi, residual, its = fr.residual_links_inverse(Up, staples, lin, quad if quadratic else None,
                                                                   delta, cls, tol=1e-14, max_iter=200)
                ref, ref_its, ref_res = sun.invert_left_update(
                    lambda value: layer._generator(staples, value, lin_site, quad_site, delta)[1], Up,
                    tol=1e-14, max_iter=200, check_every=1)
                back = (Ui - U).abs().max().item()
                dref = (Ui - ref).abs().max().item()
                dld = (ldi + ld_fwd).abs().max().item()
                _report(f"{name}: inverse - U {back:.1e}, - torch fixed point {dref:.1e} (torch {ref_its} "
                        f"iterations, kernel <= {int(its.max())}), log J of the inverse + forward {dld:.1e}, "
                        f"residual <= {residual.max().item():.1e}")
                self.assertLessEqual(residual.max().item(), 1e-14)
                self.assertLessEqual(back, 1e-13)
                self.assertLessEqual(dref, 1e-13)
                self.assertLessEqual(dld, 1e-11)

    def test_inverse_reports_non_convergence(self):
        layer = _layer()
        U, staples, lin, quad, delta, cls = _inputs(2, 16, 3, 12, 0.3, 0.2, seed=13)
        lin_site, quad_site = _site_coefficients(lin, quad, cls, 12)
        Up, _ = _torch_step(layer, U, staples, lin_site, quad_site, delta)
        _, _, residual, its = fr.residual_links_inverse(Up, staples, lin, quad, delta, cls, tol=1e-14, max_iter=1)
        self.assertGreater(residual.max().item(), 1e-14)
        self.assertEqual(int(its.max()), 1)

    def test_inverse_slow_links_within_cap(self):
        # Links whose fixed point contracts slowly (a large step, as one TREX layer over a whole link of the
        # ladder: phase-C trex-res_n6) need more than the former cap of 100 iterations; within
        # RESIDUAL_INVERSE_MAX_ITER they reach the tolerance and give the link back. At these random steps the map
        # can also have a second preimage, which the fixed point may find: a valid preimage of U', not U.
        # Reported, not asserted: it is a property of the map, not of the cap.
        layer = _layer()
        slow_back = 0
        for seed, (scale, qscale) in enumerate(((0.4, 0.27), (0.5, 0.33), (0.6, 0.4))):
            U, staples, lin, quad, delta, cls = _inputs(4, 64, 4, 12, scale, qscale, seed=30 + seed)
            lin_site, quad_site = _site_coefficients(lin, quad, cls, 12)
            Up, _ = _torch_step(layer, U, staples, lin_site, quad_site, delta)
            Ui, _, residual, its = fr.residual_links_inverse(Up, staples, lin, quad, delta, cls, tol=1e-12,
                                                             max_iter=RESIDUAL_INVERSE_MAX_ITER)
            converged = residual <= 1e-12
            back = (Ui - U).abs().amax(dim=(-1, -2))
            again = (_torch_step(layer, Ui, staples, lin_site, quad_site, delta)[0] - Up).abs().amax(dim=(-1, -2))
            slow = (its > 100) & converged
            slow_back += int((slow & (back <= 1e-10)).sum())
            _report(f"scale {scale}: {int(slow.sum())} of {its.numel()} links converge after more than 100 "
                    f"iterations (at most {int(its[converged].max())}), {int((~converged).sum())} not within "
                    f"{RESIDUAL_INVERSE_MAX_ITER}; slow links giving U back {int((slow & (back <= 1e-10)).sum())}, "
                    f"converged links at another preimage {int((converged & (back > 1e-6)).sum())}, "
                    f"|step(inverse) - U'| <= {again[converged].max().item():.1e}")
            self.assertLessEqual(again[converged].max().item(), 1e-11)
            self.assertLessEqual(back[converged & (back <= 1e-6)].max().item(), 1e-10)
        self.assertGreater(slow_back, 0)


def _neorex_residual_layer(perturbation, seed=0, mode="class", device="cpu", batch=2, eta_mode="static"):
    # The NEO-REX residual layer as main_pt_obc.py builds it for job/debug_neorex_eval.sh METHODS=residual
    flags = ("--cpu --algorithm neorex --D 4 --T 8 --L 8 --N 3 --beta 6 --defect-size 2 --time-slice 4 "
             f"--space-slice 3 --parameter-min 0 --parameter-max 1 --batch-size {batch} --nf-layer-type residual "
             "--hyper-hidden-dim 16 --hyper-depth 2 --residual-n-pt 1 --residual-mask-mod 4 "
             f"--residual-mode {mode} --residual-eta-mode {eta_mode} --residual-quadratic --residual-include-imag "
             "--residual-coeff-max 0").split()
    with mock.patch.object(sys, "argv", ["main_pt_obc", *flags]):
        args = PT_OBC.parse_args()
    defect = Defect(args.D, args.T, args.L, args.defect_size, args.time_slice, args.space_slice)
    pars = PT_OBC._build_neorex_flow_pars(args, torch.device(device), create_mask(args.D, args.T, args.L).to(device),
                                          defect)
    torch.manual_seed(seed)
    layer = PT_OBC.ResidualDefectSNFProtocolLayer(pars).to(device)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in layer.parameters():
            # drawn on the CPU (the same numbers on every device), then moved to the parameter's
            parameter.add_(perturbation * torch.randn(parameter.shape, generator=g, dtype=parameter.dtype).to(parameter.device))
    return layer


def _smooth_links(shape, spread, seed):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(*shape, 3, 3, dtype=torch.cdouble, generator=g)
    H = 0.5 * (A + A.conj().transpose(-1, -2))
    H = H - torch.diagonal(H, dim1=-2, dim2=-1).mean(-1)[..., None, None] * torch.eye(3, dtype=torch.cdouble)
    return torch.linalg.matrix_exp(1j * spread * H)


def _fused(residual, on=True):
    residual.use_fused_kernels = on
    residual.fused_emulate = on
    residual.fused_strict = on


class LayerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _cpu_backend_or_skip()

    def setUp(self):
        self.bc = torch.tensor([0.2, 0.7], dtype=torch.double)
        self.delta = torch.tensor([0.25, -0.25], dtype=torch.double)

    def _compare(self, layer, x, name):
        residual = layer.layer
        with torch.no_grad():
            _fused(residual, False)
            y0, ld0 = layer(x, self.bc, self.delta)
            # the inverse is a fixed point to the tolerance: compared at 1e-14, so that the stopping rules (torch:
            # every 4 iterations, the kernel: every iteration) do not show
            xi0, ldi0 = layer.inverse(y0, self.bc, self.delta, tol=1e-14)
            self.assertIsNone(residual.fused_used)
            _fused(residual, True)
            y1, ld1 = layer(x, self.bc, self.delta)
            self.assertEqual(residual.fused_used, "cpu")
            xi1, ldi1 = layer.inverse(y0, self.bc, self.delta, tol=1e-14)
            self.assertEqual(residual.fused_used, "cpu")
            iterations = residual.last_inverse_stats["iterations"]
            _fused(residual, False)
        moved = (y0 - x).abs().max().item()
        dy, dld = (y1 - y0).abs().max().item(), (ld1 - ld0).abs().max().item()
        dxi, dldi = (xi1 - xi0).abs().max().item(), (ldi1 - ldi0).abs().max().item()
        back = (xi1 - x).abs().max().item()
        _report(f"{name}: |y - x| {moved:.2g}, log J [{', '.join(f'{v:.3g}' for v in ld0.tolist())}]: forward map "
                f"{dy:.1e}, log J {dld:.1e}; inverse map {dxi:.1e}, log J {dldi:.1e}; inverse(forward) - 1 "
                f"{back:.1e}; kernel inverse iterations <= {max(iterations)}")
        self.assertGreater(moved, 1e-6)
        for what, d in (("forward map", dy), ("forward log J", dld), ("inverse map", dxi), ("inverse log J", dldi)):
            self.assertLessEqual(d, TOL_LAYER, f"{name}: {what} deviates by {d:.2e}")
        self.assertLessEqual(back, 1e-13)

    def test_neorex_residual_layer(self):
        for perturbation in (1e-3, 1e-2, 5e-2):
            for config in ("haar", "smooth"):
                with self.subTest(perturbation=perturbation, config=config):
                    layer = _neorex_residual_layer(perturbation, seed=1)
                    self.assertEqual(layer.layer.mode, "class")
                    if config == "haar":
                        x = sun.SUN_haar((2, 4, 8, 8, 8, 8, 3), dtype=torch.cdouble,
                                         generator=torch.Generator().manual_seed(2))
                    else:
                        x = _smooth_links((2, 4, 8, 8, 8, 8), 0.3, seed=2)
                    self._compare(layer, x, f"NEO-REX residual class layer, perturbation {perturbation:g}, {config}")

    def test_eta_from_the_hypernetwork(self):
        # residual_eta_mode hyper: the convolution weights depend on the parameter, one set per chain
        layer = _neorex_residual_layer(5e-2, seed=1, eta_mode="hyper")
        self.assertFalse(hasattr(layer.layer, "conv_eta"))
        x = _smooth_links((2, 4, 8, 8, 8, 8), 0.3, seed=2)
        eta = layer.layer._coefficients(self.bc, self.delta, 2, torch.double, "cpu", with_eta=True)[3]
        self.assertGreater((eta[0] - eta[1]).abs().max().item(), 1e-3)
        self._compare(layer, x, "NEO-REX residual class layer, hyper eta, perturbation 0.05, smooth")

    def test_hyper_eta_starts_as_the_static_one(self):
        # untrained, the hypernetwork gives every chain the static initial weights: the same map
        static, hyper = (_neorex_residual_layer(0.0, seed=1, eta_mode=m) for m in ("static", "hyper"))
        x = _smooth_links((2, 4, 8, 8, 8, 8), 0.3, seed=2)
        with torch.no_grad():
            ys, lds = static(x, self.bc, self.delta)
            yh, ldh = hyper(x, self.bc, self.delta)
        self.assertGreater((ys - x).abs().max().item(), 1e-6)
        self.assertLess((ys - yh).abs().max().item(), 1e-15)
        self.assertLess((lds - ldh).abs().max().item(), 1e-13)

    def test_shared_mode(self):
        layer = _neorex_residual_layer(1e-2, seed=3, mode="shared")
        x = _smooth_links((2, 4, 8, 8, 8, 8), 0.3, seed=4)
        self._compare(layer, x, "NEO-REX residual shared layer, perturbation 0.01, smooth")

    def test_grad_stays_torch(self):
        layer = _neorex_residual_layer(1e-2, seed=1)
        residual = layer.layer
        x = _smooth_links((2, 4, 8, 8, 8, 8), 0.3, seed=2)
        _fused(residual, True)
        try:
            with torch.enable_grad():
                y, ld = layer(x, self.bc, self.delta)  # the hypernetwork's parameters require grad
            self.assertEqual(residual.fused_used, "torch")
            self.assertTrue(ld.requires_grad)
        finally:
            _fused(residual, False)


class StaplesTest(unittest.TestCase):
    """fused_residual.residual_staples against ResidualNormalizingFlows._selected_staples on every mask of the
    NEO-REX residual layer (8^4, L_d = 2, mask mod 4), with the convolution of n_pt = 1 (eta perturbed) and
    without it (n_pt = 0)."""

    @classmethod
    def setUpClass(cls):
        _cpu_backend_or_skip()

    def test_staples_of_every_mask(self):
        layer = _neorex_residual_layer(1e-2, seed=5)
        residual = layer.layer
        with torch.no_grad():
            residual.conv_eta.add_(0.05 * torch.randn(residual.conv_eta.shape, dtype=torch.double,
                                                      generator=torch.Generator().manual_seed(6)))
        x = _smooth_links((2, 4, 8, 8, 8, 8), 0.3, seed=7)
        small = layer.flow_pars.defect.cut_defect(x, buffer=layer.flow_pars.patch_buffer).contiguous()
        mask = residual._runtime_mask(layer.flow_pars.small_mask[-1], small, periodic=False)
        dmask = layer.flow_pars.smeared_defect_mask[-1]
        lattice = tuple(small.shape[2:6])
        V = 1
        for size in lattice:
            V *= size
        tables = fr.link_tables(lattice, small.device)
        worst = {0: 0.0, 1: 0.0}
        masks = 0
        with torch.no_grad():
            for mu in range(4):
                for eo in range(residual.mask_mod):
                    current = residual._active_mask(mask[eo + mu * residual.mask_mod, :] * dmask)
                    sites = torch.nonzero(current[0, mu, ..., 0, 0].flatten()).squeeze(1)
                    if sites.numel() == 0:
                        continue
                    masks += 1
                    links = (mu * V + sites).to(torch.int32)
                    moving = (current[0, :, ..., 0, 0].flatten() != 0).to(torch.uint8)
                    for step_point, n_pt in ((0, 1), (0, 0)):
                        if n_pt:
                            ref = residual._selected_staples(small, mu, step_point, current, sites)
                            got = fr.residual_staples(small.flatten(1, 5), links, tables, moving,
                                                      residual.conv_eta[step_point, 0].clone())
                        else:
                            saved, residual.n_pt = residual.n_pt, 0
                            try:
                                ref = residual._selected_staples(small, mu, step_point, current, sites)
                            finally:
                                residual.n_pt = saved
                            got = fr.residual_staples(small.flatten(1, 5), links, tables)
                        worst[n_pt] = max(worst[n_pt], (got - ref).abs().max().item())
                    # one set of weights per chain (residual_eta_mode hyper)
                    eta = 0.1 * torch.randn((2, 1, 1, 4, 3), dtype=torch.double, generator=torch.Generator().manual_seed(mu))
                    saved, residual.eta_mode = residual.eta_mode, "hyper"
                    try:
                        ref = residual._selected_staples(small, mu, 0, current, sites, eta=eta)
                    finally:
                        residual.eta_mode = saved
                    got = fr.residual_staples(small.flatten(1, 5), links, tables, moving, eta[:, 0, 0].contiguous())
                    worst["chain"] = max(worst.get("chain", 0.0), (got - ref).abs().max().item())
        _report(f"staples of {masks} masks: n_pt = 1 {worst[1]:.1e}, n_pt = 0 {worst[0]:.1e}, "
                f"eta per chain {worst['chain']:.1e}")
        self.assertLessEqual(worst["chain"], 1e-14)
        self.assertGreater(masks, 0)
        for n_pt in (0, 1):
            self.assertLessEqual(worst[n_pt], 1e-14)

    def test_layer_uses_the_staples_kernel(self):
        layer = _neorex_residual_layer(1e-2, seed=1)
        residual = layer.layer
        x = _smooth_links((2, 4, 8, 8, 8, 8), 0.3, seed=2)
        _fused(residual, True)
        try:
            with torch.no_grad():
                layer(x, torch.tensor([0.2, 0.7], dtype=torch.double), torch.tensor([0.25, 0.25], dtype=torch.double))
        finally:
            _fused(residual, False)
        plans = [plan for plan in residual._fused_plans.values() if plan]
        self.assertTrue(plans)
        self.assertTrue(all(plan[3][0] == "kernel" for plan in plans))
        # a second call finds its plans: no new entries, so no host reads (CUDA graph captures need that)
        counts = (len(residual._fused_plans), len(residual._fused_layer_plans))
        _fused(residual, True)
        try:
            with torch.no_grad():
                layer(x, torch.tensor([0.3, 0.6], dtype=torch.double), torch.tensor([0.25, 0.25], dtype=torch.double))
                layer.inverse(x, torch.tensor([0.3, 0.6], dtype=torch.double), torch.tensor([0.25, 0.25], dtype=torch.double))
        finally:
            _fused(residual, False)
        self.assertEqual((len(residual._fused_plans), len(residual._fused_layer_plans)), counts)


class CudaKernelTest(unittest.TestCase):
    """The CUDA builds of the three kernels (the other tests run the CPU emulation) against the torch reference on
    the CPU: the step and its log J, the inverse, the staples of every mask (GPU only)."""

    @classmethod
    def setUpClass(cls):
        if not CUDA:
            raise unittest.SkipTest("no CUDA")
        ok, why = fr.backend_status("cuda")
        if not ok:
            raise unittest.SkipTest(f"no CUDA build of the residual kernels: {why}")

    def setUp(self):
        self._grad = torch.is_grad_enabled()
        torch.set_grad_enabled(False)

    def tearDown(self):
        torch.set_grad_enabled(self._grad)

    def test_step_and_inverse(self):
        for name, nfeat, quadratic, scale, qscale in LinkTest._cases(None):
            with self.subTest(case=name):
                layer = _layer(include_imag=nfeat == 12, quadratic=quadratic)
                U, staples, lin, quad, delta, cls = _inputs(3, 40, 4, nfeat, scale, qscale, seed=21)
                if not quadratic:
                    quad = torch.zeros_like(quad)
                lin_site, quad_site = _site_coefficients(lin, quad, cls, nfeat)
                U0, ld0 = _torch_step(layer, U, staples, lin_site, quad_site, delta)
                q = quad.cuda() if quadratic else None
                U1, ld1 = fr.residual_links(U.cuda(), staples.cuda(), lin.cuda(), q, delta.cuda(), cls.cuda())
                Ui, ldi, residual, its = fr.residual_links_inverse(U0.cuda(), staples.cuda(), lin.cuda(), q,
                                                                   delta.cuda(), cls.cuda(), tol=1e-14, max_iter=200)
                dU, dld = (U1.cpu() - U0).abs().max().item(), (ld1.cpu() - ld0).abs().max().item()
                back, dldi = (Ui.cpu() - U).abs().max().item(), (ldi.cpu() + ld0).abs().max().item()
                _report(f"CUDA {name}: map {dU:.1e}, log J {dld:.1e}; inverse - U {back:.1e}, log J {dldi:.1e}, "
                        f"iterations <= {int(its.max())}")
                self.assertLessEqual(dU, TOL_LINK)
                self.assertLessEqual(dld, TOL_LOGDET)
                self.assertLessEqual(residual.max().item(), 1e-14)
                self.assertLessEqual(back, 1e-13)
                self.assertLessEqual(dldi, 1e-11)

    def test_staples(self):
        layer = _neorex_residual_layer(1e-2, seed=5)
        residual = layer.layer
        with torch.no_grad():
            residual.conv_eta.add_(0.05 * torch.randn(residual.conv_eta.shape, dtype=torch.double,
                                                      generator=torch.Generator().manual_seed(6)))
        x = _smooth_links((2, 4, 8, 8, 8, 8), 0.3, seed=7)
        small = layer.flow_pars.defect.cut_defect(x, buffer=layer.flow_pars.patch_buffer).contiguous()
        mask = residual._runtime_mask(layer.flow_pars.small_mask[-1], small, periodic=False)
        dmask = layer.flow_pars.smeared_defect_mask[-1]
        lattice = tuple(small.shape[2:6])
        V = 1
        for size in lattice:
            V *= size
        tables = fr.link_tables(lattice, torch.device("cuda"))
        worst = 0.0
        for mu in range(4):
            for eo in range(residual.mask_mod):
                current = residual._active_mask(mask[eo + mu * residual.mask_mod, :] * dmask)
                sites = torch.nonzero(current[0, mu, ..., 0, 0].flatten()).squeeze(1)
                if sites.numel() == 0:
                    continue
                ref = residual._selected_staples(small, mu, 0, current, sites)
                got = fr.residual_staples(small.flatten(1, 5).cuda(), (mu * V + sites).to(torch.int32).cuda(),
                                          tables, (current[0, :, ..., 0, 0].flatten() != 0).to(torch.uint8).cuda(),
                                          residual.conv_eta[0, 0].clone().cuda())
                worst = max(worst, (got.cpu() - ref).abs().max().item())
        _report(f"CUDA staples: {worst:.1e}")
        self.assertLessEqual(worst, 1e-14)


class CudaGraph(unittest.TestCase):
    """main_pt_obc --cuda-graphs --fused-kernels: the residual layer captured with the kernel launches inside,
    replayed against the eager torch layer; the times of the eager torch, eager fused and captured fused forward
    and inverse are printed (GPU only)."""

    @staticmethod
    def _timed(fn, repeats=10):
        import time
        fn()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(repeats):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - start) / repeats * 1e3

    def test_captured_layer_with_the_kernels_matches_eager_torch(self):
        if not CUDA:
            self.skipTest("no CUDA")
        ok, why = fr.backend_status("cuda")
        if not ok:
            self.skipTest(f"no CUDA build of the residual kernels: {why}")
        device = torch.device("cuda")
        eager = _neorex_residual_layer(2e-2, seed=1, device="cuda", batch=16)
        graphed = _neorex_residual_layer(0.0, seed=1, device="cuda", batch=16)
        fused_eager = _neorex_residual_layer(0.0, seed=1, device="cuda", batch=16)
        graphed.load_state_dict(eager.state_dict())
        fused_eager.load_state_dict(eager.state_dict())
        graphed.use_cuda_graphs = True
        for layer in (graphed, fused_eager):
            layer.layer.use_fused_kernels = True
            layer.layer.fused_strict = True
        shape = (16, 4, 8, 8, 8, 8)
        x = _smooth_links(shape, 0.3, seed=1).to(device)
        bc = torch.linspace(0.1, 0.8, 16, dtype=torch.float64, device=device)
        delta = torch.full_like(bc, 1 / 28)
        with torch.no_grad():
            for trial in range(2):  # the second replay must see the new inputs
                if trial:
                    x = _smooth_links(shape, 0.3, seed=2).to(device)
                    bc = bc.flip(0)
                y_e, ld_e = eager(x, bc, delta)
                y_g, ld_g = graphed(x, bc, delta)
                self.assertTrue(graphed.use_cuda_graphs, "capture failed and fell back to eager")
                self.assertEqual(graphed.layer.fused_used, "cuda")
                self.assertLess((y_g - y_e).abs().max().item(), TOL_LAYER)
                self.assertLess((ld_g - ld_e).abs().max().item(), 1e-11)
                xi_e, ldi_e = eager.inverse(y_e, bc, delta)
                xi_g, ldi_g = graphed.inverse(y_e, bc, delta)
                self.assertTrue(graphed.use_cuda_graphs, "capture failed and fell back to eager")
                self.assertEqual(graphed.layer.fused_used, "cuda")
                # both are fixed points to tol = 1e-12, with different stopping rules
                self.assertLess((xi_g - xi_e).abs().max().item(), 1e-11)
                self.assertLess((ldi_g - ldi_e).abs().max().item(), 1e-10)
                self.assertLess((xi_g - x).abs().max().item(), 1e-10)
            self.assertEqual(len(graphed._graphs), 2)
            times = {name: (self._timed(lambda: layer(x, bc, delta)), self._timed(lambda: layer.inverse(y_e, bc, delta)))
                     for name, layer in (("torch eager", eager), ("fused eager", fused_eager), ("fused graph", graphed))}
            self.assertEqual(fused_eager.layer.fused_used, "cuda")
        _report("residual layer 8^4, batch 16, forward / inverse ms: "
                + ", ".join(f"{name} {f:.2f} / {i:.2f}" for name, (f, i) in times.items()))


class CudaBenchmark(unittest.TestCase):
    """Times of the three kernels at the size of one mask of the 16^4, L_d = 3 NEO-REX patch (batch 64, 343 links,
    12 features, quadratic term, 9 classes; the staples in the 7 x 9^3 protocol box with the n_pt = 1 convolution),
    printed per call in microseconds, with the cost of the parts: map alone, Jacobian without the quadratic term
    (GPU only, nothing asserted)."""

    @staticmethod
    def _us(fn, repeats=20):
        fn()
        torch.cuda.synchronize()
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            fn()
        stop.record()
        torch.cuda.synchronize()
        return start.elapsed_time(stop) / repeats * 1e3

    def test_kernel_times(self):
        if not CUDA:
            self.skipTest("no CUDA")
        ok, why = fr.backend_status("cuda")
        if not ok:
            self.skipTest(f"no CUDA build of the residual kernels: {why}")
        # 18 links: one mask of the residual layer at 16^4, L_d = 3 (it moves the defect links only); 343: larger
        for n in (18, 343):
            self._times(64, n)

    def _times(self, B, n, ncls=9, nfeat=12):
        U, staples, lin, quad, delta, cls = _inputs(B, n, ncls, nfeat, 0.05, 0.02, seed=31, device="cuda")
        delta = torch.full((B,), 0.02, dtype=torch.double, device="cuda")
        times = {}
        with torch.no_grad():
            Up, _ = fr.residual_links(U, staples, lin, quad, delta, cls)
            _, _, _, its = fr.residual_links_inverse(Up, staples, lin, quad, delta, cls, tol=1e-12, max_iter=100)
            times["links"] = self._us(lambda: fr.residual_links(U, staples, lin, quad, delta, cls))
            times["links map only"] = self._us(lambda: fr.residual_links(U, staples, lin, quad, delta, cls,
                                                                         jacobian=False))
            times["links no quad"] = self._us(lambda: fr.residual_links(U, staples, lin, None, delta, cls))
            times["inverse"] = self._us(lambda: fr.residual_links_inverse(Up, staples, lin, quad, delta, cls,
                                                                          tol=1e-12, max_iter=100))
            times["inverse map only"] = self._us(lambda: fr.residual_links_inverse(
                Up, staples, lin, quad, delta, cls, tol=1e-12, max_iter=100, jacobian=False))
            # the staples in the patch of the layer at 16^4, L_d = 3 (6 x 9^3)
            lattice = (6, 9, 9, 9)
            V = 6 * 9 ** 3
            g = torch.Generator().manual_seed(32)
            field = sun.SUN_haar((B, 4 * V, 3), dtype=torch.cdouble, generator=g).cuda()
            tables = fr.link_tables(lattice, torch.device("cuda"))
            links = torch.randperm(V, generator=g)[:n].to(torch.int32).cuda()
            moving = torch.zeros(4 * V, dtype=torch.uint8, device="cuda")
            moving[links.long()] = 1
            eta = 0.05 * torch.randn(4, 3, generator=g, dtype=torch.double).cuda()
            times["staples"] = self._us(lambda: fr.residual_staples(field, links, tables, moving, eta))
            times["staples n_pt 0"] = self._us(lambda: fr.residual_staples(field, links, tables))
        _report(f"kernels at batch {B}, {n} links, us per call: "
                + ", ".join(f"{name} {t:.1f}" for name, t in times.items())
                + f"; inverse iterations max {int(its.max())}, mean {its.double().mean().item():.2f}")


class CudaSource(unittest.TestCase):
    def test_clang_cuda_front_end(self):
        """The host and device halves of the CUDA build of fused_residual.py parse and type-check, every template
        instantiated (clang -x cuda with the stub runtime header of test_fused_smearing): catches errors before the
        first GPU job."""
        import shutil
        import subprocess
        import tempfile
        from test.test_fused_smearing import CUDA_STUB
        clang = shutil.which("clang++")
        if clang is None:
            self.skipTest("no clang++")
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "stub"
            stub.mkdir()
            # the cooperative kernels synchronize the lanes of a link with __syncwarp
            (stub / "cuda_runtime.h").write_text(CUDA_STUB + "__device__ void __syncwarp(unsigned mask);\n")
            src = Path(tmp) / "k.cu"
            src.write_text("__attribute__((global)) void k(int* x) { x[0] = 1; }\n")
            base = [clang, "-x", "cuda", "--cuda-gpu-arch=sm_80", "-nocudainc", "-nocudalib", "-fsyntax-only"]
            res = subprocess.run(base + ["--cuda-host-only", str(src)], capture_output=True, text=True)
            if res.returncode != 0:
                self.skipTest(f"clang++ has no CUDA front end: {res.stderr.strip()[:200]}")
            src.write_text(fr.KERNEL_SOURCE)
            for side in ("--cuda-host-only", "--cuda-device-only"):
                with self.subTest(side=side):
                    res = subprocess.run(base + [side, "-D__CUDACC__", f"-I{stub}", "-std=c++14", "-Wall", str(src)],
                                         capture_output=True, text=True, timeout=600)
                    self.assertEqual(res.returncode, 0, f"{side}: {res.stderr}")
                    self.assertNotIn("warning", res.stderr, f"{side}: {res.stderr}")


if __name__ == "__main__":
    unittest.main()
