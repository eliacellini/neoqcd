"""DefectLocalAction (the PG trainer's action on the defect patch) against the whole-lattice ladder_action.

The local action keeps the plaquettes of the defect and of the field's links; it must give the same swap
differences, the same dS/dc, the same path-gradient loss (xi, F.grad xi) and the same network gradients.
"""

import unittest

import torch

import neoqcd.sun_utils as sun
from neoqcd.cnf import path_gradient_loss, path_gradient_xi
from neoqcd.cnf_io import build_cnf
from neoqcd.cnf_training import CNFREXTrainer
from test.test_cnf_adapters import _defect_config

CASES = {
    "residual class, hyper eta": dict(architecture="defect-hyper-residual", residual_mode="class",
                                      residual_eta_mode="hyper", residual_n_pt=1, residual_mask_mod=4, T=10, L=10,
                                      time_slice=5, space_slice=4),
    "smearing class": dict(architecture="defect-hyper-smearing", hyper_smearing_mode="class", T=8, L=8,
                           time_slice=4, space_slice=3),
}


def _trainer(case, local=True, seed=0):
    config = _defect_config(**CASES[case])
    torch.manual_seed(seed)
    field, pars, defect_mask = build_cnf(config)
    g = torch.Generator().manual_seed(4)
    with torch.no_grad():
        for parameter in field.parameters():
            parameter.add_(0.05 * torch.randn(parameter.shape, generator=g, dtype=parameter.dtype))
    optimizer = torch.optim.Adam(field.parameters(), lr=1e-3)
    ladder = torch.tensor([0.0, 0.35, 1.0], dtype=torch.float64)
    torch.manual_seed(seed + 1)
    trainer = CNFREXTrainer(field, pars, ladder, optimizer, domain="defect", beta=6.0, defect_mask=defect_mask,
                            batch_size=3, chunk_size=2, local_action=local)
    return field, trainer


class LocalActionTest(unittest.TestCase):
    def test_differences_and_derivative_equal_the_whole_lattice(self):
        for case in CASES:
            with self.subTest(case=case):
                _, trainer = _trainer(case)
                self.assertIsNotNone(trainer.local_action)
                lattice = trainer.volume * 6  # plaquettes of the lattice (D = 4: 6 planes)
                self.assertLess(trainer.local_action.n_plaquettes, lattice // 2)  # the patch, not the lattice
                trainer.warmup(2)
                U = trainer.x.flatten(0, 1)
                c1 = torch.rand(U.shape[0], dtype=torch.float64, generator=torch.Generator().manual_seed(1))
                c2 = torch.rand(U.shape[0], dtype=torch.float64, generator=torch.Generator().manual_seed(2))
                local = trainer.action(U, c1) - trainer.action(U, c2)
                full = trainer.full_action(U, c1) - trainer.full_action(U, c2)
                self.assertLess((local - full).abs().max().item(), 1e-11 * max(1.0, full.abs().max().item()))
                ones = torch.ones_like(c1)
                _, d_local = torch.func.jvp(lambda t: trainer.action(U, t), (c1,), (ones,))
                _, d_full = torch.func.jvp(lambda t: trainer.full_action(U, t), (c1,), (ones,))
                self.assertLess((d_local - d_full).abs().max().item(), 1e-11 * max(1.0, d_full.abs().max().item()))
                # the swap table: plaquettes once, weights per coupling
                table = trainer.local_action.table(U, trainer.parameters)
                stacked = torch.stack([trainer.action(U, p) for p in trainer.parameters], dim=1)
                self.assertLess((table - stacked).abs().max().item(), 1e-11 * max(1.0, stacked.abs().max().item()))

    def test_path_gradient_loss_and_network_gradients(self):
        for case in CASES:
            with self.subTest(case=case):
                field, trainer = _trainer(case)
                trainer.warmup(2)
                U = trainer.x.flatten(0, 1)
                t = trainer.parameters.repeat_interleave(trainer.batch_size)
                results = []
                for action in (trainer.action, trainer.full_action):
                    field.zero_grad(set_to_none=True)
                    result = path_gradient_loss(field, action, U, t, volume=trainer.volume, chunk_size=2)
                    result["loss"].sum().backward()
                    xi = path_gradient_xi(field, action, U, t, volume=trainer.volume, chunk_size=2)
                    results.append((result["xi"], xi, result["loss"].detach(),
                                    [p.grad.clone() if p.grad is not None else None for p in field.parameters()]))
                (xi_l, xo_l, loss_l, g_l), (xi_f, xo_f, loss_f, g_f) = results
                scale = max(1.0, xi_f.abs().max().item())
                self.assertGreater(loss_f.abs().max().item(), 0.0)
                self.assertLess((xi_l - xi_f).abs().max().item(), 1e-12 * scale)
                self.assertLess((xo_l - xo_f).abs().max().item(), 1e-12 * scale)
                self.assertLess((loss_l - loss_f).abs().max().item(), 1e-11 * max(1e-12, loss_f.abs().max().item()))
                for a, b in zip(g_l, g_f):
                    self.assertEqual(a is None, b is None)
                    if a is not None:
                        self.assertLess((a - b).abs().max().item(), 1e-11 * max(1e-12, b.abs().max().item()))

    def test_the_defect_links_alone_are_not_enough(self):
        # sensitivity of the tests above: without the field's links (buffer 0: only the defect's plaquettes) the
        # loss changes; the field moves links within one site of the defect and the patch buffer covers them
        from neoqcd.cnf_training import DefectLocalAction

        field, trainer = _trainer("residual class, hyper eta")
        trainer.warmup(2)
        U = trainer.x.flatten(0, 1)
        t = trainer.parameters.repeat_interleave(trainer.batch_size)
        bare = DefectLocalAction(trainer.flow_pars, trainer.beta, trainer.defect_mask, field.defect, 0, "cpu")
        good = path_gradient_loss(field, trainer.action, U, t, volume=trainer.volume, chunk_size=2)["loss"].detach()
        bad = path_gradient_loss(field, bare, U, t, volume=trainer.volume, chunk_size=2)["loss"].detach()
        self.assertGreater((good - bad).abs().max().item(), 1e-3 * good.abs().max().item())

    def test_training_steps_equal_the_whole_lattice(self):
        # same seeds: the same sweeps, swaps and updates, to rounding
        case = "residual class, hyper eta"
        lines = []
        for local in (True, False):
            _, trainer = _trainer(case, local=local, seed=7)
            trainer.warmup(1)
            lines.append([trainer.step() for _ in range(2)])
        for a, b in zip(*lines):
            self.assertEqual(a["swap_acceptance_by_edge"], b["swap_acceptance_by_edge"])
            for key in ("pinn_by_rung", "losses_by_rung"):
                for x, y in zip(a[key], b[key]):
                    self.assertLess(abs(x - y), 1e-10 * max(1e-12, abs(y)), key)

    def test_loss_contraction_equals_the_velocity_form(self):
        # path_gradient_loss contracts on generator coordinates, chunk by chunk; the former form built the
        # velocity i F_a T_a U of the whole batch: same loss and network gradients
        from neoqcd.cnf import _residual_and_gradient, lie_tangent

        for case in CASES:
            with self.subTest(case=case):
                field, trainer = _trainer(case)
                trainer.warmup(2)
                U = trainer.x.flatten(0, 1)
                t = trainer.parameters.repeat_interleave(trainer.batch_size)
                field.zero_grad(set_to_none=True)
                new = path_gradient_loss(field, trainer.action, U, t, volume=trainer.volume, chunk_size=2)["loss"]
                new.sum().backward()
                g_new = [p.grad.clone() if p.grad is not None else None for p in field.parameters()]
                field.zero_grad(set_to_none=True)
                velocity = lie_tangent(U, field.drift(U, t))
                gradient = torch.cat([_residual_and_gradient(field, trainer.action, U[i:i + 2], t[i:i + 2],
                                                             trainer.volume)[1] for i in range(0, U.shape[0], 2)])
                old = (gradient.conj() * velocity).real.flatten(1).sum(1)
                old.sum().backward()
                g_old = [p.grad.clone() if p.grad is not None else None for p in field.parameters()]
                self.assertLess((new - old).abs().max().item(), 1e-12 * max(1e-12, old.abs().max().item()))
                for a, b in zip(g_new, g_old):
                    self.assertEqual(a is None, b is None)
                    if a is not None:
                        self.assertLess((a - b).abs().max().item(), 1e-11 * max(1e-12, b.abs().max().item()))

    def test_beta_domain_keeps_the_whole_lattice_action(self):
        from test.test_ladder import PinnXiTest

        _, trainer = PinnXiTest._trainer(PinnXiTest(), "hyper-residual",
                                         ("--residual-n-pt", "1", "--residual-mask-mod", "4"))
        self.assertIsNone(trainer.local_action)


if __name__ == "__main__":
    unittest.main()
