"""Unit tests of the numerical helpers of main/profile_solver_fermions.py on small dense problems
(CPU, under a second): polynomial and minimal-residual guesses, Lanczos, block MR, flexible GCR."""

import importlib.util
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "main"))
SPEC = importlib.util.spec_from_file_location("profile_solver_fermions", ROOT / "main" / "profile_solver_fermions.py")
PROF = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROF)

DT = torch.complex128


def hermitian_pd(n, gen, shift=0.5):
    a = torch.randn(n, n, dtype=DT, generator=gen)
    return a @ a.conj().T / n + shift * torch.eye(n, dtype=DT)


class DenseOp:
    """`normal` = a dense matrix on (B, n) fields."""

    def __init__(self, A):
        self.A = A

    def normal(self, x):
        return x @ self.A.T


class HelperTest(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator().manual_seed(3)

    def test_poly_guess_is_exact_on_polynomials(self):
        c = [torch.randn(2, 5, dtype=DT, generator=self.gen) for _ in range(3)]
        f = [c[0] + t * c[1] + t * t * c[2] for t in range(4)]
        x, applies = PROF.make_guess("poly3", None, f[0], f[:3])
        self.assertEqual(applies, 0)
        self.assertLess((x - f[3]).abs().max().item(), 1e-12)
        x, _ = PROF.make_guess("poly2", None, f[0], f[:3])  # linear through f1, f2
        self.assertLess((x - (2 * f[2] - f[1])).abs().max().item(), 1e-12)
        self.assertIsNone(PROF.make_guess("mre3", None, f[0], [])[0])

    def test_mre_guess_is_exact_in_the_span(self):
        n, B = 12, 2
        op = DenseOp(hermitian_pd(n, self.gen))
        basis = [torch.randn(B, n, dtype=DT, generator=self.gen) for _ in range(3)]
        coef = torch.randn(B, 3, dtype=DT, generator=self.gen)
        x_star = sum(coef[:, i:i + 1] * basis[i] for i in range(3))
        x, applies = PROF.make_guess("mre4", op, op.normal(x_star), basis)
        self.assertEqual(applies, 3)
        self.assertLess((x - x_star).abs().max().item(), 1e-10)

    def test_lanczos_spectrum(self):
        n = 24
        A = hermitian_pd(n, self.gen)
        evals = torch.linalg.eigvalsh(A)
        gen = torch.Generator().manual_seed(5)
        theta, S, Q, resid = PROF.lanczos(lambda v: v @ A.T, (1, n), n, gen, torch.device("cpu"))
        self.assertLess((theta[0] - evals).abs().max().item(), 1e-10)
        Y = torch.einsum("bjn,bjk->bkn", Q, S.to(DT))[0]
        self.assertLess((Y @ A.T - theta[0].unsqueeze(1) * Y).abs().max().item(), 1e-9)
        self.assertLess(PROF.cg_bound(100.0, 1e-10), 0.5 * 10 * math.log(2e10) + 1)

    def test_block_mr_and_fgcr(self):
        # 2 samples, 4 sites in 2 blocks, 1 spin, 2 colours; block-diagonal A = 1 + small coupling
        B, V2, N = 2, 4, 2
        bid = torch.tensor([0, 0, 1, 1])
        n = V2 * N
        K = 0.2 * torch.randn(n, n, dtype=DT, generator=self.gen)
        same = (bid.repeat_interleave(N)[:, None] == bid.repeat_interleave(N)[None, :])
        Ab = torch.eye(n, dtype=DT) + K * same
        A = torch.eye(n, dtype=DT) + K

        def apply(M):
            return lambda v: (v.reshape(B, n) @ M.T).reshape(B, V2, 1, N)

        r = torch.randn(B, V2, 1, N, dtype=DT, generator=self.gen)
        x = PROF.mr_blocks(apply(Ab), r, 200, bid, 2)
        self.assertLess((apply(Ab)(x) - r).abs().max().item(), 1e-8)
        x, its = PROF.fgcr(apply(A), lambda v: PROF.mr_blocks(apply(Ab), v, 2, bid, 2), r, 1e-12, 50, 10)
        self.assertLess((apply(A)(x) - r).abs().max().item(), 1e-10)
        self.assertLessEqual(its, 50)

    def test_parser_defaults(self):
        args = PROF.build_parser().parse_args([])
        self.assertEqual(args.solver_tol, 1e-10)
        self.assertEqual(args.action_tol, 1e-12)
        self.assertEqual(set(args.sections), set(PROF.SECTIONS))
        self.assertIsInstance(SimpleNamespace(**vars(args)), SimpleNamespace)


if __name__ == "__main__":
    unittest.main()
