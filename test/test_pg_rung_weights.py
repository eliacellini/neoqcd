"""Per-rung weights of the PG loss (RungWeights): uniform, or the gradient of the PINN length int dc sqrt(Var)."""

import json
import os
import tempfile
import unittest

import torch
import torch.multiprocessing as mp

from neoqcd.cnf import path_gradient_loss
from neoqcd.cnf_training import CNFREXTrainer, RungWeights
from test.test_cnf_neorex import _free_port


class RungWeightsMathTest(unittest.TestCase):
    def test_trapezoid_over_sqrt_variance_normalized(self):
        w = RungWeights("lambda", [0.0, 0.2, 1.0])
        torch.testing.assert_close(w.weights(), torch.ones(3, dtype=torch.float64))  # nothing measured yet
        w.update([4.0, 1.0, 16.0])
        raw = torch.tensor([0.1 / 2.0, 0.5 / 1.0, 0.4 / 4.0], dtype=torch.float64)
        torch.testing.assert_close(w.weights(), raw * 3 / raw.sum())
        w.update([8.0, 2.0, 32.0])
        torch.testing.assert_close(w.var, torch.tensor([4.8, 1.2, 19.2], dtype=torch.float64))
        state = w.state_dict()
        again = RungWeights("lambda", [0.0, 0.2, 1.0])
        again.load_state_dict(state)
        torch.testing.assert_close(again.weights(), w.weights())
        uniform = RungWeights("uniform", [0.0, 0.2, 1.0])
        uniform.update([4.0, 1.0, 16.0])
        torch.testing.assert_close(uniform.weights(), torch.ones(3, dtype=torch.float64))


class LambdaGradientTest(unittest.TestCase):
    def test_gradient_is_the_weighted_sum_of_the_rung_gradients(self):
        from neoqcd.cnf_io import build_cnf
        from test.test_ladder import _load_main

        main = _load_main("main_cnf_rex")
        args = main.parse_args(["--architecture", "hyper-residual", "--domain", "beta", "--D", "2", "--T", "4",
                                "--L", "4", "--replicas", "3", "--batch-size", "3", "--hidden-dim", "4", "--depth", "1",
                                "--residual-n-pt", "1", "--residual-mask-mod", "4", "--parameter-min", "0.5",
                                "--parameter-max", "1.0", "--output-dir", "unused"])
        config = {key: value for key, value in vars(args).items() if not hasattr(value, "is_file")}
        config["time_normalization"] = "unit_interval"
        torch.manual_seed(0)
        field, pars, _ = build_cnf(config, "cpu")
        g = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for parameter in field.parameters():
                parameter.add_(0.05 * torch.randn(parameter.shape, generator=g, dtype=parameter.dtype))
        optimizer = torch.optim.Adam(field.parameters(), lr=0.0)  # no update: the gradients stay comparable
        ladder = torch.tensor([0.5, 0.6, 1.0], dtype=torch.float64)
        trainer = CNFREXTrainer(field, pars, ladder, optimizer, domain="beta", batch_size=3, chunk_size=2,
                                rung_weight="lambda")
        trainer.warmup(1)
        trainer.rung_weights.update([4.0, 1.0, 16.0])
        weights = trainer.rung_weights.weights()
        self.assertGreater(float(weights.max() / weights.min()), 2.0)
        metrics = trainer.step()
        self.assertEqual(metrics["rung_weights"], [round(float(v), 6) for v in weights])
        got = [p.grad.clone() for p in field.parameters()]
        field.zero_grad(set_to_none=True)
        for i, c in enumerate(trainer.parameters):
            loss = path_gradient_loss(field, trainer.action, trainer.x[i], c, volume=trainer.volume,
                                      chunk_size=2)["loss"]
            (float(weights[i]) * loss.mean() / 3).backward()
        for a, p in zip(got, field.parameters()):
            self.assertLess((a - p.grad).abs().max().item(), 1e-13 * max(1e-12, p.grad.abs().max().item()))


class DistributedRungWeightsTest(unittest.TestCase):
    def test_metrics_record_the_weights(self):
        from test.test_cnf_distributed import _main_worker

        with tempfile.TemporaryDirectory() as directory:
            out = os.path.join(directory, "run")
            argv = ["--architecture", "hyper-residual", "--domain", "beta", "--D", "2", "--T", "4", "--L", "4",
                    "--replicas", "3", "--batch-size", "2", "--residual-n-pt", "1", "--residual-mask-mod", "4",
                    "--hidden-dim", "4", "--depth", "1", "--warmup", "1", "--save-every", "3", "--epochs", "3",
                    "--parameter-min", "0.5", "--parameter-max", "1.0", "--parameter-ladder", "0.5,0.6,1.0",
                    "--swap-parity", "even_odd", "--pg-rung-weight", "lambda", "--output-dir", out]
            mp.spawn(_main_worker, args=(3, _free_port(), argv), nprocs=3, join=True)
            with open(os.path.join(out, "metrics.jsonl")) as f:
                lines = [json.loads(line) for line in f]
            checkpoint = torch.load(os.path.join(out, "cnf_checkpoint.pt"), weights_only=False)
        self.assertEqual(lines[0]["rung_weights"], [1.0, 1.0, 1.0])
        later = lines[-1]["rung_weights"]
        self.assertAlmostEqual(sum(later) / 3, 1.0, places=5)
        self.assertNotEqual(later, [1.0, 1.0, 1.0])
        self.assertEqual(checkpoint["trainer"]["rung_weights"]["mode"], "lambda")
        self.assertIsNotNone(checkpoint["trainer"]["rung_weights"]["var"])


class ShardDirTest(unittest.TestCase):
    def test_shards_go_to_the_shard_dir_and_a_resume_finds_them(self):
        from test.test_cnf_distributed import _main_worker

        with tempfile.TemporaryDirectory() as directory:
            out, shards = os.path.join(directory, "run"), os.path.join(directory, "scratch")
            common = ["--architecture", "hyper-residual", "--domain", "beta", "--D", "2", "--T", "4", "--L", "4",
                      "--replicas", "3", "--batch-size", "2", "--residual-n-pt", "1", "--residual-mask-mod", "4",
                      "--hidden-dim", "4", "--depth", "1", "--warmup", "1", "--save-every", "2",
                      "--parameter-min", "0.5", "--parameter-max", "1.0", "--output-dir", out]
            mp.spawn(_main_worker, args=(3, _free_port(), common + ["--epochs", "2", "--shard-dir", shards]),
                     nprocs=3, join=True)
            self.assertFalse([f for f in os.listdir(out) if ".rank" in f])
            self.assertEqual(sorted(os.listdir(os.path.join(shards, "run"))),
                             [f"cnf_checkpoint.rank{r}.pt" for r in range(3)])
            # the resume reads the shard directory from the checkpoint's config
            checkpoint = os.path.join(out, "cnf_checkpoint.pt")
            mp.spawn(_main_worker, args=(3, _free_port(), common + ["--epochs", "3", "--checkpoint", checkpoint]),
                     nprocs=3, join=True)
            with open(os.path.join(out, "metrics.jsonl")) as f:
                self.assertEqual([json.loads(line)["epoch"] for line in f], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
