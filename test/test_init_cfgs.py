"""main_pt_obc.py --export-cfgs / --init-cfgs-from: a run starts from the configurations another run ended with.

Ranks on the CPU, 8^4. The export of a 2-rank run must hold, for every chain, the configuration that sat at
each coupling when the run ended (the swaps move couplings between ranks, not configurations), equal to its
resume checkpoint. A 3-rank run on another ladder and a smaller batch then starts from the rungs nearest to
its couplings; an export made on another lattice is refused.
"""

import argparse
import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.multiprocessing as mp

COMMON = ["--cpu", "--D", "4", "--T", "8", "--L", "8", "--N", "3", "--defect-size", "1", "--time-slice", "4",
          "--space-slice", "3", "--beta", "6", "--parameter-min", "0", "--parameter-max", "1",
          "--thermal-steps", "2", "--orsteps", "1", "--no-cfg-cache", "--log-every", "1",
          "--protocol-patch-halfsize", "1", "--protocol-symmetric-updates", "--periodic-translation",
          "--algorithm", "orex", "--orex-protocol-steps", "2"]


def _run(root, out, ranks, extra):
    from test.test_cnf_neorex import _free_port, _multirank_worker
    argv = [*COMMON, *extra, "--output-dir", str(out), "--main-dir", str(root)]
    mp.spawn(_multirank_worker, args=(ranks, _free_port(), argv), nprocs=ranks, join=True)


def _main_module():
    from test.test_cnf_neorex import MAIN
    return MAIN


#   \o/   two runs, one chain of configurations
class InitCfgsTest(unittest.TestCase):
    def test_export_holds_the_final_configurations_by_rung(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            export, checkpoints = root / "export", root / "checkpoints"
            _run(root, root / "a", 2, ["--batch-size", "3", "--steps", "6", "--save-resume",
                                       "--resume-dir", str(checkpoints), "--export-cfgs", str(export)])
            meta = json.loads((export / "meta.json").read_text(encoding="utf-8"))
            self.assertTrue((export / "DONE").is_file())
            self.assertEqual(meta["ladder"], [0.0, 1.0])
            self.assertEqual((meta["batch_size"], meta["world_size"], meta["step"]), (3, 2, 6))
            self.assertEqual(len(list(export.glob("rung_*_chain_*.pt"))), 2 * 3)
            latest = json.loads((checkpoints / "latest.json").read_text(encoding="utf-8"))
            seen = set()
            for rank in range(2):
                state = torch.load(Path(latest["dir"]) / f"rank{rank}.pt", weights_only=False)
                for chain, coupling in enumerate(state["local_parameters"].tolist()):
                    rung = meta["ladder"].index(coupling)
                    saved = torch.load(export / f"rung_{rung:03d}_chain_{chain:03d}.pt")
                    self.assertTrue(torch.equal(saved, state["cfgs"][chain]), (rank, chain))
                    self.assertEqual(saved.untyped_storage().nbytes(), saved.numel() * saved.element_size())
                    seen.add((rung, chain))
            self.assertEqual(seen, {(k, b) for k in range(2) for b in range(3)})
            run_meta = json.loads((root / "a" / "run_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(run_meta["export_cfgs"], str(export))

            # a 3-rank run on another ladder, 2 of the 3 chains: rungs nearest to 0, 0.4, 1
            ladder = root / "ladder.json"
            ladder.write_text(json.dumps({"ladder": [0.0, 0.4, 1.0]}), encoding="utf-8")
            _run(root, root / "b", 3, ["--batch-size", "2", "--steps", "2", "--parameter-ladder", str(ladder),
                                       "--init-cfgs-from", str(export), "--export-cfgs", str(root / "export_b")])
            run_meta = json.loads((root / "b" / "run_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(run_meta["init_cfgs"]["rungs"], [0, 0, 1])
            self.assertEqual(run_meta["init_cfgs"]["couplings"], [0.0, 0.0, 1.0])
            self.assertEqual(run_meta["steps_completed"], 2)
            self.assertEqual(len(list((root / "export_b").glob("rung_*_chain_*.pt"))), 3 * 2)

    def test_loader_takes_the_nearest_rung_chain_by_chain(self):
        main = _main_module()
        args = argparse.Namespace(D=4, T=4, L=2, N=3, beta=6.4, defect_size=1, time_slice=1, space_slice=0,
                                  batch_size=2)
        with tempfile.TemporaryDirectory() as directory:
            export = Path(directory)
            shape = (4, 4, 2, 2, 2, 3, 3)
            saved = {}
            for rung in range(3):
                for chain in range(3):
                    saved[rung, chain] = torch.randn(shape, dtype=torch.cdouble)
                    torch.save(saved[rung, chain], export / f"rung_{rung:03d}_chain_{chain:03d}.pt")
            meta = {key: getattr(args, key) for key in main.EXPORT_GEOMETRY}
            meta.update(ladder=[0.0, 0.5, 1.0], batch_size=3)
            (export / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaises(ValueError):  # no DONE: an export interrupted while writing
                main._init_rungs(export, args, torch.tensor([0.0, 1.0], dtype=torch.float64))
            (export / "DONE").write_text("ok\n", encoding="utf-8")
            rungs, old = main._init_rungs(export, args, torch.tensor([0.0, 0.3, 0.7, 1.0], dtype=torch.float64))
            self.assertEqual((rungs, old), ([0, 1, 1, 2], [0.0, 0.5, 1.0]))
            cfgs = main._load_init_cfgs(export, 1, 2, torch.device("cpu"), args)
            self.assertTrue(torch.equal(cfgs[0], saved[1, 0]) and torch.equal(cfgs[1], saved[1, 1]))
            args.beta = 6.0
            with self.assertRaises(ValueError):
                main._init_rungs(export, args, torch.tensor([0.0, 1.0], dtype=torch.float64))
            args.beta, args.batch_size = 6.4, 4
            with self.assertRaises(ValueError):
                main._init_rungs(export, args, torch.tensor([0.0, 1.0], dtype=torch.float64))

    def test_resume_takes_precedence_and_needs_no_new_init(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            export, checkpoints = root / "export", root / "checkpoints"
            _run(root, root / "a", 2, ["--batch-size", "2", "--steps", "2", "--export-cfgs", str(export)])
            flags = ["--batch-size", "2", "--init-cfgs-from", str(export), "--save-resume",
                     "--resume-dir", str(checkpoints)]
            _run(root, root / "b", 2, [*flags, "--steps", "1"])
            _run(root, root / "b", 2, [*flags, "--steps", "2", "--resume"])
            run_meta = json.loads((root / "b" / "run_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(run_meta["steps_completed"], 2)
            self.assertEqual([r["from_step"] for r in run_meta["resumes"]], [1])
            self.assertEqual(run_meta["init_cfgs"]["rungs"], [0, 1])


if __name__ == "__main__":
    unittest.main()
