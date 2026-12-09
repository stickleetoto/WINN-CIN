import tempfile
import unittest
from pathlib import Path

class PilotTests(unittest.TestCase):
    def test_checkpoint_resume_matches_uninterrupted_cpu_updates(self):
        import torch
        from src.e2 import fit, read_config
        cfg = dict(read_config(), grid=3, train_count=8, batch=2, updates=3, fixed_steps=6,
                   random_min=4, random_max=8)
        with tempfile.TemporaryDirectory() as directory:
            a = Path(directory)/"a.pt"
            b = Path(directory)/"b.pt"
            full, _ = fit("random", cfg, a, "cpu")
            fit("random", cfg, b, "cpu", stop_after=1)
            resumed, log = fit("random", cfg, b, "cpu")
            self.assertEqual(len(log), 3)
            for name, p in full.named_parameters():
                self.assertTrue(torch.equal(p, resumed.get_parameter(name)))
            with self.assertRaises(ValueError):
                fit("random", dict(cfg, train_seed=9), b, "cpu")
