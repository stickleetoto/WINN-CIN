import unittest
import numpy as np

class DynamicsTests(unittest.TestCase):
    def test_one_step_matches_phase2_with_signed_content(self):
        from src.dynamics_check import check_device
        info = check_device("cpu")
        self.assertLess(info["max_reference_delta"], 2e-5)
        self.assertLess(info["max_mass_drift"], 2e-5)
        self.assertLess(info["max_l1_increase"], 2e-5)
        self.assertEqual(info["masked_max"], 0)
        self.assertEqual(info["first_content_delta"], 0)
