import unittest
import numpy as np
from src.tasks import prefix_target, maze_target, assert_disjoint, exact_rows

class TaskTests(unittest.TestCase):
    def test_prefix_outputs_every_bit(self):
        np.testing.assert_array_equal(prefix_target(np.array([.5, .5, -.5, .5])), [1, 0, 0, 1])

    def test_maze_returns_full_path_and_leaves_branch_empty(self):
        grid = np.zeros((3, 5, 5))
        grid[:, 2, 1:4] = 1
        grid[:, 3, 2] = 1
        grid[:, 2, 1] = [0, 1, 0]
        grid[:, 2, 3] = [1, 0, 0]
        expected = np.zeros((5, 5), int)
        expected[2, 1:4] = 1
        # Official raster cells occupy 2x2 blocks inside a one-pixel border.
        def expand(x):
            padded = [(0, 0)] * (x.ndim - 2) + [(1, 1), (1, 1)]
            return np.pad(x.repeat(2, -2).repeat(2, -1), padded)
        np.testing.assert_array_equal(maze_target(expand(grid)), expand(expected))

    def test_one_wrong_bit_fails_whole_instance(self):
        np.testing.assert_array_equal(exact_rows(np.zeros((2, 3)), [[0, 1, 0], [0, 0, 0]]), [False, True])

    def test_cross_split_duplicate_is_detected(self):
        with self.assertRaises(ValueError):
            assert_disjoint([np.array([[0, 1], [1, 1]]), np.array([[0, 1]])])
