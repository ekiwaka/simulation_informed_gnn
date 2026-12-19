import unittest
import numpy as np
from bonuses.b01 import association, overlap


class Extension(unittest.TestCase):
    def test_b01(self):
        values = overlap(np.array([[0.1, 0.9, 0.7]]), np.array([[1, 1, 0]]), 2)
        np.testing.assert_allclose(values, [0.5])
        z = association(
            np.ones(6),
            np.array([0, 0, 0, 1, 1, 1], bool),
            dict(seed=1, draws=10, permutations=100),
        )
        self.assertEqual(z["p"], 1)
