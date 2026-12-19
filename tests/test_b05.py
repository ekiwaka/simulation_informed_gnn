import unittest
import numpy as np
from bonuses.b05 import sparse


class Extension(unittest.TestCase):
    def test_b05(self):
        a = np.array([[[0, 2, 4], [2, 0, 1], [4, 1, 0]]])
        np.testing.assert_array_equal(sparse(a, 0.5), np.where(a >= 2, a, 0))
        np.testing.assert_array_equal(sparse(a, 0), a)
