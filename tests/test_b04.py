import unittest
import numpy as np
from bonuses.b04 import permute


class Extension(unittest.TestCase):
    def test_b04(self):
        a = np.triu(np.arange(36).reshape(1, 6, 6), 2)
        a = a + a.transpose(0, 2, 1)
        b = permute(a, 17)
        self.assertFalse(np.array_equal(a, b))
        np.testing.assert_array_equal(b, b.transpose(0, 2, 1))
        np.testing.assert_array_equal(a > 0, b > 0)
        np.testing.assert_array_equal(np.sort(a.ravel()), np.sort(b.ravel()))
