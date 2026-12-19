import unittest
import numpy as np
from bonuses.b07 import drop


class Extension(unittest.TestCase):
    def test_b07(self):
        x = np.ones((4, 68, 14))
        z = drop(x, np.random.default_rng(0), 1)
        self.assertTrue(z[:, :, :6].all())
        self.assertFalse(z[:, :, 6:].any())
        self.assertTrue(x.all())
