import unittest
import numpy as np
from bonuses.b03 import dispersion


class Extension(unittest.TestCase):
    def test_b03(self):
        h = np.arange(6).reshape(1, 3, 2)
        self.assertEqual(dispersion(np.ones((1, 3, 3)) / 3, h), 0)
        self.assertEqual(dispersion(np.eye(3), h), 1)
