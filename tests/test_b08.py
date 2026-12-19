import unittest
import numpy as np
from bonuses.b08 import design


class Extension(unittest.TestCase):
    def test_b08(self):
        p = np.array([[0.1, 0.5], [0.9, 0.7]])
        a = design(p, p, np.array([0.5, 0.8]))
        self.assertEqual(a.shape, (4, 4))
        np.testing.assert_allclose(a[:, 3], a[:, 1] * a[:, 2])
