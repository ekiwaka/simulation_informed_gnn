import unittest
import numpy as np
from bonuses.b06 import estimator


class Extension(unittest.TestCase):
    def test_b06(self):
        model = estimator(7, 5, 3)
        self.assertFalse(model.early_stopping)
        x = np.arange(80).reshape(40, 2)
        self.assertEqual(
            model.fit(x, np.arange(40) % 2).predict_proba(x).shape, (40, 2)
        )
