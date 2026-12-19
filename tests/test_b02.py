import unittest
import numpy as np
from bonuses.b02 import spread


class Extension(unittest.TestCase):
    def test_b02(self):
        np.testing.assert_allclose(
            spread(np.array([[0.1, 0.2], [0.1, 0.4]])), [0, np.sqrt(0.02)]
        )
