import unittest

import numpy as np

from src.team.dan.h4_standalone import FEATURES, standardize


class H4StandaloneChecks(unittest.TestCase):
    def test_only_h4_inputs(self) -> None:
        self.assertEqual(FEATURES, ["x_epu_raw", "x_h4_interaction"])

    def test_future_values_do_not_change_fit_scaling(self) -> None:
        fit = np.array([[100.0, 1.0], [200.0, 3.0]])
        train, outer = standardize(fit, np.array([[10000.0, 100.0]]))
        other, _ = standardize(fit, np.array([[-10000.0, -100.0]]))
        np.testing.assert_array_equal(train, other)
        np.testing.assert_array_equal(train, [[-1.0, -1.0], [1.0, 1.0]])
        self.assertGreater(outer[0, 0], 100.0)


if __name__ == "__main__":
    unittest.main()
