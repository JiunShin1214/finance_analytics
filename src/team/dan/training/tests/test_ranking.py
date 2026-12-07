import importlib.util
import os
import unittest

import numpy as np

from src.evaluation import model_test as mt
from src.team.dan.training.ranknet import fit_predict, partner_pool


class RankingChecks(unittest.TestCase):
    def test_no_future_or_tied_partners(self) -> None:
        months = np.array(["a"] * 4 + ["b"] * 3)
        labels = np.array([0, 0, 5, 9, 1, 3, 3])
        pool, start, length = partner_pool(months, labels)
        for i in range(len(labels)):
            peers = pool[start[i] : start[i] + length[i]]
            self.assertTrue(np.all(months[peers] == months[i]))
            self.assertTrue(np.all(labels[peers] != labels[i]))
        with self.assertRaises(ValueError):
            partner_pool(["a", "a"], [0, 0])

    @unittest.skipUnless(
        os.environ.get("DAN_RUN_FIT_TESTS") == "1" and importlib.util.find_spec("torch"),
        "PyTorch required for fit check",
    )
    def test_pairwise_learns_correct_direction(self) -> None:
        import torch

        torch.set_num_threads(2)
        x = np.tile(np.linspace(-1, 1, 20), 3)[:, None]
        y = np.tile(np.repeat(np.arange(10), 2), 3).astype(float)
        months = np.repeat(["a", "b", "c"], 20)
        settings = dict(random_state=42, learning_rate_init=0.01, batch_size=16, cuda_graph=False)
        params = dict(hidden=[8], alpha=0.0001)
        a, b, saved = fit_predict(
            x, y, x, x, params, settings, "cpu", 50, fit_months=months, objective="decile"
        )
        self.assertGreater(np.corrcoef(a, x[:, 0])[0, 1], 0.95)
        self.assertEqual(saved["adam_steps"], 50 * 4)
        self.assertTrue(np.isfinite(a).all())
        c, _, _ = fit_predict(
            x, y, x, x, params, settings, "cpu", 50, fit_months=months, objective="decile"
        )
        np.testing.assert_array_equal(a, c)

    def test_percentile_ties_and_future_month_independence(self) -> None:
        import pandas as pd

        y = pd.Series([1.0, 1.0, 3.0, 100.0, -100.0])
        months = pd.Series(["a", "a", "a", "b", "b"])
        out = mt.monthly_target_transforms(y, np.ones(5, dtype=bool), months)
        np.testing.assert_allclose(out["percentile"][:3], [1.5 / 4, 1.5 / 4, 3 / 4])


if __name__ == "__main__":
    unittest.main()
