"""Verify fixed budgets and H2 gating without touching final-test data."""

import unittest
import os
from unittest.mock import patch
import numpy as np
from src.team.dan.training import trees as lab


class TreeBackendTests(unittest.TestCase):
    @unittest.skipUnless(
        os.environ.get("DAN_RUN_FIT_TESTS") == "1", "set DAN_RUN_FIT_TESTS=1 to fit synthetic data"
    )
    def test_both_backends_fixed_budget_and_serialization(self):
        import pickle

        rng = np.random.default_rng(42)
        x = rng.normal(size=(80, 4))
        y = x[:, 0] - x[:, 1] ** 2
        for model in ("catboost", "ebm"):
            with self.subTest(model=model):
                params = lab.candidate_grid(model)[-1]
                inner, outer, saved = lab.fit_predict(
                    x,
                    y,
                    x[:10],
                    x[10:20],
                    params,
                    dict(model=model, threads=2),
                    "cpu",
                    3,
                )
                restored = pickle.loads(pickle.dumps(saved))
                np.testing.assert_allclose(outer, restored["estimator"].predict(x[10:20]))
                self.assertEqual(saved["epochs"], 3)
                self.assertTrue(np.isfinite(inner).all())
                if model == "catboost":
                    self.assertEqual(saved["estimator"].tree_count_, 3)
                else:
                    self.assertEqual(saved["estimator"].get_params()["validation_size"], 0)
                    self.assertEqual(saved["estimator"].get_params()["early_stopping_rounds"], 0)

    def test_base_inputs_exclude_h2(self):
        for names in lab.input_sets().values():
            self.assertFalse(set(names) & set(lab.H2_FOUR + lab.H2_EXTRA))


if __name__ == "__main__":
    unittest.main()
