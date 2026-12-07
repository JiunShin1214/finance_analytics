"""Checks for experiment invariants, independent of GPU availability."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.team.dan.training.mlp import blend_exante, hike_months, input_sets, train_scaler


class ExperimentChecks(unittest.TestCase):
    def test_train_scaler_ignores_future_and_constant_column(self) -> None:
        x = np.array([[1.0, 4.0], [3.0, 4.0]])
        mean, scale = train_scaler(x)
        np.testing.assert_allclose(mean, [2.0, 4.0])
        np.testing.assert_allclose(scale, [1.0, 1.0])
        future = np.array([[1000.0, -8.0]])
        np.testing.assert_allclose((future - mean) / scale, [[998.0, -12.0]])

    def test_base_sets_never_include_expert_inputs(self) -> None:
        sets = input_sets()
        self.assertEqual(len(sets), 5)
        self.assertEqual(len(sets["base"]), 24)
        self.assertEqual(len(sets["base+h1+h3+h4"]), 30)
        self.assertFalse(any("debt" in names for names in sets.values()))

    def test_blend_ranks_whole_eligible_universe(self) -> None:
        keys = pd.DataFrame(
            {
                "stock_id": ["a", "b", "c"],
                "base_month": ["2006-01"] * 3,
                "target_month": ["2006-02"] * 3,
            }
        )
        result = blend_exante(keys, [1.0, 1.0, 3.0], [3.0, 2.0, 1.0])
        # Includes stock b even if its future return might be absent.
        np.testing.assert_allclose(
            result, [(95 * 1.5 + 5 * 3) / 400, (95 * 1.5 + 5 * 2) / 400, (95 * 3 + 5) / 400]
        )
        with self.assertRaises(ValueError):
            blend_exante(keys.assign(y=[1.0, np.nan, 2.0]), [1.0, 1.0, 3.0], [3.0, 2.0, 1.0])

    def test_gate_uses_base_month_actual_rate_change(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            pd.DataFrame(
                {
                    "base_month": ["2006-01", "2006-01", "2006-02"],
                    "rate_change": [0.25, 0.25, -0.25],
                }
            ).to_parquet(root / "h2.parquet")
            self.assertEqual(hike_months(root, {"PATHS": {"h2": "h2.parquet"}}), {"2006-01"})
            pd.DataFrame(
                {"base_month": ["2006-01", "2006-01"], "rate_change": [0.25, -0.25]}
            ).to_parquet(root / "h2.parquet")
            with self.assertRaises(ValueError):
                hike_months(root, {"PATHS": {"h2": "h2.parquet"}})


if __name__ == "__main__":
    unittest.main()
