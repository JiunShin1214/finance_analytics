"""Saved-result validation catches incomplete or mismatched comparison samples."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

if __package__:
    from .stats import calculate, save_tables, verify_predictions
else:
    from stats import calculate, save_tables, verify_predictions


class EpuComparisonChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        root = Path(__file__).resolve().parents[4]
        cls.monthly = pd.read_csv(root / "outputs/model_results/epu_comparison/monthly_ic.csv")

    def test_recorded_result(self) -> None:
        summary, comparison = calculate(self.monthly)
        means = summary.set_index("variant").mean_ic
        self.assertAlmostEqual(means.old, 0.11702962161983806, places=14)
        self.assertAlmostEqual(means.new, 0.11655995775711735, places=14)
        self.assertAlmostEqual(comparison.iloc[0].p_two_sided, 0.6549540416835476, places=12)

    def test_missing_month(self) -> None:
        with self.assertRaisesRegex(ValueError, "192 months"):
            calculate(self.monthly.iloc[1:])

    def test_duplicate_month(self) -> None:
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            calculate(pd.concat([self.monthly, self.monthly.iloc[:1]]))

    def test_mismatched_monthly_counts(self) -> None:
        changed = self.monthly.copy()
        changed.loc[0, "n"] += 1
        changed.loc[1, "n"] -= 1
        with self.assertRaisesRegex(ValueError, "counts differ"):
            calculate(changed)

    def test_fit_and_verification_share_schema(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            save_tables(self.monthly, out, verify_existing=False)
            self.assertEqual(len(pd.read_csv(out / "summary.csv").columns), 6)
            self.assertTrue((out / "comparison.csv").exists())
            save_tables(self.monthly, out)

    def test_verification_rejects_wrong_summary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            save_tables(self.monthly, out, verify_existing=False)
            table = pd.read_csv(out / "summary.csv")
            table.loc[0, "mean_ic"] += 0.01
            table.to_csv(out / "summary.csv", index=False)
            with self.assertRaises(AssertionError):
                save_tables(self.monthly, out)

    def test_prediction_pair_target_mismatch(self) -> None:
        from unittest.mock import patch

        keys = pd.DataFrame(
            {
                "stock_id": ["000020", "000030"],
                "target_month": ["2006-01"] * 2,
                "y": [0.1, 0.2],
                "score": [1.0, 2.0],
            }
        )
        old = keys.assign(variant="old")
        new = keys.assign(variant="new")
        new.loc[0, "y"] = 0.9
        monthly = pd.DataFrame(
            {
                "target_month": ["2006-01", "2006-01"],
                "n": [2, 2],
                "ic": [1.0, 1.0],
                "variant": ["old", "new"],
            }
        )
        module = __import__(calculate.__module__, fromlist=["EXPECTED_ROWS"])
        with (
            patch.object(module, "EXPECTED_ROWS", 2),
            patch.object(pd, "read_parquet", side_effect=[old, new]),
        ):
            with self.assertRaises(AssertionError):
                verify_predictions(Path("unused"), monthly)


if __name__ == "__main__":
    unittest.main()
