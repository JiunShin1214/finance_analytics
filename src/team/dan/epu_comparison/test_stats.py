"""Saved-result validation catches incomplete or mismatched comparison samples."""

import unittest
from pathlib import Path

import pandas as pd
from stats import calculate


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


if __name__ == "__main__":
    unittest.main()
