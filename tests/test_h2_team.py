import unittest
import pandas as pd

from src.features.h2_team import validate_eligible


class H2TeamTests(unittest.TestCase):

    def setUp(self):
        self.eligibility = pd.DataFrame({
            "stock_id": ["000001", "000002"],
            "month": ["2020-01", "2020-01"],
            "eligible": [True, False]
        })

        self.table = pd.DataFrame({
            "stock_id": ["000001"],
            "base_month": ["2020-01"],
            "eligible": [True]
        })

    def test_valid_universe(self):
        validate_eligible(self.table, self.eligibility)

    def test_missing_eligible_row(self):
        with self.assertRaises(ValueError):
            validate_eligible(
                self.table.iloc[:0], self.eligibility
            )

    def test_duplicate_keys(self):
        with self.assertRaises(ValueError):
            validate_eligible(
                pd.concat([self.table, self.table]),
                self.eligibility
            )

    def test_ineligible_extra_row(self):
        extra = self.table.assign(stock_id="000002")

        with self.assertRaises(ValueError):
            validate_eligible(
                pd.concat([self.table, extra]),
                self.eligibility
            )

    def test_ineligible_flag(self):
        with self.assertRaises(ValueError):
            validate_eligible(
                self.table.assign(eligible=False),
                self.eligibility
            )


if __name__ == "__main__":
    unittest.main()
