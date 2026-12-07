"""Regression checks for key auditing and same-month H4 alignment."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from . import h4_export as h4
from . import results


class ResultChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.reference = pd.DataFrame(
            {
                "stock_id": ["000001", "000002", "000003"],
                "target_month": ["2006-01"] * 3,
                "y": [0.1, -0.1, 0.2],
            }
        )
        self.saved = self.reference.assign(prediction=[0.3, 0.1, 0.4])

    def test_matching_keys_and_targets(self) -> None:
        audit, joined = results.audit_group(self.saved.iloc[::-1], self.reference)
        self.assertEqual(audit["status"], "passed")
        self.assertEqual(len(joined), 3)

    def test_equal_row_count_with_wrong_stock_is_rejected(self) -> None:
        changed = self.saved.copy()
        changed.loc[0, "stock_id"] = "999999"
        audit, joined = results.audit_group(changed, self.reference)
        self.assertEqual((audit["missing_keys"], audit["additional_keys"]), (1, 1))
        self.assertIsNone(joined)

    def test_duplicate_is_rejected(self) -> None:
        audit, _ = results.audit_group(pd.concat([self.saved, self.saved.iloc[:1]]), self.reference)
        self.assertEqual(audit["duplicate_key_rows"], 1)
        self.assertFalse(audit["key_match"])

    def test_nonfinite_score_is_rejected(self) -> None:
        changed = self.saved.copy()
        changed.loc[0, "prediction"] = np.inf
        audit, _ = results.audit_group(changed, self.reference)
        self.assertEqual(audit["nonfinite_scores"], 1)

    def test_target_mismatch_is_not_reported_as_pass(self) -> None:
        changed = self.saved.copy()
        changed.loc[0, "y"] = 0
        audit, _ = results.audit_group(changed, self.reference)
        self.assertEqual(audit["status"], "target_mismatch")

    def test_future_month_is_rejected(self) -> None:
        changed = self.saved.copy()
        changed.loc[0, "target_month"] = "2022-01"
        audit, _ = results.audit_group(changed, self.reference)
        self.assertEqual(audit["outside_period_rows"], 1)


class H4Checks(unittest.TestCase):
    def setUp(self) -> None:
        first = patch.object(h4, "FIRST", "2006-02")
        last = patch.object(h4, "LAST", "2006-02")
        first.start()
        last.start()
        self.addCleanup(first.stop)
        self.addCleanup(last.stop)
        self.mom = pd.DataFrame(
            {
                "stock_id": ["000001", "000002", "000003"],
                "base_month": ["2006-02"] * 3,
                "mom": [0.2, 10.0, -0.3],
                "mom_available": [True, False, True],
                "eligible": [True, True, False],
            }
        )
        self.epu = pd.DataFrame({"epu_month": ["2006-01", "2006-02"], "epu_raw": [50.0, 150.0]})

    def test_same_month_and_raw_product(self) -> None:
        output = h4.build(self.mom, self.epu)
        self.assertEqual(len(output), 2)
        self.assertTrue(output.epu_month.eq("2006-02").all())
        self.assertEqual(output.h4_interaction.iloc[0], 30.0)

    def test_missing_momentum_is_not_filled(self) -> None:
        output = h4.build(self.mom, self.epu)
        self.assertTrue(pd.isna(output.mom.iloc[1]))
        self.assertFalse(output.h4_available.iloc[1])

    def test_duplicate_epu_month_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            h4.build(self.mom, pd.concat([self.epu, self.epu.iloc[:1]]))

    def test_lagged_reference_is_detected(self) -> None:
        output = h4.build(self.mom, self.epu)
        changed = output.copy()
        changed["epu_raw"] = 50.0
        changed["h4_interaction"] = changed.epu_raw * changed.mom
        self.assertFalse(h4.compare(output, changed)["passed"])


if __name__ == "__main__":
    unittest.main()
