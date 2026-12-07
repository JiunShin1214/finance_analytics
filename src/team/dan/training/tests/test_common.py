"""Shared fold routing and resume safety, independent of model packages."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.team.dan.training import common


class SharedTrainingChecks(unittest.TestCase):
    def test_fold_routing_keeps_missing_outcomes_for_forecast_ranking(self) -> None:
        data = pd.DataFrame(
            {
                "stock_id": ["b", "a", "a", "b", "c"],
                "target_month": ["2004-02", "2004-01", "2005-01", "2006-01", "2006-01"],
                "year": [2004, 2004, 2005, 2006, 2006],
                "eligible": [True, True, True, True, True],
            }
        )
        masks = {
            "fit": data.year.eq(2004),
            "inner": data.year.eq(2005),
            "out": pd.Series([False, False, False, True, False]),
        }
        fit, inner, out, forecast = common.fold_indices(data, {"valid_year": 2006}, masks)
        np.testing.assert_array_equal(fit, [1, 0])
        np.testing.assert_array_equal(inner, [2])
        np.testing.assert_array_equal(out, [3])
        np.testing.assert_array_equal(forecast, [3, 4])

    def test_incompatible_resume_does_not_replace_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            common.check_manifest(output, {"epochs": 100})
            before = (output / "manifest.json").read_bytes()
            common.check_manifest(output, {"epochs": 100})
            with self.assertRaisesRegex(ValueError, "fingerprint changed"):
                common.check_manifest(output, {"epochs": 200})
            self.assertEqual((output / "manifest.json").read_bytes(), before)

    def test_extracted_helper_change_blocks_resume(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            code = root / "src/team/dan/training"
            code.mkdir(parents=True)
            helper = code / "neural.py"
            helper.write_text("VERSION = 1\n", encoding="utf-8")
            before = common.training_code_hashes(root)
            self.assertEqual(set(before), {"src/team/dan/training/neural.py"})
            common.check_manifest(root, {"code": before})
            helper.write_text("VERSION = 2\n", encoding="utf-8")
            after = common.training_code_hashes(root)
            self.assertNotEqual(before, after)
            with self.assertRaisesRegex(ValueError, "fingerprint changed"):
                common.check_manifest(root, {"code": after})


if __name__ == "__main__":
    unittest.main()
