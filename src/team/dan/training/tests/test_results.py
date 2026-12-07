"""Required result coverage and training provenance on small development-only data."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.team.dan import results


class ResultCoverageChecks(unittest.TestCase):
    def frame(self, family: str) -> pd.DataFrame:
        inputs = (results.SETS[-1],) if family == "mlp" else results.SETS
        return pd.DataFrame(
            [
                {"target": target, "input_set": name}
                for target in results.TARGETS[family]
                for name in inputs
            ]
        )

    def test_complete_submissions_have_four_or_ten_groups(self) -> None:
        for family, count in (("mlp", 4), ("catboost", 10), ("ebm", 10)):
            with self.subTest(family=family):
                self.assertEqual(
                    results.check_coverage(self.frame(family), family),
                    {"expected_groups": count, "observed_groups": count},
                )

    def test_every_missing_group_is_rejected(self) -> None:
        for family in results.FAMILIES:
            frame = self.frame(family)
            for index in frame.index:
                with self.subTest(family=family, missing=index):
                    with self.assertRaisesRegex(ValueError, "missing="):
                        results.check_coverage(frame.drop(index), family)

    def test_unknown_target_is_rejected(self) -> None:
        frame = self.frame("mlp")
        frame.loc[0, "target"] = "unrecognized_target"
        with self.assertRaisesRegex(ValueError, "additional=.*unrecognized_target"):
            results.check_coverage(frame, "mlp")

    def test_partial_replay_stops_before_row_scoring_or_export(self) -> None:
        frame = self.frame("mlp").iloc[:1]
        with tempfile.TemporaryDirectory() as folder:
            with (
                patch.object(results, "read_predictions", return_value=frame),
                patch.object(results, "audit_group") as score,
            ):
                with self.assertRaisesRegex(ValueError, "missing="):
                    results.replay(
                        Path("unused"), pd.DataFrame(), "mlp", Path(folder), execute=True
                    )
            score.assert_not_called()
            self.assertEqual(list(Path(folder).iterdir()), [])


class AuditProvenanceChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.months = ["2006-01", "2006-02", "2006-03"]
        self.reference = pd.DataFrame(
            {
                "stock_id": ["a", "b", "c"] * 3,
                "target_month": np.repeat(self.months, 3),
                "y": [1.0, 2.0, 3.0] * 3,
            }
        )
        self.predictions = pd.concat(
            [
                self.reference.assign(
                    target=target,
                    input_set=results.SETS[-1],
                    prediction=[1.0, 2.0, 3.0, 1.0, 3.0, 2.0, 3.0, 2.0, 1.0],
                )
                for target in results.TARGETS["mlp"]
            ],
            ignore_index=True,
        )

    def test_fresh_fit_then_saved_verification_preserves_training_origin(self) -> None:
        with tempfile.TemporaryDirectory() as folder, patch.object(results, "MONTHS", self.months):
            source, output = Path(folder) / "source.parquet", Path(folder) / "mlp"
            self.predictions.to_parquet(source, index=False)
            run = {
                "invoked": True,
                "fit_performed": True,
                "new_fit_checkpoints": 2,
                "records": [{"manifest": {"sha256": "fixture", "content": {"epochs": 100}}}],
            }
            report = results.replay(
                source, self.reference, "mlp", output, execute=True, training_run=run
            )
            audit = json.loads((output / "audit.json").read_text(encoding="utf-8"))
            self.assertTrue(report["retrained"])
            self.assertEqual(audit["operation"], "train_then_verify")
            self.assertEqual(audit["training_origin"]["records"], run["records"])
            audit.update(
                {
                    "epochs": 100,
                    "input_count": 30,
                    "h2": False,
                    "selection": "recorded selection",
                    "historical_500_results": "earlier experiment",
                    "comparison_reference_sha256": "abc",
                    "custom_metadata": {"preserve": True},
                }
            )
            (output / "audit.json").write_text(json.dumps(audit), encoding="utf-8")
            before = {
                name: (output / name).read_bytes()
                for name in ("predictions.parquet", "monthly_ic.csv", "summary.csv", "audit.json")
            }
            results.replay(
                output / "predictions.parquet", self.reference, "mlp", output, execute=True
            )
            verified = json.loads((output / "audit_last_run.json").read_text(encoding="utf-8"))
            self.assertFalse(verified["retrained"])
            self.assertEqual(verified["operation"], "verify_saved_predictions")
            self.assertEqual(verified["training_origin"], audit["training_origin"])
            for key in (
                "epochs",
                "input_count",
                "h2",
                "selection",
                "historical_500_results",
                "comparison_reference_sha256",
                "custom_metadata",
            ):
                self.assertEqual(verified[key], audit[key])
            for name, value in before.items():
                self.assertEqual((output / name).read_bytes(), value)

    def test_legacy_predictions_do_not_invent_training_records(self) -> None:
        with tempfile.TemporaryDirectory() as folder, patch.object(results, "MONTHS", self.months):
            source, output = Path(folder) / "source.parquet", Path(folder) / "mlp"
            self.predictions.to_parquet(source, index=False)
            report = results.replay(source, self.reference, "mlp", output, execute=True)
            self.assertFalse(report["retrained"])
            self.assertEqual(report["training_origin"]["status"], "unrecorded")


if __name__ == "__main__":
    unittest.main()
