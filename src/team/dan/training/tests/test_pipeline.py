"""Routing checks without expensive fitting or final-test data."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.team.dan import h4_standalone, pipeline

# Re-export these cases so unittest discovery includes the shared connection checks.
from src.team.dan.checks import H4Checks, ResultChecks  # noqa: F401


class PipelineChecks(unittest.TestCase):
    def test_fresh_training_finishes_before_export(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            events = []
            training_run = {"invoked": True, "fit_performed": True, "records": [{"fixture": True}]}
            with (
                patch.object(pipeline, "require_backend"),
                patch.object(
                    pipeline.subprocess,
                    "run",
                    side_effect=lambda *a, **k: events.append("fit"),
                ),
                patch.object(pipeline.results, "load_reference", return_value="reference"),
                patch.object(
                    pipeline, "collect_training_run", return_value=training_run
                ) as provenance,
                patch.object(
                    pipeline.results,
                    "replay",
                    side_effect=lambda *a, **k: events.append("export"),
                ) as export,
            ):
                pipeline.main(["--root", folder, "--model", "mlp", "--execute"])
            self.assertEqual(events, ["fit", "fit", "export"])
            provenance.assert_called_once()
            self.assertIs(export.call_args.kwargs["training_run"], training_run)

    def test_missing_h4_export_has_actionable_error(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            with (
                patch("sys.argv", ["h4_standalone", "--root", folder]),
                patch.object(
                    h4_standalone.fv,
                    "load_config",
                    return_value={"H4": {"epu_lag_months": 0}},
                ),
                patch.object(h4_standalone.mt, "check_no_test"),
            ):
                with self.assertRaisesRegex(FileNotFoundError, "--fit --execute"):
                    h4_standalone.main()

    def test_empty_outputs_plan_uses_only_new_work_files(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            commands, sources = pipeline.training_commands(root, "mlp", "cpu")
            self.assertEqual(len(commands), 2)
            self.assertIn("--without-h2", commands[0])
            self.assertIn(
                str(root / "outputs/model_results/mlp/rebuild/returns/prepared.pkl"),
                commands[1],
            )
            self.assertEqual(len(sources), 2)
            self.assertFalse((root / "outputs").exists())

    def test_existing_results_do_not_fit(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "outputs/model_results/mlp"
            output.mkdir(parents=True)
            for name in pipeline.RESULT_FILES:
                (output / name).touch()
            with (
                patch.object(pipeline.results, "load_reference", return_value="reference"),
                patch.object(pipeline.results, "replay") as replay,
                patch.object(pipeline.subprocess, "run") as run,
                patch.object(pipeline, "require_backend") as check,
            ):
                pipeline.main(["--root", folder, "--model", "mlp", "--execute"])
            run.assert_not_called()
            check.assert_not_called()
            replay.assert_called_once()
            self.assertIsNone(replay.call_args.kwargs["training_run"])

    def test_partial_exports_stop_before_any_work(self) -> None:
        for family in ("mlp", "catboost", "ebm", "h4"):
            for filename in (*pipeline.RESULT_FILES, "term_importance.csv"):
                with (
                    self.subTest(family=family, file=filename),
                    tempfile.TemporaryDirectory() as folder,
                ):
                    output = Path(folder) / "outputs/model_results" / family
                    output.mkdir(parents=True)
                    path = output / filename
                    path.write_bytes(b"preserve this file")
                    with (
                        patch.object(pipeline, "require_backend") as backend,
                        patch.object(pipeline.subprocess, "run") as run,
                        patch.object(pipeline.results, "load_reference") as prepare,
                        patch.object(pipeline.results, "replay") as replay,
                        patch.object(h4_standalone, "main") as h4,
                    ):
                        with self.assertRaisesRegex(FileExistsError, "No training started"):
                            pipeline.main(["--root", folder, "--model", family, "--execute"])
                    for mocked in (backend, run, prepare, replay, h4):
                        mocked.assert_not_called()
                    self.assertEqual(path.read_bytes(), b"preserve this file")
                    self.assertEqual(list(output.iterdir()), [path])

    def test_each_missing_required_file_is_rejected(self) -> None:
        for missing in pipeline.RESULT_FILES:
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as folder:
                output = Path(folder)
                for name in pipeline.RESULT_FILES:
                    if name != missing:
                        (output / name).touch()
                with self.assertRaisesRegex(FileExistsError, missing):
                    pipeline.check_output_folder(output)

    def test_work_directory_alone_can_resume(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            (output / "rebuild").mkdir()
            self.assertFalse(pipeline.check_output_folder(output))

    def test_missing_backend_stops_before_child_process(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            with (
                patch.object(
                    pipeline, "require_backend", side_effect=RuntimeError("missing package")
                ),
                patch.object(pipeline.subprocess, "run") as run,
            ):
                with self.assertRaisesRegex(RuntimeError, "missing package"):
                    pipeline.main(["--root", folder, "--model", "catboost", "--execute"])
            run.assert_not_called()
            self.assertFalse((Path(folder) / "outputs").exists())


if __name__ == "__main__":
    unittest.main()
