"""Training invocation, actual new fits and preserved H4 origin are distinct."""

import json
import tempfile
import unittest
from pathlib import Path

from src.team.dan import provenance


class TrainingProvenanceChecks(unittest.TestCase):
    def test_completed_manifest_is_copied_and_cache_reuse_is_not_new_fitting(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "outputs/model_results/mlp/rebuild/returns"
            (output / "parts").mkdir(parents=True)
            source = output / "predictions.parquet"
            manifest = output / "manifest.json"
            manifest.write_text(
                json.dumps({"epochs": 100, "inputs": {"h4": "fixture"}}), encoding="utf-8"
            )
            (output / "plan.json").write_text('{"total_fits": 1}', encoding="utf-8")
            before = provenance.checkpoint_snapshot([source])
            (output / "parts/fit.pkl").write_bytes(b"fixture checkpoint")
            run = provenance.collect_training_run(root, [["python", "train"]], [source], before)
            fields = provenance.execution_fields(run)
            self.assertTrue(fields["retrained"])
            record = run["records"][0]
            self.assertEqual(record["manifest"]["content"]["epochs"], 100)
            self.assertEqual(record["manifest"]["sha256"], provenance.file_sha(manifest))
            self.assertEqual(record["plan"]["content"]["total_fits"], 1)
            resumed = provenance.collect_training_run(
                root, [], [source], provenance.checkpoint_snapshot([source])
            )
            self.assertFalse(resumed["fit_performed"])
            self.assertEqual(
                provenance.execution_fields(resumed)["operation"], "resume_then_verify"
            )

    def test_missing_manifest_rejects_training_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(FileNotFoundError, "manifest missing"):
                provenance.collect_training_run(
                    Path(folder), [], [Path(folder) / "p.parquet"], set()
                )

    def test_h4_recheck_preserves_original_fit_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            (output / "audit.json").write_text(
                '{"code_sha256": "fixture", "trees": 500}', encoding="utf-8"
            )
            (output / "fold_table.csv").write_text("fold\n1\n", encoding="utf-8")
            provenance.record_h4_execution(output, fitted=True)
            trained = json.loads((output / "audit.json").read_text(encoding="utf-8"))
            self.assertTrue(trained["retrained"])
            before = (output / "audit.json").read_bytes()
            provenance.record_h4_execution(output, fitted=False)
            checked = json.loads((output / "audit_last_run.json").read_text(encoding="utf-8"))
            self.assertFalse(checked["retrained"])
            self.assertEqual(checked["training_origin"], trained["training_origin"])
            self.assertEqual((output / "audit.json").read_bytes(), before)

    def test_nested_paths_are_portable_without_losing_settings_or_hashes(self) -> None:
        record = {
            "sources": [
                {
                    "path": r"C:\Users\person\project\outputs\model_results\mlp\p.parquet",
                    "sha256": "unchanged",
                }
            ],
            "commands": [[r"C:\Users\person\Python\python.exe", "-m", "training"]],
            "manifest": {"content": {"epochs": 100, "input": "/home/person/data/panel.parquet"}},
            "external": r"\\server\private\document.json",
        }
        clean = provenance.public_record(record)
        encoded = json.dumps(clean)
        self.assertNotIn("person", encoded)
        self.assertNotIn("server", encoded)
        self.assertEqual(clean["sources"][0]["path"], "outputs/model_results/mlp/p.parquet")
        self.assertEqual(clean["sources"][0]["sha256"], "unchanged")
        self.assertEqual(clean["manifest"]["content"]["epochs"], 100)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "audit.json"
            provenance.write_audit(path, record)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), clean)

    def test_existing_project_paths_are_relative(self) -> None:
        path = provenance.PROJECT_ROOT / "outputs/model_results/mlp/predictions.parquet"
        self.assertEqual(
            provenance.public_path(path), "outputs/model_results/mlp/predictions.parquet"
        )


if __name__ == "__main__":
    unittest.main()
