"""Separate current execution from the recorded origin of trained predictions."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def public_path(value: str | Path, root: Path = PROJECT_ROOT) -> str:
    """Describe a source without publishing a machine's absolute directory."""
    text = str(value)
    windows = PureWindowsPath(text)
    posix = PurePosixPath(text)
    if not windows.is_absolute() and not posix.is_absolute():
        return text
    path = windows if windows.is_absolute() else posix
    anchor = PureWindowsPath(str(root)) if windows.is_absolute() else PurePosixPath(str(root))
    try:
        relative = path.relative_to(anchor)
        if ".." not in relative.parts:
            return relative.as_posix()
    except ValueError:
        pass
    # Historical copies of this project may live under a different checkout root.
    for index, part in enumerate(path.parts):
        if part.lower() in {"outputs", "data", "models", "src", "config", "notebook"}:
            return "/".join(path.parts[index:])
    return "<local>/" + path.name if path.name else "<local>"


def public_record(value: Any) -> Any:
    """Sanitize nested manifests, command arguments and metadata dictionary keys."""
    if isinstance(value, (str, Path)):
        return public_path(value)
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            clean_key = public_path(key) if isinstance(key, (str, Path)) else key
            if clean_key in result:
                raise ValueError("Path sanitization would merge distinct metadata keys")
            result[clean_key] = public_record(item)
        return result
    if isinstance(value, (list, tuple)):
        return [public_record(item) for item in value]
    return value


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_audit(path: Path, record: dict[str, Any]) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(public_record(record), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def write_last_run(output: Path, record: dict[str, Any]) -> None:
    """Runtime JSON is excluded by the repository's existing outputs ignore rule."""
    write_audit(output / "audit_last_run.json", record)


def checkpoint_snapshot(sources: list[Path]) -> set[Path]:
    return {path for source in sources for path in (source.parent / "parts").glob("*.pkl")}


def collect_training_run(
    root: Path, commands: list[list[str]], sources: list[Path], before: set[Path]
) -> dict[str, Any]:
    """Copy completed training manifests so provenance survives without rebuild folders."""
    records = []
    for source in sources:
        manifest = source.parent / "manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError(f"Training manifest missing; no final export: {manifest}")
        record = {
            "predictions": source.relative_to(root).as_posix(),
            "manifest": {
                "path": manifest.relative_to(root).as_posix(),
                "sha256": file_sha(manifest),
                "content": json.loads(manifest.read_text(encoding="utf-8")),
            },
        }
        plan = source.parent / "plan.json"
        if plan.is_file():
            record["plan"] = {
                "path": plan.relative_to(root).as_posix(),
                "sha256": file_sha(plan),
                "content": json.loads(plan.read_text(encoding="utf-8")),
            }
        records.append(record)
    created = checkpoint_snapshot(sources) - before
    return public_record(
        {
            "invoked": True,
            "fit_performed": bool(created),
            "new_fit_checkpoints": len(created),
            "commands": commands,
            "records": records,
        }
    )


def execution_fields(
    training_run: dict[str, Any] | None, previous: dict[str, Any] | None = None
) -> dict[str, Any]:
    run = training_run or {"invoked": False, "fit_performed": False, "records": []}
    invoked, fitted = bool(run["invoked"]), bool(run["fit_performed"])
    if fitted and not invoked:
        raise ValueError("A fit cannot be recorded without a training invocation")
    if invoked and not run["records"]:
        raise ValueError("Training invocation needs manifest records")
    previous = previous or {}
    origin = (
        {"status": "recorded", "records": run["records"]}
        if invoked
        else previous.get("training_origin", {"status": "unrecorded", "records": []})
    )
    operation = (
        "train_then_verify"
        if fitted
        else ("resume_then_verify" if invoked else "verify_saved_predictions")
    )
    return {
        "operation": operation,
        "retrained": fitted,
        "verification_operation": "rescore_saved_predictions",
        "training_run": run,
        "training_origin": origin,
    }


def record_h4_execution(output: Path, *, fitted: bool) -> None:
    path = output / "audit.json"
    audit = json.loads(path.read_text(encoding="utf-8"))
    training_run = None
    if fitted:
        folds = output / "fold_table.csv"
        training_run = {
            "invoked": True,
            "fit_performed": True,
            "records": [
                {
                    "fit_metadata": audit.copy(),
                    "fold_table": {"path": "fold_table.csv", "sha256": file_sha(folds)},
                }
            ],
        }
    current = {**audit, **execution_fields(training_run, audit)}
    if fitted:
        write_audit(path, current)
    write_last_run(output, current)
