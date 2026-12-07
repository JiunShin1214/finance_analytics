"""Validate saved development predictions and replay common monthly scoring.

No estimator is trained or loaded. H2 expert variants are outside this module.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .provenance import execution_fields, public_path, public_record, write_audit, write_last_run
from .provenance import file_sha as file_sha

KEYS = ["stock_id", "target_month"]
SETS = ("base", "base+h1", "base+h3", "base+h1+h3", "base+h1+h3+h4")
MONTHS = pd.period_range("2006-01", "2021-12", freq="M").astype(str).tolist()
FAMILIES = ("mlp", "catboost", "ebm")
TARGETS = {
    "mlp": ("winsor_1_99", "monthly_zscore", "percentile", "decile"),
    "catboost": ("winsor_1_99", "monthly_zscore"),
    "ebm": ("winsor_1_99", "monthly_zscore"),
}


def check_coverage(frame: pd.DataFrame, family: str) -> dict:
    inputs = (SETS[-1],) if family == "mlp" else SETS
    expected = {(target, name) for target in TARGETS[family] for name in inputs}
    observed = set(frame[["target", "input_set"]].itertuples(index=False, name=None))
    missing, additional = sorted(expected - observed), sorted(observed - expected)
    if missing or additional:
        raise ValueError(
            f"Incomplete or unexpected {family} result coverage: "
            f"missing={missing}; additional={additional}"
        )
    return {"expected_groups": len(expected), "observed_groups": len(observed)}


def check_path(path: Path) -> None:
    if "test_2022_2025__" in str(path).lower() or "/data/final/" in path.as_posix().lower():
        raise PermissionError("Test data is outside this task")


def load_reference(root: Path) -> pd.DataFrame:
    from src.evaluation import final_validation as fv
    from src.evaluation import model_test as mt

    config = fv.load_config(root)
    return check_reference(mt.validation_rows(fv.prepare(root, config, log=lambda _: None), config))


def check_reference(frame: pd.DataFrame) -> pd.DataFrame:
    required = [*KEYS, "y"]
    if not set(required) <= set(frame):
        raise ValueError("Reference needs stock_id, target_month and y")
    result = frame[required].copy()
    result["stock_id"] = result.stock_id.astype("string")
    result["target_month"] = result.target_month.astype("string")
    if result[KEYS].isna().any().any() or result.duplicated(KEYS).any():
        raise ValueError("Reference keys must be nonmissing and unique")
    if sorted(result.target_month.unique()) != MONTHS:
        raise ValueError("Reference must cover exactly 2006-01 through 2021-12")
    if not np.isfinite(result.y.to_numpy(float)).all():
        raise ValueError("Reference targets must be finite")
    return result.sort_values(KEYS).reset_index(drop=True)


def audit_group(group: pd.DataFrame, reference: pd.DataFrame) -> tuple[dict, pd.DataFrame | None]:
    group = group.copy()
    for name in KEYS:
        group[name] = group[name].astype("string")
    null_keys = int(group[KEYS].isna().any(axis=1).sum())
    duplicate_rows = int(group.duplicated(KEYS).sum())
    outside = int((~group.target_month.isin(MONTHS)).sum())
    present = group[KEYS].drop_duplicates()
    join = reference[KEYS].merge(present, on=KEYS, how="outer", indicator=True)
    report = dict(
        rows=len(group),
        unique_keys=len(present),
        null_key_rows=null_keys,
        duplicate_key_rows=duplicate_rows,
        outside_period_rows=outside,
        missing_keys=int(join._merge.eq("left_only").sum()),
        additional_keys=int(join._merge.eq("right_only").sum()),
        months=int(group.target_month.nunique()),
        first_month=str(group.target_month.min()),
        last_month=str(group.target_month.max()),
    )
    report["nonfinite_scores"] = int(
        (~np.isfinite(pd.to_numeric(group.prediction, errors="coerce"))).sum()
    )
    report["key_match"] = not any(
        report[k]
        for k in (
            "null_key_rows",
            "duplicate_key_rows",
            "outside_period_rows",
            "missing_keys",
            "additional_keys",
            "nonfinite_scores",
        )
    )
    if not report["key_match"]:
        report["status"] = "failed"
        return report, None
    joined = reference.merge(
        group[[*KEYS, "prediction"] + (["y"] if "y" in group else [])],
        on=KEYS,
        how="left",
        validate="one_to_one",
        suffixes=("", "_saved"),
    )
    if "y_saved" in joined:
        delta = np.abs(joined.y.to_numpy(float) - joined.y_saved.to_numpy(float))
        report["saved_target_max_abs_error"] = float(delta.max())
        report["saved_target_mismatch_rows"] = int(
            (~np.isclose(joined.y, joined.y_saved, rtol=0, atol=1e-12)).sum()
        )
    report["status"] = (
        "passed" if not report.get("saved_target_mismatch_rows", 0) else "target_mismatch"
    )
    return report, joined


def read_predictions(source: Path, family: str) -> pd.DataFrame:
    check_path(source)
    if not source.is_file():
        raise FileNotFoundError(source)
    frame = pd.read_parquet(source)
    if {"score", "model"} <= set(frame) and "prediction" not in frame:
        names = frame.model.astype("string")
        if names.isna().any() or not names.str.startswith(family + ":").all():
            raise ValueError("Canonical model names must identify family and target")
        frame["target"] = names.str.split(":", n=1).str[1]
        frame = frame.rename(columns={"score": "prediction"})
    required = {*KEYS, "input_set", "target", "prediction"}
    if not required <= set(frame):
        raise ValueError("Missing source columns: " + str(sorted(required - set(frame))))
    for column in ("target", "input_set"):
        values = frame[column].astype("string").str.strip()
        if values.isna().any() or values.eq("").any():
            raise ValueError("Unnamed source field: " + column)
        frame[column] = values
    unknown = set(frame.input_set) - set(SETS)
    if any("+h2_" not in name for name in unknown):
        raise ValueError("Unknown non-H2 input sets: " + str(sorted(unknown)))
    return frame


def replay(
    source: Path | list[Path],
    reference: pd.DataFrame,
    family: str,
    output: Path,
    *,
    execute: bool,
    training_run: dict[str, Any] | None = None,
) -> dict:
    from src.evaluation import model_test as mt

    sources = [source] if isinstance(source, Path) else source
    frame = pd.concat([read_predictions(path, family) for path in sources], ignore_index=True)
    source_rows = len(frame)
    # H2-containing variants are neither evaluated nor exported.
    frame = frame.loc[frame.input_set.isin(SETS)].copy()
    if frame.empty:
        raise ValueError("No permitted input sets")
    coverage = check_coverage(frame, family)
    audits, scores, monthly = [], [], []
    for (target, input_set), group in frame.groupby(["target", "input_set"], sort=True):
        model = f"{family}:{target}"
        report, joined = audit_group(group, reference)
        report.update(model=model, input_set=input_set, target=target)
        if joined is not None and report["status"] == "passed":
            table = mt.monthly_ic(
                joined.target_month.to_numpy(),
                joined.prediction.to_numpy(float),
                joined.y.to_numpy(float),
            ).reset_index()
            if sorted(table.target_month.tolist()) != MONTHS or not np.isfinite(table.ic).all():
                raise ValueError(
                    "Monthly IC is undefined or incomplete: " + model + ":" + input_set
                )
            report.update(
                mean_ic=float(table.ic.mean()), icir=float(table.ic.mean() / table.ic.std(ddof=1))
            )
            monthly.append(
                table.assign(model=model, input_set=input_set)[
                    ["target_month", "model", "input_set", "n", "ic"]
                ]
            )
            scores.append(
                joined.rename(columns={"prediction": "score"}).assign(
                    model=model, input_set=input_set
                )[[*KEYS, "model", "input_set", "score"]]
            )
        audits.append(report)
    result = dict(
        family=family,
        sources=[{"path": public_path(path), "sha256": file_sha(path)} for path in sources],
        source_rows=source_rows,
        evaluated_rows=len(frame),
        excluded_h2_rows=source_rows - len(frame),
        reference_rows=len(reference),
        groups=audits,
        coverage=coverage,
        final_test_used=False,
        scope=(
            "Saved prediction cohort and rescoring only; "
            "training input equivalence is not certified"
        ),
        passed=all(r["status"] == "passed" for r in audits),
        **execution_fields(training_run),
    )
    if execute:
        if not result["passed"]:
            raise ValueError(
                "Prediction audit failed; no accepted result is exported: " + json.dumps(result)
            )
        monthly_frame = pd.concat(monthly, ignore_index=True)
        score_frame = pd.concat(scores, ignore_index=True)
        names = ("predictions.parquet", "monthly_ic.csv", "audit.json")
        present = [(output / name).exists() for name in names]
        if any(present):
            if not all(present):
                raise FileExistsError(
                    "Incomplete existing export; preserve and inspect: " + str(output)
                )
            prior = pd.read_parquet(output / "predictions.parquet")
            pd.testing.assert_frame_equal(
                prior.sort_values(["model", "input_set", *KEYS]).reset_index(drop=True),
                score_frame.sort_values(["model", "input_set", *KEYS]).reset_index(drop=True),
                check_dtype=False,
                check_exact=True,
            )
            old_monthly = pd.read_csv(output / "monthly_ic.csv")
            pd.testing.assert_frame_equal(
                old_monthly.sort_values(["model", "input_set", "target_month"]).reset_index(
                    drop=True
                ),
                monthly_frame.sort_values(["model", "input_set", "target_month"]).reset_index(
                    drop=True
                ),
                check_dtype=False,
                rtol=0,
                atol=1e-12,
            )
            result["existing_export_verified"] = True
            previous = json.loads((output / "audit.json").read_text(encoding="utf-8"))
            result.update(execution_fields(training_run, previous))
            result["source_provenance"] = previous.get(
                "source_provenance", previous.get("sources", [])
            )
            result = public_record({**previous, **result})
            write_last_run(output, result)
            return result
        output.mkdir(parents=True, exist_ok=True)
        monthly_frame.to_csv(output / "monthly_ic.csv", index=False)
        score_frame.to_parquet(output / "predictions.parquet", index=False)
        pd.DataFrame(audits).to_csv(output / "summary.csv", index=False)
        write_audit(output / "audit.json", result)
        write_last_run(output, result)
    return public_record(result)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=FAMILIES, required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    output = args.output or root / "outputs/model_results" / args.model
    source = args.source or [output / "predictions.parquet"]
    if any(not path.is_file() for path in source):
        raise FileNotFoundError(
            "Predictions missing. Use src.team.dan.pipeline --model "
            + args.model
            + " --execute to train from data, or pass --source."
        )
    result = replay(source, load_reference(root), args.model, output, execute=args.execute)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
