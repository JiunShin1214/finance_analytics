"""Build the team-aligned H2 table without modifying historical artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from src.features.h2 import (
    BASE_FIRST,
    BASE_LAST,
    MODEL_FEATURES,
    REFERENCE_ARCHIVE,
    REFERENCE_SHA256,
    build_h2,
    compare_feature_tables,
    sha256,
)

OUTPUT = Path("data/processed/h2_team_20261206.parquet")
KEY = ["stock_id", "base_month"]
COLS = ["eligible", "debt_raw", *MODEL_FEATURES]
ATOL = 1e-10
RTOL = 1e-12


def validate_eligible(table, eligibility):
    if table[KEY].isna().any().any():
        raise ValueError("Missing H2 keys")

    if table.duplicated(KEY).any():
        raise ValueError("Duplicate H2 keys")

    if not table.eligible.eq(True).fillna(False).all():
        raise ValueError("Ineligible H2 rows")

    expected = eligibility.loc[
        eligibility.eligible.eq(True).fillna(False)
        & eligibility.month.between(BASE_FIRST, BASE_LAST),
        ["stock_id", "month"]
    ].rename(columns={"month": "base_month"})

    if expected.duplicated(KEY).any():
        raise ValueError("Duplicate eligibility keys")

    actual_keys = pd.MultiIndex.from_frame(
        table[KEY].astype(str)
    ).sort_values()

    expected_keys = pd.MultiIndex.from_frame(
        expected[KEY].astype(str)
    ).sort_values()

    if not actual_keys.equals(expected_keys):
        raise ValueError("H2 eligibility universe mismatch")


def run(root, execute=False):
    root = Path(root)
    cfg = yaml.safe_load(
        (root / "config/experiment.yaml").read_text(encoding="utf-8")
    )

    if cfg["FINAL_TEST_ENABLED"] is not False:
        raise PermissionError("Development data only")

    archive_path = root / REFERENCE_ARCHIVE
    historical_path = root / cfg["PATHS"]["h2"]
    target = root / OUTPUT

    archive_hash = sha256(archive_path)
    historical_hash = sha256(historical_path)

    if archive_hash != REFERENCE_SHA256:
        raise ValueError("Historical archive fingerprint mismatch")

    table, record = build_h2(root, cfg)

    eligibility_path = root / cfg["PATHS"]["eligibility"]
    eligibility = pd.read_parquet(eligibility_path)

    validate_eligible(table, eligibility)

    archive = pd.read_parquet(archive_path)

    a = archive.set_index(KEY)
    b = table.set_index(KEY)

    removed = a.index.difference(b.index)
    added = b.index.difference(a.index)
    common = a.index.intersection(b.index)

    if len(added):
        raise ValueError("Unexpected added historical keys")

    comparison = compare_feature_tables(
        b.loc[common].reset_index(),
        a.loc[common].reset_index(),
        COLS,
        atol=ATOL,
        rtol=RTOL
    )

    if not comparison["match"]:
        raise ValueError("Historical common-feature drift")

    record.update({
        "status": "TEAM_ELIGIBILITY_ALIGNED",
        "historical_file_preserved": True,
        "historical_sha256": historical_hash,
        "archive_sha256": archive_hash,
        "removed_rows": len(removed),
        "added_rows": len(added),
        "common_feature_comparison": comparison,
        "final_test_used": False,
        "historical_model_reproduction_verified": False,
        "output": OUTPUT.as_posix()
    })

    record["inputs_sha256"][cfg["PATHS"]["eligibility"]] = (
        sha256(eligibility_path)
    )

    record["code_sha256"]["src/features/h2_team.py"] = (
        sha256(root / "src/features/h2_team.py")
    )

    if target.exists():
        existing = pd.read_parquet(target)
        validate_eligible(existing, eligibility)

        check = compare_feature_tables(
            existing, table, COLS,
            atol=ATOL, rtol=RTOL
        )

        if not check["match"]:
            raise ValueError("Existing corrected H2 differs")

        print("PASS: existing corrected H2 matches")

    elif execute:
        target.parent.mkdir(parents=True, exist_ok=True)

        temp = target.with_suffix(".tmp.parquet")

        try:
            table.to_parquet(temp, index=False)

            check = compare_feature_tables(
                pd.read_parquet(temp), table, COLS
            )

            if not check["match"]:
                raise ValueError("Parquet roundtrip mismatch")

            if target.exists():
                raise FileExistsError(target)

            temp.rename(target)

        finally:
            temp.unlink(missing_ok=True)

        print("PASS: corrected H2 generated")

    else:
        print("CHECK ONLY: corrected H2 not written")

    if sha256(historical_path) != historical_hash:
        raise ValueError("Historical H2 changed")

    if sha256(archive_path) != archive_hash:
        raise ValueError("Historical archive changed")

    if target.exists():
        record["output_sha256"] = sha256(target)

        if execute:
            manifest = target.with_suffix(".manifest.json")
            manifest.write_text(
                json.dumps(record, ensure_ascii=False,
                           indent=2, default=str),
                encoding="utf-8"
            )

    print("Rows:", len(table))
    print("Removed:", len(removed))
    print("Added:", len(added))
    print("Historical H2 preserved: True")

    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    run(Path.cwd(), execute=args.execute)


if __name__ == "__main__":
    main()
