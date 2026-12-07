"""Build development H4 inputs with same-month EPU and check saved inputs.

No price exclusion, winsorization, target join or model fitting is performed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .results import check_path, file_sha

KEYS = ["stock_id", "base_month"]
FIRST, LAST = "2000-12", "2021-11"
SOURCE = Path("data/raw/external_data/Korea_Overall_EPU.xlsx")
REFERENCE = Path("data/processed/h4_epu_current.parquet")


def month_strings(values: pd.Series | pd.Index) -> pd.Index:
    return pd.PeriodIndex(values, freq="M").astype(str)


def build(momentum: pd.DataFrame, epu: pd.DataFrame) -> pd.DataFrame:
    from src.features.h4 import build_h4

    index = epu[["epu_month", "epu_raw"]].copy()
    index["epu_month"] = month_strings(index.epu_month)
    index["base_month"] = index.epu_month
    return build_h4(momentum, index, (FIRST, LAST))


def compare(result: pd.DataFrame, existing: pd.DataFrame) -> dict:
    report = {"generated_rows": len(result), "existing_rows": len(existing)}
    duplicate_rows = int(existing.duplicated(KEYS).sum())
    report["existing_duplicate_rows"] = duplicate_rows
    if duplicate_rows:
        report["passed"] = False
        return report
    joined = result.merge(
        existing,
        on=KEYS,
        how="outer",
        suffixes=("_new", "_saved"),
        indicator=True,
        validate="one_to_one",
    )
    report.update(
        missing_in_existing=int(joined._merge.eq("left_only").sum()),
        additional_in_existing=int(joined._merge.eq("right_only").sum()),
    )
    common = joined.loc[joined._merge.eq("both")]
    comparisons = {}
    for name in ["mom", "epu_raw", "h4_interaction"]:
        new, old = common[name + "_new"].to_numpy(float), common[name + "_saved"].to_numpy(float)
        valid = np.isfinite(new) & np.isfinite(old)
        comparisons[name] = {
            "nan_pattern_mismatches": int((np.isnan(new) != np.isnan(old)).sum()),
            "value_mismatches": int(
                (~np.isclose(new, old, rtol=0, atol=1e-12, equal_nan=True)).sum()
            ),
            "max_abs_error": (
                float(np.abs(new[valid] - old[valid]).max()) if valid.any() else None
            ),
        }
    for name in ["epu_month", "h4_available", "h4_exclusion_reason"]:
        a, b = common[name + "_new"], common[name + "_saved"]
        comparisons[name] = {"value_mismatches": int((~(a.eq(b) | (a.isna() & b.isna()))).sum())}
    report["columns"] = comparisons
    report["passed"] = (
        not report["missing_in_existing"]
        and not report["additional_in_existing"]
        and all(
            not c["value_mismatches"] and not c.get("nan_pattern_mismatches", 0)
            for c in comparisons.values()
        )
    )
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--audit-output", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    source = args.source or root / SOURCE
    # Common H1 components retain raw MOM and its availability flag.
    momentum_path = root / "data/processed/h1_components.parquet"
    for path in (source, momentum_path):
        check_path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
    from src.h4.features.epu import load_epu_index

    result = build(pd.read_parquet(momentum_path), load_epu_index(source))
    reference = root / REFERENCE
    report = {
        "definition": "EPU(t), raw MOM(t), EPU(t)*MOM(t)",
        "source": str(source),
        "source_sha256": file_sha(source),
        "momentum_sha256": file_sha(momentum_path),
        "rows": len(result),
        "first_base_month": str(result.base_month.min()),
        "last_base_month": str(result.base_month.max()),
        "target_independent": True,
        "price_filter": None,
        "winsorization": None,
        "historical_release_dates_verified": False,
    }
    if reference.exists():
        report["existing_comparison"] = compare(result, pd.read_parquet(reference))
        report["existing_sha256"] = file_sha(reference)
    if args.execute:
        if args.output is None:
            raise ValueError(
                "An explicit new --output path is required; existing inputs are preserved"
            )
        if args.output.exists():
            raise FileExistsError(args.output)
        if report.get("existing_comparison", {}).get("passed") is False:
            raise ValueError("Saved current-month input differs: " + json.dumps(report))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_parquet(args.output, index=False)
        report["output_sha256"] = file_sha(args.output)
    if args.audit_output:
        if args.audit_output.exists():
            raise FileExistsError(args.audit_output)
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        args.audit_output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report.get("existing_comparison", {}).get("passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
