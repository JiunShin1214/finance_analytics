"""Recalculate the EPU comparison from saved development-month ICs, without fitting."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

MONTHS = pd.period_range("2006-01", "2021-12", freq="M").astype(str)
EXPECTED_ROWS = 133_876
HAC_LAG = 4


def calculate(monthly: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reject incomplete/mismatched samples before computing paired statistics."""
    required = {"variant", "target_month", "ic", "n"}
    if not required.issubset(monthly.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(monthly.columns))}")
    if set(monthly.variant) != {"old", "new"}:
        raise ValueError("Exactly old and new variants are required")
    if monthly.duplicated(["variant", "target_month"]).any():
        raise ValueError("Duplicate variant/month")
    if not np.isfinite(monthly[["ic", "n"]].to_numpy(float)).all():
        raise ValueError("Non-finite IC or row count")
    if (monthly.ic.abs() > 1).any() or (monthly.n < 2).any():
        raise ValueError("Invalid IC or row count")
    if not monthly.n.eq(monthly.n.astype(int)).all():
        raise ValueError("Row counts must be integers")
    for _, group in monthly.groupby("variant"):
        if list(group.target_month.sort_values()) != list(MONTHS):
            raise ValueError("Expected all 192 months in 2006-2021")
        if int(group.n.sum()) != EXPECTED_ROWS:
            raise ValueError("Expected 133876 scored rows per variant")
    counts = monthly.pivot(index="target_month", columns="variant", values="n")
    if not counts.old.equals(counts.new):
        raise ValueError("Monthly scored row counts differ")
    wide = monthly.pivot(index="target_month", columns="variant", values="ic")
    delta = (wide.new - wide.old).to_numpy()
    centered = delta - delta.mean()
    count = len(delta)
    variance = float(centered @ centered / count)
    for lag in range(1, HAC_LAG + 1):
        variance += 2 * (1 - lag / (HAC_LAG + 1)) * float(centered[lag:] @ centered[:-lag] / count)
    se = np.sqrt(max(variance, 0) / count)
    if se == 0:
        raise ValueError("Paired HAC standard error is zero; t-test is undefined")
    statistic = float(delta.mean() / se)
    comparison = pd.DataFrame(
        [
            {
                "new_minus_old_mean_ic": float(delta.mean()),
                "hac_lag": HAC_LAG,
                "t": statistic,
                "p_two_sided": float(2 * student_t.sf(abs(statistic), count - 1)),
                "df": count - 1,
                "months": count,
                "multiple_testing": "none_single_comparison",
            }
        ]
    )
    summary = monthly.groupby("variant", sort=False).ic.agg(["count", "mean", "std"])
    summary = summary.rename(columns={"count": "months", "mean": "mean_ic", "std": "std_ic"})
    summary["rows"] = EXPECTED_ROWS
    summary["icir"] = summary.mean_ic / summary.std_ic
    return summary.reset_index(), comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("monthly_ic", type=Path)
    parser.add_argument(
        "--output", type=Path, help="Optional separate directory for recomputed CSVs"
    )
    args = parser.parse_args()
    summary, comparison = calculate(pd.read_csv(args.monthly_ic))
    print(summary.to_string(index=False))
    print(comparison.to_string(index=False))
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        for name, frame in (("summary.csv", summary), ("comparison.csv", comparison)):
            path = args.output / name
            if path.exists():
                pd.testing.assert_frame_equal(pd.read_csv(path), frame, check_dtype=False)
            else:
                frame.to_csv(path, index=False)


if __name__ == "__main__":
    main()
