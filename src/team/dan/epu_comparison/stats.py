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


def verify_predictions(folder: Path, monthly: pd.DataFrame) -> None:
    """Independently score saved predictions and compare exact keys and targets."""
    keys = ["stock_id", "target_month"]
    reference = None
    for variant in ("old", "new"):
        frame = pd.read_parquet(folder / f"{variant}_predictions.parquet")
        required = {*keys, "score", "y", "variant"}
        if not required.issubset(frame):
            raise ValueError(f"Missing prediction columns: {variant}")
        if (
            len(frame) != EXPECTED_ROWS
            or frame[keys].isna().any().any()
            or frame.duplicated(keys).any()
        ):
            raise ValueError(f"Invalid prediction keys: {variant}")
        if set(frame.variant) != {variant} or not np.isfinite(frame[["score", "y"]]).all().all():
            raise ValueError(f"Invalid prediction values: {variant}")
        frame = frame.sort_values(keys).reset_index(drop=True)
        if reference is None:
            reference = frame[keys + ["y"]]
        else:
            pd.testing.assert_frame_equal(reference, frame[keys + ["y"]], check_exact=True)
        rows = []
        for month, group in frame.groupby("target_month", sort=True):
            ic = group.score.rank(method="average").corr(group.y.rank(method="average"))
            if group.score.nunique() == 1 and group.y.nunique() > 1:
                ic = 0.0
            rows.append({"target_month": month, "n": len(group), "ic": ic})
        actual = pd.DataFrame(rows)
        expected = monthly.loc[monthly.variant.eq(variant), ["target_month", "n", "ic"]]
        pd.testing.assert_frame_equal(
            actual,
            expected.sort_values("target_month").reset_index(drop=True),
            check_dtype=False,
            rtol=1e-12,
            atol=1e-12,
        )


def save_tables(monthly: pd.DataFrame, output: Path, *, verify_existing: bool = True) -> None:
    """Write the one canonical summary/comparison schema used by fit and verification."""
    summary, comparison = calculate(monthly)
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in (("summary.csv", summary), ("comparison.csv", comparison)):
        path = output / name
        if verify_existing and path.exists():
            pd.testing.assert_frame_equal(pd.read_csv(path), frame, check_dtype=False)
        else:
            temp = path.with_suffix(".csv.tmp")
            frame.to_csv(temp, index=False)
            temp.replace(path)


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
    monthly = pd.read_csv(args.monthly_ic)
    summary, comparison = calculate(monthly)
    paths = [args.monthly_ic.parent / f"{v}_predictions.parquet" for v in ("old", "new")]
    if any(p.exists() for p in paths):
        if not all(p.exists() for p in paths):
            raise ValueError("Both old/new prediction files are required when either is present")
        verify_predictions(args.monthly_ic.parent, monthly)
        print("Saved predictions: keys, targets and 384 monthly ICs verified")
    print(summary.to_string(index=False))
    print(comparison.to_string(index=False))
    if args.output:
        save_tables(monthly, args.output)


if __name__ == "__main__":
    main()
