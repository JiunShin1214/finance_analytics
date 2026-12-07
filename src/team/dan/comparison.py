"""Recalculate table 7 additions and Holm correction without model fitting."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.validation_analysis import holm, nw

NAMES = {
    "winsor_1_99": "winsor",
    "monthly_zscore": "zscore",
    "percentile": "percentile",
    "decile": "pairwise",
}


def calculate(root: Path) -> pd.DataFrame:
    folder = root / "outputs/model_results/mlp"
    reference = pd.read_csv(folder / "xgb_reference_monthly.csv").set_index("target_month").ic
    months = pd.period_range("2006-01", "2021-12", freq="M").astype(str)
    if (
        len(reference) != 192
        or not reference.index.is_unique
        or set(reference.index) != set(months)
    ):
        raise ValueError("Reference requires exactly 192 unique development months")
    if not np.isclose(reference.mean(), 0.11606420035587141, rtol=0, atol=1e-12):
        raise ValueError("Reference differs from table 7 starting XGB")
    original = pd.read_csv(folder / "model_comparison.csv")
    rows = (
        original[original.source.eq("recorded_test")].drop(columns="holm_p_13").to_dict("records")
    )
    if len(rows) != 7:
        raise ValueError("Seven original recorded comparisons required")
    for family in ("mlp", "catboost"):
        monthly = pd.read_csv(root / f"outputs/model_results/{family}/monthly_ic.csv")
        monthly = monthly[monthly.input_set.eq("base+h1+h3+h4")]
        for model, group in monthly.groupby("model"):
            ic = group.set_index("target_month").ic
            if len(ic) != 192 or not ic.index.is_unique or set(ic.index) != set(reference.index):
                raise ValueError("Comparison month keys differ: " + model)
            delta = ic.reindex(reference.index) - reference
            if not np.isfinite(delta).all():
                raise ValueError("Nonfinite IC difference: " + model)
            result = nw(delta)
            name = f"MLP {NAMES[model.split(':', 1)[1]]} (100)" if family == "mlp" else model
            rows.append(
                dict(
                    model=name,
                    delta_ic=result["mean"],
                    nw_t=result["t"],
                    p=result["p"],
                    source="new_test",
                )
            )
    table = pd.DataFrame(rows)
    if len(table) != 13 or table.model.duplicated().any():
        raise ValueError("Exactly 13 distinct comparisons required")
    adjusted = holm(dict(zip(table.model, table.p)))
    table["holm_p_13"] = table.model.map(adjusted)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    table = calculate(args.root.resolve())
    saved = pd.read_csv(args.root / "outputs/model_results/mlp/model_comparison.csv")
    pd.testing.assert_frame_equal(
        table.sort_values("model").reset_index(drop=True),
        saved[table.columns].sort_values("model").reset_index(drop=True),
        check_dtype=False,
        rtol=0,
        atol=1e-12,
    )
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
