"""Write training predictions, curves and historical H2 paired summaries."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.evaluation import model_test as mt

from .common import load_pickle


def write_training_results(
    output: Path, predictions: list[pd.DataFrame], monthly: list[pd.DataFrame]
) -> None:
    pd.concat(predictions, ignore_index=True).to_parquet(
        output / "predictions.parquet", index=False
    )
    curves = []
    for path in sorted((output / "parts").glob("*.pkl")):
        saved = load_pickle(path)
        for point in saved["model"].get("curve", []):
            curves.append(dict(part=path.stem, **point))
    pd.DataFrame(curves).to_csv(output / "epoch_diagnostics.csv", index=False)
    table = pd.concat(monthly, ignore_index=True)
    summary = []
    for (name, target, scope), group in table.groupby(["input_set", "target", "scope"]):
        for period, subset in (("all", group), ("active_ready", group.loc[group.h2_active])):
            summary.append(
                dict(
                    input_set=name,
                    target=target,
                    scope=scope,
                    period=period,
                    **mt.metrics(subset.ic),
                )
            )
    pd.DataFrame(summary).to_csv(output / "summary.csv", index=False)
    deltas = []
    for (target, scope), group in table.groupby(["target", "scope"]):
        wide = group.pivot(index="target_month", columns="input_set", values="ic")
        for name in wide:
            if "+h2_hike" not in name:
                continue
            reference = name.split("+h2_hike")[0]
            paired = wide[[reference, name]].dropna()
            delta = paired[name] - paired[reference]
            deltas.append(
                dict(
                    target=target,
                    scope=scope,
                    input_set=name,
                    reference=reference,
                    period="all",
                    months=len(paired),
                    delta_mean_ic=float(delta.mean()),
                    positive_delta_months=int(delta.gt(0).sum()),
                )
            )
            active_dates = group.loc[group.h2_active, "target_month"].unique()
            active_delta = delta.loc[delta.index.isin(active_dates)]
            deltas.append(
                dict(
                    target=target,
                    scope=scope,
                    input_set=name,
                    reference=reference,
                    period="active_ready",
                    months=len(active_delta),
                    delta_mean_ic=float(active_delta.mean()),
                    positive_delta_months=int(active_delta.gt(0).sum()),
                )
            )
    pd.DataFrame(deltas).to_csv(output / "h2_paired_deltas.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False), flush=True)
