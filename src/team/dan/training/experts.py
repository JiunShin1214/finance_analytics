"""Shared historical hike-only expert routing and rank blending."""

from __future__ import annotations

from collections.abc import Collection, Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from .common import H2_EXTRA, H2_FOUR, atomic_pickle, blend_exante, load_pickle, record_scores
from .types import Array, Config, Device, FitPredictor, Masks, Record


def conditional_experts(
    data: pd.DataFrame,
    fold: Record,
    masks: Masks,
    best: Record,
    score_ids: Array,
    config: Config,
    output: Path,
    tags: Record,
    predictions: list[pd.DataFrame],
    monthly: list[pd.DataFrame],
    *,
    active_months: Collection[str],
    device: Device,
    epochs: int,
    fit_predict: FitPredictor,
    settings_key: str,
    ranking: bool = False,
    selection: str = "inherit baseline inner-selected architecture and L2",
) -> Iterator[Record]:
    """Matched four/eight experts, same hike training rows and fixed 5% mix.

    Inherit baseline-selected architecture/L2; do not select on sparse active
    outer months. Fewer than five historical hike months => baseline fallback.
    """
    gate = data.base_month.isin(active_months).to_numpy()
    train_ids = (
        data.loc[masks["fit"] & gate].sort_values(["target_month", "stock_id"]).index.to_numpy()
    )
    counts = data.iloc[train_ids].groupby("target_month").size()
    ready = len(counts) >= 5 and counts.ge(20).all()
    eligible = data.eligible.eq(True).fillna(False).to_numpy(bool)
    active = (data.year.to_numpy() == fold["valid_year"]) & eligible & gate
    active_ids = np.flatnonzero(active) if ready else np.array([], dtype=int)
    score_positions = pd.Series(np.arange(len(score_ids)), index=score_ids)
    out_ids = np.flatnonzero(masks["out"])
    out_positions = score_positions.loc[out_ids].to_numpy()
    for size, names in ((4, H2_FOUR), (8, H2_FOUR + H2_EXTRA)):
        combined = best["outer"].astype(float).copy()
        audit = {
            **tags,
            "h2_variables": size,
            "train_hike_months": len(counts),
            "train_rows": len(train_ids),
            "ready": bool(ready),
            "active_forecast_months": int(data.iloc[active_ids].target_month.nunique()),
            "h2_alpha": 0.05,
            "expert_params": best["params"],
            "selection": selection,
            "gate": "actual base-month rate_change > 0",
            "rank_universe": "base-month eligible, before outcome join",
        }
        if len(active_ids):
            cols = ["x_" + n for n in names]
            key = f"expert_fold{fold['fold']:02}_{tags['input_set']}_{tags['target']}_{size}"
            path = output / "parts" / (key + ".pkl")
            if path.exists():
                fitted = load_pickle(path)
            else:
                x = data[cols].to_numpy(float)
                fit_options = (
                    {
                        "fit_months": data.target_month.to_numpy()[train_ids],
                        "objective": tags["target"],
                    }
                    if ranking
                    else {}
                )
                _, score, model = fit_predict(
                    x[train_ids],
                    data["t_" + tags["target"]].to_numpy(float)[train_ids],
                    x[active_ids[:1]],
                    x[active_ids],
                    best["params"],
                    config[settings_key],
                    device,
                    epochs,
                    **fit_options,
                )
                fitted = dict(score=score, model=model, audit=audit)
                model["resume_metadata"] = dict(
                    fold=fold,
                    columns=cols,
                    target=tags["target"],
                    train_regime="base_month_hike",
                    chronological=True,
                )
                atomic_pickle(path, fitted)
            positions = score_positions.loc[active_ids].to_numpy()
            combined[positions] = blend_exante(
                data.iloc[active_ids][["stock_id", "base_month", "target_month"]],
                best["outer"][positions],
                fitted["score"],
            )
            forecasts = data.iloc[active_ids][["stock_id", "base_month", "target_month"]].copy()
            forecasts["baseline_score"] = best["outer"][positions]
            forecasts["h2_score"] = fitted["score"]
            forecasts["combined_score"] = combined[positions]
            forecasts.to_parquet(output / "parts" / (key + "_exante.parquet"), index=False)
        name = tags["input_set"] + f"+h2_hike{size}_5pct"
        record_scores(
            data,
            out_ids,
            combined[out_positions],
            {**tags, "input_set": name},
            predictions,
            monthly,
            active_target_months=data.iloc[active_ids].target_month.unique(),
        )
        yield audit
