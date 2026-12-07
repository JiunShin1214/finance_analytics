"""Shared development inputs, fold routing, checkpoint IO and monthly scoring."""

from __future__ import annotations

import hashlib
import json
import pickle
from collections.abc import Collection
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation import base_model_runs as base
from src.evaluation import model_test as mt

from .types import Array, Config, Masks, Prepared, Record

H2_FOUR = ("debt", "policy", "policy_change", "policy_x_debt")
H2_EXTRA = ("debt_change", "rate_change", "policy_change_x_debt", "rate_change_x_debt")
INPUT_PATHS = ("panel", "eligibility", "h1_components", "base_features", "h2", "h4")


def input_sets() -> dict[str, list[str]]:
    """Baseline inputs only; H2 four/eight are separate hike-only experts."""
    original = base.input_sets("boosting")
    sets = {k: original[k] for k in ("base", "base+h1", "base+h3", "base+h1+h3")}
    core = original["base+h1+h3"]
    sets["base+h1+h3+h4"] = core + ["epu_raw", "h4_interaction"]
    return sets


def hike_months(root: Path, config: Config) -> set[str]:
    """Stored base-month rate changes; never infer policy timing from returns."""
    raw = pd.read_parquet(root / config["PATHS"]["h2"], columns=["base_month", "rate_change"])
    if not raw.base_month.between("2001-01", "2021-11").all():
        raise PermissionError("development H2 months only")
    grouped = raw.groupby("base_month").rate_change
    if not grouped.nunique().le(1).all():
        raise ValueError("rate change must be market-common within a month")
    return set(grouped.first().loc[lambda x: x > 0].index)


def blend_exante(keys: Array, baseline: Array, expert: Array) -> Array:
    """Freeze ranks over eligible stocks before joining any future outcomes."""
    if set(keys.columns) != {"stock_id", "base_month", "target_month"}:
        raise ValueError("score universe must contain keys only, no targets")
    frame = keys.copy()
    if frame.duplicated(["stock_id", "base_month"]).any():
        raise ValueError("duplicate score keys")
    frame["b"], frame["e"] = baseline, expert
    if not np.isfinite(frame[["b", "e"]].to_numpy(float)).all():
        raise ValueError("nonfinite scores")
    groups = frame.groupby("target_month")
    return (
        (95 * groups.b.rank(method="average") + 5 * groups.e.rank(method="average"))
        / (100 * (groups.stock_id.transform("size") + 1))
    ).to_numpy()


def prepare(root: Path, config: Config) -> Prepared:
    specs = base.feature_specs(config, "boosting")
    for name in H2_EXTRA:
        specs[name] = {
            "path": config["PATHS"]["h2"],
            "transform": "rank" if name == "debt_change" else "none",
        }
    prepared = mt.prepare_inputs(
        root,
        config,
        extra_features=specs,
        input_transform="rank",
        fill_missing=True,
        exclude_train_target_months=config["BASE_FEATURES"]["model_input"][
            "exclude_train_target_months"
        ],
    )
    # Common APIs also reject a panel extending into the final test period.
    data = prepared["data"]
    if not data.target_month.between("2001-01", "2021-12").all():
        raise PermissionError("development targets only")
    return prepared


def sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def training_code_hashes(root: Path) -> dict[str, str]:
    """Track extracted helpers as well as CLI modules when validating resumes."""
    return {
        path.relative_to(root).as_posix(): sha(path)
        for path in sorted((root / "src/team/dan/training").glob("*.py"))
    }


def atomic_pickle(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def train_scaler(x: Array) -> tuple[Array, Array]:
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    return mean, np.where(scale > 1e-12, scale, 1.0)


def record_scores(
    data: pd.DataFrame,
    ids: Array,
    scores: Array,
    tags: Record,
    predictions: list[pd.DataFrame],
    monthly: list[pd.DataFrame],
    *,
    active_target_months: Collection[str] = (),
) -> None:
    keys = data.iloc[ids][["stock_id", "target_month", "y"]].copy()
    keys["common"] = data.train.to_numpy(bool)[ids]
    keys["prediction"] = scores
    for k, v in tags.items():
        keys[k] = v
    predictions.append(keys)
    for scope in ("full", "common"):
        rows = keys if scope == "full" else keys.loc[keys.common]
        ic = mt.monthly_ic(
            rows.target_month.to_numpy(), rows.prediction.to_numpy(), rows.y.to_numpy()
        ).reset_index()
        for k, v in {**tags, "scope": scope}.items():
            ic[k] = v
        ic["h2_active"] = ic.target_month.isin(active_target_months)
        monthly.append(ic)


def load_pickle(path: Path) -> Record:
    with path.open("rb") as stream:
        return pickle.load(stream)


def check_manifest(output: Path, fingerprint: Record) -> None:
    manifest = output / "manifest.json"
    serialized = json.dumps(fingerprint, ensure_ascii=False, indent=2, sort_keys=True)
    if manifest.exists() and manifest.read_text(encoding="utf-8") != serialized:
        raise ValueError("resume fingerprint changed; use a new output directory")
    manifest.write_text(serialized, encoding="utf-8")


def fold_indices(
    data: pd.DataFrame, fold: Record, masks: Masks
) -> tuple[Array, Array, Array, Array]:
    # Fit in chronological order; forecast eligible stocks before outcome filtering.
    fit_ids = data.loc[masks["fit"]].sort_values(["target_month", "stock_id"]).index.to_numpy()
    inner_ids, out_ids = np.flatnonzero(masks["inner"]), np.flatnonzero(masks["out"])
    score_ids = np.flatnonzero(
        (data.year.to_numpy() == fold["valid_year"])
        & (masks["out"] | data.eligible.eq(True).fillna(False).to_numpy(bool))
    )
    return fit_ids, inner_ids, out_ids, score_ids


def active_targets(
    data: pd.DataFrame, fold: Record, masks: Masks, active_months: Collection[str]
) -> Array | list[str]:
    historical_hikes = (
        data.loc[masks["fit"] & data.base_month.isin(active_months)].groupby("target_month").size()
    )
    ready = len(historical_hikes) >= 5 and historical_hikes.ge(20).all()
    return (
        data.loc[
            (data.year == fold["valid_year"]) & data.base_month.isin(active_months),
            "target_month",
        ].unique()
        if ready
        else []
    )
