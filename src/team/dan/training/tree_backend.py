"""Fixed-round CatBoost and EBM estimator adapters."""

from __future__ import annotations

import time

import numpy as np

from .types import Array, Config, Device, FitResult, Record, Scorer


def candidate_grid(model: str) -> list[Record]:
    if model == "catboost":
        return [dict(depth=depth, l2_leaf_reg=3.0) for depth in (3, 5)]
    return [dict(interactions=count, max_leaves=3) for count in (0, 10)]


def fit_predict(
    x: Array,
    y: Array,
    inner_x: Array,
    out_x: Array,
    params: Record,
    settings: Config,
    device: Device,
    epochs: int,
    *,
    inner_scorer: Scorer | None = None,
) -> FitResult:
    started = time.perf_counter()
    if settings["model"] == "catboost":
        from catboost import CatBoostRegressor

        estimator = CatBoostRegressor(
            iterations=epochs,
            learning_rate=0.01,
            loss_function="RMSE",
            random_seed=42,
            thread_count=settings["threads"],
            task_type="CPU",
            allow_writing_files=False,
            use_best_model=False,
            verbose=False,
            **params,
        )
    else:
        from interpret.glassbox import ExplainableBoostingRegressor

        estimator = ExplainableBoostingRegressor(
            max_rounds=epochs,
            learning_rate=0.01,
            outer_bags=1,
            validation_size=0,
            early_stopping_rounds=0,
            smoothing_rounds=0,
            interaction_smoothing_rounds=0,
            max_bins=256,
            max_interaction_bins=32,
            random_state=42,
            n_jobs=settings["threads"],
            **params,
        )
    # Thread backend avoids Windows joblib ASCII resource-tracker path failures.
    from joblib import parallel_backend

    with parallel_backend("threading", n_jobs=settings["threads"]):
        estimator.fit(x, y)
    inner, outer = estimator.predict(inner_x), estimator.predict(out_x)
    if not np.isfinite(inner).all() or not np.isfinite(outer).all():
        raise ValueError("nonfinite prediction")
    seconds = time.perf_counter() - started
    print(f"  fit complete: {seconds:.1f}s, rows={len(x)}, params={params}", flush=True)
    return (
        inner,
        outer,
        dict(
            estimator=estimator,
            params=params,
            settings=settings,
            epochs=epochs,
            stop_reason="fixed_round_budget_no_early_stopping",
            seconds=seconds,
            curve=[],
        ),
    )
