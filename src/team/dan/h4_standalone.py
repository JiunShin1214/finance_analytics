"""H4-only OLS, Ridge and LightGBM on the common development cohort.

The pipeline replays saved predictions. Fitting requires --fit explicitly.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge

from src.evaluation import final_validation as fv
from src.evaluation import model_test as mt
from src.evaluation.validation_analysis import holm, nw
from src.models.boosting import lgb_params

from .provenance import record_h4_execution
from .results import KEYS, MONTHS, audit_group, check_reference, file_sha
from .training.types import (
    Array,
    Config,
    Prepared,
)

FEATURES = ["x_epu_raw", "x_h4_interaction"]
INPUT_SET = "h4_only"
INNER_MONTHS = 12
LGB_DEPTH = 3
LGB_LEARNING_RATE = 0.01
LGB_ROUNDS = 500
LGB_THREADS = 2
MODEL_NAMES = (
    "h4_ols:monthly_zscore",
    "h4_ridge:monthly_zscore",
    "h4_lgb_reg:monthly_zscore",
)


def standardize(fit: Array, *others: Array) -> list[Array]:
    mean, scale = fit.mean(axis=0), fit.std(axis=0, ddof=0)
    scale = np.where(scale > 0, scale, 1.0)
    return [(x - mean) / scale for x in (fit, *others)]


def score(months: Array, prediction: Array, y: Array) -> pd.DataFrame:
    table = mt.monthly_ic(months, prediction, y).reset_index()
    if not np.isfinite(table.ic.to_numpy(float)).all():
        raise ValueError("Monthly IC is undefined; inspect constant scores or missing predictions")
    return table


def fit_models(prepared: Prepared, config: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    import lightgbm as lgb

    data = prepared["data"]
    if not data.target_month.between("2001-01", "2021-12").all():
        raise PermissionError("Development months only")
    x = data[FEATURES].to_numpy(float)
    if not np.isfinite(x).all():
        raise ValueError("Common prepared H4 inputs must already be finite")
    lambdas = list(config["MODEL_GRID"]["ridge_lambdas"])
    predictions, records = [], []
    for fold in mt.plan_folds(config["MODEL_GRID"]):
        masks = mt.fold_rows(prepared, fold, inner_scope="common")
        fit, inner, outer = (masks[k] for k in ("fit", "inner", "out"))
        if (
            not data.loc[fit, "target_month"].max()
            < data.loc[inner, "target_month"].min()
            < data.loc[outer, "target_month"].min()
        ):
            raise ValueError("Fold chronology differs")
        train_x, inner_x, out_x = standardize(x[fit], x[inner], x[outer])
        y = data.t_monthly_zscore.to_numpy(float)[fit]
        if not np.isfinite(y).all():
            raise ValueError("Training target is not finite")
        candidates = []
        for value in lambdas:
            model = Ridge(alpha=float(value) * len(y), fit_intercept=True).fit(train_x, y)
            ic = score(
                data.target_month.to_numpy()[inner],
                model.predict(inner_x),
                data.y.to_numpy()[inner],
            )
            if len(ic) != INNER_MONTHS:
                raise ValueError("Ridge requires all 12 inner months")
            candidates.append((float(ic.ic.mean()), float(value), model))
        best_ic, chosen_lambda, ridge = max(candidates, key=lambda t: (t[0], t[1]))
        ols = LinearRegression(fit_intercept=True).fit(train_x, y)
        params = lgb_params(
            "lgb_reg",
            "mse",
            LGB_DEPTH,
            LGB_LEARNING_RATE,
            device="cpu",
            n_threads=LGB_THREADS,
        )
        booster = lgb.train(params, lgb.Dataset(train_x, label=y), num_boost_round=LGB_ROUNDS)
        models = [ols, ridge, booster]
        for name, model in zip(MODEL_NAMES, models):
            pred = model.predict(out_x)
            if not np.isfinite(pred).all():
                raise ValueError("Nonfinite predictions: " + name)
            frame = data.loc[outer, [*KEYS, "y"]].copy()
            predictions.append(frame.assign(model=name, input_set=INPUT_SET, score=pred))
            records.append(
                dict(
                    model=name,
                    fold=fold["fold"],
                    train_first=str(data.loc[fit, "target_month"].min()),
                    train_last=str(data.loc[fit, "target_month"].max()),
                    inner_first=str(data.loc[inner, "target_month"].min()),
                    inner_last=str(data.loc[inner, "target_month"].max()),
                    outer_first=str(frame.target_month.min()),
                    outer_last=str(frame.target_month.max()),
                    train_rows=int(fit.sum()),
                    score_rows=int(outer.sum()),
                    ridge_lambda=chosen_lambda if name == MODEL_NAMES[1] else None,
                    ridge_inner_ic=best_ic if name == MODEL_NAMES[1] else None,
                )
            )
        print(
            f"Fold {fold['fold']}/{len(mt.plan_folds(config['MODEL_GRID']))} complete; "
            f"Ridge lambda={chosen_lambda}",
            flush=True,
        )
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(records)


def validate(
    predictions: pd.DataFrame, reference: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if set(predictions.model) != set(MODEL_NAMES) or set(predictions.input_set) != {INPUT_SET}:
        raise ValueError("Unexpected models or inputs")
    monthly, summaries = [], []
    for name, group in predictions.groupby("model"):
        audit, joined = audit_group(group.rename(columns={"score": "prediction"}), reference)
        if audit["status"] != "passed":
            raise ValueError(json.dumps(audit))
        table = score(
            joined.target_month.to_numpy(),
            joined.prediction.to_numpy(),
            joined.y.to_numpy(),
        )
        if sorted(table.target_month.tolist()) != MONTHS:
            raise ValueError("Incomplete monthly IC")
        monthly.append(
            table.assign(model=name, input_set=INPUT_SET)[
                ["target_month", "model", "input_set", "n", "ic"]
            ]
        )
        summaries.append(
            dict(
                model=name,
                input_set=INPUT_SET,
                mean_ic=float(table.ic.mean()),
                icir=float(table.ic.mean() / table.ic.std(ddof=1)),
                **audit,
            )
        )
    return pd.concat(monthly, ignore_index=True), pd.DataFrame(summaries)


def mean_ic_tests(monthly: pd.DataFrame) -> pd.DataFrame:
    records = {name: nw(g.sort_values("target_month").ic) for name, g in monthly.groupby("model")}
    adjusted = holm({name: r["p"] for name, r in records.items()})
    return pd.DataFrame(
        [dict(model=name, **r, holm_p=adjusted[name]) for name, r in records.items()]
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    out = args.output or root / "outputs/model_results/h4"
    config = fv.load_config(root)
    mt.check_no_test(config)
    if int(config["H4"]["epu_lag_months"]) != 0:
        raise ValueError("Same-base-month EPU required")
    if args.fit and not args.execute:
        parser.error("Fitting requires --fit --execute")
    if args.fit and (out / "predictions.parquet").exists():
        raise FileExistsError("Preserve existing results; use a new --output folder")
    if not args.fit:
        required = [out / name for name in ("audit.json", "predictions.parquet", "monthly_ic.csv")]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "Saved H4 results missing: "
                + ", ".join(missing)
                + ". Run --fit --execute with a new output folder first."
            )
        prior = json.loads((out / "audit.json").read_text(encoding="utf-8"))
        if not prior.get("h4_sha256"):
            raise ValueError(
                "Saved H4 audit lacks h4_sha256; preserve this folder and inspect its provenance."
            )
        if prior["h4_sha256"] != file_sha(root / config["PATHS"]["h4"]):
            raise ValueError(
                "Saved H4 input changed; preserve results and inspect before refitting"
            )
    h4 = pd.read_parquet(root / config["PATHS"]["h4"], columns=["base_month", "epu_month"])
    if not h4.base_month.astype(str).eq(h4.epu_month.astype(str)).all():
        raise ValueError("H4 EPU month is not the base month")
    prepared = fv.prepare(root, config, log=print)
    reference = check_reference(mt.validation_rows(prepared, config))
    if args.fit:
        predictions, folds = fit_models(prepared, config)
    else:
        predictions = pd.read_parquet(out / "predictions.parquet")
    monthly, summary = validate(predictions, reference)
    if args.execute:
        out.mkdir(parents=True, exist_ok=True)
        if args.fit:
            predictions[[*KEYS, "model", "input_set", "score"]].to_parquet(
                out / "predictions.parquet", index=False
            )
            monthly.to_csv(out / "monthly_ic.csv", index=False)
            summary.to_csv(out / "summary.csv", index=False)
            folds.to_csv(out / "fold_table.csv", index=False)
            audit = dict(
                passed=True,
                reference_rows=len(reference),
                months=len(MONTHS),
                folds=len(mt.plan_folds(config["MODEL_GRID"])),
                features=FEATURES,
                target="monthly_zscore",
                missing="common zero-filled inputs; targets not filled",
                input_transform=(
                    "H4 EPU and interaction unchanged by common rank preprocessing; "
                    "fit-only standardization"
                ),
                fit_years="common fold fit rows; inner year reserved; no refit after selection",
                ridge_lambdas=config["MODEL_GRID"]["ridge_lambdas"],
                ridge_alpha="lambda * fit rows",
                lgbm=lgb_params(
                    "lgb_reg",
                    "mse",
                    LGB_DEPTH,
                    LGB_LEARNING_RATE,
                    device="cpu",
                    n_threads=LGB_THREADS,
                ),
                trees=LGB_ROUNDS,
                h4_sha256=file_sha(root / config["PATHS"]["h4"]),
                code_sha256=file_sha(Path(__file__)),
                final_test_used=False,
                hypothesis_direction_confirmed=False,
                versions={
                    m: importlib.metadata.version(m)
                    for m in ["numpy", "pandas", "scikit-learn", "lightgbm"]
                },
            )
            (out / "audit.json").write_text(
                json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        else:
            saved = pd.read_csv(out / "monthly_ic.csv")
            pd.testing.assert_frame_equal(
                saved.sort_values(["model", "target_month"]).reset_index(drop=True),
                monthly.sort_values(["model", "target_month"]).reset_index(drop=True),
                check_dtype=False,
                rtol=0,
                atol=1e-12,
            )
        mean_ic_tests(monthly).to_csv(out / "mean_ic_tests.csv", index=False)
        record_h4_execution(out, fitted=args.fit)
    print(
        summary[["model", "mean_ic", "icir", "rows", "months"]].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
