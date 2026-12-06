"""Development-only CatBoost/EBM ablations; fixed budget, chronological validation."""

from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import itertools
import json
import os
import pickle
import time
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from src.evaluation import model_test as mt
from src.team.dan.training import mlp as shared

H2_FOUR, H2_EXTRA = shared.H2_FOUR, shared.H2_EXTRA
input_sets = shared.input_sets
blend_exante = shared.blend_exante
atomic_pickle = shared.atomic_pickle
record_scores = shared.record_scores
sha = shared.sha


def candidate_grid(model):
    if model == "catboost":
        return [dict(depth=depth, l2_leaf_reg=3.0) for depth in (3, 5)]
    return [dict(interactions=count, max_leaves=3) for count in (0, 10)]


def fit_predict(x, y, inner_x, out_x, params, settings, device, epochs, *, inner_scorer=None):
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


def conditional_experts(
    data,
    fold,
    masks,
    best,
    score_ids,
    config,
    output,
    tags,
    predictions,
    monthly,
    *,
    active_months,
    device,
    epochs,
):
    """Matched four/eight experts, same hike training rows and fixed 5% mix.

    Inherit baseline-selected model parameters; do not select on sparse active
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
            "selection": "inherit baseline inner-selected model parameters",
            "gate": "actual base-month rate_change > 0",
            "rank_universe": "base-month eligible, before outcome join",
        }
        if len(active_ids):
            cols = ["x_" + n for n in names]
            key = f"expert_fold{fold['fold']:02}_{tags['input_set']}_{tags['target']}_{size}"
            path = output / "parts" / (key + ".pkl")
            if path.exists():
                with path.open("rb") as stream:
                    fitted = pickle.load(stream)
            else:
                x = data[cols].to_numpy(float)
                _, score, model = fit_predict(
                    x[train_ids],
                    data["t_" + tags["target"]].to_numpy(float)[train_ids],
                    x[active_ids[:1]],
                    x[active_ids],
                    best["params"],
                    config["TREE_LOCAL"],
                    device,
                    epochs,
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


def run(
    prepared,
    config,
    output,
    fingerprint,
    *,
    device,
    targets,
    epochs,
    max_folds=None,
    sets=None,
    active_months=(),
):

    data = prepared["data"]
    folds = mt.plan_folds(config["MODEL_GRID"])
    if max_folds is not None:
        folds = folds[:max_folds]
    settings = config["TREE_LOCAL"]
    candidates = candidate_grid(settings["model"])
    chosen_sets = {k: v for k, v in input_sets().items() if sets is None or k in sets}
    if not chosen_sets or (sets and set(sets) - chosen_sets.keys()):
        raise ValueError("unknown input set")
    fingerprint.update(
        device=device,
        targets=targets,
        epochs=epochs,
        folds=folds,
        candidates=candidates,
        chosen_sets=chosen_sets,
    )
    manifest = output / "manifest.json"
    serialized = json.dumps(fingerprint, ensure_ascii=False, indent=2, sort_keys=True)
    if manifest.exists() and manifest.read_text(encoding="utf-8") != serialized:
        raise ValueError("resume fingerprint changed; use a new output directory")
    manifest.write_text(serialized, encoding="utf-8")
    predictions, selections, monthly, expert_audits = [], [], [], []
    for fold, (name, names), target in itertools.product(folds, chosen_sets.items(), targets):
        masks = mt.fold_rows(prepared, fold, inner_scope="common")
        # Preserve actual chronology even though prepared data is sorted by stock.
        fit_ids = data.loc[masks["fit"]].sort_values(["target_month", "stock_id"]).index.to_numpy()
        inner_ids, out_ids = np.flatnonzero(masks["inner"]), np.flatnonzero(masks["out"])
        # Forecast all base-month eligible stocks before using target availability
        # for the 95:5 blend; preserve common API full scoring rows as well.
        score_ids = np.flatnonzero(
            (data.year.to_numpy() == fold["valid_year"])
            & (masks["out"] | data.eligible.eq(True).fillna(False).to_numpy(bool))
        )
        labels = mt.boosting_labels(prepared) if "sigma" in names else [None]
        choices = []
        for label, (candidate_no, params) in itertools.product(labels, enumerate(candidates)):
            key = f"fold{fold['fold']:02}_{name}_{target}_{label}_{candidate_no}"
            path = output / "parts" / (key + ".pkl")
            print(key, flush=True)
            if path.exists():
                with path.open("rb") as stream:
                    result = pickle.load(stream)
            else:
                cols = mt._columns(names, label, None)
                x = data[cols].to_numpy(float)
                inner, outer, model = fit_predict(
                    x[fit_ids],
                    data["t_" + target].to_numpy(float)[fit_ids],
                    x[inner_ids],
                    x[score_ids],
                    params,
                    settings,
                    device,
                    epochs,
                    inner_scorer=mt.InnerScorer(
                        data.target_month.to_numpy()[inner_ids], data.y.to_numpy()[inner_ids]
                    ),
                )
                score, months = mt.InnerScorer(
                    data.target_month.to_numpy()[inner_ids],
                    data.y.to_numpy()[inner_ids],
                ).score(inner)
                if not np.isfinite(score) or months != 12:
                    raise ValueError("candidate must cover all 12 inner-validation months")
                result = dict(
                    params=params,
                    label=label,
                    inner_ic=score,
                    inner_months=months,
                    outer=outer,
                    model=model,
                    columns=cols,
                )
                model["resume_metadata"] = dict(
                    fold=fold,
                    columns=cols,
                    target=target,
                    train_regime="all_fit_rows",
                    chronological=True,
                )
                atomic_pickle(path, result)
            choices.append(result)
            write_progress(output, key)
        best = min(
            choices,
            key=lambda c: (
                -c["inner_ic"],
                json.dumps(c["params"], sort_keys=True),
                -(int(c["label"][4:]) if c["label"] else 0),
            ),
        )
        tags = dict(fold=fold["fold"], input_set=name, target=target)
        selections.append(
            {
                **tags,
                "model": settings["model"],
                "h3": best["label"],
                **best["params"],
                "inner_ic": best["inner_ic"],
                "input_count": len(names),
                "actual_epochs": best["model"]["epochs"],
                "stop_reason": best["model"]["stop_reason"],
            }
        )
        positions = pd.Series(np.arange(len(score_ids)), index=score_ids).loc[out_ids].to_numpy()
        historical_hikes = (
            data.loc[masks["fit"] & data.base_month.isin(active_months)]
            .groupby("target_month")
            .size()
        )
        ready = len(historical_hikes) >= 5 and historical_hikes.ge(20).all()
        active_targets = (
            data.loc[
                (data.year == fold["valid_year"]) & data.base_month.isin(active_months),
                "target_month",
            ].unique()
            if ready
            else []
        )
        record_scores(
            data,
            out_ids,
            best["outer"][positions],
            tags,
            predictions,
            monthly,
            active_target_months=active_targets,
        )
        if name in ("base+h1+h3", "base+h1+h3+h4"):
            expert_audits.extend(
                conditional_experts(
                    data,
                    fold,
                    masks,
                    best,
                    score_ids,
                    config,
                    output,
                    tags,
                    predictions,
                    monthly,
                    active_months=active_months,
                    device=device,
                    epochs=epochs,
                )
            )
            pd.DataFrame(expert_audits).to_csv(output / "h2_expert_audit.csv", index=False)
        pd.DataFrame(selections).to_csv(output / "selections.csv", index=False)
        pd.concat(monthly, ignore_index=True).to_csv(output / "monthly_ic.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_parquet(
        output / "predictions.parquet", index=False
    )
    curves = []
    for path in sorted((output / "parts").glob("*.pkl")):
        with path.open("rb") as stream:
            saved = pickle.load(stream)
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
    write_progress(output, "complete", complete=True)


def write_progress(output, current, complete=False):
    plan = json.loads((output / "plan.json").read_text(encoding="utf-8"))
    count = len(list((output / "parts").glob("*.pkl")))
    payload = dict(
        completed=count,
        total=plan["total_fits"],
        current=current,
        percent=round(100 * count / plan["total_fits"], 2),
        complete=complete,
        updated=time.time(),
    )
    temporary = output / "progress.tmp"
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(output / "progress.json")
    print(f"PROGRESS {count}/{plan['total_fits']} ({payload['percent']}%)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=("catboost", "ebm"), required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=500)
    parser.add_argument("--max-folds", type=int)
    parser.add_argument("--sets", nargs="+")
    parser.add_argument(
        "--targets",
        nargs="+",
        choices=("winsor_1_99", "monthly_zscore"),
        default=["winsor_1_99", "monthly_zscore"],
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--prepared-cache", type=Path)
    parser.add_argument("--execute", action="store_true", help="Explicitly allow model fitting")
    args = parser.parse_args()
    if not args.prepare_only and not args.execute:
        parser.error("use --prepare-only for preparation or --execute to fit models")
    root, output = args.root.resolve(), args.output.resolve()
    config = yaml.safe_load((root / "config/experiment.yaml").read_text(encoding="utf-8"))
    mt.check_no_test(config)
    if args.rounds < 1 or args.threads < 1:
        parser.error("rounds and threads must be positive")
    config["TREE_LOCAL"] = dict(model=args.model, threads=args.threads)
    output.mkdir(parents=True, exist_ok=True)
    (output / "parts").mkdir(exist_ok=True)
    active = shared.hike_months(root, config)
    versions = {
        name: importlib.metadata.version(name)
        for name in ("numpy", "pandas", "scikit-learn", "catboost", "interpret-core")
    }
    fingerprint = dict(
        config=config,
        versions=versions,
        code_sha256=sha(__file__),
        shared_code={
            p: sha(root / p)
            for p in (
                "src/evaluation/model_test.py",
                "src/evaluation/base_model_runs.py",
                "src/team/dan/training/mlp.py",
                "src/features/h3.py",
            )
        },
        inputs={k: sha(root / config["PATHS"][k]) for k in shared.INPUT_PATHS},
        final_test_evaluated=False,
        h2_strategy=dict(
            blend=0.05,
            min_train_months=5,
            min_stocks=20,
            hike_base_months=sorted(active),
            selection="inherit baseline parameters",
        ),
        budget="fixed rounds; EBM rounds and CatBoost trees are not equivalent complexity",
        preprocessing="shared monthly rank/missing zero; EPU and market-common variables remain numeric",
        h2_source="downloaded historical eight-feature reference; same file as MLP",
    )
    prep_key = json.dumps(
        dict(inputs=fingerprint["inputs"], shared_code=fingerprint["shared_code"], config=config),
        sort_keys=True,
    )
    cache = output / "prepared.pkl"
    if cache.exists():
        with cache.open("rb") as stream:
            saved = pickle.load(stream)
        if saved["fingerprint"] != prep_key:
            raise ValueError("prepared data changed; use another output directory")
        prepared = saved["prepared"]
    elif args.prepared_cache:
        with args.prepared_cache.open("rb") as stream:
            saved = pickle.load(stream)
        original = json.loads(saved["fingerprint"])
        source_config = dict(config)
        source_config.pop("TREE_LOCAL")
        if (
            original["config"] != json.loads(json.dumps(source_config))
            or original["inputs"] != fingerprint["inputs"]
        ):
            raise ValueError("source cache configuration/inputs differ")
        if any(sha(root / p) != value for p, value in original["shared_code"].items()):
            raise ValueError("source cache shared preprocessing code changed")
        prepared = saved["prepared"]
        print("Validated existing development-only prepared cache", flush=True)
        atomic_pickle(cache, dict(fingerprint=prep_key, prepared=prepared))
    else:
        prepared = shared.prepare(root, config)
        atomic_pickle(cache, dict(fingerprint=prep_key, prepared=prepared))
    (output / "prepare_checks.json").write_text(
        json.dumps(prepared["checks"], indent=2), encoding="utf-8"
    )
    print(prepared["checks"], flush=True)
    if args.prepare_only:
        return
    folds = mt.plan_folds(config["MODEL_GRID"])[: args.max_folds]
    chosen = {k: v for k, v in input_sets().items() if args.sets is None or k in args.sets}
    if not chosen or (args.sets and set(args.sets) - chosen.keys()):
        raise ValueError("unknown input set")
    baseline_count = sum(3 if "sigma" in names else 1 for names in chosen.values())
    # Readiness is fixed by historical policy/eligible data, never outer performance.
    expert_count = 0
    data = prepared["data"]
    for fold in folds:
        masks = mt.fold_rows(prepared, fold, inner_scope="common")
        counts = (
            data.loc[masks["fit"] & data.base_month.isin(active)].groupby("target_month").size()
        )
        eligible = data.eligible.eq(True).fillna(False)
        applies = (
            (data.year == fold["valid_year"]) & eligible & data.base_month.isin(active)
        ).any()
        if len(counts) >= 5 and counts.ge(20).all() and applies:
            expert_count += 2 * sum(k in ("base+h1+h3", "base+h1+h3+h4") for k in chosen)
    total = len(args.targets) * (
        len(folds) * baseline_count * len(candidate_grid(args.model)) + expert_count
    )
    (output / "plan.json").write_text(
        json.dumps(
            dict(
                model=args.model,
                total_fits=total,
                folds=len(folds),
                rounds=args.rounds,
                threads=args.threads,
                candidates=candidate_grid(args.model),
                sets=chosen,
                targets=args.targets,
                final_test_evaluated=False,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    write_progress(output, "starting")
    run(
        prepared,
        config,
        output,
        fingerprint,
        device="cpu",
        targets=args.targets,
        epochs=args.rounds,
        max_folds=args.max_folds,
        sets=args.sets,
        active_months=active,
    )


if __name__ == "__main__":
    main()
