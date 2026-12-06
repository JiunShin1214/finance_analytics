"""Development-only percentile/RankNet MLP; same cohorts and H2 protocol."""

from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import itertools
import json
import os
import pickle
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from src.team.dan.training import mlp as shared
from src.team.dan.training.mlp import (
    mt,
    input_sets,
    atomic_pickle,
    blend_exante,
    record_scores,
    H2_FOUR,
    H2_EXTRA,
)
from src.team.dan.training.ranknet import fit_predict


def write_progress(output, key, status):
    total = json.loads((output / "plan.json").read_text())["total_fits"]
    count = len(list((output / "parts").glob("*.pkl")))
    record = dict(
        stage=status,
        current=key,
        completed=count,
        total=total,
        percent=100 * count / total,
        updated=time.time(),
    )
    tmp = output / "progress.tmp"
    tmp.write_text(json.dumps(record), encoding="utf-8")
    tmp.replace(output / "progress.json")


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
            "selection": "inherit baseline inner-selected architecture and L2",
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
                    config["MLP"],
                    device,
                    epochs,
                    fit_months=data.target_month.to_numpy()[train_ids],
                    objective=tags["target"],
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
    import torch

    data = prepared["data"]
    folds = mt.plan_folds(config["MODEL_GRID"])
    if max_folds is not None:
        folds = folds[:max_folds]
    settings = config["MLP"]
    if settings["shuffle"] or settings["early_stopping"]:
        raise ValueError("chronological experiment requires shuffle/early_stopping=False")
    if settings["activation"] != "relu" or settings["solver"] != "adam":
        raise ValueError("only configured ReLU/Adam backend supported")
    candidates = [
        dict(hidden=list(h), alpha=float(a))
        for h, a in itertools.product(settings["hidden_layer_sizes"], settings["alphas"])
    ]
    chosen_sets = {k: v for k, v in input_sets().items() if sets is None or k in sets}
    if not chosen_sets or (sets and set(sets) - chosen_sets.keys()):
        raise ValueError("unknown input set")
    fingerprint.update(
        device=device,
        torch=torch.__version__,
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
            write_progress(output, key, "training")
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
                    fit_months=data.target_month.to_numpy()[fit_ids],
                    objective=target,
                )
                score, months = mt.InnerScorer(
                    data.target_month.to_numpy()[inner_ids],
                    data.y.to_numpy()[inner_ids],
                ).score(inner)
                result = dict(
                    params=params,
                    label=label,
                    inner_ic=score,
                    inner_months=months,
                    outer=outer,
                    model=model,
                    columns=cols,
                )
                result["candidate_valid"] = bool(np.isfinite(score) and months == 12)
                if not result["candidate_valid"]:
                    diagnostic = mt.monthly_ic(
                        data.target_month.to_numpy()[inner_ids], inner, data.y.to_numpy()[inner_ids]
                    )
                    result["invalid_month_diagnostics"] = diagnostic.reset_index().to_dict(
                        "records"
                    )
                model["resume_metadata"] = dict(
                    fold=fold,
                    columns=cols,
                    target=target,
                    train_regime="all_fit_rows",
                    chronological=True,
                )
                atomic_pickle(path, result)
                write_progress(output, key, "candidate_saved")
            if result.get("candidate_valid", True):
                choices.append(result)
            else:
                diagnostic_path = output / "invalid_candidates.jsonl"
                with diagnostic_path.open("a", encoding="utf-8") as audit:
                    audit.write(
                        json.dumps(
                            dict(
                                part=key,
                                inner_months=result["inner_months"],
                                diagnostics=result.get("invalid_month_diagnostics", []),
                            ),
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                print(
                    f'INVALID CANDIDATE: {key}, valid inner months={result["inner_months"]}; excluded from selection',
                    flush=True,
                )
        if not choices:
            raise ValueError(
                f'all candidates invalid: fold={fold["fold"]}, set={name}, target={target}'
            )
        best = min(
            choices,
            key=lambda c: (
                -c["inner_ic"],
                sum(c["params"]["hidden"]),
                -c["params"]["alpha"],
                -(int(c["label"][4:]) if c["label"] else 0),
            ),
        )
        tags = dict(fold=fold["fold"], input_set=name, target=target)
        selections.append(
            {
                **tags,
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepared-cache", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--targets", nargs="+", choices=("percentile", "decile"), default=["percentile", "decile"]
    )
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--max-folds", type=int)
    parser.add_argument("--sets", nargs="+")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--execute", action="store_true", help="Explicitly allow model fitting")
    args = parser.parse_args()
    if not args.prepare_only and not args.execute:
        parser.error("use --prepare-only for preparation or --execute to fit models")
    if args.epochs < 1 or (args.max_folds is not None and args.max_folds < 1):
        parser.error("positive epochs/folds required")
    root, output = args.root.resolve(), args.output.resolve()
    config = yaml.safe_load((root / "config/experiment.yaml").read_text(encoding="utf-8"))
    mt.check_no_test(config)
    output.mkdir(parents=True, exist_ok=True)
    (output / "parts").mkdir(exist_ok=True)
    with args.prepared_cache.open("rb") as stream:
        cached = pickle.load(stream)
    fingerprint = json.loads(cached["fingerprint"])
    if fingerprint["config"] != json.loads(json.dumps(config)):
        raise ValueError("source cache config differs")
    if fingerprint["inputs"] != {
        k: shared.sha(root / config["PATHS"][k]) for k in shared.INPUT_PATHS
    }:
        raise ValueError("source cache inputs differ")
    if any(shared.sha(root / p) != h for p, h in fingerprint["shared_code"].items()):
        raise ValueError("source preprocessing differs")
    prepared = cached["prepared"]
    if not prepared["data"].target_month.between("2001-01", "2021-12").all():
        raise PermissionError("development months only")
    active = shared.hike_months(root, config)
    folds = mt.plan_folds(config["MODEL_GRID"])[: args.max_folds]
    chosen = {k: v for k, v in input_sets().items() if args.sets is None or k in args.sets}
    if not chosen or (args.sets and set(args.sets) - chosen.keys()):
        raise ValueError("unknown input sets")
    expert_count = 0
    data = prepared["data"]
    for fold in folds:
        masks = mt.fold_rows(prepared, fold, inner_scope="common")
        counts = (
            data.loc[masks["fit"] & data.base_month.isin(active)].groupby("target_month").size()
        )
        applies = (
            (data.year == fold["valid_year"])
            & data.eligible.eq(True)
            & data.base_month.isin(active)
        ).any()
        if len(counts) >= 5 and counts.ge(20).all() and applies:
            expert_count += 2 * sum(k in ("base+h1+h3", "base+h1+h3+h4") for k in chosen)
    grid = config["MLP"]
    baseline_count = sum(3 if "sigma" in names else 1 for names in chosen.values())
    total = len(args.targets) * (
        len(folds) * baseline_count * len(grid["hidden_layer_sizes"]) * len(grid["alphas"])
        + expert_count
    )
    plan = dict(
        total_fits=total,
        targets=args.targets,
        epochs=args.epochs,
        folds=len(folds),
        sets=chosen,
        h2="exclude / hike4 5% / hike8 5%; same historical rows and inherited baseline parameters",
        percentile="monthly average rank/(N+1), MSE",
        pairwise="monthly deciles 0..9; 8 different-grade peers per anchor with replacement; sampling seed0; RankNet logistic",
        caveat="same XGB label/sampling budget intent; not identical XGB LambdaRank implementation",
        final_test_evaluated=False,
    )
    (output / "plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if args.prepare_only:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    import torch

    versions = {
        k: importlib.metadata.version(k)
        for k in ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "PyYAML", "torch")
    }
    fp = dict(
        config=config,
        versions=versions,
        inputs=fingerprint["inputs"],
        source_preprocessing=fingerprint["shared_code"],
        code={
            p: shared.sha(root / p)
            for p in (
                "src/team/dan/training/ranking.py",
                "src/team/dan/training/ranknet.py",
                "src/team/dan/training/mlp.py",
            )
        },
        protocol=plan,
        source_cache_sha256=shared.sha(args.prepared_cache),
        final_test_evaluated=False,
    )
    write_progress(output, "initializing", "running")
    try:
        run(
            prepared,
            config,
            output,
            fp,
            device=args.device,
            targets=args.targets,
            epochs=args.epochs,
            max_folds=args.max_folds,
            sets=args.sets,
            active_months=active,
        )
    except Exception as exc:
        write_progress(output, str(exc), "failed")
        raise
    write_progress(output, "all outputs saved", "complete")


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    main()
