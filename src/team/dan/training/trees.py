"""Development-only CatBoost/EBM ablations; fixed budget, chronological validation."""

from __future__ import annotations

import argparse
import importlib.metadata
import itertools
import json
import time
from collections.abc import Collection, Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.evaluation import model_test as mt
from src.team.dan.training import common as shared

from .common import active_targets, check_manifest, fold_indices, load_pickle
from .experts import conditional_experts as run_experts
from .reporting import write_training_results
from .tree_backend import candidate_grid as candidate_grid
from .tree_backend import fit_predict as fit_predict
from .types import Array, Config, Device, Masks, Prepared, Record

H2_FOUR, H2_EXTRA = shared.H2_FOUR, shared.H2_EXTRA
input_sets = shared.input_sets
blend_exante = shared.blend_exante
atomic_pickle = shared.atomic_pickle
record_scores = shared.record_scores
sha = shared.sha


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
) -> Iterator[Record]:
    return run_experts(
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
        fit_predict=fit_predict,
        settings_key="TREE_LOCAL",
        ranking=False,
        selection="inherit baseline inner-selected model parameters",
    )


def run(
    prepared: Prepared,
    config: Config,
    output: Path,
    fingerprint: Record,
    *,
    device: Device,
    targets: list[str],
    epochs: int,
    max_folds: int | None = None,
    sets: list[str] | None = None,
    active_months: Collection[str] = (),
) -> None:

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
    check_manifest(output, fingerprint)
    predictions, selections, monthly, expert_audits = [], [], [], []
    for fold, (name, names), target in itertools.product(folds, chosen_sets.items(), targets):
        masks = mt.fold_rows(prepared, fold, inner_scope="common")
        fit_ids, inner_ids, out_ids, score_ids = fold_indices(data, fold, masks)
        labels = mt.boosting_labels(prepared) if "sigma" in names else [None]
        choices = []
        for label, (candidate_no, params) in itertools.product(labels, enumerate(candidates)):
            key = f"fold{fold['fold']:02}_{name}_{target}_{label}_{candidate_no}"
            path = output / "parts" / (key + ".pkl")
            print(key, flush=True)
            if path.exists():
                result = load_pickle(path)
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
        active_month_targets = active_targets(data, fold, masks, active_months)
        record_scores(
            data,
            out_ids,
            best["outer"][positions],
            tags,
            predictions,
            monthly,
            active_target_months=active_month_targets,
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
    write_training_results(output, predictions, monthly)
    write_progress(output, "complete", complete=True)


def write_progress(output: Path, current: str, complete: bool = False) -> None:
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


def main() -> None:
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
    parser.add_argument("--without-h2", action="store_true", help="Skip historical H2 experts")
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
    active = set() if args.without_h2 else shared.hike_months(root, config)
    versions = {
        name: importlib.metadata.version(name)
        for name in (
            "numpy",
            "pandas",
            "scikit-learn",
            "catboost" if args.model == "catboost" else "interpret-core",
        )
    }
    fingerprint = dict(
        config=config,
        versions=versions,
        code_sha256=sha(__file__),
        shared_code=shared.training_code_hashes(root)
        | {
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
        preprocessing=(
            "shared monthly rank/missing zero; EPU and market-common variables remain numeric"
        ),
        h2_source="downloaded historical eight-feature reference; same file as MLP",
    )
    prep_key = json.dumps(
        dict(inputs=fingerprint["inputs"], shared_code=fingerprint["shared_code"], config=config),
        sort_keys=True,
    )
    cache = output / "prepared.pkl"
    if cache.exists():
        saved = load_pickle(cache)
        if saved["fingerprint"] != prep_key:
            raise ValueError("prepared data changed; use another output directory")
        prepared = saved["prepared"]
    elif args.prepared_cache:
        saved = load_pickle(args.prepared_cache)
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
