"""Development-only MLP ablation, with fold checkpoints and train-only scaling.

Uses the common model_test cohort, targets and chronological folds. PyTorch
backend: this is not a bitwise reproduction of sklearn.MLPRegressor.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections.abc import Collection, Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.evaluation import model_test as mt

from .common import H2_EXTRA as H2_EXTRA
from .common import H2_FOUR as H2_FOUR
from .common import INPUT_PATHS as INPUT_PATHS
from .common import active_targets, check_manifest, fold_indices, load_pickle, training_code_hashes
from .common import atomic_pickle as atomic_pickle
from .common import blend_exante as blend_exante
from .common import hike_months as hike_months
from .common import input_sets as input_sets
from .common import prepare as prepare
from .common import record_scores as record_scores
from .common import sha as sha
from .common import train_scaler as train_scaler
from .experts import conditional_experts as run_experts
from .neural import capture_epoch as capture_epoch
from .neural import cpu_state as cpu_state
from .neural import fit_predict as fit_predict
from .reporting import write_training_results
from .types import Array, Config, Device, Masks, Prepared, Record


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
        settings_key="MLP",
        ranking=False,
        selection="inherit baseline inner-selected architecture and L2",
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
                    f"INVALID CANDIDATE: {key}, valid inner months={result['inner_months']}; "
                    "excluded from selection",
                    flush=True,
                )
        if not choices:
            raise ValueError(
                f"all candidates invalid: fold={fold['fold']}, set={name}, target={target}"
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--targets",
        nargs="+",
        choices=mt.TARGETS + ("percentile",),
        default=["winsor_1_99", "monthly_zscore"],
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--max-folds", type=int)
    parser.add_argument("--sets", nargs="+")
    parser.add_argument("--execute", action="store_true", help="Explicitly allow model fitting")
    parser.add_argument("--without-h2", action="store_true", help="Skip historical H2 experts")
    args = parser.parse_args()
    if not args.prepare_only and not args.execute:
        parser.error("use --prepare-only for preparation or --execute to fit models")
    root, output = args.root.resolve(), args.output.resolve()
    config = yaml.safe_load((root / "config/experiment.yaml").read_text(encoding="utf-8"))
    mt.check_no_test(config)
    output.mkdir(parents=True, exist_ok=True)
    (output / "parts").mkdir(exist_ok=True)
    fp = {
        "config": config,
        "code_sha256": sha(__file__),
        "shared_code": training_code_hashes(root)
        | {
            p: sha(root / p)
            for p in (
                "src/evaluation/model_test.py",
                "src/evaluation/base_model_runs.py",
                "src/features/h3.py",
            )
        },
        "inputs": {k: sha(root / config["PATHS"][k]) for k in INPUT_PATHS},
        "sets": input_sets(),
        "final_test_evaluated": False,
        "backend": "pytorch explicit MLP, not sklearn equivalence",
        "scaling": (
            "all numeric inputs standardized using fit rows only; "
            "missing already zero per common API"
        ),
        "regularization": "0.5*MSE + alpha*sum(weights_squared)/(2*minibatch_n)",
        "epochs_policy": (
            f"fixed {args.epochs}; submission uses 100 selected from "
            "historical 100/200/500 inner validation"
        ),
        "cuda_execution": (
            "fused Adam; complete chronological epoch CUDA graph, warmup reset; "
            "exact step counts checked"
        ),
        "h2_source": (
            "downloaded eight-feature historical reference; not re-created official parquet"
        ),
    }
    active_months = set() if args.without_h2 else hike_months(root, config)
    fp["h2_strategy"] = {
        "blend": 0.05,
        "min_train_months": 5,
        "min_stocks": 20,
        "hike_base_months": sorted(active_months),
        "expert_hyperparameters": (
            f"baseline inner-selected; fixed {args.epochs} epochs; no H3 input"
        ),
    }
    cache = output / "prepared.pkl"
    prep_fp = json.dumps(fp, sort_keys=True)
    if cache.exists():
        saved = load_pickle(cache)
        if saved["fingerprint"] != prep_fp:
            raise ValueError("prepared cache differs from current code/config/inputs")
        prepared = saved["prepared"]
    else:
        prepared = prepare(root, config)
        atomic_pickle(cache, dict(fingerprint=prep_fp, prepared=prepared))
    (output / "prepare_checks.json").write_text(
        json.dumps(prepared["checks"], indent=2), encoding="utf-8"
    )
    print(prepared["checks"], flush=True)
    if args.prepare_only:
        return
    # Must be set before CUDA initialization for deterministic CUDA matmul.
    import os

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    run(
        prepared,
        config,
        output,
        fp,
        device=args.device,
        targets=args.targets,
        epochs=args.epochs or config["MLP"]["max_iter"],
        max_folds=args.max_folds,
        sets=args.sets,
        active_months=active_months,
    )


if __name__ == "__main__":
    main()
