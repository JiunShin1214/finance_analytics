"""Development-only MLP ablation, with fold checkpoints and train-only scaling.

Uses the common model_test cohort, targets and chronological folds. PyTorch
backend: this is not a bitwise reproduction of sklearn.MLPRegressor.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.evaluation import base_model_runs as base
from src.evaluation import model_test as mt

H2_FOUR = ("debt", "policy", "policy_change", "policy_x_debt")
H2_EXTRA = ("debt_change", "rate_change", "policy_change_x_debt", "rate_change_x_debt")
INPUT_PATHS = ("panel", "eligibility", "h1_components", "base_features", "h2", "h4")


def input_sets():
    """Baseline inputs only; H2 four/eight are separate hike-only experts."""
    original = base.input_sets("boosting")
    sets = {k: original[k] for k in ("base", "base+h1", "base+h3", "base+h1+h3")}
    core = original["base+h1+h3"]
    sets["base+h1+h3+h4"] = core + ["epu_raw", "h4_interaction"]
    return sets


def hike_months(root, config):
    """Stored base-month rate changes; never infer policy timing from returns."""
    raw = pd.read_parquet(root / config["PATHS"]["h2"], columns=["base_month", "rate_change"])
    if not raw.base_month.between("2001-01", "2021-11").all():
        raise PermissionError("development H2 months only")
    grouped = raw.groupby("base_month").rate_change
    if not grouped.nunique().le(1).all():
        raise ValueError("rate change must be market-common within a month")
    return set(grouped.first().loc[lambda x: x > 0].index)


def blend_exante(keys, baseline, expert):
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


def prepare(root, config):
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


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_pickle(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def train_scaler(x):
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    return mean, np.where(scale > 1e-12, scale, 1.0)


def cpu_state(value):
    """Keep optimizer tensors portable when downloading CUDA checkpoints."""
    if isinstance(value, dict):
        return {key: cpu_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_state(item) for item in value)
    return value.detach().cpu() if hasattr(value, "detach") else value


def capture_epoch(torch, model, optimizer, x, y, weights, batch, alpha, loss_sum):
    """Replay the SAME chronological epoch, including its short last batch.

    Fixed inputs/shuffle=False make the epoch static. Warmup/capture updates
    are reset in-place before real training, including Adam's step counters.
    No batches are removed, padded, shuffled or combined.
    """
    initial = [p.detach().clone() for p in model.parameters()]

    def step(xb, yb):
        optimizer.zero_grad(set_to_none=True)
        mse = (model(xb) - yb).square().mean()
        penalty = sum(w.square().sum() for w in weights)
        loss = 0.5 * mse + alpha * penalty / (2 * len(xb))
        loss.backward()
        optimizer.step()
        loss_sum.add_(loss.detach() * len(xb))

    def reset():
        with torch.no_grad():
            for param, value in zip(model.parameters(), initial):
                param.copy_(value)
            for state in optimizer.state.values():
                for value in state.values():
                    if torch.is_tensor(value):
                        value.zero_()
            loss_sum.zero_()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step(x[:batch], y[:batch])
    torch.cuda.current_stream().wait_stream(stream)
    reset()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss_sum.zero_()
        for first in range(0, len(x), batch):
            step(x[first : first + batch], y[first : first + batch])
    reset()
    torch.cuda.synchronize()
    return graph


def fit_predict(x, y, inner_x, out_x, params, settings, device, epochs, *, inner_scorer=None):
    """Fixed epochs; record inner-validation curves without choosing an epoch.

    Objective per minibatch: 0.5*MSE + alpha*sum(weight**2)/(2*batch_n).
    Adam has no additional weight decay. Raw numeric inputs are standardized
    from fitting rows only, after shared missing-value handling.
    """
    import torch
    from torch import nn

    torch.manual_seed(settings["random_state"])
    if device == "cuda":
        torch.cuda.manual_seed_all(settings["random_state"])
    torch.use_deterministic_algorithms(True)
    mean, scale = train_scaler(x)
    tensor = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    x_t, y_t = tensor((x - mean) / scale), tensor(y[:, None])
    layers = []
    width = x.shape[1]
    for hidden in params["hidden"]:
        layers.extend([nn.Linear(width, hidden), nn.ReLU()])
        width = hidden
    layers.append(nn.Linear(width, 1))
    model = nn.Sequential(*layers).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=settings["learning_rate_init"],
        **({"fused": True, "capturable": True} if device == "cuda" else {}),
    )
    weights = [p for n, p in model.named_parameters() if n.endswith("weight")]
    batch = settings["batch_size"]
    started = time.perf_counter()
    losses = []
    inner_tensor = tensor((inner_x - mean) / scale)
    curve = []
    loss_sum = torch.zeros((), device=device)
    use_graph = device == "cuda" and settings.get("cuda_graph", True)
    graph = (
        capture_epoch(torch, model, optimizer, x_t, y_t, weights, batch, params["alpha"], loss_sum)
        if use_graph
        else None
    )
    for epoch in range(epochs):
        if graph is not None:
            graph.replay()
        else:
            loss_sum.zero_()
            for first in range(0, len(x), batch):
                xb, yb = x_t[first : first + batch], y_t[first : first + batch]
                optimizer.zero_grad(set_to_none=True)
                mse = (model(xb) - yb).square().mean()
                penalty = sum(w.square().sum() for w in weights)
                loss = 0.5 * mse + params["alpha"] * penalty / (2 * len(xb))
                loss.backward()
                optimizer.step()
                loss_sum.add_(loss.detach() * len(xb))
        value = float(loss_sum.cpu()) / len(x)
        if not np.isfinite(value):
            raise ValueError("nonfinite MLP loss")
        losses.append({"epoch": epoch + 1, "loss": value})
        if epoch == 0 or (epoch + 1) % 50 == 0 or epoch + 1 == epochs:
            print(f"  epoch {epoch + 1}/{epochs}, loss={value:.6g}", flush=True)
        if epoch + 1 in (100, 200, 500) or epoch + 1 == epochs:
            with torch.no_grad():
                score = model(inner_tensor).flatten().cpu().numpy()
            metric, months = inner_scorer.score(score) if inner_scorer is not None else (None, None)
            curve.append(
                dict(epoch=epoch + 1, train_loss=value, inner_rank_ic=metric, inner_months=months)
            )
    model.eval()
    with torch.no_grad():

        def predict(a):
            result = model(tensor((a - mean) / scale)).flatten().cpu().numpy()
            if not np.isfinite(result).all():
                raise ValueError("nonfinite MLP prediction")
            return result

        inner_pred, out_pred = predict(inner_x), predict(out_x)
    state = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    expected_steps = epochs * ((len(x) + batch - 1) // batch)
    if any(int(state["step"].item()) != expected_steps for state in optimizer.state.values()):
        raise ValueError("Adam update count differs from fixed-epoch plan")
    return (
        inner_pred,
        out_pred,
        {
            "state": state,
            "mean": mean,
            "scale": scale,
            "losses": losses,
            "epochs": epochs,
            "curve": curve,
            "stop_reason": "fixed_epoch_budget",
            "optimizer_state": cpu_state(optimizer.state_dict()),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if device == "cuda" else [],
            "params": params,
            "settings": settings,
            "input_count": x.shape[1],
            "cuda_graph": use_graph,
            "adam_steps": expected_steps,
            "seconds": time.perf_counter() - started,
        },
    )


def record_scores(data, ids, scores, tags, predictions, monthly, *, active_target_months=()):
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
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--targets",
        nargs="+",
        choices=mt.TARGETS + ("percentile",),
        default=["winsor_1_99", "monthly_zscore"],
    )
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--max-folds", type=int)
    parser.add_argument("--sets", nargs="+")
    parser.add_argument("--execute", action="store_true", help="Explicitly allow model fitting")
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
        "shared_code": {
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
        "scaling": "all numeric inputs standardized using fit rows only; missing already zero per common API",
        "regularization": "0.5*MSE + alpha*sum(weights_squared)/(2*minibatch_n)",
        "epochs_policy": "user decision: fixed 500; record inner-validation at 100/200/500; no epoch selection",
        "cuda_execution": "fused Adam; complete chronological epoch CUDA graph, warmup reset; exact step counts checked",
        "h2_source": "downloaded eight-feature historical reference; not re-created official parquet",
    }
    active_months = hike_months(root, config)
    fp["h2_strategy"] = {
        "blend": 0.05,
        "min_train_months": 5,
        "min_stocks": 20,
        "hike_base_months": sorted(active_months),
        "expert_hyperparameters": "baseline inner-selected; fixed 500 epochs; no H3 input",
    }
    cache = output / "prepared.pkl"
    prep_fp = json.dumps(fp, sort_keys=True)
    if cache.exists():
        with cache.open("rb") as stream:
            saved = pickle.load(stream)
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
