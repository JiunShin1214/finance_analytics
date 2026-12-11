"""Frozen main XGB Pairwise: original EPU versus BBD EPU, development only."""
# ruff: noqa: E402
# CLI selects the frozen checkout before its evaluation modules can be imported.

import argparse
import hashlib
import json
import os
import pickle
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import t as student_t

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--bundle", type=Path, required=True, help="Prepared private bundle")
parser.add_argument("--repo", type=Path, required=True, help="Checkout at experiment main_commit")
parser.add_argument("--output", type=Path, required=True, help="Separate checkpoint directory")
args = parser.parse_args()
ROOT = args.bundle.resolve()
sys.path.insert(0, str(args.repo.resolve()))
from src.evaluation import base_model_runs as bmr
from src.evaluation import model_test as mt

OUT = args.output.resolve()
OUT.mkdir(parents=True, exist_ok=True)
PARTS = OUT / "parts"
PARTS.mkdir(exist_ok=True)
START = time.time()
TOTAL = 32


def write_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def progress(stage: str, count: int, current: str = "", detail: object = "") -> None:
    write_json(
        OUT / "progress.json",
        dict(
            stage=stage,
            completed=count,
            total=TOTAL,
            current=current,
            detail=str(detail),
            elapsed_seconds=time.time() - START,
            updated=time.strftime("%Y-%m-%d %H:%M:%S"),
        ),
    )


def main() -> None:
    assert platform.python_version() == "3.12.10", platform.python_version()
    assert xgb.__version__ == "3.4.1", xgb.__version__
    gpu = xgb.build_info().get("USE_CUDA")
    assert gpu, "CUDA-enabled XGBoost required"
    with (ROOT / "prepared.pkl").open("rb") as f:
        prepared = pickle.load(f)
    config = prepared["config"]
    audit = json.loads((ROOT / "input_audit.json").read_text(encoding="utf-8"))
    revision = subprocess.check_output(
        ["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != audit["main_commit"]:
        raise ValueError("Repository revision differs from the prepared experiment snapshot")
    f = config["FINAL_MODEL"]
    assert f["kind"] == "xgb_pairwise" and f["trees"] == 500
    mt.boosting.MAX_TREES = 500
    name = f["input_set"]
    cols = bmr.input_sets("boosting")[name]
    assert len(cols) == 30 and not any("debt" in c or "policy" in c for c in cols)
    fingerprint = hashlib.sha256((ROOT / "prepared.pkl").read_bytes()).hexdigest()
    fingerprint += hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    want = dict(
        fingerprint=fingerprint,
        xgboost=xgb.__version__,
        device="cuda",
        python=platform.python_version(),
        audit=audit,
    )
    plan = OUT / "plan.json"
    if plan.exists():
        assert json.loads(plan.read_text(encoding="utf-8")) == want, "Resume configuration differs"
    else:
        write_json(plan, want)
    folds = mt.plan_folds(config["MODEL_GRID"])
    jobs = [(variant, fold) for variant in ["old", "new"] for fold in folds]
    # Reject corrupt or mismatched cached results before the first new fit.
    cached = {}
    for variant, fold in jobs:
        key = f"{variant}_fold{fold['fold']:02d}"
        path = PARTS / f"{key}.pkl"
        if path.exists():
            with path.open("rb") as stream:
                saved = pickle.load(stream)
            assert saved["fingerprint"] == fingerprint, f"Invalid cached result: {key}"
            cached[key] = saved["result"]
    done = len(cached)
    progress("training", done, "Starting")
    baseline_checked = False
    for variant, fold in jobs:
        if variant == "new" and not baseline_checked:
            check_baseline(cached)
            baseline_checked = True
        key = f"{variant}_fold{fold['fold']:02d}"
        if key in cached:
            print(f"{key}: cached", flush=True)
            continue

        def log(message):
            print(message, flush=True)
            progress("training", done, key, message)

        progress("training", done, key)
        print(f"{key}: started", flush=True)
        result = mt.run_boosting(
            prepared[variant],
            config,
            "xgb_pairwise",
            phase="basefeat",
            settings=[
                ("xgb_pairwise", "decile", "pairwise", int(f["depth"]), float(f["learning_rate"]))
            ],
            sets={name: cols},
            folds=[fold],
            inner_scope="common",
            device="cuda",
            n_threads=None,
            workers=1,
            overrides=f["overrides"],
            fixed_trees=[500],
            keep_models=True,
            log=log,
        )
        result = bmr.only_fixed(result, 500)
        path = PARTS / f"{key}.pkl"
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as stream:
            pickle.dump(dict(fingerprint=fingerprint, result=result), stream)
        os.replace(temp, path)
        # Read back the Drive file before counting completion.
        with path.open("rb") as stream:
            assert pickle.load(stream)["fingerprint"] == fingerprint
        cached[key] = result
        done += 1
        progress("training", done, key, "Saved to Drive")
    frames, metrics = [], []
    for variant in ["old", "new"]:
        pieces = []
        selections = []
        for i in range(1, 17):
            result = cached[f"{variant}_fold{i:02d}"]
            ((cid, scores),) = result["predictions"].items()
            keys = result["val_keys"].copy()
            keys["score"] = scores
            keys["variant"] = variant
            pieces.append(keys.drop(columns=["row"], errors="ignore"))
            selections.append(result["selections"])
        frame = pd.concat(pieces, ignore_index=True)
        assert not frame.duplicated(["stock_id", "target_month"]).any()
        assert len(frame) == audit["rows"] and frame.target_month.nunique() == 192
        assert np.isfinite(frame.score).all()
        frame.to_parquet(OUT / f"{variant}_predictions.parquet", index=False)
        pd.concat(selections, ignore_index=True).to_csv(
            OUT / f"{variant}_selections.csv", index=False
        )
        ic = mt.monthly_ic(
            frame.target_month.to_numpy(), frame.score.to_numpy(), frame.y.to_numpy()
        )
        ic.loc[ic.reason.eq("constant_score"), "ic"] = 0
        assert ic.ic.notna().all() and len(ic) == 192
        ic["variant"] = variant
        frames.append(ic.reset_index())
        metrics.append(
            dict(
                variant=variant,
                months=len(ic),
                rows=len(frame),
                mean_ic=ic.ic.mean(),
                icir=ic.ic.mean() / ic.ic.std(ddof=1),
            )
        )
    monthly = pd.concat(frames, ignore_index=True)
    monthly.to_csv(OUT / "monthly_ic.csv", index=False)
    pd.DataFrame(metrics).to_csv(OUT / "summary.csv", index=False)
    wide = monthly.pivot(index="target_month", columns="variant", values="ic")
    delta = (wide["new"] - wide["old"]).to_numpy()
    z = delta - delta.mean()
    lag = 4
    variance = np.dot(z, z) / len(z)
    for k in range(1, lag + 1):
        variance += 2 * (1 - k / (lag + 1)) * np.dot(z[k:], z[:-k]) / len(z)
    se = np.sqrt(max(variance, 0) / len(z))
    statistic = float(delta.mean() / se) if se else None
    comparison = dict(
        new_minus_old_mean_ic=float(delta.mean()),
        hac_lag=lag,
        t=statistic,
        p=float(2 * student_t.sf(abs(statistic), len(delta) - 1))
        if statistic is not None
        else None,
        months=len(delta),
        old_drive_reference_mean_ic=0.11702962161983806,
        note="One pre-specified old/new comparison. EPU for the base month; development validation only.",
    )
    write_json(OUT / "comparison.json", comparison)
    write_json(
        OUT / "environment.json",
        dict(
            python=platform.python_version(),
            xgboost=xgb.__version__,
            numpy=np.__version__,
            pandas=pd.__version__,
        ),
    )
    progress("complete", TOTAL, "Complete", comparison)
    print(pd.DataFrame(metrics).to_string(index=False), flush=True)
    print(json.dumps(comparison, ensure_ascii=False), flush=True)


def check_baseline(cached: dict) -> None:
    reference = pd.read_parquet(ROOT / "team_reference_predictions.parquet")
    models = pickle.load((ROOT / "team_reference_models.pkl").open("rb"))
    pieces, model_matches, h3_matches = [], [], []
    for i in range(1, 17):
        result = cached[f"old_fold{i:02d}"]
        ((_, score),) = result["predictions"].items()
        a = result["val_keys"][["stock_id", "target_month", "y"]].copy()
        a["retrained_score"] = score
        pieces.append(a)
        expected = next(m for m in models if m["fold"] == i)
        model_matches.append(result["models"][0]["raw"] == expected["raw"])
        h3_matches.append(result["models"][0]["h3_label"] == expected["h3_label"])
    joined = pd.concat(pieces, ignore_index=True).merge(
        reference,
        on=["stock_id", "target_month"],
        validate="one_to_one",
        suffixes=("_run", "_team"),
    )
    assert len(joined) == len(reference) == 133876
    assert np.array_equal(joined.y_run.to_numpy(), joined.y_team.to_numpy())
    gap = float(np.max(np.abs(joined.retrained_score - joined.reference_score)))
    actual = mt.monthly_ic(
        joined.target_month.to_numpy(), joined.retrained_score.to_numpy(), joined.y_run.to_numpy()
    ).ic
    expected = mt.monthly_ic(
        joined.target_month.to_numpy(), joined.reference_score.to_numpy(), joined.y_team.to_numpy()
    ).ic
    ic_gap = float(np.max(np.abs(actual - expected)))
    report = dict(
        rows=len(joined),
        max_score_gap=gap,
        max_monthly_ic_gap=ic_gap,
        mean_ic=float(actual.mean()),
        team_mean_ic=float(expected.mean()),
        identical_model_files=sum(model_matches),
        identical_h3_selections=sum(h3_matches),
        passed=gap <= 1e-7 and ic_gap <= 1e-12 and all(h3_matches),
    )
    write_json(OUT / "baseline_reproduction.json", report)
    print("Baseline reproduction:", json.dumps(report), flush=True)
    assert report["passed"], "Team baseline was not reproduced; new EPU training was NOT started."


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        previous = (
            json.loads((OUT / "progress.json").read_text())
            if (OUT / "progress.json").exists()
            else {}
        )
        progress(
            "failed",
            previous.get("completed", 0),
            previous.get("current", ""),
            traceback.format_exc(),
        )
        raise
