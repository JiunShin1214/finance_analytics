"""Prepare the development-only EPU comparison from the recorded team snapshot."""

import argparse
import hashlib
import json
import pickle
import shutil
import sys
import tempfile
from pathlib import Path

if __package__:
    from .inputs import code_fingerprint, load_bbd, sha256
else:
    from inputs import code_fingerprint, load_bbd, sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[4])
    parser.add_argument("--output", type=Path, required=True, help="New private bundle directory")
    parser.add_argument("--bbd-xls", type=Path)
    parser.add_argument("--reference-predictions", type=Path)
    parser.add_argument("--reference-models", type=Path)
    args = parser.parse_args()
    HERE = Path(__file__).resolve().parent
    REPO = args.repo.resolve()
    ROOT = args.output.resolve()
    manifest = json.loads((HERE / "experiment.json").read_text(encoding="utf-8"))
    args.bbd_xls = args.bbd_xls or REPO / "data/raw/external_data/new_epu_original.xls"
    args.reference_predictions = (
        args.reference_predictions or REPO / manifest["reference_files"]["predictions"]["path"]
    )
    args.reference_models = (
        args.reference_models or REPO / manifest["reference_files"]["models"]["path"]
    )
    if ROOT.exists() and any(ROOT.iterdir()):
        raise ValueError("Preparation requires an empty output directory")
    ROOT.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, expected in manifest["source_hashes"].items():
        path = REPO / name
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Team input snapshot differs: {name}")
        hashes[name] = actual
    if hashlib.sha256(args.bbd_xls.read_bytes()).hexdigest() != manifest["new_epu_sha256"]:
        raise ValueError("BBD workbook differs from the recorded experiment")
    sys.path.insert(0, str(REPO))
    import numpy as np
    import pandas as pd
    import xgboost as xgb

    from src.evaluation import base_model_runs as bmr
    from src.evaluation import final_validation as fv
    from src.evaluation import model_test as mt
    from src.features.h3 import compute_h3_sigma_grid

    config = fv.final_config(fv.load_config(REPO))
    if config["FINAL_MODEL"] != manifest["final_model"]:
        raise ValueError("Final model settings differ from the recorded EPU experiment")
    runtime_hash = code_fingerprint(REPO)
    for argument, key in (
        (args.reference_predictions, "predictions"),
        (args.reference_models, "models"),
    ):
        if sha256(argument) != manifest["reference_files"][key]["sha256"]:
            raise ValueError(f"Reference file differs: {key}")
    print("Preparing team input snapshot", flush=True)
    panel = pd.read_parquet(
        REPO / config["PATHS"]["panel"], columns=["stock_id", "month", "return", "eligible"]
    )
    assert panel.month.between("2000-01", "2021-12").all()
    grid = compute_h3_sigma_grid(panel, pd.read_parquet(REPO / config["PATHS"]["eligibility"]))
    prep = bmr.prepare(REPO, config, "boosting", input_transform="rank", h3_grid=grid)
    new = load_bbd(args.bbd_xls)
    new.to_csv(ROOT / "new_epu.csv", index=False)
    h4 = pd.read_parquet(REPO / config["PATHS"]["h4"])
    h4["epu_raw"] = h4.base_month.map(new.set_index("month").epu_raw)
    assert h4.epu_raw.notna().all()
    h4["h4_interaction"] = h4.mom * h4.epu_raw
    h4["epu_month"] = h4.base_month
    h4.to_parquet(ROOT / "h4_epu_bbd.parquet", index=False)
    cfg_new = json.loads(json.dumps(config))
    # The shared loader permits only relative data/ paths. Use a dedicated
    # temporary input without replacing the team's original H4 parquet.
    temporary_root = (REPO / "data/processed").resolve()
    with tempfile.TemporaryDirectory(prefix="epu_comparison_", dir=temporary_root) as directory:
        temporary = Path(directory).resolve()
        if not temporary.is_relative_to(temporary_root):
            raise ValueError("Temporary H4 path escaped data/processed")
        bbd_input = temporary / "h4_epu_bbd.parquet"
        h4.to_parquet(bbd_input, index=False)
        cfg_new["PATHS"]["h4"] = bbd_input.relative_to(REPO).as_posix()
        prep_new = bmr.prepare(REPO, cfg_new, "boosting", input_transform="rank", h3_grid=grid)
    changed = ["x_epu_raw", "x_h4_interaction"]
    pd.testing.assert_frame_equal(
        prep["data"].drop(columns=changed), prep_new["data"].drop(columns=changed)
    )
    vk = mt.validation_rows(prep, config)
    pd.testing.assert_frame_equal(vk, mt.validation_rows(prep_new, cfg_new))
    team_pred = pd.read_parquet(args.reference_predictions)
    cid = [c for c in team_pred if "|base+h1+h3+h4|" in c]
    assert len(cid) == 1, cid
    cid = cid[0]
    keys = ["stock_id", "target_month"]
    team = team_pred[keys + ["y", cid]].rename(columns={cid: "reference_score"})
    test = vk[keys + ["y"]].merge(
        team, on=keys, validate="one_to_one", suffixes=("_prepared", "_team")
    )
    assert len(test) == len(vk) == len(team) == 133876
    assert np.array_equal(test.y_prepared.to_numpy(), test.y_team.to_numpy())
    models = pickle.load((args.reference_models).open("rb"))
    models = [m for m in models if m["input_set"] == "base+h1+h3+h4"]
    assert len(models) == 16
    cols = bmr.input_sets("boosting")["base+h1+h3+h4"]
    assert all(m["features"] == cols and m["n_trees"] == 500 for m in models)
    team.to_parquet(ROOT / "team_reference_predictions.parquet", index=False)
    pickle.dump(models, (ROOT / "team_reference_models.pkl").open("wb"))
    replay = []
    for m in models:
        rows = (
            prep["data"].predict.to_numpy(bool) & prep["data"].year.eq(m["valid_year"]).to_numpy()
        )
        a = prep["data"].loc[rows]
        booster = xgb.Booster()
        booster.load_model(bytearray(m["raw"]))
        booster.set_param({"device": "cpu", "nthread": 2})
        scores = booster.predict(xgb.DMatrix(a[m["columns"]].to_numpy(float)))
        out = a[keys].copy()
        out["replayed_score"] = scores
        replay.append(out)
    replayed = pd.concat(replay, ignore_index=True).merge(team, on=keys, validate="one_to_one")
    gap = float(np.max(np.abs(replayed.replayed_score - replayed.reference_score)))
    same = bool(
        np.array_equal(replayed.replayed_score.to_numpy(), replayed.reference_score.to_numpy())
    )
    assert gap <= 1e-7, f"Team input/model replay differs: {gap}"
    print("TEAM MODEL REPLAY PASSED", len(replayed), "max gap", gap, "bit exact", same, flush=True)
    pickle.dump(
        {"old": prep, "new": prep_new, "config": config}, (ROOT / "prepared.pkl").open("wb")
    )
    shutil.copy2(args.bbd_xls, ROOT / "new_epu_original.xls")
    audit = {
        "main_commit": "c7edab3f707b19b6d7be995db7b23b4608bde662",
        "source": "team shared Drive development data, downloaded 2026-12-08",
        "runtime_code_sha256": runtime_hash,
        "source_hashes": hashes,
        "final_model": config["FINAL_MODEL"],
        "rows": len(vk),
        "months": vk.target_month.nunique(),
        "changed_input_columns": changed,
        "new_epu_period": [new.month.min(), new.month.max()],
        "reference_mean_ic": 0.11702962161983806,
        "team_model_replay": {"rows": len(replayed), "max_score_gap": gap, "bit_exact": same},
        "new_epu_sha256": hashlib.sha256((ROOT / "new_epu_original.xls").read_bytes()).hexdigest(),
    }
    (ROOT / "input_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
