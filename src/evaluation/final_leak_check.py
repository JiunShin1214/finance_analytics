"""정답 누수 점검 ③(7-2, 2026-11-28): 최종 모델(XGB pairwise, 기본+H1+H3+H4)로 한 달 늦추기·정답 섞기.

11-22 LGB 순위 회귀 점검(notebook/tuning_lgb_depth_trees.ipynb)과 같은 방식, 설정은 config main_run(트리 500·깊이 3·lr 0.01·짝 8개).
- 기준: 원래 입력·원래 정답(CPU 재현, Colab GPU 결과 0.1198과 비교)
- 한 달 늦추기: 모든 입력을 한 달 전 값으로 바꿔 같은 목표(t+1) 예측. 미래 정보가 섞였다면 IC가 크게 무너진다
- 정답 섞기: 같은 달 안에서 다음 달 수익률을 종목끼리 섞어(seed 0) 학습, 원래 수익률로 평가. IC가 0 근처여야 정상
CPU 실행(XGB). 결과는 분석 폴더의 leak_check.json.

실행: python -m src.evaluation.final_leak_check <분석 폴더> [--folds 1,2]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.evaluation import base_model_runs as bmr
from src.evaluation import model_test as mt
from src.features.h3 import compute_h3_sigma_grid

ROOT = Path(__file__).resolve().parents[2]
SET, KIND = "base+h1+h3+h4", "xgb_pairwise"


def variants(prep: dict, seed: int = 0) -> dict:
    D = prep["data"]
    X = [c for c in D.columns if c.startswith("x_")]
    prev = D[["stock_id", "target_month", *X]].copy()
    prev["target_month"] = (pd.PeriodIndex(prev.target_month, freq="M") + 1).astype(str)
    lag = D.drop(columns=X).merge(prev, on=["stock_id", "target_month"], how="left")
    lag[X] = lag[X].fillna(lag.groupby("target_month")[X].transform("mean")).fillna(0.0)
    assert len(lag) == len(D) and (lag.stock_id.to_numpy() == D.stock_id.to_numpy()).all()
    rng = np.random.default_rng(seed)
    shuf = D.copy()
    obs = shuf.y.notna()
    shuf.loc[obs, "y"] = shuf[obs].groupby("target_month").y.transform(lambda s: rng.permutation(s.to_numpy()))
    for name, arr in mt.monthly_target_transforms(shuf.y, shuf.train.to_numpy(), shuf.target_month).items():
        shuf["t_" + name] = arr
    return {"base": prep, "lag": {**prep, "data": lag}, ("shuffle" if seed == 0 else f"shuffle_s{seed}"): {**prep, "data": shuf}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--folds", default=None)
    ap.add_argument("--only", default="base,lag,shuffle")
    ap.add_argument("--seeds", default="0", help="정답 섞기 시드(쉼표). 0이 아닌 시드는 shuffle_s<n>")
    a = ap.parse_args(argv)
    config = yaml.safe_load((ROOT / "config/experiment.yaml").read_text(encoding="utf-8"))
    run = bmr.main_run_spec(config)
    n = int(run["trees"])
    mt.boosting.MAX_TREES = n
    panel = pd.read_parquet(ROOT / config["PATHS"]["panel"], columns=["stock_id", "month", "return", "eligible"])
    elig = pd.read_parquet(ROOT / config["PATHS"]["eligibility"])
    prep = bmr.prepare(ROOT, config, "boosting", input_transform="rank", h3_grid=compute_h3_sigma_grid(panel, elig))
    del panel, elig
    cols = bmr.input_sets("boosting")[SET]
    target, loss = run["kinds"][KIND]
    setting = [(KIND, target, loss, int(run["depth"]), float(run["learning_rate"]))]
    ov = dict(run["pairwise_pairs"])
    folds = None
    if a.folds:
        keep = {int(x) for x in a.folds.split(",")}
        folds = [f for f in mt.plan_folds(config["MODEL_GRID"]) if f["fold"] in keep]
    y_true = prep["data"].set_index(["stock_id", "target_month"]).y
    out = Path(a.out)
    path = out / "leak_check.json"
    res = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    todo = {}
    for sd in (int(x) for x in a.seeds.split(",")):
        for name, p in variants(prep, sd).items():
            if name in a.only.split(",") or (name.startswith("shuffle_s") and "shuffle" in a.only.split(",")):
                todo.setdefault(name, p)
    for name, p in todo.items():
        t0 = time.perf_counter()
        r = mt.run_boosting(p, config, KIND, phase="basefeat", settings=setting, sets={SET: cols}, overrides=ov,
                            fixed_trees=[n], folds=folds, device="cpu")
        vk = r["val_keys"]
        y = y_true.reindex(pd.MultiIndex.from_frame(vk[["stock_id", "target_month"]])).to_numpy()
        key = [k for k in r["predictions"] if k.endswith(f"_t{n}")][0]
        ic = mt.monthly_ic(vk.target_month.to_numpy(), r["predictions"][key], y).ic
        res[name] = {"mean_ic": float(ic.mean()), "icir": float(ic.mean() / ic.std(ddof=1)), "months": int(ic.notna().sum()),
                     "seconds": round(time.perf_counter() - t0), "folds": a.folds or "all"}
        print(name, res[name], flush=True)
        path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
