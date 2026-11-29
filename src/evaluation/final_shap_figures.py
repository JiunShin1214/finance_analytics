"""최종 모델 SHAP 그림 4종(7-1, 2026-11-28): XGB pairwise, 기본+H1+H3+H4, 저장된 SHAP 결과(재학습 없음).

① 중요도 막대 ② beeswarm(상위 12) ③ 의존도(상위 4 피처) ④ 상호작용 히트맵(상위 12 피처 쌍의 평균 |SHAP 상호작용|, 16 Fold 행 수 가중).
①~③은 src/evaluation/shap_figures.py 함수를 그대로 쓴다. 입력 행렬은 예측 때와 같은 전처리를 다시 만든다(약 5분).
실행: python -m src.evaluation.final_shap_figures <분석 폴더> <검증 결과 폴더>
검증 결과 폴더 = models.pkl·shap_values.parquet·shap_interactions.csv가 있는 곳. 출력: 분석 폴더의 figures/, shap_top.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.evaluation import base_model_runs as bmr
from src.evaluation import model_figures as mf
from src.evaluation import shap_figures as sf
from src.features.h3 import compute_h3_sigma_grid

ROOT = Path(__file__).resolve().parents[2]
SET, MODEL, LABEL = "base+h1+h3+h4", "xgb_pairwise", "XGB pairwise"


def interaction_heatmap(inter: pd.DataFrame, out: Path, top: int = 12) -> Path:
    d = inter[inter.model.eq(MODEL) & inter.input_set.eq(SET)]
    w = d.assign(v=d.mean_abs * d.rows).groupby(["feature_a", "feature_b"]).v.sum() / \
        d.groupby(["feature_a", "feature_b"]).rows.sum()
    mat = w.unstack()
    mat = mat.combine_first(mat.T)
    feats = (mat.sum(axis=1)).sort_values(ascending=False).index[:top]
    arr = mat.loc[feats, feats].to_numpy(dtype=float, copy=True)
    np.fill_diagonal(arr, np.nan)                            # 대각(주효과)은 빼고 쌍만
    m = pd.DataFrame(arr, index=feats, columns=feats)
    plt = mf.plt
    fig, ax = plt.subplots(figsize=(8.2, 7))
    im = ax.imshow(m.to_numpy(), cmap=sf.DIVERGING, vmin=0, vmax=np.nanmax(m.to_numpy()))
    labels = [sf._label(f) for f in feats]
    ax.set_xticks(range(len(feats)), labels, rotation=60, ha="right")
    ax.set_yticks(range(len(feats)), labels)
    ax.grid(False)
    for i in range(len(feats)):
        for j in range(len(feats)):
            if i != j and m.iat[i, j] >= np.nanpercentile(m.to_numpy(), 90):
                ax.text(j, i, f"{m.iat[i, j]:.4f}", ha="center", va="center", fontsize=6.5, color=mf.INK2)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("평균 |SHAP 상호작용|", color=mf.INK2)
    cb.outline.set_visible(False)
    ax.set_title(f"{LABEL}: 피처 쌍 상호작용 (상위 {top}개, 대각 제외)")
    fig.tight_layout()
    path = out / "shap_interaction_heatmap_final.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        raise SystemExit("사용: python -m src.evaluation.final_shap_figures <분석 폴더> <검증 결과 폴더>")
    out, run = Path(args[0]), Path(args[1])
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((ROOT / "config/experiment.yaml").read_text(encoding="utf-8"))
    values, models = sf.load(run)
    values = values[values.model.eq(MODEL)]
    panel = pd.read_parquet(ROOT / config["PATHS"]["panel"], columns=["stock_id", "month", "return", "eligible"])
    elig = pd.read_parquet(ROOT / config["PATHS"]["eligibility"])
    grid = compute_h3_sigma_grid(panel, elig)
    del panel, elig
    prep = bmr.prepare(ROOT, config, "boosting", input_transform="rank", h3_grid=grid)
    shap, x = sf.inputs_for(prep, config, values, [m for m in models if m["model"] == MODEL], SET)
    paths = [sf.importance_bar(shap, LABEL, fig_dir, "final"), sf.beeswarm(shap, x, LABEL, fig_dir, "final")]
    raw = {"mkt_ret", "mkt_ret3", "mkt_vol12", "breadth", "epu_raw", "h4_interaction"}
    for f in shap.abs().mean().sort_values(ascending=False).index[:4]:
        if f in raw:   # 값 그대로인 입력은 극단값이 축을 늘려 1~99% 범위 행만 그린다(그림 표시용, 계산 아님)
            lo, hi = np.nanpercentile(x[f], [1, 99])
            keep = (x[f] >= lo).to_numpy() & (x[f] <= hi).to_numpy()
            paths.append(sf.dependence(shap[keep].reset_index(drop=True), x[keep].reset_index(drop=True), f, LABEL, fig_dir,
                                       "final", xlabel=f"{sf._label(f)} (값 그대로, 1~99% 범위)"))
        else:
            paths.append(sf.dependence(shap, x, f, LABEL, fig_dir, "final"))
    paths.append(interaction_heatmap(pd.read_csv(run / "shap_interactions.csv"), fig_dir))
    imp = shap.abs().mean().sort_values(ascending=False)
    (out / "shap_top.csv").write_text(imp.rename("mean_abs_shap").to_csv(), encoding="utf-8")
    for p in paths:
        print(Path(p).as_posix())
    return 0


if __name__ == "__main__":
    sys.exit(main())
