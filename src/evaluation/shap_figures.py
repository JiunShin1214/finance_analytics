"""본 실행 SHAP 발표용 그림(2026-11-23). 결과 폴더의 shap_values.parquet·models.pkl과 전처리(prepared)만 쓴다. 재학습 없음.

그림 한 장 = 모델 하나·패널 하나(2026-11-15 발표 규칙). 색은 model_figures와 같은 파랑·주황(검증 스크립트 통과).
  ① shap_importance_<모델>.png  피처별 평균 |SHAP| (전체 피처)
  ② shap_beeswarm_<모델>.png    상위 피처의 행별 SHAP, 점 색 = 그 피처 입력값 백분위(낮음 파랑 → 높음 주황)
  ③ shap_dependence_<모델>_<피처>.png  입력값(순위)에 따른 SHAP 점과 구간 평균선
입력값은 예측 때와 같은 행렬(Fold 바깥 검증 행, 빈 칸 0)을 다시 만들어 SHAP 행과 맞춘다(종목·월 키 확인).
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src.evaluation import model_figures as mf
from src.evaluation import model_test as mt

plt = mf.plt
LOW, MID, HIGH = mf.TRAIN, '#d6d5d0', mf.VALID
DIVERGING = LinearSegmentedColormap.from_list('low_high', [LOW, MID, HIGH])
FEATURE_LABELS = {
    'str': 'STR(단기 반전)', 'ltr': '장기 반전', 'high52': '52주 최고가', 'turnover': '회전율', 'ln_dvol': 'ln 거래대금',
    'illiq': '비유동성', 'ivol': '고유 변동성', 'max_ret': 'MAX', 'beta': '베타', 'ln_price': 'ln 주가', 'roa': 'ROA',
    'ep': 'E/P', 'dy': '추정 배당', 'rmw': 'RMW', 'mkt_ret': '시장수익률', 'mkt_ret3': '시장 3개월 누적',
    'mkt_vol12': '시장 변동성', 'breadth': '상승 종목 비율', 'size': 'Size', 'bm': 'B/M', 'mom': 'Mom', 'sigma': 'σ (H3)',
    'debt': '부채비율 (H2)', 'policy': '정책 (H2)', 'policy_x_debt': '정책 × 부채 (H2)', 'h4_interaction': 'EPU × Mom (H4)',
    'epu_raw': 'EPU (H4)', 'cfp': 'CF/P', 'gpa': 'GP/A', 'sp': 'S/P', 'asset_growth': '자산 성장률', 'pct_accruals': '비율 발생액',
    'sales_growth': '매출 성장률'}
KEYS = ['model', 'input_set', 'fold', 'valid_year', 'stock_id', 'target_month', 'base_value']


def load(folder) -> tuple[pd.DataFrame, list]:
    folder = Path(folder)
    with (folder / 'models.pkl').open('rb') as f:
        models = pickle.load(f)
    return pd.read_parquet(folder / 'shap_values.parquet'), models


def inputs_for(prepared: dict, config, values: pd.DataFrame, models: list, input_set: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(SHAP 표, 입력 표) 같은 행 순서. 한 세트만."""
    v = values[values.input_set.eq(input_set)].reset_index(drop=True)
    folds = {f['fold']: f for f in mt.plan_folds(config['MODEL_GRID'])}
    data = prepared['data']
    parts = []
    for m in sorted((m for m in models if m['input_set'] == input_set), key=lambda z: z['fold']):
        rows = mt.fold_rows(prepared, folds[m['fold']])['out']
        x = pd.DataFrame(mt._design(data, m['columns'], rows, fill=True), columns=m['features'])
        x.insert(0, 'target_month', data.target_month.to_numpy()[rows])
        x.insert(0, 'stock_id', data.stock_id.to_numpy()[rows])
        parts.append(x)
    x = pd.concat(parts, ignore_index=True)
    if len(x) != len(v) or not (x.stock_id.to_numpy() == v.stock_id.to_numpy()).all() \
            or not (x.target_month.to_numpy() == v.target_month.to_numpy()).all():
        raise ValueError('shap_rows_and_inputs_differ')
    feats = [c for c in v.columns if c not in KEYS and v[c].notna().all()]
    return v[feats], x[feats]


def _label(f: str) -> str:
    return FEATURE_LABELS.get(f, f)


def importance_bar(shap: pd.DataFrame, model_label: str, out: Path, name: str) -> Path:
    imp = shap.abs().mean().sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 0.28 * len(imp) + 1.2))
    y = np.arange(len(imp))
    ax.barh(y, imp.to_numpy(), height=0.72, color=mf.TRAIN)
    ax.set_yticks(y, [_label(f) for f in imp.index])
    for i, val in enumerate(imp.to_numpy()):
        if i >= len(imp) - 5:                                      # 상위 5개만 값 표시
            ax.annotate(f'{val:.4f}', xy=(val, i), xytext=(4, 0), textcoords='offset points', va='center', fontsize=8.5,
                        color=mf.INK2)
    ax.grid(axis='y', visible=False)
    ax.set_xlim(0, imp.max() * 1.15)
    ax.set_title(f'{model_label}: 피처별 평균 |SHAP|')
    ax.set_xlabel('평균 |SHAP| (예측 점수에 대한 기여 크기)')
    fig.tight_layout()
    path = out / f'shap_importance_{name}.png'
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _swarm_offsets(s: np.ndarray, bins: int = 120, width: float = 0.38, rng=None) -> np.ndarray:
    """값 구간마다 점을 위아래로 번갈아 쌓아 밀도 모양을 만든다(가장 붐비는 구간이 ±width)."""
    edges = np.linspace(s.min(), s.max(), bins + 1)
    b = np.clip(np.digitize(s, edges) - 1, 0, bins - 1)
    order = rng.permutation(len(s)) if rng is not None else np.arange(len(s))
    off = np.zeros(len(s))
    counts = np.zeros(bins, int)
    for i in order:
        k = counts[b[i]]
        counts[b[i]] += 1
        off[i] = ((k + 1) // 2) * (1 if k % 2 else -1)
    return off / max(1, np.abs(off).max()) * width


def beeswarm(shap: pd.DataFrame, x: pd.DataFrame, model_label: str, out: Path, name: str, *, top: int = 12,
             sample: int = 4000, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    feats = shap.abs().mean().sort_values(ascending=False).index[:top][::-1]
    idx = rng.choice(len(shap), size=min(sample, len(shap)), replace=False)
    fig, ax = plt.subplots(figsize=(8.5, 0.5 * top + 1.4))
    for j, f in enumerate(feats):
        s = shap[f].to_numpy()[idx]
        c = pd.Series(x[f].to_numpy()[idx]).rank(pct=True).to_numpy()          # 입력값 백분위(시장 공통 변수도 같은 기준)
        ax.scatter(s, j + _swarm_offsets(s, rng=rng), c=c, cmap=DIVERGING, vmin=0, vmax=1, s=5, linewidths=0, alpha=0.8,
                   rasterized=True)
    ax.axvline(0, color=mf.MUTED, linewidth=1)
    ax.set_yticks(np.arange(len(feats)), [_label(f) for f in feats])
    ax.grid(axis='y', visible=False)
    ax.set_title(f'{model_label}: 피처 값과 SHAP (상위 {top}개)')
    ax.set_xlabel('SHAP (오른쪽 = 다음 달 순위를 높게 예측)')
    sm = plt.cm.ScalarMappable(cmap=DIVERGING, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02, ticks=[0, 1])
    cb.ax.set_yticklabels(['낮음', '높음'])
    cb.set_label('피처 값', color=mf.INK2)
    cb.outline.set_visible(False)
    fig.tight_layout()
    path = out / f'shap_beeswarm_{name}.png'
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def dependence(shap: pd.DataFrame, x: pd.DataFrame, feature: str, model_label: str, out: Path, name: str, *,
               sample: int = 15000, bins: int = 40, seed: int = 0, xlabel: str | None = None) -> Path:
    rng = np.random.default_rng(seed)
    xs, ss = x[feature].to_numpy(), shap[feature].to_numpy()
    idx = rng.choice(len(xs), size=min(sample, len(xs)), replace=False)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.scatter(xs[idx], ss[idx], s=4, color=mf.TRAIN, alpha=0.25, linewidths=0, rasterized=True, label='종목·월')
    q = pd.qcut(pd.Series(xs).rank(method='first'), bins, labels=False)
    line = pd.DataFrame({'x': xs, 's': ss, 'q': q}).groupby('q').mean()
    ax.plot(line.x, line.s, color=mf.VALID, label='구간 평균')
    ax.axhline(0, color=mf.MUTED, linewidth=1)
    ax.set_title(f'{model_label}: {_label(feature)} 값에 따른 SHAP')
    ax.set_xlabel(xlabel or f'{_label(feature)} (매달 순위, -1 ~ +1)')
    ax.set_ylabel('SHAP')
    ax.set_xlim(xs.min() - 0.05, xs.max() + 0.05)
    ax.legend(loc='upper left', fontsize=9)
    fig.tight_layout()
    path = out / f'shap_dependence_{name}_{feature}.png'
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path
