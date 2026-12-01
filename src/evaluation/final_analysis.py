"""최종 모델 결과 분석(2026-11-29): 검증 기간(2006~2021, 16 Fold)과 테스트 기간(2022~2025, 고정 모델)을 같은 방식으로.

입력(읽기만)
- 검증: XGB pairwise 16 Fold 결과 폴더(monthly_ic.csv, validation_predictions.parquet). 세트 = 기본, +H1, +H3, +H1+H3, 최종.
- 테스트: src.final_predict --execute 결과 폴더(predictions_<세트>.csv). 같은 세트.
- 표: 검증은 학습용 표(PATHS), 테스트는 최종 표(data/final). 요인·H4 검정에 쓴다.
다른 모델(LGB·XGB 순위 회귀·선형)과의 비교는 넣지 않는다(2026-11-29 사용자: 다른 모델은 다시 학습하지 않음).

검정 규칙은 validation_analysis와 같다: 평균 월별 IC·IC 차이의 Newey-West t(시차 floor(4(T/100)^(2/9))), 가설 3개 Holm,
Harvey·Liu·Zhu t > 3 표시. 포트폴리오는 기준월 말 시가총액이 있는 적격 종목으로
예측 순위 10분위와 비중(동일·시가총액)을 먼저 정한다(다음 달 수익률을 보지 않음, 2026-11-29 수정). 다음 달 수익률이 없는 종목은
평균에서 뺀 조건부 성과와 0으로 둔 민감도를 함께 낸다. 공매도 금지 구간(목표월 근사):
검증 2020-03~2021-05, 테스트 2023-11~2025-03. 금리 국면: 같은 방향 기준금리 변경의 첫 달~마지막 달 = 인상기·인하기,
그 밖은 동결기(목표월 기준, 관례 정의). 기준금리 변경일: 2021년까지 src.h2 공식 표 전사, 2022~2025는 한국은행 공식 표
(https://www.bok.or.kr/portal/singl/baseRate/list.do?dataSeCd=01&menuNo=200761, 2026-11-29 조회).

학습 없는 점수: 문헌의 방향대로 순위만 평균한 점수와 피처별 IC를 같은 기간에서 본다(모형이 더하는 몫을 읽기 위해).
SHAP 그림: 검증 16 Fold의 저장된 SHAP 결과로 중요도·beeswarm·의존도·상호작용(재학습 없음, 약 5분).

실행: python -m src.evaluation.final_analysis <검증 결과 폴더> <테스트 예측 폴더> <출력 폴더>
출력: report.md, run.json, simple_scores.csv, shap_top.csv, figures/
"""
from __future__ import annotations

import json
import math
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from src.evaluation import final_validation as fv
from src.evaluation import validation_analysis as va

ROOT = Path(__file__).resolve().parents[2]
SETS = list(fv.SETS)
FINAL = fv.final_input_set(fv.load_config())      # config FINAL_MODEL
STEPS = {'H1': ('base', 'base+h1'), 'H3': ('base', 'base+h3'), 'H4': ('base+h1+h3', 'base+h1+h3+h4')}
MODEL, LABEL = 'xgb_pairwise', 'XGB pairwise'
# 학습 없는 점수의 방향(문헌): 변동성·회전율·최대 일수익률·베타·단기 반전·비율 발생액 −, 나머지 +
SCORE_SIGN = {'ivol': -1, 'sigma': -1, 'max_ret': -1, 'turnover': -1, 'beta': -1, 'str': -1, 'bm': 1, 'ep': 1, 'cfp': 1, 'dy': 1, 'roa': 1,
        'gpa': 1, 'mom': 1, 'size': 1, 'high52': 1, 'pct_accruals': -1}
SCORE_SETS = {'저위험 3개(ivol·turnover·max)': ['ivol', 'turnover', 'max_ret'],
        '가치 3개(bm·ep·cfp)': ['bm', 'ep', 'cfp'],
        '저위험+가치+배당 7개': ['ivol', 'turnover', 'max_ret', 'bm', 'ep', 'cfp', 'dy'],
        '회계·배당 없이 시장자료만(ivol·turnover·max·str)': ['ivol', 'turnover', 'max_ret', 'str'],
        '자기자본·재무·배당·EPU 없이(ivol·sigma·turnover·max·beta·str·mom·high52)':
            ['ivol', 'sigma', 'turnover', 'max_ret', 'beta', 'str', 'mom', 'high52']}
SCORE_SINGLES = ('ivol', 'sigma', 'turnover', 'max_ret', 'bm', 'dy', 'ep', 'cfp', 'str', 'mom', 'size')
SCORE_PERIODS = (('2006-01', '2021-12'), ('2022-01', '2025-12'))
SHORT_BAN = {'validation': ('2020-03', '2021-05'), 'test': ('2023-11', '2025-03')}
RATE_EVENTS_2022 = [('2022-01-14', 1.25), ('2022-04-14', 1.50), ('2022-05-26', 1.75), ('2022-07-13', 2.25),
                    ('2022-08-25', 2.50), ('2022-10-12', 3.00), ('2022-11-24', 3.25), ('2023-01-13', 3.50),
                    ('2024-10-11', 3.25), ('2024-11-28', 3.00), ('2025-02-25', 2.75), ('2025-05-29', 2.50)]


def rate_regimes(last_month: str) -> pd.Series:
    """목표월 → '인상기'·'인하기'·'동결기'."""
    from src.h2.preprocessing.build_bok_rate_history import EVENTS
    ev = [(d, float(r)) for d, r in (line.split(',') for line in EVENTS.splitlines())] + RATE_EVENTS_2022
    ev = pd.DataFrame(ev, columns=['date', 'rate']).sort_values('date')
    ev['chg'] = ev.rate.diff()
    ev = ev[ev.chg.notna() & ev.chg.ne(0)]
    ev['month'] = pd.to_datetime(ev.date).dt.to_period('M')
    ev['sign'] = np.sign(ev.chg)
    ev['spell'] = (ev.sign != ev.sign.shift()).cumsum()
    months = pd.period_range('2001-01', last_month, freq='M')
    out = pd.Series('동결기', index=months.astype(str))
    for _, g in ev.groupby('spell'):
        span = pd.period_range(g.month.min(), g.month.max(), freq='M').astype(str)
        out[out.index.isin(span)] = '인상기' if g.sign.iloc[0] > 0 else '인하기'
    return out


def validation_inputs(folder: Path, root: Path = ROOT, config: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(월별 IC, 최종 세트의 모든 행 예측, 확인 기록). 저장 예측에는 다음 달 수익률이 있는 행만 있어, 포트폴리오 구성에 필요한
    나머지 행은 저장된 Fold 모델로 예측한다(학습 없음). 저장 예측과 다시 만든 예측이 다르면(입력 표가 바뀐 경우) 멈춘다."""
    m = pd.read_csv(folder / 'monthly_ic.csv')
    m = m[m.scope.eq('full') & m.model.eq('xgb_pairwise')]
    ics = m.pivot_table(index='target_month', columns='input_set', values='ic')[SETS]
    v = pd.read_parquet(folder / 'validation_predictions.parquet')
    col = [c for c in v.columns if f'|{FINAL}|' in c]
    assert len(col) == 1, col
    saved = v[['stock_id', 'target_month', 'y']].assign(score=v[col[0]])
    with (folder / 'models.pkl').open('rb') as f:
        models = [x for x in pickle.load(f) if x['input_set'] == FINAL and x['model'] == 'xgb_pairwise']
    pred, record = all_row_predictions(root, config, models)
    return ics, pred, {**record, **check_saved(saved, pred)}


def all_row_predictions(root: Path, config: dict, models: list) -> tuple[pd.DataFrame, dict]:
    import xgboost as xgb
    from src.evaluation import base_model_runs as bmr
    from src.evaluation import model_test as mt
    from src.features.h3 import compute_h3_sigma_grid
    panel = pd.read_parquet(root / config['PATHS']['panel'], columns=['stock_id', 'month', 'return', 'eligible'])
    elig = pd.read_parquet(root / config['PATHS']['eligibility'])
    d = bmr.prepare(root, config, 'boosting', input_transform='rank', h3_grid=compute_h3_sigma_grid(panel, elig))['data']
    parts = []
    for m in models:
        x = d[d.year.eq(m['valid_year'])]
        booster = mt.boosting.load_model(m['library'], m['raw'], device='cpu')
        score = booster.predict(xgb.DMatrix(x[m['columns']].to_numpy(float)), iteration_range=(0, int(m['n_trees'])))
        parts.append(x[['stock_id', 'target_month', 'eligible', 'y']].assign(score=score))
    out = pd.concat(parts, ignore_index=True)
    return out, {'folds': len(models), 'rows': int(len(out)), 'rows_without_return': int(out.y.isna().sum()),
                 'ineligible_rows_with_return': int((out.y.notna() & ~out.eligible.eq(True)).sum())}


def check_saved(saved: pd.DataFrame, pred: pd.DataFrame, tol: float = 1e-4) -> dict:
    j = saved.merge(pred, on=['stock_id', 'target_month'], how='left', suffixes=('', '_new'))
    gap = float((j.score - j.score_new).abs().max())
    if j.score_new.isna().any() or not np.array_equal(j.y.to_numpy(), j.y_new.to_numpy()) or gap > tol:
        raise ValueError(f'saved_validation_predictions_differ:{gap}')
    return {'max_gap_to_saved': gap}


def test_inputs(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    from src import final_predict as fp
    ics, preds = {}, {}
    for s in SETS:
        p = pd.read_csv(folder / f"self_test_with_y_{s.replace('+', '_')}.csv", dtype={'stock_id': str})
        p, ics[s] = fp.self_test(p)          # 목표월 2022-01~2025-12, 정확히 48개월인지 검사
        preds[s] = p
    return pd.DataFrame(ics)[SETS], preds[FINAL][['stock_id', 'target_month', 'y', 'score']]   # y가 빈 행도(구성에 필요)


def ic_tests(ics: pd.DataFrame, extra_p: dict | None = None) -> dict:
    """세트별 IC와 가설 기여(IC 차이). Holm은 보정 집합 전체로 계산한다: 검증은 튜닝의 가설별 기여와 같은 네 비교(extra_p = H2의 p),
    테스트는 H2 자료가 2022년 이후에 없어 세 비교."""
    out = {'sets': {}, 'contrib': {}}
    for s in ics.columns:
        x = ics[s].dropna()
        out['sets'][s] = {**va.nw(x), 'icir': float(x.mean() / x.std(ddof=1)), 'pos_share': float((x > 0).mean()),
                          'median': float(x.median())}
    res = {h: va.nw(ics[b] - ics[a]) for h, (a, b) in STEPS.items()}
    adj = va.holm({**{h: r['p'] for h, r in res.items()}, **(extra_p or {})})
    for h in res:
        res[h]['p_holm'] = adj[h]
        res[h]['hlz_t_gt_3'] = abs(res[h]['t']) > 3
    out['contrib'], out['holm_tests'] = res, [*res, *(extra_p or {})]
    return out


def h4_test(root: Path, config: dict, first: str, last: str) -> dict:
    """validation_analysis.h4_test와 같은 계산을 기준월 first~last로."""
    from src.features.h4 import load_epu
    mom = pd.read_parquet(root / config['PATHS']['mom'])
    ret = pd.read_parquet(root / config['PATHS']['panel'], columns=['stock_id', 'month', 'return'])
    ret['base_month'] = (pd.PeriodIndex(ret.month, freq='M') - 1).astype(str)
    d = mom[mom.eligible.eq(True) & mom.mom_available.eq(True) & mom.base_month.between(first, last)].merge(
        ret[['stock_id', 'base_month', 'return']], on=['stock_id', 'base_month']).dropna(subset=['mom', 'return'])
    rows = [{'base_month': t, 'ic': stats.spearmanr(g.mom, g['return'])[0]} for t, g in d.groupby('base_month') if len(g) >= 3]
    m = pd.DataFrame(rows).merge(load_epu(root, config['H4'])[['base_month', 'epu_raw']], on='base_month')
    ez = (m.epu_raw - m.epu_raw.mean()) / m.epu_raw.std(ddof=1)
    b, t = va.ols_nw(m.ic.to_numpy(), np.column_stack([np.ones(len(m)), ez]))
    hi = m.epu_raw >= m.epu_raw.median()
    w = stats.ttest_ind(m.ic[hi], m.ic[~hi], equal_var=False)
    return {'months': len(m), 'range': [m.base_month.min(), m.base_month.max()], 'mom_ic': va.nw(m.ic),
            'ic_on_epu': {'coef_per_1sd_epu': float(b[1]), 't': float(t[1]),
                          'p': float(2 * stats.t.sf(abs(t[1]), len(m) - 2))},
            'high_vs_low_epu': {'high_ic': float(m.ic[hi].mean()), 'low_ic': float(m.ic[~hi].mean()),
                                'welch_t': float(w.statistic), 'welch_p': float(w.pvalue)}}


def by_regime(ic: pd.Series, regimes: pd.Series) -> dict:
    r = regimes.reindex(ic.index)
    return {k: {'months': int((r == k).sum()), 'mean_ic': float(ic[r == k].mean()) if (r == k).any() else None}
            for k in ('인상기', '동결기', '인하기')}


def yearly(ic: pd.Series) -> dict:
    return ic.groupby(ic.index.str[:4]).mean().round(4).to_dict()


def analyse(root: Path, config: dict, vfolder: Path, tfolder: Path) -> dict:
    from src import final_predict as fp
    fcfg = fp.final_config(config)
    for k in ('mom', 'h3', 'h1'):
        fcfg['PATHS'][k] = (Path(config['DATA_PERIOD']['final_dir']) / Path(config['PATHS'][k]).name).as_posix()
    vics, vpred, vrec = validation_inputs(vfolder, root, config)
    vpred = vpred[vpred.eligible.eq(True)]      # 구성 대상 = 적격(테스트 예측과 같음)
    tics, tpred = test_inputs(tfolder)
    dev_panel = pd.read_parquet(root / config['PATHS']['panel'], columns=['stock_id', 'month', 'market_cap'])
    fin_panel = pd.read_parquet(root / fcfg['PATHS']['panel'], columns=['stock_id', 'month', 'market_cap'])
    factors = {m: va.factor_returns(root, fcfg, missing=m) for m in ('exclude', 'zero')}
    regimes = rate_regimes(tics.index.max())
    record = fv.tuning_record(root, config, vfolder.name.split('_', 1)[1].split('_xgb')[0])
    h2_p = {'H2': record['tests']['H2']['p']}          # 튜닝의 네 번째 비교(입력에 H2를 더함). 검증 Holm을 같은 집합으로
    res = {'inputs': {'validation': str(vfolder), 'test': str(tfolder)}, 'validation_prediction_check': vrec}
    for name, ics, pred, panel, (first, last) in (
            ('validation', vics, vpred, dev_panel, ('2001-01', '2021-11')),
            ('test', tics, tpred, fin_panel, ('2021-12', tics.index.max()))):
        va.SHORT_BAN = SHORT_BAN[name]
        cfg = config if name == 'validation' else fcfg
        f = ics[FINAL]
        worst = f.nsmallest(5)
        res[name] = {'months': [f.index.min(), f.index.max(), int(f.notna().sum())], 'ic': ic_tests(ics, h2_p if name == 'validation' else None),
                     'yearly_final': yearly(f), 'worst_months': worst.round(4).to_dict(),
                     'rate_regimes': by_regime(f, regimes), 'portfolios': va.portfolios(pred, panel),
                     'factor_alpha': va.factor_alpha(va.portfolio_series(pred, panel), factors['exclude']),
                     'factor_alpha_missing_as_zero': va.factor_alpha(va.portfolio_series(pred, panel, missing='zero'),
                                                                     factors['zero']),
                     'h4': h4_test(root, cfg, first if name == 'validation' else '2021-12', last if name == 'validation'
                                   else (pd.Period(tics.index.max(), 'M') - 1).strftime('%Y-%m'))}
    va.SHORT_BAN = SHORT_BAN['validation']
    return res


def simple_scores(root: Path, config: dict) -> pd.DataFrame:
    """문헌의 방향대로 순위만 평균한 점수와 피처별 IC(학습 없음). 순위와 점수는 적격 종목 전체에서 정하고 채점할 때만 수익률 없는 행을 뺀다."""
    final = root / config['DATA_PERIOD']['final_dir']
    base = pd.read_parquet(final / 'base_features.parquet')
    h1 = pd.read_parquet(final / 'h1_components.parquet')[['stock_id', 'base_month'] + ['size', 'bm', 'mom']]
    h3 = pd.read_parquet(final / 'h3.parquet')[['stock_id', 'base_month'] + ['sigma']]
    p = pd.read_parquet(final / 'panel.parquet', columns=['stock_id', 'month', 'return'])
    p['base_month'] = (pd.PeriodIndex(p.month, freq='M') - 1).astype(str)
    d = base[base.eligible.eq(True)].merge(h1, on=['stock_id', 'base_month'], how='left').merge(h3, on=['stock_id', 'base_month'], how='left').merge(p[['stock_id', 'base_month'] + ['return']], on=['stock_id', 'base_month'], how='left')
    d['month'] = (pd.PeriodIndex(d.base_month, freq='M') + 1).astype(str)
    R = d.groupby('base_month')[list(SCORE_SIGN)].rank(pct=True).sub(.5).fillna(0)
    for c, s in SCORE_SIGN.items():
        R[c] *= s

    def ic(score):
        g = pd.DataFrame({'m': d.month, 's': score, 'y': d['return']}).dropna(subset=['y'])
        r = g.groupby('m').apply(lambda x: x.s.rank().corr(x.y.rank()), include_groups=False)
        out = []
        for a, b in SCORE_PERIODS:
            out += [r[a:b].mean(), r[a:b].mean() / r[a:b].std(ddof=1)]
        return [*out, *(len(r[a:b]) for a, b in SCORE_PERIODS)]

    rows = {n: ic(R[c].mean(axis=1)) for n, c in SCORE_SETS.items()}
    rows |= {f'단독 {c}': ic(R[c]) for c in SCORE_SINGLES}
    return pd.DataFrame(rows, index=['검증 IC', '검증 ICIR', '테스트 IC', '테스트 ICIR', 'n1', 'n2']).T


def interaction_heatmap(inter: pd.DataFrame, out: Path, top: int = 12) -> Path:
    """상위 피처 쌍의 평균 |SHAP 상호작용|(16 Fold 행 수 가중)."""
    from src.evaluation import model_figures as mf, shap_figures as sf
    d = inter[inter.model.eq(MODEL) & inter.input_set.eq(FINAL)]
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


def shap_figures(config: dict, run: Path, out: Path) -> None:
    """검증 16 Fold의 SHAP 그림: 중요도 막대, beeswarm(상위 12), 의존도(상위 4), 상호작용 히트맵(상위 12 쌍)."""
    from src.evaluation import base_model_runs as bmr, shap_figures as sf
    from src.features.h3 import compute_h3_sigma_grid
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    values, models = sf.load(run)
    values = values[values.model.eq(MODEL)]
    panel = pd.read_parquet(ROOT / config["PATHS"]["panel"], columns=["stock_id", "month", "return", "eligible"])
    elig = pd.read_parquet(ROOT / config["PATHS"]["eligibility"])
    grid = compute_h3_sigma_grid(panel, elig)
    del panel, elig
    prep = bmr.prepare(ROOT, config, "boosting", input_transform="rank", h3_grid=grid)
    shap, x = sf.inputs_for(prep, config, values, [m for m in models if m["model"] == MODEL], FINAL)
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
    print(f"SHAP 그림 {len(paths)}장")


def fmt(x, n=4):
    return '' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.{n}f}'


def report(res: dict) -> str:
    L = ['# 최종 모델 결과 — 검증 기간과 테스트 기간', '',
         'XGB pairwise, 기본+H1+H3+H4. 검증 = 2006~2021 16 Fold(Fold마다 재학습), 테스트 = 2001~2020 학습·2021 내부 검증으로 '
         '고정한 모델의 예측(학습·조정 없음).', '']
    for name, title in (('validation', '검증 기간'), ('test', '테스트 기간')):
        r = res[name]
        L += [f'## {title} (목표월 {r["months"][0]}~{r["months"][1]}, {r["months"][2]}개월)', '',
              '### 평균 월별 IC', '', '| 세트 | 평균 IC | 중앙값 | ICIR | IC 양수 달 | NW t | p |', '|---|---|---|---|---|---|---|']
        for s, x in r['ic']['sets'].items():
            L.append(f"| {s} | {fmt(x['mean'])} | {fmt(x['median'])} | {fmt(x['icir'], 2)} | {x['pos_share']:.0%} | "
                     f"{fmt(x['t'], 2)} | {x['p']:.1e} |")
        L += ['', f"### 가설 기여 (세트 차이 월별 IC, NW t, Holm {len(r['ic']['holm_tests'])}개: {'·'.join(r['ic']['holm_tests'])})", '', '| 가설 | 비교 | 평균 차이 | NW t | p | Holm p | t > 3 |',
              '|---|---|---|---|---|---|---|']
        for h, x in r['ic']['contrib'].items():
            a, b = STEPS[h]
            L.append(f"| {h} | {a} → {b} | {fmt(x['mean'])} | {fmt(x['t'], 2)} | {fmt(x['p'], 3)} | {fmt(x['p_holm'], 3)} | "
                     f"{'예' if x['hlz_t_gt_3'] else '아니오'} |")
        L += ['', '### 연도별 평균 IC (최종 세트)', '', '| ' + ' | '.join(r['yearly_final']) + ' |',
              '|' + '---|' * len(r['yearly_final']), '| ' + ' | '.join(fmt(v, 3) for v in r['yearly_final'].values()) + ' |',
              '', '가장 낮은 달: ' + ', '.join(f'{k} {v:.3f}' for k, v in r['worst_months'].items()), '',
              '### 금리 국면별 평균 IC (최종 세트, 목표월, 사후 구분)', '', '| 국면 | 개월 | 평균 IC |', '|---|---|---|']
        for k, x in r['rate_regimes'].items():
            L.append(f"| {k} | {x['months']} | {fmt(x['mean_ic'])} |")
        pf = r['portfolios']
        L += ['', f"### 10분위 포트폴리오 (월 %, 상위 10분위 월 교체율 {pf['turnover_top_decile']:.1%})", '',
              '| 가중 | D1 | D10 | 상위−하위 | NW t | 연 샤프 | 상위−시장 | NW t | 공매도 금지 구간 상위−하위(개월, t) |',
              '|---|---|---|---|---|---|---|---|---|']
        for w in ('EW', 'VW'):
            x = pf[w]
            sb = x['short_ban']['long_short']
            L.append(f"| {w} | {x['decile_mean'][0]*100:.2f} | {x['decile_mean'][9]*100:.2f} | {x['long_short']['mean']*100:.2f} | "
                     f"{x['long_short']['t']:.2f} | {x['long_short']['sharpe_ann']:.2f} | {x['top_minus_market']['mean']*100:.2f} | "
                     f"{x['top_minus_market']['t']:.2f} | {sb['mean']*100:.2f} ({sb['T']}, {sb['t']:.2f}) |")
        mi = pf['missing']
        z = ', '.join(f"{w} {pf[w]['missing_as_zero']['long_short']['mean']*100:.2f}% (t {pf[w]['missing_as_zero']['long_short']['t']:.2f})"
                      for w in ('EW', 'VW'))
        L += ['', f"구성 {mi['formed_rows']:,}행(기준월 말 시가총액 있는 적격 종목, 다음 달 수익률을 보지 않고 확정) 중 다음 달 수익률 없음 "
              f"{mi['missing_rows']}행·{mi['missing_months']}개월(상위 {mi['top_decile_missing']}, 하위 {mi['bottom_decile_missing']}, 한 분위의 최대 "
              f"비중 동일 {mi['max_weight_ew']:.1%}·시총 {mi['max_weight_vw']:.1%}, 월·분위별은 run.json). 위 표는 관측된 수익률만의 조건부 성과. "
              f"빈 수익률을 0으로 두면(민감도, 상장폐지 손실 처리 아님) 상위−하위 {z}."]
        fa = r['factor_alpha']
        L += ['', f"### 요인 알파 ({fa['months']}개월, 우리 자료로 만든 MKT·SMB·HML·UMD)", '',
              '| 포트폴리오 | 원 평균 % | 알파 % | 알파 t | R² |', '|---|---|---|---|---|']
        for k, nm in (('LS_EW', '상위−하위 동일'), ('LS_VW', '상위−하위 시총'), ('TOP_EW', '상위−시장 동일'), ('TOP_VW', '상위−시장 시총')):
            x = fa[k]
            L.append(f"| {nm} | {x['raw_mean']*100:.2f} | {x['alpha']*100:.2f} | {x['alpha_t']:.2f} | {x['r2']:.2f} |")
        za = r['factor_alpha_missing_as_zero']
        L += ['', '시장 요인은 무위험 수익률을 빼지 않은 코스피 수익률. 빈 수익률을 0으로 두면(포트폴리오·요인 모두) 알파: '
              + ', '.join(f"{nm} {za[k]['alpha']*100:.2f}% (t {za[k]['alpha_t']:.2f})"
                          for k, nm in (('LS_EW', '상위−하위 동일'), ('LS_VW', '상위−하위 시총')))]
        h = r['h4']
        L += ['', f"### H4 시계열 연관: 월별 모멘텀 IC와 EPU (Fama–MacBeth 아님, 기준월 {h['range'][0]}~{h['range'][1]}, {h['months']}개월)", '',
              f"- 모멘텀 월별 IC 평균 {fmt(h['mom_ic']['mean'])} (NW t {h['mom_ic']['t']:.2f})",
              f"- 모멘텀 IC를 EPU(표준화)에 회귀: 계수 {fmt(h['ic_on_epu']['coef_per_1sd_epu'])} (NW t {h['ic_on_epu']['t']:.2f}, "
              f"p {h['ic_on_epu']['p']:.3f})",
              f"- EPU 상위 절반 달 모멘텀 IC {fmt(h['high_vs_low_epu']['high_ic'])} vs 하위 {fmt(h['high_vs_low_epu']['low_ic'])} "
              f"(Welch t {h['high_vs_low_epu']['welch_t']:.2f}, p {h['high_vs_low_epu']['welch_p']:.3f})", '']
    L += ['## 학습 없는 점수와 피처별 IC', '', '| 점수 | 검증 IC | 검증 ICIR | 테스트 IC | 테스트 ICIR |', '|---|---|---|---|---|']
    L += [f"| {k} | {v['검증 IC']:.3f} | {v['검증 ICIR']:.2f} | {v['테스트 IC']:.3f} | {v['테스트 ICIR']:.2f} |" for k, v in res['simple_scores'].items()]
    return '\n'.join(L) + '\n'


def main() -> int:
    config = yaml.safe_load((ROOT / 'config/experiment.yaml').read_text(encoding='utf-8'))
    vfolder, tfolder = Path(sys.argv[1]), Path(sys.argv[2])
    out = Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    table = simple_scores(ROOT, config)
    table.to_csv(out / 'simple_scores.csv', encoding='utf-8-sig')
    res = {'started': datetime.now().isoformat(timespec='seconds'), **analyse(ROOT, config, vfolder, tfolder),
           'simple_scores': table.round(4).to_dict(orient='index')}
    (out / 'report.md').write_text(report(res), encoding='utf-8')
    (out / 'run.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    shap_figures(config, vfolder, out)
    print(out.as_posix())
    return 0


if __name__ == '__main__':
    sys.exit(main())
