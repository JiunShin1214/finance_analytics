"""최종 결과 강건성 점검(2026-11-29 사용자 결정). 최종 모델·세트는 바꾸지 않고 보고만 한다(좋은 값을 고르지 않음).

drop  : 공개 시점이 확인되지 않은 입력을 뺀 최종 세트의 검증 IC(16 Fold 재학습) — 추정 배당 / 재무 9개 / EPU 2개 / 셋 모두.
        빼도 남는 예측력을 보는 것이지 누수가 없다는 증명이 아니다(시가총액·B/M 등은 그대로).
seeds : pairwise 짝 추출 시드 1~4(시드 0 = 본 실행)로 최종 세트 검증 IC의 흔들림.
light : 저장된 예측만 사용 — 블록 부트스트랩 구간, 거래비용, 크기별 IC, 빈 수익률 민감도, 약한 달의 피처 단독 IC, 10분위 그림.

실행: python -m src.evaluation.final_robustness light <검증 결과 폴더> <테스트 예측 폴더> <출력 폴더>
      python -m src.evaluation.final_robustness <drop|seeds> <검증 결과 폴더> <출력 폴더>   (다시 학습은 검증 기간만 써서 테스트 예측 폴더가 필요 없다.
      예전처럼 테스트 예측 폴더를 넣어도 읽지 않고 넘어간다)
출력: <출력 폴더>/robustness_<단계>.json (light는 figures/decile_returns.png도). drop·seeds는 변형 하나가 끝날 때마다 저장하고 이어서 돈다.
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.evaluation import base_model_runs as bmr
from src.evaluation import final_analysis as fa
from src.evaluation import final_validation as fv
from src.evaluation import model_test as mt
from src.evaluation import validation_analysis as va
from src.features.base import ACCOUNTING_FEATURES

ROOT = Path(__file__).resolve().parents[2]
FINAL, KIND = fa.FINAL, 'xgb_pairwise'
EPU = ('h4_interaction', 'epu_raw')
DROPS = {'no_dividend': ('dy',), 'no_accounting': ACCOUNTING_FEATURES, 'no_epu': EPU,
         'no_dividend_accounting_epu': ('dy', *ACCOUNTING_FEATURES, *EPU)}
SEEDS = (1, 2, 3, 4)
BLOCKS, REPS = (6, 12), 10000            # 부트스트랩 블록 길이(월)·반복 — 관례값
COSTS = (0.001, 0.003, 0.005)            # 편도 거래비용 — 예시(관례값)
FILLS = (0.0, -0.3, -1.0)                # 빈 다음 달 수익률 대체 — 민감도 범위
FEATURES_SHOWN = ('ivol', 'turnover', 'bm', 'size', 'str', 'sigma', 'mom', 'cfp', 'dy', 'beta', 'max_ret')


# ---------------------------------------------------------------- 재학습(drop·seeds)

def prepare(root: Path, config: dict) -> dict:
    from src.features.h3 import compute_h3_sigma_grid
    mt.check_no_test(config)
    panel = pd.read_parquet(root / config['PATHS']['panel'], columns=['stock_id', 'month', 'return', 'eligible'])
    elig = pd.read_parquet(root / config['PATHS']['eligibility'])
    return bmr.prepare(root, config, 'boosting', input_transform='rank', h3_grid=compute_h3_sigma_grid(panel, elig))


def fit(prep: dict, config: dict, name: str, cols: list[str], seed: int) -> pd.Series:
    run = bmr.main_run_spec(fv.final_config(config))
    n = int(run['trees'])
    mt.boosting.MAX_TREES = n
    target, loss = run['kinds'][KIND]
    ov = {**fv.overrides(config), 'seed': seed}
    setting = [(KIND, target, loss, int(run['depth']), float(run['learning_rate']))]
    res = bmr.only_fixed(mt.run_boosting(prep, config, KIND, phase='basefeat', settings=setting, sets={name: cols}, overrides=ov,
                                         fixed_trees=[n], keep_models=False, log=lambda m: None), n)
    (_, pred), = res['predictions'].items()
    k = res['val_keys']
    return mt.monthly_ic(k.target_month.to_numpy(), pred, k.y.to_numpy()).ic


def summary(ic: pd.Series, ref: pd.Series) -> dict:
    d = va.nw(ic - ref)
    y = ic.index.str[:4].astype(int)
    return {'mean_ic': float(ic.mean()), 'icir': float(ic.mean() / ic.std(ddof=1)), 'positive_share': float((ic > 0).mean()),
            'ic_2006_2010': float(ic[y <= 2010].mean()), 'ic_2011_2021': float(ic[y >= 2011].mean()), 'years_le_0': int((ic.groupby(y).mean() <= 0).sum()),
            'diff_vs_final': d['mean'], 'diff_t': d['t'], 'diff_p': d['p']}


def retrain(kind: str, vfolder: Path, out: Path) -> None:
    config = fv.load_config()
    m = pd.read_csv(vfolder / 'monthly_ic.csv')
    ref = m[m.scope.eq('full') & m.input_set.eq(FINAL)].set_index('target_month').ic
    final_cols = bmr.input_sets('boosting')[FINAL]
    jobs = ({k: ([c for c in final_cols if c not in v], 0) for k, v in DROPS.items()} if kind == 'drop'
            else {f'seed{s}': (list(final_cols), s) for s in SEEDS})
    path = out / f'robustness_{kind}.json'
    res = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'final': summary(ref, ref)}
    prep = None
    for name, (cols, seed) in jobs.items():
        if name in res:
            continue
        prep = prep or prepare(ROOT, config)
        t0 = time.perf_counter()
        ic = fit(prep, config, name, cols, seed)
        assert list(ic.index) == list(ref.index)
        res[name] = {'columns': len(cols), 'seed': seed, **summary(ic, ref), 'seconds': round(time.perf_counter() - t0),
                     'monthly_ic': {k: float(v) for k, v in ic.items()}}
        path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
        print('DONE', name, {k: round(v, 4) for k, v in res[name].items() if isinstance(v, float)}, flush=True)


# ---------------------------------------------------------------- 저장된 예측(light)

def block_bootstrap(x: pd.Series, block: int, reps: int = REPS, seed: int = 0) -> dict:
    """원형 블록 부트스트랩 평균의 95% 구간(백분위)."""
    v = x.dropna().to_numpy()
    T = len(v)
    k = int(np.ceil(T / block))
    starts = np.random.default_rng(seed).integers(0, T, (reps, k))
    idx = ((starts[:, :, None] + np.arange(block)) % T).reshape(reps, -1)[:, :T]
    m = v[idx].mean(axis=1)
    return {'mean': float(v.mean()), 'lo': float(np.quantile(m, .025)), 'hi': float(np.quantile(m, .975)), 'months': T}


def traded_weights(formed: pd.DataFrame, decile: int, weight: str) -> pd.Series:
    """목표월마다 사고판 비중 합(매수 + 매도). 전월 구성은 그달 수익률만큼 비중이 변한 뒤 새 구성으로 맞춘다. 수익률이 빈 종목은
    성과 계산(decile_returns exclude)과 같이 들고 있지 않은 것으로 본다(남은 종목의 비중을 1로). 첫 달은 처음 사는 비중 1."""
    d = formed[formed.decile.eq(decile)]
    w = d.assign(w=d.w_vw if weight == 'VW' else d.w_ew)
    out, prev = {}, None
    for t, g in w.groupby('target_month'):
        now = g.set_index('stock_id').w
        out[t] = float(now.abs().sum()) if prev is None else float(now.sub(prev, fill_value=0).abs().sum())
        y = g.set_index('stock_id').y
        grown = (now * (1 + y))[y.notna()]
        prev = grown / grown.sum()
    return pd.Series(out)


def costs(formed: pd.DataFrame) -> dict:
    out = {}
    for w in ('EW', 'VW'):
        tab, mkt = va.decile_returns(formed, w)
        top, bottom = traded_weights(formed, 9, w), traded_weights(formed, 0, w)
        long_only, ls = tab[9] - mkt.reindex(tab.index), tab[9] - tab[0]
        res = {'traded_top_per_month': float(top.iloc[1:].mean()), 'traded_bottom_per_month': float(bottom.iloc[1:].mean()),
               'breakeven_one_way_top_minus_market': float(long_only.mean() / top.mean()),
               'breakeven_one_way_long_short': float(ls.mean() / (top + bottom).mean())}
        for c in (0.0, *COSTS):
            res[f'cost_{c:.3f}'] = {'top_minus_market': va.nw(long_only - c * top), 'long_short': va.nw(ls - c * (top + bottom))}
        out[w] = res
    return out


def by_size(formed: pd.DataFrame) -> dict:
    """기준월 말 시가총액 3등분(구성 때, 다음 달 수익률을 보지 않음) 안의 IC와 5분위 상위−하위(동일 가중)."""
    d = formed.copy()
    pct = d.groupby('target_month').market_cap.rank(pct=True, method='first')
    d['size_group'] = np.where(pct <= 1 / 3, 'small', np.where(pct <= 2 / 3, 'mid', 'large'))
    d['big200'] = d.groupby('target_month').market_cap.rank(ascending=False, method='first').le(200)
    out = {}
    for name, g in [*((k, d[d.size_group.eq(k)]) for k in ('small', 'mid', 'large')), ('top200', d[d.big200])]:
        g = g.copy()
        g['q'] = g.groupby('target_month').score.transform(lambda s: np.floor(5 * (s.rank(method='first') - 1) / len(s))).astype(int)
        o = g[g.y.notna()]
        ic = o.groupby('target_month').apply(lambda x: x.score.corr(x.y, method='spearman'), include_groups=False)
        q = o.groupby(['target_month', 'q']).y.mean().unstack()
        share = d[d.decile.eq(9)].assign(hit=lambda x: x.index.isin(g.index)).hit.mean()
        out[name] = {'ic': {**va.nw(ic), 'icir': float(ic.mean() / ic.std(ddof=1)), 'positive_share': float((ic > 0).mean())},
                     'quintile_long_short_ew': va.nw(q[4] - q[0]), 'share_of_top_decile_stocks': float(share),
                     'share_of_bottom_decile_stocks': float(d[d.decile.eq(0)].assign(hit=lambda x: x.index.isin(g.index)).hit.mean())}
    return out


def missing_fills(formed: pd.DataFrame) -> dict:
    out = {}
    for f in (None, *FILLS):
        x = formed if f is None else formed.assign(y=formed.y.fillna(f))
        row = {}
        for w in ('EW', 'VW'):
            tab, mkt = va.decile_returns(x, w)
            row[w] = {'top': float(tab[9].mean()), 'bottom': float(tab[0].mean()), 'long_short': va.nw(tab[9] - tab[0]),
                      'top_minus_market': va.nw(tab[9] - mkt.reindex(tab.index))}
        out['exclude' if f is None else str(f)] = row
    return out


def feature_ic(d: pd.DataFrame, months: pd.Series) -> dict:
    """months: 목표월 → 묶음 이름. 피처 단독 순위 IC 평균(적격·정답 있는 행, 빈 입력은 변환 뒤 0이라 그대로 둠)."""
    d = d[d.eligible.eq(True) & d.y.notna() & d.target_month.isin(months.index)]
    col = lambda c: 'x_sigma_span60' if c == 'sigma' else 'x_' + c
    rows = []
    for t, g in d.groupby('target_month'):
        rows.append({'target_month': t, **{c: g[col(c)].corr(g.y, method='spearman') for c in FEATURES_SHOWN}})
    r = pd.DataFrame(rows).set_index('target_month')
    return {str(k): {c: float(v) for c, v in x.mean().items()} | {'months': int(len(x))} for k, x in r.groupby(months.reindex(r.index))}


def decile_figure(tables: dict, path: Path) -> None:
    import matplotlib
    from src.evaluation.model_figures import _korean_font
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': _korean_font(), 'axes.unicode_minus': False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (title, tab) in zip(axes, tables.items()):
        x = np.arange(10)
        for i, (w, color) in enumerate((('EW', '#2a78d6'), ('VW', '#eb6834'))):
            ax.bar(x + (i - .5) * .38, 100 * tab[w].mean().to_numpy(), width=.36, color=color, label={'EW': '동일 가중', 'VW': '시총 가중'}[w])
        ax.axhline(0, color='#777', lw=.8)
        ax.set_xticks(x, [f'D{i + 1}' for i in x])
        ax.set_title(title, fontsize=11)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.25)
    axes[0].set_ylabel('다음 달 평균 수익률(월 %)')
    axes[0].legend(frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def light(vfolder: Path, tfolder: Path, out: Path) -> None:
    from src import final_predict as fp
    config = yaml.safe_load((ROOT / 'config/experiment.yaml').read_text(encoding='utf-8'))
    fcfg = fp.final_config(config)
    vics, vpred, _ = fa.validation_inputs(vfolder, ROOT, config)
    tics, tpred = fa.test_inputs(tfolder)
    res, figs = {}, {}
    for name, ics, pred, cfg in (('validation', vics, vpred[vpred.eligible.eq(True)].drop(columns='eligible'), config),
                                 ('test', tics, tpred, fcfg)):
        panel = pd.read_parquet(ROOT / cfg['PATHS']['panel'], columns=['stock_id', 'month', 'market_cap'])
        formed = va.form_portfolios(pred, panel)
        tabs = {w: va.decile_returns(formed, w)[0] for w in ('EW', 'VW')}
        figs['검증 2006~2021' if name == 'validation' else '테스트 2022~2025'] = tabs
        series = {**{'ic_' + s: ics[s] for s in fa.SETS}, **{h: ics[b] - ics[a] for h, (a, b) in fa.STEPS.items()},
                  'long_short_EW': tabs['EW'][9] - tabs['EW'][0], 'long_short_VW': tabs['VW'][9] - tabs['VW'][0]}
        res[name] = {'bootstrap': {k: {f'block{b}': block_bootstrap(x, b) for b in BLOCKS} for k, x in series.items()},
                     'costs': costs(formed), 'size': by_size(formed), 'missing_fills': missing_fills(formed)}
    decile_figure(figs, out / 'figures/decile_returns.png')
    dev = prepare(ROOT, config)['data']
    vm = pd.Series({t: t[:4] for t in vics.index})
    res['validation']['feature_ic_by_year'] = feature_ic(dev, vm)
    res['validation']['feature_ic_weak_months'] = feature_ic(dev, pd.Series({t: t for t in vics[FINAL].nsmallest(5).index}))
    fin = fp.prepare(ROOT, config, log=lambda m: None)[0]['data']
    res['test']['feature_ic_by_year'] = feature_ic(fin, pd.Series({t: t[:4] for t in tics.index}))
    res['test']['feature_ic_weak_months'] = feature_ic(fin, pd.Series({t: t for t in tics[FINAL].nsmallest(5).index}))
    res['validation']['weak_months'] = {k: float(v) for k, v in vics[FINAL].nsmallest(5).items()}
    res['test']['weak_months'] = {k: float(v) for k, v in tics[FINAL].nsmallest(5).items()}
    (out / 'robustness_light.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')


def main() -> int:
    step, *paths = sys.argv[1:]
    if step == 'light':
        v, t, out = map(Path, paths)
        out.mkdir(parents=True, exist_ok=True)
        light(v, t, out)
    else:      # drop·seeds: <검증 폴더> <출력 폴더>. 예전 4개 인자 형식(중간에 테스트 예측 폴더)도 받되 읽지 않는다
        v, out = Path(paths[0]), Path(paths[-1])
        out.mkdir(parents=True, exist_ok=True)
        retrain(step, v, out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
