"""보고서 그림 9개를 저장된 결과에서 다시 그린다(읽기만, 학습 없음). 파이프라인 13단계(analysis)의 마지막 명령.

그림 → <분석 폴더>/report_figures/의 파일
  그림 1  학습·검증·테스트 기간           design.png
  그림 2  변수별 기여(SHAP, 상위 12개)    shap_beeswarm_final.png
  그림 3  Size 10분위                     size_shape.png
  그림 4  월별 IC와 직전 12개월 평균      monthly_ic.png
  그림 5  최종 모형과 학습 없는 점수      why_high.png
  그림 B1 H1·H3의 연평균 IC               h1_h3_yearly.png
  그림 B2 EPU와 그 달 Mom의 IC            h4_epu.png
  그림 B3 EPU×Mom의 값과 SHAP 기여        shap_dependence_final_h4_interaction.png
  그림 B4 예측 점수 10분위의 월평균 수익률 decile_returns.png

입력: 검증 결과 폴더(16개 검증 모형의 월별 IC·SHAP), 예측 폴더(테스트 월별 IC), 분석 폴더(같은 단계의 첫 명령이 만든 simple_scores.csv),
      학습용 표(config PATHS의 panel·h1·h3·h1_components·eligibility)와 EPU. 기간은 config의 FOLDS·PERIODS에서 읽는다.
그림 2~5·B3·B4는 2026-12-02 보고서 그림을 그린 코드를 그대로 옮긴 것이다(그리는 순서도 같게 두어 글꼴 설정이 같다).
그림 1·B1·B2는 2026-11-30 보고서 그림 코드를 옮기면서 연도를 config에서 읽게 했고, B1·B2의 월별 IC는 가설 검정(hypothesis_tests)과
같은 함수로 계산한다(값은 그때와 같다).

실행: python -m src.evaluation.report_figures <검증 결과 폴더> <예측 폴더> <분석 폴더>
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.patches import Patch

from src import final_predict as fp
from src.evaluation import base_model_runs as bmr, final_analysis as fa, final_robustness as fr, shap_figures as sf
from src.evaluation import hypothesis_tests as ht
from src.evaluation import validation_analysis as va
from src.evaluation.model_figures import _korean_font
from src.features.h3 import compute_h3_sigma_grid

R = Path(__file__).resolve().parents[2]
BLUE, ORANGE, GRAY, INK = '#2a78d6', '#eb6834', '#b9b8b3', '#222222'
LIGHT = '#8fb8ea'
NAME = {'ivol': '고유 변동성 (ivol)', 'bm': 'B/M (H1)', 'turnover': '회전율 (turnover)', 'h4_interaction': 'EPU×Mom (H4)', 'size': 'Size (H1)',
        'str': '단기 반전 (str)', 'sigma': 'σ (H3)', 'mom': 'Mom (H1)', 'cfp': 'CF/P (cfp)', 'dy': '추정 배당 (dy)', 'ep': 'E/P (ep)',
        'gpa': '매출총이익/자산 (gpa)', 'max_ret': '최대 일수익률 (max_ret)', 'sp': 'S/P (sp)', 'high52': '52주 최고가 비율 (high52)',
        'beta': '베타 (beta)', 'illiq': '비유동성 (illiq)', 'epu_raw': 'EPU (H4)'}


def style() -> dict:
    return {'font.family': _korean_font(), 'axes.unicode_minus': False, 'font.size': 10, 'axes.edgecolor': '#bbbbbb',
            'axes.labelcolor': '#444444', 'xtick.color': '#555555', 'ytick.color': '#555555'}


def clean(ax, grid='y'):
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color='#e6e6e2', lw=.8)


def save(fig, path: Path, dpi=170):
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    print('저장', path.name)


def monthly_ic_figure(vic: pd.Series, tic: pd.Series, path: Path):
    """그림 4: 검증·테스트 월별 IC 막대와 직전 12개월 평균."""
    ic = pd.concat([vic, tic])
    x = pd.PeriodIndex(ic.index, freq='M').to_timestamp()
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.bar(x, ic.values, width=24, color=[BLUE if t < '2022' else ORANGE for t in ic.index], alpha=.45, lw=0)
    ax.plot(x, ic.rolling(12).mean().values, color=INK, lw=1.8)
    ax.axhline(0, color='#777777', lw=.8)
    ax.axvline(pd.Timestamp('2021-12-16'), color='#999999', lw=1, ls=':')
    ax.text(pd.Timestamp('2006-01-01'), .475, f'검증 2006–2021 (평균 {vic.mean():.3f})', color=INK)
    ax.text(pd.Timestamp('2022-02-01'), .475, f'테스트 2022–2025 (평균 {tic.mean():.3f})', color=INK)
    ax.plot([], [], color=INK, lw=1.8, label='직전 12개월 평균')
    ax.legend(frameon=False, fontsize=9, loc='lower left')
    ax.set_ylim(-.25, .53)
    ax.set_xlim(pd.Timestamp('2005-10-01'), pd.Timestamp('2027-02-01'))
    ax.set_ylabel('월별 IC')
    clean(ax)
    save(fig, path)


def simple_score_figure(vic: pd.Series, tic: pd.Series, scores: pd.DataFrame, path: Path):
    """그림 5: 최종 모형과 학습 없는 점수의 검증·테스트 IC."""
    items = [('최종 모형', vic.mean(), tic.mean())] + [(n, scores.loc[k, '검증 IC'], scores.loc[k, '테스트 IC']) for n, k in (
        ('7개 순위 평균(학습 없음)', '저위험+가치+배당 7개'), ('고유 변동성(ivol)만', '단독 ivol'), ('σ(H3)만', '단독 sigma'),
        ('회전율(turnover)만', '단독 turnover'), ('B/M만', '단독 bm'))]
    fig, ax = plt.subplots(figsize=(8, 3))
    for i, (n, a, b) in enumerate(items[::-1]):
        ax.plot([a, b], [i, i], color=GRAY, lw=2, zorder=1)
        ax.scatter([a], [i], s=70, color=BLUE, zorder=2)
        ax.scatter([b], [i], s=70, color=ORANGE, zorder=2)
        ax.text(a - .003, i, f'{a:.3f}', ha='right', va='center', fontsize=9, color=INK)
        ax.text(b + .003, i, f'{b:.3f}', ha='left', va='center', fontsize=9, color=INK)
    ax.set_yticks(range(len(items)), [n for n, _, _ in items[::-1]])
    ax.scatter([], [], color=BLUE, label='검증 2006–2021')
    ax.scatter([], [], color=ORANGE, label='테스트 2022–2025')
    ax.legend(frameon=False, loc='lower right', fontsize=9)
    ax.set_xlim(.045, .2)
    ax.set_xlabel('평균 월별 IC')
    clean(ax, 'x')
    save(fig, path)
    print('그림 5 값', [(n, round(a, 3), round(b, 3)) for n, a, b in items])


def size_figure(V: Path, Q: dict, path: Path):
    """그림 3: Size 10분위별 실제 다음 달 순위(중앙과의 차이)와 모형의 Size SHAP 평균(검증기간)."""
    sh = pd.read_parquet(V / 'shap_values.parquet', columns=['input_set', 'stock_id', 'target_month', 'size'],
                         filters=[('input_set', '==', 'base+h1+h3+h4')])
    sh['base_month'] = (pd.PeriodIndex(sh.target_month, freq='M') - 1).astype(str)
    sh = sh.rename(columns={'size': 'shap'})
    h = pd.read_parquet(R / Q['h1_components'], columns=['stock_id', 'base_month', 'size', 'eligible', 'size_available'])
    h = h[h.eligible & h.size_available]
    h['dec'] = h.groupby('base_month')['size'].transform(lambda s: pd.qcut(s, 10, labels=False))
    p = pd.read_parquet(R / Q['panel'], columns=['stock_id', 'month', 'return'])
    p['base_month'] = (pd.PeriodIndex(p.month, freq='M') - 1).astype(str)
    z = h.merge(p[['stock_id', 'base_month', 'return']], on=['stock_id', 'base_month']).dropna()
    z = z[z.base_month.between('2005-12', '2021-11')]
    z['rr'] = (z.groupby('base_month')['return'].rank(pct=True) - .5) * 100
    a = z.groupby(['base_month', 'dec']).rr.mean().groupby('dec').mean()
    b = sh.merge(h, on=['stock_id', 'base_month']).groupby('dec').shap.mean()
    print(pd.DataFrame({'actual': a, 'shap': b}).round(4).to_string())
    fig, axs = plt.subplots(1, 2, figsize=(9, 2.8))
    for ax, v, t in zip(axs, (a, b), ('실제 다음 달 수익률 순위(중앙과의 차이, 백분위 %p)', '모형에서 Size의 기여(SHAP 평균)')):
        ax.bar(range(1, 11), v.values, color=BLUE, width=.72)
        ax.axhline(0, color='#777777', lw=.8)
        ax.set_title(t, fontsize=10, loc='left')
        ax.set_xticks(range(1, 11), ['1\n(가장 작음)'] + [str(i) for i in range(2, 10)] + ['10\n(가장 큼)'])
        clean(ax)
    save(fig, path)


def decile_figure(V: Path, P: Path, c: dict, path: Path):
    """그림 B4: 예측 점수 10분위의 월평균 수익률(검증·테스트, 동일·시가총액 가중)."""
    fcfg = fp.final_config(c)
    _, vpred, _ = fa.validation_inputs(V, R, c)
    _, tpred = fa.test_inputs(P)
    figs = {}
    for name, pred, cfg in (('검증 2006–2021', vpred[vpred.eligible.eq(True)].drop(columns='eligible'), c), ('테스트 2022–2025', tpred, fcfg)):
        panel = pd.read_parquet(R / cfg['PATHS']['panel'], columns=['stock_id', 'month', 'market_cap'])
        formed = va.form_portfolios(pred, panel)
        figs[name] = {k: va.decile_returns(formed, k)[0] for k in ('EW', 'VW')}
        print(name, {k: [round(100 * figs[name][k].mean()[i], 2) for i in (0, 9)] for k in ('EW', 'VW')})
    fr.decile_figure(figs, path)
    print('저장', path.name)


def shap_figures(V: Path, c: dict, out: Path):
    """그림 2(SHAP 상위 12개)와 B3(EPU×Mom의 SHAP 기여). 16개 검증 모형의 저장된 SHAP 값을 쓴다."""
    Q = c['PATHS']
    values, models = sf.load(V)
    values = values[values.model.eq(fa.MODEL)]
    panel = pd.read_parquet(R / Q['panel'], columns=['stock_id', 'month', 'return', 'eligible'])
    grid = compute_h3_sigma_grid(panel, pd.read_parquet(R / Q['eligibility']))
    del panel
    prep = bmr.prepare(R, c, 'boosting', input_transform='rank', h3_grid=grid)
    shap, x = sf.inputs_for(prep, c, values, [m for m in models if m['model'] == fa.MODEL], fa.FINAL)
    plt.rcParams.update({'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white', 'font.size': 11})
    mean_abs = shap.abs().mean()
    groups = {'H1': ['size', 'bm', 'mom'], 'H3': ['sigma'], 'H4': ['epu_raw', 'h4_interaction']}
    share = {k: 100 * mean_abs[v].sum() / mean_abs.sum() for k, v in groups.items()}
    print('평균 절대 SHAP 비중(%)', {'baseline': round(100 - sum(share.values()), 1), **{k: round(v, 1) for k, v in share.items()}})
    TOP, rng = 12, np.random.default_rng(0)
    feats = mean_abs.sort_values(ascending=False).index[:TOP][::-1]
    print('상위 12개', list(feats[::-1]))
    idx = rng.choice(len(shap), size=4000, replace=False)
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    for j, f in enumerate(feats):
        s = shap[f].to_numpy()[idx]
        col = pd.Series(x[f].to_numpy()[idx]).rank(pct=True).to_numpy()
        ax.scatter(s, j + sf._swarm_offsets(s, rng=rng), c=col, cmap=sf.DIVERGING, vmin=0, vmax=1, s=5, linewidths=0, alpha=.8, rasterized=True)
    ax.axvline(0, color='#888888', lw=1)
    ax.set_yticks(np.arange(len(feats)), [NAME.get(f, f) for f in feats])
    ax.grid(axis='y', visible=False)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('SHAP 기여 (오른쪽 = 다음 달 순위를 높게 예측)')
    sm = plt.cm.ScalarMappable(cmap=sf.DIVERGING, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=ax, fraction=.03, pad=.02, ticks=[0, 1])
    cb.ax.set_yticklabels(['낮음', '높음'])
    cb.set_label('변수 값')
    cb.outline.set_visible(False)
    save(fig, out / 'shap_beeswarm_final.png', dpi=200)
    f = 'h4_interaction'
    lo, hi = np.nanpercentile(x[f], [1, 99])
    k = ((x[f] >= lo) & (x[f] <= hi)).to_numpy()
    xs, ss = x[f].to_numpy()[k], shap[f].to_numpy()[k]
    rng = np.random.default_rng(0)
    i = rng.choice(len(xs), size=15000, replace=False)
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.scatter(xs[i], ss[i], s=4, color=BLUE, alpha=.25, linewidths=0, rasterized=True, label='종목·월')
    q = pd.qcut(pd.Series(xs).rank(method='first'), 40, labels=False)
    line = pd.DataFrame({'x': xs, 's': ss, 'q': q}).groupby('q').mean()
    ax.plot(line.x, line.s, color=ORANGE, lw=2, label='구간 평균')
    ax.axhline(0, color='#888888', lw=1)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlabel('EPU×Mom (1–99% 범위)')
    ax.set_ylabel('SHAP 기여')
    leg = ax.legend(loc='upper left', frameon=False, fontsize=10, markerscale=3)
    for hd in leg.legend_handles:
        hd.set_alpha(1)
    save(fig, out / 'shap_dependence_final_h4_interaction.png', dpi=200)


def design_figure(c: dict, path: Path):
    """그림 1: 검증 연도마다 학습(시작 연도~v−2)·내부 검증(v−1)·검증(v), 최종 모형의 학습·내부 검증·테스트(config FOLDS·PERIODS)."""
    fo, pe = c['FOLDS'], c['PERIODS']
    start, first, last = fo['train_start_year'], fo['first_validation_year'], fo['last_validation_year']
    test_first, test_last = pe['test']
    rows = [first, first + 1, None, last, 'final']
    fig, ax = plt.subplots(figsize=(9, 3.3))
    for i, y in enumerate(rows):
        yy = len(rows) - 1 - i
        if y is None:
            ax.text((start + test_last + 1) / 2 - 1.5, yy, f'(학습 기간을 해마다 한 해씩 늘림, 모두 {last - first + 1}개)', va='center',
                    color='#666666')
            continue
        segs = ([(start, test_first - 1, GRAY), (test_first - 1, test_first, LIGHT), (test_first, test_last + 1, ORANGE)] if y == 'final'
                else [(start, y - 1, GRAY), (y - 1, y, LIGHT), (y, y + 1, BLUE)])
        for a, b, col in segs:
            ax.barh(yy, b - a - .08, left=a, color=col, height=.6)
        ax.text(start - .3, yy, '최종 모형' if y == 'final' else f'{y}년 검증', ha='right', va='center', color=INK)
    ax.legend(handles=[Patch(color=GRAY, label='학습'), Patch(color=LIGHT, label='내부 검증(H3 감쇠계수)'),
                       Patch(color=BLUE, label='검증'), Patch(color=ORANGE, label='테스트(예측만)')],
              ncol=4, loc='upper center', bbox_to_anchor=(.5, -.12), frameon=False, fontsize=9)
    ax.set_xlim(start - 3.6, test_last + 1.3)
    ax.set_yticks([])
    ax.set_xticks(list(range(start, test_last + 2, 5)))
    ax.spines[['top', 'right', 'left']].set_visible(False)
    save(fig, path)


def hypothesis_series(c: dict) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """가설 검정(hypothesis_tests.run)과 같은 표·같은 함수로 H1·H3 월별 IC, Mom 월별 IC, EPU(기준월)를 만든다."""
    from src.features.h4 import load_epu
    Q = c['PATHS']
    returns = pd.read_parquet(R / Q['panel'], columns=['stock_id', 'month', 'return'])
    returns['base_month'] = (pd.PeriodIndex(returns.month, freq='M') - 1).astype(str)
    returns = returns[ht.KEY + ['return']].dropna()
    h1 = pd.read_parquet(R / Q['h1'])
    if 'h1_available' in h1:
        h1 = h1[h1.eligible.eq(True) & h1.h1_available.eq(True)]
    h3 = pd.read_parquet(R / Q['h3'])
    h3 = h3[h3.h3_available.eq(True)]
    comp = pd.read_parquet(R / Q['h1_components'])
    comp = comp[comp.eligible.eq(True)]
    h1_ic = ht.monthly_ic(h1, 'h1', returns)
    h3_ic = ht.monthly_ic(h3, 'h3', returns)
    mom_ic = ht.monthly_ic(comp[comp['mom_available'].eq(True)], 'mom', returns)
    epu = load_epu(R, c['H4']).set_index('base_month').epu_raw
    return h1_ic, h3_ic, mom_ic, epu


def yearly_figure(h1_ic: pd.Series, h3_ic: pd.Series, path: Path):
    """그림 B1: H1·H3 월별 IC의 목표월 연도별 평균. 예상 방향과 반대인 해는 회색, 점선은 월별 IC 전체 평균."""
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 2.9), sharey=True)
    for ax, s, sign, title in ((axs[0], h1_ic, 1, 'H1 복합점수 (예상 양)'), (axs[1], h3_ic, -1, 'H3 σ (예상 음)')):
        year = (pd.PeriodIndex(s.index, freq='M') + 1).year
        y = s.groupby(year).mean()
        ok = int((np.sign(y) == sign).sum())
        ax.bar(y.index, y.values, color=[BLUE if v * sign > 0 else GRAY for v in y.values], width=.7)
        ax.axhline(0, color='#777777', lw=.8)
        ax.axhline(s.mean(), color=INK, lw=1, ls='--')
        ax.set_title(f'{title}: 평균 {s.mean():+.3f}, {len(y)}년 중 {ok}년 예상 방향', fontsize=10, loc='left')
        ticks = list(range(int(y.index.min()), int(y.index.max()) + 1, 5))
        ax.set_xticks(ticks, [str(t) for t in ticks])
        clean(ax)
        print(title, f'평균 {s.mean():+.4f}', f'{len(y)}년 중 {ok}년')
    axs[0].set_ylabel('연평균 IC')
    save(fig, path)


def epu_figure(mom_ic: pd.Series, epu: pd.Series, path: Path):
    """그림 B2: 그 달 EPU와 Mom의 월별 IC(점 하나 = 기준월 하나)와 OLS 직선."""
    e = epu.reindex(mom_ic.index)
    b1, b0 = np.polyfit(e, mom_ic, 1)
    xs = np.array([e.min(), e.max()])
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    ax.scatter(e, mom_ic, s=14, color=BLUE, alpha=.5, lw=0)
    ax.plot(xs, b1 * xs + b0, color=INK, lw=1.8)
    ax.axhline(0, color='#777777', lw=.8)
    ax.set_xlabel('EPU 지수')
    ax.set_ylabel('그 달 Mom의 IC')
    clean(ax)
    save(fig, path)
    print('그림 B2', f'{len(mom_ic)}개월', f'기울기 {b1:+.5f}')


def main(argv=None) -> int:
    V, P, A = (Path(a).resolve() for a in (sys.argv[1:] if argv is None else argv))
    out = A / 'report_figures'
    out.mkdir(parents=True, exist_ok=True)
    c = yaml.safe_load((R / 'config/experiment.yaml').read_text(encoding='utf-8'))
    Q = c['PATHS']
    plt.rcParams.update(style())
    m = pd.read_csv(V / 'monthly_ic.csv')
    m = m[m.scope.eq('full')]
    vic = m[m.input_set.eq('base+h1+h3+h4')].set_index('target_month').ic
    tic = pd.read_csv(P / 'monthly_ic_base_h1_h3_h4.csv', index_col=0).ic
    print(f'검증 {vic.mean():.4f} ({len(vic)}개월), 테스트 {tic.mean():.4f} ({len(tic)}개월)')
    # 아래 여섯 개는 2026-12-02 보고서 그림과 같은 순서로 그린다(10분위 그림이 글꼴 설정을 바꾸므로 순서가 결과에 영향).
    monthly_ic_figure(vic, tic, out / 'monthly_ic.png')
    simple_score_figure(vic, tic, pd.read_csv(A / 'simple_scores.csv', index_col=0), out / 'why_high.png')
    size_figure(V, Q, out / 'size_shape.png')
    decile_figure(V, P, c, out / 'decile_returns.png')
    plt.rcParams.update(style())
    shap_figures(V, c, out)
    # 그림 1·B1·B2는 보고서 그림 때 새 프로세스에서 그렸다. SHAP 그림이 바꾼 설정(굵은 제목 등)을 처음 상태로 되돌린다.
    matplotlib.rc_file_defaults()
    plt.rcParams.update(style())
    design_figure(c, out / 'design.png')
    h1_ic, h3_ic, mom_ic, epu = hypothesis_series(c)
    yearly_figure(h1_ic, h3_ic, out / 'h1_h3_yearly.png')
    epu_figure(mom_ic, epu, out / 'h4_epu.png')
    print('끝', out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
