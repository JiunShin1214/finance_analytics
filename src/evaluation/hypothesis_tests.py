"""가설 검정 4개(학습용 표, 기준월 2000-12~2021-11 = 목표월 2001~2021). 읽기만 하며 모형을 쓰지 않는다. 약 2분.

H1·H3: 월별 Spearman IC의 평균 = 0. H2·H4: 월별 순위 회귀 기울기 b_t(양쪽 순위를 표준화하면 Spearman 상관)를 P_t(정책)·N_t(EPU)에
회귀하고 γ = 0. Newey-West(Bartlett) L = floor(4(T/100)^(2/9)), 양측 t(T−k), 네 p값은 Holm으로 함께 보정.
예상 부호 H1·H2 +, H3·H4 −. H2는 중간보고서 정의(정책점수 × 규모): S = −Size, 정책점수는 h2 표의 policy(그 달 값).
H4의 N_t는 뉴스 비율 대신 EPU(t). H1의 구성요소(size·bm·mom)는 참고로 따로 본다.

실행: python -m src.evaluation.hypothesis_tests <결과 json>
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
KEY = ['stock_id', 'base_month']
BASE_MONTHS = ('2000-12', '2021-11')
EXPECTED_SIGN = {'H1': 1, 'H2': 1, 'H3': -1, 'H4': -1}


def monthly_ic(table: pd.DataFrame, col: str, returns: pd.DataFrame, sign: int = 1) -> pd.Series:
    """기준월별 sign × 값과 다음 달 수익률의 Spearman 상관(3종목 미만이거나 값이 하나뿐인 달은 뺀다)."""
    x = table.merge(returns, on=KEY).dropna(subset=[col, 'return'])
    x = x[x.base_month.between(*BASE_MONTHS)]
    return x.groupby('base_month').apply(
        lambda g: stats.spearmanr(sign * g[col], g['return'])[0] if len(g) >= 3 and g[col].nunique() > 1 else np.nan,
        include_groups=False).dropna()


def ols_nw(y: np.ndarray, X: np.ndarray):
    """OLS 계수, Newey-West 표준오차·t·p(양측, t 분포), 시차 L, 표본 수, 단순 t."""
    T = len(y)
    L = int(math.floor(4 * (T / 100) ** (2 / 9)))
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    Xe = X * e[:, None]
    S = Xe.T @ Xe / T
    for j in range(1, L + 1):
        G = Xe[j:].T @ Xe[:-j] / T
        S += (1 - j / (L + 1)) * (G + G.T)
    Q = np.linalg.inv(X.T @ X / T)
    se = np.sqrt(np.diag(Q @ S @ Q / T))
    t = b / se
    simple = b / np.sqrt(np.diag(e @ e / (T - X.shape[1]) * np.linalg.inv(X.T @ X)))
    return b, se, t, 2 * stats.t.sf(abs(t), T - X.shape[1]), L, T, simple


def run(root: Path, *, h2_path=None) -> dict:
    from src.features.h4 import load_epu
    config = yaml.safe_load((root / 'config/experiment.yaml').read_text(encoding='utf-8'))

    def read(name, **kw):
        path = h2_path if name == 'h2' and h2_path is not None else config['PATHS'][name]
        return pd.read_parquet(root / path, **kw)

    returns = read('panel', columns=['stock_id', 'month', 'return'])
    returns['base_month'] = (pd.PeriodIndex(returns.month, freq='M') - 1).astype(str)
    returns = returns[KEY + ['return']].dropna()
    h1 = read('h1')
    if 'h1_available' in h1:
        h1 = h1[h1.eligible.eq(True) & h1.h1_available.eq(True)]
    h3 = read('h3')
    h3 = h3[h3.h3_available.eq(True)]
    comp = read('h1_components')
    comp = comp[comp.eligible.eq(True)]
    policy = read('h2', columns=KEY + ['policy']).dropna()
    if policy.groupby('base_month').policy.nunique().max() != 1:
        raise ValueError('policy_must_be_one_value_per_month')
    policy = policy.groupby('base_month').policy.first()
    epu = load_epu(root, config['H4']).set_index('base_month').epu_raw

    def ic(table, col, sign=1):
        return monthly_ic(table, col, returns, sign)

    res = {}
    for name, s in (('H1', ic(h1, 'h1')), ('H3', ic(h3, 'h3'))):
        b, se, t, p, L, T, t0 = ols_nw(s.to_numpy(), np.ones((len(s), 1)))
        res[name] = dict(stat='평균 IC', est=b[0], se=se[0], t=t[0], p=p[0], L=L, T=T, t_simple=t0[0], sign=EXPECTED_SIGN[name],
                         positive_share=float((s > 0).mean()), months=[s.index.min(), s.index.max()])
    for name, s, z in (('H2', ic(comp[comp['size_available'].eq(True)], 'size', -1), policy),
                       ('H4', ic(comp[comp['mom_available'].eq(True)], 'mom'), epu)):
        j = pd.concat([s.rename('b'), z.rename('z')], axis=1).dropna()
        X = np.column_stack([np.ones(len(j)), (j.z - j.z.mean()) / j.z.std(ddof=1)])
        b, se, t, p, L, T, t0 = ols_nw(j.b.to_numpy(), X)
        res[name] = dict(stat='γ(1 표준편차당)', est=b[1], se=se[1], t=t[1], p=p[1], L=L, T=T, t_simple=t0[1], sign=EXPECTED_SIGN[name],
                         mean_slope=b[0], mean_slope_t=t[0], months=[j.index.min(), j.index.max()])
    running = 0.0
    for i, name in enumerate(sorted(res, key=lambda x: res[x]['p'])):
        running = max(running, min(1.0, (4 - i) * res[name]['p']))
        res[name]['p_holm'] = running
    for name in ('size', 'bm', 'mom'):
        s = ic(comp[comp[name + '_available'].eq(True)], name)
        b, se, t, p, *_ = ols_nw(s.to_numpy(), np.ones((len(s), 1)))
        res['구성요소_' + name] = dict(est=b[0], t=t[0], p=p[0], T=len(s))
    return res


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    out = Path(args[0])
    res = run(ROOT)
    for name in ('H1', 'H2', 'H3', 'H4'):
        x = res[name]
        print(f"{name} {x['stat']} {x['est']:+.4f} t {x['t']:.2f} p {x['p']:.2g} Holm {x['p_holm']:.2g} T {x['T']} L {x['L']} "
              f"예상 부호 {'+' if x['sign'] > 0 else '−'} 일치 {x['est'] * x['sign'] > 0}")
    for name in ('size', 'bm', 'mom'):
        print('구성요소', name, {k: round(float(v), 4) for k, v in res['구성요소_' + name].items()})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
