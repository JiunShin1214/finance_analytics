"""최종 강건성 점검 계산(가짜 자료만)."""
import unittest

import numpy as np
import pandas as pd

from src.evaluation import final_robustness as fr
from src.evaluation import validation_analysis as va


def _formed(n=40, months=('2020-02', '2020-03'), seed=0):
    rng = np.random.default_rng(seed)
    ids = [f'{i:06d}' for i in range(n)]
    pred = pd.DataFrame([{'stock_id': s, 'target_month': t, 'y': rng.normal(0, .1), 'score': float(i)} for t in months for i, s in enumerate(ids)])
    panel = pd.DataFrame([{'stock_id': s, 'month': (pd.Period(t, 'M') - 1).strftime('%Y-%m'), 'market_cap': 10.0 + i}
                          for t in months for i, s in enumerate(ids)])
    return va.form_portfolios(pred, panel)


class RobustnessTests(unittest.TestCase):
    def test_bootstrap_constant_series(self):
        r = fr.block_bootstrap(pd.Series([0.1] * 30), 6, reps=200)
        self.assertAlmostEqual(r['lo'], 0.1)
        self.assertAlmostEqual(r['hi'], 0.1)

    def test_traded_weights_same_members_only_drift(self):
        f = _formed()
        f['y'] = 0.05                                                # 모두 같은 수익률 → 비중 그대로 → 거래 0
        t = fr.traded_weights(f, 9, 'EW')
        self.assertAlmostEqual(t.iloc[0], 1.0)
        self.assertAlmostEqual(t.iloc[1], 0.0)

    def test_traded_weights_full_replacement_is_two(self):
        f = _formed()
        second = f.target_month.eq('2020-03') & f.decile.eq(9)
        f.loc[second, 'stock_id'] = ['x' + s for s in f.loc[second, 'stock_id']]
        self.assertAlmostEqual(fr.traded_weights(f, 9, 'EW').iloc[1], 2.0)   # 모두 팔고 모두 삼

    def test_drift_drops_missing_returns_like_the_performance(self):
        f = _formed()
        first = f.index[f.decile.eq(9) & f.target_month.eq(f.target_month.min())]
        f['y'] = 0.05
        f.loc[first[0], 'y'] = np.nan                                # 빈 종목은 보유하지 않은 것으로, 남은 비중을 1로
        n = len(first)
        self.assertAlmostEqual(fr.traded_weights(f, 9, 'EW').iloc[1], 2.0 / n)    # 빈 종목을 다시 사고(1/n), 나머지를 (1/(n−1) − 1/n)씩 팜

    def test_cost_is_subtracted(self):
        f = _formed(months=('2020-02', '2020-03', '2020-04', '2020-05', '2020-06'))
        c = fr.costs(f)['EW']
        top = fr.traded_weights(f, 9, 'EW')
        self.assertAlmostEqual(c['cost_0.000']['top_minus_market']['mean'] - c['cost_0.003']['top_minus_market']['mean'], .003 * top.mean())

    def test_missing_fill_orders_top_return(self):
        f = _formed(months=('2020-02', '2020-03', '2020-04', '2020-05'))
        f.loc[f.index[f.decile.eq(9)][0], 'y'] = np.nan
        r = fr.missing_fills(f)
        self.assertGreater(r['0.0']['EW']['top'], r['-0.3']['EW']['top'])
        self.assertGreater(r['-0.3']['EW']['top'], r['-1.0']['EW']['top'])

    def test_size_groups_ignore_next_return(self):
        f = _formed(months=('2020-02', '2020-03', '2020-04', '2020-05'))
        r = fr.by_size(f)
        self.assertAlmostEqual(sum(r[k]['share_of_top_decile_stocks'] for k in ('small', 'mid', 'large')), 1.0)

    def test_drop_sets_remove_only_named_inputs(self):
        cols = fr.bmr.input_sets('boosting')[fr.FINAL]
        for v in fr.DROPS.values():
            self.assertTrue(set(v) <= set(cols))
        self.assertEqual(len(cols) - len(fr.DROPS['no_dividend_accounting_epu']), 18)

    def test_command_arguments(self):
        """2026-12-02: 다시 학습(drop·seeds)은 <검증 폴더> <출력 폴더>. 예전 형식(중간에 테스트 예측 폴더)도 받되 쓰지 않는다."""
        import sys
        import tempfile
        from pathlib import Path
        from unittest import mock
        with tempfile.TemporaryDirectory() as d, mock.patch.object(fr, 'retrain') as retrain, mock.patch.object(fr, 'light') as light:
            out = str(Path(d) / 'out')
            for argv in (['x', 'drop', 'val', out], ['x', 'drop', 'val', 'pred', out]):
                with mock.patch.object(sys, 'argv', argv):
                    fr.main()
                retrain.assert_called_with('drop', Path('val'), Path(out))
            with mock.patch.object(sys, 'argv', ['x', 'light', 'val', 'pred', out]):
                fr.main()
            light.assert_called_once_with(Path('val'), Path('pred'), Path(out))


if __name__ == '__main__':
    unittest.main()
