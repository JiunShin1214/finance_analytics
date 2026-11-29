"""포트폴리오·요인 구성은 다음 달 수익률(y)과 무관해야 한다(2026-11-29). 가짜 자료만 쓴다."""
import unittest

import numpy as np
import pandas as pd

from src.evaluation import final_analysis as fa
from src.evaluation import validation_analysis as va

IDS = [f'{i:06d}' for i in range(40)]


def _data():
    rng = np.random.default_rng(0)
    pred = pd.DataFrame([{'stock_id': s, 'target_month': t, 'y': rng.normal(), 'score': rng.normal()}
                         for t in ('2020-02', '2020-03') for s in IDS])
    panel = pd.DataFrame([{'stock_id': s, 'month': m, 'market_cap': 100.0 + i}
                          for m in ('2020-01', '2020-02') for i, s in enumerate(IDS)])
    return pred, panel


class FormationTests(unittest.TestCase):
    def test_membership_and_weights_ignore_next_return(self):
        pred, panel = _data()
        a = va.form_portfolios(pred, panel)
        b = va.form_portfolios(pred.assign(y=pred.y.where(pred.index % 3 != 0)), panel)
        pd.testing.assert_frame_equal(a.drop(columns='y'), b.drop(columns='y'))
        np.testing.assert_allclose(a.groupby(['target_month', 'decile'])[['w_ew', 'w_vw']].sum(), 1.0)

    def test_no_or_invalid_cap_is_excluded_before_sorting(self):
        pred, panel = _data()
        panel.loc[[0, 1, 2], 'market_cap'] = [np.nan, 0.0, np.inf]
        f = va.form_portfolios(pred, panel)
        self.assertEqual(f.groupby('target_month').size().tolist(), [37, 40])

    def test_missing_return_conditional_zero_and_recorded_weight(self):
        pred, panel = _data()
        f = va.form_portfolios(pred, panel)
        top = f.index[f.target_month.eq('2020-02') & f.decile.eq(9)]
        f.loc[top[0], 'y'] = np.nan
        rest = f.loc[top[1:]]
        for w in ('EW', 'VW'):
            wt = rest.market_cap if w == 'VW' else pd.Series(1.0, index=rest.index)
            ex, _ = va.decile_returns(f, w)
            ze, _ = va.decile_returns(f, w, missing='zero')
            self.assertAlmostEqual(ex.loc['2020-02', 9], (wt * rest.y).sum() / wt.sum())
            total = f.loc[top].market_cap.sum() if w == 'VW' else len(top)
            self.assertAlmostEqual(ze.loc['2020-02', 9], (wt * rest.y).sum() / total)
        m = va.missing_weights(f)
        self.assertEqual((m['missing_rows'], m['missing_months'], m['top_decile_missing'], m['bottom_decile_missing']), (1, 1, 1, 0))
        self.assertAlmostEqual(m['max_weight_ew'], 0.25)

    def test_factor_groups_ignore_next_return(self):
        rng = np.random.default_rng(1)
        c = pd.DataFrame({'stock_id': IDS, 'base_month': '2020-01', 'eligible': True, 'bm': rng.uniform(.1, 2, 40),
                          'bm_available': True, 'mom': rng.normal(size=40), 'mom_available': True})
        p = pd.concat([pd.DataFrame({'stock_id': IDS, 'month': '2020-01', 'return': 0.0, 'market_cap': rng.uniform(1, 100, 40)}),
                       pd.DataFrame({'stock_id': IDS, 'month': '2020-02', 'return': rng.normal(size=40), 'market_cap': 1.0})])
        lost = p.month.eq('2020-02') & p.stock_id.isin(IDS[:3])
        zero = p.assign(**{'return': p['return'].where(~lost, 0.0)})
        want = va.factor_table(c, zero)
        self.assertEqual(want.index.tolist(), ['2020-02'])           # 자료 끝(다음 달 수익률 전부 없음)은 요인이 없다
        blank = p.assign(**{'return': p['return'].where(~lost)})
        np.testing.assert_allclose(va.factor_table(c, blank, missing='zero'), want)       # 같은 칸·같은 비중
        np.testing.assert_allclose(va.factor_table(c, p[~lost], missing='zero'), want)    # 행 자체가 없어도 같은 구성

    def test_saved_prediction_check_stops_on_difference(self):
        s = pd.DataFrame({'stock_id': ['a'], 'target_month': ['2020-02'], 'y': [0.1], 'score': [1.0]})
        self.assertEqual(fa.check_saved(s, s.copy())['max_gap_to_saved'], 0.0)
        for bad in (s.assign(score=1.1), s.assign(y=0.2), s.assign(stock_id='b')):
            with self.assertRaises(ValueError):
                fa.check_saved(s, bad)


if __name__ == '__main__':
    unittest.main()
