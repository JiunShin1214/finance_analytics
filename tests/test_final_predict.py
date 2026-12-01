"""src.final_predict와 model_test.final_scope: 최종 예측 범위가 블록 안에서만 열리고, 학습은 2001~2020·내부 검증 2021인지."""
import unittest


class FinalScopeTests(unittest.TestCase):
    def test_scope_opens_only_inside_block(self):
        from src.evaluation import model_test as mt
        before = (mt.BASE_LAST, mt.DEV_LAST_MONTH, mt.TEST_TARGET_START, mt.FINAL_SCOPE)
        self.assertEqual(before, ('2021-11', '2021-12', '2022-01', False))
        with mt.final_scope('2025-11', '2025-12'):
            self.assertEqual((mt.BASE_LAST, mt.DEV_LAST_MONTH, mt.FINAL_SCOPE), ('2025-11', '2025-12', True))
        self.assertEqual((mt.BASE_LAST, mt.DEV_LAST_MONTH, mt.TEST_TARGET_START, mt.FINAL_SCOPE), before)
        with self.assertRaises(RuntimeError):
            with mt.final_scope('2025-11', '2025-12'):
                raise RuntimeError('x')
        self.assertEqual((mt.BASE_LAST, mt.DEV_LAST_MONTH, mt.TEST_TARGET_START, mt.FINAL_SCOPE), before)

    def test_scope_also_opens_target_join_only_inside_block(self):
        import pandas as pd
        from src.evaluation import model_test as mt
        from src.preprocessing import panel
        f = pd.DataFrame({'stock_id': ['000001'], 'base_month': ['2025-11']})
        with self.assertRaises(PermissionError):
            panel.attach_target_month(f)                      # 개발: 2022 이후 목표월 차단
        with mt.final_scope('2025-11', '2025-12'):
            self.assertEqual(panel.attach_target_month(f).target_month.tolist(), ['2025-12'])
        self.assertEqual(panel.TARGET_LAST_MONTH, '2021-12')
        with self.assertRaises(PermissionError):
            panel.attach_target_month(f)

    def test_self_test_counts_exactly_48_months(self):
        """검토 지적: 2026 정답이 들어와도 공식 IC에 섞이면 안 되고, 48개월이 아니면 멈춘다(가짜 자료)."""
        import numpy as np
        import pandas as pd
        from src import final_predict as fp
        months = pd.period_range('2022-01', '2026-03', freq='M').astype(str)
        rng = np.random.default_rng(0)
        rows = [{'stock_id': f'{i:06d}', 'base_month': m, 'target_month': m, 'y': rng.normal(), 'score': rng.normal()}
                for m in months for i in range(5)]
        pred = pd.DataFrame(rows)
        st, ic = fp.self_test(pred)
        self.assertEqual(len(ic), 48)
        self.assertEqual(st.target_month.max(), '2025-12')    # 2026 행은 자체 테스트에서 빠짐
        with self.assertRaisesRegex(ValueError, 'exactly_48'):
            fp.self_test(pred[pred.target_month.ne('2023-05')])

    def test_prediction_contract(self):
        import numpy as np
        import pandas as pd
        from src import final_predict as fp
        months = pd.period_range('2026-01', '2026-06', freq='M')
        rows = [{'stock_id': f'{i:06d}', 'base_month': str(m - 1), 'target_month': str(m), 'score': float(i), 'eligible': True, 'y': np.nan}
                for m in months for i in range(3)]
        data = pd.DataFrame(rows)
        self.assertEqual(fp.check_contract(data, data, fp.LIVE), [str(m) for m in months])     # 정답이 없어도 통과
        self.assertEqual(len(fp.check_contract(data[data.target_month.le('2026-03')], data[data.target_month.le('2026-03')], fp.LIVE)), 3)
        self.assertEqual(fp.check_contract(data.iloc[:0], data.iloc[:0], fp.LIVE), [])
        inf, same = data.copy(), data.copy()
        inf.loc[0, 'score'] = np.inf
        same.loc[0, 'base_month'] = same.loc[0, 'target_month']
        for bad, message in ((pd.concat([data, data.iloc[:1]]), 'duplicate'), (inf, 'not_finite'), (same, 'must_follow'), (data.iloc[1:], 'differ_from_eligible')):
            with self.assertRaisesRegex(ValueError, message):
                fp.check_contract(bad, data, fp.LIVE)

    def test_fold_trains_before_test_years(self):
        from src import final_predict as fp
        spec = {'kind': 'xgb_pairwise', 'input_set': 'base', 'depth': 3, 'learning_rate': 0.01, 'trees': 500, 'max_trees': 500}
        years = {w: fp.train_years({'FINAL_MODEL': {**spec, 'train_window': w}}) for w in ('expanding', 10, 5)}
        self.assertEqual(years, {'expanding': (2001, 2020), 10: (2011, 2020), 5: (2016, 2020)})
        self.assertEqual(fp.train_years({'FINAL_MODEL': spec}), (2001, 2020))
        f = fp.fold(years['expanding'])
        self.assertEqual(f['train_years'], (2001, 2020))
        self.assertEqual(f['inner_valid_year'], 2021)
        self.assertEqual(f['valid_year'], 2022)

    def test_final_config_points_inputs_to_final_tables(self):
        from src import final_predict as fp
        cfg = {'PATHS': {'panel': 'data/interim/panel.parquet', 'eligibility': 'data/interim/eligibility.parquet',
                         'h1_components': 'data/processed/h1_components.parquet',
                         'base_features': 'data/processed/base_features.parquet', 'h4': 'data/processed/h4_epu_current.parquet',
                         'h2': 'data/processed/h2.parquet'},
               'DATA_PERIOD': {'final_dir': 'data/final/'}}
        out = fp.final_config(cfg)
        self.assertEqual(out['PATHS']['panel'], 'data/final/panel.parquet')
        self.assertEqual(out['PATHS']['h4'], 'data/final/h4_epu_current.parquet')
        self.assertEqual(out['PATHS']['h2'], 'data/processed/h2.parquet')     # 최종 세트에 없는 H2는 그대로
        self.assertEqual(cfg['PATHS']['panel'], 'data/interim/panel.parquet')  # 원래 설정은 안 바뀜


if __name__ == '__main__':
    unittest.main()
