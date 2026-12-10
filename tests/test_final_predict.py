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

    def test_score_agreement(self):
        import pandas as pd
        from src import final_predict as fp
        a = pd.DataFrame([{'stock_id': f'{i:06d}', 'target_month': m, 'score': float(i)} for m in ('2022-01', '2022-02') for i in range(20)])
        same = fp.score_agreement(a, a.assign(score=a.score * 2 + 1))      # 값이 달라도 순위가 같으면 1
        self.assertAlmostEqual(same['rank_corr_min'], 1.0)
        self.assertEqual(same['top_decile_overlap'], 1.0)
        rev = fp.score_agreement(a, a.assign(score=-a.score))
        self.assertAlmostEqual(rev['rank_corr_mean'], -1.0)
        self.assertEqual(rev['top_decile_overlap'], 0.0)

    def test_submission_files_are_copied_to_the_top(self):
        import tempfile
        from pathlib import Path
        from src import final_predict as fp
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); folder = root / 'outputs/final/predict/20260101T000000'; folder.mkdir(parents=True)
            (folder / 'predictions_self_test.csv').write_bytes(b'self')
            (folder / 'predictions.csv').write_bytes(b'live')
            (root / 'predictions_partial.csv').write_bytes(b'old')          # 이전 실행의 사본
            self.assertEqual(fp.copy_to_top(folder, root), ['predictions_self_test.csv', 'predictions.csv'])
            self.assertEqual((root / 'predictions_self_test.csv').read_bytes(), b'self')
            self.assertEqual((root / 'predictions.csv').read_bytes(), b'live')
            (folder / 'predictions.csv').unlink()                            # 다음 실행에는 2026년 예측이 없음
            self.assertEqual(fp.copy_to_top(folder, root), ['predictions_self_test.csv'])
            self.assertFalse((root / 'predictions.csv').exists())

    def test_reference_model_path_by_device(self):
        from pathlib import Path
        from src import final_predict as fp
        self.assertEqual(fp.reference_path('xgb_pairwise', 'base+h1+h3+h4', 'cpu'), Path('models/final_cpu/xgb_pairwise__base_h1_h3_h4.ubj'))
        self.assertEqual(fp.reference_path('xgb_pairwise', 'base', 'cuda').parent, Path('models/final_cuda'))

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

    def test_final_log_names_final_training_not_validation(self):
        """2026-12-02: 최종 학습의 진행 기록에 '검증 2022'가 찍히지 않고, 고정 트리면 '선택'이 참고값으로 적힌다."""
        from src import final_predict as fp
        from src.evaluation import model_test as mt
        lines = []
        log = fp.final_log(lines.append, (2001, 2020), fixed_trees=True)
        f = fp.fold((2001, 2020))
        log(f"Fold {f['fold']:>2} (검증 {f['valid_year']}) 완료: 25.4초")
        log(f"  [Fold {f['fold']:>2}] xgb_pairwise base+h1+h3+h4 선택: span36 트리 209, 내부 IC 0.1841")
        self.assertEqual(lines[0], '최종 학습(학습 2001~2020년, 내부 검증 2021년, 예측 2022년부터) 완료: 25.4초')
        self.assertEqual(lines[1], '  [최종 학습] xgb_pairwise base+h1+h3+h4 참고(트리 수를 해마다 고르면): span36 트리 209, 내부 IC 0.1841')
        self.assertNotIn('검증 2022', ' '.join(lines))
        kept = []
        fp.final_log(kept.append, (2001, 2020), fixed_trees=False)('[Fold  1] x 선택: span36')
        self.assertEqual(kept, ['[최종 학습] x 선택: span36'])                # 해마다 고르면 실제 선택이라 그대로
        self.assertNotIn('log_name', f)                                         # 계산에 쓰는 Fold 정보는 그대로
        import inspect
        src = inspect.getsource(mt)                                             # 바꿀 문구의 원래 모양이 그대로인지
        for text in ("Fold {r['fold']['fold']:>2} (검증 {r['fold']['valid_year']}) 완료", "[Fold {fold['fold']:>2}]", ' 선택: '):
            self.assertIn(text, src)


if __name__ == '__main__':
    unittest.main()
