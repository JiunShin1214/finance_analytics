"""확장 창 Fold·시간 순서·공통 인터페이스 계약. 합성 자료만 사용한다."""
import copy
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.evaluation import expanding_window as ew
from src.models import interface

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / 'config/experiment.yaml').read_text(encoding='utf-8'))


def panel(months, stocks=30, seed=0, cols=('a', 'b', 'c')):
    rng = np.random.default_rng(seed)
    rows = [{'stock_id': f'{i:06d}', 'target_month': m} for m in months for i in range(stocks)]
    keys = pd.DataFrame(rows)
    X = pd.DataFrame(rng.normal(size=(len(keys), len(cols))), columns=list(cols))
    y = X.to_numpy() @ np.array([0.3, -0.2, 0.1][:len(cols)]) + rng.normal(scale=0.5, size=len(keys))
    return keys, X, pd.Series(y)


def months(start, end):
    return pd.period_range(start, end, freq='M').astype(str).tolist()


FOLD = interface.FoldSpec(fold='2006', train_start='2001-01', train_end='2005-12', valid_start='2006-01', valid_end='2006-12')


class FoldTests(unittest.TestCase):
    def test_sixteen_expanding_folds(self):
        folds = ew.plan_annual_expanding_folds(config=CONFIG)
        self.assertEqual(len(folds), 16)
        self.assertEqual(folds[0], FOLD)
        self.assertEqual(folds[-1], dict(fold='2021', train_start='2001-01', train_end='2020-12',
                                         valid_start='2021-01', valid_end='2021-12'))
        for prev, cur in zip(folds, folds[1:]):
            self.assertEqual(int(cur['train_end'][:4]), int(prev['train_end'][:4]) + 1)
            self.assertLess(cur['train_end'], cur['valid_start'])

    def test_missing_validation_month_rejected(self):
        available = [m for m in months('2001-01', '2021-12') if m != '2013-07']
        with self.assertRaisesRegex(ValueError, '2013-07'):
            ew.plan_annual_expanding_folds(config=CONFIG, available_target_months=available)

    def test_folds_cannot_reach_test_period(self):
        bad = copy.deepcopy(CONFIG)
        bad['FOLDS']['last_validation_year'] = 2022
        with self.assertRaises(PermissionError):
            ew.plan_annual_expanding_folds(config=bad)

    def test_inner_split_uses_last_training_year_only(self):
        inner = ew.inner_validation_split(FOLD, years=1)
        self.assertEqual((inner['train_start'], inner['train_end'], inner['valid_start'], inner['valid_end']),
                         ('2001-01', '2004-12', '2005-01', '2005-12'))
        self.assertLess(inner['valid_end'], FOLD['valid_start'])

    def test_period_labels(self):
        f = pd.DataFrame({'target_month': ['2000-05', '2001-01', '2021-12', '2022-01']})
        self.assertEqual(ew.assign_target_month_split(f, config=CONFIG).period.tolist(), ['warmup', 'train', 'train', 'test'])
        with self.assertRaises(ValueError):
            ew.assign_target_month_split(pd.DataFrame({'target_month': ['2026-01']}), config=CONFIG)


class ChronologyTests(unittest.TestCase):
    def setUp(self):
        self.train, _, _ = panel(months('2001-01', '2005-12'), stocks=3)
        self.valid, _, _ = panel(months('2006-01', '2006-12'), stocks=3)

    def test_valid_passes(self):
        ew.validate_fold_chronology(self.train, self.valid, fold=FOLD)

    def test_valid_rows_in_training_rejected(self):
        with self.assertRaises(ValueError):
            ew.validate_fold_chronology(pd.concat([self.train, self.valid.iloc[:1]]), self.valid, fold=FOLD)

    def test_test_period_rejected(self):
        late = self.valid.assign(target_month='2022-01').iloc[:1]
        with self.assertRaises(PermissionError):
            ew.validate_fold_chronology(self.train, late, fold=FOLD)

    def test_access_guard(self):
        ew.verify_no_test_access(stage='validate', declared_target_years=[2006, 2021], source_scope_verified=True)
        for kwargs in ({'stage': 'final-test', 'declared_target_years': [2021], 'source_scope_verified': True},
                       {'stage': 'validate', 'declared_target_years': [2022], 'source_scope_verified': True},
                       {'stage': 'validate', 'declared_target_years': [2010], 'source_scope_verified': False}):
            with self.assertRaises(PermissionError):
                ew.verify_no_test_access(**kwargs)


class InterfaceTests(unittest.TestCase):
    def test_inputs_checked(self):
        tk, tX, ty = panel(months('2001-01', '2005-12'), stocks=4)
        vk, vX, _ = panel(months('2006-01', '2006-12'), stocks=4)
        interface.validate_fold_inputs(tX, ty, vX, tk, vk, fold=FOLD)
        bad = vX.copy(); bad.iloc[0, 0] = np.nan
        with self.assertRaises(ValueError):
            interface.validate_fold_inputs(tX, ty, bad, tk, vk, fold=FOLD)
        with self.assertRaises(ValueError):
            interface.validate_fold_inputs(tX, ty, vX[['b', 'a', 'c']], tk, vk, fold=FOLD)

    def test_prediction_frame(self):
        vk, _, _ = panel(['2006-01'], stocks=3)
        out = interface.format_prediction_frame([1, 2, 3], vk, model='ols', candidate='ols', fold='2006')
        self.assertEqual(list(out.columns), ['model', 'candidate', 'fold', 'stock_id', 'target_month', 'yhat'])
        with self.assertRaises(ValueError):
            interface.format_prediction_frame([1, 2, np.inf], vk, model='ols', candidate='ols', fold='2006')
        with self.assertRaises(ValueError):
            interface.format_prediction_frame([1, 2, 3], pd.concat([vk.iloc[:2], vk.iloc[:1]]), model='ols', candidate='ols', fold='2006')

    def test_transformer_identity_and_train_only_standardize(self):
        _, X, _ = panel(['2001-01'], stocks=50)
        t = interface.fit_fold_transformer(X, transformer_spec=None)
        self.assertIs(interface.apply_fold_transformer(t, X), X)
        s = interface.fit_fold_transformer(X, transformer_spec={'kind': 'standardize'})
        z = interface.apply_fold_transformer(s, X)
        np.testing.assert_allclose(z.mean(), 0, atol=1e-12)
        np.testing.assert_allclose(z.std(ddof=0), 1, atol=1e-12)
        _, V, _ = panel(['2006-01'], stocks=50, seed=9)
        np.testing.assert_allclose(interface.apply_fold_transformer(s, V), (V - X.mean()) / X.std(ddof=0))  # 학습 통계만 사용
        with self.assertRaises(ValueError):
            interface.fit_fold_transformer(X, transformer_spec={'kind': 'minmax'})


if __name__ == '__main__':
    unittest.main()
