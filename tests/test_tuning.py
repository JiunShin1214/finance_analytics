# 모델 선정 단계(src/evaluation/tuning.py)와 검증 실행의 대조(src/evaluation/final_validation.py): 후보 만들기, 1등 고르기, 단계 이어 가기,
# 재사용 조건, 튜닝 기록과의 대조. 학습은 하지 않는다(가짜 단위).

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.evaluation import final_validation as fv
from src.evaluation import model_test as mt
from src.evaluation import tuning


def config():
    return yaml.safe_load((Path(__file__).resolve().parents[1] / 'config/experiment.yaml').read_text(encoding='utf-8'))


def result(ic, icir=1.0):
    return {'mean_ic': ic, 'icir': icir, 'positive_share': 0.8, 'train_ic': 0.2, 'trees_by_year': [1], 'h3_by_year': ['span12'],
            'monthly_ic': {f'20{y:02d}-{m:02d}': ic + 0.001 * ((y * 7 + m * 3) % 5) for y in range(6, 22) for m in range(1, 13)}}


class FakeRunner:
    """Runner와 같은 이름의 함수만 있는 가짜. ic_of(단위 이름, 트리 이름) → IC."""

    def __init__(self, folder, ic_of):
        self.config, self.folder, self.ic_of, self.calls, self.log = config(), Path(folder), ic_of, [], lambda m: None
        self.device = 'cpu'

    def unit(self, name, *, kind, input_set, lr, trees, overrides, max_trees=None, yearly=True,
             window='expanding', target=None, loss=None):
        self.calls.append(dict(name=name, window=window, kind=kind, input_set=input_set, lr=lr, trees=list(trees), overrides=dict(overrides),
                               max_trees=max_trees, yearly=yearly))
        labels = [f't{t}' for t in trees] + (['yearly'] if yearly else [])
        return {x: result(self.ic_of(name, x)) for x in labels}

    def linear_unit(self, name, *, model, target, loss, input_set):
        self.calls.append(dict(name=name, linear=True))
        return {'-': result(self.ic_of(name, '-'))}

    def hessian_per_row(self, *, input_set, overrides, lr, trees):
        return 0.5 if overrides.get('lambdarank_pair_method') == 'mean' else 0.05


class TuningTests(unittest.TestCase):
    def test_candidates_cover_the_same_amount_of_learning(self):
        grid = tuning.grid_of(config())
        self.assertEqual(sorted(grid), [0.01, 0.05, 0.1])
        learned = {lr: [round(lr * t, 6) for t in trees] for lr, trees in grid.items()}
        self.assertEqual(set(map(tuple, learned.values())), {(0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 20.0)})

    def test_input_sets(self):
        sets = tuning.input_sets()
        self.assertEqual(len(sets['base']), 24)
        self.assertEqual(len(sets['base+h1+h3+h4']), 30)
        self.assertEqual(sorted(sets['h1+h3']), ['bm', 'mom', 'sigma', 'size'])
        self.assertEqual(len(sets['h1+h3+h4']), 6)
        s = config()['MODEL_SELECTION']
        self.assertTrue(all(n in sets for n in s['input_candidates'] + s['input_shown'] + s['input_comparison_only']))
        self.assertFalse(any('h2' in n for n in s['input_candidates']))

    def test_pick_takes_the_highest_ic_then_fewer_trees_then_fixed(self):
        rows = [(('a', 't500'), {'mean_ic': 0.1}), (('b', 't100'), {'mean_ic': 0.2}), (('c', 't50'), {'mean_ic': 0.2}),
                (('d', 'yearly'), {'mean_ic': 0.2})]
        self.assertEqual(tuning.pick(rows)[0], ('c', 't50'))
        self.assertEqual(tuning.pick([('yearly', {'mean_ic': 0.2}), ('t2000', {'mean_ic': 0.2})])[0], 't2000')

    def test_overrides_use_each_library_name(self):
        self.assertEqual(tuning.l2_overrides('xgb_rankreg', 5), {'lambda': 5})
        self.assertEqual(tuning.l2_overrides('lgb_rankreg', 5), {'lambda_l2': 5})
        self.assertEqual(tuning.leaf_overrides('lgb_rankreg', 20, None), {'min_data_in_leaf': 20})
        self.assertEqual(tuning.leaf_overrides('xgb_rankreg', 20, None), {'min_child_weight': 20.0})
        self.assertEqual(tuning.leaf_overrides('xgb_pairwise', 20, 0.25), {'min_child_weight': 5.0})
        with self.assertRaises(ValueError):
            tuning.leaf_overrides('xgb_pairwise', 20, None)
        self.assertEqual(tuning.sampling_overrides('xgb_pairwise', 0.5, 1.0), {'subsample': 0.5})
        self.assertEqual(tuning.sampling_overrides('lgb_rankreg', 0.5, 0.5),
                         {'bagging_fraction': 0.5, 'bagging_freq': 1, 'feature_fraction': 0.5})
        base = tuning.base_overrides(config(), 'xgb_pairwise')
        self.assertEqual(tuning.pair_overrides({**base, 'lambda': 5}, 16),
                         {'seed': 0, 'lambda': 5, 'lambdarank_pair_method': 'mean', 'lambdarank_num_pair_per_sample': 16})
        self.assertEqual(tuning.pair_overrides({**base, 'lambda': 5}, 'all'), {'seed': 0, 'lambda': 5})

    def test_steps_follow_the_chosen_setting(self):
        with tempfile.TemporaryDirectory() as folder:
            def ic_of(name, label):
                table = {'inputs__xgb_pairwise__base+h1+h3': 0.12,                 # 입력 1등
                         'inputs__lgb_rankreg__base+h1+h3+h2': 0.2,
                         'options__l2__1': 0.14, 'options__leaf__0': 0.135, 'options__sampling__2': 0.15,
                         **{f'seeds__tuned__{i}': 0.15 for i in range(5)}}
                if name == 'grid__xgb_pairwise__lr0.05':
                    return 0.13 if label == 't100' else 0.11
                return table.get(name, 0.10)
            run = FakeRunner(folder, ic_of)
            tuning.step_inputs(run)
            self.assertEqual(len(run.calls), 21)                                    # 모델 3 × 입력 7(후보 5 + H2 2)
            self.assertEqual(tuning.read(run.folder, 'inputs')['chosen']['input_set'], 'base+h1+h3')   # H2가 더 높아도 고르지 않음
            self.assertTrue(all(c['trees'] == [500] and c['lr'] == 0.01 and not c['yearly'] for c in run.calls))
            run.calls.clear()
            tuning.step_grid(run)
            self.assertEqual(len(run.calls), 9)
            self.assertEqual({c['input_set'] for c in run.calls}, {'base+h1+h3'})
            chosen = tuning.read(run.folder, 'grid')['chosen']
            self.assertEqual((chosen['kind'], chosen['learning_rate'], chosen['trees']), ('xgb_pairwise', 0.05, 't100'))
            run.calls.clear()
            tuning.step_options(run)
            final = tuning.read(run.folder, 'options')['chosen']
            self.assertEqual(final['overrides'], {'lambdarank_pair_method': 'mean', 'lambdarank_num_pair_per_sample': 8, 'seed': 0,
                                                  'lambda': 5.0, 'subsample': 0.5, 'colsample_bytree': 0.5})
            by = {c['name']: c for c in run.calls}
            self.assertEqual(len(by), 8)                                            # L2 3 + 잎 2 + 추출 3, 쌍은 8개 유지
            self.assertEqual(by['options__leaf__0']['overrides']['lambda'], 5.0)    # 채택한 값 위에서 다음 항목
            self.assertEqual(by['options__leaf__0']['overrides']['min_child_weight'], 10.0)
            self.assertNotIn('min_child_weight', by['options__sampling__0']['overrides'])   # 잎은 더 높지 않아 안 바꿈
            self.assertFalse(any('pairs' in n for n in by))
            run.calls.clear()
            tuning.step_seeds(run)
            self.assertEqual([c['overrides']['seed'] for c in run.calls], [0, 1, 2, 3, 4] * 2)      # 시작 설정, 2-3을 거친 설정
            self.assertEqual([c['trees'] for c in run.calls], [[100]] * 5 + [[10]] * 5)
            seeds = tuning.read(run.folder, 'seeds')
            self.assertEqual((seeds['highest'], seeds['chosen']), ('tuned', final))
            run.calls.clear()
            tuning.step_contribution(run)
            out = tuning.read(run.folder, 'contribution')
            self.assertEqual({r['input_set'] for r in out['table'] if not r['candidate']},
                             {'h1+h3', 'h1+h3+h4', 'base+h1+h3+h2', 'base+h1+h3+h2+h4'})
            self.assertEqual(set(out['tests']), {'H1', 'H2', 'H3', 'H4'})
            # 가짜 결과는 트리 수마다 IC가 같아 가장 적은 트리(10개)를 고른다. 학습은 20개까지(학습 IC 기록에 두 묶음이 필요)
            self.assertTrue(all(c['lr'] == 0.05 and c['trees'] == [10] and c['max_trees'] == 20 for c in run.calls))
            run.calls.clear()
            tuning.step_windows(run)                                                # 확정 설정 그대로, 창만 다름
            self.assertEqual([c['window'] for c in run.calls], ['expanding', 10, 5, 'fixed_2013'])
            self.assertTrue(all(c['lr'] == 0.05 and c['trees'] == [10] and c['overrides'] == final['overrides'] for c in run.calls))
            self.assertEqual(tuning.read(run.folder, 'windows')['highest'], 'expanding')
            with self.assertRaisesRegex(ValueError, 'same_device_required'):        # options와 다른 장치로는 이어 가지 않음
                run.device = 'cuda'
                tuning.step_seeds(run)
            before = tuning.read(run.folder, 'contribution')                        # 고른 설정을 다른 장치로 재면 따로 저장
            tuning.step_contribution(run)
            tuning.step_windows(run)
            self.assertEqual(tuning.read(run.folder, 'contribution'), before)
            self.assertEqual([tuning.read(run.folder, f'{n}__cuda')['device'] for n in ('contribution', 'windows')], ['cuda', 'cuda'])
            run.calls.clear()
            tuning.step_options(run)                                                # GPU로 바꾸면 시작 설정을 GPU로 다시 잼
            self.assertEqual(run.calls[0]['name'], 'options__start')
            again = tuning.read(run.folder, 'options')
            self.assertEqual([r['group'] for r in again['table'][:2]], ['시작', '시작(cuda)'])
            self.assertEqual(again['chosen']['device'], 'cuda')
            text = tuning.report(run.folder, run.config)
            self.assertIn('## 5. 가설의 몫', text)
            self.assertIn('이동창 10년', text)

    def test_training_windows(self):
        c = config()
        self.assertIsNone(tuning.window_folds(c, 'expanding'))
        ten, five = (tuning.window_folds(c, w) for w in (10, 5))

        def by(folds, y):
            return next(f['train_years'] for f in folds if f['valid_year'] == y)
        self.assertEqual((by(ten, 2012), by(ten, 2013), by(ten, 2021)), ((2001, 2010), (2002, 2011), (2010, 2019)))
        self.assertEqual((by(five, 2007), by(five, 2008), by(five, 2021)), ((2001, 2005), (2002, 2006), (2015, 2019)))
        self.assertEqual(len(ten), 16)
        fixed = tuning.window_folds(c, 'fixed_2013')
        self.assertEqual([f['valid_year'] for f in fixed], list(range(2014, 2022)))
        self.assertEqual({f['train_years'] for f in fixed}, {(2001, 2012)})
        self.assertEqual({f['inner_valid_year'] for f in fixed}, {2013})

    def test_seeds_choose_the_higher_five_seed_mean(self):
        with tempfile.TemporaryDirectory() as folder:
            run = FakeRunner(folder, lambda name, label: 0.11 if name == 'seeds__tuned__0' else 0.10)
            first = {'kind': 'xgb_pairwise', 'input_set': 'base+h1', 'learning_rate': 0.01, 'trees': 't500', 'device': 'cpu',
                     'overrides': tuning.base_overrides(config(), 'xgb_pairwise'), 'mean_ic': 0.1}
            tuned = {**first, 'depth': 3, 'overrides': {**first['overrides'], 'lambda': 1.0}, 'mean_ic': 0.101}
            row = {'group': '시작', 'option': '-', 'trees': 't500', 'mean_ic': 0.1, 'device': 'cpu', 'adopted': True}
            tuning.write(run.folder, 'grid', {'table': [], 'chosen': first})
            tuning.write(run.folder, 'options', {'table': [row], 'chosen': tuned})
            self.assertEqual(tuning.step_seeds(run)['highest'], 'tuned')
            run.ic_of = lambda name, label: 0.10                                    # 같으면 시작 설정
            tuning.step_seeds(run)
            self.assertEqual(tuning.final_setting(run)['overrides'], first['overrides'])
            tuning.write(run.folder, 'options', {'table': [row], 'chosen': {**tuned, 'mean_ic': 0.2}})
            with self.assertRaisesRegex(ValueError, 'seeds_from_other_options'):
                tuning.final_setting(run)
            tuning.write(run.folder, 'options', {'table': [row], 'chosen': {**first, 'depth': 3}})   # 바뀐 것이 없으면 한 설정만
            run.calls.clear()
            tuning.step_seeds(run)
            self.assertEqual(len(run.calls), 5)

    def test_seed_step_is_skipped_without_randomness(self):
        self.assertFalse(tuning.is_random('lgb_rankreg', {'lambda_l2': 5}))
        self.assertTrue(tuning.is_random('lgb_rankreg', {'feature_fraction': 0.5}))
        self.assertTrue(tuning.is_random('xgb_pairwise', tuning.base_overrides(config(), 'xgb_pairwise')))


def run_results(seed=0):
    """입력 세트 하나짜리 run_boosting 결과 모양(달 2개, 종목 30개)."""
    rng = np.random.default_rng(seed)
    keys = pd.DataFrame([(f'{i:06d}', m, rng.normal()) for m in ('2006-01', '2006-02') for i in range(30)],
                        columns=['stock_id', 'target_month', 'y'])
    return {'xgb_pairwise__base': {'val_keys': keys, 'predictions': {'id': rng.normal(size=60)}}}


def monthly(r):
    (_, p), = r['predictions'].items()
    k = r['val_keys']
    return mt.monthly_ic(k.target_month.to_numpy(), p, k.y.to_numpy()).ic


class AgainstTuningTests(unittest.TestCase):
    def setUp(self):
        self.config = fv.load_config()
        self.results = run_results()
        self.ic = monthly(self.results['xgb_pairwise__base'])

    def record(self, root: Path, *, mean=None, overrides=None, units=None, sets=('base',)):
        folder = root / 'outputs/tuning/v9'
        (folder / 'units').mkdir(parents=True)
        mean = float(self.ic.mean()) if mean is None else mean
        (folder / 'contribution.json').write_text(json.dumps({
            'setting': {'overrides': fv.overrides(self.config) if overrides is None else overrides},
            'table': [{'input_set': s, 'mean_ic': mean} for s in sets]}), encoding='utf-8')
        if units is not None:
            (folder / 'units/contribution__base.json').write_text(json.dumps({'results': {'t500': {'monthly_ic': units}}}), encoding='utf-8')

    def check(self, root):
        return fv.check_against_tuning(root, self.config, 'main_v9', self.results)

    def test_compares_monthly_ic_when_the_unit_is_there_and_the_mean_otherwise(self):
        with tempfile.TemporaryDirectory() as d:
            self.record(Path(d), units=self.ic.to_dict())
            r = self.check(Path(d))['base']
            self.assertEqual((r['max_gap'], r['compared'], r['mean_ic_diff']), (0.0, 'monthly_ic', 0.0))
        with tempfile.TemporaryDirectory() as d:
            self.record(Path(d))
            r = self.check(Path(d))['base']
            self.assertEqual(r['compared'], 'mean_ic')
            self.assertLess(r['max_gap'], 1e-12)

    def test_no_record_is_not_a_pass(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                self.check(Path(d))
        with tempfile.TemporaryDirectory() as d:
            self.record(Path(d), sets=('base+h1',))
            with self.assertRaisesRegex(ValueError, 'tuning_record_missing'):
                self.check(Path(d))

    def test_small_difference_of_another_device_is_reported(self):
        near = self.ic.copy()
        near.iloc[0] += 1e-3
        with tempfile.TemporaryDirectory() as d:
            self.record(Path(d), units=near.to_dict(), mean=float(near.mean()))
            r = self.check(Path(d))['base']
            self.assertAlmostEqual(r['max_gap'], 1e-3)
            self.assertAlmostEqual(r['mean_ic_diff'], -5e-4)

    def test_different_settings_stop(self):
        with tempfile.TemporaryDirectory() as d:
            self.record(Path(d), overrides={'seed': 1})
            with self.assertRaisesRegex(ValueError, 'tuning_setting_differs'):
                self.check(Path(d))


class FingerprintTests(unittest.TestCase):
    def test_tuning_reuse_covers_the_code_that_makes_a_unit(self):
        root = tuning.ROOT
        config = fv.load_config()
        paths = {k: config['PATHS'][k] for k in ('panel', 'eligibility', 'h1_components', 'base_features', 'h2', 'h4')}
        with tempfile.TemporaryDirectory() as d:
            fake = Path(d)
            for f in [*tuning.bmr.CODE_FILES, *tuning.EXTRA_CODE]:
                (fake / f).parent.mkdir(parents=True, exist_ok=True)
                (fake / f).write_bytes((root / f).read_bytes())
            for p in paths.values():
                (fake / p).parent.mkdir(parents=True, exist_ok=True)
                (fake / p).write_bytes(b'x')
            a = tuning.fingerprint(fake, config)
            for f in ('src/features/h3.py', 'src/preprocessing/panel.py', 'src/evaluation/expanding_window.py'):
                keep = (fake / f).read_bytes()
                (fake / f).write_bytes(keep + b'\n# changed\n')
                self.assertNotEqual(tuning.fingerprint(fake, config), a, f)
                (fake / f).write_bytes(keep)
            self.assertEqual(tuning.fingerprint(fake, config), a)
        self.assertIn('tuning_unit', a['code_sha256'])

    def test_unit_code_follows_the_unit_functions(self):
        before, original = tuning.unit_code_sha(), tuning.summarize
        try:
            def summarize(res, trees, yearly):
                return {}
            tuning.summarize = summarize
            self.assertNotEqual(tuning.unit_code_sha(), before)
        finally:
            tuning.summarize = original
        self.assertEqual(tuning.unit_code_sha(), before)


class FinalConfigTests(unittest.TestCase):
    def test_final_model_settings_reach_the_run_spec(self):
        config = fv.load_config()
        run = fv.bmr.main_run_spec(fv.final_config(config))
        f = config['FINAL_MODEL']
        self.assertEqual((run['depth'], run['learning_rate'], run['trees']), (f['depth'], f['learning_rate'], f['trees']))
        self.assertEqual({**run['pairwise_pairs'], 'lambda': run['xgb_l2']}, f['overrides'])
        other = copy.deepcopy(config)
        other['FINAL_MODEL']['trees'] = 'yearly'
        with self.assertRaises(ValueError):
            fv.final_config(other)


class ModelComparisonTests(unittest.TestCase):
    def test_models_step_compares_linear_tree_and_rank_models_without_choosing(self):
        with tempfile.TemporaryDirectory() as d:
            run = FakeRunner(d, lambda name, label: .12 if 'xgb_pairwise' in name else .1)
            out = tuning.step_models(run)
            self.assertNotIn('chosen', out)
            self.assertEqual({r['input_set'] for r in out['table']}, {'base', 'base+h1+h3+h4'})
            self.assertEqual(len(out['table']), 16)
            self.assertEqual({r['model'] for r in out['table']}, {*tuning.LINEAR, *tuning.REGRESSION, *tuning.NAMES.values()})
            self.assertTrue(all(r['trees'] is None for r in out['table'] if r['model'] in tuning.LINEAR))
            self.assertTrue(all(v['against'] == 'XGB pairwise' for v in out['tests']['base'].values()))
            self.assertIn('## 0. baseline', tuning.report(Path(d), run.config))


class FinalCheckTests(unittest.TestCase):
    def test_config_must_equal_the_tuning_choice(self):
        chosen = {'kind': 'xgb_pairwise', 'input_set': 'base', 'depth': 3, 'learning_rate': 0.01, 'trees': 't500', 'overrides': {'seed': 0, 'lambda': 1.0}}
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'seeds.json').write_text(json.dumps({'chosen': chosen}), encoding='utf-8')
            (Path(d) / 'windows.json').write_text(json.dumps({'highest': 'expanding'}), encoding='utf-8')
            want = tuning.selected(Path(d))
            self.assertEqual(tuning.check(Path(d), {'FINAL_MODEL': {**want, 'max_trees': 500}}), 0)
            other = {**want, 'overrides': {'seed': 0, 'colsample_bytree': 0.5}, 'train_window': 10}
            self.assertEqual(set(tuning.final_differences(want, other)), {'train_window', 'overrides.lambda', 'overrides.colsample_bytree'})
            self.assertEqual(tuning.check(Path(d), {'FINAL_MODEL': other}), 1)


if __name__ == '__main__':
    unittest.main()
