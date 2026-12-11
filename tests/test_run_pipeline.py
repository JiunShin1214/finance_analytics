# 파이프라인 실행기(src/run_pipeline.py): 단계 목록 규칙, 고르기, 입력 없음 건너뛰기, 팀원 결과 형식, 실패 처리. 실제 단계는 실행하지 않는다.

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src import run_pipeline as rp


def step(**kw):
    return {'name': 's', 'what': '', 'minutes': 1, 'commands': [], 'requires': [], 'uses_test': False, **kw}


def write_spec(root: Path, steps, **kw):
    spec = {'run': 'v1', 'validation': 'outputs/val/*_{run}', 'predict': 'outputs/pred/*', 'out': 'outputs/analysis/{run}', 'presets': {},
            'steps': steps, 'team': {}, **kw}
    (root / 'config').mkdir(parents=True, exist_ok=True)
    (root / 'config/pipeline.yaml').write_text(yaml.safe_dump(spec, allow_unicode=True), encoding='utf-8')
    return spec


def write_model_config(root: Path):
    (root / 'config/experiment.yaml').write_text(yaml.safe_dump({'FINAL_MODEL': {'kind': 'k', 'input_set': 'a+b'}, 'DATA_PERIOD': {'final_dir': 'data/final/'}}),
                                                 encoding='utf-8')


class SpecTests(unittest.TestCase):
    def test_project_steps_follow_the_analysis_and_name_real_modules(self):
        spec = rp.load()
        names = [s['name'] for s in spec['steps'] if not s['name'].startswith('team_')]
        self.assertEqual(names, ['dev_tables', 'hypothesis', 'models', 'inputs', 'tuning', 'contribution', 'select', 'missing_fill', 'validation',
                                 'final_tables', 'train', 'predict', 'analysis', 'robustness', 'leak_checks', 'leak_truncation', 'manifest',
                                 'epu_comparison', 'summary'])
        for s in spec['steps']:
            for c in s['commands']:
                self.assertTrue((rp.ROOT / (c.split()[0].replace('.', '/') + '.py')).is_file(), c)
        for s in spec['steps'][:names.index('validation') + 1]:
            self.assertFalse(s['uses_test'] or any('data/final' in x or 'test_2022' in x for x in s['requires']), s['name'])

    def test_bad_specs_are_refused(self):
        cases = [([step(), step()], {}), ([{**step(), 'extra': 1}], {}), ([step(uses_test=True), step(name='validation')], {}),
                 ([step()], {'presets': {'a': ['none']}})]
        with tempfile.TemporaryDirectory() as d:
            for steps, kw in cases:
                write_spec(Path(d), steps, **kw)
                with self.assertRaises(ValueError):
                    rp.load(Path(d))

    def test_team_steps_come_before_the_summary(self):
        with tempfile.TemporaryDirectory() as d:
            write_spec(Path(d), [step(), step(name='summary')], team={'x': {'commands': [], 'requires': []}})
            self.assertEqual([s['name'] for s in rp.load(Path(d))['steps']], ['s', 'team_x', 'summary'])

    def test_choice_keeps_the_file_order_and_refuses_unknown_names(self):
        spec = {'steps': [step(name=n) for n in 'abc'], 'presets': {'p': ['c', 'a']}}
        names = lambda steps=None, preset=None, everything=False, skip=None: [s['name'] for s in rp.choose(spec, steps, preset, everything, skip)]
        self.assertEqual(names(steps='c, a'), ['a', 'c'])
        self.assertEqual(names(preset='p'), ['a', 'c'])
        self.assertEqual(names(everything=True, skip='b'), ['a', 'c'])
        for kw in ({'steps': 'a,z'}, {'everything': True, 'skip': 'z'}, {'steps': 'a', 'preset': 'p'}, {'preset': 'q'}, {}):
            with self.assertRaises(ValueError):
                names(**kw)


class RunTests(unittest.TestCase):
    def test_skip_success_and_failure(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            spec, log = write_spec(root, [step()]), root / 'log.txt'
            write_model_config(root)
            run = lambda s: rp.run_step(root, s, spec, 'v1', log)
            self.assertEqual(run(step())['status'], '건너뜀')
            r = run(step(commands=['platform'], requires=['data/a.parquet', '{validation}']))
            self.assertEqual((r['status'], r['reason']), ('건너뜀', '입력 없음: data/a.parquet, {validation}'))
            self.assertEqual(run(step(commands=['platform']))['status'], '완료')
            r = run(step(commands=['platform', 'no_such_module_x', 'platform']))
            self.assertEqual(r['status'], '실패')
            self.assertIn('no_such_module_x', r['reason'])

    def test_device_is_passed_to_every_command(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            spec = write_spec(root, [step()])
            write_model_config(root)
            (root / 'show_device.py').write_text("import os; print('DEVICE', os.environ['XGB_DEVICE'])", encoding='utf-8')
            for device in ('cuda', 'cpu'):
                self.assertEqual(rp.run_step(root, step(commands=['show_device']), spec, 'v1', root / 'log.txt', device)['status'], '완료')
                self.assertIn(f'DEVICE {device}', (root / 'log.txt').read_text(encoding='utf-8'))

    def test_newest_folder_is_filled_in(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            spec = write_spec(root, [step()])
            for n in ('20260101_v1', '20260202_v1', '20260303_v2'):
                (root / 'outputs/val' / n).mkdir(parents=True)
            write_model_config(root)
            self.assertEqual(rp.fill('x {validation} {out}/a {predict}', rp.context(root, spec, 'v1')),
                             'x outputs/val/20260202_v1 outputs/analysis/v1/a {predict}')

    def test_predictions_of_another_model_or_other_data_are_not_used(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            spec = write_spec(root, [step()])
            write_model_config(root)
            (root / 'models/final').mkdir(parents=True)
            (root / 'data/final').mkdir(parents=True)
            model, table = root / 'models/final/k__a_b.ubj', root / 'data/final/t.parquet'
            model.write_bytes(b'model')
            table.write_bytes(b'table')

            def folder(name, model_hash, table_hash):
                p = root / 'outputs/pred' / name
                p.mkdir(parents=True)
                (p / 'run.json').write_text(json.dumps({'sets': {'a+b': {'model_sha256': model_hash}}, 'inputs_sha256': {'data/final/t.parquet': table_hash}}),
                                            encoding='utf-8')

            right = (rp.sha(model), rp.sha(table))
            folder('20260101', *right)
            folder('20260505', right[0], 'other data')      # 나중 시각의 다른 자료(가짜 자료 시험 등)
            folder('20260606', 'other model', right[1])
            self.assertEqual(rp.context(root, spec, 'v1')['predict'], 'outputs/pred/20260101')
            table.write_bytes(b'new table')
            self.assertIsNone(rp.context(root, spec, 'v1')['predict'])


class PredictionFileTests(unittest.TestCase):
    def test_partial_predictions_are_reported(self):
        """2026-12-02: 2026년이 일부 달만 있으면 predictions_partial.csv가 있다고 적는다(전에는 '없음'으로만 보였음)."""
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / 'predictions_self_test.csv').write_text('a', encoding='utf-8')
            out = rp.prediction_files(folder)
            self.assertEqual(set(out), {'predictions_self_test.csv', 'predictions.csv'})
            self.assertIn('2026년 자료가 있을 때만', out['predictions.csv'])
            (folder / 'predictions_partial.csv').write_text('b', encoding='utf-8')
            out = rp.prediction_files(folder)
            self.assertEqual(out['predictions_partial.csv'], rp.sha(folder / 'predictions_partial.csv'))
            self.assertIn('predictions_partial.csv로 저장', out['predictions.csv'])
            (folder / 'predictions.csv').write_text('c', encoding='utf-8')
            self.assertEqual(rp.prediction_files(folder)['predictions.csv'], rp.sha(folder / 'predictions.csv'))


class TeamTests(unittest.TestCase):
    def test_format(self):
        counts = {m: 600 + i for i, m in enumerate(rp.TEAM_MONTHS)}
        good = pd.DataFrame({'target_month': rp.TEAM_MONTHS, 'model': 'M', 'input_set': 'base', 'n': list(counts.values()),
                             'ic': np.linspace(-.1, .3, 192)})
        late = good.copy()
        late.loc[0, 'target_month'] = '2022-01'
        wide, nan, fewer = good.copy(), good.copy(), good.copy()
        wide.loc[5, 'ic'] = 1.2
        nan.loc[5, 'ic'] = np.inf
        fewer.loc[7, 'n'] -= 1                       # 빈 특징이 있는 행을 지우고 채점한 경우
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'outputs/model_results/x/monthly_ic.csv'
            path.parent.mkdir(parents=True)

            def check(t):
                t.to_csv(path, index=False)
                return rp.team_result(Path(d), 'team_x', counts)

            r = check(good)[0]
            self.assertEqual(r['months'], 192)
            self.assertAlmostEqual(r['mean_ic'], .1)
            two = pd.concat([good, good.assign(model='N')])
            self.assertEqual([x['model'] for x in check(two)], ['M', 'N'])
            for bad in (good.drop(columns='ic'), good.drop(columns='n'), pd.concat([good] * 2), late, good.iloc[:100], good.iloc[:0],
                        wide, nan, fewer, pd.concat([good, good.assign(model='N').iloc[:191]]),
                        good.assign(model=np.nan), good.assign(input_set=np.nan), good.assign(model='  '), good.assign(input_set=''),
                        pd.concat([good, good.assign(model=np.nan)])):                   # 이름 없는 묶음이 조용히 빠지지 않게
                with self.assertRaises(ValueError):
                    check(bad)


class SelectionGuardTests(unittest.TestCase):
    def test_stored_selection_is_not_overwritten_by_another_device(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = root / 'outputs/tuning/v1'
            folder.mkdir(parents=True)
            (folder / 'seeds.json').write_text(json.dumps({'chosen': {'device': 'cpu'}}), encoding='utf-8')
            self.assertEqual(rp.selection_device(root, 'v1'), 'cpu')
            self.assertIsNone(rp.selection_device(root, 'other'))


if __name__ == '__main__':
    unittest.main()
