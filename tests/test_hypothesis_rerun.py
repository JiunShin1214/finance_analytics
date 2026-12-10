"""가설 검정 단계를 저장된 결과가 있는 폴더에서 다시 실행할 때(2026-12-10): 비교 규칙과 일부 파일만 있을 때 멈추는지."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.evaluation import hypothesis_tests_debt as htd


class HypothesisRerunTests(unittest.TestCase):
    def test_differences_ignore_last_digit_noise_and_report_real_changes(self):
        saved = {'H1': {'est': 0.01, 'T': 245.0, 'stat': 'IC', 'months': ['2001-01', '2021-11']}}
        self.assertEqual(htd.differences(saved, {'H1': {'est': 0.01 * (1 + 1e-12), 'T': 245, 'stat': 'IC',
                                                         'months': ['2001-01', '2021-11']}}), [])
        diffs = htd.differences(saved, {'H1': {'est': 0.011, 'T': 245.0, 'stat': 'IC', 'months': ['2001-01'], 'new': 1}})
        self.assertEqual(diffs, ['/H1/new: 한쪽에만 있음', '/H1/est: 0.01 -> 0.011', '/H1/months: 길이 2 -> 1'])

    def test_saved_files_are_compared_not_rewritten(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'hypothesis_debt'; out.mkdir()
            official = Path(d) / 'hypothesis.json'
            old, new = {'H1': {'est': 0.01}}, {'H1': {'est': 0.01}, 'H2': {'est': 0.02}}
            audit = {'valid_months': 3, 'missing_months_between_endpoints': [], 'inputs_sha256': {'a': 'x'}}
            j = pd.DataFrame({'b': [0.1, 0.2, 0.3], 'z': [1.0, 2.0, 3.0]}, index=pd.Index(['2001-01', '2001-02', '2001-03'], name='base_month'))
            official.write_text(json.dumps(new), encoding='utf-8')
            for name, value in (('original_tests', old), ('debt_tests', new), ('audit', {**audit, 'inputs_sha256': {'a': 'other'}})):
                (out / f'{name}.json').write_text(json.dumps(value), encoding='utf-8')
            j.to_csv(out / 'h2_monthly_test.csv', index_label='base_month')
            self.assertEqual(htd.compare_saved(official, out, old, new, audit, j), [])   # 입력 해시만 다르면 같음
            j.loc['2001-02', 'b'] = 0.25
            self.assertEqual(htd.compare_saved(official, out, old, {'H1': {'est': 0.01}, 'H2': {'est': 0.03}}, audit, j),
                             ['hypothesis.json/H2/est: 0.02 -> 0.03', 'debt_tests/H2/est: 0.02 -> 0.03', 'h2_monthly_test.csv: 월 또는 값이 다름'])

    def test_incomplete_saved_result_stops_before_any_computation(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); (root / 'outputs/analysis/final').mkdir(parents=True)
            (root / 'outputs/analysis/final/hypothesis.json').write_text('{}', encoding='utf-8')   # 결과 폴더 없이 공식 파일만
            with patch.object(htd.original, 'ROOT', root), patch.object(htd.original, 'run', side_effect=AssertionError('계산함')), \
                    patch('sys.argv', ['htd', 'outputs/analysis/final/hypothesis.json']):
                with self.assertRaises(FileExistsError):
                    htd.main()


if __name__ == '__main__':
    unittest.main()
