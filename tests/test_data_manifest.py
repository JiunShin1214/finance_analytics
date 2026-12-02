import tempfile
import unittest
from pathlib import Path

import yaml


class ManifestTests(unittest.TestCase):
    def test_path_rules(self):
        from src.data_manifest import pattern
        self.assertTrue(pattern('data/raw/*__*.csv').match('data/raw/live_2026__isin.csv'))
        self.assertFalse(pattern('data/raw/*__*.csv').match('data/raw/marcap/a__b.csv'))     # *는 폴더 하나 안
        self.assertTrue(pattern('data/interim/_backups/**').match('data/interim/_backups/x/y.parquet'))
        self.assertTrue(pattern('**/.gitkeep').match('data/raw/.gitkeep'))

    def test_rows_for_files_folders_and_unknown(self):
        from src.data_manifest import build
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'config').mkdir()
            (root / 'config/experiment.yaml').write_text('{}', encoding='utf-8')
            (root / 'config/data_sources.yaml').write_text(yaml.safe_dump({
                'exclude': ['**/.gitkeep'],
                'groups': [{'match': ['data/raw/*__*.csv'], 'kind': 'monthly_csv', 'dataset': 'm', 'collected': '2026-09-30'},
                           {'match': ['data/raw/box'], 'kind': 'folder', 'dataset': 'f'}]}, allow_unicode=True), encoding='utf-8')
            raw = root / 'data/raw'
            (raw / 'box/sub').mkdir(parents=True)
            (raw / 'a__ret.csv').write_text('month,000010,000020\n2026-01,0.1,0.2\n2026-03,0.0,0.1\n', encoding='utf-8')
            (raw / 'box/sub/x.json').write_text('{}', encoding='utf-8')
            (raw / 'box/y.json').write_text('[]', encoding='utf-8')
            (raw / '.gitkeep').write_text('', encoding='utf-8')
            (raw / 'other.txt').write_text('?', encoding='utf-8')
            table, unknown = build(root)
        rows = table.set_index('path')
        self.assertEqual(unknown, ['data/raw/other.txt'])
        self.assertEqual(rows.loc['data/raw/a__ret.csv', 'check_result'], '종목 열 2, 빠진 달 1, 중복 달 0')
        self.assertEqual(rows.loc['data/raw/box/', 'files'], 2)                          # 폴더는 한 줄
        self.assertNotIn('data/raw/.gitkeep', rows.index)


if __name__ == '__main__':
    unittest.main()
