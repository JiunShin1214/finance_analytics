"""Check the archived IC contract without model fitting or development data."""
import unittest
import numpy as np
from pathlib import Path

from src.h2.evaluation import team_replay as p


class TestH2TeamReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        archive = Path(__file__).resolve().parents[1] / p.ARCHIVE
        cls.audit, cls.tables = p.read_archive(archive)
        cls.counts = cls.tables['monthly_rankic'].groupby('target_month').n.first()

    def test_historical_archive(self):
        s, k = p.validate_archive(self.tables, self.counts)
        self.assertEqual(len(s), 255)
        self.assertEqual(len(k), 8)
        self.assertEqual(int(s.hac6_p.lt(.05).sum()), 12)
        self.assertEqual(int(s.holm_p.lt(.05).sum()), 0)
        self.assertEqual(int(s.bh_p.lt(.05).sum()), 0)

    def test_reject_count_drift(self):
        wrong = self.counts.copy()
        wrong.iloc[0] += 1
        with self.assertRaisesRegex(ValueError, 'Subset n differs'):
            p.validate_archive(self.tables, wrong)

    def test_reject_missing_month(self):
        wrong = dict(self.tables)
        wrong['monthly_rankic'] = wrong['monthly_rankic'].iloc[1:]
        with self.assertRaisesRegex(ValueError, 'Subset grid mismatch'):
            p.validate_archive(wrong, self.counts)


class TestNativeScoreIdentity(unittest.TestCase):
    def test_xgb_csv_decimal_same_native_value(self):
        native = np.float32(1.2345678)
        saved = float(str(native))
        exante = float(native)
        self.assertGreater(abs(saved - exante), 1e-8)
        self.assertEqual(p.check_active_baseline([saved], [exante], 'xgb_rankreg'),
                         abs(saved - exante))

    def test_xgb_reject_one_ulp(self):
        native = np.float32(1.2345678)
        adjacent = np.nextafter(native, np.float32(np.inf))
        with self.assertRaisesRegex(ValueError, 'genuine native float32 mismatches'):
            p.check_active_baseline([float(native)], [float(adjacent)], 'xgb_rankreg')

    def test_xgb_reject_non_native_reference(self):
        native = float(np.float32(1.2345678))
        with self.assertRaisesRegex(ValueError, 'not native float32'):
            p.check_active_baseline([native], [native + 1e-10], 'xgb_pairwise')

    def test_reject_nonfinite(self):
        with self.assertRaisesRegex(ValueError, 'nonfinite scores'):
            p.check_active_baseline([np.nan], [0.0], 'xgb_rankreg')

    def test_lgb_tolerance_unchanged(self):
        p.check_active_baseline([1.0], [1.0 + 1e-9], 'lgb_rankreg')
        with self.assertRaisesRegex(ValueError, 'numeric mismatch'):
            p.check_active_baseline([1.0], [1.0 + 1e-7], 'lgb_rankreg')


if __name__ == '__main__':
    unittest.main()
