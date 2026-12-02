"""src/final_build.compare: 과거 값 자동 확인이 허용 목록 밖의 값 변화를 잡는지(7-4 ⑦)."""
import unittest

import numpy as np
import pandas as pd

from src.final_build import compare, violations, without_blank_month

RULES = [
    {"name": "elig", "only": "missing_to_false", "tables": {"t": ["eligible"]}},
    {"name": "q", "base_month": "2021-11", "stocks": ["000020"], "tables": {"t": ["bm"]}},
]


def table():
    return pd.DataFrame({"stock_id": ["000010", "000020", "000010", "000020"],
                         "base_month": ["2021-10", "2021-10", "2021-11", "2021-11"],
                         "eligible": pd.array([True, pd.NA, True, True], dtype="boolean"),
                         "bm": [0.5, 0.6, 0.7, 0.8], "bm_exclusion_reason": ["", "", "", ""]})


class CompareTests(unittest.TestCase):
    def test_identical_and_longer_new_table_pass(self):
        old = table()
        new = pd.concat([old, old.assign(base_month="2021-12")], ignore_index=True)   # 새 기간은 비교 밖
        r = compare("t", old, new, RULES)
        self.assertEqual((r["violations"], r["allowed"]), ({}, {}))

    def test_listed_exceptions_allowed(self):
        new = table()
        new.loc[1, "eligible"] = False                 # 비어 있던 칸 → False
        new.loc[3, "bm"] = 0.81                        # 2021-11·000020만 허용
        new.loc[0, "bm_exclusion_reason"] = "x"        # 설명 열
        r = compare("t", table(), new, RULES)
        self.assertEqual(r["violations"], {})
        self.assertEqual(r["allowed"], {"eligible": 1, "bm": 1})
        self.assertEqual(r["description_changes"], {"bm_exclusion_reason": 1})

    def test_value_changes_outside_list_stop(self):
        new = table()
        new.loc[0, "eligible"] = False                 # True → False 뒤집힘은 허용 안 함
        new.loc[2, "bm"] = 0.71                        # 다른 종목의 2021-11
        new.loc[1, "bm"] = np.nan                      # 값이 사라짐
        r = compare("t", table(), new, RULES)
        self.assertEqual(r["violations"], {"eligible": 1, "bm": 2})
        self.assertEqual(len(violations({"t": {"vs_development": r}})), 2)

    def test_last_digit_differences_are_recorded_not_violations(self):
        old = pd.DataFrame({'stock_id': ['000010', '000020'], 'base_month': ['2020-01', '2020-01'], 'x': [0.1, 2.0e12], 'z': [0.0, 1.0]})
        new = old.assign(x=old.x * (1 + 1e-14), z=[1e-18, 1.0])
        r = compare('h1', old, new, [])
        self.assertEqual((r['violations'], r['rounding']), ({}, {'x': 2, 'z': 1}))
        self.assertEqual(compare('h1', old, old.assign(x=old.x * (1 + 1e-6)), [])['violations'], {'x': 2})

    def test_month_left_blank_for_prediction_may_be_filled_later(self):
        old = pd.DataFrame({"stock_id": ["000010"] * 2, "month": ["2026-02", "2026-03"], "return": [0.1, np.nan], "market_cap": [1.0, np.nan]})
        new = old.assign(**{"return": [0.1, 0.2], "market_cap": [1.0, 2.0]})
        self.assertEqual(compare("panel", without_blank_month(old), new, [])["violations"], {})
        self.assertEqual(len(without_blank_month(new)), 2)                          # 값이 있는 마지막 달은 그대로 비교
        new.loc[0, "return"] = 0.3
        self.assertEqual(compare("panel", without_blank_month(old), new, [])["violations"], {"return": 1})

    def test_missing_rows_stop(self):
        r = compare("t", table(), table().iloc[:3], RULES)
        self.assertIn("<keys>", r["violations"])


class PreflightTests(unittest.TestCase):
    """2026-12-02: 기준월까지 코스피 지수·EPU가 없으면 오래 걸리는 단계 전에 어느 달이 없는지 알리고 멈춘다."""

    def run_preflight(self, kospi_last: str, epu_last: str):
        import tempfile
        from pathlib import Path
        from unittest import mock
        from src import periods
        from src.final_build import preflight
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "data/raw/external_data"
            folder.mkdir(parents=True)
            months = pd.period_range("2000-02", kospi_last, freq="M")
            (folder / "코스피_지수_20270101000000.csv").write_text(
                "구분," + ",".join(m.strftime("%Y.%m") for m in months) + "\n연월말," + ",".join("1000" for _ in months) + "\n",
                encoding="utf-8-sig")
            config = {"BASE_FEATURES": {"base_months": ["2000-01", "2021-11"],
                                        "inputs": {"kospi_index_csv": "data/raw/external_data/코스피_지수_*.csv"}},
                      "H4": {"base_months": ["2000-02", "2021-11"], "epu_xlsx": "data/raw/external_data/Korea_Overall_EPU.xlsx",
                             "epu_lag_months": 0}}
            epu = pd.DataFrame({"base_month": pd.period_range("2000-01", epu_last, freq="M").astype(str)})
            with mock.patch("src.features.h4.load_epu", return_value=epu):
                preflight(root, config, periods.Period(True, "2000-06", ("x",)))     # 기준월 끝 2000-05

    def test_stops_on_missing_months_and_passes_when_complete(self):
        with self.assertRaisesRegex(ValueError, r"kospi_index_months_missing:.*\['2000-05'\]"):
            self.run_preflight("2000-04", "2000-05")
        with self.assertRaisesRegex(ValueError, r"epu_months_missing:\['2000-05'\]"):
            self.run_preflight("2000-05", "2000-04")
        self.run_preflight("2000-05", "2000-05")


if __name__ == "__main__":
    unittest.main()
