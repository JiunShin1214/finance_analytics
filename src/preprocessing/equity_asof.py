"""Stock x base-month equity as-of for B/M: the DataGuide value whose report was public by each month's end (C1).

Input: DataGuide workbooks, the DART filing list (first receipt dates) and the DART observation table (which report a
DataGuide row is, K-GAAP consolidated statements; never an amount, 2026-11-30).
- Every company period has one value (equity_dating.dated_values): the DataGuide amount from its first DART receipt.
  A receipt on or after the month's last trading day counts from the next month (P4). DataGuide amounts corrected
  later are used as they are (2026-11-30: professor, not a leak).
- Month t: among values usable by t, the newest balance sheet month wins (P5, P2 carries the previous period).
  P3: the value expires after the month that holds statement date + 18 months (compared with that base month's last
  trading day).
- No DataGuide value for the month: the row stays empty with a reason (2026-11-30: no DART-only fill).
- Equity <= 0 stays in the table and is not usable for B/M (nonpositive_equity).
Every row carries a value or a reason. Checks stop the run on: a value used before its usable month, a used value past
its expiry, a duplicate stock-month, a row with neither value nor reason.
No network; DART originals are not read here.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
import pandas as pd

from src.preprocessing.equity_dating import (
    OVERRIDES, data_period, last_trading_days, marcap_dates, build as build_dated_equity)
from src.preprocessing.dataguide_extract import sha256
from src.preprocessing.dart_extract import DART_FILINGS, DART_FACTS


OUTPUT = Path("outputs/run_id/EQUITY_ASOF")


INTERIM = Path("data/interim/asof.parquet")


MONTHS = ("2000-01", "2021-11")   # 개발 기준월 범위. 최종(--final)은 src.periods(교수님 CSV 마지막 달의 전달까지)


VALIDITY_MONTHS = 18


COLUMNS = ["stock_code", "base_month", "equity", "tier", "statement_month", "statement_date", "source", "rcept_no", "rcept_dt",
           "available_month", "expiry_date", "equity_age_months", "market_cap_present", "usable", "reason"]


def expiry_date(statement_month: str) -> pd.Timestamp:
    """P3: statement date + 18 months, through the end of that month."""
    return (pd.Period(statement_month, "M") + VALIDITY_MONTHS).to_timestamp(how="end").normalize()


def build_asof(values: pd.DataFrame, stocks: list[str], months: list[str], last_days: pd.Series) -> pd.DataFrame:
    """As-of from the dated values (one per stock and balance sheet month); rows without a value carry the reason."""
    by_stock = {c: g.sort_values(["available_month", "month"]).to_dict("records") for c, g in values.groupby("stock_code")}
    last = {str(k): v for k, v in last_days.items()}
    rows = []
    for code in stocks:
        items = by_stock.get(code)
        newest, i = None, 0  # the newest balance sheet month usable so far
        for t in months:
            row = dict(stock_code=code, base_month=t)
            if items is None:
                rows.append({**row, "reason": "no_dataguide_value"})
                continue
            while i < len(items) and items[i]["available_month"] <= t:
                if newest is None or items[i]["month"] > newest["month"]:
                    newest = items[i]
                i += 1
            if newest is None:
                rows.append({**row, "reason": "before_first_public_value"})
                continue
            period = newest["month"]
            expiry = expiry_date(period)
            end = pd.Period(period, "M").to_timestamp(how="end").normalize()
            row.update(equity=newest["equity"], tier=newest["tier"], statement_month=period,
                       statement_date=end.strftime("%Y-%m-%d"), source=newest["source"], rcept_no=newest["rcept_no"],
                       rcept_dt=newest["rcept_dt"], available_month=newest["available_month"],
                       expiry_date=expiry.strftime("%Y-%m-%d"),
                       equity_age_months=(pd.Period(t, "M") - pd.Period(period, "M")).n)
            if last.get(t, pd.Period(t, "M").to_timestamp(how="end")) > expiry:
                row = {k: row[k] for k in ("stock_code", "base_month")} | {"reason": "expired_18m", "statement_month": period}
            rows.append(row)
    return pd.DataFrame(rows)


def build(root: Path, *, final: bool = False, dated=None) -> tuple[pd.DataFrame, dict]:
    """final=True: 최종 표(전체 기간, src.periods). 기본은 개발 기준월 MONTHS.
    dated: 이미 만든 equity_dating.build(root, include_test=final) 결과(실행 파일이 시점 붙이기를 한 번만 하려고 넘김)."""
    from src import periods
    config, period = data_period(root, final)
    months_range = (MONTHS[0], period.last_base_month)
    if not final and months_range != MONTHS:
        raise ValueError("development_months_mismatch")
    _, values, _, dating_meta = dated if dated is not None else build_dated_equity(root, include_test=final)
    stocks = []
    for p in periods.panel_csv(config, period, "company_name"):
        with (root / p).open(encoding="utf-8-sig", newline="") as stream:
            stocks += [c for c in next(csv.reader(stream))[1:] if c not in stocks]
    months = pd.period_range(*months_range, freq="M").astype(str).tolist()
    last_days = last_trading_days(marcap_dates(root, period))
    table = build_asof(values, stocks, months, last_days)
    caps = []
    for p in periods.panel_csv(config, period, "raw_month_end_market_cap"):
        wide = pd.read_csv(root / p, dtype=str, encoding="utf-8-sig")
        wide = wide.set_index(wide.columns[0]).apply(pd.to_numeric, errors="coerce")
        wide.index = pd.to_datetime(wide.index).to_period("M").astype(str)
        caps.append(wide)
    cap = pd.concat(caps).stack()
    present = set(cap[cap > 0].index)
    table["market_cap_present"] = [(t, c) in present for c, t in zip(table.stock_code, table.base_month)]
    table["usable"] = table.equity.notna() & table.equity.gt(0)
    table.loc[table.equity.notna() & ~table.usable, "reason"] = "nonpositive_equity"
    table = table.reindex(columns=COLUMNS)
    checks = run_checks(table, last_days)
    meta = summarize(root, table, checks)
    meta["months"] = list(months_range)
    meta["dating"] = dating_meta
    return table, meta


def run_checks(table: pd.DataFrame, last_days: pd.Series) -> dict:
    used = table[table.equity.notna()]
    last = {str(k): v for k, v in last_days.items()}
    future = int((used.available_month > used.base_month).sum())
    expired = int(sum(last.get(t, pd.Timestamp.max) > pd.Timestamp(e) for t, e in zip(used.base_month, used.expiry_date)))
    statement_after = int((used.statement_month > used.base_month).sum())
    duplicate = int(table.duplicated(["stock_code", "base_month"]).sum())
    empty = int((table.equity.isna() & table.reason.isna()).sum())
    checks = {"value_before_usable_month": future, "value_past_expiry": expired, "statement_after_base_month": statement_after,
              "duplicate_stock_month": duplicate, "row_without_value_or_reason": empty}
    if any(checks.values()):
        raise ValueError("asof_checks_failed:" + json.dumps(checks))
    return checks


def summarize(root: Path, table: pd.DataFrame, checks: dict) -> dict:
    cap = table[table.market_cap_present]
    year = table.base_month.str[:4]
    by_year = pd.DataFrame({"rows": table.groupby(year).size(), "usable": table.groupby(year).usable.mean().round(4),
                            "cap_rows": cap.groupby(cap.base_month.str[:4]).size(),
                            "cap_usable": cap.groupby(cap.base_month.str[:4]).usable.mean().round(4)})
    inputs = {p.as_posix(): sha256(root / p) for p in (DART_FILINGS, DART_FACTS, OVERRIDES)}
    return {"inputs_sha256": inputs, "months": list(MONTHS), "rows": len(table),
            "stocks": int(table.stock_code.nunique()), "usable": int(table.usable.sum()),
            "usable_share": round(float(table.usable.mean()), 4),
            "market_cap_rows": len(cap), "market_cap_usable": int(cap.usable.sum()),
            "market_cap_usable_share": round(float(cap.usable.mean()), 4),
            "source": table.source.value_counts().to_dict(), "tier": table.tier.value_counts().to_dict(),
            "reason": table.reason.value_counts().to_dict(),
            "reason_with_market_cap": cap.reason.value_counts().to_dict(),
            "checks": checks,
            "by_year": by_year.reset_index(names="year").to_dict("records"),
            "content_hash": str(int(pd.util.hash_pandas_object(table, index=False).sum())), "rules": __doc__}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--execute", action="store_true", help="Write outputs/run_id/EQUITY_ASOF/<stamp>/ and data/interim/asof.parquet")
    parser.add_argument("--final", action="store_true", help="전체 기간(src.periods) 최종 표 -> DATA_PERIOD.final_dir/asof.parquet만 쓴다")
    args = parser.parse_args()
    root = Path.cwd().resolve()
    table, meta = build(root, final=args.final)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("rules", "by_year", "inputs_sha256")}, ensure_ascii=False, indent=2))
    print(pd.DataFrame(meta["by_year"]).to_string(index=False))
    if not args.execute:
        print("DRY-RUN: nothing written.")
        return
    if args.final:
        from src import periods
        target = root / periods.table_path(data_period(root, True)[0], "asof", final=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(target, index=False)
        print("saved:", target.relative_to(root).as_posix())
        return
    out = root / OUTPUT / datetime.now().strftime("%Y%m%dT%H%M%S")
    out.mkdir(parents=True)
    table.to_parquet(out / "asof.parquet", index=False)
    (out / "run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (root / INTERIM).parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(root / INTERIM, index=False)
    print("saved:", out.relative_to(root).as_posix(), "and", INTERIM.as_posix())


if __name__ == "__main__":
    main()
