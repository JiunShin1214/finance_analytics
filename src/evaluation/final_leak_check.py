"""누수 점검(모형을 고르거나 바꾸지 않는다). 점검마다 따로 실행한다.

labels     정답 섞기·한 달 늦추기(약 57분). 최종 설정(config FINAL_MODEL)으로 16 Fold를 다시 학습한다.
           - 기준: 원래 입력·원래 정답(저장된 검증 결과와 같아야 한다)
           - 한 달 늦추기: 모든 입력을 한 달 전 값으로 바꿔 같은 목표(t+1) 예측. 미래 정보가 섞였다면 IC가 크게 무너진다
           - 정답 섞기: 같은 달 안에서 다음 달 수익률을 종목끼리 섞어(seed 0) 학습, 원래 수익률로 평가. IC가 0 근처여야 정상
procedure  학습·검증·테스트의 분리(약 25분). 하나라도 어긋나면 종료 코드 1
           A Fold 경계: 학습 목표월 < 내부 검증 < 바깥 검증, 겹침 없음, 목표월 = 기준월 + 1
           B 정답(y)을 바꾸고 일부를 지워도 모든 입력 열이 같음(학습용·최종)
           C 바깥 검증 연도와 그 뒤의 정답을 바꿔 다시 학습해도 그 Fold의 예측·감쇠계수가 같음(Fold 1·8·16)
           D 2022년 이후 정답을 바꿔 다시 학습해도 최종 모델 해시가 저장 모델과 같음
annual     재무의 시작일(약 8분): 기준월마다 실제로 고른 사업보고서의 결산월·공시월·접수일을 모두 검사한다(코드가 아니라 결과를 검사).
           아직 끝나지 않았거나 공시되지 않은 결산을 쓰는 행이 있으면 종료 코드 1
truncation 이후 자료 차단(기준월 하나에 약 40분, 임시 1GB): 기준월 t 뒤의 자료를 지운 복사본으로 최종 표 10개를 다시 만들어 t까지의 값을
           data/final과 비교한다. 값 열이 하나라도 다르면 종료 코드 1. 아직 상장하지 않은 종목의 적격 표시(False 대신 빈칸)와 설명 열은 세기만 한다.
           지우는 것: 교수님 CSV, marcap(달력만 남김), DART 공시, KRX 상장·폐지, 코스피 지수, EPU(상수 100), DataGuide의 회계 기간.
           지울 수 없는 것: DataGuide가 나중에 고쳐 넣은 과거 금액(교수님 확인: 누수 아님). 작업 폴더의 코드 복사본만 고친다.

실행: python -m src.evaluation.final_leak_check labels <분석 폴더> [--folds 1,2] [--only base,lag,shuffle] [--seeds 0]
      python -m src.evaluation.final_leak_check procedure <분석 폴더> <검증 결과 폴더>
      python -m src.evaluation.final_leak_check annual <분석 폴더>
      python -m src.evaluation.final_leak_check truncation <분석 폴더> 2019-06 2023-06 2024-09
결과: <분석 폴더>/leak_check.json(labels), procedure_check.json, annual_check.json, truncation.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src import final_predict as fp
from src.evaluation import base_model_runs as bmr
from src.evaluation import final_validation as fv
from src.evaluation import model_test as mt
from src.features.h3 import compute_h3_sigma_grid
from src.final_build import TABLES, compare
from src.preprocessing import panel as panel_mod

ROOT = Path(__file__).resolve().parents[2]
SET, KIND = fv.final_input_set(fv.load_config()), "xgb_pairwise"


def save(path: Path, body) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


# ---------------------------------------------------------------- labels

def variants(prep: dict, seed: int = 0) -> dict:
    D = prep["data"]
    X = [c for c in D.columns if c.startswith("x_")]
    prev = D[["stock_id", "target_month", *X]].copy()
    prev["target_month"] = (pd.PeriodIndex(prev.target_month, freq="M") + 1).astype(str)
    lag = D.drop(columns=X).merge(prev, on=["stock_id", "target_month"], how="left")
    lag[X] = lag[X].fillna(lag.groupby("target_month")[X].transform("mean")).fillna(0.0)
    assert len(lag) == len(D) and (lag.stock_id.to_numpy() == D.stock_id.to_numpy()).all()
    rng = np.random.default_rng(seed)
    shuf = D.copy()
    obs = shuf.y.notna()
    shuf.loc[obs, "y"] = shuf[obs].groupby("target_month").y.transform(lambda s: rng.permutation(s.to_numpy()))
    for name, arr in mt.monthly_target_transforms(shuf.y, shuf.train.to_numpy(), shuf.target_month).items():
        shuf["t_" + name] = arr
    return {"base": prep, "lag": {**prep, "data": lag}, ("shuffle" if seed == 0 else f"shuffle_s{seed}"): {**prep, "data": shuf}}


def labels(args: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="final_leak_check labels")
    ap.add_argument("out")
    ap.add_argument("--folds", default=None)
    ap.add_argument("--only", default="base,lag,shuffle")
    ap.add_argument("--seeds", default="0", help="정답 섞기 시드(쉼표). 0이 아닌 시드는 shuffle_s<n>")
    a = ap.parse_args(args)
    config = fv.load_config()
    run = bmr.main_run_spec(fv.final_config(config))
    n = int(run["trees"])
    mt.boosting.MAX_TREES = n
    panel = pd.read_parquet(ROOT / config["PATHS"]["panel"], columns=["stock_id", "month", "return", "eligible"])
    elig = pd.read_parquet(ROOT / config["PATHS"]["eligibility"])
    prep = bmr.prepare(ROOT, config, "boosting", input_transform="rank", h3_grid=compute_h3_sigma_grid(panel, elig))
    del panel, elig
    cols = bmr.input_sets("boosting")[SET]
    target, loss = run["kinds"][KIND]
    setting = [(KIND, target, loss, int(run["depth"]), float(run["learning_rate"]))]
    ov = fv.overrides(config)
    folds = None
    if a.folds:
        keep = {int(x) for x in a.folds.split(",")}
        folds = [f for f in mt.plan_folds(config["MODEL_GRID"]) if f["fold"] in keep]
    y_true = prep["data"].set_index(["stock_id", "target_month"]).y
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "leak_check.json"
    res = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    todo = {}
    for sd in (int(x) for x in a.seeds.split(",")):
        for name, p in variants(prep, sd).items():
            if name in a.only.split(",") or (name.startswith("shuffle_s") and "shuffle" in a.only.split(",")):
                todo.setdefault(name, p)
    for name, p in todo.items():
        t0 = time.perf_counter()
        r = mt.run_boosting(p, config, KIND, phase="basefeat", settings=setting, sets={SET: cols}, overrides=ov,
                            fixed_trees=[n], folds=folds)
        vk = r["val_keys"]
        y = y_true.reindex(pd.MultiIndex.from_frame(vk[["stock_id", "target_month"]])).to_numpy()
        key = [k for k in r["predictions"] if k.endswith(f"_t{n}")][0]
        ic = mt.monthly_ic(vk.target_month.to_numpy(), r["predictions"][key], y).ic
        res[name] = {"mean_ic": float(ic.mean()), "icir": float(ic.mean() / ic.std(ddof=1)), "months": int(ic.notna().sum()),
                     "seconds": round(time.perf_counter() - t0), "folds": a.folds or "all"}
        print(name, res[name], flush=True)
        path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


# ---------------------------------------------------------------- procedure

def procedure(args: list[str]) -> int:
    OUT, VALIDATION = Path(args[0]) / 'procedure_check.json', Path(args[1])
    config = fv.load_config(ROOT)
    SET = fv.final_input_set(config)
    run = bmr.main_run_spec(fv.final_config(config))
    n = int(run['trees'])
    mt.boosting.MAX_TREES = n
    target, loss = run['kinds']['xgb_pairwise']
    out = {}

    def say(k, v):
        out[k] = v
        print(k, json.dumps(v, ensure_ascii=False, default=str), flush=True)

    def scramble(d: pd.DataFrame, rows: np.ndarray, seed: int) -> pd.DataFrame:
        """rows의 정답을 무관한 난수로 바꾸고 목표값 변환을 다시 만든다(빈 정답은 그대로)."""
        d = d.copy()
        hit = rows & d.y.notna().to_numpy()
        d.loc[hit, 'y'] = np.random.default_rng(seed).normal(0, .2, int(hit.sum())).clip(-.9)
        for name, arr in mt.monthly_target_transforms(d.y, d.train.to_numpy(), d.target_month).items():
            d['t_' + name] = arr
        return d

    def prepare_dev():
        p = pd.read_parquet(ROOT / config['PATHS']['panel'], columns=['stock_id', 'month', 'return', 'eligible'])
        e = pd.read_parquet(ROOT / config['PATHS']['eligibility'])
        return bmr.prepare(ROOT, config, 'boosting', input_transform='rank', h3_grid=compute_h3_sigma_grid(p, e), log=lambda m: None), p

    prep, panel = prepare_dev()
    D = prep['data']

    # A
    folds = mt.plan_folds(config['MODEL_GRID'])
    bad = []
    for f in folds:
        r = {k: np.asarray(v) for k, v in mt.fold_rows(prep, f).items()}
        m = {k: D.target_month[v] for k, v in r.items()}
        if not (m['fit'].max() < m['inner'].min() and m['inner'].max() < m['out'].min()) or (r['fit'] & r['inner']).any() \
                or (r['inner'] & r['out']).any() or (r['fit'] & r['out']).any():
            bad.append(f['fold'])
    nxt = (pd.PeriodIndex(D.base_month, freq='M') + 1).astype(str)
    say('A_fold_boundaries', {'folds': len(folds), 'violations': bad, 'target_is_base_plus_1': bool((nxt == D.target_month).all()),
                              'first': folds[0], 'last': folds[-1], 'data_target_months': [D.target_month.min(), D.target_month.max()]})

    # B
    orig = panel_mod.join_training_targets

    def altered(features, returns):
        o = orig(features, returns)
        rng = np.random.default_rng(7)
        o['y'] = np.where(rng.random(len(o)) < .3, np.nan, np.where(o.y.notna(), rng.normal(0, .2, len(o)).clip(-.9), np.nan))
        return o

    def same_inputs(a, b):
        xs = [c for c in a.columns if c.startswith('x_')]
        return {'columns': len(xs), 'differ': [c for c in xs if not np.array_equal(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True)]}

    fin, period, _ = fp.prepare(ROOT, config, log=lambda m: None)
    panel_mod.join_training_targets = altered
    try:
        b_dev = same_inputs(D, prepare_dev()[0]['data'])
        b_fin = same_inputs(fin['data'], fp.prepare(ROOT, config, log=lambda m: None)[0]['data'])
    finally:
        panel_mod.join_training_targets = orig
    say('B_inputs_ignore_target', {'development': b_dev, 'final': b_fin})

    # C
    ov = fv.overrides(config)
    setting = [('xgb_pairwise', target, loss, int(run['depth']), float(run['learning_rate']))]
    cols = bmr.input_sets('boosting')[SET]

    def fit_fold(p, f):
        res = bmr.only_fixed(mt.run_boosting(p, config, 'xgb_pairwise', phase='basefeat', settings=setting, sets={SET: cols}, folds=[f],
                                             overrides=ov, fixed_trees=[n], keep_models=True,
                                             log=lambda m: None), n)
        (_, pred), = res['predictions'].items()
        return pred, res['selections'].iloc[0].h3_label, res['models'][0]['raw']

    saved = pd.read_parquet(VALIDATION / 'validation_predictions.parquet')
    col = [c for c in saved.columns if f'|{SET}|' in c][0]
    c_res = []
    for f in (folds[0], folds[7], folds[15]):
        ref, _, _ = fit_fold(prep, f)        # 기준은 지금 환경에서 새로 학습한 예측(저장된 예측과의 차이는 따로 적는다)
        saved_gap = float(np.abs(saved[saved.fold.eq(f['fold'])][col].to_numpy() - ref).max())
        d2 = scramble(D, (D.year >= f['valid_year']).to_numpy(), 11)
        pred, lab, _ = fit_fold({**prep, 'data': d2}, f)
        d3 = scramble(D, (D.year == f['inner_valid_year']).to_numpy(), 12)   # 대조: 내부 검증 정답을 바꾸면 달라질 수 있음(시험이 살아 있는지)
        d4 = scramble(D, (D.year <= f['train_years'][1]).to_numpy(), 13)     # 대조: 학습 정답을 바꾸면 반드시 달라져야 함
        p3, l3, _ = fit_fold({**prep, 'data': d3}, f)
        p4, _, _ = fit_fold({**prep, 'data': d4}, f)
        c_res.append({'fold': f['fold'], 'valid_year': f['valid_year'], 'h3': lab, 'gap_to_saved_predictions': saved_gap, 'max_gap_outer_scrambled': float(np.abs(pred - ref).max()),
                      'control_inner_scrambled_h3': l3, 'control_inner_gap': float(np.abs(p3 - ref).max()),
                      'control_train_gap': float(np.abs(p4 - ref).max())})
        print(c_res[-1], flush=True)
    say('C_outer_targets_ignored', c_res)

    # D
    F = fin['data']
    t = fp.train({**fin, 'data': scramble(F, (F.year >= 2022).to_numpy(), 21)}, config, SET, log=lambda m: None)
    got = hashlib.sha256(t['model']['raw']).hexdigest()
    same = hashlib.sha256(fp.train(fin, config, SET, log=lambda m: None)['model']['raw']).hexdigest()     # 정답을 바꾸지 않고 지금 환경에서 학습
    meta = json.loads((ROOT / fp.model_paths(config['FINAL_MODEL']['kind'], SET)[1]).read_text(encoding='utf-8'))
    say('D_final_model_ignores_test_targets', {'same_hash': got == same, 'hash': got[:12], 'same_as_saved_model': got == meta['model_sha256'],
                                               'fit_target_months': t['fit_target_months'], 'rows_after_2022_scrambled':
                                               int((F.year.ge(2022) & F.y.notna()).sum())})

    # E
    last = {}
    for k in ('panel', 'eligibility', 'h1_components', 'h3', 'base_features', 'h4'):
        x = pd.read_parquet(ROOT / config['PATHS'][k])
        c = 'base_month' if 'base_month' in x else 'month'
        last[k] = str(x[c].max())
    say('E_periods', {'development_tables_last_month': last, 'FINAL_TEST_ENABLED': config['FINAL_TEST_ENABLED'],
                      'final_model_train_years': meta['train_target_years'], 'inner_valid_year': meta['inner_valid_year']})
    save(OUT, out)
    bad = [k for k, ok in {
        'A': not out['A_fold_boundaries']['violations'] and out['A_fold_boundaries']['target_is_base_plus_1'],
        'B': not out['B_inputs_ignore_target']['development']['differ'] and not out['B_inputs_ignore_target']['final']['differ'],
        'C': all(x['max_gap_outer_scrambled'] == 0 and x['control_train_gap'] > 0 for x in c_res),
        'D': out['D_final_model_ignores_test_targets']['same_hash']}.items() if not ok]
    print('위반:', bad or '없음')
    return int(bool(bad))


# ---------------------------------------------------------------- annual

def annual(args: list[str]) -> int:
    from src import periods
    from src.features import base
    root = ROOT
    config = yaml.safe_load((root / 'config/experiment.yaml').read_text(encoding='utf-8'))
    period = periods.resolve(config, root, final=True)
    stmts = base.annual_statements(root, include_test=True)
    flows = base.annual_flows(root, config['BASE_FEATURES'], include_test=True)
    td = pd.read_parquet(root / 'data/final/trading_days.parquet')
    last_days = pd.to_datetime(td.set_index('month').last_trading_day)
    months = pd.period_range('2000-12', period.last_base_month, freq='M').astype(str).tolist()
    fin, _ = base.financial_flags(root, config['BASE_FEATURES'], include_test=True)
    acc = base.accounting_asof(stmts, flows, months, last_days, fin)
    used = acc[acc.acc_reason.isna()].copy()
    key = stmts[['stock_code', 'month', 'available_month', 'rcept_dt']].rename(columns={'stock_code': 'stock_id', 'month': 'statement_month'})
    used = used.merge(key.drop_duplicates(['stock_id', 'statement_month']), on=['stock_id', 'statement_month'], how='left')
    ltd = used.base_month.map(lambda m: last_days[m])
    r = {
        'rows': int(len(used)),
        '결산월이 기준월 뒤': int((used.statement_month > used.base_month).sum()),
        '공시월이 기준월 뒤': int((used.available_month > used.base_month).sum()),
        '접수일이 기준월 마지막 거래일 당일이거나 뒤': int((pd.to_datetime(used.rcept_dt.astype(str)) >= ltd).sum()),
        '12월 결산인데 같은 해 결산을 1~11월에 씀': int((used.statement_month.str[5:].eq('12') & used.statement_month.str[:4].eq(used.base_month.str[:4])
                                                            & used.base_month.str[5:].lt('12')).sum()),
        '결산 뒤 경과 개월 최소/중앙값': [int((pd.PeriodIndex(used.base_month, freq='M').asi8 - pd.PeriodIndex(used.statement_month, freq='M').asi8).min()),
                                             float(np.median(pd.PeriodIndex(used.base_month, freq='M').asi8 - pd.PeriodIndex(used.statement_month, freq='M').asi8))],
    }
    print(json.dumps(r, ensure_ascii=False, indent=1))
    for m in ('2019-01', '2019-03', '2019-04', '2019-06', '2019-12', '2023-03', '2023-04'):
        s = used[used.base_month.eq(m)]
        print(m, len(s), '쓴 결산월', s.statement_month.value_counts().head(3).to_dict())
    save(Path(args[0]) / 'annual_check.json', r)
    return int(any(v for k, v in r.items() if isinstance(v, int) and k != 'rows'))   # 하나라도 있으면 실패


# ---------------------------------------------------------------- truncation

TABLE_FILES = {"panel": "panel.parquet", "eligibility": "eligibility.parquet", "trading_days": "trading_days.parquet",
               "asof": "asof.parquet", "h1_components": "h1_components.parquet", "mom": "mom.parquet", "h1": "h1.parquet",
               "h3": "h3.parquet", "base_features": "base_features.parquet", "h4": "h4_epu_current.parquet"}
CUT_RULES = [{"name": "eligibility_unknown_to_false", "only": "missing_to_false", "tables": {t: ["eligible"] for t in TABLES}}]


def copy_project(work: Path):
    """코드·설정·DataGuide를 작업 폴더에 복사(계산이 DART 원문을 열지 않으므로 원문은 복사하지 않는다)."""
    for d in ("src", "config"):
        shutil.copytree(ROOT / d, work / d, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "data/raw/external_data", work / "data/raw/external_data")


def truncate(work: Path, t: str) -> str:
    end = pd.Period(t, "M").end_time.normalize()
    raw = work / "data/raw"
    # 교수님 CSV
    for f in ROOT.glob("data/raw/*__*.csv"):
        d = pd.read_csv(f, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        d.loc[d.iloc[:, 0].map(lambda m: str(pd.Period(m, "M"))) > t, d.columns[1:]] = ""
        d.to_csv(raw / f.name, index=False, encoding="utf-8-sig")
    # marcap
    (raw / "marcap").mkdir(parents=True, exist_ok=True)
    last_day = None
    for f in sorted((ROOT / "data/raw/marcap").glob("marcap-*.parquet")):
        m = pd.read_parquet(f)
        keep = m[m.Date <= end]
        later = sorted(m.loc[m.Date > end, "Date"].unique())
        if len(keep):
            last_day = keep.Date.max() if last_day is None or keep.Date.max() > last_day else last_day
        if later:
            dummy = pd.DataFrame({c: pd.Series([np.nan] * len(later), dtype=m[c].dtype) if m[c].dtype.kind == "f"
                                  else pd.Series([0] * len(later), dtype=m[c].dtype) if m[c].dtype.kind in "iu"
                                  else pd.Series([None] * len(later), dtype=m[c].dtype) for c in m.columns})
            dummy["Date"] = later
            dummy["Code"], dummy["Market"], dummy["Name"] = "999999", "DUMMY", "DUMMY"
            keep = pd.concat([keep, dummy], ignore_index=True)
        keep.to_parquet(raw / "marcap" / f.name, index=False)
    ltd = pd.Timestamp(last_day).strftime("%Y%m%d")
    # DART
    (work / "data/interim").mkdir(parents=True, exist_ok=True)
    fl = pd.read_parquet(ROOT / "data/interim/dart_filings.parquet")
    fl = fl[fl.published_at.astype(str).str[:8] <= ltd]
    fl.to_parquet(work / "data/interim/dart_filings.parquet", index=False)
    fa = pd.read_parquet(ROOT / "data/interim/dart_equity_facts.parquet")
    fa[fa.receipt_id.isin(set(fl.receipt_id))].to_parquet(work / "data/interim/dart_equity_facts.parquet", index=False)
    # DART 보정 항목 중 잘라낸 뒤 공시를 가리키는 것은 뺀다(그 시점엔 공시가 없었음)
    eq = json.loads((ROOT / "config/equity_overrides.json").read_text(encoding="utf-8"))
    kept = [e for e in eq if e["receipt_id"] in set(fl.receipt_id)]
    (work / "config/equity_overrides.json").write_text(json.dumps(kept, ensure_ascii=False, indent=2), encoding="utf-8")
    # KRX 목록
    for sub, col in (("상장", "상장일"), ("상장폐지", "폐지일")):
        (raw / sub).mkdir(parents=True, exist_ok=True)
        for f in (ROOT / "data/raw" / sub).glob("*.csv"):
            d = pd.read_csv(f, encoding="cp949", dtype=str)
            day = pd.to_datetime(d[col].str.replace("/", "-"), errors="coerce")
            d = d[~(day > end)]
            if sub == "상장":
                later = pd.to_datetime(d["상장폐지일"].str.replace("/", "-"), errors="coerce") > end
                d.loc[later, "상장폐지일"] = np.nan
            d.to_csv(raw / sub / f.name, index=False, encoding="cp949")
    # 코스피 지수
    ext = raw / "external_data"
    for f in ext.glob("코스피_지수_*.csv"):
        f.unlink()
    k = sorted((ROOT / "data/raw/external_data").glob("코스피_지수_*.csv"))[-1]
    d = pd.read_csv(k, encoding="cp949")
    # Keep the full calendar required by require_kospi_months,
    # but remove all actual future index information.
    cutoff_col = t.replace("-", ".")
    monthly_cols = [
        c for c in d.columns
        if len(c) == 7 and c[4] == "."
    ]
    future_cols = [
        c for c in monthly_cols
        if c.replace(".", "-") > t
    ]

    index_rows = d.iloc[:, 0].astype(str).str.contains("연월말")

    if cutoff_col not in monthly_cols or not index_rows.any():
        raise ValueError("truncation_kospi_cutoff_missing")

    anchor = float(d.loc[index_rows, cutoff_col].iloc[0])

    if not np.isfinite(anchor) or anchor <= 0:
        raise ValueError("truncation_kospi_invalid_anchor")

    # Discard every future observation, including unused rows.
    for col in future_cols:
        d[col] = np.nan
        d.loc[index_rows, col] = anchor

    print(
        f"KOSPI truncation: {t}, "
        f"masked months={len(future_cols)}",
        flush=True
    )
    d.to_csv(ext / k.name, index=False, encoding="utf-8-sig")
    # EPU
    e = pd.read_excel(ROOT / "data/raw/external_data/Korea_Overall_EPU.xlsx", sheet_name="Korean New EPU Index", usecols="A:B")
    e.loc[pd.to_datetime(e.iloc[:, 0]).dt.to_period("M").astype(str) > t, e.columns[1]] = 100.0
    e.to_excel(ext / "Korea_Overall_EPU.xlsx", sheet_name="Korean New EPU Index", index=False)
    return ltd


def build_tables(work: Path, t: str) -> None:
    code = ("from pathlib import Path; import yaml; from src.final_build import build_all; "
            "c=yaml.safe_load(open('config/experiment.yaml',encoding='utf-8')); build_all(Path('.'), c)")
    out = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", code], cwd=work, capture_output=True, text=True, encoding="utf-8")
    (work / f"build_{t}.log").write_text(out.stdout + out.stderr, encoding="utf-8")
    if out.returncode:
        raise RuntimeError(f"build failed for {t}: see {work / f'build_{t}.log'}\n" + out.stderr[-3000:])


def compare_tables(work: Path, t: str) -> dict:
    res = {}
    for name in TABLES:
        cut = pd.read_parquet(work / "data/final/_staging" / TABLE_FILES[name])
        full = pd.read_parquet(ROOT / "data/final" / TABLE_FILES[name])
        m = "base_month" if "base_month" in cut else "month"
        cut = cut[cut[m].astype(str) <= t]
        for c in ("epu_raw", "h4_interaction"):   # EPU 엑셀을 다시 쓸 때 소수점 14자리 반올림 → 10자리로 맞춰 비교
            if c in cut:
                cut[c], full[c] = cut[c].round(10), full[c].round(10)
        r = compare(name, cut, full, CUT_RULES)
        res[name] = {k: v for k, v in r.items() if k in ("rows", "violations", "allowed", "description_changes", "examples",
                                                          "keys_differ", "columns_differ")}
    return res


READ_WRAP = '''

# ---- 시험용(작업 폴더 복사본에만): 회계 기간이 DG_CUT 뒤인 행을 지움
import json as _json, os as _os
_CUT = _os.environ.get("DG_CUT")
_FM = {tuple(k.split("|")): v for k, v in _json.load(open("dg_fm.json", encoding="utf-8")).items()} if _CUT else {}
_orig_read_sheet = read_sheet


def _keep(code, fy, quarter, fm=None):
    try:
        fm = fm if fm not in (None, "") and fm == fm else _FM.get((code, str(int(float(fy)))), 12)
        return statement_month(fy, fm, quarter) <= _CUT
    except (ValueError, TypeError, KeyError):
        return True


def read_sheet(path, items, text=("fm",)):
    frame, info = _orig_read_sheet(path, items, text=text)
    if _CUT and len(frame):
        fms = frame["fm"] if "fm" in frame else [None] * len(frame)
        frame = frame[[_keep(c, y, q, m) for c, y, q, m in zip(frame.code, frame.fy, frame.quarter, fms)]].reset_index(drop=True)
    return frame, info
'''
HIST_WRAP = '''

_orig_hist = read_hist_industry


def read_hist_industry(path, item):
    from src.preprocessing import dataguide_extract as _dx
    h = _orig_hist(path, item)
    if _dx._CUT and len(h):
        h = h[[_dx._keep(c, y, "결산", m) for c, y, m in zip(h.code, h.fy, h.fm)]].reset_index(drop=True)
    return h
'''


def prepare_work(work: Path):
    copy_project(work)
    for p in work.rglob("*"):
        if p.is_file():
            os.utime(p)
    f = work / "src/preprocessing/dataguide_extract.py"
    t = f.read_text(encoding="utf-8")
    assert 'if __name__ == "__main__":' not in t
    f.write_text(t + READ_WRAP, encoding="utf-8")
    b = work / "src/features/base.py"
    x = b.read_text(encoding="utf-8")
    i = x.index("if __name__")
    b.write_text(x[:i] + HIST_WRAP.lstrip("\n") + "\n\n" + x[i:], encoding="utf-8")
    e = work / "src/preprocessing/equity_dating.py"
    y = e.read_text(encoding="utf-8")
    a = 'if any(not p.endswith("rejected_but_criterion_met") for p in problems):'
    assert y.count(a) == 1
    e.write_text(y.replace(a, "if False:"), encoding="utf-8")
    from src.preprocessing.dataguide_extract import read_sheet
    fm = {}
    for p in sorted((ROOT / "data/raw/external_data").rglob("*.xlsx")):
        try:
            d, _ = read_sheet(p, {"CP10002200": "fm"})
        except Exception:
            continue
        for r in d[d.fm.notna() & d.fm.astype(str).ne("")].itertuples():
            try:
                fm[f"{r.code}|{int(float(r.fy))}"] = float(r.fm)
            except ValueError:
                pass
    (work / "dg_fm.json").write_text(json.dumps(fm), encoding="utf-8")


def cut_overrides(work: Path, t: str) -> int:
    entries = json.loads((ROOT / "config/dataguide_overrides.json").read_text(encoding="utf-8"))
    keep = [e for e in entries if e["type"] == "corp_map" or max(e.get("month_dataguide") or "", (e.get("set") or {}).get("month") or "") <= t]
    (work / "config/dataguide_overrides.json").write_text(json.dumps(keep, ensure_ascii=False), encoding="utf-8")
    return len(entries) - len(keep)


def truncation(args: list[str]) -> int:
    out, cuts = Path(args[0]).resolve() / "truncation.json", args[1:]
    work = out.parent / "truncation_work"
    if work.exists():
        raise SystemExit(f"작업 폴더가 남아 있습니다(앞 실행이 끊긴 것이면 지우고 다시 실행): {work}")
    work.mkdir(parents=True)
    prepare_work(work)
    report, bad = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}, 0
    for t in cuts:
        print(time.strftime("[%H:%M:%S]"), "자르기", t, flush=True)
        last_day, removed = truncate(work, t), cut_overrides(work, t)
        os.environ["DG_CUT"] = t
        build_tables(work, t)
        report[t] = {"last_trading_day": last_day, "overrides_removed": removed, "tables": compare_tables(work, t)}
        save(out, report)
        v = {k: r["violations"] for k, r in report[t]["tables"].items() if r.get("violations")}
        bad += len(v)
        print(time.strftime("[%H:%M:%S]"), "결과", t, v or "위반 없음", flush=True)
        shutil.rmtree(work / "data/final/_staging", ignore_errors=True)
    shutil.rmtree(work, ignore_errors=True)
    return int(bad > 0)


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    steps = {"labels": labels, "procedure": procedure, "annual": annual, "truncation": truncation}
    need = {"labels": 1, "procedure": 2, "annual": 1, "truncation": 2}
    if not args or args[0] not in steps or len(args) - 1 < need[args[0]]:
        raise SystemExit(__doc__)
    return steps[args[0]](args[1:])


if __name__ == "__main__":
    raise SystemExit(main())
