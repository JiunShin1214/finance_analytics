"""결측 채움 비교(노션 13주차 7-1, 2026-11-28): 최종 모델 하나로 빈 입력 처리 방식 4가지를 같은 학습 행에서 비교한다.

모델·세트·설정은 최종 모델(config FINAL_MODEL)과 같다: XGB pairwise, 기본+H1+H3+H4(H2 없음, 30개), 16 Fold, H3 λ는 내부 검증으로 고른다.
학습 행·채점 행·목표값은 네 방식 모두 지금 방식(①)과 같다(빈 값이 있는 행도 학습에 쓴다). 바뀌는 것은 입력 칸 값뿐이다.

방식
① fill0      지금 방식: 매달 관측값으로 순위 [−1, 1](원값 열은 값 그대로)을 만든 뒤 빈 칸을 0으로.
② nan        빈 칸을 NaN 그대로 둔다 → XGBoost 기본 결측 처리(나눌 때마다 빈 값을 보낼 쪽을 학습).
③ fill0_flag ①에 결측 표시 열(빈 칸 = 1)을 더한다. 학습 행에서 결측이 있는 피처만, 완전히 같은 표시 열은 하나만 남긴다.
④ raw_mean   ①과 같되 원값 열(시장 공통 4개·h4_interaction·epu_raw)의 빈 칸만 그 달 적격·관측 종목 평균으로.
             (순위 열은 0이 이미 그 달 가운데라 그대로. 그 달 전체가 빈 원값 열은 평균이 없어 0으로 둔다.)

판정(노션 7-1): 바깥 검증(2006~2021, 192개월) 평균 IC 차이가 0.002 미만이면 지금 방식(①)을 유지한다. 차이는 월별 IC 차이의
Newey-West t로도 보인다. 목표값은 입력을 만들 때 보지 않는다(표시 열·평균은 기준월 횡단면 입력만 사용).

실행: python -m src.evaluation.missing_fill_check <출력 폴더> [--folds 1,16]   (약 75분, 끊기면 이어감)
출력: summary.csv, monthly_ic.csv, missing_share.csv
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import base_model_runs as bmr
from src.evaluation import model_test as mt

KIND = 'xgb_pairwise'
SET_NAME = 'base+h1+h3+h4'
VARIANTS = ('fill0', 'nan', 'fill0_flag', 'raw_mean')
NAMES = {'fill0': '① 0 채움(지금)', 'nan': '② NaN 그대로', 'fill0_flag': '③ 0 채움 + 결측 표시', 'raw_mean': '④ 원값 열만 그 달 평균'}
CODE_FILES = ['src/evaluation/missing_fill_check.py']


def raw_columns() -> list[str]:
    """값 그대로 들어가는 열(순위 변환 안 함) 중 이 세트에 있는 것."""
    specs = bmr.feature_specs({'PATHS': {'base_features': '', 'h2': '', 'h4': ''}}, 'boosting')
    cols = bmr.input_sets('boosting')[SET_NAME]
    return [c for c in cols if c in specs and specs[c]['transform'] == 'none']


def x_column(prepared: dict, c: str) -> list[str]:
    """입력 이름 → 데이터 열 이름들(σ는 H3 λ 후보마다 한 열)."""
    return ['x_sigma_' + lab for lab in prepared['sigma_labels']] if c == 'sigma' else ['x_' + c]


def prepare_pair(root, config, h3_grid, log=print) -> tuple[dict, dict]:
    """지금 방식(채움) 입력과 채우지 않은 입력(같은 행·같은 순서)을 만들고, 채운 값 = 안 채운 값(빈 칸만 0)인지 확인한다.
    반환: (filled = bmr.prepare 결과, mask = {데이터 열: 빈 칸 bool 배열}, 원값 열의 채우지 않은 값은 mask['raw:<열>'])."""
    filled = bmr.prepare(root, config, 'boosting', input_transform='rank', h3_grid=h3_grid, log=log)
    mi = config['BASE_FEATURES']['model_input']
    raw = mt.prepare_inputs(root, config, h3_grid=h3_grid, extra_features=bmr.feature_specs(config, 'boosting'),
                            input_transform='rank', fill_missing=False,
                            exclude_train_target_months=mi['exclude_train_target_months'])['data']
    f = filled['data']
    if len(f) != len(raw) or not (f.stock_id.equals(raw.stock_id) and f.target_month.equals(raw.target_month)):
        raise ValueError('filled_and_raw_rows_differ')
    mask, raws = {}, {}
    for c in bmr.input_sets('boosting')[SET_NAME]:
        for col in x_column(filled, c):
            a, b = raw[col].to_numpy(float), f[col].to_numpy(float)
            miss = ~np.isfinite(a)
            if not (np.array_equal(a[~miss], b[~miss]) and np.all(b[miss] == 0.0)):
                raise ValueError(f'fill_check_failed:{col}')
            mask[col] = miss
            raws[col] = a
    log(f'채움 확인 통과: {len(mask)}개 열, 채운 값 = 관측값(빈 칸만 0)')
    return filled, {'missing': mask, 'raw': raws}


def missing_table(prepared: dict, info: dict) -> pd.DataFrame:
    """피처별 빈 칸 비율(학습 행·바깥 검증 채점 행). 학습 행 = 지금 방식의 train(2001~2020 목표월 전체)."""
    d = prepared['data']
    train = d.train.to_numpy(bool)
    val = (d.predict & d.year.between(2006, 2021)).to_numpy(bool)
    rows = []
    for c in bmr.input_sets('boosting')[SET_NAME]:
        m = info['missing'][x_column(prepared, c)[0]]
        rows.append({'feature': c, 'raw_value': c in raw_columns(), 'train_missing': float(m[train].mean()),
                     'val_missing': float(m[val].mean())})
    return pd.DataFrame(rows).sort_values('train_missing', ascending=False).reset_index(drop=True)


def variant(prepared: dict, info: dict, name: str) -> tuple[dict, list[str], dict]:
    """방식 하나의 입력. 반환: (prepared 사본, 입력 이름 목록, 기록)."""
    cols = list(bmr.input_sets('boosting')[SET_NAME])
    d = prepared['data'].copy()
    note = {}
    if name == 'fill0':
        pass
    elif name == 'nan':
        for col, m in info['missing'].items():
            d.loc[m, col] = np.nan
    elif name == 'fill0_flag':
        train = d.train.to_numpy(bool)
        seen, added, dup = {}, [], {}
        for c in cols:
            m = info['missing'][x_column(prepared, c)[0]]
            if not m[train].any():
                continue
            key = m.tobytes()
            if key in seen:
                dup[c] = seen[key]
                continue
            seen[key] = c
            d['x_' + c + '_isna'] = m.astype(float)
            added.append(c + '_isna')
        cols = cols + added
        note = {'flag_columns': added, 'same_flag_as': dup}
    elif name == 'raw_mean':
        months = d.base_month.to_numpy()
        used = (d.train | d.predict).to_numpy(bool)
        filled_cols = {}
        for c in raw_columns():
            col = 'x_' + c
            a = info['raw'][col]
            mean = pd.Series(a).groupby(months).transform('mean').to_numpy()   # NaN 제외 평균(그 달 적격·관측 종목)
            m = info['missing'][col]
            v = np.where(m, mean, a)
            v = np.where(np.isfinite(v), v, 0.0)       # 그 달 전체가 빈 열은 평균이 없어 0(지금 방식 그대로)
            filled_cols[c] = int((m & used & np.isfinite(mean)).sum())   # 학습·예측 행에서 평균으로 바뀐 칸
            d[col] = v
        note = {'mean_filled_cells': filled_cols}
    else:
        raise ValueError('unknown_variant:' + name)
    return {**prepared, 'data': d}, cols, note


def units(prepared: dict, info: dict, config, *, device: str | None = None, folds=None, log=print) -> list:
    """bmr.run_units용 단위 = 방식 4개. 결과에 방식 기록(note)을 붙인다. device: None = config 기본(XGBoost cuda), 로컬은 'cpu'.
    네 방식은 같은 장치에서 돌려야 비교가 맞다(GPU·CPU 학습은 소수점 끝이 다를 수 있다)."""
    run = bmr.main_run_spec(config)
    n = int(run['trees'])
    if mt.boosting.MAX_TREES != n:
        raise ValueError(f'set_mt.boosting.MAX_TREES_to_{n}')
    target, loss = run['kinds'][KIND]
    setting = [(KIND, target, loss, int(run['depth']), float(run['learning_rate']))]
    ov = dict(run['pairwise_pairs'])
    if run['xgb_l2']:
        ov[bmr.XGB_L2_KEY] = run['xgb_l2']
    out = []
    for name in VARIANTS:
        def fn(name=name):
            p, cols, note = variant(prepared, info, name)
            mt.boosting.ALLOW_MISSING_INPUT = name == 'nan'
            try:
                r = bmr.only_fixed(mt.run_boosting(p, config, KIND, phase='basefeat', settings=setting, sets={SET_NAME: cols},
                                                   overrides=ov, fixed_trees=[n], keep_models=False, device=device, folds=folds, log=log), n)
            finally:
                mt.boosting.ALLOW_MISSING_INPUT = False
            r['note'] = {**note, 'columns': cols}
            return r
        out.append((f'missing__{name}', {'variant': name, 'kind': KIND, 'set': SET_NAME, 'settings': setting, 'overrides': ov,
                                         'trees': n, 'device': device or mt.boosting.default_device(KIND),
                                         'folds': [f['fold'] for f in folds] if folds else 'all'}, fn))
    return out


def monthly(result: dict) -> pd.Series:
    vk = result['val_keys']
    (_, pred), = result['predictions'].items()
    return mt.monthly_ic(vk.target_month.to_numpy(), pred, vk.y.to_numpy()).ic


def summary(results: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(방식별 평균 IC·ICIR·연도 구간, 월별 IC 표). 차이 = 방식 − ①, NW t. 판정: |차이| < 0.002면 '차이 없음'."""
    from src.evaluation.validation_analysis import nw
    ics = pd.DataFrame({name: monthly(results[f'missing__{name}']) for name in VARIANTS})
    base = ics['fill0']
    rows = []
    for name in VARIANTS:
        ic = ics[name]
        diff = ic - base
        t = nw(diff) if name != 'fill0' else {'t': np.nan, 'p': np.nan}
        rows.append({'방식': NAMES[name], '평균 IC': ic.mean(), 'ICIR': ic.mean() / ic.std(ddof=1),
                     '2006~2010': ic[ic.index < '2011-01'].mean(), '2011~2021': ic[ic.index >= '2011-01'].mean(),
                     '− ①': diff.mean(), 'NW t': t['t'], 'p': t['p'], '①보다 높은 달': float((diff > 0).mean()),
                     '판정': '' if name == 'fill0' else ('차이 없음(<0.002)' if abs(diff.mean()) < 0.002 else '차이 있음'),
                     '개월': int(ic.notna().sum())})
    return pd.DataFrame(rows), ics


def save(root: Path, config, results: dict, missing: pd.DataFrame, *, author: str, run_name: str, started: datetime,
         fp: dict, out_root: Path | None = None) -> Path:
    """결과 폴더 하나: <결과 위치>/<작성자>/<시각>_<RUN_NAME>/ — summary.csv, monthly_ic.csv, missing_share.csv, run.json."""
    mt.check_author(author)
    base = Path(out_root) if out_root is not None else root / config['PATHS']['model_results']
    folder = base / author / f"{started.strftime('%Y%m%dT%H%M%S')}_{run_name}"
    folder.mkdir(parents=True, exist_ok=False)
    table, ics = summary(results)
    table.to_csv(folder / 'summary.csv', index=False, encoding='utf-8-sig')
    ics.to_csv(folder / 'monthly_ic.csv', encoding='utf-8-sig')
    missing.to_csv(folder / 'missing_share.csv', index=False, encoding='utf-8-sig')
    notes = {name: {k: v for k, v in results[f'missing__{name}']['note'].items()} for name in VARIANTS}
    meta = {'what': 'missing fill comparison (Notion 13주차 7-1)', 'kind': KIND, 'set': SET_NAME, 'variants': NAMES,
            'rule': '|mean IC diff vs fill0| < 0.002 -> keep fill0', 'started': started.isoformat(),
            'finished': datetime.now().isoformat(), 'fingerprint': fp, 'notes': notes,
            'mean_ic': dict(zip(VARIANTS, table['평균 IC'].round(6)))}
    (folder / 'run.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    return folder


def main(argv=None) -> int:
    from src.evaluation import final_validation as fv
    from src.evaluation import tuning
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', type=Path)
    ap.add_argument('--folds', default=None, help='작동 확인용(예: 1,16). 없으면 16 Fold 전부')
    a = ap.parse_args(argv)
    root, config = fv.ROOT, fv.load_config()
    cfg = fv.final_config(config)
    from src.features.h3 import compute_h3_sigma_grid
    mt.check_no_test(config)
    panel = pd.read_parquet(root / config['PATHS']['panel'], columns=['stock_id', 'month', 'return', 'eligible'])
    grid = compute_h3_sigma_grid(panel, pd.read_parquet(root / config['PATHS']['eligibility']))
    prepared, info = prepare_pair(root, config, grid)
    mt.boosting.MAX_TREES = int(config['FINAL_MODEL']['trees'])
    folds = [f for f in mt.plan_folds(config['MODEL_GRID']) if str(f['fold']) in a.folds.split(',')] if a.folds else None
    parts = a.out / 'units'
    parts.mkdir(parents=True, exist_ok=True)
    fp = bmr.fingerprint(root, cfg, 'boosting', 'rank')
    fp['code_sha256'].update({f: tuning.code_sha(root / f) for f in [*tuning.EXTRA_CODE, *CODE_FILES]})
    quiet = lambda m: print(m, flush=True) if not str(m).startswith('    ') else None
    results = bmr.run_units(units(prepared, info, cfg, device='cpu', folds=folds, log=lambda m: None), parts, fp, log=quiet)
    table, ics = summary(results)
    table.to_csv(a.out / 'summary.csv', index=False, encoding='utf-8-sig')
    ics.to_csv(a.out / 'monthly_ic.csv', encoding='utf-8-sig')
    missing_table(prepared, info).to_csv(a.out / 'missing_share.csv', index=False, encoding='utf-8-sig')
    print(table.to_string(index=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
