"""최종 예측 단계(7-4 ⑩, 2026-11-29): 고정 모델을 학습해 파일로 저장하고, 예측은 그 파일로만 한다.

모델·설정(고정): config FINAL_MODEL(2026-11-30부터, 모델 선정 src/evaluation/tuning.py의 결과를 옮겨 적는다) — 종류, 입력, 깊이,
학습률, 트리 수, 라이브러리 설정. 입력은 매달 순위 [−1, 1](시장 공통 4개·H4 두 열은 값 그대로), 빈 칸은 0.
학습 목표월 2001~2020(2001-01·02 제외; FINAL_MODEL.train_window가 정수 W면 직전 W년), 내부 검증 2021: H3 감쇠계수(span 12·36·60)를 내부 검증 IC로 고른다(같으면 긴 쪽).
트리 수가 'yearly'면 트리 수도 2021년 내부 검증 IC로 함께 고른다(16 Fold와 같은 규칙). 재학습 없음(11-25 결정). 2022년 이후에는
학습·조정 없이 예측만 한다.

두 단계(2026-11-29, 검토 지적: 실행마다 다시 학습하면 두 제출 기간에 같은 모델을 썼다는 증거가 없다)
  train    : 2001~2020 학습 → models/final/<세트>.ubj + .json(입력 열·감쇠계수·설정·커밋·입력 표 해시·모델 해시).
             저장 모델로 다시 예측한 값이 학습 때 예측과 같은지 확인(어긋나면 멈춤). 저장된 모델이 이미 있으면 같은지만 확인하고
             덮어쓰지 않는다(다르면 멈춤).
  predict  : 저장 모델 파일만 읽어 예측(학습 없음). 결과에 모델 파일 해시를 적어 두 제출 파일이 같은 모델임을 남긴다.
             predictions_self_test.csv = 목표월 2022-01~2025-12(48개월, 정답 있는 달이 정확히 48개인지 검사)
             predictions.csv           = 목표월 2026-01~2026-06 여섯 달이 모두 있을 때만. 일부 달만 있으면 predictions_partial.csv로 이름을
             달리해 완성본으로 보이지 않게 한다. 두 파일 모두 저장 전에 계약(중복 없음, 점수 유한, 적격 종목 전부, 목표월 = 기준월 + 1)을 검사한다.
             월별 IC는 자체 테스트 48개월만 집계한다(2026년 정답이 들어와도 섞이지 않음).

입력은 최종 표(data/final, src.final_build)만 읽는다. 2021년까지의 행은 개발 표와 같은 값이다(final_build 과거 값 확인).
model_test·panel의 개발 기간 차단은 final_scope() 블록 안에서만 자료 끝까지 넓힌다.

명령
  python -m src.final_predict train   [--sets ...] [--execute]
  python -m src.final_predict predict [--sets ...] [--execute]   (--execute면 outputs/final/predict/<시각>/에 저장)
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src import periods
from src.evaluation import base_model_runs as bmr
from src.evaluation import model_test as mt

SETS = ('base', 'base+h1', 'base+h3', 'base+h1+h3', 'base+h1+h3+h4')   # 최종 입력 후보(최종 세트 + 가설 기여 비교용, H2 없음)
TRAIN_YEARS = (2001, 2020)
INNER_YEAR = 2021
FIRST_TEST_YEAR = 2022
SELF_TEST = ('2022-01', '2025-12')      # 자체 테스트 목표월(48개월)
SELF_TEST_MONTHS = 48
LIVE = ('2026-01', '2026-06')           # 제출 예측 목표월(과제: 2026년 1~6월)
TABLES = ('panel', 'eligibility', 'h1_components', 'base_features', 'h4')
MODEL_DIR = Path('models/final')


def final_spec(config: dict) -> dict:
    """고정한 최종 모델(config FINAL_MODEL)."""
    f = config['FINAL_MODEL']
    if f['input_set'] not in SETS:
        raise ValueError(f"final_input_set_unknown:{f['input_set']}")
    return {'kind': f['kind'], 'input_set': f['input_set'], 'depth': int(f['depth']), 'learning_rate': float(f['learning_rate']),
            'trees': f['trees'] if f['trees'] == 'yearly' else int(f['trees']), 'max_trees': int(f['max_trees']),
            'overrides': dict(f.get('overrides') or {}), 'train_window': f.get('train_window', 'expanding')}


def train_years(config: dict) -> tuple[int, int]:
    """학습 목표월 연도. 이동창 W면 내부 검증 직전 W년(검증 Fold와 같은 규칙)."""
    w = final_spec(config)['train_window']
    return TRAIN_YEARS if w == 'expanding' else (max(TRAIN_YEARS[0], INNER_YEAR - int(w)), TRAIN_YEARS[1])


def final_config(config: dict) -> dict:
    """PATHS의 입력 표를 최종 표(DATA_PERIOD.final_dir 아래 같은 파일 이름)로 바꾼 사본."""
    cfg = copy.deepcopy(config)
    for key in TABLES:
        cfg['PATHS'][key] = periods.table_path(config, key, final=True).as_posix()
    return cfg


def prepare(root: Path, config: dict, *, log=print) -> tuple[dict, periods.Period, dict]:
    from src.features.h3 import compute_h3_sigma_grid
    period = periods.resolve(config, root, final=True)
    cfg = final_config(config)
    missing = [cfg['PATHS'][k] for k in TABLES if not (root / cfg['PATHS'][k]).is_file()]
    if missing:
        raise FileNotFoundError('final_tables_missing:' + ','.join(missing))
    with mt.final_scope(period.last_base_month, period.end):
        panel = pd.read_parquet(root / cfg['PATHS']['panel'], columns=['stock_id', 'month', 'return', 'eligible'])
        eligibility = pd.read_parquet(root / cfg['PATHS']['eligibility'])
        grid = compute_h3_sigma_grid(panel, eligibility, last_base_month=period.last_base_month, last_month=period.end)
        # 쓰는 입력만 읽는다(깨끗한 폴더 시험 2026-11-29: bmr.prepare는 H2 등 모든 세트의 표를 읽어, 학습용 표가 없는
        # 환경에서 멈춤). 안 쓰는 열을 빼도 fill_missing이라 학습·예측 행과 값은 같다(모델 해시로 확인).
        needed = {c for s in SETS for c in bmr.input_sets('boosting')[s]}
        specs = {n: v for n, v in bmr.feature_specs(cfg, 'boosting').items() if n in needed}
        mi = config['BASE_FEATURES']['model_input']
        prep = mt.prepare_inputs(root, cfg, h3_grid=grid, extra_features=specs, input_transform='rank', fill_missing=True,
                                 exclude_train_target_months=mi['exclude_train_target_months'])
        prep['family'] = 'boosting'
        log(f"전처리: 학습 행 {prep['checks']['training_rows']:,}, 입력 표 {sorted({v['path'] for v in specs.values()})}")
    return prep, period, cfg


def fold(years: tuple[int, int]) -> dict:
    return {'fold': 1, 'valid_year': FIRST_TEST_YEAR, 'train_years': years, 'inner_valid_year': INNER_YEAR,
            'inner_train_years': years[1] - years[0] + 1, 'min_years_exception': False}


def train(prep: dict, config: dict, set_name: str, *, device: str = 'cpu', log=print) -> dict:
    f = final_spec(config)
    kind = f['kind']
    k = mt.boosting.KINDS[kind]
    setting = [(kind, k['targets'][0], k['losses'][0], f['depth'], f['learning_rate'])]
    cols = bmr.input_sets('boosting')[set_name]

    def fit(fixed):
        mt.boosting.MAX_TREES = f['max_trees']
        return mt.run_boosting(prep, config, kind, phase='basefeat', settings=setting, sets={set_name: cols}, folds=[fold(train_years(config))],
                               overrides=f['overrides'] or None, fixed_trees=fixed, keep_models=bool(fixed), device=device, log=log)
    n = int(fit([])['selections'].iloc[0].trees) if f['trees'] == 'yearly' else f['trees']
    res = bmr.only_fixed(fit([n]), n)
    (model,) = res['models']
    d = prep['data']
    fit = d.train.to_numpy(bool) & d.year.between(*train_years(config)).to_numpy()
    return {'result': res, 'model': model, 'selection': res['selections'].iloc[0].to_dict(),
            'fit_rows': int(fit.sum()), 'fit_target_months': [d.target_month[fit].min(), d.target_month[fit].max()]}


def predict(prep: dict, model: dict) -> pd.DataFrame:
    """저장 모델로 목표월 2022 이후인 적격 행 전부를 예측(정답이 없는 행 = 자료 끝 다음 달도 예측)."""
    import xgboost as xgb
    d = prep['data']
    rows = (d.year.ge(FIRST_TEST_YEAR) & d.eligible.eq(True)).to_numpy()
    X = d.loc[rows, model['columns']].to_numpy(float)
    booster = mt.boosting.load_model(model['library'], model['raw'], device='cpu')
    n = int(model['n_trees'])
    if model['library'] == 'xgboost':
        score = booster.predict(xgb.DMatrix(X), iteration_range=(0, n))
    else:
        score = booster.predict(X, num_iteration=n)
    out = d.loc[rows, ['stock_id', 'base_month', 'target_month', 'y']].copy()
    out['score'] = score
    out['rank_in_month'] = out.groupby('target_month').score.rank(ascending=False, method='first').astype(int)
    return out.reset_index(drop=True)


def check_same_as_training(trained: dict, pred: pd.DataFrame) -> float:
    """학습 때 만든 첫 테스트 연도 예측 = 저장 모델 예측(CPU)인지. 최대 절대 차이(어긋나면 멈춤)."""
    r = trained['result']
    (_, p), = r['predictions'].items()
    m = r['val_keys'].assign(p=p).merge(pred, on=['stock_id', 'target_month'], how='left')
    if m.score.isna().any():
        raise ValueError('saved_model_missing_rows')
    gap = float(np.abs(m.p - m.score).max())
    if gap > 1e-4:
        raise ValueError(f'saved_model_prediction_differs:{gap}')
    return gap


def self_test(pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """자체 테스트 행(목표월 2022-01~2025-12)과 월별 IC. 정답 있는 달이 정확히 48개가 아니면 멈춘다."""
    st = pred[pred.target_month.between(*SELF_TEST)]
    scored = st[st.y.notna()]
    ic = mt.monthly_ic(scored.target_month.to_numpy(), scored.score.to_numpy(), scored.y.to_numpy()).ic
    months = sorted(scored.target_month.unique())
    expected = pd.period_range(*SELF_TEST, freq='M').astype(str).tolist()
    if months != expected or int(ic.notna().sum()) != SELF_TEST_MONTHS:
        raise ValueError(f'self_test_must_cover_exactly_48_months:{len(months)}:{int(ic.notna().sum())}')
    return st.reset_index(drop=True), ic


def check_contract(pred: pd.DataFrame, data: pd.DataFrame, months: tuple[str, str]) -> list[str]:
    """예측 행의 계약 검사. 반환: 예측이 있는 목표월. 어긋나면 멈춘다."""
    want = data[data.eligible.eq(True) & data.target_month.between(*months)]
    if pred.duplicated(['stock_id', 'target_month']).any():
        raise ValueError('prediction_duplicate_rows')
    if not np.isfinite(pred.score.to_numpy(float)).all():
        raise ValueError('prediction_score_not_finite')
    if not ((pd.PeriodIndex(pred.base_month, freq='M') + 1).astype(str) == pred.target_month.to_numpy()).all():
        raise ValueError('prediction_target_must_follow_base_month')
    if set(zip(pred.stock_id, pred.target_month)) != set(zip(want.stock_id, want.target_month)):
        raise ValueError('prediction_rows_differ_from_eligible')
    return sorted(pred.target_month.unique())


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def model_paths(kind: str, set_name: str) -> tuple[Path, Path]:
    tag = set_name.replace('+', '_')
    ext = 'ubj' if mt.boosting.KINDS[kind]['library'] == 'xgboost' else 'txt'
    return MODEL_DIR / f'{kind}__{tag}.{ext}', MODEL_DIR / f'{kind}__{tag}.json'


def load_saved(root: Path, kind: str, set_name: str) -> dict:
    raw_path, meta_path = (root / p for p in model_paths(kind, set_name))
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    raw = raw_path.read_bytes()
    if _sha(raw) != meta['model_sha256']:
        raise ValueError(f'saved_model_hash_mismatch:{set_name}')
    return {**meta, 'raw': raw}


def _commit(root: Path) -> dict:
    head = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(['git', '-C', str(root), 'status', '--porcelain', '--', 'src', 'config'],
                           capture_output=True, text=True).stdout.strip()
    return {'head': head, 'uncommitted_code_or_config': bool(dirty)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['train', 'predict'])
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--sets', nargs='*', default=None, help='기본은 최종 입력 하나')
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args(argv)
    root = Path.cwd()
    config = yaml.safe_load((root / 'config/experiment.yaml').read_text(encoding='utf-8'))
    started = datetime.now()
    final = final_spec(config)
    args.sets = args.sets or [final['input_set']]
    prep, period, cfg = prepare(root, config)
    inputs = {cfg['PATHS'][k]: _sha((root / cfg['PATHS'][k]).read_bytes()) for k in TABLES}
    if args.step == 'train':
        for s in args.sets:
            t = train(prep, config, s, device=args.device)
            gap = check_same_as_training(t, predict(prep, t['model']))
            m = t['model']
            meta = {k: m[k] for k in ('library', 'n_trees', 'h3_label', 'features', 'columns', 'input_set', 'model')}
            meta.update(h3_span=t['selection'].get('h3_span'), inner_ic=t['selection'].get('inner_ic'),
                        fit_rows=t['fit_rows'], fit_target_months=t['fit_target_months'], train_target_years=list(train_years(config)),
                        inner_valid_year=INNER_YEAR, settings=final, device=args.device,
                        saved_model_gap=gap, created=started.isoformat(), code=_commit(root), inputs_sha256=inputs,
                        model_sha256=_sha(m['raw']))
            print(f"{s}: 학습 행 {t['fit_rows']:,} (목표월 {t['fit_target_months'][0]}~{t['fit_target_months'][1]}), "
                  f"감쇠 span {meta['h3_span']}, 내부 검증 IC {meta['inner_ic']:.4f}, 저장 모델 예측 차이 {gap:.1e}")
            raw_path, meta_path = (root / p for p in model_paths(final['kind'], s))
            if raw_path.exists():
                same = _sha(raw_path.read_bytes()) == meta['model_sha256']
                print(f"  저장된 모델과 {'같음(그대로 둠)' if same else '다름'}: {raw_path.name}")
                if args.execute and not same:
                    raise FileExistsError(f'model_exists_keep_fixed:{raw_path.name} (옮긴 뒤 다시 학습)')
            elif args.execute:
                raw_path.parent.mkdir(parents=True, exist_ok=True)
                raw_path.write_bytes(m['raw'])
                meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
                print('저장:', raw_path.relative_to(root).as_posix())
        return 0
    out = {}
    for s in args.sets:
        model = load_saved(root, final['kind'], s)
        pred = predict(prep, model)
        st, ic = self_test(pred)
        check_contract(st, prep['data'], SELF_TEST)
        live = pred[pred.target_month.between(*LIVE)]
        live_months = check_contract(live, prep['data'], LIVE)
        out[s] = {'model': model, 'self_test': st, 'ic': ic, 'live': live, 'live_months': live_months}
        print(f"{s}: 자체 테스트 {SELF_TEST[0]}~{SELF_TEST[1]} {int(ic.notna().sum())}개월 평균 IC {ic.mean():.4f} "
              f"ICIR {ic.mean() / ic.std(ddof=1):.2f} | 2026 예측 행 {len(live):,} | 모델 {model['model_sha256'][:12]}")
    if not args.execute:
        return 0
    folder = root / 'outputs/final/predict' / started.strftime('%Y%m%dT%H%M%S')
    folder.mkdir(parents=True, exist_ok=False)
    cols = ['stock_id', 'base_month', 'target_month', 'score', 'rank_in_month']
    meta = {'created': started.isoformat(), 'data_end': period.end, 'last_base_month': period.last_base_month,
            'self_test_months': list(SELF_TEST), 'live_months': list(LIVE), 'code': _commit(root), 'inputs_sha256': inputs,
            'sets': {}}
    for s, o in out.items():
        tag = s.replace('+', '_')
        if s == final['input_set']:   # 제출 파일(열 형식은 교수님 답 대기: 지금은 종목·기준월·목표월·점수·월 안 순위)
            o['self_test'][cols].to_csv(folder / 'predictions_self_test.csv', index=False, encoding='utf-8-sig')
            if len(o['live']):
                complete = o['live_months'] == pd.period_range(*LIVE, freq='M').astype(str).tolist()
                o['live'][cols].to_csv(folder / ('predictions.csv' if complete else 'predictions_partial.csv'), index=False, encoding='utf-8-sig')
                print('2026 예측 목표월', o['live_months'], '' if complete else '— 여섯 달이 아니라 predictions_partial.csv로 저장')
        o['self_test'].to_csv(folder / f'self_test_with_y_{tag}.csv', index=False, encoding='utf-8-sig')
        o['ic'].rename('ic').to_csv(folder / f'monthly_ic_{tag}.csv', encoding='utf-8-sig')
        meta['sets'][s] = {'model_sha256': o['model']['model_sha256'], 'h3_span': o['model'].get('h3_span'),
                           'self_test_months': int(o['ic'].notna().sum()), 'mean_ic': float(o['ic'].mean()),
                           'icir': float(o['ic'].mean() / o['ic'].std(ddof=1)), 'live_rows': int(len(o['live'])), 'live_target_months': o['live_months']}
    (folder / 'run.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    print('저장:', folder)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
