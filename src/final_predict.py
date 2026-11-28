"""최종 예측 단계(7-4 ⑩, 2026-11-29): 고정 모델을 한 번 학습해 파일로 저장하고, 예측은 그 파일로만 한다.

모델·설정(고정, config BASE_FEATURES.model_input.main_run): XGB pairwise(정답 = 그 달 10분위), 입력 기본+H1+H3+H4(30개,
매달 순위 [−1, 1], 시장 공통 4개·H4 두 열은 값 그대로), 깊이 3, 학습률 0.01, 트리 500, L2 0, pairwise 표본 8쌍(seed 0),
결측 0 채움(11-28 비교로 유지). 학습 목표월 2001~2020(2001-01·02 제외), 내부 검증 2021: H3 감쇠계수(span 12·36·60)만
내부 검증 IC로 고른다(같으면 긴 쪽). 재학습 없음(11-25 결정). 2022년 이후에는 학습·조정 없이 예측만 한다.

두 단계(2026-11-29, 검토 지적: 실행마다 다시 학습하면 두 제출 기간에 같은 모델을 썼다는 증거가 없다)
  train    : 2001~2020 학습 → models/final/<세트>.ubj + .json(입력 열·감쇠계수·설정·커밋·입력 표 해시·모델 해시).
             저장 모델로 다시 예측한 값이 학습 때 예측과 같은지 확인(어긋나면 멈춤).
  predict  : 저장 모델 파일만 읽어 예측(학습 없음). 결과에 모델 파일 해시를 적어 두 제출 파일이 같은 모델임을 남긴다.
             predictions_self_test.csv = 목표월 2022-01~2025-12(48개월, 정답 있는 달이 정확히 48개인지 검사)
             predictions.csv           = 목표월 2026-01~2026-06(자료가 있을 때만; 2026 자료 형식은 미확정)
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

KIND = 'xgb_pairwise'
FINAL_SET = 'base+h1+h3+h4'
SETS = ('base', 'base+h1', 'base+h3', 'base+h1+h3', 'base+h1+h3+h4')   # 최종 세트 + 가설 기여 비교용(H2 없음)
TRAIN_YEARS = (2001, 2020)
INNER_YEAR = 2021
FIRST_TEST_YEAR = 2022
SELF_TEST = ('2022-01', '2025-12')      # 자체 테스트 목표월(48개월)
SELF_TEST_MONTHS = 48
LIVE = ('2026-01', '2026-06')           # 제출 예측 목표월(과제: 2026년 1~6월)
TABLES = ('panel', 'eligibility', 'h1_components', 'base_features', 'h4')
MODEL_DIR = Path('models/final')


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


def fold() -> dict:
    return {'fold': 1, 'valid_year': FIRST_TEST_YEAR, 'train_years': TRAIN_YEARS, 'inner_valid_year': INNER_YEAR,
            'inner_train_years': TRAIN_YEARS[1] - TRAIN_YEARS[0] + 1, 'min_years_exception': False}


def train(prep: dict, config: dict, set_name: str, *, device: str = 'cpu', log=print) -> dict:
    run = bmr.main_run_spec(config)
    n = int(run['trees'])
    mt.boosting.MAX_TREES = n
    target, loss = run['kinds'][KIND]
    setting = [(KIND, target, loss, int(run['depth']), float(run['learning_rate']))]
    ov = dict(run['pairwise_pairs'])
    if run['xgb_l2']:
        ov[bmr.XGB_L2_KEY] = run['xgb_l2']
    cols = bmr.input_sets('boosting')[set_name]
    res = mt.run_boosting(prep, config, KIND, phase='basefeat', settings=setting, sets={set_name: cols}, folds=[fold()],
                          overrides=ov, fixed_trees=[n], keep_models=True, device=device, log=log)
    res = bmr.only_fixed(res, n)
    (model,) = res['models']
    d = prep['data']
    fit = d.train.to_numpy(bool) & d.year.between(*TRAIN_YEARS).to_numpy()
    return {'result': res, 'model': model, 'selection': res['selections'].iloc[0].to_dict(),
            'fit_rows': int(fit.sum()), 'fit_target_months': [d.target_month[fit].min(), d.target_month[fit].max()]}


def predict(prep: dict, model: dict) -> pd.DataFrame:
    """저장 모델로 목표월 2022 이후인 적격 행 전부를 예측(정답이 없는 행 = 자료 끝 다음 달도 예측)."""
    import xgboost as xgb
    d = prep['data']
    rows = (d.year.ge(FIRST_TEST_YEAR) & d.eligible.eq(True)).to_numpy()
    X = d.loc[rows, model['columns']].to_numpy(float)
    booster = mt.boosting.load_model(model['library'], model['raw'], device='cpu')
    score = booster.predict(xgb.DMatrix(X), iteration_range=(0, int(model['n_trees'])))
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


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def model_paths(set_name: str) -> tuple[Path, Path]:
    tag = set_name.replace('+', '_')
    return MODEL_DIR / f'{KIND}__{tag}.ubj', MODEL_DIR / f'{KIND}__{tag}.json'


def load_saved(root: Path, set_name: str) -> dict:
    raw_path, meta_path = (root / p for p in model_paths(set_name))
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
    ap.add_argument('--sets', nargs='*', default=[FINAL_SET])
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args(argv)
    root = Path.cwd()
    config = yaml.safe_load((root / 'config/experiment.yaml').read_text(encoding='utf-8'))
    started = datetime.now()
    prep, period, cfg = prepare(root, config)
    inputs = {cfg['PATHS'][k]: _sha((root / cfg['PATHS'][k]).read_bytes()) for k in TABLES}
    if args.step == 'train':
        for s in args.sets:
            t = train(prep, config, s, device=args.device)
            gap = check_same_as_training(t, predict(prep, t['model']))
            m = t['model']
            meta = {k: m[k] for k in ('library', 'n_trees', 'h3_label', 'features', 'columns', 'input_set', 'model')}
            meta.update(h3_span=t['selection'].get('h3_span'), inner_ic=t['selection'].get('inner_ic'),
                        fit_rows=t['fit_rows'], fit_target_months=t['fit_target_months'], train_target_years=list(TRAIN_YEARS),
                        inner_valid_year=INNER_YEAR, settings=bmr.main_run_spec(config), device=args.device,
                        saved_model_gap=gap, created=started.isoformat(), code=_commit(root), inputs_sha256=inputs,
                        model_sha256=_sha(m['raw']))
            print(f"{s}: 학습 행 {t['fit_rows']:,} (목표월 {t['fit_target_months'][0]}~{t['fit_target_months'][1]}), "
                  f"감쇠 span {meta['h3_span']}, 내부 검증 IC {meta['inner_ic']:.4f}, 저장 모델 예측 차이 {gap:.1e}")
            if args.execute:
                raw_path, meta_path = (root / p for p in model_paths(s))
                raw_path.parent.mkdir(parents=True, exist_ok=True)
                if raw_path.exists():
                    raise FileExistsError(f'model_exists_keep_fixed:{raw_path} (지우거나 옮긴 뒤 다시 학습)')
                raw_path.write_bytes(m['raw'])
                meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
                print('저장:', raw_path)
        return 0
    out = {}
    for s in args.sets:
        model = load_saved(root, s)
        pred = predict(prep, model)
        st, ic = self_test(pred)
        live = pred[pred.target_month.between(*LIVE)]
        out[s] = {'model': model, 'self_test': st, 'ic': ic, 'live': live}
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
        if s == FINAL_SET:   # 제출 파일(열 형식은 교수님 답 대기: 지금은 종목·기준월·목표월·점수·월 안 순위)
            o['self_test'][cols].to_csv(folder / 'predictions_self_test.csv', index=False, encoding='utf-8-sig')
            if len(o['live']):
                o['live'][cols].to_csv(folder / 'predictions.csv', index=False, encoding='utf-8-sig')
        o['self_test'].to_csv(folder / f'self_test_with_y_{tag}.csv', index=False, encoding='utf-8-sig')
        o['ic'].rename('ic').to_csv(folder / f'monthly_ic_{tag}.csv', encoding='utf-8-sig')
        meta['sets'][s] = {'model_sha256': o['model']['model_sha256'], 'h3_span': o['model'].get('h3_span'),
                           'self_test_months': int(o['ic'].notna().sum()), 'mean_ic': float(o['ic'].mean()),
                           'icir': float(o['ic'].mean() / o['ic'].std(ddof=1)), 'live_rows': int(len(o['live']))}
    (folder / 'run.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    print('저장:', folder)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
