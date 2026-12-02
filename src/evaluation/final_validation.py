"""최종 모델 설정(config FINAL_MODEL)으로 검증 16 Fold를 실행해 예측·모델·SHAP을 저장한다(2026-12-01).

튜닝(src/evaluation/tuning.py)은 월별 IC만 저장하므로, 포트폴리오·SHAP·강건성 분석에 쓸 예측과 Fold 모델을 여기서 만든다.
설정은 FINAL_MODEL에서만 읽는다: final_config()가 본 실행 설정(BASE_FEATURES.model_input.main_run)을 FINAL_MODEL 값으로 바꾼
config 사본을 주고, 분석 코드(final_analysis·final_robustness·final_leak_check)도 이것을 쓴다.
검증에 쓰는 것은 2021년까지의 표뿐이다. 입력 세트 5개의 IC를 튜닝의 가설별 기여 결과와 비교해 차이를 적는다. 비교할 기록이 없거나 설정이 다르면 멈춘다.

실행: python -m src.evaluation.final_validation <RUN_NAME> [--execute]   (예: main_final, 끊기면 다시 실행해 이어감)
결과: outputs/model_results/jiun/<시각>_<RUN_NAME>_xgb_pairwise_basefeat (monthly_ic.csv, validation_predictions.parquet, models.pkl, SHAP)
"""
from __future__ import annotations

import argparse
import copy
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.evaluation import base_model_runs as bmr
from src.evaluation import model_test as mt
from src.evaluation import tuning

ROOT = Path(__file__).resolve().parents[2]
SETS = ('base', 'base+h1', 'base+h3', 'base+h1+h3', 'base+h1+h3+h4')   # 최종 후보 5개(H2 없음)
AUTHOR = 'jiun'


def load_config(root: Path = ROOT) -> dict:
    return yaml.safe_load((root / 'config/experiment.yaml').read_text(encoding='utf-8'))


def final_input_set(config: dict) -> str:
    return config['FINAL_MODEL']['input_set']


def final_config(config: dict) -> dict:
    """본 실행 설정(main_run)을 FINAL_MODEL 값으로 바꾼 사본. 트리 수가 해마다 선택('yearly')이면 이 코드의 범위가 아니다."""
    f = config['FINAL_MODEL']
    if f['trees'] == 'yearly':
        raise ValueError('final_yearly_trees_not_supported')
    if f['kind'] != 'xgb_pairwise':
        raise ValueError(f"final_kind_not_supported:{f['kind']}")
    ov = dict(f['overrides'])
    cfg = copy.deepcopy(config)
    run = cfg['BASE_FEATURES']['model_input']['main_run']
    final = final_input_set(config)
    run.update(depth=int(f['depth']), learning_rate=float(f['learning_rate']), trees=int(f['trees']), xgb_l2=ov.pop(bmr.XGB_L2_KEY, 0),
               pairwise_pairs=ov, kinds={f['kind']: run['kinds'][f['kind']]}, save_models=True,
               shap={'sets': ['base', final], 'interaction_sets': [final], 'rows': 'outer_validation'})
    return cfg


def overrides(config: dict) -> dict:
    """run_boosting에 넘기는 라이브러리 설정(FINAL_MODEL.overrides 그대로)."""
    return dict(config['FINAL_MODEL']['overrides'])


def prepare(root: Path, config: dict, log=print) -> dict:
    from src.features.h3 import compute_h3_sigma_grid
    mt.check_no_test(config)
    panel = pd.read_parquet(root / config['PATHS']['panel'], columns=['stock_id', 'month', 'return', 'eligible'])
    elig = pd.read_parquet(root / config['PATHS']['eligibility'])
    return bmr.prepare(root, config, 'boosting', input_transform='rank', h3_grid=compute_h3_sigma_grid(panel, elig), log=log)


def tuning_record(root: Path, config: dict, run_name: str) -> dict:
    """비교할 튜닝 기록(가설별 기여 단계). 지금 장치로 잰 기록이 있으면 그것을, 없으면 고를 때의 기록을 쓴다.
    없거나 설정이 다르면 멈춘다(비교 없음 ≠ 통과)."""
    folder = root / 'outputs/tuning' / run_name.replace('main_', '')
    path = folder / f"contribution__{mt.boosting.DEVICES['xgboost']}.json"
    if not path.is_file():
        path = folder / 'contribution.json'
    if not path.is_file():
        raise FileNotFoundError(f'tuning_record_missing:{path.relative_to(root).as_posix()}')
    saved = json.loads(path.read_text(encoding='utf-8'))
    if saved['setting']['overrides'] != overrides(config):
        raise ValueError(f"tuning_setting_differs:{saved['setting']['overrides']}")
    return saved


def check_against_tuning(root: Path, config: dict, run_name: str, results: dict) -> dict:
    """입력 세트별 IC가 튜닝 기록과 같은지. 단위 파일(units/)이 있으면 월별 IC를, 없으면 contribution.json의 평균 IC를 비교한다.
    장치나 GPU 종류가 다르면 값이 조금 다르므로 차이를 적기만 하고 멈추지 않는다."""
    record, device = tuning_record(root, config, run_name), mt.boosting.DEVICES['xgboost']
    saved_on = record.get('device') or record['setting'].get('device', 'cpu')
    means = {r['input_set']: r['mean_ic'] for r in record['table']}
    units, out = root / 'outputs/tuning' / run_name.replace('main_', '') / 'units', {}
    for name, r in results.items():
        set_name = name.split('__')[1]
        (_, p), = r['predictions'].items()
        ic = mt.monthly_ic(r['val_keys'].target_month.to_numpy(), p, r['val_keys'].y.to_numpy()).ic
        path = units / f"contribution__{set_name}{'' if saved_on == 'cpu' else '__' + saved_on}.json"
        if path.exists():
            (_, v), = json.loads(path.read_text(encoding='utf-8'))['results'].items()
            gap, how = float(np.abs(ic.to_numpy() - pd.Series(v['monthly_ic']).reindex(ic.index).to_numpy()).max()), 'monthly_ic'
        elif set_name in means:
            gap, how = abs(float(ic.mean()) - means[set_name]), 'mean_ic'
        else:
            raise ValueError(f'tuning_record_missing:{set_name}')
        diff = float(ic.mean()) - means[set_name] if set_name in means else float('nan')
        out[set_name] = {'max_gap': gap, 'compared': how, 'device': device, 'tuning_device': saved_on, 'mean_ic_diff': diff}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run_name')
    ap.add_argument('--execute', action='store_true')
    a = ap.parse_args(argv)
    config = load_config()
    cfg = final_config(config)
    run = bmr.main_run_spec(cfg)
    print('최종 설정:', {k: config['FINAL_MODEL'][k] for k in ('kind', 'input_set', 'depth', 'learning_rate', 'trees', 'overrides', 'train_window')})
    print('입력 세트:', SETS, '| SHAP:', run['shap']['sets'])
    if config['FINAL_MODEL']['train_window'] != 'expanding':
        raise ValueError('final_validation_supports_expanding_only')
    if not a.execute:
        return 0
    tuning_record(ROOT, config, a.run_name)      # 오래 걸리는 학습 전에 비교할 기록이 있는지 먼저 본다
    started = datetime.now()
    mt.boosting.MAX_TREES = int(run['trees'])
    log = lambda m: print(m, flush=True) if not str(m).startswith('    ') else None
    device = mt.boosting.DEVICES['xgboost']      # 중간 저장은 장치마다 따로(섞이지 않게)
    parts = bmr.parts_dir(ROOT, cfg, author=AUTHOR, run_name=a.run_name if device == 'cpu' else f'{a.run_name}_{device}')
    prep = prepare(ROOT, cfg, log)
    fp = bmr.fingerprint(ROOT, cfg, 'boosting', 'rank')
    fp['code_sha256'].update({f: tuning.code_sha(ROOT / f) for f in tuning.EXTRA_CODE})
    fp['device'] = device
    units = [u for u in bmr.main_units(prep, cfg, ['xgb_pairwise'], log=log) if u[0].split('__')[1] in SETS]
    results = bmr.run_units(units, parts, fp, log=log)
    for name, r in results.items():
        (_, p), = r['predictions'].items()
        ic = mt.monthly_ic(r['val_keys'].target_month.to_numpy(), p, r['val_keys'].y.to_numpy()).ic
        print(f'{name}: 평균 IC {ic.mean():.4f} ICIR {ic.mean() / ic.std(ddof=1):.2f}', flush=True)
    print('튜닝과 비교', check_against_tuning(ROOT, config, a.run_name, results), flush=True)
    shap = bmr.run_units(bmr.shap_units(prep, cfg, results, device='cpu', log=log), parts, fp, log=log)
    saved = bmr.finalize_main(ROOT, cfg, prep, results, shap, author=AUTHOR, run_name=a.run_name, started=started, parts=parts, log=log)
    print('저장', [s['run_dir'] for s in saved], flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
