"""전체 과정을 단계로 실행한다. 단계 목록·순서·예상 시간은 config/pipeline.yaml에 있다.

  python -m src.run_pipeline                                단계 목록과 예상 시간, 실행할 수 있는지 보기(아무것도 실행하지 않음)
  python -m src.run_pipeline --preset predict --execute     저장된 모델로 표를 만들고 예측(약 25분)
  python -m src.run_pipeline --preset reproduce --execute   다시 학습해 저장된 모델과 같은지 확인하고 예측(약 35분)
  python -m src.run_pipeline --preset selection --run rerun --device cpu --execute    모델을 고르는 과정(약 14시간). 저장된 선정 결과는 CPU로 만들었다
  python -m src.run_pipeline --steps models,inputs --run rerun --device cpu --execute 고른 단계만
  python -m src.run_pipeline --all --skip models,inputs,tuning,leak_truncation --execute 전부(모델 선정과 오래 걸리는 단계는 빼고)
  ... --device cpu                                          XGBoost를 CPU로(기본 cuda = GPU). GPU를 못 쓰는데 cuda면 학습 단계에서 멈춘다

- 필요한 입력이 없는 단계는 이유를 적고 건너뛰고, 실패하면 멈춘다. 건너뛴 단계가 있으면(추가 실험 제외) 종료 코드가 1이다.
- {predict}는 지금 저장된 모델·최종 표로 만든 예측 폴더만 쓴다(모델과 입력 표의 해시가 같은 것 가운데 최근). 최신이라는 것만으로 고르지 않는다.
- 모델 선정(1~9)은 2021년까지의 표만 쓴다. 2022년 이후를 쓰는 단계는 '테스트 사용'으로 표시한다.
- 다시 튜닝하려면 --run에 새 이름을 준다. 같은 이름이면 저장된 단위를 다시 쓰며, 코드·입력·설정이 다르면 멈춘다.
  저장된 선정 결과와 다른 장치로 같은 이름의 모델 비교·입력·튜닝(models, inputs, tuning)을 실행하면 그 결과를 덮어쓰게 되므로 시작 전에 멈춘다.
- 추가 실험 결과(outputs/model_results/<칸>/monthly_ic.csv)는 모델·입력마다 2006-01~2021-12의 192개월, 유한한 IC(−1~1), 그 달 채점 종목 수 n이
  공통 채점 표본(133,876행)과 같아야 통과한다. 결과를 run_summary.json에 넣으려면 summary 단계도 함께 실행한다(--steps team_mlp,summary).
기록: outputs/pipeline/<시각>/run.json과 단계별 로그. summary 단계는 outputs/final/run_summary.json을 만든다.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG, RECORDS, SUMMARY = Path('config/pipeline.yaml'), Path('outputs/pipeline'), Path('outputs/final/run_summary.json')
STEP_KEYS = {'name', 'what', 'minutes', 'commands', 'requires', 'uses_test'}
SELECTION_LAST = 'validation'                        # 이 단계까지는 2022년 이후 자료를 쓰지 않는다
TEAM_COLUMNS = ['target_month', 'model', 'input_set', 'n', 'ic']
SELECTION_WRITES = ('models', 'inputs', 'tuning')   # outputs/tuning/<run>의 선정 결과를 새로 쓰는 단계
TEAM_MONTHS = pd.period_range('2006-01', '2021-12', freq='M').astype(str).tolist()


# ---------------------------------------------------------------- 단계

def load(root: Path = ROOT) -> dict:
    """단계 목록을 읽고 규칙을 확인한다. 추가 실험은 team_<이름> 단계로 요약 앞에 놓는다."""
    spec = yaml.safe_load((root / CONFIG).read_text(encoding='utf-8'))
    for s in spec['steps']:
        if set(s) != STEP_KEYS:
            raise ValueError(f"step_keys:{s.get('name')}:{sorted(set(s) ^ STEP_KEYS)}")
    names = [s['name'] for s in spec['steps']]
    if SELECTION_LAST in names and any(s['uses_test'] for s in spec['steps'][:names.index(SELECTION_LAST) + 1]):
        raise ValueError('selection_step_must_not_use_test')
    team = [{'name': f'team_{n}', 'what': f'추가 실험: {n}', 'minutes': None, 'uses_test': False, **t} for n, t in spec['team'].items()]
    cut = names.index('summary') if 'summary' in names else len(names)
    spec['steps'] = [*spec['steps'][:cut], *team, *spec['steps'][cut:]]
    names = [s['name'] for s in spec['steps']]
    if len(names) != len(set(names)):
        raise ValueError('step_names_must_be_unique')
    for p, steps in spec['presets'].items():
        if set(steps) - set(names):
            raise ValueError(f'preset_unknown_steps:{p}:{sorted(set(steps) - set(names))}')
    return spec


def newest(root: Path, pattern: str) -> Path | None:
    """이름이 시각으로 시작하는 폴더 가운데 가장 최근 것."""
    found = sorted(p for p in root.glob(pattern) if p.is_dir())
    return found[-1] if found else None


def current_predict(root: Path, spec: dict) -> Path | None:
    """지금 모델·최종 표로 만든 예측 폴더 가운데 가장 최근 것. 모델이나 표가 다르면(예: 다른 자료로 한 시험) 고르지 않는다."""
    config = yaml.safe_load((root / 'config/experiment.yaml').read_text(encoding='utf-8'))
    f, folders = config['FINAL_MODEL'], sorted((p for p in root.glob(spec['predict']) if (p / 'run.json').is_file()), reverse=True)
    model = root / 'models/final' / f"{f['kind']}__{f['input_set'].replace('+', '_')}.ubj"
    if not folders or not model.is_file():
        return None
    want = sha(model)
    now = {p.relative_to(root).as_posix(): sha(p) for p in (root / config['DATA_PERIOD']['final_dir']).glob('*.parquet')}
    for p in folders:
        r = read(p / 'run.json')
        if r['sets'].get(f['input_set'], {}).get('model_sha256') == want and all(now.get(t) == h for t, h in r['inputs_sha256'].items()):
            return p
    return None


def context(root: Path, spec: dict, run: str) -> dict:
    """명령에 넣을 값. 폴더가 아직 없으면 None."""
    found = {'validation': newest(root, spec['validation'].format(run=run)), 'predict': current_predict(root, spec)}
    return {'run': run, 'out': spec['out'].format(run=run), **{k: None if p is None else p.relative_to(root).as_posix() for k, p in found.items()}}


def fill(text: str, ctx: dict) -> str:
    for k, v in ctx.items():
        text = text.replace('{' + k + '}', '{' + k + '}' if v is None else v)
    return text


def missing_inputs(root: Path, step: dict, ctx: dict) -> list[str]:
    paths = [fill(r, ctx) for r in step['requires']]
    return [p for p in paths if '{' in p or not (root / p).exists()]


def choose(spec: dict, steps: str | None, preset: str | None, everything: bool, skip: str | None) -> list[dict]:
    names = [s['name'] for s in spec['steps']]
    if sum(map(bool, (steps, preset, everything))) != 1:
        raise ValueError('choose_one_of_steps_preset_all')
    if preset and preset not in spec['presets']:
        raise ValueError(f'unknown_preset:{preset}')
    wanted = names if everything else spec['presets'][preset] if preset else [x.strip() for x in steps.split(',')]
    drop = {x.strip() for x in (skip or '').split(',') if x.strip()}
    unknown = [n for n in [*wanted, *drop] if n not in names]
    if unknown:
        raise ValueError(f'unknown_steps:{unknown}')
    return [s for s in spec['steps'] if s['name'] in set(wanted) - drop]


def show(root: Path, spec: dict, steps: list[dict], run: str) -> None:
    ctx, total = context(root, spec, run), 0
    for s in steps:
        miss = missing_inputs(root, s, ctx)
        state = '코드가 아직 없음' if not s['commands'] and s['name'] != 'summary' else '입력 없음: ' + ', '.join(miss) if miss else '실행 가능'
        minutes = '' if s['minutes'] is None else f"{s['minutes']}분"
        total += s['minutes'] or 0
        print(f"{s['name']:<16} {minutes:>6}  {s['what']}{' [테스트 사용]' if s['uses_test'] else ''} <{state}>")
    print(f'\n합계 약 {total}분(CPU에서 잰 시간, GPU는 더 짧다), 실행 이름 {run}')


def run_step(root: Path, step: dict, spec: dict, run: str, log_path: Path, device: str = 'cuda') -> dict:
    ctx = context(root, spec, run)
    if step['name'] == 'summary':
        path = root / SUMMARY
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary(root, spec, run), ensure_ascii=False, indent=1, default=str), encoding='utf-8')
        return {'status': '완료', 'result': SUMMARY.as_posix()}
    if not step['commands']:
        return {'status': '건너뜀', 'reason': '코드가 아직 없음'}
    miss = missing_inputs(root, step, ctx)
    if miss:
        return {'status': '건너뜀', 'reason': '입력 없음: ' + ', '.join(miss)}
    t0, commands = time.perf_counter(), [fill(c, ctx) for c in step['commands']]
    out = {'commands': commands}
    with log_path.open('w', encoding='utf-8') as f:
        for c in commands:
            f.write(f'$ python -m {c}\n')
            f.flush()
            code = subprocess.run([sys.executable, '-B', '-X', 'utf8', '-m', *c.split()], cwd=root, stdout=f, stderr=subprocess.STDOUT,
                                  env={**os.environ, 'XGB_DEVICE': device}).returncode
            if code:
                return {'status': '실패', 'reason': f'종료 코드 {code}: {c}', 'seconds': round(time.perf_counter() - t0), **out}
    out = {'status': '완료', 'seconds': round(time.perf_counter() - t0), **out}
    if step['name'].startswith('team_'):
        try:
            out['team_result'] = team_result(root, step['name'])
        except (OSError, ValueError) as e:
            return {**out, 'status': '실패', 'reason': f'추가 실험 결과 형식: {e}'}
    return out


# ---------------------------------------------------------------- 추가 실험 결과와 실행 요약

@functools.lru_cache(maxsize=None)
def common_counts(root: Path) -> dict:
    """공통 채점 표본(2006~2021, 다음 달 수익률이 있는 전 종목, 133,876행)의 목표월별 종목 수. README 12절의 코드와 같은 함수로 센다(약 1분)."""
    from src.evaluation import final_validation as fv, model_test as mt
    config = fv.load_config(root)
    keys = mt.validation_rows(fv.prepare(root, config, log=lambda m: None), config)
    return {str(k): int(v) for k, v in keys.groupby('target_month').size().items()}


def team_result(root: Path, name: str, counts: dict | None = None) -> list[dict]:
    """outputs/model_results/<칸>/monthly_ic.csv를 확인하고 모델·입력별 평균을 낸다(2026-12-02 통과 조건 강화).
    통과 조건: 열, 모델·입력 이름이 있음(결측·빈 칸·공백만은 실패), 중복 없음, 모델·입력마다 192개월 전부, IC가 유한하고 −1~1,
    달마다 n이 공통 채점 표본의 종목 수와 같음. n은 model_test.monthly_ic가 내는 그 달 채점 종목 수다. counts를 주지 않으면 공통 표본에서 센다.
    평가 표본은 공통 함수(validation_rows)로 만들고, 이 자동 검사는 달별 채점 종목 수를 대조한다. 종목·목표월 키는 팀원 결과를 합칠 때
    predictions.parquet로 한 번 대조한다(README 12절)."""
    d = pd.read_csv(root / 'outputs/model_results' / name.removeprefix('team_') / 'monthly_ic.csv', dtype={'target_month': str})
    if d.empty:
        raise ValueError('empty_file')
    if not set(TEAM_COLUMNS) <= set(d.columns):
        raise ValueError(f'columns_missing:{sorted(set(TEAM_COLUMNS) - set(d.columns))}')
    names = d[['model', 'input_set']].astype('string').apply(lambda c: c.str.strip())
    if names.isna().any().any() or names.eq('').any().any():
        raise ValueError('model_and_input_set_must_be_named')
    if d.duplicated(['target_month', 'model', 'input_set']).any():
        raise ValueError('duplicate_rows')
    if not d.target_month.isin(TEAM_MONTHS).all():
        raise ValueError('months_outside_2006_2021')
    ic = pd.to_numeric(d.ic, errors='coerce')
    if not (np.isfinite(ic) & ic.abs().le(1)).all():
        raise ValueError('ic_must_be_finite_within_-1_1')
    for (m, s), g in d.groupby(['model', 'input_set']):
        if len(g) != len(TEAM_MONTHS):
            raise ValueError(f'months_must_be_192:{m}:{s}:{len(g)}')
    want = d.target_month.map(common_counts(root) if counts is None else counts)
    differ = d[pd.to_numeric(d.n, errors='coerce').ne(want)]
    if len(differ):
        raise ValueError(f'n_differs_from_common_sample:{len(differ)}_rows:first_{differ.target_month.iloc[0]}')
    return [{'model': m, 'input_set': s, 'months': len(g), 'mean_ic': float(g.ic.mean()), 'icir': float(g.ic.mean() / g.ic.std(ddof=1))}
            for (m, s), g in d.groupby(['model', 'input_set'])]


def selection_device(root: Path, run: str) -> str | None:
    """outputs/tuning/<run>의 저장된 선정 결과를 만든 장치(없으면 None)."""
    for n in ('seeds', 'options', 'grid'):
        chosen = (read(root / 'outputs/tuning' / run / f'{n}.json') or {}).get('chosen') or {}
        if chosen.get('device'):
            return chosen['device']
    return None


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def code_sha(root: Path) -> str:
    """src와 config의 내용 해시 하나(줄바꿈 차이는 무시). 어떤 코드로 만든 결과인지 남긴다."""
    h = hashlib.sha256()
    for f in sorted([*(root / 'src').rglob('*.py'), *(root / 'config').glob('*.yaml'), *(root / 'config').glob('*.json')]):
        h.update(f.relative_to(root).as_posix().encode() + hashlib.sha256(f.read_bytes().replace(b'\r\n', b'\n')).digest())
    return h.hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None


def prediction_files(folder: Path) -> dict:
    """예측 폴더의 제출 파일 해시. 2026년 여섯 달이 다 없으면 predictions_partial.csv만 생기므로 그것도 적는다(2026-12-02)."""
    out = {}
    for name in ('predictions_self_test.csv', 'predictions.csv', 'predictions_partial.csv'):
        f = folder / name
        if f.is_file():
            out[name] = sha(f)
    if 'predictions.csv' not in out:
        out['predictions.csv'] = ('없음(2026년이 여섯 달 중 일부만 있어 predictions_partial.csv로 저장)' if 'predictions_partial.csv' in out
                                  else '없음(2026년 자료가 있을 때만 만든다)')
    return out


def summary(root: Path, spec: dict, run: str) -> dict:
    """이미 저장된 결과를 모으기만 한다(계산·학습 없음). 없는 항목은 missing에 경로를 적고, 경로는 프로젝트 안의 상대 경로만 쓴다."""
    config = yaml.safe_load((root / 'config/experiment.yaml').read_text(encoding='utf-8'))
    final, ctx = config['FINAL_MODEL'], context(root, spec, run)
    rel = lambda p: p.relative_to(root).as_posix()
    packages = {}
    for line in (root / 'requirements.txt').read_text(encoding='utf-8').splitlines():
        name = line.split('==')[0].strip()
        if name and not name.startswith('#'):
            try:
                packages[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                packages[name] = None
    tables = [*sorted((root / config['DATA_PERIOD']['final_dir']).glob('*.parquet')),
              *(root / config['PATHS'][k] for k in ('panel', 'eligibility', 'trading_days', 'asof', 'h1_components', 'mom', 'h1', 'h3', 'h2', 'h4',
                                                    'base_features'))]
    out = {'created': datetime.now().isoformat(timespec='seconds'), 'run': run,
           'environment': {'python': platform.python_version(), 'system': platform.system(), 'packages': packages},
           'code_sha256': code_sha(root), 'tables_sha256': {rel(p): sha(p) if p.is_file() else None for p in tables}}

    stem = root / 'models/final' / f"{final['kind']}__{final['input_set'].replace('+', '_')}"
    meta, raw = read(stem.with_suffix('.json')), stem.with_suffix('.ubj')
    out['model'] = {'missing': rel(raw)} if meta is None or not raw.is_file() else {
        'file': rel(raw), 'sha256': sha(raw), 'same_as_record': sha(raw) == meta['model_sha256'], 'settings': final, 'device': meta.get('device'), 'h3_span': meta['h3_span'],
        'fit_rows': meta['fit_rows'], 'fit_target_months': meta['fit_target_months'], 'h3_chosen_on': meta['inner_valid_year']}

    folder = root / 'outputs/tuning' / run
    seeds, windows, parts = (read(folder / f'{n}.json') for n in ('seeds', 'windows', 'contribution'))
    parts = read(folder / f"contribution__{(meta or {}).get('device')}.json") or parts      # 최종 모델의 장치로 잰 기여가 있으면 그것
    out['selection'] = {'missing': rel(folder)} if not (seeds and windows and parts) else {
        'folder': rel(folder), 'chosen': seeds['chosen'], 'five_seed_mean_ic': seeds['mean'], 'train_window': windows['highest'],
        'contribution': {h: {k: v[k] for k in ('with', 'without', 'diff', 't', 'holm_p')} for h, v in parts['tests'].items()}}

    out['validation'] = {'missing': spec['validation'].format(run=run)}
    if ctx['validation']:
        d = pd.read_csv(root / ctx['validation'] / 'monthly_ic.csv')
        out['validation'] = {'folder': ctx['validation'], **{s: {'months': int(g.ic.notna().sum()), 'mean_ic': float(g.ic.mean()),
                             'icir': float(g.ic.mean() / g.ic.std(ddof=1))} for s, g in d[d.scope.eq('full')].groupby('input_set')}}

    out['predictions'] = {'missing': spec['predict']}
    p = read(root / ctx['predict'] / 'run.json') if ctx['predict'] else None
    if p:
        out['predictions'] = {'folder': ctx['predict'], 'data_end': p['data_end'],
                              **{s: {k: v.get(k) for k in ('self_test_months', 'mean_ic', 'icir', 'model_sha256', 'live_target_months')}
                                 for s, v in p['sets'].items()}}
        out['predictions'].update(prediction_files(root / ctx['predict']))
        out['predictions']['top_copies'] = {n: '없음' if not (root / n).is_file() else '같음' if sha(root / n) == out['predictions'][n] else '다름'
                                            for n in ('predictions_self_test.csv', 'predictions.csv', 'predictions_partial.csv')
                                            if (root / ctx['predict'] / n).is_file()}   # 프로젝트 맨 위 사본이 이 예측 폴더와 같은지

    a = root / spec['out'].format(run=run)
    cut, labels, proc, annual = (read(a / f'{n}.json') for n in ('truncation', 'leak_check', 'procedure_check', 'annual_check'))
    out['leak_checks'] = {
        'truncation_violations': cut and {m: sum(sum(x['violations'].values()) for x in v['tables'].values()) for m, v in cut.items()},
        'labels_ic': labels and {k: v['mean_ic'] for k, v in labels.items()},
        'fold_violations': proc and proc['A_fold_boundaries']['violations'],
        'final_model_same_without_test_targets': proc and proc['D_final_model_ignores_test_targets']['same_hash'],
        'annual': annual and {k: v for k, v in annual.items() if isinstance(v, int)}}
    out['team'] = {}
    for s in spec['steps']:
        if s['name'].startswith('team_'):
            try:
                out['team'][s['name']] = team_result(root, s['name'])
            except FileNotFoundError:
                out['team'][s['name']] = 'missing'
            except ValueError as e:
                out['team'][s['name']] = f'format_error:{e}'
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--steps', help='단계 이름(쉼표)')
    ap.add_argument('--preset', help='묶음 이름')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--skip', help='뺄 단계(쉼표)')
    ap.add_argument('--run', default=None, help='실행 이름(기본 config/pipeline.yaml의 run)')
    ap.add_argument('--device', choices=['cuda', 'cpu'], default='cuda', help='XGBoost 장치(기본 cuda = GPU). LightGBM은 항상 CPU')
    ap.add_argument('--execute', action='store_true')
    a = ap.parse_args(argv)
    spec = load(ROOT)
    run = a.run or spec['run']
    if not run.replace('_', '').replace('-', '').isalnum():
        raise ValueError('run_name_letters_digits_only')
    picked = bool(a.steps or a.preset or a.all)
    steps = choose(spec, a.steps, a.preset, a.all, a.skip) if picked else spec['steps']
    show(ROOT, spec, steps, run)
    stored, writes = selection_device(ROOT, run), [s['name'] for s in steps if s['name'] in SELECTION_WRITES]
    if picked and a.execute and writes and stored and stored != a.device:
        print(f"\n멈춤: {', '.join(writes)} 단계가 저장된 선정 결과(outputs/tuning/{run}, {stored}로 만듦)를 {a.device} 결과로 덮어쓴다."
              f" 다시 돌리려면 --run에 새 이름을 주고, 같은 표를 다시 만들려면 --device {stored}를 붙인다.")
        return 1
    if not (picked and a.execute):
        print('묶음:', '; '.join(f"{k} = {', '.join(v)}" for k, v in spec['presets'].items()))
        print('실행하려면 --steps·--preset·--all 가운데 하나와 --execute를 붙인다.')
        return 0
    started = datetime.now()
    folder = ROOT / RECORDS / started.strftime('%Y%m%dT%H%M%S')
    folder.mkdir(parents=True, exist_ok=False)
    record = {'started': started.isoformat(timespec='seconds'), 'run': run, 'device': a.device, 'code_sha256': code_sha(ROOT), 'steps': {}}
    failed, skipped = False, []
    for s in steps:
        print(f"\n[{datetime.now():%H:%M}] {s['name']} 시작", flush=True)
        r = record['steps'][s['name']] = run_step(ROOT, s, spec, run, folder / f"{s['name']}.log", a.device)
        (folder / 'run.json').write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f"[{datetime.now():%H:%M}] {s['name']} {r['status']}" + (f" ({r['seconds']}초)" if 'seconds' in r else '')
              + (f" — {r['reason']}" if r.get('reason') else ''), flush=True)
        if r['status'] == '건너뜀' and not s['name'].startswith('team_'):
            skipped.append(s['name'])
        if r['status'] == '실패':
            failed = True
            break
    print('\n건너뛴 필수 단계:', ', '.join(skipped) or '없음', '| 기록:', folder.relative_to(ROOT).as_posix())
    return int(failed or bool(skipped))


if __name__ == '__main__':
    raise SystemExit(main())
