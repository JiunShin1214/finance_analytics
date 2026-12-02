"""모델 선정(2026-11-30 사용자 확정): 모델 비교 → 입력 → 모델·학습률·트리 수 → 규제·잎·추출 → 시드 5개로 확인 → 가설의 몫 → 학습 창 → 최종 설정 확인.

후보와 규칙은 돌리기 전에 config MODEL_SELECTION에 고정했다. 규칙은 하나: 검증(2006~2021, 16 Fold, 192개월) 평균 IC가 가장 높은 것
(같으면 트리가 적은 쪽, 해마다 선택은 마지막). 테스트 기간은 열지 않는다(mt.check_no_test).

단계(앞 단계 결과를 읽어 다음 단계가 이어진다)
  models       baseline·모델 비교: 선형(OLS·Ridge·Huber) → XGB 회귀(제곱 손실·Huber) → 순위 모델 3개를 같은 16 Fold에서 비교한다
               (입력은 후보의 처음=baseline과 마지막, 트리는 시작 설정). 순위 모델 3개가 다음 단계의 후보이고, 이 단계에서는 고르지 않는다.
  inputs       시작 설정(깊이 3·학습률 0.01·트리 500)으로 순위 모델 3개 × 입력(후보 5개, H2를 더한 2개는 보여 주기만). 후보 표 전체 1등의 입력을 쓴다.
  grid         고른 입력으로 순위 모델 3개 × 학습률 × 트리 수(한 번 학습에서 트리 수별 예측을 모두 만든다, 해마다 선택 포함).
  options      1등 모델에서 L2 → 잎 최소 크기 → 행·입력 추출 순서로 하나씩(쌍은 8개 유지, MODEL_SELECTION_SKIP). 더 높으면 바꾸고 다음으로.
  seeds        시작 설정(grid 1등)과 options를 거친 설정을 시드 0~4로 비교해 다섯 시드 평균이 높은 쪽을 쓴다(2026-12-01 사용자). 시드는 0 그대로.
  contribution 최종 설정으로 입력을 바꾸어 가설의 몫을 본다(H2·가설 변수만은 비교용). 입력은 다시 고르지 않는다.
  windows      확정한 모델의 설정(트리 수 포함)을 그대로 두고 학습 창만 바꾸어 비교한다(2026-12-01 사용자, 최종 테스트 전): 확장창, 이동창
               직전 10·5년, 2013년까지 한 번 학습해 2014~2021을 예측(테스트가 재학습 없이 4년을 예측하므로 같은 달끼리 비교).
  check        고른 설정(seeds.json·windows.json)과 config FINAL_MODEL(고정한 최종 모델)이 같은지 확인한다. 다르면 옮겨 적을 값을 보여 주고 멈춘다.

실행(오래 걸린다, 예상 시간은 config 주석): 끊기면 같은 명령으로 이어진다.
  python -m src.evaluation.tuning inputs --run final            (계획과 예상 시간만 보여 줌)
  python -m src.evaluation.tuning inputs --run final --execute
  python -m src.evaluation.tuning all --run final --execute     (models부터 windows까지 차례로)
  python -m src.evaluation.tuning check --run final             (최종 설정 확인, 바로 끝난다)
  python -m src.evaluation.tuning report --run final            (끝난 단계의 표)
장치: XGBoost는 --device cuda(기본) 또는 cpu, LightGBM은 항상 CPU. XGBoost는 장치에 따라 예측이 조금 달라 한 단계 안에서는 같은 장치로만
비교한다. options부터 장치를 바꾸면 시작 설정을 그 장치로 다시 재고, 그 뒤 단계는 options와 같은 장치여야 한다.
출력: outputs/tuning/<run>/ — units/*.json(단위별 월별 IC), <단계>.json(표·고른 값), report.md
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.evaluation import base_model_runs as bmr
from src.evaluation import model_test as mt
from src.evaluation import validation_analysis as va
from src.models import boosting

ROOT = Path(__file__).resolve().parents[2]
OUT = Path('outputs/tuning')
STEPS = ('models', 'inputs', 'grid', 'options', 'seeds', 'contribution', 'windows')
CONFIG_SECTIONS = ('MODEL_SELECTION', 'MODEL_GRID', 'BASE_FEATURES')   # 단위 재사용 조건에 넣는 config 절
# 단위 재사용 조건에 넣는 계산 코드: 모델·학습(bmr.CODE_FILES)에 H3 변동성, 정답 결합, 기간 구분을 더한다.
# 이 파일은 단위를 계산하는 함수만 넣는다(unit_code_sha): 표 모양을 고쳤다고 저장된 단위를 버리지 않게.
EXTRA_CODE = ['src/evaluation/expanding_window.py', 'src/features/h3.py', 'src/models/interface.py', 'src/preprocessing/panel.py']
NAMES = {'xgb_pairwise': 'XGB pairwise', 'xgb_rankreg': 'XGB 순위 회귀', 'lgb_rankreg': 'LGB 순위 회귀'}
# 모델 비교에만 쓰는 모델: 이름 → (모델, 정답, 손실). 선형의 입력은 1·99% 윈저 뒤 월별 z, 시장 공통 변수는 빼고(같은 달 값이 모두 같음)
LINEAR = {'OLS': ('ols', 'monthly_zscore', 'mse'), 'Ridge': ('ridge', 'monthly_zscore', 'mse'),
          '선형(Huber)': ('ols', 'monthly_zscore', 'huber_sigma135')}
REGRESSION = {'XGB 회귀': ('xgb_reg', 'monthly_zscore', 'mse'), 'XGB 회귀(Huber)': ('xgb_reg', 'monthly_zscore', 'huber_sigma135')}


# ---------------------------------------------------------------- 설정

def spec_of(config: dict) -> dict:
    return config['MODEL_SELECTION']


def input_sets() -> dict:
    """base_model_runs의 입력 세트 7개 + 가설 변수만 넣은 비교용 2개."""
    sets = dict(bmr.input_sets('boosting'))
    base = set(sets['base'])
    sets['h1+h3'] = [c for c in sets['base+h1+h3'] if c not in base]
    sets['h1+h3+h4'] = [c for c in sets['base+h1+h3+h4'] if c not in base]
    return sets


def target_loss(kind: str) -> tuple[str, str]:
    k = boosting.KINDS[kind]
    return k['targets'][0], k['losses'][0]


def grid_of(config: dict) -> dict[float, list[int]]:
    """학습률 → 트리 수 후보(config 순서)."""
    return {float(lr): [int(t) for t in trees] for lr, trees in spec_of(config)['grid'].items()}


def base_overrides(config: dict, kind: str) -> dict:
    """모든 단계에서 시작하는 라이브러리 설정: pairwise만 쌍 방식(표본 8개)과 시드 0."""
    return dict(spec_of(config)['pairwise_pairs']) if kind == 'xgb_pairwise' else {}


def sampling_overrides(kind: str, rows: float, cols: float) -> dict:
    """행·입력 추출 비율을 라이브러리 이름으로. 1.0이면 넣지 않는다."""
    out = {}
    if boosting.KINDS[kind]['library'] == 'xgboost':
        if rows < 1:
            out['subsample'] = rows
        if cols < 1:
            out['colsample_bytree'] = cols
    else:
        if rows < 1:
            out.update(bagging_fraction=rows, bagging_freq=1)
        if cols < 1:
            out['feature_fraction'] = cols
    return out


def l2_overrides(kind: str, value: float) -> dict:
    return {'lambda': value} if boosting.KINDS[kind]['library'] == 'xgboost' else {'lambda_l2': value}


def leaf_overrides(kind: str, rows: int, hessian_per_row: float | None) -> dict:
    """잎 최소 크기. LightGBM은 행 수 그대로, XGBoost는 헤시안 합(순위 회귀는 행당 1, pairwise는 잰 값 × 행 수)."""
    if boosting.KINDS[kind]['library'] == 'lightgbm':
        return {'min_data_in_leaf': int(rows)}
    if kind == 'xgb_pairwise':
        if hessian_per_row is None:
            raise ValueError('hessian_per_row_required')
        return {'min_child_weight': float(rows * hessian_per_row)}
    return {'min_child_weight': float(rows)}


def pair_overrides(current: dict, pairs) -> dict:
    """쌍 개수. 'all'이면 한 달의 모든 쌍(boosting 기본 topk), 숫자면 표본 쌍."""
    rest = {k: v for k, v in current.items() if not k.startswith('lambdarank_')}
    if pairs == 'all':
        return rest
    return {**rest, 'lambdarank_pair_method': 'mean', 'lambdarank_num_pair_per_sample': int(pairs)}


def window_folds(config: dict, window) -> list[dict] | None:
    """학습 창 → Fold 목록. 'expanding'이면 None(기본 16 Fold), 정수 W면 내부 검증 직전 W년만 학습(2001년보다 앞이면 2001년부터),
    'fixed_<Y>'면 내부 검증 Y년인 모델 하나로 Y+1~2021을 예측(Fold마다 같은 모델)."""
    if window == 'expanding':
        return None
    plan = mt.plan_folds(config['MODEL_GRID'])
    if isinstance(window, int):
        out = []
        for f in plan:
            lo = max(f['train_years'][0], f['valid_year'] - 1 - window)
            out.append({**f, 'train_years': (lo, f['valid_year'] - 2), 'inner_train_years': f['valid_year'] - 1 - lo})
        return out
    inner = int(str(window).removeprefix('fixed_'))
    start = plan[0]['train_years'][0]
    return [{**f, 'train_years': (start, inner - 1), 'inner_valid_year': inner, 'inner_train_years': inner - start}
            for f in plan if f['valid_year'] > inner]


def scale_regularization(overrides: dict, ratio: float) -> dict:
    """헤시안 크기가 ratio배인 쌍 방식으로 바꿀 때 L2·잎 최소 크기를 같은 세기로 맞춘다."""
    return {k: float(v * ratio) if k in ('lambda', 'min_child_weight') else v for k, v in overrides.items()}


# ---------------------------------------------------------------- 단위 실행과 저장

def device_of(kind: str, device: str) -> str:
    return device if boosting.KINDS[kind]['library'] == 'xgboost' else 'cpu'


def code_sha(path: Path) -> str:
    """줄바꿈(Windows CRLF, Colab LF)이 달라도 같은 코드면 같은 값."""
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def unit_code_sha() -> str:
    """단위 하나를 계산하는 함수들의 코드 해시."""
    parts = (input_sets, target_loss, window_folds, device_of, Runner.prep.fget, Runner.unit, Runner.linear_unit, Runner.hessian_per_row,
             summarize)
    return hashlib.sha256('\n'.join(inspect.getsource(f) for f in parts).encode()).hexdigest()


def fingerprint(root: Path, config: dict) -> dict:
    """단위 재사용 조건: 관련 config 절·계산 코드·입력 표가 같아야 한다."""
    part = {k: config.get(k) for k in CONFIG_SECTIONS}
    inputs = [config['PATHS'][k] for k in ('panel', 'eligibility', 'h1_components', 'base_features', 'h2', 'h4')]
    code = {f: code_sha(root / f) for f in [*bmr.CODE_FILES, *EXTRA_CODE]}
    return {'code_sha256': {**code, 'tuning_unit': unit_code_sha()}, 'inputs_sha256': {f: bmr._sha(root / f) for f in inputs},
            'config_sha256': hashlib.sha256(yaml.safe_dump(part, sort_keys=True, allow_unicode=True).encode()).hexdigest()}


class Runner:
    """단위 하나 = 종류 × 입력 × 학습률 × 라이브러리 설정. 전처리는 처음 계산할 때 한 번만 한다."""

    def __init__(self, root: Path, config: dict, folder: Path, *, device: str = 'cpu', log=print):
        self.root, self.config, self.folder, self.device, self.log = root, config, folder, device, log
        self.units = folder / 'units'
        self.units.mkdir(parents=True, exist_ok=True)
        self.fp = fingerprint(root, config)
        self._prep = {}

    def prepared(self, family: str) -> dict:
        """입력 준비(종류마다 처음 한 번): 부스팅은 월별 순위, 선형은 1·99% 윈저 뒤 월별 z."""
        if family not in self._prep:
            from src.features.h3 import compute_h3_sigma_grid
            mt.check_no_test(self.config)
            paths = self.config['PATHS']
            panel = pd.read_parquet(self.root / paths['panel'], columns=['stock_id', 'month', 'return', 'eligible'])
            elig = pd.read_parquet(self.root / paths['eligibility'])
            self._prep[family] = bmr.prepare(self.root, self.config, family, input_transform='rank' if family == 'boosting' else 'winsor_zscore',
                                             h3_grid=compute_h3_sigma_grid(panel, elig), log=self.log)
        return self._prep[family]

    @property
    def prep(self) -> dict:
        return self.prepared('boosting')

    def saved(self, name: str, unit_spec: dict) -> dict | None:
        """저장된 단위의 결과(없으면 None). 조건이 다르면 멈춘다."""
        path = self.units / f'{name}.json'
        if not path.exists():
            return None
        saved, want = json.loads(path.read_text(encoding='utf-8')), {'fingerprint': self.fp, 'spec': unit_spec}
        if {k: saved[k] for k in want} != json.loads(json.dumps(want)):
            raise ValueError(f'tuning_unit_differs:{name} — 설정·코드·입력이 저장 때와 다르다. 새 --run 이름으로 시작할 것')
        self.log(f'  {name}: 저장된 결과 사용')
        return saved['results']

    def store(self, name: str, unit_spec: dict, out: dict, t0: float) -> dict:
        path, seconds = self.units / f'{name}.json', round(time.perf_counter() - t0)
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps({'fingerprint': self.fp, 'spec': unit_spec, 'results': out, 'seconds': seconds,
                                   'saved': datetime.now().isoformat(timespec='seconds')}, ensure_ascii=False), encoding='utf-8')
        tmp.replace(path)
        best = pick(list(out.items()))
        self.log(f'[{datetime.now():%H:%M}] {name}: 끝 {seconds}초, 가장 높은 것 {best[0]} IC {best[1]["mean_ic"]:.4f}')
        return out

    def linear_unit(self, name: str, *, model: str, target: str, loss: str, input_set: str) -> dict:
        """선형 모델 하나(모델 비교에만 쓴다). 반환: {'-': 요약}."""
        columns = bmr.input_sets('linear')[input_set]
        unit_spec = {'model': model, 'target': target, 'loss': loss, 'input_set': input_set, 'columns': columns}
        done = self.saved(name, unit_spec)
        if done is not None:
            return done
        t0 = time.perf_counter()
        res = mt.run_linear(self.prepared('linear'), self.config, settings=[(model, target, loss)], sets={input_set: columns}, log=lambda m: None)
        (_, pred), = res['predictions'].items()
        vk, sel = res['val_keys'], res['selections']
        ic = mt.monthly_ic(vk.target_month.to_numpy(), pred, vk.y.to_numpy()).ic
        return self.store(name, unit_spec, {'-': {
            'mean_ic': float(ic.mean()), 'icir': float(ic.mean() / ic.std(ddof=1)), 'positive_share': float((ic > 0).mean()),
            'train_ic': float(sel.train_ic.mean()), 'monthly_ic': {str(k): float(v) for k, v in ic.items()}}}, t0)

    def unit(self, name: str, *, kind: str, input_set: str, lr: float, trees: list[int], overrides: dict, max_trees: int | None = None,
             yearly: bool = True, window='expanding', target: str | None = None, loss: str | None = None) -> dict:
        """반환: {'t<트리 수>' 또는 'yearly': 요약}. 저장된 단위는 같은 조건일 때만 다시 쓴다."""
        depth = int(spec_of(self.config)['depth'])
        limit = int(max_trees or max(trees))
        device = device_of(kind, self.device)
        name = name if device == 'cpu' else f'{name}__{device}'
        unit_spec = {'kind': kind, 'input_set': input_set, 'columns': input_sets()[input_set], 'depth': depth, 'learning_rate': lr,
                     'trees': [int(t) for t in trees], 'max_trees': limit, 'overrides': dict(overrides), 'yearly': bool(yearly),
                     'device': device}
        if window != 'expanding':   # 확장창 단위의 저장 형식은 그대로 둔다
            unit_spec['window'] = window
        if target is not None:      # 정답·손실을 고를 수 있는 회귀(모델 비교)
            unit_spec.update(target=target, loss=loss)
        done = self.saved(name, unit_spec)
        if done is not None:
            return done
        prep = self.prep
        t0 = time.perf_counter()
        self.log(f'[{datetime.now():%H:%M}] {name}: 시작(트리 {limit}개, 입력 {len(unit_spec["columns"])}개)')
        boosting.MAX_TREES = limit
        if target is None:
            target, loss = target_loss(kind)
        res = mt.run_boosting(prep, self.config, kind, phase='basefeat', settings=[(kind, target, loss, depth, lr)],
                              sets={input_set: unit_spec['columns']}, overrides=dict(overrides) or None, fixed_trees=trees,
                              folds=window_folds(self.config, window), keep_models=False, device=device, log=lambda m: None)
        return self.store(name, unit_spec, summarize(res, trees, yearly), t0)

    def hessian_per_row(self, *, input_set: str, overrides: dict, lr: float, trees: int) -> float:
        """pairwise 학습에서 행 하나의 헤시안(마지막 Fold 학습 행, 트리마다 뿌리 cover ÷ 행 수의 중앙값). 잎 최소 크기를 행 수로 읽기 위해.
        XGBoost는 점수 차이로 쌍 무게를 나누어 첫 트리(1.0)와 그 뒤(수십)가 크게 달라서, 실제로 쓰는 트리 수만큼 학습해 중앙값을 쓴다.
        잎·L2 제한은 빼고 잰다(제한이 걸린 값으로 재면 순환한다)."""
        free = {k: v for k, v in overrides.items() if k not in ('min_child_weight', 'lambda', 'subsample', 'colsample_bytree')}
        key = {'fingerprint': self.fp, 'input_set': input_set, 'overrides': free, 'device': self.device, 'learning_rate': lr, 'trees': int(trees)}
        mode = 'mean' if free.get('lambdarank_pair_method') == 'mean' else 'all'
        path = self.units / f'hessian_per_row__{self.device}__{mode}{free.get("lambdarank_num_pair_per_sample", "")}.json'
        if path.exists():
            saved = json.loads(path.read_text(encoding='utf-8'))
            if {k: saved[k] for k in key} == json.loads(json.dumps(key)):
                return float(saved['value'])
        import xgboost as xgb
        prep, data = self.prep, self.prep['data']
        fold = mt.plan_folds(self.config['MODEL_GRID'])[-1]
        year = data.year.to_numpy()
        lo, hi = fold['train_years']
        rows = data.train.to_numpy(bool) & (year >= lo) & (year <= hi)
        ctx = mt.FoldContext(data, rows, data.train.to_numpy(bool) & (year == fold['inner_valid_year']))
        cols = mt._columns(input_sets()[input_set], mt.boosting_labels(prep)[0], None)
        X, y = ctx.X(cols, 'fit'), boosting._check_label('xgb_pairwise', ctx.y('decile'))
        groups = boosting._groups(ctx.m_fit)
        d = xgb.DMatrix(X, label=y, qid=np.repeat(np.arange(len(groups)), groups))
        params = boosting.xgb_params('xgb_pairwise', 'pairwise', int(spec_of(self.config)['depth']), lr, device=self.device, overrides=free)
        tree = xgb.train(params, d, int(trees)).trees_to_dataframe()
        per_row = tree.loc[tree.Node.eq(0), 'Cover'].to_numpy(float) / len(y)
        value = float(np.median(per_row))
        path.write_text(json.dumps({**key, 'value': value, 'first_tree': float(per_row[0]), 'min': float(per_row.min()),
                                    'max': float(per_row.max()), 'rows': int(len(y))}, ensure_ascii=False), encoding='utf-8')
        return value


def summarize(res: dict, trees: list[int], yearly: bool) -> dict:
    """run_boosting 결과 → {'t500': {...}, 'yearly': {...}}. IC는 전체 예측 종목 기준 월별 Spearman."""
    vk, sel, out = res['val_keys'], res['selections'], {}
    months, y = vk.target_month.to_numpy(), vk.y.to_numpy()
    for cid, pred in res['predictions'].items():
        hp = mt.split_config_id(cid)['hparams']
        tail = hp.rsplit('_t', 1)[-1] if '_t' in hp else ''
        n = int(tail) if tail.isdigit() and int(tail) in trees else None
        if n is None and not yearly:
            continue
        rows = sel[sel.hparams.eq(hp)]
        if not np.isfinite(pred).all():
            raise ValueError(f'prediction_missing:{cid}')
        t = mt.monthly_ic(months, pred, y)
        ic = t.ic.where(t.reason.ne('constant_score'), 0.0) if 'reason' in t else t.ic
        out['yearly' if n is None else f't{n}'] = {
            'mean_ic': float(ic.mean()), 'icir': float(ic.mean() / ic.std(ddof=1)), 'positive_share': float((ic > 0).mean()),
            'train_ic': float(rows.train_ic.mean()), 'trees_by_year': [int(v) for v in rows.trees],
            'h3_by_year': [None if pd.isna(v) else str(v) for v in rows.h3_label],
            'monthly_ic': {str(k): float(v) for k, v in ic.items()}}
    return out


def trees_key(label: str) -> int:
    """고를 때의 순서: 트리 적은 쪽이 먼저, 해마다 선택은 맨 뒤."""
    return int(label[1:]) if label.startswith('t') and label[1:].isdigit() else 10 ** 9


def pick(rows: list[tuple]) -> tuple:
    """(이름들, 요약) 가운데 평균 IC 1등. 정확히 같으면 트리 적은 쪽. 이름의 마지막 칸이 트리 이름."""
    def label(key):
        return key[-1] if isinstance(key, tuple) else key
    return max(rows, key=lambda r: (r[1]['mean_ic'], -trees_key(label(r[0]))))


# ---------------------------------------------------------------- 단계

def write(folder: Path, step: str, body: dict) -> dict:
    (folder / f'{step}.json').write_text(json.dumps({'step': step, 'saved': datetime.now().isoformat(timespec='seconds'), **body},
                                                    ensure_ascii=False, indent=1), encoding='utf-8')
    return body


def read(folder: Path, step: str) -> dict:
    path = folder / f'{step}.json'
    if not path.exists():
        raise FileNotFoundError(f'먼저 끝내야 하는 단계: {step}')
    return json.loads(path.read_text(encoding='utf-8'))


def light(v: dict) -> dict:
    return {k: v[k] for k in ('mean_ic', 'icir', 'positive_share', 'train_ic')}


def step_models(run: Runner) -> dict:
    """baseline·모델 비교. 트리 모델은 시작 설정(깊이·학습률·트리 수)으로, 입력은 후보의 처음(baseline)과 마지막."""
    s = spec_of(run.config)
    lr, n = float(s['start']['learning_rate']), int(s['start']['trees'])
    table, tests = [], {}
    for input_set in (s['input_candidates'][0], s['input_candidates'][-1]):
        res = {label: run.linear_unit(f'models__{input_set}__{m}_{loss}', model=m, target=t, loss=loss, input_set=input_set)['-']
               for label, (m, t, loss) in LINEAR.items()}
        for label, (kind, t, loss) in REGRESSION.items():
            res[label] = run.unit(f'models__{input_set}__{kind}_{loss}', kind=kind, input_set=input_set, lr=lr, trees=[n], overrides={},
                                  yearly=False, target=t, loss=loss)[f't{n}']
        for kind in s['kinds']:
            res[NAMES[kind]] = run.unit(f'models__{input_set}__{kind}', kind=kind, input_set=input_set, lr=lr, trees=[n],
                                        overrides=base_overrides(run.config, kind), yearly=False)[f't{n}']
        best = max(res, key=lambda k: res[k]['mean_ic'])
        ics = {k: pd.Series(v['monthly_ic']) for k, v in res.items()}
        diff = {k: va.nw(ics[k] - ics[best]) for k in res if k != best}
        holm = va.holm({k: v['p'] for k, v in diff.items()})
        tests[input_set] = {k: {'against': best, 'diff': v['mean'], 't': v['t'], 'p': v['p'], 'holm_p': float(holm[k])} for k, v in diff.items()}
        table += [{'input_set': input_set, 'model': k, 'trees': None if k in LINEAR else n, **light(v)} for k, v in res.items()]
    return write(run.folder, 'models', {'device': run.device, 'start': {'depth': s['depth'], 'learning_rate': lr, 'trees': n}, 'table': table, 'tests': tests})


def step_inputs(run: Runner) -> dict:
    s = spec_of(run.config)
    lr, n = float(s['start']['learning_rate']), int(s['start']['trees'])
    rows = []
    for kind in s['kinds']:
        for name in [*s['input_candidates'], *s['input_shown']]:
            r = run.unit(f'inputs__{kind}__{name}', kind=kind, input_set=name, lr=lr, trees=[n], overrides=base_overrides(run.config, kind),
                         yearly=False)
            rows.append(((kind, name, f't{n}'), r[f't{n}']))
    best = pick([r for r in rows if r[0][1] in s['input_candidates']])
    table = [{'kind': k, 'input_set': i, 'candidate': i in s['input_candidates'], **light(v)} for (k, i, _), v in rows]
    return write(run.folder, 'inputs', {'start': {'depth': s['depth'], 'learning_rate': lr, 'trees': n}, 'table': table,
                                        'chosen': {'kind': best[0][0], 'input_set': best[0][1], **light(best[1])}})


def step_grid(run: Runner) -> dict:
    s = spec_of(run.config)
    input_set = read(run.folder, 'inputs')['chosen']['input_set']
    rows = []
    for kind in s['kinds']:
        for lr, trees in grid_of(run.config).items():
            r = run.unit(f'grid__{kind}__lr{lr:g}', kind=kind, input_set=input_set, lr=lr, trees=trees,
                         overrides=base_overrides(run.config, kind))
            rows += [((kind, lr, label), v) for label, v in r.items()]
    best = pick(rows)
    table = [{'kind': k, 'learning_rate': lr, 'trees': label, **light(v)} for (k, lr, label), v in rows]
    chosen = {'kind': best[0][0], 'input_set': input_set, 'learning_rate': best[0][1], 'trees': best[0][2],
              'overrides': base_overrides(run.config, best[0][0]), 'device': device_of(best[0][0], run.device), **light(best[1])}
    return write(run.folder, 'grid', {'table': table, 'chosen': chosen})


def option_candidates(config: dict, kind: str, group: str, current: dict, hessian: float | None) -> list[tuple[str, dict]]:
    """한 항목의 후보: (이름, 바꾼 라이브러리 설정 전체)."""
    s = spec_of(config)
    if group == 'l2':
        return [(f'L2 {v:g}', {**current, **l2_overrides(kind, float(v))}) for v in s['l2']]
    if group == 'leaf':
        return [(f'잎 최소 {v}행', {**current, **leaf_overrides(kind, int(v), hessian)}) for v in s['leaf_rows']]
    if group == 'sampling':
        return [(f'행 {r:g}·입력 {c:g}', {**current, **sampling_overrides(kind, float(r), float(c))}) for r, c in s['sampling']]
    if group == 'pairs':
        return [(f'쌍 {v}', pair_overrides(current, v)) for v in s['pairs']] if kind == 'xgb_pairwise' else []
    raise ValueError(f'unknown_option:{group}')


def step_options(run: Runner) -> dict:
    s = spec_of(run.config)
    chosen = dict(read(run.folder, 'grid')['chosen'])
    kind, lr, input_set = chosen['kind'], float(chosen['learning_rate']), chosen['input_set']
    trees = grid_of(run.config)[lr]
    current, best_label = dict(chosen['overrides']), chosen['trees']
    best_ic, device = chosen['mean_ic'], device_of(kind, run.device)
    table = [{'group': '시작', 'option': '-', 'trees': best_label, 'mean_ic': best_ic, 'device': chosen['device'], 'adopted': True}]
    if device != chosen['device']:   # 장치가 바뀌면 같은 설정·같은 트리 수를 그 장치로 다시 재서 기준으로 쓴다
        v = run.unit('options__start', kind=kind, input_set=input_set, lr=lr, trees=trees, overrides=current)[best_label]
        table[0]['adopted'] = False
        best_ic = v['mean_ic']
        table.append({'group': f'시작({device})', 'option': '-', 'trees': best_label, **light(v), 'device': device, 'adopted': True})
    for group in [g for g in s['option_order'] if g not in run.config.get('MODEL_SELECTION_SKIP', [])]:
        n_trees = max(trees) if best_label == 'yearly' else int(best_label[1:])
        measure = lambda ov: run.hessian_per_row(input_set=input_set, overrides=ov, lr=lr, trees=n_trees)
        hessian = measure(current) if group == 'leaf' and kind == 'xgb_pairwise' else None
        rows = []
        for i, (label, ov) in enumerate(option_candidates(run.config, kind, group, current, hessian)):
            t = trees
            if label == '쌍 all':   # 모든 쌍은 느려서 학습한 양(학습률 × 트리 수)을 줄여 본다
                t = [n for n in trees if lr * n <= float(s['all_pairs_max_learned'])]
                if {'lambda', 'min_child_weight'} & set(ov):   # 쌍 방식이 바뀌면 헤시안 크기가 달라 L2·잎 값을 같은 비율로 맞춘다
                    ov = scale_regularization(ov, measure(ov) / measure(current))
            r = run.unit(f'options__{group}__{i}', kind=kind, input_set=input_set, lr=lr, trees=t, overrides=ov)
            k, v = pick(list(r.items()))
            rows.append((label, ov, k, v))
        top = max(rows, key=lambda x: x[3]['mean_ic']) if rows else None
        adopt = top is not None and top[3]['mean_ic'] > best_ic
        for label, ov, k, v in rows:
            table.append({'group': group, 'option': label, 'trees': k, **light(v), 'overrides': ov, 'adopted': bool(adopt and label == top[0])})
        if adopt:
            current, best_label, best_ic = top[1], top[2], top[3]['mean_ic']
        run.log(f'{group}: ' + (f'{top[0]} 채택(IC {best_ic:.4f})' if adopt else '바꾸지 않음'))
    final = {'kind': kind, 'input_set': input_set, 'depth': s['depth'], 'learning_rate': lr, 'trees': best_label, 'overrides': current,
             'device': device, 'mean_ic': best_ic}
    return write(run.folder, 'options', {'table': table, 'chosen': final})


def final_setting(run: Runner) -> dict:
    """seeds 단계에서 고른 최종 설정. options를 다시 돌렸으면 seeds도 다시 돌려야 한다."""
    s = read(run.folder, 'seeds')
    if s['options_chosen'] != read(run.folder, 'options')['chosen']:
        raise ValueError('seeds_from_other_options — seeds 단계를 다시 실행할 것')
    return s['chosen']


def other_device(run: Runner) -> str:
    """고른 설정의 장치와 다른 장치로 실행하면 결과 이름 뒤에 붙일 것('__cuda'). 같으면 빈 글자."""
    f = final_setting(run)
    d = device_of(f['kind'], run.device)
    return '' if d == f['device'] else f'__{d}'


def fit_final(run: Runner, name: str, *, input_set: str, overrides: dict, window='expanding', setting: dict | None = None,
              any_device: bool = False) -> dict:
    """최종 설정(학습률·트리 수)으로 한 번. 고정 트리면 그 트리까지만, 해마다 선택이면 그 학습률의 최대까지 학습한다.
    any_device: 고른 설정을 다른 장치로 다시 재는 단계(기여·학습 창)에서만 True."""
    f = setting or final_setting(run)
    if not any_device and device_of(f['kind'], run.device) != f['device']:
        raise ValueError(f"same_device_required:{f['device']} — options와 같은 장치로 실행할 것(--device {f['device']})")
    lr, label = float(f['learning_rate']), f['trees']
    trees = grid_of(run.config)[lr]
    if label == 'yearly':
        return run.unit(name, kind=f['kind'], input_set=input_set, lr=lr, trees=trees, overrides=overrides,
                        window=window)['yearly']
    n = int(label[1:])
    return run.unit(name, kind=f['kind'], input_set=input_set, lr=lr, trees=[n], max_trees=max(n, 20) + (-max(n, 20) % 10),
                    overrides=overrides, yearly=False, window=window)[label]


def is_random(kind: str, overrides: dict) -> bool:
    """시드가 결과를 바꾸는 설정인가(표본 쌍, 행·입력 추출)."""
    return overrides.get('lambdarank_pair_method') == 'mean' or any(k in overrides for k in ('subsample', 'colsample_bytree',
                                                                                             'bagging_fraction', 'feature_fraction'))


def compared_settings(run: Runner) -> dict:
    """시작 설정(grid 1등)과 options를 거친 설정. 바뀐 것이 없으면 시작 설정 하나."""
    tuned, first = read(run.folder, 'options')['chosen'], read(run.folder, 'grid')['chosen']
    base = [r for r in read(run.folder, 'options')['table'] if r['group'].startswith('시작')][-1]
    start = {**tuned, 'overrides': first['overrides'], 'trees': first['trees'], 'mean_ic': base['mean_ic']}
    same = (start['overrides'], start['trees']) == (tuned['overrides'], tuned['trees'])
    return {'start': tuned} if same else {'start': start, 'tuned': tuned}


def step_seeds(run: Runner) -> dict:
    """시작 설정과 options를 거친 설정을 시드 0~4로 돌려 다섯 시드의 평균 검증 IC가 높은 쪽을 최종 설정으로 쓴다(같으면 시작 설정).
    시드 하나로는 시드 표준편차(0.0008)보다 작은 차이도 채택되어, 테스트 전에 이 규칙을 더했다(2026-12-01 사용자). 최종 모델의 시드는 0 그대로."""
    table, mean, sd, series = [], {}, {}, {}
    settings = compared_settings(run)
    for which, f in settings.items():
        random = is_random(f['kind'], f['overrides'])
        ic, monthly = [], []
        for seed in spec_of(run.config)['seeds'][:None if random else 1]:
            ov = {**f['overrides'], 'seed': int(seed)} if random else f['overrides']
            v = fit_final(run, f'seeds__{which}__{seed}', input_set=f['input_set'], overrides=ov, setting=f)
            table.append({'setting': which, 'seed': int(seed), **light(v)})
            ic.append(v['mean_ic'])
            monthly.append(pd.Series(v['monthly_ic']))
        mean[which], sd[which] = float(np.mean(ic)), float(np.std(ic, ddof=1)) if len(ic) > 1 else 0.0
        series[which] = pd.concat(monthly, axis=1).mean(axis=1)
    top = max(mean, key=mean.get)   # 같으면 먼저 넣은 시작 설정
    diff = va.nw(series['tuned'] - series['start']) if 'tuned' in series else None
    return write(run.folder, 'seeds', {'table': table, 'mean': mean, 'sd': sd, 'tuned_minus_start': diff, 'highest': top,
                                       'options_chosen': read(run.folder, 'options')['chosen'], 'chosen': settings[top]})


def step_contribution(run: Runner) -> dict:
    s, f = spec_of(run.config), final_setting(run)
    names = list(dict.fromkeys([*s['input_candidates'], *s['input_comparison_only'], f['input_set']]))
    ics = {n: fit_final(run, f'contribution__{n}', input_set=n, overrides=f['overrides'], any_device=True) for n in names}
    series = {n: pd.Series(v['monthly_ic']) for n, v in ics.items()}
    pairs = {'H1': ('base+h1', 'base'), 'H3': ('base+h3', 'base'), 'H4': ('base+h1+h3+h4', 'base+h1+h3'),
             'H2': ('base+h1+h3+h2+h4', 'base+h1+h3+h4')}
    tests = {}
    for h, (with_h, without) in pairs.items():
        d = va.nw(series[with_h] - series[without])
        tests[h] = {'with': with_h, 'without': without, 'diff': d['mean'], 't': d['t'], 'p': d['p']}
    holm = va.holm({h: v['p'] for h, v in tests.items()})
    for h in tests:
        tests[h]['holm_p'] = float(holm[h])
    candidates = {n: ics[n]['mean_ic'] for n in s['input_candidates']}
    top = max(candidates, key=candidates.get)
    note = None if top == f['input_set'] else f'최종 설정에서는 {top}의 검증 IC가 더 높다. 정한 대로 입력은 {f["input_set"]}을 유지한다.'
    return write(run.folder, 'contribution' + other_device(run), {
        'setting': f, 'device': device_of(f['kind'], run.device), 'table': [{'input_set': n, 'columns': len(input_sets()[n]), 'candidate': n in s['input_candidates'], **light(v)}
                                for n, v in ics.items()],
        'tests': tests, 'highest_candidate': top, 'note': note})


def step_windows(run: Runner) -> dict:
    s, f = run.config['TRAIN_WINDOWS'], final_setting(run)
    inner = int(s['fixed_inner_year'])
    ics = {'expanding': fit_final(run, f"contribution__{f['input_set']}", input_set=f['input_set'], overrides=f['overrides'], any_device=True)}
    for w in [*map(int, s['rolling_years']), f'fixed_{inner}']:
        ics[w] = fit_final(run, f'windows__{w}', input_set=f['input_set'], overrides=f['overrides'], window=w, any_device=True)
    series = {w: pd.Series(v['monthly_ic']) for w, v in ics.items()}
    base, table = series['expanding'], []
    for w, v in ics.items():
        x, same = series[w], base.reindex(series[w].index)
        row = {'window': w, 'months': len(x), **light(v), 'expanding_same_months': float(same.mean()), 'diff': float((x - same).mean())}
        if w != 'expanding':
            d = va.nw(x - same)
            row.update(t=d['t'], p=d['p'])
        table.append(row)
    full = {r['window']: r['mean_ic'] for r in table if r['months'] == len(base)}
    years = {str(w): x.groupby(x.index.str[:4]).mean().to_dict() for w, x in series.items()}
    return write(run.folder, 'windows' + other_device(run), {'setting': f, 'device': device_of(f['kind'], run.device), 'table': table, 'by_year': years, 'highest': max(full, key=full.get)})


RUN = {'models': step_models, 'inputs': step_inputs, 'grid': step_grid, 'options': step_options, 'seeds': step_seeds, 'contribution': step_contribution,
       'windows': step_windows}


# ---------------------------------------------------------------- 최종 설정 확인

def selected(folder: Path) -> dict:
    """튜닝에서 고른 설정(FINAL_MODEL에 들어갈 값). 근거는 seeds.json의 chosen과 windows.json의 highest뿐이다."""
    c = read(folder, 'seeds')['chosen']
    return {'kind': c['kind'], 'input_set': c['input_set'], 'depth': int(c['depth']), 'learning_rate': float(c['learning_rate']),
            'trees': c['trees'] if c['trees'] == 'yearly' else int(c['trees'][1:]), 'overrides': c['overrides'],
            'train_window': read(folder, 'windows')['highest']}


def final_differences(want: dict, final: dict) -> dict:
    """{항목: (튜닝, config FINAL_MODEL)}. 같으면 빈 dict."""
    ov = final.get('overrides') or {}
    out = {k: (v, final.get(k)) for k, v in want.items() if k != 'overrides' and final.get(k) != v}
    return out | {f'overrides.{k}': (want['overrides'].get(k), ov.get(k)) for k in sorted({*want['overrides'], *ov})
                  if want['overrides'].get(k) != ov.get(k)}


def check(folder: Path, config: dict) -> int:
    want = selected(folder)
    diff = final_differences(want, config['FINAL_MODEL'])
    print('튜닝에서 고른 설정:', json.dumps(want, ensure_ascii=False))
    print('config FINAL_MODEL과 같음' if not diff else
          f'config FINAL_MODEL과 다름(튜닝, config): {json.dumps(diff, ensure_ascii=False)}\n쓰려면 config/experiment.yaml의 FINAL_MODEL에 옮겨 적는다.')
    return int(bool(diff))


# ---------------------------------------------------------------- 보기

def estimate(config: dict) -> list[str]:
    """예상 시간(분): 입력 30개·16 Fold·H3 후보 3개, 노트북 CPU(i7-8565U)에서 잰 트리 1000개당 시간으로 계산."""
    s = spec_of(config)
    per = {k: float(v) for k, v in s['minutes_per_1000_trees'].items()}
    start = int(s['start']['trees'])
    inputs = sum(per[k] * start / 1000 for k in s['kinds']) * (len(s['input_candidates']) + len(s['input_shown']))
    trees = sum(max(t) for t in grid_of(config).values())
    grid = sum(per[k] * trees / 1000 for k in s['kinds'])
    return ['models 약 80분', f'inputs 약 {inputs:.0f}분', f'grid 약 {grid:.0f}분', 'options 1~9시간(고른 학습률에 따라)', 'seeds·contribution·windows 고른 설정에 따라']


def report(folder: Path, config: dict) -> str:
    lines = ['# 모델 선정 결과', '']
    f4 = lambda x: f'{x:.4f}'
    if (folder / 'models.json').exists():
        b = read(folder, 'models')
        lines += [f"## 0. baseline·모델 비교(트리는 깊이 {b['start']['depth']}, 학습률 {b['start']['learning_rate']}, 트리 {b['start']['trees']})", '',
                  '| 입력 | 모델 | 검증 IC | ICIR | 학습 IC | 1등과의 차이 (t, Holm p) |', '| --- | --- | --- | --- | --- | --- |']
        for r in b['table']:
            t = b['tests'][r['input_set']].get(r['model'])
            d = '1등' if t is None else f"{t['diff']:+.4f} ({t['t']:.2f}, {t['holm_p']:.3f})"
            lines.append(f"| {r['input_set']} | {r['model']} | {f4(r['mean_ic'])} | {r['icir']:.2f} | {r['train_ic']:.3f} | {d} |")
        lines.append('')
    if (folder / 'inputs.json').exists():
        b = read(folder, 'inputs')
        t = pd.DataFrame(b['table'])
        wide = t.pivot(index='input_set', columns='kind', values='mean_ic').reindex([*spec_of(config)['input_candidates'], *spec_of(config)['input_shown']])
        kinds = list(spec_of(config)['kinds'])
        lines += [f"## 1. 입력(깊이 {b['start']['depth']}, 학습률 {b['start']['learning_rate']}, 트리 {b['start']['trees']})", '',
                  '| 입력 | ' + ' | '.join(NAMES.get(k, k) for k in kinds) + ' |', '| --- |' + ' --- |' * len(kinds)]
        lines += [f'| {i} | ' + ' | '.join(f4(wide.loc[i, k]) for k in kinds) + ' |' for i in wide.index]
        c = b['chosen']
        lines += ['', 'H2가 든 입력은 보여 주기만 하고 고르지 않는다.', '', f"후보 가운데 1등: {NAMES.get(c['kind'], c['kind'])} × {c['input_set']} (IC {f4(c['mean_ic'])}, ICIR {c['icir']:.2f})", '']
    if (folder / 'grid.json').exists():
        b = read(folder, 'grid')
        lines += ['## 2. 모델·학습률·트리 수', '', '| 모델 | 학습률 | 트리 수 | 검증 IC | ICIR | 학습 IC |', '| --- | --- | --- | --- | --- | --- |']
        t = pd.DataFrame(b['table']).sort_values('mean_ic', ascending=False)
        for r in t.itertuples():
            lines.append(f'| {NAMES.get(r.kind, r.kind)} | {r.learning_rate:g} | {"해마다" if r.trees == "yearly" else r.trees[1:]} | '
                         f'{f4(r.mean_ic)} | {r.icir:.2f} | {r.train_ic:.3f} |')
        lines.append('')
    if (folder / 'options.json').exists():
        b = read(folder, 'options')
        lines += ['## 3. 규제·잎·추출', '', '| 항목 | 값 | 트리 수 | 검증 IC | 채택 |', '| --- | --- | --- | --- | --- |']
        lines += [f"| {r['group']} | {r['option']} | {r['trees']} | {f4(r['mean_ic'])} | {'예' if r['adopted'] else ''} |" for r in b['table']]
        lines += ['', f"최종 설정: {json.dumps(b['chosen'], ensure_ascii=False)}", '']
    if (folder / 'seeds.json').exists():
        b = read(folder, 'seeds')
        names = {'start': '시작 설정(2-2 1등)', 'tuned': '2-3을 거친 설정'}
        lines += ['## 4. 시드 5개로 비교', '', '| 설정 | 시드 | 검증 IC | ICIR |', '| --- | --- | --- | --- |']
        lines += [f"| {names[r['setting']]} | {r['seed']} | {f4(r['mean_ic'])} | {r['icir']:.2f} |" for r in b['table']]
        lines += [''] + [f"{names[k]}: 평균 {f4(v)}, 표준편차 {f4(b['sd'][k])}" for k, v in b['mean'].items()]
        if b['tuned_minus_start']:
            d = b['tuned_minus_start']
            lines.append(f"차이(2-3을 거친 설정 − 시작 설정) {d['mean']:+.4f}, t {d['t']:.2f}, p {d['p']:.3f}")
        lines += ['', f"고른 설정({names[b['highest']]}): {json.dumps(b['chosen'], ensure_ascii=False)}", '']
    if (folder / 'contribution.json').exists():
        b = read(folder, 'contribution')
        lines += ['## 5. 가설의 몫(최종 설정)', '', '| 입력 | 피처 수 | 검증 IC | ICIR | 후보 |', '| --- | --- | --- | --- | --- |']
        lines += [f"| {r['input_set']} | {r['columns']} | {f4(r['mean_ic'])} | {r['icir']:.2f} | {'예' if r['candidate'] else ''} |" for r in b['table']]
        lines += ['', '| 가설 | 비교 | 차이 | t | p | Holm p |', '| --- | --- | --- | --- | --- | --- |']
        lines += [f"| {h} | {v['with']} − {v['without']} | {v['diff']:+.4f} | {v['t']:.2f} | {v['p']:.3f} | {v['holm_p']:.3f} |"
                  for h, v in b['tests'].items()]
        lines += ['', b['note'] or '최종 설정에서도 같은 입력의 검증 IC가 후보 가운데 가장 높다.', '']
    if (folder / 'windows.json').exists():
        b = read(folder, 'windows')
        lines += ['## 6. 학습 창(확정한 설정 그대로)', '', '| 학습 창 | 달 수 | 검증 IC | 같은 달 확장창 | 차이 | t | ICIR | 학습 IC |',
                  '| --- | --- | --- | --- | --- | --- | --- | --- |']
        for r in b['table']:
            w = r['window']
            name = '확장창' if w == 'expanding' else f'이동창 {w}년' if isinstance(w, int) else f"고정 모델(~{str(w)[6:]})"
            lines.append(f"| {name} | {r['months']} | {f4(r['mean_ic'])} | {f4(r['expanding_same_months'])} | {r['diff']:+.4f} | "
                         f"{'' if w == 'expanding' else format(r['t'], '.2f')} | {r['icir']:.2f} | {r['train_ic']:.3f} |")
        lines.append('')
    return '\n'.join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('step', choices=[*STEPS, 'all', 'report', 'check'])
    ap.add_argument('--run', required=True, help='결과 폴더 이름(outputs/tuning/<run>). 같은 이름이면 이어서 돈다')
    ap.add_argument('--config', default='config/experiment.yaml')
    ap.add_argument('--device', choices=['cpu', 'cuda'], default=boosting.DEVICES['xgboost'], help='XGBoost 장치(LightGBM은 항상 CPU)')
    ap.add_argument('--execute', action='store_true', help='없으면 계획만 보여 준다')
    a = ap.parse_args(argv)
    if not a.run.replace('_', '').replace('-', '').isalnum():
        raise ValueError('run_name_letters_digits_only')
    config = yaml.safe_load((ROOT / a.config).read_text(encoding='utf-8'))
    folder = ROOT / OUT / a.run
    if a.step == 'report':
        print(report(folder, config))
        return 0
    if a.step == 'check':
        return check(folder, config)
    steps = STEPS if a.step == 'all' else (a.step,)
    print('단계:', ', '.join(steps), '| 장치:', a.device, '| 예상(CPU):', '; '.join(estimate(config)), flush=True)
    if not a.execute:
        print('계획만 보여 주었습니다. --execute를 붙이면 실행합니다.')
        return 0
    folder.mkdir(parents=True, exist_ok=True)
    run = Runner(ROOT, config, folder, device=a.device, log=lambda m: print(m, flush=True) if not str(m).startswith('    ') else None)
    for step in steps:
        t0 = time.perf_counter()
        print(f'== {step} 시작 {datetime.now():%Y-%m-%d %H:%M}', flush=True)
        RUN[step](run)
        (folder / 'report.md').write_text(report(folder, config), encoding='utf-8')
        print(f'== {step} 끝 ({(time.perf_counter() - t0) / 60:.0f}분)', flush=True)
    print(report(folder, config))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
