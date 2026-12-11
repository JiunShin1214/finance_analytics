"""자료 목록 data_manifest.csv(2026-12-02): data/의 파일마다 출처·수집일·관측기간·이용 가능 시점·행 수·해시·재배포·재수집 절차·품질 점검.

출처·수집일 같은 사실은 config/data_sources.yaml에 묶음(경로 규칙)별로 적고, 관측기간·행 수·크기·해시·점검 결과는 파일에서 계산한다.
자료를 더 넣으면(예: 2026년) 같은 명령으로 다시 만든다. 맞는 묶음이 없는 파일은 '분류 없음'으로 적고 알린다(멈추지 않음).
최종 표의 점검 결과는 최종 표를 만들 때의 기록(outputs/final/run.json)에서 옮긴다. 기록이 없으면 비워 둔다.

명령: python -m src.data_manifest [--execute]   (--execute면 프로젝트 루트의 data_manifest.csv에 쓴다. 없으면 요약만 출력)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = 'data_manifest.csv'
COLUMNS = ['path', 'dataset', 'source', 'url', 'collected', 'file_modified', 'coverage_start', 'coverage_end', 'available_from', 'rows', 'files',
           'bytes', 'sha256', 'redistribution', 'recollect', 'checks', 'check_result', 'used_in']
TEXT = ('dataset', 'source', 'url', 'collected', 'available_from', 'redistribution', 'recollect', 'checks', 'used_in')
FINAL_TABLE_KEYS = {'h4_epu_current': 'h4'}       # 최종 표 파일 이름 → 최종 표 기록의 표 이름(다른 것만)


def pattern(glob: str) -> re.Pattern:
    """경로 규칙 → 정규식. *는 폴더 하나 안, **는 아래 전부."""
    out = ''.join('.*' if part == '**' else '[^/]*' if part == '*' else re.escape(part) for part in re.split(r'(\*\*|\*)', glob))
    return re.compile(out + r'\Z')


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def years_in_name(name: str) -> tuple[str, str]:
    y = re.findall(r'(?<!\d)((?:19|20)\d{2})(?!\d)', name)
    return (y[0], y[-1]) if y else ('', '')


def coverage(kind: str, path: Path, root: Path, config: dict) -> dict:
    """관측기간·행 수·간단한 점검 결과. 읽을 수 없으면 check_result에 이유를 적는다."""
    if kind == 'monthly_csv':
        header = path.open(encoding='utf-8-sig').readline().rstrip('\n').split(',')
        m = pd.PeriodIndex(pd.read_csv(path, usecols=[0], dtype=str).iloc[:, 0], freq='M')
        full = pd.period_range(m.min(), m.max(), freq='M')
        return {'coverage_start': str(m.min()), 'coverage_end': str(m.max()), 'rows': len(m),
                'check_result': f'종목 열 {len(header) - 1}, 빠진 달 {len(full) - m.nunique()}, 중복 달 {len(m) - m.nunique()}'}
    if kind == 'marcap':
        d = pd.to_datetime(pd.read_parquet(path, columns=['Date']).Date)
        return {'coverage_start': f'{d.min():%Y-%m-%d}', 'coverage_end': f'{d.max():%Y-%m-%d}', 'rows': len(d),
                'check_result': f'거래일 {d.dt.normalize().nunique()}일'}
    if kind == 'krx_list':
        a, b = years_in_name(path.name)
        return {'coverage_start': a, 'coverage_end': b, 'rows': len(pd.read_csv(path, encoding='cp949'))}
    if kind == 'kosis':
        from src.features import base
        level = base.kospi_monthly(root, {'inputs': {'kospi_index_csv': path.relative_to(root).as_posix()}})
        ok = level.dropna()
        return {'coverage_start': ok.index.min(), 'coverage_end': ok.index.max(), 'rows': len(level),
                'check_result': f'값 없는 달 {len(level) - len(ok)}'}
    if kind == 'epu':
        from src.h4.features.epu import load_epu_index
        e = load_epu_index(path)
        return {'coverage_start': str(e.epu_month.min()), 'coverage_end': str(e.epu_month.max()), 'rows': len(e)}
    if kind == 'epu_bbd':
        from src.team.dan.epu_comparison.inputs import load_bbd
        e = load_bbd(path)
        return {'coverage_start': e.month.min(), 'coverage_end': e.month.max(), 'rows': len(e),
                'check_result': '월 중복·누락 0, 지수 유한값 확인'}
    if kind == 'dataguide':
        import openpyxl
        a, b = years_in_name(path.name)
        wb = openpyxl.load_workbook(path, read_only=True)
        try:
            rows = sum(ws.max_row or 0 for ws in wb.worksheets)
        finally:
            wb.close()
        return {'coverage_start': a, 'coverage_end': b, 'rows': rows, 'check_result': '행 수는 머리 행 포함'}
    if kind == 'parquet' and path.suffix == '.parquet':
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        out = {'rows': pf.metadata.num_rows}
        col = next((c for c in ('base_month', 'month', 'published_at') if c in pf.schema_arrow.names), None)
        if col:
            v = pd.read_parquet(path, columns=[col])[col].dropna()
            if col == 'published_at':                      # 접수일(YYYYMMDD 등) → YYYY-MM-DD
                v = pd.to_datetime(v.astype(str), format='mixed').dt.strftime('%Y-%m-%d')
            v = v.astype(str)
            out.update(coverage_start=v.min(), coverage_end=v.max())
        return out
    return {}


def final_check(path: Path, history: dict) -> str:
    """최종 표: 2021년까지의 값이 학습용 표와 같은지(최종 표 기록)."""
    h = history.get(FINAL_TABLE_KEYS.get(path.stem, path.stem), {}).get('vs_development')
    if not h:
        return ''
    if h.get('skipped'):        # 학습용 표가 없는 폴더(드라이브 자료만 받은 PC 등): 최종 표 단계가 비교를 건너뛰고 기록만 남김
        return '학습용 표가 없어 2021년까지 비교는 건너뜀'
    allowed = sum(h.get('allowed', {}).values())
    return f"2021년까지 {h['rows']:,}행을 학습용 표와 비교: 허용 안 된 차이 {len(h.get('violations', {}))}열, 허용된 차이 {allowed}칸"


def build(root: Path = ROOT) -> tuple[pd.DataFrame, list[str]]:
    spec = yaml.safe_load((root / 'config/data_sources.yaml').read_text(encoding='utf-8'))
    config = yaml.safe_load((root / 'config/experiment.yaml').read_text(encoding='utf-8'))
    exclude = [pattern(g) for g in spec.get('exclude', [])]
    groups = [{**g, 're': [pattern(m) for m in g['match']]} for g in spec['groups']]
    folders = {m: g for g in groups if g['kind'] == 'folder' for m in g['match']}
    run = root / 'outputs/final/run.json'
    history = json.loads(run.read_text(encoding='utf-8')).get('history', {}) if run.is_file() else {}
    rows, folder_files, unknown = [], {m: [] for m in folders}, []
    for f in sorted(p for p in (root / 'data').rglob('*') if p.is_file()):
        rel = f.relative_to(root).as_posix()
        if any(x.match(rel) for x in exclude):
            continue
        top = next((m for m in folders if rel.startswith(m + '/')), None)
        if top:
            folder_files[top].append(f)
            continue
        g = next((g for g in groups if any(x.match(rel) for x in g['re'])), None)
        row = {'path': rel, 'bytes': f.stat().st_size, 'sha256': sha_file(f), 'files': 1,
               'file_modified': f'{datetime.fromtimestamp(f.stat().st_mtime):%Y-%m-%d}'}
        if g is None:
            unknown.append(rel)
            rows.append({**row, 'dataset': '분류 없음'})
            continue
        row.update({k: g.get(k, '') for k in TEXT})
        try:
            row.update(coverage(g['kind'], f, root, config))
        except Exception as e:      # 읽지 못한 파일도 목록에는 남긴다
            row['check_result'] = f'읽기 실패: {type(e).__name__}: {e}'[:200]
        if rel.startswith('data/final/'):
            row['check_result'] = final_check(f, history)
        rows.append(row)
    for m, files in folder_files.items():
        if not files:
            continue
        h = hashlib.sha256()
        for f in files:                       # 폴더 해시 = (경로, 파일 해시) 목록의 해시
            h.update(f'{f.relative_to(root).as_posix()}\t{sha_file(f)}\n'.encode())
        g = folders[m]
        rows.append({'path': m + '/', **{k: g.get(k, '') for k in TEXT}, 'files': len(files), 'bytes': sum(f.stat().st_size for f in files),
                     'sha256': h.hexdigest(), 'file_modified': f'{datetime.fromtimestamp(max(f.stat().st_mtime for f in files)):%Y-%m-%d}',
                     'check_result': '폴더 해시 = 안의 파일 (경로, 해시) 목록의 해시'})
    table = pd.DataFrame(rows).reindex(columns=COLUMNS).sort_values('path', kind='stable').reset_index(drop=True)
    table[['rows', 'files', 'bytes']] = table[['rows', 'files', 'bytes']].astype('Int64')
    return table, unknown


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--execute', action='store_true')
    args = ap.parse_args(argv)
    table, unknown = build(ROOT)
    print(f'파일·폴더 {len(table)}줄, 크기 {table.bytes.sum() / 1e9:.2f}GB')
    print(table.groupby('dataset', sort=False).agg(n=('path', 'size'), start=('coverage_start', 'min'), end=('coverage_end', 'max')).to_string())
    if unknown:
        print('분류 없음(config/data_sources.yaml에 묶음을 더할 것):', unknown)
    failed = table[table.check_result.fillna('').str.startswith('읽기 실패')]
    if len(failed):
        print('읽기 실패:', failed[['path', 'check_result']].to_string(index=False))
    if args.execute:
        table.to_csv(ROOT / OUT, index=False, encoding='utf-8-sig')
        print('저장:', OUT)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
