"""2022년 이후 자기자본 표본 대조(누수 검토 C, 2026-11-28 사용자 결정 2번): DART 원문 일부를 받아 DataGuide 값과 비교한다.

왜: 2021년까지는 DataGuide 자기자본을 당시 DART 원문과 대조해, 나중에 고친 숫자 대신 그때 공시된 숫자를 썼다.
2022년 이후(테스트 기간)는 원문을 받지 않아 고친 숫자가 섞였는지 모른다. 전체(약 1.3만 건)는 디스크가 부족해
먼저 표본으로 확인한다. 다른 값이 거의 없으면 그 근거를 남기고, 꽤 나오면 전체 대조로 간다.

표본(고정 시드): 테스트 기간 적격 종목의 정기보고서 묶음(회사 × 보고서 종류 × 기간), 보고서 기간 2022-01 이후.
- 정정 보고서가 있는 묶음 N_CORRECTED개: 정정으로 숫자가 바뀌었을 가능성이 가장 큰 곳. 묶음 안 모든 버전을 받는다.
- 정정 없는 묶음 N_PLAIN개(연도 × 종류 층화): 나중 보고서에서 고친 숫자(예: 두산건설 2003)가 DataGuide에 들어갔는지 본다.

명령
  python -m src.preprocessing.dart_sample_check collect              (표본 고정 전 건수만, 네트워크 없음)
  python -m src.preprocessing.dart_sample_check collect --execute    (OPENDART_API_KEY 필요, 실제 요청)
  python -m src.preprocessing.dart_sample_check compare [--execute]  (네트워크 없음. 받은 원문 추출 → DataGuide와 비교,
                                                                    --execute면 outputs/run_id/DART_SAMPLE_CHECK/<시각>/에 저장)

비교(compare): 2021년까지의 대조(equity_dating.compare_with_dart)와 같은 분류·같은 금액 기준(인쇄 단위, same_amount).
DataGuide 값 = 최종 as-of 표(data/final/asof.parquet)에서 그 묶음 공시에 붙은 자기자본.
  same: 첫 공시(같은 날 접수분 포함)의 DART 결정값과 같음
  tier_only: 첫 공시 원문의 다른 자기자본 금액(다른 단계)과 같음
  sign: 크기는 같고 부호만 다름
  later_filing_only: 나중 공시(정정 등)에만 같은 금액 → 그때 몰랐던 숫자(누수)
  unexplained: DART 값은 있으나 어느 것과도 다름 → 원문을 열어 개별 확인
  no_dart_value: 첫 공시에서 값을 못 읽음

수집 규칙은 dart_collect와 같다: 요청 상한(--max-calls), OpenDART 020·HTTP 429면 즉시 멈추고 자동 재개 없음,
기록 outputs/collection/DART_SAMPLE_CHECK/<이름>/manifest.jsonl(덧붙이기만), 원문 data/raw/opendart/sample_check/<이름>/.
같은 명령을 다시 실행하면 받은 원문은 해시 확인 후 건너뛰고 이어 받는다. 표본은 첫 실행 때 selection.csv로 고정된다.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.preprocessing import dart_collect as dc

N_CORRECTED = 150
N_PLAIN = 200
SEED = 20261128
NAME = 'test_period_2022_2025'
OUTPUT = Path('outputs/collection/DART_SAMPLE_CHECK')
RAW = Path('data/raw/opendart/sample_check')
FILINGS = Path('data/interim/dart_filings.parquet')
ELIGIBILITY = Path('data/final/eligibility.parquet')


def select(root: Path) -> pd.DataFrame:
    """표본 묶음의 모든 공시(접수 순). 열은 dart_collect.Collector가 쓰는 이름에 맞춘다."""
    d = pd.read_parquet(root / FILINGS)
    el = pd.read_parquet(root / ELIGIBILITY)
    active = set(el.loc[el.eligible.eq(True) & el.month.ge('2021-12'), 'stock_id'])
    x = d[d.stock_code.isin(active) & d.report_period_label.ge('2022-01') & d.report_kind.notna()].copy()
    x['group_id'] = x.corp_code + '|' + x.report_kind + '|' + x.report_period_label
    g = x.groupby('group_id').agg(corrected=('revision', lambda s: bool((s != '최초표시').any())),
                                  year=('report_period_label', lambda s: s.iloc[0][:4]), kind=('report_kind', 'first'))
    corrected = g[g.corrected].sample(n=min(N_CORRECTED, int(g.corrected.sum())), random_state=SEED)
    plain = g[~g.corrected]
    per = max(1, round(N_PLAIN / plain.groupby(['year', 'kind']).ngroups))
    plain = plain.groupby(['year', 'kind'], group_keys=False).apply(
        lambda s: s.sample(n=min(per, len(s)), random_state=SEED))
    chosen = pd.concat([corrected.assign(sample='corrected'), plain.assign(sample='plain')])
    rows = x[x.group_id.isin(chosen.index)].merge(chosen[['sample']], left_on='group_id', right_index=True)
    rows = rows.sort_values(['group_id', 'published_at', 'receipt_id'], kind='stable')
    out = pd.DataFrame({
        'rcept_no': rows.receipt_id.astype(str), 'corp_code': rows.corp_code.astype(str),
        'stock_code': rows.stock_code.astype(str), 'corp_name': rows.corp_name.astype(str),
        'rcept_dt': pd.to_datetime(rows.published_at).dt.strftime('%Y%m%d'), 'report_nm': rows.report_name.astype(str),
        'report_kind': rows.report_kind.astype(str), 'report_period_label': rows.report_period_label.astype(str),
        'revision': rows.revision.astype(str), 'group_id': rows.group_id, 'sample': rows['sample'],
        'version_order': rows.groupby('group_id').cumcount().astype(str),
        'missing_initial': 'False', 'exception': 'False', 'receipt_link_ambiguous': 'False', 'document_reusable': 'False'})
    if out.rcept_no.duplicated().any():
        raise ValueError('duplicate_receipt_in_sample')
    return out.reset_index(drop=True)


def sample_cache(root: Path, manifest: Path, receipts: set[str]) -> dc.Cache:
    """이 실행 기록만 보는 재사용 판정(history-collect와 같은 방식). dc.Cache()는 data/raw/opendart 전체를 훑어
    이 기록에 없는 예전 원문이 하나라도 있으면 모든 공시를 '확인 불가'로 건너뛴다(2026-11-28 첫 실행: 525건 모두 건너뜀).
    표본 공시는 2022년 이후라 예전 수집과 겹치지 않으므로, 이 실행 기록의 원문만 재사용 대상으로 본다."""
    from collections import defaultdict
    cache = dc.Cache.__new__(dc.Cache)
    cache.root, cache.raw, cache.checked = root, (root / 'data/raw/opendart').resolve(), {}
    cache.deleted = dc.deletion_ledger(root)
    cache.index, cache.unlinked_original_files, cache.manifest_issues = defaultdict(list), [], []
    for event in dc.read_events(manifest):
        if (event.get('event') == 'raw' and event.get('endpoint') == dc.ENDPOINTS['document']
                and event.get('params', {}).get('rcept_no') in receipts):
            cache.index[event['params']['rcept_no'], event['endpoint']].append(event)
    return cache


def received(folder: Path) -> dict:
    """받은 원문: 접수번호 → {path, sha256} (실행 기록의 마지막 상태가 original_verified인 것만)."""
    last = {}
    for e in dc.read_events(folder / 'manifest.jsonl'):
        if e.get('event') == 'endpoint_state':
            last[e['rcept_no']] = e
    return {k: {'path': e['path'], 'sha256': e['sha256']} for k, e in last.items() if e['state'] == 'original_verified'}


def compare(root: Path) -> tuple[pd.DataFrame, dict]:
    from src.preprocessing import dart_extract as dx
    from src.preprocessing.equity_dating import same_amount
    folder = root / OUTPUT / NAME
    sel = pd.read_csv(folder / 'selection.csv', dtype=str, keep_default_na=False)
    got = received(folder)
    ext = {}
    for r in sel.itertuples():
        if r.rcept_no not in got:
            continue
        out = dx.extract_filing({'root': str(root), 'source_key': r.rcept_no, 'corp_code': r.corp_code,
                                 'rcept_no': r.rcept_no, 'report_period_label': r.report_period_label,
                                 'document': got[r.rcept_no]})
        d = out['decision']
        ext[r.rcept_no] = {'equity': float(d['equity']) if d.get('equity') is not None else None,
                           'tier': d.get('equity_tier'), 'reason': d.get('reason'),
                           'amounts': sorted({float(f['equity']) for f in out['facts']
                                              if f.get('equity') is not None and f.get('unit') == 'KRW'})}
    asof = pd.read_parquet(root / 'data/final/asof.parquet', columns=['stock_code', 'equity', 'tier', 'source', 'rcept_no'])
    asof = asof[asof.rcept_no.isin(set(sel.rcept_no)) & asof.equity.notna()]
    asof = asof.drop_duplicates(['rcept_no', 'equity', 'tier', 'source'])
    rows = []
    for gid, g in sel.groupby('group_id', sort=False):
        g = g.sort_values(['rcept_dt', 'rcept_no'])
        first = g[g.rcept_dt.eq(g.rcept_dt.iloc[0])].rcept_no.tolist()
        later = [x for x in g.rcept_no if x not in first]
        dg = asof[asof.rcept_no.isin(set(g.rcept_no))]
        base = {'group_id': gid, 'stock_code': g.stock_code.iloc[0], 'corp_name': g.corp_name.iloc[0],
                'report_kind': g.report_kind.iloc[0], 'period': g.report_period_label.iloc[0],
                'sample': g['sample'].iloc[0], 'versions': len(g), 'first_receipts': ';'.join(first),
                'first_dt': g.rcept_dt.iloc[0], 'originals_missing': ';'.join(x for x in g.rcept_no if x not in got)}
        if dg.empty:
            rows.append({**base, 'result': 'not_used_in_asof'})
            continue
        if dg.equity.nunique() > 1:
            rows.append({**base, 'result': 'several_dataguide_values', 'dataguide': ';'.join(map(str, dg.equity.unique()))})
            continue
        v = float(dg.equity.iloc[0])
        dec = [ext[x] for x in first if x in ext and ext[x]['equity'] is not None]
        later_amounts = [a for x in later if x in ext
                         for a in ext[x]['amounts'] + ([ext[x]['equity']] if ext[x]['equity'] is not None else [])]
        if any(same_amount(v, d['equity']) for d in dec):
            cls = 'same'
        elif any(same_amount(v, a) for x in first if x in ext for a in ext[x]['amounts']):
            cls = 'tier_only'
        elif any(same_amount(-v, d['equity']) for d in dec):
            cls = 'sign'
        elif any(same_amount(v, a) for a in later_amounts):
            cls = 'later_filing_only'
        elif dec:
            cls = 'unexplained'
        else:
            cls = 'no_dart_value'
        rows.append({**base, 'result': cls, 'dataguide': v, 'dataguide_tier': dg.tier.iloc[0],
                     'asof_source': dg.source.iloc[0], 'dart_first': dec[0]['equity'] if dec else None,
                     'dart_tier': dec[0]['tier'] if dec else None,
                     'dart_reason': ';'.join(str(ext[x]['reason']) for x in first if x in ext and ext[x]['equity'] is None)})
    t = pd.DataFrame(rows)
    summary = {'groups': len(t), 'compared_groups': int((~t.result.eq('not_used_in_asof')).sum()),
               'by_result': t.result.value_counts().to_dict(),
               'by_sample_result': {f'{a}|{b}': int(n) for (a, b), n in t.groupby(['sample', 'result']).size().items()},
               'originals': len(got), 'filings': len(sel)}
    return t, summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['collect', 'compare'])
    ap.add_argument('--execute', action='store_true', help='실제 요청(없으면 표본 건수만 출력)')
    ap.add_argument('--max-calls', type=int, default=1000, help='이번 실행의 요청 상한(실패·재시도 포함)')
    ap.add_argument('--name', default=NAME, help='실행 이름(폴더). 기본 이름이 아니면 첫 실행 때 --selection이 필요')
    ap.add_argument('--selection', help='collect: 미리 고정한 공시 목록 CSV(열은 select()와 같음)')
    args = ap.parse_args(argv)
    root = Path.cwd().resolve()
    if args.command == 'compare' and args.name != NAME:
        ap.error('compare는 기본 표본만 지원')
    if not args.name.replace('_', '').replace('-', '').isalnum() or (args.selection and args.name == NAME):
        ap.error('이름은 영문·숫자·_·-만, 기본 표본에는 --selection을 쓸 수 없음')
    if args.command == 'compare':
        table, summary = compare(root)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if args.execute:
            out = root / 'outputs/run_id/DART_SAMPLE_CHECK' / datetime.now().strftime('%Y%m%dT%H%M%S')
            out.mkdir(parents=True, exist_ok=False)
            table.to_csv(out / 'compare.csv', index=False, encoding='utf-8-sig')
            (out / 'run.json').write_text(json.dumps({**summary, 'created': datetime.now().isoformat(),
                                                      'selection': (OUTPUT / NAME / 'selection.csv').as_posix()},
                                                     ensure_ascii=False, indent=2), encoding='utf-8')
            print('저장:', out)
        return
    folder = root / OUTPUT / args.name
    frozen = folder / 'selection.csv'
    if frozen.exists():
        frame = pd.read_csv(frozen, dtype=str, keep_default_na=False)
    elif args.selection:
        frame = pd.read_csv(root / args.selection, dtype=str, keep_default_na=False)
        if frame.rcept_no.duplicated().any() or not frame.rcept_no.str.fullmatch(r'\d{14}').all():
            raise ValueError('bad_receipts_in_selection')
    elif args.name == NAME:
        frame = select(root)
    else:
        ap.error('처음 실행하는 이름에는 --selection이 필요')
    summary = {'filings': len(frame), 'groups': int(frame.group_id.nunique()),
               'by_sample': frame.drop_duplicates('group_id')['sample'].value_counts().to_dict(),
               'by_year_kind': {f'{y}|{k}': int(n) for (y, k), n in
                                frame.groupby([frame.report_period_label.str[:4], 'report_kind']).size().items()},
               'run_dir': str(folder.relative_to(root)), 'raw_dir': str((RAW / args.name).as_posix()),
               'selection_frozen': frozen.exists(), 'max_calls': args.max_calls, 'network_enabled': args.execute}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not args.execute:
        print('DRY-RUN: 키 읽기·네트워크·파일 쓰기 없음.')
        return
    secret = dc.key_from_environment(root)
    folder.mkdir(parents=True, exist_ok=True)
    identity = {'mode': 'sample-check', 'candidate_count': len(frame), 'target_endpoints': len(frame),
                'selection_csv': str(frozen.relative_to(root)), 'raw_root': RAW.as_posix(),
                'seed': SEED, 'n_corrected': N_CORRECTED, 'n_plain': N_PLAIN,
                'policy': 'document.xml only; every version in sampled groups; 013/014 recorded; comparison is a separate step'}
    with dc.run_lock(folder), dc.keep_awake():
        dc.open_history_run(root, folder, frame, identity)
        saved = json.loads((folder / 'collection.json').read_text(encoding='utf-8'))
        if any(saved.get(k) != v for k, v in identity.items() if k != 'selection_csv_sha256'):
            raise ValueError('immutable_sample_selection_changed')
        rows = pd.read_csv(frozen, dtype=str, keep_default_na=False).to_dict('records')
        cache = sample_cache(root, folder / 'manifest.jsonl', {r['rcept_no'] for r in rows})
        collector = dc.Collector(root, folder, cache, args.max_calls, raw_parent=RAW)
        try:
            collector.collect_history(rows, secret, {'selection_csv': saved['selection_csv'],
                                                     'selection_csv_sha256': saved['selection_csv_sha256']},
                                      max_raw_bytes=int(3e9), total=len(rows))
        except Exception as error:
            print('안전하게 멈춤; 오류 종류:', type(error).__name__)
            raise SystemExit(1) from None


if __name__ == '__main__':
    main()
