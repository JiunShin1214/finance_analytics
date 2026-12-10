"""H2 debt hypothesis test; supports the team pipeline and preserves original results.

저장된 결과가 이미 있으면(2026-12-10) 다시 계산해 같은지만 확인하고 파일은 그대로 둔다. 다르면 다른 곳을 출력하고 멈춘다.
일부 파일만 있으면 계산 전에 멈춘다."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from src.evaluation import hypothesis_tests as original


def holm(res):
    names = ['H1', 'H2', 'H3', 'H4']
    if any(not np.isfinite(res[n]['p']) or not 0 <= res[n]['p'] <= 1 for n in names):
        raise ValueError('Invalid p-value')
    running = 0.0
    for i, n in enumerate(sorted(names, key=lambda n: res[n]['p'])):
        running = max(running, min(1., (4-i)*res[n]['p']))
        res[n]['p_holm'] = running


RESULT_FILES = ('original_tests.json', 'debt_tests.json', 'audit.json', 'h2_monthly_test.csv', 'table2.csv')
RTOL, ATOL = 1e-9, 1e-12   # 다른 컴퓨터에서 계산하면 생기는 소수점 끝자리 차이는 같은 값으로 본다(최종 표 과거 값 확인과 같은 기준)


def plain(x):
    """저장할 때와 같은 변환(json, default=float)을 거친 값."""
    return json.loads(json.dumps(x, ensure_ascii=False, default=float, allow_nan=False))


def differences(saved, now, path=''):
    """저장된 결과와 새로 계산한 결과(dict·list·수·글자)에서 다른 곳의 목록. 수는 RTOL·ATOL 안이면 같다."""
    if isinstance(saved, dict) and isinstance(now, dict):
        out = [f'{path}/{k}: 한쪽에만 있음' for k in sorted(set(saved) ^ set(now))]
        return out + [d for k in sorted(set(saved) & set(now)) for d in differences(saved[k], now[k], f'{path}/{k}')]
    if isinstance(saved, list) and isinstance(now, list):
        if len(saved) != len(now):
            return [f'{path}: 길이 {len(saved)} -> {len(now)}']
        return [d for i, (x, y) in enumerate(zip(saved, now)) for d in differences(x, y, f'{path}[{i}]')]
    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    if number(saved) and number(now):
        return [] if np.isclose(saved, now, rtol=RTOL, atol=ATOL) else [f'{path}: {saved} -> {now}']
    return [] if saved == now else [f'{path}: {saved!r} -> {now!r}']


def compare_saved(official, out, old, new, audit, j) -> list[str]:
    """저장된 결과 파일과 이번 계산을 비교한다. audit의 입력 해시는 설정 파일만 바뀌어도 달라지므로 월 수·빠진 달만 본다."""
    read = lambda f: json.loads(f.read_text(encoding='utf-8'))
    diffs = differences(read(official), plain(new), official.name) if official is not None else []
    diffs += differences(read(out / 'original_tests.json'), plain(old), 'original_tests')
    diffs += differences(read(out / 'debt_tests.json'), plain(new), 'debt_tests')
    keep = ('valid_months', 'missing_months_between_endpoints')
    diffs += differences({k: read(out / 'audit.json').get(k) for k in keep}, {k: plain(audit)[k] for k in keep}, 'audit')
    prev = pd.read_csv(out / 'h2_monthly_test.csv', index_col='base_month')
    if (list(prev.index.astype(str)) != list(j.index.astype(str)) or list(prev.columns) != list(j.columns)
            or not np.allclose(prev.to_numpy(float), j.to_numpy(float), rtol=RTOL, atol=ATOL, equal_nan=True)):
        diffs.append('h2_monthly_test.csv: 월 또는 값이 다름')
    return diffs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('result_json', nargs='?', help='Official pipeline JSON output')
    p.add_argument('--out', help='Separate audit output directory')
    p.add_argument('--h2-path', help='Explicit H2 feature table')
    a = p.parse_args()
    root = original.ROOT
    if a.result_json and a.out:
        p.error('Choose result_json or --out, not both')
    official = root / a.result_json if a.result_json else None
    out = (official.parent / (official.stem + '_debt') if official else
           root / (a.out or 'outputs/model_results/h2/report_debt_test_v1'))
    saved = ([official] if official is not None else []) + [out / n for n in RESULT_FILES]
    present = [f.is_file() for f in saved]
    if any(present) and not all(present):
        raise FileExistsError(f'Incomplete saved result; preserve and inspect: {out}')
    compare = all(present)   # 저장된 결과가 있으면 다시 계산해 같은지만 본다
    cfg = yaml.safe_load((root/'config/experiment.yaml').read_text(encoding='utf-8'))
    hp = root / (a.h2_path or cfg['PATHS']['h2'])
    pp = root / cfg['PATHS']['panel']
    print('1/3 Recompute original H1-H4 tests', flush=True)
    old = original.run(root, h2_path=hp) if a.h2_path else original.run(root)
    print('2/3 Compute observed-debt monthly IC and policy regression', flush=True)
    keys = original.KEY
    h = pd.read_parquet(hp, columns=keys+['eligible','debt','debt_raw','policy'])
    h = h.loc[h.base_month.between(*original.BASE_MONTHS)].copy()
    if h.duplicated(keys).any():
        raise ValueError('Duplicate H2 keys')
    # Keep only rows eligible in the common panel, in memory (2026-12-07). h2.parquet still carries
    # 241 rows made under an older eligibility; the result equals the separately saved team table.
    from src.features.h2 import BASE_FIRST, BASE_LAST
    panel = pd.read_parquet(pp, columns=['stock_id', 'month', 'eligible'])
    expected = panel.loc[panel.month.between(BASE_FIRST, BASE_LAST) & panel.eligible.eq(True),
                         ['stock_id', 'month']].rename(columns={'month': 'base_month'})
    h = h.merge(expected, on=keys, how='right', validate='one_to_one', indicator=True)
    if not h.pop('_merge').eq('both').all():
        raise ValueError('H2 table misses eligible panel rows')
    if not h.eligible.eq(True).fillna(False).all():
        raise ValueError('H2 contains ineligible rows')

    h = h.loc[h.eligible.eq(True)].copy()
    for col in ['debt','debt_raw','policy']:
        h[col] = pd.to_numeric(h[col], errors='raise').replace([np.inf,-np.inf], np.nan)
    pol = h.dropna(subset=['policy']).groupby('base_month').policy
    if (pol.nunique() > 1).any():
        raise ValueError('Policy is not constant within month')
    policy = pol.first()
    ret = pd.read_parquet(pp, columns=['stock_id','month','return'])
    ret['base_month'] = (pd.PeriodIndex(ret.month, freq='M')-1).astype(str)
    ret = ret.loc[ret.base_month.between(*original.BASE_MONTHS),keys+['return']].copy()
    if ret.duplicated(keys).any():
        raise ValueError('Duplicate return keys')
    ret['return'] = pd.to_numeric(ret['return'],errors='raise').replace([np.inf,-np.inf],np.nan)
    # Primary: actual observed raw debt ratio, not ML imputed values.
    h = h.dropna(subset=['debt_raw','debt'])
    s = original.monthly_ic(h[keys+['debt_raw']], 'debt_raw', ret)
    j = pd.concat([s.rename('b'),policy.rename('z')],axis=1).dropna().sort_index()
    if len(j)<12 or not np.isfinite(j.z.std(ddof=1)) or j.z.std(ddof=1)<=0:
        raise ValueError('Insufficient valid months or constant policy')
    j['policy_z'] = (j.z-j.z.mean())/j.z.std(ddof=1)
    counts = h.merge(ret,on=keys,validate='one_to_one').dropna(subset=['return']).groupby('base_month').size()
    j['n_stocks'] = counts.reindex(j.index)
    X = np.column_stack([np.ones(len(j)),j.policy_z])
    b,se,t,pv,L,T,t0 = original.ols_nw(j.b.to_numpy(),X)
    new = {k:dict(v) for k,v in old.items()}
    new['H2'] = dict(stat='γ(정책점수 1 표준편차당)',est=b[1],se=se[1],t=t[1],p=pv[1],L=L,T=T,t_simple=t0[1],sign=1,mean_slope=b[0],mean_slope_t=t[0],months=[j.index.min(),j.index.max()])
    holm(new)
    full = pd.period_range(j.index.min(),j.index.max(),freq='M').astype(str)
    gaps = sorted(set(full)-set(j.index))
    # Same observed-month HAC ordering as original team test; flag gaps explicitly.
    audit = {'primary_debt':'debt_raw (observed, eligible, nonmissing debt)','base_month_bounds':list(original.BASE_MONTHS),'valid_months':len(j),'missing_months_between_endpoints':gaps,'hac_note':'Original team HAC uses ordered observed months, not calendar gaps.','inputs_sha256':{str(f.relative_to(root)):hashlib.file_digest(f.open('rb'),'sha256').hexdigest() for f in (hp,pp,root/'config/experiment.yaml',Path(original.__file__))},'final_test_used':False}
    if compare:
        print('3/3 Compare with saved results (files are not changed)', flush=True)
        diffs = compare_saved(official, out, old, new, audit, j)
        for n in ['H1','H2','H3','H4']:
            v=new[n]
            print(f"{n}: est={v['est']:+.6f} t={v['t']:.4f} p={v['p']:.6g} Holm={v['p_holm']:.6g} T={v['T']} L={v['L']}")
        if diffs:
            print('저장된 결과와 다름:', *diffs[:30], sep='\n  ')
            raise SystemExit(1)
        print(f'저장된 결과와 같음: {official if official is not None else out}')
        return
    print('3/3 Save separate report results',flush=True)
    out.mkdir(parents=True,exist_ok=False)
    for name,result in [('original_tests',old),('debt_tests',new),('audit',audit)]:
        (out/f'{name}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,default=float,allow_nan=False),encoding='utf-8')
    j.to_csv(out/'h2_monthly_test.csv',index_label='base_month')
    rows=[]
    for n in ['H1','H2','H3','H4']:
        v=new[n]
        rows.append({'hypothesis':n,**v,'supported':bool(v['est']*v['sign']>0 and v['p_holm']<.05)})
        print(f"{n}: est={v['est']:+.6f} t={v['t']:.4f} p={v['p']:.6g} Holm={v['p_holm']:.6g} T={v['T']} L={v['L']}")
    pd.DataFrame(rows).to_csv(out/'table2.csv',index=False,encoding='utf-8-sig')
    print(f'Missing calendar months: {len(gaps)}; {gaps}')
    if official is not None:
        official.parent.mkdir(parents=True, exist_ok=True)
        with official.open('x', encoding='utf-8') as f:
            json.dump(new, f, ensure_ascii=False, indent=2, default=float, allow_nan=False)
        print(f'Official result: {official}')
    print(f'Saved: {out}')

if __name__=='__main__':
    main()
