"""H2 debt hypothesis test; supports the team pipeline and preserves original results."""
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
    if out.exists() or (official is not None and official.exists()):
        raise FileExistsError(f'Choose a new output path: {out}')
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
    if a.h2_path:
        from src.features.h2 import BASE_FIRST, BASE_LAST

        panel = pd.read_parquet(
            pp, columns=['stock_id', 'month', 'eligible']
        )

        expected = panel.loc[
            panel.month.between(BASE_FIRST, BASE_LAST)
            & panel.eligible.eq(True),
            ['stock_id', 'month']
        ].rename(columns={'month': 'base_month'})

        expected_keys = pd.MultiIndex.from_frame(
            expected[keys]
        ).sort_values()

        actual_keys = pd.MultiIndex.from_frame(
            h[keys]
        ).sort_values()

        if not h.eligible.eq(True).fillna(False).all():
            raise ValueError('H2 contains ineligible rows')

        if not expected_keys.equals(actual_keys):
            raise ValueError('H2 eligibility differs from team panel')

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
