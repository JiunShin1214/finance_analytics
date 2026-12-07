"""Exploratory H2 subset sensitivity, frozen historical development reference.
Run from the ORIGINAL development checkout, not the final submission checkout.
No baseline refit, no final-test scoring, no modification of existing files.
"""
from __future__ import annotations
import argparse
from itertools import combinations
import json
import hashlib
import os
import time
from importlib.metadata import version
from pathlib import Path
import platform
import subprocess
import numpy as np
import pandas as pd
import yaml
from src.h2.models import specialist as s, regime as rg, blend as bl
from src.h2.evaluation import reproduce_specialist as rep
from src.h2.experiments import evaluate_h2_exante_universe as exa
from src.h2.preprocessing.build_bok_rate_history import make

KEY = list(bl.KEY)
FEATURES = list(s.FEATURES)
# Nested economic groups, NOT chosen using observed validation IC.
ORDER = ['x_debt', 'x_policy_x_debt', 'x_policy', 'x_policy_change',
         'x_debt_change', 'x_rate_change', 'x_policy_change_x_debt', 'x_rate_change_x_debt']
MONTHS = list(pd.period_range('2006-01', '2021-12', freq='M').astype(str))


def subsets(mode):
    if set(ORDER) != set(FEATURES) or len(FEATURES) != 8:
        raise ValueError('Historical feature contract drift')
    canonical = lambda v: tuple(c for c in FEATURES if c in v)
    path = [canonical(ORDER[:k]) for k in range(1, 9)]
    # Fit anchor first, to fail before interpreting any new subset.
    result = [tuple(FEATURES)] + path[:-1]
    if mode == 'all':
        result += [c for k in range(1, 9) for c in combinations(FEATURES, k)]
    return list(dict.fromkeys(result))


def csv(p):
    return pd.read_csv(p, dtype={k: str for k in KEY}, encoding='utf-8-sig')


def ic(x, y):
    if len(x) < 3 or pd.Series(x).nunique() < 2 or pd.Series(y).nunique() < 2:
        return np.nan
    return float(pd.Series(np.asarray(x)).corr(pd.Series(np.asarray(y)), method='spearman'))


def atomic_json(path, payload):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def records(frame):
    return frame.astype(object).where(pd.notna(frame), None).to_dict('records')


def frame_digest(frame):
    digest = hashlib.sha256()
    digest.update(str(list(zip(frame.columns, map(str, frame.dtypes)))).encode())
    try:
        hashed=pd.util.hash_pandas_object(frame,index=False)
    except TypeError:
        hashed=pd.util.hash_pandas_object(frame.astype(str),index=False)
    digest.update(hashed.to_numpy().tobytes())
    return digest.hexdigest()


def log(message):
    print(f'[{time.strftime("%H:%M:%S")}] {message}', flush=True)


def main():
    started = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['path', 'all'], default='path')
    p.add_argument('--models', default='xgb_pairwise')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--xgb-device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--out', type=Path, default=None)
    m = p.add_mutually_exclusive_group()
    m.add_argument('--check-only', action='store_true')
    m.add_argument('--execute', action='store_true')
    p.add_argument('--resume', action='store_true', help='Resume verified completed subsets in v2 output')
    a = p.parse_args(); root = Path.cwd(); a.root = root
    if a.resume and not a.execute: p.error('--resume requires --execute')
    kinds = a.models.split(',')
    if not kinds or len(kinds) != len(set(kinds)) or not set(kinds) <= set(s.KINDS):
        raise ValueError('Invalid models')
    out = root / (a.out or Path(f'outputs/model_results/h2/feature_count_{a.mode}_v2'))
    if a.execute and out.exists() and not a.resume: raise FileExistsError(out)
    if a.resume and not (out/'run_audit.json').is_file(): raise FileNotFoundError('No v2 audit to resume')
    log('1/7 Verify configuration and historical file/code hashes')
    cfg = yaml.safe_load((root/'config/experiment.yaml').read_text(encoding='utf-8-sig'))
    h = yaml.safe_load((root/'config/h2.yaml').read_text(encoding='utf-8-sig'))['h2_specialist']
    run = rep.config_check(h, cfg)
    for path, digest in h['audited_inputs_sha256'].items(): rep.verify(root/path, digest)
    ref = root/h['reference']
    for name, digest in h['reference_sha256'].items(): rep.verify(ref/name, digest)
    r = json.loads((ref/'run_audit.json').read_text(encoding='utf-8-sig'))
    if r['test_used'] is not False or r['rule'] != rg.RULE or r['alpha'] != .05 or r['settings'] != run or not set(kinds) <= set(r['models']):
        raise ValueError('Reference settings mismatch')
    dp = root/'outputs/model_results/h2/overfit_diagnostic_v1/run_audit.json'
    rep.verify(dp, r['reference_diagnostic_sha256']['run_audit.json'])
    diag = json.loads(dp.read_text(encoding='utf-8-sig'))
    if a.threads != diag['threads'] or a.xgb_device != diag['xgb_device']:
        raise ValueError('Use historical threads/device')
    if list(exa.EIGHT) != FEATURES: raise ValueError('Feature order drift')
    a.h2_archive = Path(h['feature_path']); a.period_policy = 'full'; a.sample_policy = 'fill'
    a.min_stocks = 20; a.min_train_months = 5; a.smoke = False
    for mod in [exa.rb, exa.prev, exa.spec, exa.ind, exa.old]:
        exa.spec.hash_match(diag['code_sha256'], root, 'src/h2/experiments/'+Path(mod.__file__).name)
    log('2/7 Verify development-only panel / eligibility')
    # Reject a modern/test-inclusive panel before shared preprocessing.
    for field in ['panel','eligibility']:
        dates = pd.read_parquet(root/cfg['PATHS'][field], columns=['month']).month.astype(str)
        if not dates.between('2000-01','2021-12').all():
            raise PermissionError(f'{field}: original development snapshot required')
    log('3/7 Build shared model inputs (may take several minutes)')
    tick=time.monotonic()
    d, base, full, labels, folds, _ = exa.prev.prepare(root,cfg,a)
    log(f'3/7 done: {time.monotonic()-tick:.1f}s, {len(d):,} rows')
    d = rep.normalize(d)
    if len(base)!=30 or len(full)!=34 or base!=diag['baseline_features']:
        raise ValueError('Historical common model drift')
    log('4/7 Build H2 archive features')
    tick=time.monotonic()
    z,path = exa.rb.archive_frame(root,cfg,d,a.h2_archive); z=rep.normalize(z)
    log(f'4/7 done: {time.monotonic()-tick:.1f}s')
    if path.resolve()!=(root/h['feature_path']).resolve(): raise ValueError('H2 source mismatch')
    if z.fit_member.isna().any() or not z.fit_member.isin([True,False]).all(): raise ValueError('Invalid fit flags')
    z['fit_member']=z.fit_member.astype(bool)
    log('5/7 Reconstruct expanding folds and known-month rate gate')
    _,rates=make(); rates=rates[['feature_month','rate_change_pp']].copy()
    gate=rg.build_regime_gate(rates,sorted(z.target_month.unique()))
    hikes=set(gate.loc[gate[rg.RULE],'target_month'])
    histories={}; plans=[]
    for f in folds:
        year=int(f['valid_year']); lo,hi=f['train_years']; start,end=f'{lo}-01',f'{hi}-12'
        if end!=s.annual_train_end(year) or int(f.get('inner_valid_year',year-1))!=year-1: raise ValueError('Fold cutoff drift')
        tr=z.loc[z.fit_member & z.target_month.between(start,end) & z.target_month.isin(hikes), KEY+FEATURES+['y']].copy().sort_values(['target_month','stock_id'])
        if not np.isfinite(tr.y).all(): raise ValueError('Invalid training labels')
        counts=tr.groupby('target_month').size()
        plans.append(dict(valid_year=year,train_end=end,train_months=len(counts),min_month_stocks=int(counts.min()) if len(counts) else 0,ready=bool(len(counts)>=rg.MIN_TRAIN_MONTHS and counts.ge(rg.MIN_STOCKS).all())))
        histories[year]=tr
    routing=rg.route_months(rates,MONTHS,pd.DataFrame(plans)); active=sorted(rg.active_target_months(routing))
    if active!=sorted(r['active_target_months']): raise ValueError('Active-month drift')
    log('6/7 Prepare full ex-ante prediction universe (may take several minutes)')
    tick=time.monotonic()
    ex,path=exa.prepare_exante(root,cfg,a,active,base,labels); ex=rep.normalize(ex)
    log(f'6/7 done: {time.monotonic()-tick:.1f}s, {len(ex):,} rows')
    if path.resolve()!=(root/h['feature_path']).resolve() or len(ex)!=r['exante_rows_per_model']: raise ValueError('Ex-ante scope drift')
    ex=ex[KEY+FEATURES].copy(); exa.keys(ex)
    elig=pd.read_parquet(root/cfg['PATHS']['eligibility'],columns=['stock_id','month','eligible'])
    e=elig.loc[elig.eligible.eq(True),['stock_id','month']].rename(columns={'month':'base_month'}).copy()
    e['target_month']=(pd.PeriodIndex(e.base_month,freq='M')+1).astype(str)
    e=rep.keys(e.loc[e.target_month.isin(active)]); bl._same_keys(ex,e,'Independent eligibility')
    # Labels come from the old evaluation universe ONLY after forecast scores are fixed.
    ev=z.loc[z.target_month.isin(active)&z.y.notna(),KEY+['y']].copy()
    exa.keys(ev)
    log('7/7 Verify frozen baseline, monthly IC, and historical fit scope')
    pred=csv(ref/'exante_active_predictions.csv'); fit=csv(ref/'fit_audit.csv')
    mr=csv(ref/'monthly_comparison.csv'); combos=subsets(a.mode)
    references={}
    for kind in kinds:
        b=pred.loc[pred.model.eq(kind),KEY+['without_h2','h2_score','final_score']].copy()
        bl._same_keys(b,ex,'Frozen baseline universe')
        check=exa.blend_scores(b[KEY+['without_h2','h2_score']])
        q=b.merge(check[KEY+['final_score']],on=KEY,suffixes=('_old','_new'),validate='one_to_one')
        if not np.allclose(q.final_score_old,q.final_score_new,rtol=0,atol=1e-12): raise ValueError('Frozen blend drift')
        monthly=mr.loc[mr.model.eq(kind)&mr.scope.eq('all_stocks')].sort_values('target_month').copy()
        if monthly.target_month.tolist()!=MONTHS or sorted(monthly.loc[monthly.active.eq(True),'target_month'])!=active: raise ValueError('Monthly reference drift')
        # Validate realized target universe and reference ICs before fitting new models.
        joined=ev.merge(b,on=KEY,how='left',validate='one_to_one')
        if joined.without_h2.isna().any(): raise ValueError('Evaluation rows outside frozen universe')
        for month,g in joined.groupby('target_month'):
            row=monthly.loc[monthly.target_month.eq(month)].iloc[0]
            if len(g)!=int(row.n) or not np.isclose(ic(g.without_h2,g.y),row.baseline_ic,atol=1e-10,rtol=0) or not np.isclose(ic(g.final_score,g.y),row.new_combined_ic,atol=1e-10,rtol=0): raise ValueError(f'Evaluation reference mismatch: {kind} {month}')
        if sorted(joined.target_month.unique())!=active: raise ValueError('Evaluation month mismatch')
        for year in sorted({int(m[:4]) for m in active}):
            tr=histories[year]; am=[m for m in active if m.startswith(str(year)+'-')]
            rf=fit.loc[fit.model.eq(kind)&fit.valid_year.eq(year)]
            if len(rf)!=1: raise ValueError('Missing historical fold')
            f=rf.iloc[0]
            if (len(tr)!=f.h2_train_rows or tr.target_month.nunique()!=f.h2_train_months or tr.target_month.min()!=f.h2_train_start or tr.target_month.max()!=f.h2_train_end or len(ex.loc[ex.target_month.isin(am)])!=f.eval_rows or ';'.join(am)!=f.eval_month_list or f.trees!=500): raise ValueError(f'Fit scope drift: {kind} {year}')
        references[kind]=(b,monthly)
    years=sorted({int(m[:4]) for m in active})
    print('Active months:',active,'| rows:',len(ex),'| subsets:',len(combos),'| planned fits:',len(combos)*len(years)*len(kinds),flush=True)
    if not a.execute:
        print('CHECK-ONLY passed; no model fitting or file writes.'); return
    log(f'Preparation passed in {time.monotonic()-started:.1f}s')
    out.mkdir(parents=True,exist_ok=a.resume)
    checkpoints=out/'checkpoints'
    checkpoints.mkdir(exist_ok=a.resume)
    audit=dict(status='running',test_used=False,submission_certified=False,mode=a.mode,models=kinds,active_months=active,alpha=.05,reference=str(ref),reference_sha256={n:rep.sha(ref/n) for n in ['run_audit.json','fit_audit.csv','monthly_comparison.csv','exante_active_predictions.csv']},input_sha256=h['audited_inputs_sha256'],run=run,threads=a.threads,device=a.xgb_device,python=platform.python_version(),git_commit=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True).stdout.strip(),script_sha256=rep.sha(__file__),notes='Exploratory same development data; no independent subset selection; no historical PIT certification; frozen baseline and active universe; no final test.')
    # Resume requires identical settings, code, inputs, transformed rows and dependency versions.
    audit['checkpoint_version']=2
    audit['versions']={k:version(k) for k in ('numpy','pandas','scipy','xgboost','lightgbm','statsmodels')}
    audit['prepared_sha256']={
        'forecast':frame_digest(ex), 'evaluation':frame_digest(ev),
        'routing':frame_digest(routing),
        **{f'train_{y}':frame_digest(histories[y]) for y in years},
        **{f'baseline_{k}':frame_digest(references[k][0]) for k in kinds},
        **{f'monthly_{k}':frame_digest(references[k][1]) for k in kinds}}
    # Git commit may change for unrelated docs; actual script, inputs and prepared frames are checked.
    identity={k:v for k,v in audit.items() if k not in ('status','git_commit')}
    signature=hashlib.sha256(json.dumps(identity,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    audit['signature']=signature
    if a.resume:
        prior=json.loads((out/'run_audit.json').read_text(encoding='utf-8'))
        if prior.get('signature')!=signature:
            raise ValueError('Resume fingerprint mismatch. Use a new --out; do not mix experiments.')
        if prior.get('status')=='complete':
            log('Experiment already marked complete; rechecking checkpoints before rebuilding summaries.')
    def write_audit(): atomic_json(out/'run_audit.json',audit)
    def write_partial():
        tmp=out/'subset_summary.tmp.csv'
        pd.DataFrame(summaries).to_csv(tmp,index=False,encoding='utf-8-sig')
        os.replace(tmp,out/'subset_summary.csv')
    write_audit(); summaries=[]; month_rows=[]; fit_rows=[]
    total=len(combos)*len(kinds); new_done=0; fit_started=time.monotonic()
    log(f'Learning start: {total} subsets, {total*len(years)} fits (before resume skips)')
    for kind in kinds:
        b,monthly=references[kind]
        for i,cols in enumerate(combos,1):
            pieces=[]; sid='|'.join(c.removeprefix('x_') for c in cols)
            checkpoint=checkpoints/f'{kind}_{i:03d}.json'
            if checkpoint.exists():
                if not a.resume: raise FileExistsError(checkpoint)
                saved=json.loads(checkpoint.read_text(encoding='utf-8'))
                payload=saved['payload']
                if saved['sha256']!=hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest():
                    raise ValueError(f'Checkpoint checksum mismatch: {checkpoint}')
                if payload['signature']!=signature or payload['model']!=kind or payload['subset']!=sid:
                    raise ValueError(f'Checkpoint identity mismatch: {checkpoint}')
                row=payload['summary']; per=pd.DataFrame(payload['monthly']); recs=payload['fits']
                if row['model']!=kind or row['subset']!=sid or row['k']!=len(cols) or per.target_month.tolist()!=MONTHS or [f['valid_year'] for f in recs]!=years:
                    raise ValueError(f'Checkpoint coverage mismatch: {checkpoint}')
                summaries.append(row); month_rows.append(per); fit_rows.extend(recs)
                write_partial()
                log(f'{kind} {i}/{len(combos)} k={len(cols)} already complete; skipped')
                continue
            recs=[]; subset_start=time.monotonic()
            for j,year in enumerate(years,1):
                tick=time.monotonic()
                log(f'{kind} {i}/{len(combos)} k={len(cols)} fold {j}/{len(years)} year={year} START')
                tr=histories[year]; va=ex.loc[ex.target_month.str.startswith(str(year)+'-')].sort_values(['target_month','stock_id'])
                if tr.target_month.max()>=va.target_month.min(): raise ValueError('Chronology violation')
                score,_,n=exa.old.fit_predict(tr,va[list(cols)],list(cols),kind,s.frozen_run(),a.threads,'cpu' if kind=='lgb_rankreg' else a.xgb_device)
                if n!=500 or np.asarray(score).shape!=(len(va),) or not np.isfinite(score).all(): raise ValueError('Invalid model scores')
                pieces.append(va[KEY].assign(h2_score=score))
                recs.append(dict(model=kind,subset=sid,k=len(cols),valid_year=year,train_rows=len(tr),train_months=tr.target_month.nunique(),train_end=tr.target_month.max(),forecast_rows=len(va),trees=n,seconds=time.monotonic()-tick))
                log(f'{kind} {i}/{len(combos)} fold {j}/{len(years)} done: {time.monotonic()-tick:.1f}s')
            expert=pd.concat(pieces,ignore_index=True); bl._same_keys(expert,b,'Subset scores')
            if len(cols)==8: rep.compare_scores(b[KEY+['h2_score']],expert,kind)
            blend=exa.blend_scores(b[KEY+['without_h2']].merge(expert,on=KEY,validate='one_to_one'))
            evaluated=ev.merge(blend,on=KEY,how='left',validate='one_to_one')
            if evaluated.final_score.isna().any(): raise ValueError('Missing score')
            per=monthly[['target_month','active','n','baseline_ic']].copy(); per['combined_ic']=per.baseline_ic; per['expert_ic']=np.nan
            for month,g in evaluated.groupby('target_month'):
                loc=per.target_month.eq(month)
                per.loc[loc,'combined_ic']=ic(g.final_score,g.y); per.loc[loc,'expert_ic']=ic(g.h2_score,g.y)
            if not np.isfinite(per.combined_ic).all(): raise ValueError('Undefined ensemble IC')
            if len(cols)==8 and not np.allclose(per.combined_ic,monthly.new_combined_ic,rtol=0,atol=1e-10): raise ValueError('Eight-feature IC anchor mismatch')
            per['delta_ic']=per.combined_ic-per.baseline_ic
            on=per.loc[per.active.eq(True)]
            row=dict(model=kind,subset=sid,k=len(cols),months=len(per),active_months=len(on),baseline_ic=per.baseline_ic.mean(),combined_ic=per.combined_ic.mean(),delta_ic=per.delta_ic.mean(),active_baseline_ic=on.baseline_ic.mean(),active_combined_ic=on.combined_ic.mean(),active_delta_ic=on.delta_ic.mean(),active_win_months=int(on.delta_ic.gt(0).sum()),expert_active_ic=on.expert_ic.mean(),expert_valid_months=int(on.expert_ic.notna().sum()))
            per=per.assign(model=kind,subset=sid,k=len(cols))
            # One atomic checkpoint per fully completed subset, including all its fold/month records.
            payload=dict(signature=signature,model=kind,subset=sid,
                         summary=records(pd.DataFrame([row]))[0],monthly=records(per),fits=records(pd.DataFrame(recs)))
            atomic_json(checkpoint,dict(payload=payload,sha256=hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest()))
            summaries.append(row); month_rows.append(per); fit_rows.extend(recs)
            write_partial(); new_done+=1
            elapsed=time.monotonic()-fit_started
            eta=elapsed/new_done*(total-len(summaries))
            log(f'{kind} {i}/{len(combos)} k={len(cols)} {sid} delta={row["delta_ic"]:+.8f}; subset {time.monotonic()-subset_start:.1f}s; rough remaining {eta/60:.1f} min')
    summary=pd.DataFrame(summaries)
    summary.sort_values(['model','k','subset']).to_csv(out/'subset_summary.csv',index=False,encoding='utf-8-sig')
    pd.concat(month_rows,ignore_index=True).to_csv(out/'monthly_rankic.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(fit_rows).to_csv(out/'fit_audit.csv',index=False,encoding='utf-8-sig')
    # Descriptive maximum, median and spread by k; NOT a valid independent optimum.
    agg=summary.groupby(['model','k']).agg(subsets=('subset','size'),mean_delta=('delta_ic','mean'),median_delta=('delta_ic','median'),min_delta=('delta_ic','min'),max_delta=('delta_ic','max'),positive_subsets=('delta_ic',lambda x:int((x>0).sum()))).reset_index()
    if len(summary)!=total or len(fit_rows)!=total*len(years): raise ValueError('Incomplete experiment')
    agg.to_csv(out/'feature_count_summary.csv',index=False,encoding='utf-8-sig')
    best=summary.sort_values(['model','k','delta_ic','subset'],ascending=[True,True,False,True]).groupby(['model','k'],as_index=False).head(1)
    best.to_csv(out/'descriptive_best_by_k.csv',index=False,encoding='utf-8-sig')
    routing.to_csv(out/'routing.csv',index=False,encoding='utf-8-sig')
    audit.update(status='complete',subsets_per_model=len(combos),fits=len(fit_rows)); write_audit()
    print(agg.to_string(index=False)); print('Saved:',out)

if __name__=='__main__': main()
