"""Development-only Appendix F replay, never fits models or reads final-test data.

Bootstrap once from the historical local result files (--build --execute).
Then verify the compact shared results (--execute), including all 255 stored
monthly-IC series. Only the nine series with score-level evidence are exported
in the common team format. Historical subset ICs are NOT score-level replays.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[3]
OUT = Path('outputs/model_results/h2')
ARCHIVE = OUT / 'feature_count_all_v2/result.zip'
MODELS = ('lgb_rankreg', 'xgb_rankreg', 'xgb_pairwise')
MONTHS = pd.period_range('2006-01', '2021-12', freq='M').astype(str).tolist()
ACTIVE = ['2008-09', '2010-08', '2010-12', '2011-02', '2011-04', '2011-07',
          '2017-12', '2018-12', '2021-09', '2021-12']
FEATURES = ['debt', 'policy', 'policy_change', 'policy_x_debt', 'debt_change',
            'rate_change', 'policy_change_x_debt', 'rate_change_x_debt']
KEY = ['stock_id', 'target_month']
EXKEY = ['stock_id', 'base_month', 'target_month']
BASE = 'historical_cpu_base+h1+h3+h4'
OLD = BASE + '+h2_8_gate95_5_historical'
NEW = BASE + '+h2_8_gate95_5_eligibility_aligned'
PRED = KEY + ['model', 'input_set', 'score']
MONTH = ['target_month', 'model', 'input_set', 'n', 'ic']
REF_ZIP = 'replay_reference/result.zip'
REF_ACTIVE = 'exante_active_predictions.csv'
REF_MONTH = 'monthly_comparison.csv'
MANIFEST = 'replay_manifest.csv'
FILES = [REF_ZIP, 'predictions.parquet', 'monthly_ic.csv',
         'summary.csv', 'appendix_f_subsets.csv', 'appendix_f_feature_count.csv']
TOL = 1e-10


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def verify(path, expected):
    require(sha(path) == expected, f'SHA256 mismatch: {path}')


def portable_sha(path):
    # Git may translate text line endings on Windows; binary ZIP/parquet stay exact.
    if path.suffix == '.csv':
        return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    return sha(path)



def csv(path):
    return pd.read_csv(path, encoding='utf-8-sig',
                       dtype={k: str for k in EXKEY}, float_precision='round_trip')


def check_keys(frame, key, label):
    require(not frame[key].isna().any().any(), f'{label}: null keys')
    require(not frame.duplicated(key).any(), f'{label}: duplicate keys')
    require(all(frame[k].astype(str).str.strip().ne('').all() for k in key),
            f'{label}: blank keys')


def align(expected, actual, key, label):
    check_keys(expected, key, label + ' expected')
    check_keys(actual, key, label + ' actual')
    q = expected.merge(actual, on=key, how='outer', validate='one_to_one', indicator=True)
    require(q['_merge'].eq('both').all(), f'{label}: key mismatch: {q._merge.value_counts().to_dict()}')
    return q.drop(columns='_merge')


def close(a, b, label, atol=TOL, rtol=0):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            and np.allclose(a, b, atol=atol, rtol=rtol), f'{label}: numeric mismatch')



def check_active_baseline(saved, exante, model):
    """Use the historical raw_score_check contract for native XGB predictions.

    A short decimal CSV token can differ in float64 while decoding to the
    identical native float32 prediction. Keep the original values for ranking
    and scoring; the cast is ONLY a strict identity check, not a repair.
    """
    label = model + ' active baseline alignment'
    a, b = np.asarray(saved, dtype=np.float64), np.asarray(exante, dtype=np.float64)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(),
            label + ': shape or nonfinite scores')
    maxdiff = float(np.max(np.abs(a-b))) if a.size else 0.
    if model.startswith('xgb'):
        with np.errstate(over='ignore', invalid='ignore'):
            a32, b32 = a.astype(np.float32), b.astype(np.float32)
        require(np.isfinite(a32).all() and np.isfinite(b32).all(),
                label + ': nonfinite native float32')
        require(np.array_equal(b, b32.astype(np.float64)),
                label + ': ex-ante scores are not native float32 promoted to float64')
        mismatch = int(np.count_nonzero(a32.view(np.uint32) != b32.view(np.uint32)))
        require(mismatch == 0,
                f'{label}: {mismatch}/{a.size} genuine native float32 mismatches; '
                f'max float64 abs diff={maxdiff:.17g}')
        print(f'{label}: native float32 exact; max CSV float64 abs diff={maxdiff:.17g}',
              flush=True)
    else:
        close(a, b, label, atol=1e-8)
        print(f'{label}: float64 check passed; max abs diff={maxdiff:.17g}', flush=True)
    return maxdiff


def read_archive(path):
    def member(z, name):
        matches = [n for n in z.namelist() if Path(n).name == name and not n.endswith('/')]
        require(len(matches) == 1, f'Unexpected archive members: {name}')
        return z.read(matches[0])
    with ZipFile(path) as z:
        require(z.testzip() is None, 'Archive CRC failure')
        audit = json.loads(member(z, 'run_audit.json'))
        tables = {name: csv(io.BytesIO(member(z, name + '.csv'))) for name in
                  ['monthly_rankic', 'subset_summary', 'feature_count_summary',
                   'descriptive_best_by_k', 'fit_audit', 'routing']}
    require(audit['status'] == 'complete' and audit['mode'] == 'all'
            and audit['test_used'] is False and audit['submission_certified'] is False
            and audit['models'] == ['xgb_pairwise'] and audit['subsets_per_model'] == 255
            and audit['fits'] == 1530 and audit['active_months'] == ACTIVE
            and audit['alpha'] == .05, 'Historical run contract mismatch')
    return audit, tables


def validate_archive(t, counts, baseline=None, historical=None):
    """Audit saved ICs and reported statistics; no subset predictions invented."""
    d = t['monthly_rankic'].copy()
    subsets = {'|'.join(c) for k in range(1, 9) for c in combinations(FEATURES, k)}
    require(set(d.model) == {'xgb_pairwise'} and set(d.subset) == subsets
            and len(d) == 255 * 192, 'Subset grid mismatch')
    check_keys(d, ['model', 'subset', 'target_month'], 'subset monthly')
    require(d.target_month.isin(MONTHS).all(), 'Subset date outside development')
    require(d.groupby('subset').size().eq(192).all(), 'Incomplete subset')
    require(d.k.eq(d.subset.str.split('|', regex=False).str.len()).all(), 'Subset k mismatch')
    require(d.n.eq(d.target_month.map(counts)).all(), 'Subset n differs from common counts')
    require(d.active.eq(d.target_month.isin(ACTIVE)).all(), 'Subset active flags differ')
    for col in ['baseline_ic', 'combined_ic']:
        require(np.isfinite(d[col]).all() and d[col].abs().le(1).all(), f'Invalid {col}')
    close(d.delta_ic, d.combined_ic - d.baseline_ic, 'Stored subset delta')
    close(d.loc[~d.active, 'delta_ic'], np.zeros((~d.active).sum()), 'Inactive delta')
    require(d.groupby('target_month').baseline_ic.nunique().eq(1).all(), 'Subset baseline drift')
    if baseline is not None:
        close(d.baseline_ic, d.target_month.map(baseline), 'All subset baselines vs replay')
    full = d.loc[d.k.eq(8)].set_index('target_month').reindex(MONTHS)
    if historical is not None:
        close(full.combined_ic, historical.reindex(MONTHS), 'Eight-feature historical anchor')
    fits = t['fit_audit']
    require(set(fits.model) == {'xgb_pairwise'} and len(fits) == 1530
            and set(fits.subset) == subsets, 'Fit audit coverage')
    check_keys(fits, ['model', 'subset', 'valid_year'], 'fit audit')
    require(fits.groupby('subset').size().eq(6).all() and
            set(fits.valid_year) == {2008, 2010, 2011, 2017, 2018, 2021} and
            fits.trees.eq(500).all() and fits.train_months.ge(5).all(), 'Fit audit settings')
    require((fits.train_end.astype(str) <= (fits.valid_year - 2).astype(str) + '-12').all(),
            'Historical fold chronology')
    routing = t['routing'].sort_values('target_month')
    require(routing.target_month.tolist() == MONTHS and
            routing.loc[routing.h2_active.eq(True), 'target_month'].tolist() == ACTIVE,
            'Archived routing differs')
    rows = []
    for subset, g in d.groupby('subset', sort=True):
        g = g.sort_values('target_month'); on = g.loc[g.active]
        x = g.delta_ic.to_numpy(float)
        if np.all(x == 0):
            p = 1.0
        else:
            fit = sm.OLS(x, np.ones((len(x), 1))).fit(cov_type='HAC', cov_kwds={'maxlags': 6})
            p = float(fit.pvalues[0])
        require(np.isfinite(p), f'Undefined HAC p: {subset}')
        rows.append(dict(model='xgb_pairwise', subset=subset, k=int(g.k.iloc[0]),
                         months=len(g), active_months=len(on), baseline_ic=g.baseline_ic.mean(),
                         combined_ic=g.combined_ic.mean(), delta_ic=x.mean(),
                         active_baseline_ic=on.baseline_ic.mean(),
                         active_combined_ic=on.combined_ic.mean(), active_delta_ic=on.delta_ic.mean(),
                         active_win_months=int(on.delta_ic.gt(0).sum()), hac6_p=p))
    s = pd.DataFrame(rows)
    ref = t['subset_summary']
    fields = ['k', 'months', 'active_months', 'baseline_ic', 'combined_ic', 'delta_ic',
              'active_baseline_ic', 'active_combined_ic', 'active_delta_ic', 'active_win_months']
    q = align(s[['model', 'subset'] + fields], ref[['model', 'subset'] + fields],
              ['model', 'subset'], 'subset summary')
    for col in fields:
        close(q[col + '_x'], q[col + '_y'], 'Subset summary ' + col)
    s['holm_p'] = multipletests(s.hac6_p, method='holm')[1]
    s['bh_p'] = multipletests(s.hac6_p, method='fdr_bh')[1]
    s['includes_debt_change'] = s.subset.str.split('|', regex=False).map(lambda v: 'debt_change' in v)
    s['verification'] = 'stored_monthly_ic_only'
    agg = s.groupby(['model', 'k']).agg(subsets=('subset', 'size'),
          mean_delta=('delta_ic', 'mean'), median_delta=('delta_ic', 'median'),
          min_delta=('delta_ic', 'min'), max_delta=('delta_ic', 'max'),
          positive_subsets=('delta_ic', lambda x: int(x.gt(0).sum()))).reset_index()
    q = align(agg, t['feature_count_summary'], ['model', 'k'], 'feature count summary')
    for col in ['subsets', 'mean_delta', 'median_delta', 'min_delta', 'max_delta', 'positive_subsets']:
        close(q[col + '_x'], q[col + '_y'], 'Feature count ' + col)
    # Match archived descriptive winners including ties; do not claim independent selection.
    best = t['descriptive_best_by_k'][['model', 'k', 'subset', 'delta_ic']]
    require(len(best) == 8 and set(best.k) == set(range(1, 9)), 'Best-by-k coverage')
    check_keys(best, ['model', 'k'], 'best-by-k')
    q = best.merge(s[['model', 'k', 'subset', 'delta_ic']], on=['model', 'k', 'subset'],
                   how='left', suffixes=('_saved', '_replay'), validate='one_to_one')
    close(q.delta_ic_saved, q.delta_ic_replay, 'Archived winner')
    close(q.delta_ic_replay, q.k.map(agg.set_index('k').max_delta), 'Winner maximum')
    agg = agg.merge(best[['model', 'k', 'subset']].rename(columns={'subset': 'best_subset'}),
                    on=['model', 'k'], validate='one_to_one')
    return s, agg


def load_common(root):
    from src.evaluation import final_validation as fv, model_test as mt
    cfg = fv.load_config(root)
    for name in ('panel', 'eligibility'):
        d = pd.read_parquet(root / cfg['PATHS'][name], columns=['month'])
        require(d.month.astype(str).between('2000-01', '2021-12').all(), f'{name}: non-development data')
    prep = fv.prepare(root, cfg, log=lambda m: None)
    common = mt.validation_rows(prep, cfg)[KEY + ['y']].copy()
    require(not common[KEY].isna().any().any(), 'Null common keys')
    common[KEY] = common[KEY].astype(str)
    check_keys(common, KEY, 'common evaluation')
    require(np.isfinite(common.y).all() and sorted(common.target_month.unique()) == MONTHS,
            'Invalid common labels or coverage')
    counts = common.groupby('target_month').size()
    require(len(common) == 133876, 'Expected approved evaluation snapshot: 133876 rows')
    e = pd.read_parquet(root / cfg['PATHS']['eligibility'], columns=['stock_id', 'month', 'eligible'])
    e = e.loc[e.eligible.eq(True), ['stock_id', 'month']].rename(columns={'month': 'base_month'}).copy()
    require(not e.isna().any().any(), 'Null eligibility keys')
    e = e.astype(str)
    e['target_month'] = (pd.PeriodIndex(e.base_month, freq='M') + 1).astype(str)
    e = e.loc[e.target_month.isin(ACTIVE), EXKEY]
    check_keys(e, EXKEY, 'current active eligibility')
    require(len(e) == 7113, 'Expected current active eligibility: 7113')
    return common, e, counts, mt.monthly_ic


def build_baselines(root, ref_audit, common):
    result = []
    for model in MODELS:
        p = root / OUT / f'conditional_full_{model}_v1/predictions.csv'
        verify(p, ref_audit['baseline_runs'][model]['sha256']['predictions.csv'])
        d = csv(p)
        d = d.loc[d.model.eq(model), KEY + ['y', 'without_h2']]
        q = align(common.rename(columns={'y': 'current_y'}), d, KEY, model + ' baseline')
        close(q.current_y, q.y, model + ' labels', atol=1e-12, rtol=1e-10)
        require(np.isfinite(q.without_h2).all(), model + ': baseline nonfinite')
        result.append(q[KEY].assign(model=model, input_set=BASE, score=q.without_h2))
    return pd.concat(result, ignore_index=True)


def replay(baselines, active, ref, common, eligibility, counts, scorer):
    from src.h2.experiments.evaluate_h2_exante_universe import blend_scores
    require(set(baselines.model) == set(MODELS) and set(active.model) == set(MODELS), 'Model scope mismatch')
    result, monthly = [], []
    for model in MODELS:
        b = baselines.loc[baselines.model.eq(model), KEY + ['score']]
        q = align(common, b, KEY, model + ' saved baseline')
        require(np.isfinite(q.score).all(), 'Nonfinite baseline score')
        a = active.loc[active.model.eq(model), EXKEY + ['without_h2', 'h2_score', 'final_score']].copy()
        check_keys(a, EXKEY, model + ' historical active scores')
        require(len(a) == 7121 and sorted(a.target_month.unique()) == ACTIVE, 'Historical active coverage')
        old = blend_scores(a[EXKEY + ['without_h2', 'h2_score']])
        # Historical formula must match the actual frozen scores before re-ranking.
        close(old.final_score, a.final_score, model + ' frozen blend', atol=1e-12)
        m = a.merge(eligibility, on=EXKEY, how='outer', indicator=True, validate='one_to_one')
        require(not m._merge.eq('right_only').any() and m._merge.eq('left_only').sum() == 8,
                model + ' eligibility change differs from approved repair')
        extra = m.loc[m._merge.eq('left_only'), KEY]
        require(extra.merge(common[KEY], on=KEY).empty, 'Removed forecast has realized evaluation row')
        current = m.loc[m._merge.eq('both'), EXKEY + ['without_h2', 'h2_score']]
        new = blend_scores(current)
        on = q.target_month.isin(ACTIVE)
        require(int(on.sum()) == 7066, 'Active evaluated count differs')
        for name, scores in [(OLD, old), (NEW, new)]:
            v = q.loc[on, KEY + ['score']].merge(scores[KEY + ['without_h2', 'final_score']],
                    on=KEY, how='left', validate='one_to_one')
            require(v.final_score.notna().all(), model + ' missing active evaluation score')
            check_active_baseline(v.score, v.without_h2, model)
            pred = q[KEY + ['score']].merge(v[KEY + ['final_score']], on=KEY, how='left', validate='one_to_one')
            pred['score'] = pred.final_score.where(pred.target_month.isin(ACTIVE), pred.score)
            result.append(pred[KEY + ['score']].assign(model=model, input_set=name)[PRED])
        result.append(q[KEY + ['score']].assign(model=model, input_set=BASE)[PRED])
    pred = pd.concat(result, ignore_index=True)[PRED].sort_values(['model', 'input_set', 'target_month', 'stock_id']).reset_index(drop=True)
    check_keys(pred, ['model', 'input_set'] + KEY, 'team predictions')
    for (model, name), g in pred.groupby(['model', 'input_set']):
        q = align(common, g[KEY + ['score']], KEY, model + ' ' + name)
        require(np.isfinite(q.score).all(), 'Nonfinite team score')
        t = scorer(q.target_month.to_numpy(), q.score.to_numpy(float), q.y.to_numpy(float)).reset_index()
        require(sorted(t.target_month.tolist()) == MONTHS and t.n.eq(t.target_month.map(counts)).all(), 'Team IC coverage')
        require(np.isfinite(t.ic).all() and t.ic.abs().le(1).all(), 'Invalid team IC')
        if name != NEW:
            col = 'baseline_ic' if name == BASE else 'new_combined_ic'
            r = ref.loc[ref.model.eq(model) & ref.scope.eq('all_stocks'), ['target_month', 'n', col]]
            c = align(t[['target_month', 'n', 'ic']], r, ['target_month'], 'Historical IC')
            close(c.n_x, c.n_y, 'Historical counts', atol=0)
            close(c.ic, c[col], model + ' ' + name + ' historical IC')
        monthly.append(t.assign(model=model, input_set=name)[MONTH])
    monthly = pd.concat(monthly, ignore_index=True)[MONTH].sort_values(['model', 'input_set', 'target_month']).reset_index(drop=True)
    require(len(pred) == 9*len(common) and len(monthly) == 9*192, 'Team export count mismatch')
    summary = monthly.groupby(['model', 'input_set']).ic.agg(months='size', mean_ic='mean', std='std').reset_index()
    summary['icir'] = summary.mean_ic / summary['std']
    return pred, monthly, summary.drop(columns='std')


def compare_saved(actual, saved, key, numeric, label):
    require(set(actual.columns) == set(saved.columns), label + ' columns differ')
    q = align(actual, saved, key, label)
    for c in actual.columns:
        if c in key:
            continue
        if c in numeric:
            close(q[c + '_x'], q[c + '_y'], label + ' ' + c)
        else:
            require(q[c + '_x'].eq(q[c + '_y']).all(), label + ' ' + c + ' differs')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=ROOT)
    ap.add_argument('--build', action='store_true', help='Bootstrap only from verified historical local scores')
    ap.add_argument('--execute', action='store_true')
    a = ap.parse_args(argv)
    root = a.root.resolve(); out = root / OUT; archive = root / ARCHIVE
    audit, tables = read_archive(archive)
    if a.build:
        require(not any((out / f).exists() for f in FILES + [MANIFEST]), 'Existing replay files: preserve them; use --execute without --build')
        source = out / 'exante_universe_v2'
        for f, digest in audit['reference_sha256'].items():
            verify(source / f, digest)
        ref_audit = json.loads((source / 'run_audit.json').read_text(encoding='utf-8-sig'))
        require(ref_audit['test_used'] is False and ref_audit['active_target_months'] == ACTIVE
                and ref_audit['alpha'] == .05, 'Historical ex-ante reference scope')
        paths = [source / REF_ACTIVE, source / REF_MONTH]
        active, ref = map(csv, paths)
    else:
        manifest = pd.read_csv(out / MANIFEST, dtype=str)
        check_keys(manifest, ['file'], 'replay manifest')
        require(set(manifest.file) == set(FILES + [ARCHIVE.relative_to(OUT).as_posix()]), 'Manifest coverage')
        for row in manifest.itertuples(index=False):
            require(portable_sha(out / row.file) == row.sha256, f'Shared artifact hash mismatch: {row.file}')
        with ZipFile(out / REF_ZIP) as z:
            require(z.testzip() is None and set(z.namelist()) == set(audit['reference_sha256']),
                    'Replay reference ZIP members differ')
            for f, digest in audit['reference_sha256'].items():
                require(hashlib.sha256(z.read(f)).hexdigest() == digest, 'Frozen reference differs: ' + f)
            active, ref = [csv(io.BytesIO(z.read(f))) for f in [REF_ACTIVE, REF_MONTH]]
    print('Loading current development evaluation sample...', flush=True)
    common, eligibility, counts, scorer = load_common(root)
    if a.build:
        base = build_baselines(root, ref_audit, common)
    else:
        saved = pd.read_parquet(out / 'predictions.parquet')
        require(list(saved.columns) == PRED, 'Saved predictions schema differs')
        base = saved.loc[saved.input_set.eq(BASE)].copy()
    print('Replaying three historical CPU baselines and both eight-feature blends...', flush=True)
    pred, monthly, summary = replay(base, active, ref, common, eligibility, counts, scorer)
    pair = monthly.loc[monthly.model.eq('xgb_pairwise')]
    b = pair.loc[pair.input_set.eq(BASE)].set_index('target_month').ic
    h = pair.loc[pair.input_set.eq(OLD)].set_index('target_month').ic
    print('Checking all 255 stored monthly IC series and HAC/Holm/BH statistics...', flush=True)
    subsets, feature_count = validate_archive(tables, counts, b, h)
    if a.build and a.execute:
        # Stage all outputs first, then publish. Never replace historical inputs or existing exports.
        with TemporaryDirectory(dir=out) as temp:
            tmp = Path(temp)
            (tmp / REF_ZIP).parent.mkdir(parents=True, exist_ok=True)
            from zipfile import ZIP_DEFLATED
            with ZipFile(tmp / REF_ZIP, 'w', compression=ZIP_DEFLATED) as z:
                for f in audit['reference_sha256']:
                    z.write(source / f, arcname=f)
            pred.to_parquet(tmp / 'predictions.parquet', index=False)
            monthly.to_csv(tmp / 'monthly_ic.csv', index=False)
            summary.to_csv(tmp / 'summary.csv', index=False)
            subsets.to_csv(tmp / 'appendix_f_subsets.csv', index=False)
            feature_count.to_csv(tmp / 'appendix_f_feature_count.csv', index=False)
            hashes = [{'file': f, 'sha256': portable_sha(tmp / f)} for f in FILES]
            hashes.append({'file': ARCHIVE.relative_to(OUT).as_posix(), 'sha256': sha(archive)})
            pd.DataFrame(hashes).to_csv(tmp / MANIFEST, index=False)
            for f in FILES + [MANIFEST]:
                require(not (out / f).exists(), 'Output appeared during bootstrap: ' + f)
            for f in FILES + [MANIFEST]:
                (out / f).parent.mkdir(parents=True, exist_ok=True)
                (tmp / f).rename(out / f)
    elif not a.build:
        compare_saved(pred, saved, ['model', 'input_set'] + KEY, ['score'], 'saved predictions')
        compare_saved(monthly, csv(out / 'monthly_ic.csv'), ['target_month', 'model', 'input_set'], ['n', 'ic'], 'saved monthly IC')
        compare_saved(summary, csv(out / 'summary.csv'), ['model', 'input_set'], ['months', 'mean_ic', 'icir'], 'saved summary')
        compare_saved(subsets, csv(out / 'appendix_f_subsets.csv'), ['model', 'subset'],
                      [c for c in subsets if c not in ('model', 'subset', 'includes_debt_change', 'verification')], 'saved subset statistics')
        compare_saved(feature_count, csv(out / 'appendix_f_feature_count.csv'), ['model', 'k'],
                      [c for c in feature_count if c not in ('model', 'k', 'best_subset')], 'saved feature counts')
    result = dict(status='PASS', test_used=False, model_fitting=False,
                  historical_input_retraining_verified=False, full_historical_pit_verified=False,
                  score_replay_series=9, score_rows=len(pred), monthly_rows=len(monthly),
                  historical_subsets=255, historical_monthly_rows=255*192,
                  historical_subset_prediction_replay=False, historical_fit_records=1530,
                  nominal_significant=int(subsets.hac6_p.lt(.05).sum()),
                  holm_significant=int(subsets.holm_p.lt(.05).sum()),
                  bh_significant=int(subsets.bh_p.lt(.05).sum()),
                  omitted_from_replay=['standalone training', 'weight sensitivity', 'PIT masking fits', 'full subset retraining'],
                  current_evaluation_rows=len(common), current_active_forecasts=len(eligibility),
                  archive_sha256=sha(archive), report_scope='development-only saved score and stored IC verification')
    if a.execute:
        (out / 'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(summary.to_string(index=False)); print(json.dumps(result, indent=2))
    print('No training; no final-test data; no final model/prediction writes.')
    if not a.execute:
        print('READ-ONLY: use --execute to publish/record results.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
