"""Combine five WW starts on all 2,302 matrices and 160 separate negative controls."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from source import D, HERE, save, sources
from summary import load_starts
import run

CENTERS = ['slope', 'mle', 'AD', 'dyadic', 'drop2']
POOL = {'poolAD': 'AD', 'pool4': 'joint4', 'pool6': 'joint6', 'poolKS': 'tail_KS'}
FIELDS = 'label method status alpha xmin rank onset KS AD joint6 joint4 tail_KS cost'.split()


def gather(folder):
    """Require a complete five-start panel in each input before any writes."""
    labels = pd.read_csv(HERE/'all_labels.csv.gz')
    assert len(labels) == 2302 and labels.label.is_unique
    additional, meta = sources()
    data = {**run.inputs('test'), **run.inputs('extra'), **additional}
    assert len(data) == 2462
    nulls = pd.DataFrame([r for r in meta.values() if r['kind'] == 'null'])
    nulls['family'] = nulls.group
    labels = pd.concat([labels, nulls], ignore_index=True)
    assert labels.label.is_unique and set(labels.label) == set(data)
    primary = pd.concat([pd.read_csv(folder/f'starts_{key}.csv.gz') for key in CENTERS], ignore_index=True)
    primary = primary[~primary.label.str.startswith(('mid:', 'rnd:'))]
    assert len(primary) == 1768 * len(CENTERS), 'Need full original starts'
    extra = pd.concat(list(load_starts()), ignore_index=True)
    extra['method'] = extra.method.str.removeprefix('WW_')
    extra = extra[extra.method.isin(CENTERS)]
    assert len(extra) == 694 * len(CENTERS), 'Need all five extension starts'
    fits = pd.concat([primary[FIELDS], extra[FIELDS]], ignore_index=True)
    assert set(fits.label) == set(data) and set(fits.method) == set(CENTERS)
    assert not fits.duplicated(['label', 'method']).any()
    assert fits.status.notna().all()
    assert fits.loc[fits.status == 'ok', FIELDS[3:]].notna().all().all()
    assert fits.loc[fits.status != 'ok', ['alpha', 'rank', 'onset']].isna().all().all()
    return labels, data, fits


def pool(fits):
    """Select among accepted centers with the same score and tie-breaks as starts/compare.py."""
    accepted = fits[fits.status == 'ok'].copy()
    out = [fits]
    fallback = fits[fits.method == 'slope'][['label', 'status']].copy()
    fallback.loc[fallback.status != 'small', 'status'] = 'unsupported'
    for method, metric in POOL.items():
        best = accepted.sort_values([metric, 'cost', 'method']).drop_duplicates('label').copy()
        best['source'] = best.method
        missed = fallback[~fallback.label.isin(best.label)]
        result = pd.concat([best, missed], ignore_index=True)
        result['method'] = method
        out.append(result)
    return pd.concat(out, ignore_index=True)


def cohorts(panel):
    real = panel[panel.kind != 'null']
    large = real[real.m >= 20]
    yield 'all', real
    yield 'tiny', real[real.m < 20]
    yield 'at_least_20', large
    yield 'KQ', large[large.role.isin(['K', 'Q'])]
    yield 'square', large[large.m == large.n]
    yield 'rectangular', large[large.m != large.n]
    yield from large.groupby('family')
    yield from panel[(panel.kind == 'null') & (panel.m >= 20)].groupby('family')


def sensitivity(fits):
    rows = fits[fits.method.isin(CENTERS)]
    alpha = rows.pivot(index='label', columns='method', values='alpha')
    result = pd.DataFrame({'resolved': alpha.count(axis=1)})
    for key in ['alpha', 'rank', 'onset', 'xmin']:
        values = rows.pivot(index='label', columns='method', values=key)
        low, high = values.min(axis=1), values.max(axis=1)
        if key in ('alpha', 'rank'):
            result[key+'_span'] = high-low
        else:
            result[key+'_ratio'] = high/low
    result['alpha_crosses_2'] = ((alpha.min(axis=1) < 2) & (alpha.max(axis=1) >= 2)).astype(float)
    result['rank_span_fraction'] = result.rank_span / rows.groupby('label').m.first()
    result.loc[result.resolved < 2, list(result.columns)[1:]] = np.nan
    return result.reset_index()


def summarize(fits, labels, data):
    allfits = pool(fits)
    errors = {name: np.sqrt(np.r_[np.cumsum(x)[::-1], 0.]/x.sum()) for name, x in data.items()}
    allfits['residual_F'] = [errors[k][int(r)] if np.isfinite(r) else np.nan
                             for k, r in zip(allfits.label, allfits['rank'])]
    allfits = allfits.merge(labels[['label', 'm', 'resolved']], on='label', validate='many_to_one')
    valid = allfits[allfits.status == 'ok']
    assert valid['rank'].between(2, valid.resolved).all()
    assert (valid.onset > 0).all() and (valid.xmin > 0).all()
    stability = sensitivity(allfits)
    stable = stability.set_index('label')
    groups, shifts = [], []
    for name, members in cohorts(labels):
        selected = allfits[allfits.label.isin(members.label)]
        for method, z in selected.groupby('method'):
            ok = z[z.status == 'ok']
            a = ok.alpha
            groups.append(dict(
                cohort=name, method=method, N=len(z), ok=len(ok), small=(z.status == 'small').sum(),
                alpha_bound=(z.status == 'alpha_bound').sum(), no_valid=(z.status == 'no_valid').sum(),
                below2=(a < 2).sum(), within_01=(abs(a-2) <= .1+1.e-12).sum(),
                within_02=(abs(a-2) <= .2+1.e-12).sum(), within_025=(abs(a-2) <= .25+1.e-12).sum(),
                alpha_median=a.median(), rank_fraction_median=(ok['rank']/ok.m).median(),
                F_error_median=ok.residual_F.median(), KS_median=ok.KS.median(),
                AD_median=ok.AD.median(), tail_KS_median=ok.tail_KS.median()))
        v = stable.loc[members.label]
        s = v[v.resolved >= 2]
        shifts.append(dict(cohort=name, N=len(v), any_valid=(v.resolved > 0).sum(), at_least_two=len(s),
                           all_five=(v.resolved == 5).sum(), alpha_span_ge1=(s.alpha_span >= 1).sum(),
                           alpha_crosses_2=s.alpha_crosses_2.sum(), rank_spread_10pct=(s.rank_span_fraction >= .1).sum(),
                           near_alpha=(s.alpha_span <= .1).sum(),
                           near_alpha_rank_spread_10pct=((s.alpha_span <= .1) & (s.rank_span_fraction >= .1)).sum(),
                           rank_span_ge10=(s.rank_span >= 10).sum(), onset_ratio_ge2=(s.onset_ratio >= 2).sum(),
                           xmin_ratio_ge2=(s.xmin_ratio >= 2).sum(), alpha_span_median=s.alpha_span.median(),
                           onset_ratio_median=s.onset_ratio.median(), xmin_ratio_median=s.xmin_ratio.median()))
    return allfits, stability, pd.DataFrame(groups), pd.DataFrame(shifts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--folder', type=Path, default=D/'starts/full')
    args = p.parse_args()
    labels, data, fits = gather(args.folder)
    allfits, stability, groups, shifts = summarize(fits, labels, data)
    assert len(allfits) == 2462 * 9 and not allfits.duplicated(['label', 'method']).any()
    assert len(stability) == 2462
    for name, keep in [('all', labels.kind != 'null'), ('null', labels.kind == 'null')]:
        part = labels[keep]
        table = allfits[allfits.label.isin(part.label)]
        for key in ['status', 'alpha', 'rank', 'onset', 'xmin', 'residual_F', 'source']:
            v = table[table.method.isin(POOL)] if key == 'source' else table
            wide = v.pivot(index='label', columns='method', values=key).reset_index()
            save(wide, f'{name}_WW_{key}')
        save(stability[stability.label.isin(part.label)], f'{name}_WW_sensitivity')
    groups.to_csv(HERE/'WW_groups.csv', index=False, float_format='%.10g')
    shifts.to_csv(HERE/'WW_sensitivity.csv', index=False, float_format='%.10g')
    print(groups[groups.cohort.isin(['at_least_20', 'KQ'])].round(4).to_string(index=False))
    print(shifts.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
