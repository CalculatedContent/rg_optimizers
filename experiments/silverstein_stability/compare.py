"""Turn raw attempts into paired stability, coverage, and recovery tables."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from estimators import VARIANTS, LABELS, EXTRA, SEEDS
from run import DATASETS, stress

COUNTS = dict(ijepa=193, ijepa2=193, mnist=30, mlp=18, wiki103=43,
              shakespeare=288, setol=90, vgg=8, synthetic=159)


def read(folder, full):
    cases, records = [], []
    for path in sorted(folder.glob('*.jsonl')):
        for line in path.open():
            result = json.loads(line)
            meta = result['meta']
            ident = meta['case']
            screen = result['screen']
            if screen not in ('eligible','unresolved_rank','fewer_than_20_modes'):
                raise ValueError(ident)
            cases.append(dict(**meta, screen=screen, extra=result['extra']))
            rows = result['rows']
            if full:
                labels = LABELS + SEEDS + (tuple(EXTRA) if stress(meta) else ())
                expect = {(v,l) for v in VARIANTS for l in labels} if screen=='eligible' else set()
                if (len(rows) != len(expect) or {(r['variant'],r['label']) for r in rows} != expect
                        or result['extra'] != stress(meta)):
                    raise ValueError('Incomplete design for ' + ident)
            records.extend(dict(case=ident, **r) for r in rows)
    frame = pd.DataFrame(cases).sort_values('case')
    if frame.case.duplicated().any():
        raise ValueError("Overlapping input shards")
    if full and frame.dataset.value_counts().to_dict() != COUNTS:
        raise ValueError(frame.dataset.value_counts())
    attempts = pd.DataFrame(records).sort_values(['case','variant','label'])
    if attempts.duplicated(['case','variant','label']).any():
        raise ValueError("Duplicate attempt")
    ok = attempts.query("status == 'ok'")
    if not len(ok) or not np.isfinite(ok[['alpha','cost','ks','rmse','fraction']]).all().all():
        raise ValueError('Invalid successful fits')
    return frame, attempts


def measure(rows, extra):
    good = {r['label']:r for r in rows if r['status']=='ok'}
    allrows = {r['label']:r for r in rows}
    def choose(labels):
        return min((good[s] for s in labels if s in good), key=lambda r:r['cost'], default={})
    def spread(labels, name='alpha'):
        if not all(s in good for s in labels):
            return np.nan
        return np.ptp([good[s][name] for s in labels])
    best = choose(LABELS)
    a, b = choose(LABELS[::2]), choose(LABELS[1::2])
    auto = 'mle' if allrows['sharp_mp']['status']=='no_seed' else 'sharp_mp'
    fixed = [good[s] for s in LABELS if s in good]
    diff = spread(LABELS)
    out = dict(n_fixed=len(fixed), alpha_range=diff, k_range=spread(LABELS,'k'),
               mass_range=spread(LABELS,'fraction'), ks_range=spread(LABELS,'ks'),
               paired_gap=spread(('sharp_mp','mle')), auto_source=auto,
               split_gap=abs(a['alpha']-b['alpha']) if a and b else np.nan,
               adverse=bool(len(fixed)!=8 or diff>.5),
               any_bound=any(r['bound'] for r in fixed),
               one_factor_range=spread(('a2.4',*EXTRA)) if extra else np.nan)
    for label, row in [('best8',best),('auto',good.get(auto,{})),
                       ('best3',choose(('a1.5','a2.4','a4'))),
                       ('best_data',choose(SEEDS))]+[(s,good.get(s,{})) for s in (*SEEDS,'a2.4')]:
        for key in ('label','alpha','cost','ks','rmse','bound','fraction','k'):
            out[label+'_'+key] = row.get(key,np.nan)
        if best and row:
            out[label+'_regret'] = (row['cost']-best['cost']) / max(best['cost'],1e-14)
            out[label+'_delta'] = abs(row['alpha']-best['alpha'])
    return out


def summarize(df):
    complete = df.alpha_range.dropna()
    best = df.best8_alpha
    truth = df.truth if 'truth' in df else pd.Series(np.nan,index=df.index)
    return dict(eligible=len(df), complete=len(complete), incomplete=len(df)-len(complete),
                median_range=complete.median(), p95_range=complete.quantile(.95),
                above_05=int((complete>.5).sum()), adverse=int(df.adverse.sum()),
                adverse_rate=df.adverse.mean(), bound_any=int(df.any_bound.sum()),
                paired_n=df.paired_gap.count(), paired_median=df.paired_gap.median(),
                paired_p95=df.paired_gap.quantile(.95),
                split_n=df.split_gap.count(), split_median=df.split_gap.median(),
                split_p95=df.split_gap.quantile(.95), nuisance_n=df.one_factor_range.count(),
                nuisance_median=df.one_factor_range.median(), nuisance_p95=df.one_factor_range.quantile(.95),
                best8_n=best.count(), best8_bound=int(df.best8_bound.eq(True).sum()),
                ks_median=df.best8_ks.median(), rmse_median=df.best8_rmse.median(),
                mae=(best-truth).abs().mean(), bias=(best-truth).mean(),
                auto_n=df.auto_alpha.count(), auto_ks=df.auto_ks.median(),
                auto_mae=(df.auto_alpha-truth).abs().mean())


def make_tables(folder, full):
    cases, attempts = read(folder, full)
    cases.to_csv(folder/'matrices.csv', index=False)
    attempts.to_csv(folder/'attempts.csv.gz', index=False, compression={'method':'gzip','mtime':0})
    meta = cases.set_index('case').to_dict('index')
    paired = []
    for (key,variant), group in attempts.groupby(['case','variant']):
        desc = meta[key]
        paired.append(dict(case=key, variant=variant, **desc,
                           **measure(group.to_dict('records'),desc['extra'])))
    df = pd.DataFrame(paired)
    df['panel'] = df.dataset.where(df.dataset!='synthetic',df.model)
    df.to_csv(folder/'paired.csv', index=False)
    panels = {'real':df[df.dataset!='synthetic'], **dict(list(df.groupby('panel')))}
    table, policies = [], []
    for panel, group in panels.items():
        for v,x in group.groupby('variant'):
            table.append(dict(panel=panel,variant=v,**summarize(x)))
            for p in ('a2.4',*SEEDS,'auto','best3','best_data','best8'):
                col = x[p+'_alpha']
                err = (col-x.truth).abs() if 'truth' in x else pd.Series(dtype=float)
                policies.append(dict(panel=panel,variant=v,policy=p,n=len(x),success=col.count(),
                    bound=int(x[p+'_bound'].eq(True).sum()),median_ks=x[p+'_ks'].median(),
                    mae=err.mean(),median_delta=x[p+'_delta'].median(),
                    p95_delta=x[p+'_delta'].quantile(.95),median_regret=x[p+'_regret'].median(),
                    p95_regret=x[p+'_regret'].quantile(.95)))
    pd.DataFrame(policies).to_csv(folder/'policies.csv',index=False)
    summary = pd.DataFrame(table)
    summary.to_csv(folder/'stability.csv', index=False)
    attempts.groupby(['variant','label','status']).size().rename('count').to_csv(folder/'status.csv')
    lines = ['# Silverstein stability', '',
             f'{len(cases)} spectra, {len(df.case.unique())} eligible, {len(attempts)} recorded start slots.',
             '', 'Range uses all eight fixed starts. Adverse means an incomplete set or range above 0.5. '
             'KS and MAE use the lowest-cost usable fixed start per objective. '
             'Synthetic nulls have no population alpha target.', '',
             '|Panel|Variant|Eligible|Complete|Median range|P95 range|Adverse|Median KS|Alpha MAE|',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary.itertuples():
        mae = f'{r.mae:.5g}' if pd.notna(r.mae) else '—'
        lines.append(f'|{r.panel}|{r.variant}|{r.eligible}|{r.complete}|{r.median_range:.5g}|'
                     f'{r.p95_range:.5g}|{r.adverse}|{r.ks_median:.5g}|{mae}|')
    (folder/'summary.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[:12]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--full',action='store_true')
    args=p.parse_args()
    make_tables(args.folder,args.full)
