from pathlib import Path
import pandas as pd
base=Path(__file__).resolve().parent
df=pd.read_csv(base/'results/fits.csv',float_precision='round_trip')
ss=pd.read_csv(base/'results/summary.csv',float_precision='round_trip')
assert len(df)==128 and len(ss)==6
total=int(df.paired.sum())
s=['# Amazon Ergo-1.0 BF16 attention weights in WeightWatcher',
   '',
   f'The [CPU run](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50672068404) analyzed all 128 key and query projections in Amazon Ergo. Both estimators passed the paired comparison screen for {total} matrices.',
   '',
   '[Power-law exponents by block](results/Amazon_Ergo.pdf) · [Query 9 cutoff example](results/Query_9.pdf) · [All 128 records](results/fits.csv) · [Group statistics](results/summary.csv)',
   '',
   'The square queries and rectangular keys give different answers. The mean Slope MP query exponent rounds to 2.045 in both local and global attention. Slope MP comes closer to 2 on 63 of 64 queries. The mean key exponent remains much higher at 3.942.',
   '',
   'The query result is consistent with the HTSR target for well-trained layers. It offers no direct evidence of overlap recovery in these queries. Slope MP places the onset at or above its fitted bulk edge on all 64 queries, and inside the bulk on 32 of the 61 paired keys.',
   '',
   'The estimators select very different spectral ranges. Across queries the median count above the Slope MP threshold is 2,448.5 of 8,192 eigenvalues, compared with 88 for WWFit. WWFit sets the common cutoff on all 64 queries and has lower log–log RMSE, KS and Anderson–Darling discrepancy on those upper observations in every case. The cutoff comes from the same data, so this comparison favors the range WWFit chose. Query 9 illustrates the difference between the two ranges.',
   '',
   '## Power-law exponents',
   '',
   'The columns show the arithmetic mean and sample standard deviation across matched matrices. The last two columns count estimates in the inclusive interval [1.8, 2.2].',
   '',
   '| Projection | Attention | Paired | WWFit (MLE) | Slope MP | WWFit near 2 | Slope MP near 2 |',
   '|---|---|---:|---:|---:|---:|---:|']
for r in ss.itertuples():
    s.append(f'| {r.role} | {r.attention.title()} | {r.paired}/{r.total} | {r.ww_mean:.3f} ± {r.ww_sd:.3f} | {r.slope_mean:.3f} ± {r.slope_sd:.3f} | {r.ww_within_0p2} | {r.slope_within_0p2} |')
s.extend(['','## How much of the spectrum enters each estimate?', '',
          'WWFit k counts eigenvalues at or above its cutoff. Slope MP h counts eigenvalues above or at its estimated bulk-free threshold. Both columns give the median across paired blocks. The overlap column counts fits where the Pareto onset fell inside the fitted MP bulk.',
          '',
          '| Projection | Attention | WWFit k | Slope MP h | Overlap | Slope MP closer to 2 |',
          '|---|---|---:|---:|---:|---:|'])
for r in ss.itertuples():
    s.append(f'| {r.role} | {r.attention.title()} | {r.ww_median_k:g} | {r.slope_median_h:g} | {r.slope_overlap}/{r.paired} | {r.slope_closer_to_2}/{r.paired} |')
s.extend(['','## Common upper tail','',
          'The last three columns count how often Slope MP had the lower discrepancy over the same upper eigenvalues. This check evaluates the upper tail only. WWFit chooses a cutoff using a KS criterion, and Slope MP fits a mixture over the spectrum, so the comparison cannot identify the true exponent.',
          '',
          '| Projection | Attention | Scored | Slope MP lower log–log RMSE | Lower KS | Lower AD |',
          '|---|---|---:|---:|---:|---:|'])
for r in ss.itertuples():
    s.append(f'| {r.role} | {r.attention.title()} | {r.common_scored} | {r.slope_lower_log_rmse} | {r.slope_lower_ks} | {r.slope_lower_ad} |')
s.extend(['','## Coverage',''])
for role in ('K','Q'):
    d=df[df.role==role]
    omitted=d[~d.paired]
    excl=', '.join(f'{r.block} ({r.selection})' for r in omitted.itertuples())
    if excl:
        s.append(f'* {role} exclusions by block — {excl}.')
    else:
        s.append(f'* All 64 {role} matrices qualify.')
    b=d[d.slope_at_bound.eq(True) & d.paired]
    if len(b):
        s.append('* Slope MP reached an exponent bound for '+role+' in blocks '+', '.join(map(str,b.block.tolist()))+'.')
s.extend(['', (base/'method.md').read_text().rstrip(),''])
(base/'README.md').write_text('\n'.join(s))
