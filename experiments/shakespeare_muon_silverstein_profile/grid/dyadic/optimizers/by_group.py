"""Summarize matched, identical-start results by family and initialization."""
import gzip,sys,csv,statistics
from pathlib import Path
folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('dyadic/optimizers/pilot')
with gzip.open(folder/'spreads.csv.gz','rt') as f:
    rows=list(csv.DictReader(f))
summary=[]
for cohort in sorted({r['cohort'] for r in rows}):
    s=[r for r in rows if r['cohort']==cohort]
    for group in ['family','method']:
        for level in sorted({r[group] for r in s}):
            g=[r for r in s if r[group]==level]
            eligible=[r for r in g if r['initialized']=='True']
            m=[r for r in eligible if r['resolved']=='3']
            summary.append(dict(cohort=cohort,group=group,level=level,N=len(g),initialized=len(eligible),
                mixed_status=sum(0<int(r['resolved'])<3 for r in eligible),all_three=len(m),
                alpha_ge1=sum(float(r['alpha_span'])>=1 for r in m),
                rank_change=sum(float(r['rank_span'])>0 for r in m),
                xmin_factor_ge2=sum(float(r['xmin_factor'])>=2 for r in m),
                onset_factor_ge2=sum(float(r['onset_factor'])>=2 for r in m),
                median_alpha_span=statistics.median(float(r['alpha_span']) for r in m) if m else None))
with (folder/'by_group.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(summary)
