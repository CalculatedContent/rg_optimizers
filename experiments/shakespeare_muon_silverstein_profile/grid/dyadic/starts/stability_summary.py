"""Summarize changes across five single-start fits. Always show coverage before spreads."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from compare import load, pools, centers, pooled, OUT

def main():
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    args=p.parse_args()
    folder=args.folder
    source=load(folder.glob('starts_*.csv.gz'))
    d=pools(source)
    info=pd.read_csv(OUT/'matrices_AD.csv')[['label','family','role','n']]
    d=d.merge(info,on='label',validate='many_to_one')
    d=d[d.n>=20].copy()
    base=d[d.method=='default'].set_index('label')
    rows=[];variants=[]
    for group,k in [('all',base),('KQ',base[base.role.isin(['K','Q'])]),*base.groupby('family')]:
        y=d[d.label.isin(k.index)]
        singles=y[y.method.isin(centers)]
        alpha=singles.pivot(index='label',columns='method',values='alpha')
        rank=singles.pivot(index='label',columns='method',values='rank')
        N=singles.groupby('label').n.first().reindex(alpha.index)
        assert (alpha.count(axis=1)==rank.count(axis=1)).all()
        width=alpha.max(axis=1)-alpha.min(axis=1)
        breadth=(rank.max(axis=1)-rank.min(axis=1))/N
        pair=alpha.count(axis=1)>=2
        complete=alpha.count(axis=1)==len(centers)
        crossing=alpha.min(axis=1).lt(2.)&alpha.max(axis=1).ge(2.)
        for label,eligible in [('at_least_two',pair),('all_five',complete)]:
            rows.append(dict(group=group,comparison=label,total=len(k),eligible=eligible.sum(),
                             alpha_spread_1=(eligible & width.ge(1.)).sum(),
                             alpha_crosses_2=(eligible & crossing).sum(),
                             rank_spread_10pct=(eligible & breadth.ge(.1)).sum(),
                             near_alpha=(eligible & width.le(.1)).sum(),
                             near_alpha_rank_spread_10pct=(eligible & width.le(.1) & breadth.ge(.1)).sum(),
                             median_alpha_spread=width[eligible].median(),
                             median_rank_fraction_spread=breadth[eligible].median()))
        for method in list(pooled)+centers:
            q=y[y.method==method].set_index('label').loc[k.index]
            paired=k.alpha.notna()&q.alpha.notna()
            dx=(q.alpha-k.alpha).abs()
            dk=(q['rank']-k['rank']).abs()/q.n
            variants.append(dict(group=group,method=method,total=len(k),default=k.alpha.count(),other=q.alpha.count(),
                           paired=paired.sum(),lost=(k.alpha.notna()&q.alpha.isna()).sum(),
                           gained=(k.alpha.isna()&q.alpha.notna()).sum(),alpha_shift_1=dx.ge(1.).sum(),
                           rank_shift_10pct=dk.ge(.1).sum(),near_alpha=dx.le(.1).sum(),
                           near_alpha_rank_shift_10pct=(dx.le(.1)&dk.ge(.1)).sum(),
                           median_abs_alpha_shift=dx.median(),median_rank_fraction_shift=dk.median()))
    pd.DataFrame(rows).to_csv(folder/'variation.csv',index=False,float_format='%.9g')
    pd.DataFrame(variants).to_csv(folder/'versus_default.csv',index=False,float_format='%.9g')
    print(pd.DataFrame(rows).head(4).to_string(index=False))
if __name__=='__main__':
    main()
