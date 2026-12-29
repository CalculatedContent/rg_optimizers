"""Sensitivity to the hit tolerance and per-cluster counts for each aspect ratio."""
import argparse
import numpy as np
import pandas as pd
from compare_joint import HERE, read, contrast

def calculate(d):
    d=d[d.scenario.ne('MP')].copy()
    rows=[]; clusters=[]; scenarios=[]
    for width, group in [('all',d),*d.groupby('width')]:
        for stage,t in group.groupby('stage'):
            for method,ref in [('joint','AD'),('drop2','AD'),('joint','drop2')]:
                x=t[t.method.eq(method)].set_index('label').copy()
                y=t[t.method.eq(ref)].set_index('label').loc[x.index].copy()
                tag=dict(stage=stage,width=width,method=method,reference=ref)
                for tol in (10,15,20,25,30,40,50):
                    for z in (x,y):
                        z['hit']=z.resolved & (z.APE<=tol)
                    out=contrast(x,y,'hit')
                    rows.append(dict(**tag,tolerance=tol,hits=x.hit.sum(),ref_hits=y.hit.sum(),**out))
                    if tol!=25:continue
                    for sc,q in x.groupby('scenario'):
                        r=y.loc[q.index]
                        scenarios.append(dict(**tag,scenario=sc,**contrast(q,r,'hit')))
                    left=x.groupby('seed').hit.sum()
                    right=y.groupby('seed').hit.sum()
                    delta=left-right
                    assert len(delta)==16 and (delta.sum()==x.hit.sum()-y.hit.sum())
                    for s,dx in delta.items():
                        clusters.append(dict(**tag,seed=s,hits=left.loc[s],ref_hits=right.loc[s],delta=dx))
    return [pd.DataFrame(t) for t in (rows,clusters,scenarios)]


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--widths',nargs='+',type=int,default=[128,160,384])
    p.add_argument('--full', action='store_true')
    args=p.parse_args()
    t,c,s=calculate(read(args.widths, args.full))
    key="width==128 and method=='joint' and reference=='AD' and stage=='refined'"
    print(t.query(key).round(3).to_string(index=False))
    print(s.query(key).round(3).to_string(index=False))
    print(c.query(key).delta.value_counts().to_string())
    if args.full and set(args.widths)=={128,160,384}:
        for path,df in [('tolerance',t),('seed_counts',c),('scenarios',s)]:
            df.to_csv(HERE/(path+'.csv'),index=False,float_format='%.10g')
