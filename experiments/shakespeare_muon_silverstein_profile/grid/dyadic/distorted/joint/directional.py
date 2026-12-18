"""Cross-check the sample subspaces chosen after refinement on fresh paired training draws."""
import argparse,sys
from pathlib import Path
import numpy as np
import pandas as pd
from compare_joint import HERE, BASE, read, contrast
sys.path.insert(0,str(BASE))
import vectors

def derive(widths, full=False):
    fits=read(widths, full)
    fits=fits[(fits.stage=='refined')&fits.method.isin(['AD','joint','drop2'])].copy()
    stats=[]
    reference=vectors.profile(fits,stats)
    data=pd.DataFrame(stats)
    # Only positives have a target population subspace. The reference rank is exactly six.
    target=reference[reference.method.eq('known_count')&reference.scenario.ne('MP')].copy()
    assert len(target)==64*len(widths)
    assert len(data)==len(fits[fits.resolved&fits.scenario.ne('MP')])
    data=pd.concat([data,target],ignore_index=True)
    names=['width','scenario','seed']
    assert not data.duplicated(names+['method']).any()
    fields=[k for k in data if k not in names+['method','stage']]
    groups=[];pairs=[]
    for width,g in [('all',data),*data.groupby('width')]:
        for method,v in g.groupby('method'):
            groups.append(dict(width=width,method=method,N=len(v),**v[fields].mean().to_dict()))
        for key,ref in [('joint','AD'),('drop2','AD'),('joint','drop2')]:
            v=g[g.method==key].set_index(names,drop=False)
            b=g[g.method==ref].set_index(names,drop=False)
            common=v.index.intersection(b.index)
            t=v.loc[common].reset_index(drop=True)
            r=b.loc[common].reset_index(drop=True)
            assert t[names].equals(r[names])
            for metric in ['rank','projection_recall','projection_precision','projection_f1','signal_energy','relative_F_error']:
                pairs.append(dict(width=width,method=key,reference=ref,**contrast(t,r,metric)))
    return data,pd.DataFrame(groups),pd.DataFrame(pairs)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--widths',nargs='+',type=int,default=[128,160,384])
    p.add_argument('--full', action='store_true')
    args=p.parse_args()
    rows,summary,pairs=derive(args.widths, args.full)
    print(summary[['width','method','N','rank','projection_f1','projection_recall','relative_F_error','left_entropy','left_PR']].round(4).to_string(index=False))
    print(pairs[pairs.metric=='projection_f1'].round(4).to_string(index=False))
    if args.full and set(args.widths)=={128,160,384}:
        rows.to_csv(HERE/'vectors.csv.gz',index=False,float_format='%.10g',compression={'method':'gzip','mtime':0})
        summary.to_csv(HERE/'projection.csv',index=False,float_format='%.10g')
        pairs.to_csv(HERE/'directional_contrasts.csv',index=False,float_format='%.10g')
