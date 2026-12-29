"""Sensitivity of WW refinement to 14-significant-digit storage of the ten/twenty/thirty center."""
from compare_joint import read,HERE
import numpy as np
import pandas as pd

def comparison(widths):
    def load(full):
        v=read(widths,full)
        return v[(v.method=='joint') & (v.stage=='refined')].set_index('label').sort_index()
    f=load(True)
    r=load(False)
    assert f.index.equals(r.index)
    assert (f.alpha0==r.alpha0).all() and (f.ratio0==r.ratio0).all() and (f.fraction0==r.fraction0).all()
    shifts=[]
    seeds=[]
    for width in widths:
        x=pd.read_csv(HERE/f'full_{width}'/'seeds.csv',float_precision='round_trip')
        g=pd.read_csv(HERE.parent/f'grid_{width}.csv.gz')
        y=g[g.method=='joint'].set_index('label').loc[x.label]
        x=x.set_index('label')
        seeds.append((x.scale/y.scale-1).abs())
    change=pd.concat(seeds).loc[f.index]
    assert change.max()<1.e-12
    detail=pd.DataFrame(dict(width=f.width,scenario=f.scenario,seed=f.seed,scale_rel_change=change,
        exact=f.status,rounded=r.status,status_flip=f.status.ne(r.status),both=f.resolved&r.resolved,
        alpha_abs=(f.alpha-r.alpha).abs(),rank_abs=(f['rank']-r['rank']).abs(),
        onset_ratio=np.maximum(f.onset/r.onset,r.onset/f.onset),exact_hit=f.hit,rounded_hit=r.hit))
    detail=detail.astype({'exact_hit':'boolean','rounded_hit':'boolean'})
    detail.loc[detail.scenario=='MP',['exact_hit','rounded_hit']]=None
    for width,block in [('all',detail),*detail.groupby('width')]:
        for population,d in [('positive',block[block.scenario!='MP']),('null',block[block.scenario=='MP'])]:
            valid=d[d.both]
            row=dict(width=width,population=population,N=len(d),scale_max=d.scale_rel_change.max(),
                exact_ok=d.exact.eq('ok').sum(),rounded_ok=d.rounded.eq('ok').sum(),status_flip=d.status_flip.sum(),
                both=len(valid),alpha_shift_01=(valid.alpha_abs>=.1).sum(),alpha_shift_1=(valid.alpha_abs>=1).sum(),
                rank_gt4=(valid.rank_abs>4).sum(),onset_factor_2=(valid.onset_ratio>=2).sum())
            if population=='positive':
                a=d.exact_hit.astype(bool);b=d.rounded_hit.astype(bool)
                row.update(exact_hits=a.sum(),rounded_hits=b.sum(),exact_only=(a&~b).sum(),rounded_only=(b&~a).sum())
            shifts.append(row)
    return detail.reset_index(),pd.DataFrame(shifts)

if __name__=='__main__':
    x,y=comparison([128,160,384])
    x.to_csv(HERE/'serialization_detail.csv.gz',index=False,float_format='%.12g',compression={'method':'gzip','mtime':0})
    y.to_csv(HERE/'serialization.csv',index=False,float_format='%.10g')
    print(y.to_string(index=False))
