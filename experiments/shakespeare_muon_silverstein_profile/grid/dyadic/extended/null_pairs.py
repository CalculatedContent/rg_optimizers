"""Compare matched Gaussian and bottom-quarter-suppressed nulls at fixed top singular values."""
import argparse
import numpy as np,pandas as pd
from source import sources,save,HERE
from summary import raw,normalize,load_starts

def compare(tail_only):
    x,meta=sources()
    controls=[]
    for name,info in meta.items():
        if info['group']!='Gaussian-null':continue
        other=name.replace('Gaussian-null','Rank-suppressed-null')
        rank=meta[other]['resolved']
        assert rank==3*info['m']//4 and info['resolved']==info['m']
        top,copy=x[name][-rank:],x[other][-rank:]
        relative=np.linalg.norm(top-copy)/np.linalg.norm(top)
        assert relative<1e-10
        controls.append(dict(original=name,suppressed=other,m=info['m'],n=info['n'],seed=info['seed'],k=rank,
                   rel_L2_top=relative,removed_energy=x[name][:-rank].sum()/x[name].sum()))
    meta=pd.DataFrame(controls)
    assert len(meta)==80
    meta.to_csv(HERE/'paired_null_inputs.csv',index=False,float_format='%.10g')
    parts=list(raw(tail_only))
    if tail_only:parts.extend(load_starts())
    allrows=pd.concat(normalize(parts),ignore_index=True)
    out=[];rows=[]
    for method,d in allrows.groupby('method'):
        left=d.set_index('label').loc[meta.original].reset_index(drop=True)
        right=d.set_index('label').loc[meta.suppressed].reset_index(drop=True)
        both=(left.status=='ok') & (right.status=='ok')
        r=meta.copy()
        r['method']=method
        r['status']=left.status
        r['status_suppressed']=right.status
        r['both']=both
        r['abs_delta_alpha']=abs(left.alpha-right.alpha)
        r['abs_delta_rank']=abs(left['rank']-right['rank'])
        r['abs_delta_log2_cutoff']=abs(np.log2(left.onset.fillna(left.xmin)/right.onset.fillna(right.xmin)))
        rows.append(r)
        for group,part in [('at_least_20',r[r.m>=20]),('square',r[r.m==r.n]),('rectangular',r[(r.m!=r.n)&(r.m>=20)]),('tiny',r[r.m<20])]:
            g=part[part.both]
            out.append(dict(method=method,group=group,pairs=len(part),left_ok=(part.status=='ok').sum(),
                right_ok=(part.status_suppressed=='ok').sum(),both=len(g),same_alpha=(g.abs_delta_alpha<1.e-8).sum(),
                same_rank=(g.abs_delta_rank==0).sum(),shift_alpha_ge1=(g.abs_delta_alpha>=1).sum(),
                shift_onset_ge2=(g.abs_delta_log2_cutoff>=1).sum(),median_abs_alpha=g.abs_delta_alpha.dropna().median(),
                median_abs_rank=g.abs_delta_rank.dropna().median(),median_abs_log2=g.abs_delta_log2_cutoff.dropna().median()))
    save(pd.concat(rows,ignore_index=True),'paired_null_detail')
    s=pd.DataFrame(out)
    s.to_csv(HERE/'paired_nulls.csv',index=False,float_format='%.10g')
    print(s[s.group=='at_least_20'].round(4).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tail-only',action='store_true')
    compare(p.parse_args().tail_only)
