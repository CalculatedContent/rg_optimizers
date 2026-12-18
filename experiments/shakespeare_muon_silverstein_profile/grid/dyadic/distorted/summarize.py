"""Summarize paired distortion results. Dependence is clustered at the seed level."""
from pathlib import Path
import numpy as np
import pandas as pd
from itertools import combinations
HERE=Path(__file__).resolve().parent
def save(records,name):
    pd.DataFrame(records).to_csv(HERE/(name+'.csv'),index=False,float_format='%.9g')

def load():
    g=pd.concat([pd.read_csv(p) for p in sorted(HERE.glob('grid_*.csv.gz'))],ignore_index=True)
    r=pd.read_csv(HERE/'refined.csv.gz')
    for data in (g,r):
        assert not data.duplicated(['label','method']).any()
        assert data.groupby('label').method.size().eq(data.method.nunique()).all()
    assert set(g.label)==set(r.label)
    assert g.label.nunique()==g.width.nunique()*5*g.seed.nunique()
    g['stage']='grid';r['stage']='refine'
    d=pd.concat([g,r],ignore_index=True)
    d['resolved']=d.status=='ok'
    d['positive']=d.scenario!='MP'
    d['APE']=100*abs(d.onset/1.2-1)
    d['AE_alpha']=abs(d.alpha-2)
    d['AE_rank']=abs(d['rank']-6)
    d['hit']=d.resolved & (d.APE<=25)
    d['joint']=d.hit & (d.AE_alpha<=.25) & (d.AE_rank<=4)
    d['severe']=d.resolved & ((d.onset>=2.4)|(d.onset<=.6))
    return d

def recovery(d):
    out=[];null=[]
    for (stage,method),g in d.groupby(['stage','method']):
        for width,w in [('all',g),*g.groupby('width')]:
            neg=w[~w.positive]
            null.append(dict(stage=stage,method=method,width=width,attempts=len(neg),resolved=neg.resolved.sum(),
               comparisons=neg.win.count(),pareto_wins=neg.win.sum(min_count=1),boundary=neg.edge.sum(min_count=1),
               test_KS=neg.test_KS.mean(),test_AD=neg.test_AD.mean()))
            pos=w[w.positive]
            for sc,a in [('all',pos),*pos.groupby('scenario')]:
                out.append(dict(stage=stage,method=method,width=width,scenario=sc,attempts=len(a),
                    resolved=a.resolved.sum(),bound=(a.status=='alpha_bound').sum(),cutoff_hits=a.hit.sum(),
                    hit_pct=100*a.hit.mean(),joint_hits=a.joint.sum(),factor_two=a.severe.sum(),
                    mean_APE=a.APE.mean(),median_APE=a.APE.median(),AE_alpha=a.AE_alpha.mean(),AE_rank=a.AE_rank.mean(),
                    test_KS=a.test_KS.mean(),test_AD=a.test_AD.mean(),comparisons=a.win.count(),
                    pareto_wins=a.win.sum(min_count=1),boundary=a.edge.sum(min_count=1)))
    save(out,'recovery');save(null,'nulls')
    print(pd.DataFrame(out).query("width=='all' and scenario=='all'").round(4).to_string(index=False))
    print(pd.DataFrame(null).query("width=='all'").round(4).to_string(index=False))

def stability(d):
    rows=[]
    def pair(a,b,variable,origin,target,context,idx):
        a=a.set_index(idx).sort_index()
        b=b.set_index(idx).sort_index()
        assert a.index.equals(b.index)
        both=a.resolved & b.resolved
        ratio=abs(np.log2(b.onset/a.onset))
        al=abs(b.alpha-a.alpha)
        rk=abs(b['rank']-a['rank'])
        rows.append(dict(stage=stage,method=method,variable=variable,origin=origin,target=target,context=context,pairs=len(a),
            both=both.sum(),resolution_flip=(a.resolved!=b.resolved).sum(),hit_flip=(a.hit!=b.hit).sum(),
            onset_x2=(ratio>=1).sum(),alpha_shift_ge1=(al>=1).sum(),rank_shift_gt4=(rk>4).sum(),
            median_abs_log2=ratio.median(),mean_abs_alpha=al.mean(),mean_abs_rank=rk.mean(),delta_APE=(b.APE-a.APE).mean()))
    for (stage,method),g in d[d.positive].groupby(['stage','method']):
        for width,h in [('all',g),*g.groupby('width')]:
            for condition in ['jitter','curve','both']:
                pair(h[h.scenario=='exact'],h[h.scenario==condition],'distortion','exact',condition,width,['seed','width'])
        for a,b in combinations(sorted(g.width.unique()),2):
            for scenario,h in [('all',g),*g.groupby('scenario')]:
                pair(h[h.width==a],h[h.width==b],'width',a,b,scenario,['seed','scenario'])
    save(rows,'stability')

def contrasts(d):
    rng=np.random.default_rng(91723624)
    out=[]
    p=d[d.positive]
    seeds=sorted(p.seed.unique())
    idx=rng.integers(0,len(seeds),size=(10000,len(seeds)))
    for (stage,method),a in p.groupby(['stage','method']):
        reference=[('grid','AD')] if stage=='grid' else [('refine','slope'),('refine','drop2')]
        if stage=='refine' and method!='slope':reference+=[('grid',method)]
        for st,ref in reference:
            if (st,ref)==(stage,method):continue
            b=p[(p.stage==st)&(p.method==ref)]
            if not len(b):continue
            for width,w in [('all',a),*a.groupby('width')]:
                t=w.set_index('label')
                v=b.set_index('label').loc[t.index]
                for metric in ('hit','joint','APE','AE_rank','AE_alpha','test_KS'):
                    z=(t[metric].astype(float)-v[metric].astype(float))*(100 if metric in ('hit','joint') else 1)
                    y=z.groupby(t.seed).agg(['sum','count']).reindex(seeds)
                    denom=y['count'].values[idx].sum(axis=1)
                    ok=denom>0
                    if not ok.any():continue
                    val=y['sum'].values[idx].sum(axis=1)[ok]/denom[ok]
                    lo,hi=np.percentile(val,[2.5,97.5])
                    out.append(dict(stage=stage,method=method,ref_stage=st,reference=ref,width=width,
                        metric=metric,pairs=z.count(),seeds=(y['count']>0).sum(),delta=z.mean(),low=lo,high=hi))
    save(out,'paired')

if __name__=='__main__':
    d=load()
    recovery(d)
    stability(d)
    contrasts(d)
