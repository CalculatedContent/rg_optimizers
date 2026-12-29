"""Analyze the archived experiment and paired same-host local Joint AD extension."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import artifact
HERE=artifact.HERE
BASE=HERE.parent

def read(prefix,widths):
    return pd.concat([pd.read_csv(HERE/f'{prefix}_{w}.csv.gz',float_precision='round_trip') for w in widths],ignore_index=True)

def stats(d):
    q=d.copy()
    q['resolved']=q.status.eq('ok')
    q['APE']=100*(q.onset/1.2-1).abs()
    q['alpha_error']=(q.alpha-2).abs()
    q['rank_error']=(q['rank']-6).abs()
    q['hit']=q.resolved & q.APE.le(25)
    q['triple']=q.hit & q.alpha_error.le(.25) & q.rank_error.le(4)
    assert q.resolved.eq(q.onset.notna()).all()
    return q

def tables(widths,local):
    artifact.verify()
    raw=read('grid',widths)
    actions=read('actions',widths)
    studies={'grid':raw,'actions':actions}
    if local:studies['local']=read('local',widths)
    for name,x in studies.items():
        assert x.label.nunique()==len(widths)*320
        assert not x.duplicated(['label','method']).any()
        assert x.groupby('label').method.nunique().eq(x.method.nunique()).all()
        assert set(x.label)==set(raw.label)
        assert x.groupby(['width','seed','method']).size().eq(5).all()
    return {name:stats(t) for name,t in studies.items()}

def comparison(x,y,criterion,weights):
    rate=criterion in ('hit','triple','resolved')
    delta=x[criterion].astype(float)-y[criterion].astype(float)
    if rate:delta*=100
    m=delta.groupby(x.seed).agg(['sum','count']).sort_index()
    assert len(m)==weights.shape[1]
    counts=weights@m['count'].to_numpy()
    total=weights@m['sum'].to_numpy()
    sample=total[counts>0]/counts[counts>0]
    lo,hi=np.percentile(sample,[2.5,97.5]) if len(sample) else (np.nan,np.nan)
    return dict(metric=criterion,pairs=delta.count(),delta=delta.mean(),low=lo,high=hi,
        larger=(delta>0).sum(),smaller=(delta<0).sum(),tied=(delta==0).sum(),
        both_hits=(x.hit&y.hit).sum() if criterion=='hit' else None,
        both_misses=(~x.hit&~y.hit).sum() if criterion=='hit' else None,
        seed_larger=(m['sum']>0).sum(),seed_smaller=(m['sum']<0).sum(),seed_tied=(m['sum']==0).sum())

def summarize(studies):
    rows=[]; contrasts=[];scenarios=[]
    for cohort,a,b in [('first16',0,16),('next48',16,64),('all64',0,64)]:
        rng=np.random.default_rng(91723624)
        n=b-a
        indices=rng.integers(0,n,size=(10000,n))
        weights=np.array([np.bincount(row,minlength=n) for row in indices],dtype=float)
        for stage,source in studies.items():
            z=source[source.seed.between(a,b-1)]
            for width,v in [('all',z),*z.groupby('width')]:
                tag=dict(cohort=cohort,stage=stage,width=width)
                data={}
                for key,h in v.groupby('method'):
                    null=h[h.scenario=='MP']
                    p=h[h.scenario!='MP'].set_index('label').sort_index()
                    data[key]=p
                    rows.append(dict(**tag,method=key,N=len(p),resolved=p.resolved.sum(),hits=p.hit.sum(),
                        hit_rate=100*p.hit.mean(),triple=p.triple.sum(),mean_APE=p.APE.mean(),median_APE=p.APE.median(),
                        mean_alpha_error=p.alpha_error.mean(),mean_rank_error=p.rank_error.mean(),
                        held_KS=p.test_KS.mean(),held_AD=p.test_AD.mean(),mp_N=len(null),
                        mp_valid=null.resolved.sum(),mp_wins=null.win.sum() if stage=='grid' else None))
                    if cohort=='all64':
                        for sc,m in p.groupby('scenario'):
                            scenarios.append(dict(**tag,method=key,scenario=sc,N=len(m),hits=m.hit.sum(),triple=m.triple.sum(),
                                mean_APE=m.APE.mean(),mean_alpha_error=m.alpha_error.mean(),mean_rank_error=m.rank_error.mean()))
                options={'grid':['joint','drop2','dyadic','KS','log_2'],'actions':['drop2','dyadic','slope','log_2'],
                         'local':['joint','drop2']}
                keys=[(key,'AD') for key in options[stage]]
                if stage in ('grid','local'):keys.append(('joint','drop2'))
                for key,ref in keys:
                    x,y=data[key],data[ref]
                    assert x.index.equals(y.index) and x.seed.equals(y.seed)
                    for metric in ['hit','triple','APE','rank_error','alpha_error','test_KS','test_AD']:
                        contrasts.append(dict(**tag,method=key,reference=ref,**comparison(x,y,metric,weights)))
    return pd.DataFrame(rows),pd.DataFrame(contrasts),pd.DataFrame(scenarios)

def reproducibility(studies):
    first=pd.read_csv(BASE/'refined.csv.gz',float_precision='round_trip')
    old_grid=pd.concat([pd.read_csv(BASE/f'grid_{int(w)}.csv.gz',float_precision='round_trip') for w in studies['grid'].width.unique()])
    records=[]
    for tag,one,two in [('grid_first16',studies['grid'].query('seed<16'),stats(old_grid)),
                        ('actions_first16',studies['actions'].query('seed<16'),stats(first)),
                        ('actions_all64',studies['actions'],studies.get('local'))]:
        if two is None:continue
        lhs=one.set_index(['label','method']).sort_index()
        rhs=two.set_index(['label','method']).sort_index()
        shared=lhs.index.intersection(rhs.index)
        if tag=='actions_all64':assert len(shared)==len(one)*2//5
        else:assert len(shared)==len(one)
        lhs=lhs.loc[shared];rhs=rhs.loc[shared]
        for cat,mask in [('positive',lhs.scenario!='MP'),('MP',lhs.scenario=='MP')]:
            a=lhs[mask].reset_index();b=rhs[mask].reset_index()
            assert a[['label','method']].equals(b[['label','method']])
            for key,v in [('all',a),*a.groupby('method')]:
                w=b.loc[v.index]
                both=v.resolved&w.resolved
                records.append(dict(comparison=tag,case=cat,method=key,N=len(v),both=both.sum(),status_change=v.status.ne(w.status).sum(),
                    acceptance_change=v.resolved.ne(w.resolved).sum(),onset_flip=v.hit.ne(w.hit).sum() if cat=='positive' else None,
                    alpha_ge_01=(abs(v.alpha-w.alpha)>=.1).sum(),alpha_ge_1=(abs(v.alpha-w.alpha)>=1).sum(),
                    rank_gt4=(abs(v['rank']-w['rank'])>4).sum(),rank_change=v['rank'].ne(w['rank'])[both].sum()))
    return pd.DataFrame(records)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--widths',nargs='+',type=int,default=[128,160,384])
    p.add_argument('--actions-only',action='store_true')
    args=p.parse_args()
    tables0=tables(args.widths,not args.actions_only)
    rates,pairs,dist=summarize(tables0)
    consistency=reproducibility(tables0)
    print(rates.query("cohort=='all64' and method in ('joint','AD','drop2','slope')").round(3).to_string(index=False))
    print(pairs.query("cohort=='all64' and metric=='hit' and reference=='AD' and method in ('joint','drop2','slope')").round(3).to_string(index=False))
    print(consistency[consistency.method=='all'].to_string(index=False))
    if set(args.widths)=={128,160,384}:
        for name,x in [('scores',rates),('contrasts',pairs),('scenarios',dist),('environment',consistency)]:
            x.to_csv(HERE/(name+'.csv'),index=False,float_format='%.10g')
