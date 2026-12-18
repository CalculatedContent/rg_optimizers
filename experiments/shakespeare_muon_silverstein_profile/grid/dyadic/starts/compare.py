"""Pair resolved fits and preserve failures in denominator. Run from grid/."""
from pathlib import Path
import pandas as pd
import numpy as np
import argparse
HERE=Path('dyadic/starts')
OUT=Path('dyadic/out')
centers=['mle','slope','AD','dyadic','drop2']
names=centers+['default']
pooled={'poolAD':'AD','pool6':'joint6','pool4':'joint4','poolKS':'tail_KS'}
fields='label method status alpha xmin rank onset KS AD joint6 joint4 tail_KS test_KS test_AD test_joint6 test_joint4 true_alpha true_rank true_onset'.split()

def load(files):
    d=pd.concat([pd.read_csv(f,float_precision='round_trip') for f in sorted(files)],ignore_index=True)
    assert not d.duplicated(['label','method']).any() and set(d.method)<=set(names)
    assert d[d.status=='ok'][['alpha','xmin','rank','onset']].notna().all().all()
    return d[d.groupby('label').method.transform('count')==len(names)].copy()

def pools(data):
    allrows=[data[fields].copy()]
    valid=data[(data.method!='default') & (data.status=='ok')].copy()
    for method,metric in pooled.items():
        # Break ties by the WW optimization objective, then start name.
        best=valid[np.isfinite(valid[metric])].sort_values([metric,'cost','method']).drop_duplicates('label').copy()
        best['source']=best['method']
        missed=data[(data.method=='default')&(~data.label.isin(best.label))][fields].copy()
        missed['status']=np.where(missed.status=='small','small','unsupported')
        missed.loc[:,fields[3:-3]]=np.nan
        b=pd.concat([best[fields+['source']],missed],ignore_index=True)
        b['method']=method
        allrows.append(b)
    d=pd.concat(allrows,ignore_index=True)
    assert len(d)==10*data.label.nunique()
    return d

def control_metrics(d,folder):
    d=d.copy()
    d[['suite','kind','rep']]=d.label.str.split(':',expand=True)
    d['alpha_error']=(d.alpha-d.true_alpha).abs()
    d['onset_error']=100*(d.onset/d.true_onset-1).abs()
    d['rank_error']=(d['rank']-d.true_rank).abs()
    d['hit']=d.onset_error<=25
    d['joint_hit']=d.hit & (d.alpha_error<=.25) & (d.rank_error<=4)
    d['both']=np.where(d.true_alpha.isna(),'null',d.suite)
    d.to_csv(folder/'control_fits.csv.gz',index=False,float_format='%.12g',compression={'method':'gzip','mtime':0})
    rows=[]
    for (suite,method),z in d.groupby(['both','method']):
        real=suite!='null'
        r=dict(suite=suite,method=method,N=len(z),resolved=int((z.status=='ok').sum()),
               bound=int((z.status=='alpha_bound').sum()),no_valid=int((z.status=='no_valid').sum()),
               test_KS=z.test_KS.mean(),test_AD=z.test_AD.mean())
        if real:
            r.update(onset_mean=z.onset_error.mean(),onset_median=z.onset_error.median(),
                     alpha_MAE=z.alpha_error.mean(),rank_MAE=z.rank_error.mean(),
                     hits=int(z.hit.sum()),joint_hits=int(z.joint_hit.sum()))
        rows.append(r)
    summary=pd.DataFrame(rows)
    summary.to_csv(folder/'recovery.csv',index=False)
    print(summary.round(4).to_string(index=False))
    # Compare each continuous solve with the exact reduced-grid seed on the same matrix.
    base=pd.read_csv(OUT/'screen_controls.csv',float_precision='round_trip')
    rows=[]
    for (suite,method),q in d[(d.true_alpha.notna())&d.method.isin(['AD','drop2','dyadic'])].groupby(['suite','method']):
        z=q.merge(base[base.rule==method],on='label',suffixes=('','_0'),validate='one_to_one')
        h=z[z.status=='ok']
        err0=100*(h.onset_0/h.true_onset-1).abs()
        err_all=100*(z.onset_0/z.true_onset-1).abs()
        rows.append(dict(suite=suite,method=method,N=len(z),resolved=len(h),
            cutoff_hit_raw=(err_all<=25).sum(),cutoff_hit_final=z.hit.sum(),
            cutoff_before=err0.mean(),cutoff_after=h.onset_error.mean(),
            alpha_before=(h.alpha_0-h.true_alpha).abs().mean(),alpha_after=h.alpha_error.mean(),
            test_KS_before=h.test_KS_0.mean(),test_KS_after=h.test_KS.mean(),
            test_AD_before=h.test_AD_0.mean(),test_AD_after=h.test_AD.mean()))
    pd.DataFrame(rows).to_csv(folder/'refinement.csv',index=False)
    # Within-design paired resampling. Metrics are available-case except the two hits.
    rng=np.random.default_rng(934226)
    rows=[]
    for suite,df in d[d.true_alpha.notna()].groupby('suite'):
        for base in ['default','slope','AD','poolAD']:
            b=df[df.method==base].set_index('label')
            for method,q in df.groupby('method'):
                if method==base:continue
                q=q.set_index('label').loc[b.index]
                for key in ['onset_error','alpha_error','rank_error','hit','joint_hit','test_KS','test_AD']:
                    differences=q[key].astype(float)-b[key].astype(float)
                    diff=differences.dropna()
                    if not len(diff):continue
                    sums=np.zeros(5000)
                    for _,sample in diff.groupby(q.kind):
                        d0=sample.to_numpy()
                        sums+=d0[rng.integers(len(d0),size=(len(d0),len(sums)))].sum(axis=0)
                    lo,hi=np.percentile(sums/len(diff),[2.5,97.5])
                    rows.append(dict(suite=suite,method=method,base=base,metric=key,N=len(diff),
                                     delta=diff.mean(),low=lo,high=hi))
    pd.DataFrame(rows).to_csv(folder/'contrasts.csv',index=False)

def real_metrics(d,raw,folder):
    info=pd.read_csv(OUT/'matrices_AD.csv')[['label','cohort','family','role','stage','n','near_zero']]
    d=d.merge(info,on='label',validate='many_to_one')
    d[d.method.isin(pooled)][['label','method','source','status']].to_csv(
        folder/'pooled_choices.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    s=d[d.method.isin(centers)]
    a=s.pivot(index='label',columns='method',values='alpha')
    k=s.pivot(index='label',columns='method',values='rank')
    t=s.pivot(index='label',columns='method',values='onset')
    u=s.pivot(index='label',columns='method',values='xmin')
    m=pd.DataFrame(dict(resolved=a.count(axis=1),alpha_span=a.max(axis=1)-a.min(axis=1),
                        rank_span=k.max(axis=1)-k.min(axis=1),
                        onset_ratio=t.max(axis=1)/t.min(axis=1),xmin_ratio=u.max(axis=1)/u.min(axis=1)))
    m=m.reset_index().merge(info,on='label',validate='one_to_one')
    m.loc[m.resolved<2,['alpha_span','rank_span','onset_ratio','xmin_ratio']]=np.nan
    m.to_csv(folder/'stability.csv',index=False,float_format='%.10g')
    rows=[]
    e=d[d.n>=20]
    for key,g in [('all',e),('atlas',e[e.cohort=='atlas']),('KQ',e[e.role.isin(['K','Q'])]),('near_zero',e[e.near_zero>0]),*e.groupby('family')]:
        for method,v in g.groupby('method'):
            rows.append(dict(group=key,method=method,attempts=len(v),resolved=v.alpha.count(),
                       bound=(v.status=='alpha_bound').sum(),no_valid=(v.status=='no_valid').sum(),
                       within_001_bound=((v.alpha<=1.09)|(v.alpha>=6.49)).sum(),
                       extreme_mass=((v['rank']/v.n>=.95)|(v['rank']/v.n<=.05)).sum(),
                       close_to_2=((v.alpha-2).abs()<=.20).sum(),
                       median_alpha=v.alpha.median(),median_KS=v.KS.median(),median_AD=v.AD.median(),
                       median_fraction=(v['rank']/v.n).median()))
    pd.DataFrame(rows).to_csv(folder/'results.csv',index=False)
    raw=raw.sort_values(['method','label'])
    for method,q in raw.groupby('method'):
        q.to_csv(folder/f'starts_{method}.csv.gz',index=False,float_format='%.12g',compression={'method':'gzip','mtime':0})
    print('Real matrix IDs',len(m),'with >=2 slopes',int((m.resolved>=2).sum()),'span >=1',int((m.alpha_span>=1).sum()))
    print('K1\n',raw[raw.label=='K1'][['method','status','alpha','rank','onset','tail_KS']].to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('paths',nargs='+',type=Path)
    p.add_argument('--folder',type=Path,default=HERE/'out')
    p.add_argument('--keep',choices=['complete','atlas','pilot','all'],default='complete')
    args=p.parse_args()
    f=args.folder;f.mkdir(exist_ok=True,parents=True)
    data=load(args.paths)
    ctrl=data.label.str.startswith(('mid:','rnd:'))
    if args.keep=='all':assert data.label.nunique()==1896
    if args.keep=='atlas':
        labels=pd.read_csv('dyadic/atlas.csv').label
        assert set(labels)<=set(data.label)
        data=data[ctrl|data.label.isin(labels)]
    if args.keep=='pilot':data=data[ctrl|data.label.isin(['K0','K1','K2','K3','Q0','Q1','Q2','Q3'])]
    d=pools(data)
    train=d.label.str.startswith(('mid:','rnd:'))
    if train.any():control_metrics(d[train],f)
    if not train.all():real_metrics(d[~train],data,f)
