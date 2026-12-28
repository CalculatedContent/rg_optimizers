"""Whole-model alpha averages, using measured per-estimator tail counts.
All arithmetic and generalized means use positive weights normalized per checkpoint.
The protocol defines N as the larger matrix dimension. The old ladder confidence
weight is k/N. An MLE standard error is not available for Slope-MP.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

data=Path('data');out=Path('tables');out.mkdir(exist_ok=True)
A='Slope-MP';B='MLE';release=72661
methods=[
    ('arithmetic','Arithmetic','A','one'),
    ('geometric','Geometric','G','one'),
    ('harmonic','Harmonic','H','one'),
    ('shifted','Shifted harmonic','S','one'),
    ('median','Median','M','one'),
    ('gram','Gram effective rank','A','er'),
    ('stable','Stable rank','A','stable'),
    ('sqrt_k','Root tail count','A','sqrt_k'),
    ('tail','Tail count','A','k'),
    ('pooled','Tail count × shifted harmonic','S','k'),
    ('sqrt_ratio','Root tail fraction','A','sqrt_ratio'),
    ('confidence','Tail confidence','A','ratio'),
    ('conf_geo','Tail confidence × geometric','G','ratio'),
    ('conf_harm','Tail confidence × harmonic','H','ratio'),
    ('conf_shift','Tail confidence × shifted','S','ratio'),
    ('conf_D','Tail confidence × fit quality','A','adjusted'),
    ('spectral','Spectral norm squared','A','spectral'),
    ('inv_se','Inverse standard error','A','inv_se'),
    ('inv_var','Inverse variance','A','inv_var')]
labels={u:l for u,l,f,w in methods}
windows={'post_first':(4000,72000),'shared':(28000,72000),'stable':(28000,58000),'cooldown':(60000,72000)}
def read():
    x=pd.read_parquet(data/'matrices.parquet')
    assert len(x)==88040 and x.groupby(['dataset','estimator','t']).size().eq(155).all()
    x['matrix']=x.role+'_'+x.block.astype(str)
    assert not x.duplicated(['dataset','t','estimator','matrix']).any()
    x['common']=x.t.between(28000,72000)
    assert (x.common==((x.t>=28000)&x.shown)).all()
    x['at_bound']=x.estimator.eq(A)&x.alpha.ge(6.49999)
    return x
def weights(g):
    k=g.k.to_numpy(float);r=k/g.N.to_numpy(float)
    v=dict(one=np.ones(len(g)),er=g.er.values,stable=g.stable_rank.values,
       k=k,sqrt_k=np.sqrt(k),ratio=r,sqrt_ratio=np.sqrt(r),adjusted=r*(1-g.D.values),
       spectral=g.lambda_max.values)
    if g.estimator.iloc[0]==B:v.update(inv_se=1/g.sigma.values,inv_var=1/g.sigma.values**2)
    for n,w in v.items():
        assert np.isfinite(w).all() and np.all(w>0),n
    return v
def calc(a,f,w):
    if f=='M':return np.median(a)
    u=w/w.sum()
    if f=='A':return u@a
    if f=='G':return np.exp(u@np.log(a))
    offset=1. if f=='S' else 0.
    return offset+1/(u@(1/(a-offset)))
def schemes_est(est):
    return [z for z in methods if z[0] not in ('inv_var','inv_se') or est==B]
def checksets(x):
    """Fixed masks reference Slope-MP completeness. Both estimators then use the same identities."""
    sm=x[x.estimator==A]
    types={}
    for name,s in [('shared_fixed',sm[sm.common]),('post_fixed',sm[sm.shown])]:
        types[name]={d:set(g.index[g]) for d,g in ((d,u.groupby('matrix').valid.all()) for d,u in s.groupby('dataset'))}
    f=sm[sm.t.eq(release)].groupby('matrix').valid.all()
    types['release_fixed']=set(f.index[f])
    return types
def averages(x):
    specs=checksets(x);outcomes=[];sens=[]
    for (d,est,t),b in x.groupby(['dataset','estimator','t'],sort=False):
        g=b[b.valid];names=g.matrix.values;roles=g.role.values
        a=g.alpha.to_numpy();wt=weights(g);r=b.iloc[0]
        qk=np.isin(roles,['Q','K']);mlp=np.isin(roles,['gate','up','down'])
        masks={'no_KQ':~qk,'no_K':roles!='K','no_Q':roles!='Q','no_vocab':roles!='token_embedding'}
        if r.shown:masks['post_fixed']=np.isin(names,list(specs['post_fixed'][d]))
        if r.common:masks['shared_fixed']=np.isin(names,list(specs['shared_fixed'][d]))
        if t==release:masks['release_fixed']=np.isin(names,list(specs['release_fixed']))
        if est==A:masks['exclude_cap']=~g.at_bound.values
        for key,label,f,w0 in schemes_est(est):
            w=wt[w0];avg=calc(a,f,w);u=w/w.sum()
            assert min(a)-1e-8<=avg<=max(a)+1e-8
            # For reciprocal summaries, also record each term's share in the denominator.
            den=w/(a-(1. if f=='S' else 0.)) if f in ['S','H'] else None
            if den is not None:den=den/den.sum()
            idx=u.argmax()
            outcomes.append(dict(dataset=d,step=t,tag=r.tag,shown=r.shown,estimator=est,ppl=r.ppl,method=key,
                        alpha=avg,valid=len(g),expected=155,largest_weight=u[idx] if f!='M' else np.nan,
                        largest_matrix=names[idx] if f!='M' and w0!='one' else '',
                        weight_ess=1/(u@u) if f!='M' else np.nan,
                        KQ_weight=u[qk].sum() if f!='M' else np.nan,
                        MLP_weight=u[mlp].sum() if f!='M' else np.nan,
                        embedding_weight=u[roles=='token_embedding'].sum() if f!='M' else np.nan,
                        largest_reciprocal_term=den.max() if den is not None else np.nan,
                        KQ_reciprocal_share=den[qk].sum() if den is not None else np.nan))
            for name,mask in masks.items():
                sens.append((d,t,est,key,name,r.ppl,int(mask.sum()),calc(a[mask],f,w[mask])))
    return pd.DataFrame(outcomes),pd.DataFrame(sens,columns=['dataset','step','estimator','method','test','ppl','n','alpha'])
def corrrows(x,y):
    a=rankdata(x,axis=1);b=rankdata(y,axis=1);a-=a.mean(axis=1,keepdims=True);b-=b.mean(axis=1,keepdims=True)
    return (a*b).sum(axis=1)/np.sqrt((a*a).sum(axis=1)*(b*b).sum(axis=1))
def comparisons(a,b):
    z=a[a.shown|a.step.eq(release)].copy();z['test']='available'
    allrows=pd.concat([z.rename(columns={'valid':'n'})[b.columns],b],ignore_index=True)
    within=[];across=[]
    for (d,e,test),g in allrows.groupby(['dataset','estimator','test']):
        h=g.pivot(index='method',columns='step',values='alpha');p=g.pivot(index='method',columns='step',values='ppl')
        for period,(first,last) in windows.items():
            if test=='shared_fixed' and period=='post_first':continue
            v=h.loc[:,first:last];y=p.loc[:,first:last]
            if v.shape[1]<3:continue
            if period=='post_first' and d=='CommonCorpus':
                v=v.loc[:,28000:last];y=y.loc[:,28000:last]
            assert v.shape[1]==({'shared':23,'cooldown':7,'stable':16,'post_first':23 if d=='CommonCorpus' else 35}[period]),(d,e,period,test)
            assert v.notna().all().all()
            rho=corrrows(v.values,y.values);rd=corrrows(np.diff(v.values),np.diff(np.log(y.values)))
            for i,key in enumerate(v.index):
                within.append((d,e,key,test,period,v.shape[1],rho[i],rd[i],v.iloc[i,0],v.iloc[i,-1]))
    for (e,test),g in allrows.groupby(['estimator','test']):
        h=g.pivot(index=['method','step'],columns='dataset',values='alpha');p=g.pivot(index=['method','step'],columns='dataset',values='ppl')
        h=h.dropna();p=p.loc[h.index];rho=corrrows(h.values,p.values)
        for (key,t),r in zip(h.index,rho):across.append((e,key,test,t,r))
    U=pd.DataFrame(within,columns=['dataset','estimator','method','test','window','n','rho','rho_changes','first_alpha','last_alpha'])
    V=pd.DataFrame(across,columns=['estimator','method','test','step','rho'])
    return U,V
def combined(t,u,v):
    res=[]
    for est in [A,B]:
        for key,lab,f,w in schemes_est(est):
            y=t[(t.estimator==est)&(t.method==key)&(t.step==release)].sort_values('ppl')
            assert len(y)==8
            a=u[(u.estimator==est)&(u.method==key)]
            b=v[(v.estimator==est)&(v.method==key)]
            z=dict(estimator=est,method=key,label=lab,form=f,weights=w,
               release_avg=y.alpha.mean(),release_min=y.alpha.min(),release_max=y.alpha.max(),
               release_KQ_weight=y.KQ_weight.mean(),release_MLP_weight=y.MLP_weight.mean(),
               release_KQ_reciprocal=y.KQ_reciprocal_share.mean(),release_avg_weight_ess=y.weight_ess.mean(),release_max_share=y.largest_weight.max())
            for period in windows:
                c=a[(a.window==period)&(a.test=='available')];assert len(c)==8
                z[period+'_median']=c.rho.median();z[period+'_positive']=(c.rho>0).sum()
                z[period+'_diff_median']=c.rho_changes.median()
            for test,period in [('post_fixed','post_first'),('shared_fixed','shared'),('no_KQ','shared'),('no_vocab','shared'),('exclude_cap','shared')]:
                c=a[(a.test==test)&(a.window==period)];z[test+'_median']=c.rho.median();z[test+'_positive']=(c.rho>0).sum() if len(c)>0 else np.nan
            for test in ['available','release_fixed','no_vocab','no_KQ']:
                z[test+'_release']=b[(b.test==test)&(b.step==release)].rho.item()
            z['same_step_median']=b[(b.test=='available')&b.step.between(28000,72000)].rho.median()
            del_idx=np.array([[j for j in range(8) if j!=i] for i in range(8)])
            yrs=corrrows(y.alpha.values[del_idx],y.ppl.values[del_idx])
            z['leave_one_release_min']=yrs.min();z['leave_one_release_max']=yrs.max()
            res.append(z)
    return pd.DataFrame(res)
if __name__=='__main__':
    x=read()
    t,b=averages(x)
    u,v=comparisons(t,b)
    s=combined(t,u,v)
    for name,g in [('model_alpha',t),('within',u),('across',v),('methods_summary',s),('sensitivity',b),('final_releases',t[t.step==release])]:
        g.to_csv(out/(name+'.csv'),index=False)
    print(s[['estimator','method','release_avg','post_first_median','post_first_positive','shared_median','shared_positive','stable_median','cooldown_median','available_release','same_step_median','shared_fixed_median','no_KQ_median']].round(3).to_string(index=False))
