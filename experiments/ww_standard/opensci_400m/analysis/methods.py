"""Whole-model alpha averages, using measured per-estimator tail counts.
Arithmetic and generalized means use nonnegative weights normalized per checkpoint.
The protocol defines N as the larger matrix dimension. The old ladder confidence
weight is k/N. An MLE standard error is not available for Slope-MP.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

A='Slope-MP'
B='MLE'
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


class Inputs:
    '''Read only audited records. Dates, sizes and matrix identities come from the saved runs.'''
    def __init__(self):
        self.out = Path('results/averages')
        self.out.mkdir(parents=True,exist_ok=True)
        scores = pd.read_csv('results/scores.csv')
        ids = ['revision','dataset','tag','publisher_step','test_ppl','plotted']
        scores = scores[ids].rename(columns=dict(revision='run_sha',publisher_step='t',
                                                test_ppl='ppl',plotted='shown'))
        assert scores.run_sha.is_unique and not scores[['dataset','tag','run_sha']].isna().any().any()
        final = scores.tag.eq('main')
        self.release_dates = scores[final].set_index('dataset').t
        # Internal alignment sentinel. Restore each publisher's step on output.
        self.release = -1
        self.end = int(scores.t.max())
        scores.loc[final,'t']=self.release
        scores['t']=scores.t.astype(int)
        assert not scores.duplicated(['dataset','t']).any()
        assert np.isfinite(scores.ppl).all() and (scores.ppl>0).all()
        self.count = len(scores)
        self.runs = scores.dataset.nunique()
        assert 3<=self.runs<=8 and scores[final].dataset.nunique()==self.runs
        assert final.sum()==self.runs and self.release<scores[~final].t.min()
        expected = (~final)&scores.t.gt(scores.t.where(~final).groupby(scores.dataset).transform('min'))
        assert np.array_equal(expected,scores.shown)
        plotted = scores[scores.shown].groupby('dataset').t.agg(set)
        assert len(plotted)==self.runs
        self.shared = sorted(set.intersection(*plotted))
        assert len(self.shared)>=6, 'Insufficient matched checkpoints'
        # Use the final fifth of training if there are at least three saves on each side.
        n = np.searchsorted(self.shared,0.8*self.end)
        n = int(np.clip(n,3,len(self.shared)-3))
        self.windows = dict(post_first=sorted(set.union(*plotted)),
                            shared=self.shared, early=self.shared[:n], late=self.shared[n:])
        self.n_per_run = plotted.map(len)
        files = sorted(Path('release').glob('*/metrics.parquet'))
        cols = 'run_nominal_M run_sha ww_block ww_role ww_estimator ww_scope M N num_pl_spikes alpha status D sigma gram_effective_rank stable_rank lambda_max'.split()
        data = pd.concat([pd.read_parquet(f,columns=cols) for f in files],ignore_index=True)
        assert set(data.run_sha)==set(scores.run_sha) and data.ww_scope.eq('native').all()
        x = data.merge(scores,on='run_sha',validate='many_to_one',sort=False)
        assert x.run_nominal_M.nunique()==1
        self.size = f'{float(x.run_nominal_M.iloc[0]):g}M'
        x.rename(columns=dict(ww_role='role',ww_block='block',ww_estimator='estimator',
                              num_pl_spikes='k',gram_effective_rank='er'), inplace=True)
        x['matrix']=x.role+'_'+x.block.astype(str)
        x['common']=x.t.isin(self.shared)
        x['at_bound']=x.estimator.eq(A)&x.alpha.ge(6.49999)
        x['valid']=x.status.eq('success')&np.isfinite(x.alpha)&x.alpha.gt(1)
        self.expected = x.matrix.nunique()
        assert set(x.estimator)=={A,B}
        assert not x.duplicated(['run_sha','estimator','matrix']).any()
        assert len(x)==2*self.expected*len(scores)
        assert x.groupby(['run_sha','estimator']).valid.sum().gt(1).all()
        assert x.loc[x.valid,'k'].between(1,x.loc[x.valid,'M']).all()
        # Sort for reproducible numeric reductions independently of file ordering.
        steps=[]
        for d,t in plotted.items():
            for step in sorted(t):
                steps.append(dict(dataset=d,step=step,shared=step in self.shared,
                                  late_shared=step in self.windows['late']))
        pd.DataFrame(steps).to_csv(self.out/'included_steps.csv',index=False)
        self.x=x.sort_values(['dataset','t','estimator','block','role'],ignore_index=True)


    def restore(self, frame):
        output=frame.copy()
        final=output.step.eq(self.release)
        if 'dataset' in output:
            output.loc[final,'step']=output.loc[final,'dataset'].map(self.release_dates)
        else:
            unique = self.release_dates.dropna().unique()
            output.loc[final,'step'] = unique[0] if len(unique)==1 else np.nan
        output['step']=output.step.astype('Int64')
        output['release']=final
        keys = [c for c in ['dataset','release','step','estimator','method','test'] if c in output]
        return output.sort_values(keys,ignore_index=True)


def weights(g):
    k=g.k.to_numpy(float);r=k/g.N.to_numpy(float)
    v=dict(one=np.ones(len(g)),er=g.er.values,stable=g.stable_rank.values,
       k=k,sqrt_k=np.sqrt(k),ratio=r,sqrt_ratio=np.sqrt(r),adjusted=r*(1-g.D.values),
       spectral=g.lambda_max.values)
    if g.estimator.iloc[0]==B:v.update(inv_se=1/g.sigma.values,inv_var=1/g.sigma.values**2)
    for n,w in v.items():
        assert np.isfinite(w).all() and np.all(w>=0) and w.sum()>0,n
    return v
def calc(a,f,w):
    if not len(a):return np.nan
    if f=='M':return np.median(a)
    u=w/w.sum()
    if f=='A':return u@a
    if f=='G':return np.exp(u@np.log(a))
    offset=1. if f=='S' else 0.
    return offset+1/(u@(1/(a-offset)))
def schemes_est(est):
    return [z for z in methods if z[0] not in ('inv_var','inv_se') or est==B]
def checksets(x,release):
    """Use the same matrix identities for both estimators at every step of the window."""
    sm=x  # For each run and matrix require successful fits from both estimators.
    types={}
    for name,s in [('shared_fixed',sm[sm.common]),('post_fixed',sm[sm.shown])]:
        types[name]={d:set(g.index[g]) for d,g in ((d,u.groupby('matrix').valid.all()) for d,u in s.groupby('dataset'))}
    f=sm[sm.t.eq(release)].groupby('matrix').valid.all()
    types['release_fixed']=set(f.index[f])
    return types
def averages(ctx):
    x=ctx.x;release=ctx.release
    specs=checksets(x,release);outcomes=[];sens=[]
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
                        alpha=avg,valid=len(g),expected=ctx.expected,largest_weight=u[idx] if f!='M' else np.nan,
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
    num=(a*b).sum(axis=1); den=np.sqrt((a*a).sum(axis=1)*(b*b).sum(axis=1))
    return np.divide(num,den,out=np.full(num.shape,np.nan),where=den>0)
def comparisons(ctx,a,b):
    release=ctx.release;windows=ctx.windows
    z=a[a.shown|a.step.eq(release)].copy();z['test']='available'
    b=b[b.step.isin(ctx.windows['post_first'])|b.step.eq(release)]
    b=b.merge(z[['dataset','step']].drop_duplicates(),on=['dataset','step'],how='inner',validate='many_to_one')
    allrows=pd.concat([z.rename(columns={'valid':'n'})[b.columns],b],ignore_index=True)
    within=[];across=[]
    for (d,e,test),g in allrows.groupby(['dataset','estimator','test']):
        h=g.pivot(index='method',columns='step',values='alpha');p=g.pivot(index='method',columns='step',values='ppl')
        for period,steps in windows.items():
            if test=='shared_fixed' and period=='post_first':continue
            keep=h.columns.intersection(steps)
            if len(keep)<3:continue
            v=h[keep]; y=p[keep]
            assert len(keep)==(ctx.n_per_run[d] if period=='post_first' else len(steps))
            assert v.notna().all().all(), (d,e,test,period)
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
def combined(ctx,t,u,v):
    release=ctx.release;windows=ctx.windows
    res=[]
    for est in [A,B]:
        for key,lab,f,w in schemes_est(est):
            y=t[(t.estimator==est)&(t.method==key)&(t.step==release)].sort_values('ppl')
            assert len(y)==ctx.runs
            a=u[(u.estimator==est)&(u.method==key)]
            b=v[(v.estimator==est)&(v.method==key)]
            z=dict(estimator=est,method=key,label=lab,form=f,weights=w,
               release_avg=y.alpha.mean(),release_min=y.alpha.min(),release_max=y.alpha.max(),
               release_KQ_weight=y.KQ_weight.mean(),release_MLP_weight=y.MLP_weight.mean(),
               release_KQ_reciprocal=y.KQ_reciprocal_share.mean(),release_avg_weight_ess=y.weight_ess.mean(),release_max_share=y.largest_weight.max())
            for period in windows:
                c=a[(a.window==period)&(a.test=='available')];assert len(c)==ctx.runs
                z[period+'_median']=c.rho.median();z[period+'_positive']=(c.rho>0).sum()
                z[period+'_diff_median']=c.rho_changes.median()
            for test,period in [('post_fixed','post_first'),('shared_fixed','shared'),('no_KQ','shared'),('no_K','shared'),('no_Q','shared'),('no_vocab','shared'),('exclude_cap','shared')]:
                c=a[(a.test==test)&(a.window==period)];z[test+'_median']=c.rho.median();z[test+'_positive']=(c.rho>0).sum() if len(c)>0 else np.nan
            for test in ['available','release_fixed','no_vocab','no_KQ']:
                z[test+'_release']=b[(b.test==test)&(b.step==release)].rho.item()
            z['same_step_median']=b[(b.test=='available')&b.step.isin(ctx.shared)].rho.median()
            del_idx=np.array([[j for j in range(ctx.runs) if j!=i] for i in range(ctx.runs)])
            yrs=corrrows(y.alpha.values[del_idx],y.ppl.values[del_idx])
            z['leave_one_release_min']=yrs.min();z['leave_one_release_max']=yrs.max()
            res.append(z)
    return pd.DataFrame(res)


def controls(ctx,z):
    x=ctx.x;out=ctx.out;windows=ctx.windows
    check=['pooled','confidence','conf_geo','conf_shift','conf_harm','arithmetic','gram']
    dels=[];effects=[]
    for (d,e),g in x.groupby(['dataset','estimator']):
        g=g[g.shown]
        a=g.pivot(index='t',columns='matrix',values='alpha')
        P=g.pivot(index='t',columns='matrix',values='ppl')
        assert P.nunique(axis=1).eq(1).all()
        cols=a.columns;ids=a.index
        mask=g.pivot(index='t',columns='matrix',values='valid').values
        assert len(cols)==ctx.expected
        pp=P.iloc[:,0].values
        aa=np.where(mask,a.values,2.0)  # Placeholder has exactly zero weight for every computation.
        v={k:g.pivot(index='t',columns='matrix',values=k).values for k in ['k','N','er']}
        wdict={'one':np.ones_like(aa),'k':v['k'],'ratio':v['k']/v['N'],'er':v['er']}
        for name,label,f,wt in schemes_est(e):
            if name not in check:continue
            w=np.where(mask,wdict[wt],0.)
            inv={'A':lambda z:z,'G':np.exp,'H':lambda z:1/z,'S':lambda z:1+1/z}[f]
            term={'A':aa,'G':np.log(aa),'H':1/aa,'S':1/(aa-1)}[f]
            prod=w*term
            aval=inv(prod.sum(axis=1)/w.sum(axis=1))
            calc_ref=z[(z.dataset==d)&(z.estimator==e)&(z.method==name)&z.shown].sort_values('step').alpha.values
            assert np.allclose(aval,calc_ref,rtol=1e-12)
            deleted=inv((prod.sum(axis=1,keepdims=True)-prod)/(w.sum(axis=1,keepdims=True)-w))
            for period,steps in windows.items():
                keep=ids.isin(steps)
                rows=deleted[keep,:].T
                stats=corrrows(rows,np.broadcast_to(pp[keep],rows.shape))
                delta=np.abs(rows-aval[keep]).max(axis=1)
                for c,rr,da in zip(cols,stats,delta):dels.append([d,e,name,period,c,rr,da])
            edge=windows['early'][-1]
            for first,last in [(windows['early'][max(0,len(windows['early'])-len(windows['late'])-1)],edge),(edge,windows['late'][-1])]:
                i,j=ids.get_loc(first),ids.get_loc(last)
                keep=mask[i]&mask[j]
                def cf(a0,w0):return calc(aa[a0,keep],f,w[w0,keep])
                p0,p1=cf(i,i),cf(j,j)
                fit=.5*((cf(j,i)-p0)+(p1-cf(i,j)))
                reweight=.5*((cf(i,j)-p0)+(p1-cf(j,i)))
                coverage=(aval[j]-aval[i])-(p1-p0)
                assert np.isclose(fit+reweight+coverage,aval[j]-aval[i])
                effects.append([d,e,name,first,last,keep.sum(),aval[i],aval[j],aval[j]-aval[i],fit,reweight,coverage])
        # Check any undefined or failed fit was excluded, irrespective of its sign
        assert np.allclose(z[(z.dataset==d)&(z.estimator==e)&(z.method=='arithmetic')&z.shown].sort_values('step').alpha.values, np.nanmean(np.where(mask,aa,np.nan),axis=1))
    D=pd.DataFrame(dels,columns=['dataset','estimator','method','window','matrix','rho','max_abs_alpha_change'])
    D.to_csv(out/'drop_one.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    E=pd.DataFrame(effects,columns=['dataset','estimator','method','first','last','matched','start_alpha','end_alpha','delta','fits','weights','composition'])
    E.to_csv(out/'decomposition.csv',index=False)
    agg=D.groupby(['estimator','method','window']).agg(smallest_rho=('rho','min'),num_positive=('rho',lambda v:(v>0).sum()),n=('rho','size'),worst_change=('max_abs_alpha_change','max'))
    by_matrix=D.groupby(['estimator','method','window','matrix']).rho.median().groupby(level=[0,1,2]).agg(['min','max'])
    agg=agg.join(by_matrix.rename(columns={'min':'min_median','max':'max_median'}))
    agg.to_csv(out/'deletion_summary.csv')
    return agg,E
