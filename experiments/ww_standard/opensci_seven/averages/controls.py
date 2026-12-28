"""Sensitivity to single layers and a change in the set of fitted matrices or weights."""
from methods import *
import os
x=read()
z=pd.read_csv(out/'model_alpha.csv')
u=pd.read_csv(out/'within.csv')
check=['pooled','confidence','conf_geo','conf_shift','conf_harm','arithmetic','gram']
dels=[];effects=[];audit=[]
for (d,e),g in x.groupby(['dataset','estimator']):
    g=g[g.shown]
    key=['t','matrix']
    a=g.pivot(index='t',columns='matrix',values='alpha')
    P=g.pivot(index='t',columns='matrix',values='ppl')
    assert P.nunique(axis=1).eq(1).all()
    cols=a.columns;ids=a.index
    mask=g.pivot(index='t',columns='matrix',values='valid').values
    assert len(cols)==155
    pp=P.iloc[:,0].values
    aa=np.where(mask,a.values,2.0)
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
        for period,(start,stop) in windows.items():
            keep=(ids>=start)&(ids<=stop)
            rows=deleted[keep,:].T
            stats=corrrows(rows,np.broadcast_to(pp[keep],rows.shape))
            delta=np.abs(rows-aval[keep]).max(axis=1)
            for c,rr,da in zip(cols,stats,delta):dels.append([d,e,name,period,c,rr,da])
        for first,last in [(44000,58000),(58000,72000)]:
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
print(agg.loc[(slice(None),['pooled','confidence','conf_shift'],['post_first','shared']),:].round(4).to_string())
print(E[E['last']==72000].groupby(['estimator','method'])[['start_alpha','end_alpha','delta','fits','weights','composition']].mean().round(4).to_string())
print('individual smaller matrix effects on 58 to 72k')
print(E[(E.method=='pooled')&(E['last']==72000)].round(3).to_string(index=False))
