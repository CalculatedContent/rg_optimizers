"""Match entropy cutoffs against each method's own rank distribution within stratum."""
from study import *
def main():
    # A direct np.roll enumerator checks the vectorized scan and fixed-cut null.
    rng=np.random.default_rng(53714)
    for n in (23,64,128,257):
        z=scale(rng.normal(size=n))
        k=np.arange(MIN,n-MIN+1)
        scores=np.stack([np.cumsum(np.roll(z,-i))[k-1]/np.sqrt(k*(n-k)/(n-1)) for i in range(n)])
        r=curve(z)
        assert r['k']==k[scores[0].argmax()]
        assert np.isclose(r['p'],(scores.max(1)>=scores[0].max()-1e-9).mean())
        for j,kk in enumerate(k):
            assert np.allclose(rank_check(r,kk,n),(scores[0,j],(scores[:,j]>=scores[0,j]-1.e-9).mean()))
    print('All explicit rotation checks passed')
    # Compare with all non-self entropy boundaries from the same strata.
    summaries=[]
    for method in METHODS:
        x=pd.read_csv(OUT/(method+'.csv.gz'))
        p=x.query("experiment=='real' and category=='change' and eligible==1").copy()
        groups=[]
        for _,g in p.groupby(['n','group','kq']):
            n=len(g)
            if n<4:continue
            d=np.abs(np.log2(g['rank'].values[:,None]/g.cp.values[None,:]))
            hits=(d<=.5+1.e-9)
            same=np.diag(hits)
            matched=(hits.sum(1)-same)/(n-1)
            groups.append(pd.DataFrame(dict(label=g.label,kq=g.kq,group=g.group,own=same,matched=matched)))
        if not groups:continue
        q=pd.concat(groups)
        for name,y in [('all',q),('KQ',q[q.kq==1]),('other',q[q.kq==0]),*q.groupby('group')]:
            summaries.append(dict(method=method,cohort=name,n=len(y),own=y.own.mean(),matched=y.matched.mean(),
                                  excess_pp=100*(y.own.mean()-y.matched.mean())))
    save('rank_null.csv',summaries)
    print(pd.DataFrame(summaries).query('cohort=="all"').to_string(index=False))
    # Verify synthetic inputs against stored native WWFit exponents.
    native=pd.read_csv(ROOT/'tail'/'out'/'MLE_native.csv.gz').set_index('label')
    q=pd.read_csv(OUT/'changes.csv.gz')
    assert set(q[q.experiment=='covariance'].label)==set(native[native.suite.isin(['mid','rnd'])].index)
    for label,g in q[q.experiment!='real'].groupby('label'):
        assert g.u_k.nunique()<=2
        a=g[g.experiment!='planted']
        assert len(a)==2 and a.u_k.nunique()==a.u_p.nunique()==1
    print('Covariance control labels and identical left sides verified')
    # Whole simulations resampled independently within each of six designs.
    comp=pd.read_csv(OUT/'controls.csv.gz')
    comp=comp[(comp.experiment=='covariance')&comp.alpha_ae.notna()].copy()
    comp['suite']=comp.label.str.split(':').str[0]
    rng=np.random.default_rng(93171)
    paired=[]
    for name,sub in [('all',comp),*comp.groupby('group')]:
        for metric in ['rank_ae','alpha_ae','onset_pct','test_KS']:
            a=sub.pivot(index=['suite','group','label'],columns='method',values=metric)
            diff=a.guided-a.AD
            null=sum(rng.choice(q.values,(10000,len(q))).sum(1) for _,q in diff.groupby(level=[0,1]))/len(diff)
            lo,hi=np.quantile(null,[.025,.975])
            paired.append(dict(design=name,metric=metric,n=len(a),ad=a.AD.mean(),guided=a.guided.mean(),
                     changed=(diff!=0).sum(),delta=diff.mean(),low=lo,high=hi))
    save('paired.csv',paired)
if __name__=='__main__':main()
