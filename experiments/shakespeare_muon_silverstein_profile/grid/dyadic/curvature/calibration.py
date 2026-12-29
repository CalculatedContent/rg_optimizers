"""Separate additive control check and exact Pareto identities on interior supports."""
from study import *
def inputs():
    # Same 96 observed eigenvalue mixtures as tail/cases.py.
    for i,(design,a,k,t) in enumerate([('separated',2.5,32,6.),('overlap',2.,16,1.2),('sparse',2.,6,1.2)]):
        for j in range(32):
            rng=np.random.default_rng(930400+32*i+j)
            m=128-k
            b=rng.normal(size=(m,m))/np.sqrt(m)
            y=np.sort(np.r_[np.linalg.eigvalsh(b@b.T),t*(1+rng.pareto(a-1,k))])
            yield design,j,y,a,k,t
def main():
    rows=[]
    for design,j,y,a,k,t in inputs():
        study=analyze(('control',y))[1]
        for metric in METRICS:
            d=study[1][metric]
            rank=(y>=t).sum()
            span=np.ptp([r[metric]['rank'] for r in study])/len(y)
            rows.append(dict(design=design,rep=j,metric=metric,true_onset=t,component_count=k,
                             target_rank=rank,cutoff=d['cutoff'],rank=d['rank'],span=span,
                             onset_pct=100*abs(d['cutoff']/t-1),relative_rank_error=abs(d['rank']-rank)/len(y)))
    p=pd.DataFrame(rows)
    p['stable']=p.span<=.1
    p['hit']=p.onset_pct<=25
    p['both']=p.stable&p.hit
    q=pd.concat([p,p.assign(design='all')]).groupby(['design','metric'])
    s=q.agg(matrices=('rep','size'),mean_pct=('onset_pct','mean'),median_pct=('onset_pct','median'),
            stable=('stable','sum'),onset_hit=('hit','sum'),both=('both','sum'),median_span=('span','median'),
            median_rank_error=('relative_rank_error','median')).reset_index()
    save('calibration.csv.gz',p);save('recovery.csv',s)
    print(s[s.design=='all'].round(4).to_string(index=False))
    # CDF and CCDF exchange roles under reciprocal eigenvalues.
    for n in (32,64,128,512):
        rng=np.random.default_rng(137+n)
        x=np.sort(np.exp(rng.normal(size=n)))
        for bw in BANDWIDTHS:
            z,l,m=curves(x,bw)
            zr,lr,mr=curves(1/x[::-1],bw)
            assert np.allclose(z,-zr[::-1]) and np.array_equal(m,mr[::-1])
            for left,right in [('ccdf','cdf'),('integrated_ccdf','integrated_cdf')]:
                assert np.allclose(l[left],lr[right][::-1],atol=1e-9)
            scaled=scan(37*x,bw); orig=scan(x,bw)
            for name in orig:
                assert scaled[name]['rank']==orig[name]['rank']
                assert np.isclose(scaled[name]['cutoff'],37*orig[name]['cutoff'])
    print('Reciprocity and rescaling verified')
def mask_sweep():
    values,meta=data()
    rows=[]
    for label,x in values.items():
        bw=.24
        c=curves(x,bw)
        if c is None:continue
        g,v,mask=c
        z=np.log(x[x>0]);dx=g[1]-g[0]
        dens=np.exp(v['pdf']+g)
        shared=(g>g[0]+2*bw)&(g<g[-1]-2*bw)&(dens>dens.max()*1.e-6)
        indices=[]
        for trim in (.05,.10,.20):
            lo,hi=np.quantile(z,[trim,1-trim])
            used=shared&(g>lo)&(g<hi)
            if trim==.1:assert np.array_equal(used,mask)
            indices.append(np.flatnonzero(used))
        for metric,y in v.items():
            curv=abs(np.gradient(np.gradient(y,dx),dx))
            ranks=[int((x>=np.exp(g[ids[curv[ids].argmax()]])).sum()) if len(ids) else np.nan for ids in indices]
            rows.append(dict(label=label,metric=metric,rank05=ranks[0],rank10=ranks[1],rank20=ranks[2],
                             mask_span=np.ptp(ranks)/len(x)))
    frame=pd.DataFrame(rows)
    save('masks.csv.gz',frame)
    d=frame.merge(meta,on='label',validate='many_to_one')
    real=d[d.cohort!='control']
    allrows=[]
    for group,view in [('trained',real),('KQ',real[real.role.isin(['K','Q'])]),*d.groupby('family')]:
        for metric,q in view.groupby('metric'):
            allrows.append(dict(group=group,metric=metric,n=len(q),pairs=q.mask_span.count(),
                 median_span=q.mask_span.median(),gt10=(q.mask_span>.1).sum(),gt20=(q.mask_span>.2).sum()))
    save('mask_summary.csv',pd.DataFrame(allrows))
if __name__=='__main__':
    main()
    mask_sweep()
