"""Reconcile the archived curvature ranks and describe stability by cohort."""
from study import OUT,HERE,CROSS,METRICS,save,pd,np
def read():
    return pd.concat([pd.read_csv(OUT/(k+'.csv.gz')) for k in METRICS]),pd.read_csv(OUT/'manifest.csv.gz')
def summarize(df,meta):
    cohorts=pd.read_csv(CROSS/'cohorts.csv')[['case','label','matched']]
    cases=pd.read_csv(CROSS/'cases.csv')[['case','digest']].rename(columns={'digest':'orig_digest'})
    archive=pd.read_csv(CROSS/'curvature.csv')
    prev=archive.merge(cohorts,on='case',validate='many_to_one').merge(cases,on='case',validate='many_to_one').merge(meta[['label','digest']],on='label',validate='many_to_one')
    assert len(prev)==len(archive)==3180
    audits=[]
    for metric in ['pdf','ccdf','integrated_ccdf']:
        source=df[df.metric==metric].set_index('label')
        for bw,v in prev.groupby('bandwidth'):
            key='rank'+str(round(100*bw))
            w=v.copy();w['metric']=metric
            w['expected']=v[metric+'_cross_rank']
            w['actual']=v.label.map(source[key])
            w['bitwise']=v.digest==v.orig_digest
            w['same']=w.actual.eq(w.expected)|(w.actual.isna()&w.expected.isna())
            audits.append(w[['case','label','metric','bandwidth','bitwise','same','expected','actual']])
    audit=pd.concat(audits,ignore_index=True)
    save('replay.csv.gz',audit)
    print('Rank replay',audit.groupby(['bitwise','same']).size(),flush=True)
    assert audit[audit.bitwise].same.all()
    p=df.merge(meta.drop(columns='n'),on='label',validate='many_to_one')
    p=p.merge(cohorts[['label','matched']],on='label',how='left',validate='many_to_one')
    m=p[p.cohort!='control']
    groups=[('trained',m),('main',m[m.cohort!='additional']),('added',m[m.cohort=='additional']),
           ('original_matched',m[m.matched==1]),('KQ',m[m.role.isin(['K','Q'])]),('other',m[~m.role.isin(['K','Q'])]),
           ('square',m[m['shape']=='square']),('rectangular',m[m['shape']=='rectangular']),
           ('near_zero',m[m.near_zero>0]),*p.groupby('family')]
    summary=[];comparisons=[]
    for group,sub in groups:
        for rule,d in sub.groupby('metric'):
            valid=d[d.available==3]
            summary.append(dict(group=group,metric=rule,total=len(d),small=(d.n<20).sum(),eligible=(d.n>=20).sum(),
                   found24=d.rank24.count(),all_bw=len(valid),median_span=valid.span.median(),
                   stable=int(valid.stable.sum()),stable_pct=100*valid.stable.mean(),median_fraction=(d.rank24/d.n).median(),
                   boundary24=int(d.boundary24.sum()),grid_pairs=d.grid_delta.count(),
                   grid_gt10=(d.grid_delta>.1).sum(),median_grid_delta=d.grid_delta.median(),
                   trim_pairs=d.trim_delta.count(),trim_gt10=(d.trim_delta>.1).sum(),changed_sign=d.turn24.sum(),sign_eligible=d.turn24.count()))
        for left,right in [('ccdf','pdf'),('cdf','pdf'),('ccdf','cdf'),('ccdf','integrated_ccdf')]:
            a=sub[(sub.metric==left)&sub.span.notna()].set_index('label')
            b=sub[(sub.metric==right)&sub.span.notna()].set_index('label')
            assert set(a.index)==set(b.index)
            if not len(a):continue
            delta=a.span-b.span
            comparisons.append(dict(group=group,left=left,right=right,n=len(a),smaller=(delta<0).sum(),
                    same=(delta==0).sum(),larger=(delta>0).sum(),median_pair_delta=delta.median(),
                    boundary_median_difference=(abs(a.rank24-b.rank24)/a.n).median(),
                    within10=(abs(a.rank24-b.rank24)<=.1*a.n).sum()))
    summary=pd.DataFrame(summary)
    save('summary.csv',summary);save('comparison.csv',pd.DataFrame(comparisons))
    print(summary.query('group in ["trained","KQ","Gaussian-null","Rank-suppressed-null"]').round(3).to_string(index=False))
if __name__=='__main__':summarize(*read())
