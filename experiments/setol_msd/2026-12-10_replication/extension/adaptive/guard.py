"""Exploratory adequacy screen for lower-prefix fits. Calibrated on sharp cases only."""
from calibration import *
def metrics(df):
    d=df.copy()
    b=d.M-d.low_forced
    d['B_score']=b*d.lower_bulk_D/np.log(b)
    d['T_score']=np.sqrt(d.low_forced)*d.lower_tail_D
    d['relative_span']=d.lower_span/d.low_forced
    return d
def apply(d,cal):
    t=metrics(d)
    t['body_ok']=t.B_score<=cal.B_score
    t['tail_ok']=t.T_score<=cal.T_score
    t['stable']=t.relative_span<=.50
    t['eligible']=t.body_ok&t.tail_ok&t.stable&(t.k_lower>0)
    return t
def summarize(d,groups):
    rows=[]
    for key,g in d.groupby(groups):
        x=dict(zip(groups,key)); r=g[g.eligible]
        x.update(n=len(g),eligible=len(r),n_body_ok=g.body_ok.sum(),n_tail_ok=g.tail_ok.sum(),n_stable=g.stable.sum(),median_span=g.lower_span.median())
        if 'family' in g:
            if g.family.iloc[0]!='smooth':
                x.update(rank_MAE=abs(r.k_lower-r.planted).mean(),WW_MAE=abs(r.k_WW-r.planted).mean())
        else:
            x.update(WW_gap=abs(r.k_WW-r.k_ERG).median(),lower_gap=abs(r.k_lower-r.k_ERG).median())
        rows.append(x)
    return pd.DataFrame(rows)
if __name__=='__main__':
    d=pd.read_csv(HERE/'trials.csv.gz')
    sharp=d.family.isin(['same','ambient','censored'])
    training=sharp&(d.rep<12)
    cal=metrics(d[training])[['B_score','T_score']].quantile(.975)
    cal.to_csv(HERE/'guard_cutoffs.csv')
    g=apply(pd.concat([d[~training],pd.read_csv(HERE/'stress.csv.gz')],ignore_index=True),cal)
    s=summarize(g,['family','M']);print(s.round(3).to_string(index=False))
    s.to_csv(HERE/'guard_performance.csv',index=False)
    trained=pd.read_csv(HERE/'trained.csv')
    trained['M']=np.where(trained.tag=='MNIST_FC1',300,np.where(trained.tag=='MNIST_FC2',100,128))
    real=apply(trained,cal)
    real[['tag','seed','lr','name','k_lower','B_score','T_score','relative_span','body_ok','tail_ok','stable','eligible']].to_csv(HERE/'trained_guard.csv',index=False)
    s=summarize(real,['tag','near']);s.to_csv(HERE/'trained_guard_summary.csv',index=False)
    print(s.round(3).to_string(index=False))
