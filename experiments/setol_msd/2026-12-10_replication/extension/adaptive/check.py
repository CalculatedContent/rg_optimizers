"""Consistency checks, paired uncertainty, simple conditional use of α4."""
from guard import *
def verify():
    d=pd.read_csv(HERE/'trials.csv.gz')
    assert len(d)==2000
    d=pd.concat([d,pd.read_csv(HERE/'stress.csv.gz')],ignore_index=True)
    assert len(d)==2900
    assert np.array_equal((d.k_lower==0).values,(d.d0<=d.null95).values)
    assert (d.lower_hi>=d.low_forced).all() and (d.lower_lo<=d.low_forced).all()
    assert (d.k_lower[d.family=='white']==0).sum()==193
    labels=['same','ambient','censored']
    base=d[d.family.isin(labels)]
    assert len(base)==1350 and sum(abs(base.k_lower-base.planted)<=2)==923
    tr=pd.read_csv(HERE/'trained.csv')
    assert len(tr)==420 and tr.a4.notna().all() and (tr.k_lower>0).all()
    cfg=pd.read_csv(HERE/'guard_cutoffs.csv',index_col=0).iloc[:,0]
    t=apply(d[~(d.family.isin(labels)&(d.rep<12))],cfg)
    t.loc[t.family.isin(labels),'family']='sharp'
    t['alpha_raw_lower']=1+(t.alpha_lower-1)*t.k_lower/(t.k_lower-2)
    t['alpha_hybrid']=np.where(t.eligible,t.alpha_lower,t.alpha_MSD)
    rows=[]
    for key,g in t.groupby('family'):
        row=dict(family=key,n=len(g),eligible=g.eligible.sum())
        if key!='white':
            for tag in ['WW','MSD','raw_lower','lower','hybrid']:
                loss=abs(g['alpha_'+tag]-g.truth)
                row[tag+'_mae']=loss.mean()
                row[tag+'_n']=loss.count()
            v=abs(g.alpha_MSD-g.truth)-abs(g.alpha_hybrid-g.truth)
            row['gain_vs_MSD']=v.mean()
            row['MCSE']=v.sem()
        rows.append(row)
    q=pd.DataFrame(rows)
    print(q.round(4).to_string(index=False))
    q.to_csv(HERE/'paired.csv',index=False)
if __name__=='__main__':verify()
