"""Reproduce the secondary comparisons after study.py. DATA points to the pinned GitHub results folder."""
from study import *
W=pd.read_csv(out/'within_run.csv');C=pd.read_csv(out/'across_runs.csv');D=pd.read_csv(out/'layer_changes.csv')
def analyze():
    y=profiles(72000);z=profiles(58000)
    assert ((z<2)&(y>=z)).sum().sum()==0 and (z<2).sum().sum()==45
    assert (y<z).sum().sum()==171
    assert (profiles(72000,col='gram_effective_rank')<profiles(58000,col='gram_effective_rank')).sum().sum()==174
    assert (array(col='rank_mean').loc[58000:72000].diff()<0).sum().sum()==56
    q=profiles();r=profiles(col='gram_effective_rank')
    f=(q.iloc[:11]*r.iloc[:11]).sum()/r.iloc[:11].sum()
    s=(q.iloc[11:]*r.iloc[11:]).sum()/r.iloc[11:].sum()
    assert f.gt(2).all() and s.lt(2).all()
    halves=pd.DataFrame(dict(early_half=f,late_half=s,queries_below_2=q.lt(2).sum(),weighted=array().loc[release],arithmetic=q.mean(),median=q.median(),Q_sd=q.std(),Q_58k=array().loc[58000],Q_72k=array().loc[72000],ppl_58k=ppl.loc[58000],ppl_72k=ppl.loc[72000],ppl_release=ppl.loc[release]))
    halves.to_csv(out/'queries.csv')
    a=profiles(est=A);b=profiles(est=B);aa=profiles(est=A,col='xmin');bb=profiles(est=B,col='xmin')
    assert (bb>aa).sum().sum()==176 and (b>a).sum().sum()==175
    print('Rank correlation of onset ratio and estimator gap',rho(np.log(bb/aa),b-a))
    print('Query means by half',f.mean(),s.mean())
    print('Cell counts and SD at 58k and 72k, then release')
    for g in (z,y,q):
        print(g.stack().mean(),g.stack().std(),g.stack().median(),g.stack().between(1.9,2.1).sum(),g.lt(2).sum().sum())
    print('Query means for initially sub-2 group',z[z<2].stack().mean(),y[z<2].stack().mean())
    print('Largest weighted share for any release Q',(r/r.sum()).max().max())
    print('Slope-MP Q below 2 cross-check',q.lt(2).sum().sum())
    print('Release K and Q completeness',S[['slope_K_n','slope_Q_n']].sum())
    print('Full panel fits',X.groupby('estimator').fit_ok.agg(['sum','size']))
    for est in [A,B]:
        g=X[(X.estimator==est)&(X.role=='Q')&X.t.isin(steps)].sort_values(['dataset','block','t']).copy()
        g['value']=g.alpha.where(g.fit_ok)
        d=g.groupby(['dataset','block']).value.diff()
        rel=np.log2(g.xmin.where(g.fit_ok)/g.xmax.where(g.fit_ok)).groupby([g.dataset,g.block]).diff()
        print(est,'paired jumps >1, with relative cutoff shift >2x',d.count(),(d.abs()>1).sum(),((d.abs()>1)&(rel.abs()>1)).sum())
        g['alpha_difference']=d;g['log2_change_cutoff_fraction']=rel
        g[g.alpha_difference.abs()>1].to_csv(out/('jumps_'+est+'.csv'),index=False)
    print('Rank orders at step 28k vs. release',rho(ppl.loc[28000],ppl.loc[72661]))
    print('Rank correlation for changes between 58k and 72k',rho(array().loc[72000]-array().loc[58000],loss.loc[72000]-loss.loc[58000]))
    g=X[X.estimator.eq(A)&X.t.eq(release)].copy()
    g['mass']=g.gram_effective_rank.where(g.fit_ok,0)
    g['weight_share']=g.mass/g.groupby('dataset').mass.transform('sum')
    g['cap']=g.alpha.ge(6.49999)&g.fit_ok
    diag=g.groupby('role').agg(expected=('fit_ok','size'),valid=('fit_ok','sum'),at_upper_bound=('cap','sum'),traps=('num_traps','sum'),total_mass=('weight_share','sum'))
    diag['mean_weight_percent']=diag.total_mass*100/8
    for what in roles[:8]:
        er=array(what,col='rank_mean')
        diag.loc[what,'effective_rank_pct']=100*(er.loc[72000]/er.loc[58000]-1).mean()
        diag.loc[what,'mean_release_alpha']=array(what).loc[release].mean()
    diag=diag.loc[roles[:8]]
    print(diag.round(4).to_string())
    diag.to_csv(out/'role_summary.csv')
    print('trap counts and # missing at final',g.num_traps.sum(),(~g.fit_ok).sum())
    cross=[];details=[]
    for e in [A,B]:
        for scope in ['Q','K','K+Q','all']:
            x=array(scope,e)
            for group,keep in [('all',datasets),('other_seven',datasets[:7]),('five_004_without_CommonCorpus',[d for d in datasets[:7] if d not in ['DCLM','C4']])]:
                for t in steps+[release]:
                    cross.append(dict(step=t,estimator=e,scope=scope,subset=group,n=len(keep),rho=rho(x.loc[t,keep],ppl.loc[t,keep])))
            for d in datasets:
                ts=T[T.dataset.eq(d)&T.plotted].step
                details.append(dict(dataset=d,scope=scope,estimator=e,start=int(min(ts)),end=int(max(ts)),n=len(ts),rho=rho(x.loc[ts,d],ppl.loc[ts,d])))
    pd.DataFrame(cross).to_csv(out/'subset_ranks.csv',index=False)
    details=pd.DataFrame(details)
    details.to_csv(out/'all_numbered_after_first.csv',index=False)
    assert details[details.scope=='all'].rho.lt(0).all()
    print('all weights, rho range over available runs',details[details.scope=='all'].groupby('estimator').rho.agg(['min','max']))
    rows=[]
    for nm,series in [('Q alpha',array()),('K alpha',array('K')),('test loss',loss),('test PPL',ppl),('Q effective rank',array(col='rank_mean'))]:
        for group,keep in [('all',datasets),('other_seven',datasets[:7])]:
            u=series.loc[steps,keep]
            v=np.var(u.values)
            rows.append(dict(measure=nm,group=group,step_fraction=np.var(u.mean(axis=1))/v,run_fraction=np.var(u.mean(axis=0))/v,residual_fraction=np.var(twoway(u).values)/v,r_adjusted_vs_loss=paircorr(twoway(u),twoway(loss.loc[steps,keep]))))
    decomp=pd.DataFrame(rows)
    assert np.allclose(decomp.step_fraction+decomp.run_fraction+decomp.residual_fraction,1)
    decomp.to_csv(out/'panel_decomposition.csv',index=False)
    print(decomp.round(4).to_string(index=False))
    matched=[]
    for d in datasets:
        panel=X[(X.dataset==d)&(X.t.isin(steps))&X.estimator.eq(A)].copy()
        panel['idt']=panel.role+'_'+panel.block.astype(str)
        keep=panel.groupby('idt').fit_ok.all()
        for role in ['Q','all']:
            valid=panel[panel.idt.isin(keep[keep].index)]
            if role=='Q':valid=valid[valid.role.eq(role)]
            v=valid.assign(w=valid.alpha*valid.gram_effective_rank).groupby('t')[['w','gram_effective_rank']].sum()
            matched.append(dict(dataset=d,scope=role,n=int(len(valid)/23),rho=rho(v.w/v.gram_effective_rank,loss.loc[steps,d]),rho_all_valid=rho(array(role).loc[steps,d],loss.loc[steps,d])))
    kept=pd.DataFrame(matched)
    print(kept.round(4).to_string(index=False))
    kept.to_csv(out/'same_blocks.csv',index=False)
    wf=W[(W.scope.isin(['Q','K']))&W.estimator.eq(A)&(W.period.isin(['late14','pre14','common','flat','cool']))]
    print(wf.groupby(['scope','period'])[['rho','change','ppl_percent','loss_change']].agg({'rho':'median','ppl_percent':'mean','loss_change':'mean','change':'mean'}).round(4))
if __name__=='__main__':analyze()
