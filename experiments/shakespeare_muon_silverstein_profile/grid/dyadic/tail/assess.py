"""Evaluate held-out full and tail scores, paired controls, and real-data sensitivity."""
import numpy as np
import pandas as pd
from pathlib import Path
HERE=Path(__file__).resolve().parent
OUT=HERE/'out'
def write(name,data):
    data.to_csv(OUT/(name+'.csv'),index=False,float_format='%.10g')
def load():
    df=pd.concat([pd.read_csv(path) for path in sorted(OUT.glob('*.csv.gz'))],ignore_index=True)
    assert len(df)==1992*16 and not df.duplicated(['label','method']).any()
    df[['family','rule']]=df.method.str.split('_',expand=True)
    return df
def controls(df):
    sim=df.query('suite != "real"').copy()
    sim['onset_pct']=100*(sim.xmin/sim.true_onset-1).abs()
    sim['abs_alpha']=(sim.alpha-sim.true_alpha).abs()
    sim['rank_error']=(sim['rank']-sim.true_k).abs()
    sim['cut_hit']=(sim.onset_pct<=25).where(sim.onset_pct.notna())
    sim['alpha_hit']=(sim.abs_alpha<=.25).where(sim.abs_alpha.notna())
    sim['triple_hit']=((sim.abs_alpha<=.25)&(sim.onset_pct<=25)&(sim.rank_error<=4)).where(sim.abs_alpha.notna())
    sim.loc[sim.true_alpha.isna(),'rank_error']=np.nan
    group=pd.concat([sim,sim.loc[sim.true_alpha.notna()].assign(kind='all')]).groupby(['suite','kind','method'])
    sm=group.agg(n=('label','size'),ok=('alpha','count'),mean_abs_onset_pct=('onset_pct','mean'),
                 median_abs_onset_pct=('onset_pct','median'),within25=('cut_hit','sum'),alpha_mae=('abs_alpha','mean'),
                 within_025=('alpha_hit','sum'),rank_mae=('rank_error','mean'),joint_hits=('triple_hit','sum'),
                 test_KS=('test_KS','mean'),test_AD=('test_AD','mean'),test_count=('test_KS','count'),
                 test_top10_KS=('test_top10_KS','mean'),test_top10_count=('test_top10_KS','count'),
                 alpha_bound=('alpha_bound','sum'),converged=('bulk_converged','sum'),mean_rank=('rank','mean')).reset_index()
    # A hit or convergence rate for a missing target or solver is undefined.
    sm.loc[sm.kind.isin(['MP','two_atom']),['within25','within_025','joint_hits']]=np.nan
    sm.loc[sm.method.str.startswith('MLE'),['alpha_bound','converged']]=np.nan
    write('recovery',sm)
    rng=np.random.default_rng(42793)
    ksrng=np.random.default_rng(42794)
    pairs=[]
    for (suite,family),part in sim[sim.true_alpha.notna()].groupby(['suite','family']):
        for metric in ['onset_pct','abs_alpha','rank_error','test_KS','test_top10_KS','cut_hit']:
            p=part.pivot(index=['kind','label'],columns='rule',values=metric).sort_index().astype(float)
            for ref in ['native','AD','dyadic','KS']:
                for rule in p.columns:
                    if rule==ref:continue
                    diff=(p[rule]-p[ref]).dropna()
                    if not len(diff):continue
                    sums=np.zeros(10000)
                    for _,d in diff.groupby(level=0):
                        sums+=(ksrng if ref=='KS' else rng).choice(d.values,(len(sums),len(d))).sum(axis=1)
                    lo,hi=np.quantile(sums/len(diff),[.025,.975])
                    pairs.append(dict(suite=suite,family=family,metric=metric,rule=rule,ref=ref,
                                      n=len(diff),delta=diff.mean(),low=lo,high=hi))
    write('paired',pd.DataFrame(pairs))
    print(sm.query('kind=="all" and suite=="add"')[['method','ok','mean_abs_onset_pct','within25','alpha_mae','rank_mae','test_KS','test_top10_KS','test_top10_count']].round(4).to_string(index=False))
def real(df):
    meta=pd.concat([pd.read_csv(HERE.parent/(k+'.csv')) for k in ['atlas','extra']])
    x=df.query("suite=='real'").merge(meta[['label','group','stage','role','near_zero','m']],on='label',validate='many_to_one')
    x['model']=x.group.str.replace('Muon-.*','Muon',regex=True)
    x['near2']=((x.alpha-2).abs()<=.1+1.e-10).where(x.alpha.notna())
    x['edge']=x[['alpha_edge','weight_edge','onset_edge','rank_edge']].max(axis=1)
    x['kq']=x.role.isin(['K','Q'])
    long=x[x.m>=20]
    grouped=pd.concat([long.assign(split='all'),long[long.kq].assign(split='KQ'),long[~long.kq].assign(split='other'),
                       long[long.near_zero==0].assign(split='without_near_zero'),x[x.m<20].assign(split='tiny'),
                       long.assign(split=long.model),long[long.kq].assign(split=long.loc[long.kq,'model']+'_KQ'),
                       long[long.kq].assign(split=long.loc[long.kq,'model']+'_'+long.loc[long.kq,'stage']+'_KQ')])
    summary=grouped.groupby(['split','method']).agg(n=('label','size'),ok=('alpha','count'),
                     alpha_median=('alpha','median'),near2_count=('near2','sum'),rank_median=('rank','median'),
                     rank_fraction=('rank_frac','median'),at_edge=('edge','sum'),small_rank=('low_rank','sum'),
                     median_KS=('KS','median'),median_AD=('AD','median'),top10_median=('top10_KS','median'),
                     top10_count=('top10_KS','count'),converged=('bulk_converged','sum')).reset_index()
    summary.loc[summary.method.str.startswith('MLE'),'converged']=np.nan
    write('real',summary)
    diffs=[]
    for (split,family),part in grouped.groupby(['split','family']):
        for ref,rule in [('native','AD'),('native','dyadic'),('AD','dyadic'),('AD','drop2'),('AD','weighted'),
                         ('dyadic','drop2'),('dyadic','weighted'),('KS','AD')]:
            use=part[part.status=='ok'].set_index('label')
            u=use[use.rule==ref];v=use[use.rule==rule]
            q=u.index.intersection(v.index)
            if not len(q):continue
            u=u.loc[q];v=v.loc[q]
            a=(u.alpha-v.alpha).abs(); b=np.log2(u.xmin/v.xmin).abs()
            diffs.append(dict(split=split,family=family,rule=rule,ref=ref,n=len(q),alpha_delta=a.median(),
                              alpha_move_ge1=(a>=1-1e-10).sum(),onset_factor_ge2=(b>=1-1e-10).sum(),
                              rank_moves=(u['rank']!=v['rank']).sum()))
    write('changes',pd.DataFrame(diffs))
    print(summary.query('split=="KQ"').round(3).to_string(index=False))
if __name__=='__main__':
    df=load()
    controls(df)
    real(df)
