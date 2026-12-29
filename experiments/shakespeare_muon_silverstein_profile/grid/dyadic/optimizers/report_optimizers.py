"""Pair solver outputs from exactly the same starting vector. Run from grid/."""
from pathlib import Path
import argparse,itertools,gzip
import numpy as np
import pandas as pd
HERE=Path('dyadic/optimizers')
key=['label','method']
pcols=['p_alpha','p_mass','p_logscale','p_logonset']
methods=['slope','mle','AD','dyadic','drop2']
solvers=['trf','dogbox','lbfgsb']
def load(paths,subset):
    d=pd.concat([pd.read_csv(p,float_precision='round_trip') for p in sorted(paths)],ignore_index=True)
    assert set(d.solver)==set(solvers) and set(d.method)==set(methods)
    assert not d.duplicated(key+['solver']).any()
    if subset=='available':
        d=d[d.groupby('label').method.transform('size')==15].copy()
    else:
        assert d.label.nunique()==dict(muon=8,pilot=64,atlas=520,all=1896)[subset]
    assert len(d)==15*d.label.nunique()
    # Same central seed and same post-clipping starting point, including initialization failures.
    assert d.groupby(key)[pcols+['alpha0','fraction0','scale0','ratio0','n','fit_rank']].nunique(dropna=False).to_numpy().max()==1
    assert ((d.status=='ok')==d.alpha.notna()).all()
    resolved=d[d.status=='ok']
    assert np.allclose(resolved.cost,resolved.raw_cost)
    assert (resolved['rank']==np.rint(resolved.fit_rank*resolved.raw_final_mass)).all()
    d['ok']=d.status=='ok'
    d['eligible']=d.p_alpha.notna()
    d['near_bound']=((d.alpha<=1.09)|(d.alpha>=6.49)) & d.ok
    d['extreme_fraction']=((d.fraction<=.05)|(d.fraction>=.95)) & d.ok
    d['onset_err']=100*(d.onset/d.true_onset-1).abs()
    d['alpha_err']=(d.alpha-d.true_alpha).abs()
    d['rank_err']=(d['rank']-d.true_rank).abs()
    d['hit']=(d.onset_err<=25)
    d['joint_hit']=d.hit & (d.alpha_err<=.25) & (d.rank_err<=4)
    d['cohort']=np.where(d.family.isin(['rnd','mid']),d.family,'trained')
    d.loc[d.stratum.isin(['MP','two_atom']),'cohort']='null'
    d.loc[d.status=='small','cohort']='tiny'
    print('Verified identical initial vectors over',d.eligible.sum()//3,'of',len(d)//3,'triplets')
    return d

def median(s):
    return s.median() if s.notna().any() else np.nan

def summarize(d,path):
    rows=[]
    for cohort,g in d.groupby('cohort'):
        for method,q in [('all',g),*g.groupby('method')]:
            for solver,s in q.groupby('solver'):
                positive=cohort in ['rnd','mid']
                rows.append(dict(cohort=cohort,method=method,solver=solver,attempts=len(s),
                    initialized=s.eligible.sum(),resolved=s.ok.sum(),bound=(s.reason=='alpha_bound').sum(),
                    opt_failed=(s.reason=='optimizer_failed').sum(),k_low=(s.reason=='k_below_two').sum(),
                    near_bound=s.near_bound.sum(),mass_extreme=s.extreme_fraction.sum(),
                    median_residual_calls=median(s.n_resid),median_KS=median(s.KS),median_AD=median(s.AD),
                    held_KS=s.test_KS.mean(),held_AD=s.test_AD.mean(),
                    mean_onset_err=s.onset_err.mean(),median_onset_err=median(s.onset_err),
                    alpha_MAE=s.alpha_err.mean(),rank_MAE=s.rank_err.mean(),
                    hits=s.hit.sum() if positive else None,joint_hits=s.joint_hit.sum() if positive else None))
    z=pd.DataFrame(rows)
    z.to_csv(path/'performance.csv',index=False,float_format='%.10g')
    print(z[z.method=='all'].round(5).to_string(index=False))

def paired(d,path):
    s=d.groupby(key,as_index=False).agg(
        cohort=('cohort','first'),family=('family','first'),stratum=('stratum','first'),
        initialized=('eligible','first'),resolved=('ok','sum'),a_lo=('alpha','min'),a_hi=('alpha','max'),
        k_lo=('rank','min'),k_hi=('rank','max'),x_lo=('xmin','min'),x_hi=('xmin','max'),
        t_lo=('onset','min'),t_hi=('onset','max'),KS_lo=('KS','min'),KS_hi=('KS','max'))
    s['alpha_span']=s.a_hi-s.a_lo
    s['rank_span']=s.k_hi-s.k_lo
    s['onset_factor']=s.t_hi/s.t_lo
    s['xmin_factor']=s.x_hi/s.x_lo
    s['KS_span']=s.KS_hi-s.KS_lo
    s.loc[s.resolved<2,['alpha_span','rank_span','onset_factor','xmin_factor','KS_span']]=np.nan
    s.to_csv(path/'spreads.csv.gz',index=False,float_format='%.12g',compression={'method':'gzip','mtime':0})
    rows=[]
    for k,g in [*s.groupby('cohort'),('muon8',s[s.stratum=='muon8']),('stratified',s[s.stratum=='stratified'])]:
        if not len(g):continue
        z=g[g.initialized]
        for min_ok in [2,3]:
            q=z[z.resolved>=min_ok]
            rows.append(dict(group=k,min_resolved=min_ok,total=len(g),initialized=len(z),
                status_disagreed=z.resolved.isin([1,2]).sum(),eligible=len(q),
                alpha_span_ge1=(q.alpha_span>=1).sum(),onset_factor_ge2=(q.onset_factor>=2).sum(),
                xmin_factor_ge2=(q.xmin_factor>=2).sum(),rank_changed=(q.rank_span>0).sum(),
                median_delta_alpha=median(q.alpha_span),median_delta_rank=median(q.rank_span),
                matrices=g.label.nunique(),matrices_eligible=q.label.nunique(),
                matrices_alpha_ge1=q[q.alpha_span>=1].label.nunique()))
    z=pd.DataFrame(rows)
    z.to_csv(path/'stability.csv',index=False,float_format='%.10g')
    print(z.round(4).to_string(index=False))
    # Independent partner CDF and parameter errors. Restrict to same matrices and initialization.
    rows=[]
    for (cohort,method),q in d[d.true_alpha.notna()].groupby(['cohort','method']):
        keep=q.groupby('label').ok.transform('sum')==3
        for solver,r in q[keep].groupby('solver'):
            rows.append(dict(cohort=cohort,method=method,solver=solver,N=len(r),onset_pct=r.onset_err.mean(),
                alpha_MAE=r.alpha_err.mean(),rank_MAE=r.rank_err.mean(),KS=r.test_KS.mean(),
                AD=r.test_AD.mean(),hits=r.hit.sum(),joint_hits=r.joint_hit.sum()))
    if rows:pd.DataFrame(rows).to_csv(path/'matched.csv',index=False,float_format='%.10g')
    z=d[d.stratum=='muon8']
    if len(z):z.to_csv(path/'muon.csv',index=False,float_format='%.12g')

def check_baseline(d,base):
    if base is None:return
    for method in methods:
        ref=pd.read_csv(base/f'starts_{method}.csv.gz')
        z=d[(d.solver=='trf') & (d.method==method)].merge(ref,on=key,suffixes=('','_saved'),validate='one_to_one')
        assert (z.status==z.status_saved).all()
        for a in ['alpha','onset','rank','cost','tail_KS']:
            assert np.allclose(z[a],z[a+'_saved'],equal_nan=True,rtol=2e-10,atol=1e-12),a
        print('Archived TRF checks',method,len(z))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('files',nargs='+',type=Path)
    p.add_argument('--subset',choices=['pilot','muon','all','atlas','available'],default='pilot')
    p.add_argument('--folder',type=Path,default=HERE/'out')
    p.add_argument('--baseline',type=Path)
    a=p.parse_args()
    a.folder.mkdir(exist_ok=True,parents=True)
    d=load(a.files,a.subset)
    check_baseline(d,a.baseline)
    summarize(d,a.folder)
    paired(d,a.folder)
    for name,g in d.groupby('solver'):
        for i,lo in enumerate(range(0,len(g),1200)):
            g.iloc[lo:lo+1200].to_csv(a.folder/f'{name}-{i:02d}.csv.gz',index=False,
                float_format='%.16g',compression={'method':'gzip','mtime':0})
