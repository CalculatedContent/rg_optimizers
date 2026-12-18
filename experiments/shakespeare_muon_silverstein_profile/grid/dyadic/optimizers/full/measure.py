"""From the split CSVs, compute identical-start sensitivity and independent control comparisons."""
import numpy as np
import pandas as pd
from audit import read,save,HERE,SOLVERS,conf,K
CRITERIA=['cost','KS','tail_KS','AD','joint4','joint6']

def spreads(d):
    specs=read(HERE.parent.parent/'out/matrices_AD.csv')[['label','role','stage','n']]
    g=d.groupby(K,as_index=False)
    x=g.agg(cohort=('cohort','first'),family=('family','first'),stratum=('stratum','first'),
            n=('n','first'),init=('eligible','all'),ok=('ok','sum'),
            amin=('alpha','min'),amax=('alpha','max'),kmin=('rank','min'),kmax=('rank','max'),
            xmin=('xmin','min'),xmax=('xmin','max'),tmin=('onset','min'),tmax=('onset','max'),
            ksmin=('KS','min'),ksmax=('KS','max'))
    x=x.merge(specs.drop(columns='n'),on='label',how='left',validate='many_to_one')
    x['da']=x.amax-x.amin
    x['dk']=x.kmax-x.kmin
    x['dr']=x.dk/x.n
    x['ft']=x.tmax/x.tmin
    x['fx']=x.xmax/x.xmin
    x['dks']=x.ksmax-x.ksmin
    x['crosses_two']=(x.amin<2)&(x.amax>=2)
    trained=x[x.cohort=='trained']
    assert len(trained)==8085 and trained.role.notna().all()
    groups=[('panel','all',trained),('panel','KQ',trained[trained.role.isin(['K','Q'])]),
            ('panel','other',trained[~trained.role.isin(['K','Q'])])]
    groups += [('family',k,q) for k,q in trained.groupby('family')]
    groups += [('start',k,q) for k,q in trained.groupby('method')]
    groups += [('control',k,q) for k,q in x[x.cohort.isin(['rnd','mid','null'])].groupby('stratum')]
    groups += [('KQ family',k,q) for k,q in trained[trained.role.isin(['K','Q'])].groupby('family')]
    groups += [('pilot',k,q) for k,q in [('trained',trained[trained.stratum.isin(['muon8','stratified'])]),
              ('overlap',x[x.stratum=='overlap']),('offgrid+separated',x[x.stratum.isin(['offgrid','separated'])])]]
    rows=[]
    for mode,key,df in groups:
        for required in (3,2):
            z=df[df.ok>=required]
            near=z.da.le(.10)
            same=z.dks.le(.001)
            rows.append(dict(split=mode,group=key,min_solvers=required,labels=df.label.nunique(),starts=len(df),
                initialized=df.init.sum(),mixed=df.ok.isin([1,2]).sum(),paired=len(z),
                labeled_pairs=z.label.nunique(),labels_any_span_1=z[z.da>=1].label.nunique(),
                labels_any_rank_10pct=z[z.dr>=.1].label.nunique(),median_delta_alpha=z.da.median(),
                p90_delta_alpha=z.da.quantile(.9),median_delta_rank=z.dk.median(),p90_delta_rank=z.dk.quantile(.9),
                delta_alpha_ge_1=z.da.ge(1).sum(),crosses_two=z.crosses_two.sum(),rank_change=z.dk.gt(0).sum(),
                rank_10pct=z.dr.ge(.1).sum(),rank_10_modes=z.dk.ge(10).sum(),
                onset_doubles=z.ft.ge(2).sum(),xmin_doubles=z.fx.ge(2).sum(),
                near_alpha=near.sum(),near_alpha_rank_10pct=(near&z.dr.ge(.1)).sum(),
                near_alpha_xmin_doubles=(near&z.fx.ge(2)).sum(),near_KS=same.sum(),
                near_KS_span_1=(same&z.da.ge(1)).sum(),near_KS_rank_10pct=(same&z.dr.ge(.1)).sum()))
    out=pd.DataFrame(rows)
    save(HERE/'sensitivity.csv',out)
    print(out[out.min_solvers==3].iloc[:3].T.to_string())
    # Avoid a changing denominator by requiring all 15 solutions on each label.
    all15=trained[trained.groupby('label').ok.transform('sum')==15]
    common=[]
    for method,z in all15.groupby('method'):
        common.append(dict(method=method,labels=len(z),alpha_ge_1=z.da.ge(1).sum(),
                median_alpha_span=z.da.median(),rank_10pct=z.dr.ge(.10).sum(),rank_change=z.dk.gt(0).sum(),
                onset_doubles=z.ft.ge(2).sum(),xmin_doubles=z.fx.ge(2).sum()))
    save(HERE/'all15.csv',pd.DataFrame(common))
    z=trained[trained.ok==3].copy()
    extreme=pd.concat([z.nlargest(25,c) for c in ['da','dr','ft','fx']]+[
             z[z.da.le(.1)].nlargest(25,'dr'),z[z.dks.le(.001)].nlargest(25,'da')]).drop_duplicates(K)
    save(HERE/'examples.csv',extreme)
    m=d[d.cohort=='trained'].copy()
    keep=[]
    for family,q in [('all',m),*m.groupby('family')]:
        for (s,a),p in q.groupby(['solver','method']):
            keep.append(dict(family=family,solver=s,start=a,attempts=len(p),init=p.eligible.sum(),
                accepted=p.ok.sum(),boundary=p.reason.eq('alpha_bound').sum(),
                too_small=p.reason.eq('k_below_two').sum(),opt_fail=p.reason.eq('optimizer_failed').sum(),
                near_bound=p.near_bound.sum(),median_cost=p[p.ok].cost.median(),
                median_nfev=p.n_resid.median(),alpha=p.alpha.median(),
                onset=p.onset.median(),median_rank_fraction=(p['rank']/p.n).median()))
    save(HERE/'outcomes.csv',pd.DataFrame(keep))

def selection(d):
    r=d[d.cohort.isin(['mid','rnd','null'])].copy()
    accepted=r[r.ok].copy()
    base=r.drop_duplicates('label')[['label','cohort','stratum','true_onset','true_alpha','true_rank']]
    pooled=[]
    for metric in CRITERIA:
        # Match the repository's selection.py tie-breaking order exactly.
        fields=list(dict.fromkeys([metric,'cost','method','solver']))
        winner=accepted[np.isfinite(accepted[metric])].sort_values(fields).drop_duplicates('label')
        fit=base.merge(winner.drop(columns=[c for c in base if c!='label']),how='left',on='label',validate='one_to_one')
        fit['score']=metric
        pooled.append(fit)
    f=pd.concat(pooled,ignore_index=True)
    f['returned']=f.alpha.notna()
    positive=f[f.true_alpha.notna()].copy()
    assert len(positive)==6*96 and positive.returned.all()
    save(HERE/'selected_controls.csv.gz',f[['label','cohort','stratum','score','method','solver','returned',
        'true_onset','true_alpha','true_rank','onset','alpha','rank','xmin','cost','KS','AD','joint4','joint6','tail_KS',
        'onset_err','alpha_err','rank_err','test_KS','test_AD','hit','joint_hit']])
    stats=[]
    panels=[('all',positive),('extra',positive[positive.stratum!='overlap']),
            *positive.groupby('stratum'),*positive.groupby('cohort')]
    for group,r in panels:
        for metric,q in r.groupby('score'):
            stats.append(dict(group=group,score=metric,n=len(q),onset_hits=q.hit.sum(),joint_hits=q.joint_hit.sum(),
                      mean_onset_err=q.onset_err.mean(),median_onset_err=q.onset_err.median(),
                      alpha_MAE=q.alpha_err.mean(),rank_MAE=q.rank_err.mean(),
                      held_KS=q.test_KS.mean(),held_AD=q.test_AD.mean(),
                      n_trf=q.solver.eq('trf').sum(),n_dogbox=q.solver.eq('dogbox').sum(),n_lbfgsb=q.solver.eq('lbfgsb').sum()))
    save(HERE/'control_comparison.csv',pd.DataFrame(stats))
    # Unsuccessful fits count as misses for direct solver/start comparisons.
    p=d[d.true_alpha.notna()].copy()
    rows=[]
    for group,x in [('all',p),*p.groupby('stratum'),*p.groupby('cohort')]:
        for (solver,method),g in x.groupby(['solver','method']):
            rows.append(dict(group=group,solver=solver,method=method,n=len(g),returned=g.ok.sum(),
                onset_hits=g.hit.sum(),joint_hits=g.joint_hit.sum(),onset_err=g.onset_err.mean(),
                alpha_MAE=g.alpha_err.mean(),rank_MAE=g.rank_err.mean(),held_KS=g.test_KS.mean(),held_AD=g.test_AD.mean()))
    save(HERE/'start_control.csv',pd.DataFrame(rows))
    n=d[d.cohort=='null'].copy()
    rows=[]
    for group,r in [('all',n),*n.groupby('stratum')]:
        for solver,q in [('all',r),*r.groupby('solver')]:
            count=q.groupby('label').ok.sum()
            rows.append(dict(group=group,solver=solver,controls=len(count),attempts=len(q),accepted=q.ok.sum(),
                any_solution=(count>0).sum(),all_solutions=(count==(15 if solver=='all' else 5)).sum()))
    save(HERE/'no_tail.csv',pd.DataFrame(rows))
    # Paired resampling within each of the six pre-specified control cells.
    rng=np.random.default_rng(793566)
    entries=[]
    for group,r in panels[:3]+[('overlap',positive[positive.stratum=='overlap'])]:
        keys=['joint_hit','hit','onset_err','alpha_err','rank_err','test_KS','test_AD']
        b=r.pivot(index=['cohort','stratum','label'],columns='score',values=keys).sort_index()
        idx=np.arange(len(b)).reshape(-1,16)
        draws=rng.integers(16,size=(5000,len(idx),16))+idx[:,0][None,:,None]
        for method in ['joint4','joint6','AD','KS','tail_KS']:
            for reference in ['AD','joint4','cost']:
                if method==reference:continue
                for metric in keys:
                    change=b[metric][method].astype(float)-b[metric][reference].astype(float)
                    lo,hi=np.percentile(change.to_numpy()[draws].mean(axis=(1,2)),[2.5,97.5])
                    entries.append(dict(group=group,criterion=method,baseline=reference,metric=metric,n=len(b),
                             estimate=change.mean(),low=lo,high=hi,above=(change>0).sum(),below=(change<0).sum()))
    save(HERE/'paired_contrasts.csv',pd.DataFrame(entries))

if __name__=='__main__':
    d=pd.concat([read(p) for s in SOLVERS for p in sorted(HERE.glob(s+'-*.csv.gz'))],ignore_index=True)
    conf(d)
    spreads(d)
    selection(d)
