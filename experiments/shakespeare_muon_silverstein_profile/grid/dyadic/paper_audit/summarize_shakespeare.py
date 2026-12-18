"""Reconstruct the Shakespeare checkpoint tables using the 0.9.3 bootstrap observations."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
METHODS = ['Thamm_MLE','Slope_MP','Silverstein']
ARMS = ['control','hold005','hold010','hold020','momentum99']
KEY = ['group','run','seed','step','block','role']
PIN = 'a1672e7d831eb473f03b016faa554cee8cbd3a55'
BASE = '13301de90abbefe97aafc47989fe060d699aea3b'

def read(x):
    return pd.read_csv(x,float_precision='round_trip')

def checkpoints():
    p=read(HERE/'paper_ppl.csv')
    assert len(p)==3010 and not p.duplicated(['optimizer','seed','step']).any()
    rows=[]
    for (group,seed),g in p.groupby(['optimizer','seed']):
        last=100000 if group=='AdamW' else 200000
        assert np.array_equal(g.step,np.arange(0,last+1,500))
        short=g[g.step<=20000]
        best=short.loc[short.validation.idxmin()]
        rows.append(dict(group=group,seed=seed,run=group.lower(),step=int(best.step),
                         val_ppl=best.validation,test_ppl=best.test,
                         historical_source='metrics through 20000',
                         extended_validation_step=int(g.loc[g.validation.idxmin()].step),
                         extended_test_step=int(g.loc[g.test.idxmin()].step)))
    assert len(rows)==10
    # Muon test perplexities in this table are archival context, never used for selection.
    tab=[l.split(' & ') for l in (HERE/'paper_seeds.tex').read_text().splitlines() if ' & ' in l]
    assert len(tab)==15
    for arm,r in zip(ARMS,tab[10:]):
        rows.append(dict(group='Muon',run=arm,seed=1340,step=int(r[1].replace(',','')),
                         val_ppl=float(r[2]),test_ppl=float(r[3]),historical_source='published Table 10, rounded'))
    out=pd.DataFrame(rows)
    for row,r in zip(pd.concat([out[out.group==k] for k in ['SGDM','AdamW','Muon']]).itertuples(),tab):
        assert row.step==int(r[1].replace(',',''))
        assert abs(row.val_ppl-float(r[2]))<.0005 and abs(row.test_ppl-float(r[3]))<.0005
    assert (out.step==out.extended_validation_step).sum()==3
    assert (out.step==out.extended_test_step).sum()==4
    return out

def decode(obs):
    d=obs[obs.group.isin(['SGDM','AdamW','Muon'])].copy()
    lab=d.id.str.split('_',expand=True)
    assert (lab[0]==d.group.str.lower()).all()
    d['step']=lab[2].astype(int)
    d['bootstrap_seed']=d.seed
    d['seed']=lab[1].where(d.group!='Muon','1340').astype(int)
    d['run']=lab[0].where(d.group!='Muon',lab[1])
    j=lab[3].astype(int)-2
    d['block']=j//6
    d['role']=(j%6).map({0:'Q',1:'K'})
    d=d[d.block.ge(0)&d.role.notna()].copy()
    assert len(d)==360 and d.id.nunique()==120 and not d.duplicated(KEY+['method']).any()
    assert set(d.method)==set(METHODS) and d.m.eq(128).all() and d.n.eq(128).all()
    assert d.groupby('id').input_sha256.nunique().eq(1).all() and d.groupby('id').size().eq(3).all()
    assert d.revision.nunique()==1 and d.revision.isin([PIN,BASE]).all()
    assert np.isclose(d[d.method=='Silverstein'].set_index('id').init_raw.sort_index().dropna(),
                      d[d.method=='Slope_MP'].set_index('id').alpha.reindex(
                          d[d.method=='Silverstein'].set_index('id').init_raw.sort_index().dropna().index),
                      rtol=1e-8,atol=1e-10).all()
    return d

def reference():
    b=read(HERE/'paper_matched.csv')
    b['block']=b.layer.str.split('.').str[2].astype(int)
    b['role']=b.layer.str[-1]
    b['method']=b.method.replace({'MLE':'Thamm_MLE'})
    b['seed']=b.seed.astype(int)
    b['step']=b.step.astype(int)
    assert len(b)==324 and not b.duplicated(KEY+['method']).any()
    return b[KEY+['method','alpha','k','ks']].rename(columns={'alpha':'old_alpha','k':'old_k','ks':'old_ks'})

def summarize(d,out):
    out.mkdir(exist_ok=True,parents=True)
    def save(name,f):
        f.to_csv(out/(name+'.csv'),index=False,float_format='%.12g')
    cp=checkpoints()
    save('checkpoint_selection',cp)
    d=decode(d)
    d=d.merge(cp,on=['group','seed','run','step'],how='left',validate='many_to_one')
    assert d.val_ppl.notna().all()
    d=d.merge(reference(),on=KEY+['method'],how='left',validate='one_to_one')
    assert d.old_alpha.notna().sum()==324
    d['alpha_change']=d.alpha-d.old_alpha
    d['rank_change']=d.k_test-d.old_k
    d['ok']=d.status.eq('ok') & d.ks.notna() & d.alpha.notna()
    for k,q in [('matched',d.ok),('ten_matched',d.ok & d.k_test.ge(10)),('paper',d.old_alpha.notna())]:
        d[k]=q.groupby(d.id).transform('all')
    d['match_change']=np.select([d.paper&~d.matched,~d.paper&d.matched,d.paper&d.matched],
                               ['lost','gained','both'],default='neither')
    d=d.sort_values(KEY+['method'])
    save('all_attempts',d)
    save('matrix_alphas',d[KEY+['method','status','alpha','k_test','k_keep','ks','onset','cutoff',
                               'paper','matched','ten_matched','old_alpha','alpha_change','match_change']])
    save('membership',d.drop_duplicates('id').groupby(['group','role','match_change']).size().reset_index(name='n'))
    z=d[d.matched&d.paper].copy()
    z['abs_alpha_change']=z.alpha_change.abs()
    z['abs_rank_change']=z.rank_change.abs()
    z['crossed_two']=z.alpha.lt(2.)!=z.old_alpha.lt(2.)
    drift=z.groupby(['group','method']).agg(n=('alpha','size'),n_crossed_two=('crossed_two','sum'),
            median_abs_alpha_change=('abs_alpha_change','median'),max_abs_alpha_change=('abs_alpha_change','max'),
            mean_abs_test_rank_change=('abs_rank_change','mean')).reset_index()
    save('matched_changes',drift)
    pooled=[]
    for roster,metric,angle,rank in [('paper','old_ks','old_alpha','old_k'),
                  ('matched','ks','alpha','k_test'),('matched','native_ks','alpha','k_test'),
                  ('ten_matched','ks','alpha','k_test'),('both','ks','alpha','k_test'),
                  ('both','old_ks','old_alpha','old_k')]:
        a=d[d[roster]] if roster!='both' else z
        for (group,role,m),g in a.groupby(['group','role','method']):
            w=g[rank]/g.m/(g[metric]+.02)
            assert np.isfinite(w).all() and w.min()>0
            pooled.append(dict(group=group,role=role,method=m,roster=roster,weight_KS=metric,n=len(g),
                  alpha_median=g[angle].median(),alpha_weighted=np.average(g[angle],weights=w),
                  alpha_mean=g[angle].mean(),n_lt2=(g[angle]<2).sum(),n_within_01=(g[angle]-2).abs().le(.1).sum()))
    pooled=pd.DataFrame(pooled)
    save('paired_means',pooled)
    print(pooled[(pooled.roster=='matched')&(pooled.weight_KS=='ks')].round(4).to_string(index=False))
    keys=['group','seed','run','step','role','method']
    g=d[d.matched].groupby(keys).alpha.agg(['size','median','mean']).reset_index()
    g=cp.merge(d[keys].drop_duplicates(),on=['group','seed','run','step'],validate='one_to_many').merge(g,how='left',on=keys,validate='one_to_one')
    g['size']=g['size'].fillna(0).astype(int)
    save('per_run',g)
    ci=[]
    for window in ['paper_validation','also_test_minimum']:
        x=g[(g.group=='AdamW') & (g['size']==4)]
        if window=='also_test_minimum':
            x=x[x.step==x.extended_test_step]
        for (r,m),y in x.groupby(['role','method']):
            a=y['mean']
            half=t.ppf(.975,len(a)-1)*a.sem() if len(a)>1 else np.nan
            ci.append(dict(window=window,role=r,method=m,n_seeds=len(a),
                  seeds=' '.join(map(str,y.seed)),mean=a.mean(),half_width_95=half,
                  low=a.mean()-half,high=a.mean()+half))
    save('adamw_intervals',pd.DataFrame(ci))
    print(pd.DataFrame(ci).round(4).to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('observed',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    summarize(read(args.observed),args.out)
