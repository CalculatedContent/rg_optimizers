"""Join measured data, retaining unavailable fields and both estimators. Run in experiments/ww_expand."""
from pathlib import Path
import numpy as np, pandas as pd, json, gzip, hashlib, sys, zipfile, os
from reconcile import csvsave,sha
from add_rules import supplement, RULES
from pico_join import augment
root=Path('archive')
def get(f):return pd.read_csv(f,float_precision='round_trip',low_memory=False)
def gollem():
    p=root/'gollem'
    meta=get(p/'gollem_checkpoints.csv')
    for part in get(p/'native_manifest.csv').itertuples():
        assert sha(p/part.path)==part.sha256
    t=get(p/'gollem_projection_fits.csv.gz')
    source=t.source_matrix.str.replace(r'^blocks\.\d+\.','',regex=True)
    t['role']=source.map({'K.weight':'K','Q.weight':'Q','V.weight':'V','proj.weight':'O','mlp.0.weight':'up','mlp.2.weight':'down','mlp.up.weight':'up','mlp.gate.weight':'gate','mlp.down.weight':'down'})
    assert set(source[t.role.isna()])=={'tok.weight','qkv.weight','head.weight','pos.weight'}
    t=t[t.role.notna()].copy()
    t=t.merge(meta[['index','sha256']],on='index',validate='m:1')
    t['uid']=t.sha256
    t['model']=t.run
    t['family']='GoLLeM'; t['seed']='default'; t['ppl']=np.nan
    t['valid']=t.fit_ok.astype(int)
    t['block']=t.block.astype(int)
    t=t.rename(columns={'effective_rank':'er','num_pl_spikes':'k'})
    # Read actual largest eigenvalue instead of assuming the power-law upper cutoff equals it.
    mx=pd.concat([pd.read_csv(p/r.path,usecols=['index','source_matrix','estimator','lambda_max'],float_precision='round_trip') for r in get(p/'native_manifest.csv').itertuples()])
    t=t.merge(mx,on=['index','source_matrix','estimator'],validate='1:1')
    t.loc[t.valid.eq(0),['alpha','k','D','xmin']]=np.nan
    q=get(p/'gollem_kq.csv.gz')
    check=q.merge(t,on=['uid','role','block','estimator'],validate='1:1')
    assert len(check)==len(q) and check.valid_x.eq(check.valid_y).all()
    np.testing.assert_allclose(check.alpha_x,check.alpha_y,atol=1e-9,equal_nan=True)
    m=meta.rename(columns={'run':'model','sha256':'weights_sha256','weightwatcher':'ww','path':'subdir'})
    m['uid']=m.weights_sha256;m['family']='GoLLeM';m['seed']='default'
    m['scope']='block';m['source']='GoLLeM v5';m['run_id']=51533667054
    m['roles']=m.uid.map(t.groupby('uid').role.agg(lambda x:','.join(sorted(set(x)))))
    m['eval_corpus']='unscored';m['ppl']=np.nan
    return t,m
def main():
    out=Path('tables');out.mkdir(exist_ok=True)
    a=pd.concat([get(f) for f in sorted((root/'legacy').glob('legacy-*.csv.gz'))],ignore_index=True)
    b=get(root/'legacy/legacy_index.csv.gz')
    b['batch']='prior'
    g,h=gollem();h['batch']='GoLLeM'
    ds=[a,g[a.columns]];ms=[b,h];pfs=[];pms=[]
    for path in sorted((root/'expanded').glob('*/source.json')):
        ii=json.loads(path.read_text())
        for filename,checksum in ii['raw_packs'].items():
            assert sha(path.parent/filename)==checksum
        if not ii['completed']:continue
        d=get(path.parent/'projections.csv.gz');m=get(path.parent/'checkpoints.csv.gz');m['batch']='fresh'
        assert len(m)==ii['completed']
        if m.family.eq('Pico').all():
            pfs.append(d);pms.append(m)
        else:
            ds.append(d);ms.append(m)
    if pms and sum(len(m) for m in pms)==376:
        ds[0],ms[0],audit=augment(a,b,pd.concat(pfs,ignore_index=True),pd.concat(pms,ignore_index=True))
        csvsave(audit,out/'pico_recheck.csv.gz')
    elif '--deliver' in sys.argv:raise ValueError('Incomplete Pico remeasurement')
    fits=pd.concat(ds,ignore_index=True)
    index=pd.concat(ms,ignore_index=True)
    # Sum once per unique matrix. These counts exclude token tables, norms and biases.
    proj=fits[fits.estimator.eq('mle')]
    index['projection_parameters']=index.uid.map((proj.M*proj.N).groupby(proj.uid).sum())
    index['q_max_dim']=index.uid.map(proj[proj.role.eq('Q')].groupby('uid').N.max())
    index['roles']=index.roles.map(lambda s:','.join(k for k in ['K','Q','V','O','up','gate','down'] if k in s.split(',')))
    assert index.uid.is_unique
    index['axis']=index.axis.fillna('step') if 'axis' in index else 'step'
    index['trajectory']=index.model.where(index.seed.eq('default'),index.model+' / '+index.seed)
    # Preserve the run identity as published, exposing comparable seed and size labels separately.
    index['replicate_label']=index.model.str.extract(r'(?:seed|small-x)([0-9]+)',expand=False).fillna(index.seed.where(index.seed.ne('default')))
    index['pythia_size_M']=pd.to_numeric(index.model.str.extract(r'^pythia-([0-9]+)m',expand=False),errors='coerce').astype('Int64')
    index['comparison_set']=index.family
    index.loc[index.model.str.endswith('_lr_ablation'),'comparison_set']='Gemstones LR'
    index.loc[index.model.str.contains('Aquila-135M-annealing'),'comparison_set']='Aquila anneal'
    index.loc[index.family.eq('BabyLM GPT2') & index.model.str.contains('strict-small'),'comparison_set']='BabyLM strict small'
    index.loc[index.family.eq('GoLLeM'),'comparison_set']='GoLLeM unscored'
    index['window_width']=index.window_width.fillna(index.targets.div(16).where(index.eval_corpus.isin(['WikiText-2 validation']))) if 'window_width' in index else np.nan
    assert not index.duplicated(['trajectory','step']).any()
    assert index.ppl.isna().equals(index.family.eq('GoLLeM'))
    assert index.groupby('trajectory').eval_corpus.nunique().max()==1
    assert index.groupby('trajectory').target_sha.nunique().max()<=1
    assert index.groupby('trajectory').bos.nunique().max()<=1
    assert set(index.uid)==set(fits.uid)
    assert not fits.duplicated(['uid','role','block','estimator']).any()
    assert fits.groupby(['uid','role','block']).estimator.nunique().eq(2).all()
    assert index.weights_sha256.notna().all()
    index['duplicate_weight_hash']=index.duplicated('weights_sha256',keep=False)
    assert fits.valid.eq(1).equals(fits.alpha.notna())
    ok=fits[fits.valid==1]
    assert ok.alpha.gt(1).all() and ok.D.ge(0).all() and ok.k.gt(0).all()
    # Block, estimator and role coverage for every expected matrix, including failed fits.
    counts=fits.groupby('uid').size()
    assert (index.uid.map(counts)==index.depth*index.roles.str.split(',').str.len()*2).all()
    index['projection_count']=index.uid.map(counts)//2
    for key in ('run_id','eval_run_id','artifact','targets','window_width','bos','nominal_tokens','index','bytes','width','available','pico_run_id'):
        if key in index:index[key]=index[key].astype('Int64')
    cols=['batch','family','trajectory','model','seed','step','axis','uid','ppl','eval_corpus','bos','targets','repo','revision','tag','weights_sha256','scope','roles','depth','projection_count','projection_parameters','source','run_id']
    index=index[cols+[i for i in index if i not in cols]].sort_values(['family','trajectory','step'])
    csvsave(index,out/'checkpoints.csv.gz')
    csvsave(index[cols],out/'checkpoint_key.csv')
    ds=[]
    for scope,df in [('K',fits[fits.role=='K']),('Q',fits[fits.role=='Q']),('KQ',fits[fits.role.isin(['K','Q'])]),('block',fits[fits.uid.isin(index.loc[index.scope.eq('block'),'uid'])])]:
        group=['uid','estimator']
        n=df.groupby(group).size()
        s=df[df.valid==1].copy()
        s['c']=1/(s.D+.02)
        s['w']=np.sqrt(s.k)*s.c
        s['ca']=s.c*s.alpha
        s['wa']=s.w*s.alpha
        s['winv']=s.w/(s.alpha-1)
        s['log_j']=np.log(s.alpha-1)*s.w
        s['abs_d']=abs(s.alpha-2)
        s['below']=(s.alpha<2).astype(int)
        s['tail']=s.k/s.N;s['t_alpha']=s.alpha*s['tail'];s['r_alpha']=s.alpha*s.er
        g=s.groupby(group)
        t=g.agg(valid=('valid','sum'),mean_alpha=('alpha','mean'),sd_alpha=('alpha','std'),mean_abs_offset=('abs_d','mean'),n_below_2=('below','sum'),tail_sum=('tail','sum'),r_sum=('er','sum'),w_sum=('w','sum'),c_sum=('c','sum'),ca=('ca','sum'),wa=('wa','sum'),winv=('winv','sum'),log_j_sum=('log_j','sum'),t_alpha=('t_alpha','sum'),r_alpha=('r_alpha','sum')).reindex(n.index)
        t['total']=n
        t['valid']=t.valid.fillna(0).astype(int);t['complete']=t.valid==n
        t['coverage']=t.valid/n
        t['shell_slope']=2-t.mean_alpha
        t['valid_product_exponent']=t.valid*t.shell_slope
        t['complete_product_exponent']=t.valid_product_exponent.where(t.complete)
        t['alpha_C']=t.pop('ca')/t.c_sum
        t['alpha_T']=t.pop('wa')/t.w_sum
        t['shifted_harmonic_pi']=1+t.w_sum/t.pop('winv')
        t['log_J_eff']=t.pop('log_j_sum')/t.w_sum
        t['dilation_alpha']=1+np.exp(t.log_J_eff)
        t['alpha_k_over_N']=t.pop('t_alpha')/t.tail_sum
        t['rank_alpha']=t.pop('r_alpha')/t.r_sum
        t=supplement(df,s,t)
        assert t[list(RULES.values())].notna().eq(t.valid.gt(0),axis=0).all().all()
        t['projection_set']=scope
        ds.append(t.reset_index())
    stats=pd.concat(ds,ignore_index=True)
    stats=stats.merge(index[['uid','family','trajectory','step','ppl','axis','eval_corpus','batch']],on='uid',validate='m:1')
    stats=stats.sort_values(['family','trajectory','step','projection_set','estimator'])
    csvsave(stats,out/'rg_observables.csv.gz')
    sample=stats.groupby(['batch','family','projection_set','estimator']).agg(checkpoints=('uid','size'),complete=('complete','sum'),valid=('valid','sum'),attempts=('total','sum')).reset_index()
    csvsave(sample,out/'coverage.csv')
    print(sample.groupby(['projection_set','estimator'])[['checkpoints','complete']].sum().to_string())
    n=index.groupby(['family','trajectory','eval_corpus','axis','scope'],dropna=False)
    inv=n.agg(measured=('uid','size'),scored=('ppl','count'),first=('step','min'),last=('step','max'),repo=('repo','first'),fresh=('batch',lambda s:(s=='fresh').sum()),depth=('depth','first'),projection_parameters=('projection_parameters','first'),comparison_set=('comparison_set','first')).reset_index()
    assert n.depth.nunique().max()==1 and n.projection_parameters.nunique().max()==1
    csvsave(inv,out/'series.csv')
    for sub,tab in [('fresh',index[index.batch=='fresh']),('prior',index[index.batch=='prior']),('GoLLeM',index[index.batch=='GoLLeM']),('combined',index)]:
        print(sub,len(tab),tab.trajectory.nunique(),tab.ppl.count(),int(tab.duplicate_weight_hash.sum()),flush=True)
    print('projections',len(fits),'valid',int(fits.valid.sum()),'summary',len(stats),flush=True)
    print(inv.groupby('family').agg(series=('trajectory','size'),measured=('measured','sum'),fresh=('fresh','sum'),scored=('scored','sum')).to_string())
    fresh=index[index.batch.eq('fresh')].copy()
    plan=pd.concat([pd.read_csv(k+'.csv') for k in ['dense','pilot','wide','replicas','larger','gridfinal'] if Path(k+'.csv').exists()])
    keys=['model','repo','revision','step']
    comp=plan.merge(fresh[keys+['uid','source','weights_sha256']],on=keys,how='outer',validate='1:1',indicator=True)
    assert not comp._merge.eq('right_only').any()
    csvsave(comp.drop(columns='_merge').sort_values(['family','model','step']),out/'selection.csv')
    over=index.groupby('family').agg(files=('uid','size'),scored=('ppl','count'),runs=('trajectory','nunique'),added=('batch',lambda x:(x=='fresh').sum())).reset_index()
    csvsave(over,out/'families.csv')
    summary={'checkpoints':len(index),'scored':int(index.ppl.count()),'training_series_and_folders':len(inv),'series_ge5':int(inv.scored.ge(5).sum()),'fresh':len(fresh),'fresh_planned':len(plan),'fresh_groups':int(fresh.trajectory.nunique()),'fresh_unique_weights':int(fresh.weights_sha256.nunique()),'unique_weights':int(index.weights_sha256.nunique()),'projection_attempts':len(fits),'valid':len(ok),'all_proj_with_ppl':int((index.scope.eq('block')&index.ppl.notna()).sum()),'fresh_attempts':int(fits.uid.isin(fresh.uid).sum()),'rg_rows':len(stats)}
    summary.update(scored_series=int(inv.scored.gt(0).sum()),fresh_new_series=int((inv.fresh.eq(inv.measured)&inv.fresh.gt(0)).sum()),n_average_rules=len(RULES)+2,scored_ge5_series=int(inv.scored.ge(5).sum()))
    summary.update(complete_scored={'%s_%s'%k:int(v) for k,v in stats[stats.ppl.notna()].groupby(['projection_set','estimator']).complete.sum().items()})
    if pms:summary['pico_repeated']=sum(len(m) for m in pms)
    (out/'audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    if '--deliver' in sys.argv:
        assert comp._merge.eq('both').all()
        dest=Path('export');dest.mkdir(exist_ok=True)
        fits['batch']=fits.uid.map(index.set_index('uid').batch)
        fits['trajectory']=fits.uid.map(index.set_index('uid').trajectory)
        fits=fits.sort_values(['family','trajectory','step','block','role','estimator'])
        for label,table in [('matrix_fits',fits),('checkpoints',index),('rg_observables',stats),('series',inv)]:
            csvsave(table,dest/(label+'.csv'))
if __name__=='__main__':main()
