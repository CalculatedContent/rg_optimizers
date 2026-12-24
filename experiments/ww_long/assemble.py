"""Verify checkpoint identity, NLL and coverage and produce a reproducible analysis.

Usage: python assemble.py raw results [--partial]
Input contains extracted Actions artifact subdirectories or .json.gz files.
"""
from pathlib import Path
import argparse, csv, gzip, json, math, re, sys
import numpy as np
import pandas as pd
from scores import build, correlations
from makeflow import names
WW='8fcfe6d1b358b790921ea4e2d8050686bf1963d6'
ROLES=('K','Q','V','O','up','gate','down')

def verify(d,p):
    assert all(str(d[k])==v for k,v in p.items()), (d['model'],d['step'])
    assert d['ww']==WW and d['targets']==16384
    assert re.fullmatch('[0-9a-f]{64}',d['target_sha'])
    for val in d['weights_sha256'].split(','):assert re.fullmatch('[0-9a-f]{64}',val)
    assert len(d['nll'])==16 and min(d['nll'])>0
    loss=math.fsum(d['nll'])/d['targets']
    assert math.isclose(loss,d['loss'],rel_tol=1e-13) and math.isclose(math.exp(loss),d['ppl'],rel_tol=1e-13)
    fits=d['fits']
    depth=1+max(x['block'] for x in fits)
    assert len(fits)==14*depth and {(x['block'],x['role'],x['estimator']) for x in fits}=={
        (i,r,e) for i in range(depth) for r in ROLES for e in ['mle','slope_mp']}
    for x in fits:
        assert x['N']>=x['M']>=1 and 1-1e-8<=x['effective_rank']<=x['M']+1e-7
        if x['fit_ok']: assert 0<x['k']<=x['M'] and x['alpha']>1 and math.isfinite(x['alpha']) and x['xmin']>0
        else: assert x['alpha'] is None
    return depth

def assemble(folder,out,partial,raw_context=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    planned={(r['model'],int(r['step'])):r for r in csv.DictReader(open('plan.csv'))}
    ds={}
    for f in Path(folder).rglob('*.json.gz'):
        with gzip.open(f) as h:d=json.load(h)
        key=d['model'],d['step']
        assert key in planned,key
        d['blocks']=verify(d,planned[key])
        if key in ds:assert d==ds[key],('conflicting files',key)
        ds[key]=d
    paired={}
    for f in Path(folder).rglob('*.bos.gz'):
        with gzip.open(f) as h:v=json.load(h)
        key=v['model'],v['step']
        assert key in planned and v['model'].startswith(('ettin-','OpenELM-'))
        if key in paired: assert v==paired[key]
        paired[key]=v
    for key,d in ds.items():
        d['context']='preceding text token'
        d['input_target_sha']=d['target_sha']
        if key[0].startswith(('ettin-','OpenELM-')) and not raw_context:
            v=paired[key]
            assert all(v[k]==d[k] for k in ('weights_sha256','target_sha','targets','revision','step','model'))
            assert v['input_target_sha']!=d['target_sha']
            assert d.get('labels_sha',v['labels_sha'])==v['labels_sha']
            d.update(v)
            d['context']='OpenELM BOS (1)' if key[0].startswith('OpenELM-') else 'Ettin [CLS] (50281)'
            verify(d,planned[key])
    missing=set(planned)-set(ds)
    print('Verified',len(ds),'of',len(planned),'checkpoints')
    if missing and not partial:raise RuntimeError(str(sorted(missing)[:8]))
    assert ds
    ck=[];fits=[]
    for key in sorted(ds,key=lambda p:(names.index(p[0]),p[1])):
        d=ds[key]
        for x in d.pop('fits'):
            fits.append({k:d[k] for k in ['model','step','revision','ppl']}|x)
        ck.append(d)
    ck=pd.DataFrame(ck); fits=pd.DataFrame(fits)
    group=ck.groupby('model',sort=False)
    assert group.target_sha.nunique().eq(1).all() and group.blocks.nunique().eq(1).all()
    assert not ck.duplicated(['model','weights_sha256']).any()
    assert fits.groupby(['model','role','block'])[['M','N']].nunique().eq(1).all().all()
    assert fits.groupby(['model','role','block','step']).effective_rank.nunique().eq(1).all()
    print('Models',ck.model.nunique(),'matrices',len(fits)//2,'valid by estimator')
    print(fits.groupby('estimator').fit_ok.agg(['sum','size']))
    means,corr=build(fits)
    assert len(ck)*64==len(means)
    late=means[means.step>means.groupby('model').step.transform('median')]
    late=correlations(late).iloc[:,:6].rename(columns={'rho':'rho_late','n':'n_late'})
    corr=corr.merge(late,how='left',on=['model','estimator','scope','method'])
    # A fixed support sensitivity check, without using perplexity for matrix selection.
    common=fits.groupby(['model','estimator','block','role']).fit_ok.transform('all')
    stable=fits.copy()
    stable.loc[~common,'fit_ok']=False
    _,cc=build(stable)
    corr=corr.merge(cc.iloc[:,:6].rename(columns={'rho':'rho_stable','n':'n_stable'}),on=['model','estimator','scope','method'])
    ck.nll=ck.nll.apply(json.dumps)
    ck.to_csv(out/'checkpoints.csv',index=False)
    means.to_csv(out/'means.csv',index=False)
    corr.to_csv(out/'correlations.csv',index=False)
    fits.to_csv(out/'matrix_fits.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    # Simple summary of full trajectories, in actual execution order.
    rows=[]
    for name,g in group:
        low=g.loc[g.ppl.idxmin()]
        row=dict(model=name,n=len(g),blocks=g.iloc[0].blocks,first_step=g.step.min(),first_ppl=g.iloc[0].ppl,
                best_step=low.step,best_ppl=low.ppl,last_step=g.step.max(),last_ppl=g.iloc[-1].ppl)
        for e in ['mle','slope_mp']:
            for s in ['K','Q','KQ','all']:
                t=means[(means.model==name)&(means.estimator==e)&(means.scope==s)&(means.method=='erwam')]
                r=corr[(corr.model==name)&(corr.estimator==e)&(corr.scope==s)&(corr.method=='erwam')].iloc[0]
                for k,v in dict(rho=r.rho,alpha_first=t.iloc[0].mean_alpha,alpha_best=t.loc[t.step==low.step,'mean_alpha'].iloc[0],alpha_last=t.iloc[-1].mean_alpha,coverage=t.n_valid.sum()/t.n_total.sum()).items():row[e+'_'+s+'_'+k]=v
        rows.append(row)
    summ=pd.DataFrame(rows)
    summ.to_csv(out/'summary.csv',index=False)
    print(summ[['model','n','first_ppl','last_ppl']+[c for c in summ if c.endswith('_rho')]].round(3).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder');p.add_argument('out')
    p.add_argument('--partial',action='store_true')
    p.add_argument('--raw-context',action='store_true')
    assemble(**vars(p.parse_args()))
