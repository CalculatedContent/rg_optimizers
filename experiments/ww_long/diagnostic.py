"""Summaries with fixed scopes and methods. No search over weighting parameters."""
import gzip, json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scores import correlations
from makeflow import names

def paired(root,c,m):
    pairs=[(n,n+'_lr_ablation') for n in names if n.startswith('Gemstone') and not n.endswith('ablation')]+[(names[20],names[21])]
    runs=[]
    for a,b in pairs:
        if not set([a,b]).issubset(c.model):continue
        assert c.loc[c.model.isin([a,b]),'target_sha'].nunique()==1
        def sel(name):
            return m.loc[m.model==name,['step','estimator','scope','method','ppl','mean_alpha','n_valid','n_total']]
        x=sel(a).merge(sel(b),on=['step','estimator','scope','method'],suffixes=['_a','_b'],validate='one_to_one')
        assert x.step.nunique()==8
        x['model_a']=a;x['model_b']=b
        x['delta_alpha']=x.mean_alpha_b-x.mean_alpha_a
        x['pct_ppl']=100*(x.ppl_b/x.ppl_a-1)
        runs.append(x)
    if runs:pd.concat(runs).to_csv(root/'paired.csv',index=False)

def bos(raw,root,ck,means,partial):
    rows=[]
    for p in Path(raw).rglob('*.json.gz'):
        with gzip.open(p) as f:v=json.load(f)
        if not v['model'].startswith(('ettin-','OpenELM-')):continue
        loss=math.fsum(v['nll'])/16384
        assert math.isclose(loss,v['loss'],rel_tol=1e-13) and math.isclose(math.exp(loss),v['ppl'],rel_tol=1e-13)
        rows.append({k:v[k] for k in ['model','step','revision','weights_sha256','target_sha','loss','ppl']}|dict(nll=json.dumps(v['nll'])))
    if not rows:
        assert partial
        return
    alt=pd.DataFrame(rows).drop_duplicates()
    key=['model','step','revision','target_sha','weights_sha256']
    native=ck[ck.model.str.startswith(('ettin-','OpenELM-'))]
    assert native.context.isin(['Ettin [CLS] (50281)','OpenELM BOS (1)']).all()
    for col in ['target_sha','input_target_sha','labels_sha']:assert native.groupby('model')[col].nunique().eq(1).all()
    matched=native[key+['ppl','loss','input_target_sha','labels_sha']].merge(alt,on=key,suffixes=('_bos',''),validate='one_to_one')
    assert len(matched)==len(native)==len(alt)
    matched['pct_ppl']=100*(matched.ppl_bos/matched.ppl-1)
    matched.to_csv(root/'context_check.csv',index=False)
    cm=means.drop(columns='ppl').merge(matched[['model','step','revision','ppl']],on=['model','step','revision'],validate='many_to_one')
    bc=correlations(cm)
    bc.to_csv(root/'no_bos_correlations.csv',index=False)
    print(matched.groupby('model').pct_ppl.agg(['count','min','median','max']))

def main(raw,root,partial=False):
    root=Path(root)
    c=pd.read_csv(root/'checkpoints.csv');m=pd.read_csv(root/'means.csv'); r=pd.read_csv(root/'correlations.csv')
    paired(root,c,m)
    bos(raw,root,c,m,partial)
    f=pd.read_csv(root/'matrix_fits.csv.gz')
    kk=['model','step','estimator','role']
    counts=f.groupby(kk,sort=False).size().rename('total')
    valid=f[f.fit_ok].copy()
    valid['below2']=valid.alpha<2
    valid['abs_error_2']=(valid.alpha-2).abs()
    diag=valid.groupby(kk,sort=False).agg(valid=('alpha','size'),median_alpha=('alpha','median'),below2=('below2','mean'),
             mean_abs_alpha_minus_2=('abs_error_2','mean'),min_alpha=('alpha','min'),max_alpha=('alpha','max'))
    counts.to_frame().join(diag).to_csv(root/'role_diagnostics.csv')
    # Per-block rank associations for K/Q, available as descriptive, multiple comparisons.
    block=[]
    for key,g in valid[valid.role.isin(['K','Q'])].groupby(['model','estimator','role','block'],sort=False):
        rho=g.alpha.rank().corr(g.ppl.rank()) if len(g)>=5 and g.alpha.nunique()>1 else np.nan
        block.append((*key,len(g),rho))
    pd.DataFrame(block,columns=['model','estimator','role','block','n','rho']).to_csv(root/'by_block.csv',index=False)
    r['positive']=r.rho.gt(0).where(r.rho.notna());r['negative']=r.rho.lt(0).where(r.rho.notna())
    z=r.groupby(['estimator','scope','method'],sort=False).agg(runs=('rho','count'),median_rho=('rho','median'),positive=('positive','sum'),negative=('negative','sum'),median_stable=('rho_stable','median'),median_late=('rho_late','median'),n_late=('rho_late','count'))
    z.to_csv(root/'across_runs.csv')
    print(z.loc[(slice(None),slice(None),'erwam'),:].round(3).to_string())
if __name__=='__main__':main(*sys.argv[1:3],partial='--partial' in sys.argv)
