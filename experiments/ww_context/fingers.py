"""Refit every stored K/Q MLE with the same WW clip_xmax rule. Preserve the spectra."""
import hashlib, json, math, tempfile, traceback
from pathlib import Path
import torch
import numpy as np
import pandas as pd
from safetensors import safe_open
import weightwatcher as ww
from weightwatcher.RMT_Util import svd_vals
from resolve import download
from contextprobe import validate_context
OUT=Path('fingers')
BASE=Path('results')
WATCHER=ww.WeightWatcher()

def one(row):
    rid=row['repo'].split('/')[-1]+'-'+str(row['step'])
    folder=BASE/'records'/rid
    rec=json.loads((folder/'record.json').read_text())
    assert rec['preflight']=='passed' and rec['sha']==row['sha']
    assert rec['weight_sha256']==row['weight_sha256'] and row['weight']=='model.safetensors'
    validate_context(rec['paired'],rec['test'])
    data=pd.read_csv(folder/'metrics.csv',float_precision='round_trip')
    data=data[(data.estimator=='MLE') & data.role.isin(['K','Q'])]
    assert len(data)==2*rec['n_layers'] and data.status.eq('success').all()
    assert data.run_sha.eq(row['sha']).all()
    spec,lines={},[]
    with tempfile.TemporaryDirectory() as d:
        name=row['weight']
        p=download(dict(row,files={name:row['files'][name]}), d)
        with safe_open(p/name,framework='pt',device='cpu') as f:
            for t in data.itertuples():
                key=f'model.layers.{t.block}.self_attn.{t.role.lower()}_proj.weight'
                w=f.get_tensor(key).double().contiguous().numpy()
                e=np.sort(svd_vals(w,method='accurate'))**2
                spec[t.role+str(t.block)]=e
                assert len(e)==t.num_evals and np.isclose(e[-1],t.lambda_max,rtol=1e-7)
                fit=WATCHER.fit_powerlaw(e,pl_package='ww',plot=False,savefig=False,
                         fix_fingers='clip_xmax',finger_thresh=1.,max_fingers=10)
                a,_,xmin,xmax,ks,sigma,k,nf,raw,status,warn=fit
                if status!='success' or not math.isclose(raw,t.alpha,rel_tol=1e-7):
                    raise ValueError(f'Raw MLE did not reproduce for {rid}/{key} {raw} vs {t.alpha}')
                removed=int((e>xmax).sum())
                nk=int(((e>=xmin)&(e<=xmax)).sum())
                lines.append(dict(model=rec['model'],step=row['step'],sha=row['sha'],weight_sha256=row['weight_sha256'],
                    role=t.role,block=t.block,stored_alpha=t.alpha,raw_alpha=raw,corrected_alpha=a,
                    raw_k=t.num_pl_spikes,raw_xmin=t.xmin,raw_xmax=t.xmax,corrected_xmin=xmin,corrected_xmax=xmax,
                    reported_num_fingers=nf,above_xmax=removed,in_fitted_range=nk,reported_k=k,
                    raw_ks=t.D,corrected_ks=ks,gram_effective_rank=t.gram_effective_rank))
    np.savez_compressed(OUT/(rid+'.npz'),**spec)
    tab=pd.DataFrame(lines)
    tab.to_csv(OUT/(rid+'.csv'),index=False)
    print('REFIT',rid,len(tab),int((tab.above_xmax>0).sum()),flush=True)
    if row['step']==2560000:print('Q23',tab[(tab.role=='Q') & (tab.block==23)].to_dict('records'))

if __name__=='__main__':
    assert ww.__version__=='0.9.4'
    OUT.mkdir(exist_ok=True)
    errors=[]
    for i,r in enumerate(reversed(json.loads((BASE/'plan.json').read_text()))):
        try:
            one(r)
        except Exception:
            traceback.print_exc(limit=5)
            errors.append([r['repo'],r['step']])
            if len(errors)==2 and i==1:break
    (OUT/'failures.json').write_text(json.dumps(errors))
    if errors:raise RuntimeError(errors)
