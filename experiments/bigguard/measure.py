"""Measure W and matched updates, including the early label-format phase."""
import argparse,os,json,logging,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import weightwatcher as ww
from model import Model,ROLES,L

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def load(path,digest):
    assert sha(path)==digest
    state=torch.load(path,map_location='cpu',weights_only=True)
    model=Model()
    model.load_state_dict(state,strict=True)
    return state

def analyze(arm,smoke):
    assert ww.__version__=='0.9.4'
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dest=Path('smoke' if smoke else 'results')/arm
    config=json.loads((dest/'config.json').read_text())
    manifest=json.loads(Path('base/manifest.json').read_text())
    assert config['arm']==arm and config['smoke']==smoke
    assert config['data_sha256']=='64ce6ff1c7727f1629fc2767ab9b9af5832717f277e3afb9850e2ecd1c229b8b'
    assert config['base_sha256']==manifest['sha256']
    metrics=pd.read_csv(dest/'metrics.csv').set_index('step')
    assert (metrics.base_sha256==manifest['sha256']).all()
    assert sha(dest/'val_best.pt')==config['val_best_sha256']
    ref=load(Path('base/best.pt'),manifest['sha256'])
    rows=[]
    steps=[0,4] if smoke else [0,4,16,128,1024]
    blocks=range(1) if smoke else range(L)
    for step in steps:
        now=ref if not step else load(dest/f'{step}.pt',metrics.loc[step,'sha256'])
        kinds=['W'] if step==0 else (['dW','W'] if step==steps[-1] else ['dW'])
        for kind in kinds:
            for b in blocks:
                keys=[f'blocks.{b}.{r}.weight' for r in ROLES]
                left={k:now[k].numpy() for k in keys}
                right={k:ref[k].numpy() for k in keys} if kind=='dW' else None
                tables={}
                for method,pkg in [('mle','ww'),('slope','sharp_mp')]:
                    estimator=ww.WeightWatcher(model=left,base_model=right,log_level=logging.ERROR)
                    result=estimator.analyze(pl_package=pkg,min_evals=10,svd_method='accurate',plot=False,savefig=False)
                    assert len(result)==7 and set(result.name)=={k[:-7] for k in keys}
                    tables[method]=result.set_index('name')
                    if smoke and right:
                        dif={k:left[k]-right[k] for k in keys}
                        explicit=ww.WeightWatcher(model=dif,log_level=logging.ERROR).analyze(
                            pl_package=pkg,min_evals=10,svd_method='accurate',plot=False,savefig=False)
                        np.testing.assert_allclose(explicit.set_index('name').sort_index().alpha,
                            tables[method].sort_index().alpha,atol=1e-6,rtol=1e-6,equal_nan=True)
                for role,k in zip(ROLES,keys):
                    w=left[k]-right[k] if right else left[k]
                    norm2=np.sum(w.astype(float)**2)
                    assert norm2>0
                    row=dict(arm=arm,block=b,role=role,step=step,kind=kind,fro2=norm2,M=min(w.shape),N=max(w.shape))
                    for method,tab in tables.items():
                        item=tab.loc[k[:-7]]
                        np.testing.assert_allclose(item.norm,norm2,rtol=1e-6,atol=1e-11)
                        valid=item.status=='success' and np.isfinite(item.alpha) and item.alpha>1
                        row['alpha_'+method]=item.alpha if valid else np.nan
                        row[method+'_status']='success' if valid else 'failed'
                        row['k_'+method]=item.num_pl_spikes if valid else np.nan
                        row['D_'+method]=item.D if valid else np.nan
                        row['stable_rank']=item.stable_rank
                        row['lambda_max']=item.spectral_norm
                    rows.append(row)
            df=pd.DataFrame(rows)
            df.to_csv(dest/'spectra.csv',index=False)
            print(arm,kind,step,df.tail(len(blocks)*7)[['alpha_mle','alpha_slope']].agg(['count','mean']).to_dict(),flush=True)
    assert len(df)==(21 if smoke else 672)
    assert not df.duplicated(['arm','block','role','step','kind']).any()
    assert df.alpha_mle.notna().any() and df.alpha_slope.notna().any()
    print('VERIFIED',len(df),'matrix measurements',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=['guard','neutral'])
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    analyze(args.arm,args.smoke)
