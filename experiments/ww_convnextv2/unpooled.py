"""Spatial Conv2d slices and independent randomization controls for pointwise layers."""
import json, sys, logging, hashlib, random
from pathlib import Path
from multiprocessing import get_context
import pandas as pd
import numpy as np
import torch
import analyze as base
from weightwatcher.weightwatcher import svd_vals
from safetensors.torch import load_file
import campaign
import weightwatcher as ww

torch.set_num_threads(1)
logging.disable(logging.WARNING)
src=Path("results/52147963520-1")
plan=json.loads((src/"pins.json").read_text())
assert plan['ww']==campaign.WW
out=Path("out")
def repeats(r):
    w=weights[r.module+".weight"].double().contiguous()
    layer=torch.nn.Linear(w.size(1),w.size(0),bias=False,device="meta")
    layer.weight=torch.nn.Parameter(w,requires_grad=False)
    model=torch.nn.Sequential(layer)
    rows=[]
    for i in range(49):
        seed=int(hashlib.sha256(f'{r.model}/{r.layer_order}/{i}/null'.encode()).hexdigest()[:8],16) if i else int(r.ww_seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        a=ww.WeightWatcher(model=model).analyze(ERG=True,traps=True,pl_package=list(campaign.EST.values()),all_prefixes=True,
            svd_method="accurate",fix_fingers=False,plot=False,savefig=False,min_evals=1,max_evals=100000,max_N=100000)
        v=campaign.fit_rows(a,r.layer_order,r.role,seed,min(w.shape))
        assert v.num_traps.nunique()==1
        count=int(v.num_traps.iloc[0])
        if not i: assert count==r.num_traps,(r.module,count,r.num_traps)
        rows.append(dict(model=r.model,module=r.module,block=r.block,role=r.role,layer_order=r.layer_order,
                         repeat=i,seed=seed,num_traps=count))
    print(r.model,r.module,'mean',np.mean([row['num_traps'] for row in rows[1:]]))
    return rows

def spectrum(w):
    return np.sort(svd_vals(w.double().numpy().copy(),method="accurate").flatten())**2

if __name__=="__main__":
    slices=[]
    spectra={}
    fits=[]
    for model in base.NAMES:
        weights=load_file(str(base.get(plan[model],'model.safetensors')))
        tab=pd.read_csv(src/model/'matrices.csv').drop_duplicates('module')
        point=tab[tab.role.isin(['expand','contract'])]
        if sys.argv[1]=='traps':
            with get_context('fork').Pool(3) as pool:
                parts=pool.map(repeats,list(map(pd.Series,point.to_dict('records'))),chunksize=1)
            pd.DataFrame(sum(parts,[])).to_csv(out/(model+'_null.csv'),index=False)
        else:
            for r in tab.itertuples():
                w=weights[r.module+'.weight']
                assert list(w.shape)==json.loads(r.shape)
                key=f"{model}_{r.layer_order}"
                if w.ndim==2:
                    if r.role in ('expand','contract'):
                        spectra[key]=spectrum(w)
                        assert np.isclose(spectra[key][-1],r.lambda_max,rtol=1e-5)
                    continue
                for i,j in np.ndindex(*w.shape[2:]):
                    x=w[:,:,i,j].contiguous()
                    k=f'{key}_{i}_{j}'
                    spectra[k]=spectrum(x)
                    rec=dict(model=model,stage=r.stage,block=r.block,layer_order=r.layer_order,role=r.role,
                        module=r.module,row=i,col=j,rows=x.size(0),columns=x.size(1),spectrum=k,
                        evals=len(spectra[k]),energy=spectra[k].sum(),eligible=min(x.shape)>=12)
                    slices.append(rec)
                    if rec['eligible']:
                        a=campaign.fit(x,len(slices),'downsample_slice')
                        fits.append(a.assign(**rec))
            print(model,'spectra',len(spectra))
        del weights
    if slices:
        assert len(slices)==1526 and len(fits)==24 and len(spectra)==1586
        pd.DataFrame(slices).to_csv(out/'slices.csv',index=False)
        pd.concat(fits).to_csv(out/'fits.csv',index=False)
        np.savez_compressed(out/'spectra.npz',**spectra)
