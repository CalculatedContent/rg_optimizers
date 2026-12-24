"""Full block matrix fits at the previously measured Pico revisions. No training."""
import os, sys, hashlib, tempfile, time, csv, gzip
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from huggingface_hub import hf_hub_download
from safetensors import safe_open
import numpy as np
from weightwatcher import WeightWatcher
from weightwatcher import weightwatcher as core
from weightwatcher import __version__
import torch
torch.set_num_threads(1)
assert __version__=='0.9.4'

def fit(w):
    ww=WeightWatcher(log_level='ERROR')
    opts=core.DEFAULT_PARAMS.copy()
    opts[core.SVD_METHOD]='accurate'
    M,N=sorted(w.shape)
    ev=ww.combined_eigenvalues([w],N,M,M,params=opts)[0]
    assert len(ev)==M and (ev>=0).all() and ev.sum()>0
    p=ev[ev>0]/ev.sum()
    r=np.exp(-np.sum(p*np.log(p)))
    def estimate(backend):
        t=ww.fit_powerlaw(ev.copy(),pl_package=backend,plot=False,savefig=False,
                matrix_shape=w.shape,fix_fingers=False,xmax=None,pl_backend='cpu')
        a,_,xmin,_,D,_,k,_,_,status,_=t
        ok=status=='success' and np.isfinite([a,xmin,D]).all() and a>1 and xmin>0 and k>0 and np.ptp(ev)>0
        return a if ok else ''
    return [M,N,r,estimate('ww'),estimate('sharp_mp')]

def run(i,count):
    path=Path('../../data/weightwatcher_ladders/pico/checkpoints.csv')
    rows=sorted(csv.DictReader(path.open()),key=lambda r:(r['size'],int(r['step']),r['revision']))
    assert len(rows)==382
    with ProcessPoolExecutor(max_workers=3) as pool,gzip.open('blocks-%02d.csv.gz'%i,'wt') as out:
        writer=csv.writer(out)
        writer.writerow(['revision','block','key','M','N','effective_rank','mle','slope_mp'])
        for rec in rows[i::count]:
            with tempfile.TemporaryDirectory() as tmp:
                print('MEASURE',rec['size'],rec['step'],rec['revision'],flush=True)
                for attempt in range(6):
                    try:
                        path=Path(hf_hub_download(rec['repo'],'model.safetensors',revision=rec['revision'],cache_dir=tmp))
                        break
                    except Exception:
                        if attempt==5:raise
                        time.sleep(2**attempt)
                with path.open('rb') as fp: assert hashlib.file_digest(fp,'sha256').hexdigest()==rec['sha256']
                with safe_open(path,framework='pt',device='cpu') as model:
                    keys=sorted(name for name in model.keys() if name.startswith('pico_decoder.layers.0.') and name.endswith('weight') and len(model.get_slice(name).get_shape())==2)
                    print('BLOCK',keys,flush=True)
                    assert len(keys)>=6
                    for block in range(12):
                        jobs=[]
                        for key in keys:
                            name=key.replace('.layers.0.',f'.layers.{block}.')
                            w=model.get_tensor(name).float().numpy()
                            jobs.append((key.split('.0.',1)[1],pool.submit(fit,w)))
                        for key,future in jobs:
                            writer.writerow([rec['revision'],block,key,*future.result()])
                out.flush()
                print('DONE',rec['size'],rec['step'],flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
