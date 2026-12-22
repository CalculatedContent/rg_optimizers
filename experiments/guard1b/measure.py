"""Use WeightWatcher's paired API on the original BF16 checkpoints, one named matrix at a time."""
import os,json,logging,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
import torch, weightwatcher as ww
from safetensors import safe_open

OUT=Path('results')
STEMS=['mlp.down_proj','mlp.gate_proj','mlp.up_proj','self_attn.k_proj','self_attn.o_proj','self_attn.q_proj','self_attn.v_proj']
# Reconstruct historical quicksort over the lexically ordered safetensor names.
# No floating-point measurements enter this ID mapping.
ORDER='0123456 5436102 6543210 6210534 6012345 0123465 6123405 3240651 0234561 0123465 6435102 0124563 4012356 0134562 0123456 5123406'.split()
KEYS=[f'model.layers.{b}.{STEMS[int(j)]}.weight' for b,order in enumerate(ORDER) for j in order]
assert len(set(KEYS))==112
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

class RecordESD(ww.WeightWatcher):
    """Record inputs to the original estimator for replay. No numerical changes."""
    def fit_powerlaw(self,evals,*args,**kwargs):
        self.saved_esd=evals.copy()
        return super().fit_powerlaw(evals,*args,**kwargs)

def measure(i):
    t=time.monotonic()
    key=KEYS[i-1]
    with safe_open('guard.safetensors',framework='pt',device='cpu') as gf, safe_open('base.safetensors',framework='pt',device='cpu') as bf:
        g,b=gf.get_tensor(key),bf.get_tensor(key)
        assert g.shape==b.shape and len(g.shape)==2
        assert g.dtype==b.dtype==torch.bfloat16,(key,g.dtype,b.dtype)
        guard,base=g.float().numpy(),b.float().numpy()
    diff=guard-base
    direct=np.sum(np.square(diff,dtype=np.float64),dtype=np.float64)
    assert direct>0
    del diff
    row=dict(id=i,block=(i-1)//7,name=key,role=key.split('.')[-2],N=max(guard.shape),M=min(guard.shape),fro2=direct)
    for kind,package in [('mle','ww'),('slope','sharp_mp')]:
        watcher=RecordESD(model={key:guard},base_model={key:base},log_level=logging.ERROR)
        table=watcher.analyze(pl_package=package,svd_method='accurate',min_evals=10,plot=False,savefig=False)
        assert len(table)==1 and table.name.item()==key[:-7],(key,table)
        r=table.iloc[0]
        assert (r.N,r.M)==(row['N'],row['M'])
        ev=watcher.saved_esd
        assert len(ev)==row['M'] and np.isfinite(ev).all()
        np.testing.assert_allclose(ev.sum(),direct,rtol=1e-8,atol=1e-12)
        if kind=='mle':
            spectrum=ev.copy()
            np.save(OUT/f'ev_{i:03d}.npy',spectrum,allow_pickle=False)
            row.update(lambda_max=ev.max(),esd_sum=ev.sum())
            # Refit the identical spectrum with the legacy website's clip_xmax setting.
            fit=watcher.fit_powerlaw(spectrum.copy(),pl_package='ww',fix_fingers='clip_xmax',plot=False,savefig=False)
            row.update(clip_alpha=fit[0],clip_D=fit[4],clip_k=fit[6],num_fingers=fit[7],clip_status=fit[9])
        else:
            np.testing.assert_allclose(ev,spectrum,rtol=1e-9,atol=1e-14)
        for label,field in [('alpha','alpha'),('D','D'),('k','num_pl_spikes'),('xmin','xmin'),('status','status'),('alpha_hat','alpha_weighted')]:
            row[kind+'_'+label]=r[field]
    pd.DataFrame([row]).to_csv(OUT/f'row_{i:03d}.csv',index=False)
    print('FIT',i,key,row['mle_alpha'],row['slope_alpha'],row['clip_alpha'],round(time.monotonic()-t,2),flush=True)
    return row

if __name__=='__main__':
    assert ww.__version__=='0.9.4'
    for path in ('guard','base'):
        with safe_open(path+'.safetensors',framework='pt',device='cpu') as f:
            all2d={k for k in f.keys() if len(f.get_slice(k).get_shape())==2}
            assert {k for k in all2d if k.startswith('model.layers.')}==set(KEYS)
            print(path,'extra matrices',sorted(all2d-set(KEYS)))
    workers=min(4,len(os.sched_getaffinity(0)))
    print('workers',workers)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(measure,range(1,113)))
    df=pd.DataFrame(rows).sort_values('id')
    df.to_csv(OUT/'measured.csv',index=False)
    ref=pd.read_csv('site_reference.csv')
    assert len(df.merge(ref,on=['id','N','M'],validate='1:1'))==112
    print('largest log spectral norm discrepancy',abs(ref.alpha_hat/ref.alpha-np.log10(df.lambda_max)).max())
    for name in ['mle','slope','clip']:
        a=df[name+'_alpha']
        print(name,'success',int(df[name+'_status'].eq('success').sum()),'mean',a.mean(),'below 2',sum(a<2),'mean absolute diff',(a-ref.alpha).abs().mean())
        assert df[name+'_status'].eq('success').all() and a.gt(1).all() and np.isfinite(a).all()
