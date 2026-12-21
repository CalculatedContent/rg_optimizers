"""WeightWatcher WSP paired descriptive study. Save direct WW outputs and spectra."""
from pathlib import Path
import sys, time, os, json, inspect, hashlib, traceback, platform, gc
import numpy as np
import pandas as pd
import torch
import weightwatcher as ww
from qwen_loader import iter_qwen, RUNS, MIT_REV, BASE_REV
torch.set_num_threads(1)
assert ww.__version__ == '0.9.4'
assert inspect.signature(ww.WeightWatcher.analyze).parameters['pl_package'].default=='sharp_mp'
OUT=Path(os.getenv('RESULTS','results'))
OUT.mkdir(exist_ok=True,parents=True)
class Record(ww.WeightWatcher):
    """Retain the exact spectra and layer from the public analyze call."""
    def apply_random_esd(self, ww_layer, params=None):
        self.layer, self.opts=ww_layer, params
        return super().apply_random_esd(ww_layer,params=params)

def probe(model,name,x,nrep,ref=None):
    start=time.monotonic()
    raw_shape='x'.join(map(str,x.shape))
    W=np.ascontiguousarray(x.reshape(x.shape[0],-1))
    seed=int.from_bytes(hashlib.sha256(('ww094:'+name).encode()).digest()[:4],'big') % (2**32-10)
    row=dict(model=model,tensor=name,raw_shape=raw_shape,rows=W.shape[0],cols=W.shape[1],
        sha256_f32=hashlib.sha256(W).hexdigest(),zero_fraction=1-np.count_nonzero(W)/W.size,seed=seed,
        repeats=nrep,ww_version=ww.__version__,estimator='sharp_mp',changed_entries=0,relative_delta=0.)
    if ref is not None:
        row.update(changed_entries=int(np.count_nonzero(W!=ref)),
                   relative_delta=float(np.linalg.norm(W-ref)/np.linalg.norm(ref)))
    np.random.seed(seed)
    w=Record(model={'matrix.weight':torch.from_numpy(W)})
    details=w.analyze(ERG=True,traps=True,plot=False,min_evals=1,max_N=300000)
    if len(details)!=1: raise ValueError(f'WW returned {len(details)} rows for {W.shape}')
    d=details.iloc[0].to_dict()
    for k in ('layer_id','name','longname','layer_type'): d.pop(k,None)
    row.update(d)
    layer=w.layer
    ev=np.copy(layer.evals)
    rand=np.copy(layer.rand_evals)
    assert len(ev)==min(W.shape) and d['num_traps']==d['rand_num_spikes']
    assert np.isclose(ev.sum(),np.einsum('ij,ij->',W,W,dtype='f8'),rtol=1e-6)
    row['positive_modes']=int((ev>ev.max()*1e-12).sum())
    row['distinct_sv_6dp']=np.unique(np.sqrt(ev[ev>ev.max()*1e-12]).round(6)).size
    counts=[int(d['num_traps'])]
    for j in range(1,nrep):
        np.random.seed(seed+j)
        w.apply_random_esd(layer,params=w.opts)
        w.apply_mp_fit(layer,random=True,params=w.opts)
        counts.append(int(layer.num_traps))
    valid=[c for c in counts if c>=0]
    row.update(trap_counts=','.join(map(str,counts)),valid_draws=len(valid),
               trap_median=np.median(valid) if valid else np.nan,
               trap_hits=sum(c>0 for c in valid),seconds=round(time.monotonic()-start,4))
    print('WW',model,name,d.get('status'),d.get('alpha'),d.get('ERG_gap'),counts,row['seconds'],flush=True)
    del w,layer
    return row,ev,rand

def candidates(part):
    if part.startswith('go'):
        files=sorted(Path('go').glob('*/*.W.npy'))
        assert len(files)==49
        for file in files[int(part[2:])::2]:
            yield file.parent.name,file.name.split('.')[0],np.load(file,allow_pickle=False),{}
    else:
        for name,x,changes in iter_qwen(int(part[1:]),6):
            yield 'base',name,x,changes

def main(part):
    rows,inventory,sp=[],[],{}
    for model,name,x,changes in candidates(part):
        inventory.append(dict(model=model,tensor=name,shape='x'.join(map(str,x.shape)),
           matrix=x.ndim>=2,edits=','.join(changes),entries=x.size))
        if x.ndim<2: continue
        for variant,matrix in [(model,x),*changes.items()]:
            try:
                repeats=5 if changes or part.startswith('go') else (1 if x.size>50000000 else 3)
                row,ev,rand=probe(variant,name,matrix,repeats,None if variant==model else x)
                key=variant+'__'+name
                sp[key]=ev
                sp['random__'+key]=rand
            except Exception as exc:
                traceback.print_exc()
                row=dict(model=variant,tensor=name,status='exception',error=repr(exc))
            rows.append(row)
        if x.size>50000000: gc.collect()
    pd.DataFrame(rows).to_csv(OUT/(part+'.csv'),index=False)
    pd.DataFrame(inventory).to_csv(OUT/(part+'-inventory.csv'),index=False)
    np.savez_compressed(OUT/(part+'.npz'),**sp)
    meta=dict(ww=ww.__version__,numpy=np.__version__,python=platform.python_version(),torch=torch.__version__,
              git=os.getenv('GITHUB_SHA'),run=os.getenv('GITHUB_RUN_ID'),mit=MIT_REV,qwen=BASE_REV)
    (OUT/(part+'.json')).write_text(json.dumps(meta))
    if any(r.get('status')=='exception' for r in rows): raise RuntimeError('matrix errors, see CSV')
if __name__=='__main__': main(sys.argv[1])
