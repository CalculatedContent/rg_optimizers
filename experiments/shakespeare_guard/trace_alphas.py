"""Fit WeightWatcher on every saved state, including both complete embeddings."""
import sys,os,csv,torch,hashlib,json,logging
from pathlib import Path
import numpy as np
import spectra as sp
torch.set_num_threads(1)
assert sp.ww.__version__=='0.9.4'
dest=Path('trace_results')
def matrices(st):
    # sp.matrices expects a 64-position embedding. Restore all 128 positions for the fit.
    key='transformer.wpe.weight'
    arr=sp.matrices({**st,key:st[key][:64]})
    arr[-1,'WPE']=sp._array(st[key])
    assert len(arr)==26 and arr[-1,'WPE'].shape==(128,128)
    return arr
def fit(row):
    path=Path('trace_states')/row['file']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha']
    state=torch.load(path,map_location='cpu',weights_only=True)
    weights=matrices(state)
    model={f'L{b}_{r}.weight':a for (b,r),a in weights.items()}
    np.random.seed(100000+int(row['seed']))
    with sp._cached_kde(True):
        fits=sp._analyze(model,'sharp_mp',False)
    mles=sp._analyze(model,'ww',False)
    for (block,role),a in weights.items():
        name=f'L{block}_{role}'
        s,t=fits[name],mles[name]
        valid,legacy=sp._valid(s),sp._valid(t)
        yield dict(**row,block=block,role=role,rows=a.shape[0],columns=a.shape[1],
                   alpha_slope=s['alpha'] if valid else '',alpha_mle=t['alpha'] if legacy else '',
                   k_slope=s.get('num_pl_spikes',''),D_slope=s.get('D',''),xmin_slope=s.get('xmin',''),
                   slope_ok=int(valid),mle_ok=int(legacy),bound=s.get('sharp_mp_alpha_at_bound',''),
                   converged=s.get('sharp_mp_converged',''),warning=s.get('warning',''),
                   ww_version=sp.ww.__version__,ww_commit=sp.WW_COMMIT)
for file in dest.glob('accuracy_*.csv'):
    history=list(csv.DictReader(file.open()))
    assert len(history)>0
    rows=[]
    for row in history:
        rows.extend(fit(row))
        with (dest/file.name.replace('accuracy_','alpha_')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        print('WW',row['file'],sum(r['slope_ok'] for r in rows[-26:]),flush=True)
    assert len(rows)==26*len(history)
