"""WeightWatcher 0.9.4 applied to ΔW(t) = W(t) − W(0), matched within seed.

The starting checkpoint includes both copies of the positional embedding.
Estimate Q, K, V separately, with all four heads of each projection together.
No power law is assigned to a zero update.
"""
import os, csv, sys, io, zipfile, hashlib, json
from pathlib import Path
import numpy as np
import torch
import spectra as sp
torch.set_num_threads(1)
assert sp.ww.__version__=='0.9.4'
def matrices(state):
    pos='transformer.wpe.weight'
    assert state[pos].shape==(128,128)
    items=sp.matrices({**state,pos:state[pos][:64]})
    items[-1,'WPE']=sp._array(state[pos])
    return items

def analyze_update(fine,reference,method,traps):
    # Pass both dictionaries explicitly. Each has identical keys in identical order.
    import logging
    assert list(fine)==list(reference)
    assert all(fine[k].shape==reference[k].shape for k in fine)
    watcher=sp.ww.WeightWatcher(model=fine,base_model=reference,log_level=logging.ERROR)
    table=watcher.analyze(model=fine,base_model=reference,pl_package=method,traps=traps,
                          svd_method='accurate',plot=False,savefig=False,min_evals=8)
    assert len(table)==len(fine) and set(table['name'])=={key[:-7] for key in fine}
    return table.set_index('name').to_dict(orient='index')

def delta_fits(current,initial,row):
    assert int(row['step'])>0
    state=matrices(current)
    base=matrices(initial)
    weights={}
    for key,w in state.items():
        d=np.ascontiguousarray(w-base[key],dtype=np.float32)
        assert np.all(np.isfinite(d))
        weights[key]=d
    model={f'L{b}_{r}.weight':state[b,r] for (b,r),a in weights.items() if np.any(a)}
    reference={f'L{b}_{r}.weight':base[b,r] for (b,r),a in weights.items() if np.any(a)}
    np.random.seed(100000+int(row['seed']))
    with sp._cached_kde(True):
        fits=analyze_update(model,reference,'sharp_mp',True)
    mles=analyze_update(model,reference,'ww',False)
    for (block,role),a in weights.items():
        name=f'L{block}_{role}'
        s,t=fits.get(name,{}),mles.get(name,{})
        valid,legacy=sp._valid(s),sp._valid(t)
        count=s.get('num_traps',-1)
        yield dict(**row,kind='dW',api='base_model',block=block,role=role,rows=a.shape[0],columns=a.shape[1],
                   alpha_slope=s['alpha'] if valid else '',alpha_mle=t['alpha'] if legacy else '',
                   k_slope=s.get('num_pl_spikes',''),D_slope=s.get('D',''),xmin_slope=s.get('xmin',''),
                   k_mle=t.get('num_pl_spikes',''),traps=int(count) if np.isfinite(count) and count>=0 else '',
                   slope_ok=int(valid),mle_ok=int(legacy),bound=s.get('sharp_mp_alpha_at_bound',''),
                   converged=s.get('sharp_mp_converged',''),warning=s.get('warning',''),update_norm=float(np.linalg.norm(a)),
                   ww_version=sp.ww.__version__,ww_commit=sp.WW_COMMIT)

def read_state(blob,digest):
    assert hashlib.sha256(blob).hexdigest()==digest
    return torch.load(io.BytesIO(blob),map_location='cpu',weights_only=True)
def save(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    tmp.replace(path)

def from_actions(seed,root,dest):
    dest.mkdir(exist_ok=True)
    paths=sorted((root/'trace_results').glob(f'accuracy_{seed}_*.csv'))
    assert len(paths)==4, paths
    history=[r for p in paths for r in csv.DictReader(p.open())]
    assert len(history)==21 and all(r['seed']==str(seed) for r in history)
    zeros=[row for row in history if int(row['step'])==0]
    assert len(zeros)==1
    z=zeros[0]
    def state(r):return read_state((root/'trace_states'/r['file']).read_bytes(),r['sha'])
    init=state(z)
    assert torch.equal(init['transformer.wpe.weight'][:64],init['transformer.wpe.weight'][64:])
    allfits=[]
    for rec in history:
        assert rec['base_sha']==z['base_sha']
        if int(rec['step'])==0:continue
        batch=list(delta_fits(state(rec),init,{**rec,'initial_state_sha':z['sha']}))
        assert len(batch)==26
        print('DELTA',rec['file'],sum(r['slope_ok'] for r in batch),flush=True)
        allfits+=batch
        save(dest/f'delta_{seed}.csv',allfits)
    assert len(allfits)==520
if __name__=='__main__':
    from_actions(int(sys.argv[1]),Path('download'),Path('updates'))
