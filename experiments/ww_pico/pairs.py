"""Read the pinned Pico snapshots and measure GQA-aligned weight products."""
from run import fetch
from ladder.metrics import ww, WW_SHA
from safetensors import safe_open
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import gzip, sys, tempfile, hashlib, csv, json
import numpy as np
root=Path('../../data/weightwatcher_ladders/pico')
watch=ww.WeightWatcher(log_level="ERROR")

def fit(w,shape):
    ev=np.linalg.svd(w,compute_uv=False)[::-1]**2
    assert len(ev)==min(shape) and np.all(np.isfinite(ev)) and ev[0]>0
    ans={'stable_rank':float(ev.sum()/ev[-1]),'spectrum':ev.tolist(),'shape':shape}
    for tag,package in [('mle','ww'),('slope_mp','sharp_mp')]:
        try:
            a,_,x,_,D,_,n,_,_,status,warning=watch.fit_powerlaw(ev.copy(),plot=False,savefig=False,
                pl_package=package,matrix_shape=shape,fix_fingers=False,pl_backend='cpu')
            valid=status=='success' and np.isfinite([a,x,D]).all() and a>1 and x>0 and n>0
            ans[tag]=dict(alpha=float(a) if valid else None,status=str(status),tail=int(n),D=float(D) if valid else None)
        except Exception as ex:
            ans[tag]=dict(alpha=None,status=type(ex).__name__+': '+str(ex)[:160])
    return ans

def product(q,k,dim,check):
    # Q and K use torch.Linear storage. Nonzero spectrum is that of a square QR core.
    a=np.linalg.qr(q.T,mode='r')
    b=np.linalg.qr(k.T,mode='r')
    core=a@b.T/np.sqrt(dim)
    if check:
        exact=np.linalg.svd(q.T@k/np.sqrt(dim),compute_uv=False)
        assert np.allclose(np.linalg.svd(core,compute_uv=False),exact[:len(a)],rtol=1e-7,atol=1e-9)
        assert np.max(exact[len(a):])<1e-8*exact[0]
    return fit(core,core.shape)

def block_metrics(q,k,check):
    w=len(q)
    d=w//12
    assert q.shape==(w,w) and k.shape==(4*d,w)
    heads=q.reshape(12,d,w)
    keys=k.reshape(4,d,w)
    sub=heads.reshape(4,3,d,w)
    ctrl=[fit(sub[:,i].reshape(4*d,w),k.shape) for i in range(3)]
    pairs=[product(heads[h],keys[h//3],d,check and h==0) for h in range(12)]
    summed=sub.sum(axis=1).reshape(4*d,w)
    if check:
        np.testing.assert_allclose(summed.T@k,q.T@keys.repeat(3,axis=0).reshape(w,w),atol=1e-9)
    return dict(matched_q=ctrl,heads=pairs,combined=product(summed,k,d,check))

if __name__=='__main__':
    shard=sys.argv[1]
    refs=json.loads((root/'plan.json').read_text())[shard]
    orig={x['revision']:x for x in csv.DictReader(open(root/'checkpoints.csv'))}
    with ProcessPoolExecutor(3) as pool,gzip.open(shard+'.jsonl.gz','wt',compresslevel=3) as out:
        for r in refs:
            sha=r['revision']
            print(shard,r['step'],sha)
            with tempfile.TemporaryDirectory() as tmp:
                f=fetch(r,tmp,'model.safetensors',sha)
                with open(f,'rb') as stream: assert hashlib.file_digest(stream,'sha256').hexdigest()==orig[sha]['sha256']
                tasks=[]
                with safe_open(f,framework='pt',device='cpu') as model:
                    for b in range(12):
                        q,k=[model.get_tensor(f'pico_decoder.layers.{b}.attention.{role}_proj.weight').double().numpy() for role in 'qk']
                        tasks.append(pool.submit(block_metrics,q,k,b==0 and r==refs[0]))
                for b,t in enumerate(tasks):
                    row=dict(revision=sha,block=b,**t.result())
                    if b==0: print('combined',row['combined']['mle'],row['combined']['slope_mp'])
                    out.write(json.dumps(row,allow_nan=False)+'\n')
                out.flush()
