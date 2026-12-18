import os,sys,json,math,zipfile,hashlib,re,traceback
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from recover import recover
from read_pt import Reader,checkpoints
out=Path("results")
target={}
for path in out.glob('*.jsonl'):
    for line in open(path):
        r=json.loads(line)
        if r['group'].startswith(('AdamW','SGDM','Muon')):
            target[(r['group'],int(r['seed']),r['stage'],r['block'],r['role'])]=r
assert len(target)==240
def ent(v):
    p=v*v
    return (-np.sum(p*np.log(np.maximum(p,1e-300)),axis=1)).tolist()
mu={"16168360253":"control","16167596696":"hold010","16167278030":"momentum99","16166664296":"hold005","16166663806":"hold020"}
ids=[15341026468,15340607427,15340352755,15339585283,15338921325,15293006031,15292810467,15292805454,15292447492,15290793791,15882697690,15880205108,15879990750,15879725960,15878647869]+list(map(int,mu))
def get(i):
    p=Path(str(i)+'.zip')
    recover((f'actions/artifacts/{i}/zip','application/vnd.github+json',p))
    return p
states={}
weights={}
def keep(c,group,i):
    p=c['progress']
    seed=c['identity']['seed']
    print(i,group,seed,p['step'],p.get('best_step'),list(p)[:20],flush=True)
    for stage in ['best','final']:
        best=stage=='best'
        step=p.get('best_step' if best else 'step')
        st=p.get('best_state') if best else c['model']
        if st is None:continue
        loss=p['best_loss'] if best else next((h['validation_loss'] for h in p.get('history',[])+p.get('metrics',[]) if h['step']==step and 'validation_loss' in h),None)
        key=(group,seed,stage)
        score=-loss if best else step
        if key in states and states[key][0]>=score:continue
        matrices=[]
        for name,w in st.items():
            if name.endswith('attn.c_attn.weight'):
                b=int(name.split('.')[-4])
                for role,v in zip('QK',np.split(w,3)):
                    r=target.get((group,int(seed),stage,b,role))
                    if r is None or str(r["source"])!=str(i) or int(r["step"])!=int(step):continue
                    u,s,vh=np.linalg.svd(v.astype(float),full_matrices=False)
                    np.testing.assert_allclose(s[::-1]**2,r['x'],rtol=1e-6,atol=1e-12)
                    digest=hashlib.sha256(np.array(r['x'],dtype='<f8').tobytes()).hexdigest()
                    weights[digest]=np.array(v,copy=True)
                    matrices.append(dict(digest=digest,left=ent(u.T),right=ent(vh)))
        if not matrices:continue
        assert len(matrices)==8
        states[key]=(score,step,i,matrices,math.exp(loss) if loss is not None else None)
with ThreadPoolExecutor(4) as pool:
    for p in pool.map(get,ids):
        try:
            with zipfile.ZipFile(p) as z:
                if p.stem in mu:
                    keep(Reader.load_pt(z.read('muon/seed_1340/last.pt')),'Muon-'+mu[p.stem],p.stem)
                else:
                    for name,c in checkpoints(z):
                        keep(c,'SGDM' if c['identity']['arm']=='sgdm' else 'AdamW',p.stem)
        except Exception:traceback.print_exc()

data=[m for _,_,_,ms,_ in states.values() for m in ms]
assert len(set(r['digest'] for r in data))==240,len(data)
with open(out/'entropy.jsonl','w') as f:
    for r in data:print(json.dumps(r),file=f)

assert len(weights)==240,len(weights)
np.savez_compressed(out/"verified_weights.npz",**weights)
